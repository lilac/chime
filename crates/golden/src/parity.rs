//! Product-level parity judge: gate N.3 of the candle port.
//!
//! `chime bench --route-a --beam-width 8 --dump-cands <out.jsonl>` writes, per benchmark query, the
//! Top-5 candidates of the engine under test (`text`, `score`, `lm`, `chan`, `exact`). The REAL
//! Rust-MLX engine's dumps of the four benchmark suites are the reference
//! (`golden/product/mlx_<suite>_cands.jsonl`). [`judge_product_parity`] decides whether another
//! engine reproduces them:
//!
//! | rule | source |
//! |---|---|
//! | every candidate present in both lists scores within `max(0.06, 3 x 0.044 x n_tokens)` | `tolerances.json` `scalars.score_candidates` |
//! | the Top-1 text is identical on every query whose MLX Top-1/Top-2 margin exceeds the flip margin | gate N.3 |
//! | the Top-1 text is identical on at least 99.5 % of all queries | gate N.3 |
//! | Acc@1, Hit@3 and MRR move by at most 0.3 points | gate N.3 |
//!
//! `n_tokens` is the number of tokens of the candidate text under the model's compact vocabulary
//! ([`CompactVocab`], the same greedy longest-match tokenizer as `chime_neural::CompactVocab`).
//!
//! # Why tolerances and not equality
//!
//! The real engine is only deterministic for an identical call sequence: running the same queries
//! in reverse order changes candidate scores by up to 0.032 nats (the root KV of the shared
//! two-token prefix is computed with different kernel shapes, so f16 roundings differ). A second
//! engine therefore cannot be asked for identical scores, only for scores inside the calibrated
//! tolerance and for the same decisions wherever the reference is not a near-tie.
//!
//! # The flip margin
//!
//! Gate N.3 says "Top-1 identical where the MLX Top-1/Top-2 margin exceeds twice that tolerance".
//! Each of the two scores may move by its own tolerance, so the exact condition under which the
//! order can legitimately flip is `tol(top1) + tol(top2)`. It equals the gate's `2 x tolerance`
//! whenever both candidates have the same number of tokens and is the self-consistent
//! generalization otherwise (a long Top-2 candidate has a wide tolerance, so a flip against a
//! short Top-1 is allowed to be wider than twice the short candidate's tolerance).
//!
//! # Candidates present in only one list
//!
//! The dump keeps the five best candidates, so the 5th/6th place can legitimately swap. A text that
//! is missing from the other list is *explained* when its score is at most the other list's lowest
//! score plus its own tolerance (it could have been pushed past the cut by noise inside the
//! tolerance). Unexplained differences are counted and reported but do not fail the gate: the gate
//! does not ask for identical candidate sets.

use std::{
    collections::{HashMap, HashSet, VecDeque},
    fmt::Write as _,
    fs,
    path::Path,
};

use serde_json::Value;

use crate::Result;

/// `candle_tol.per_token` of `tolerances.json` `scalars.score_candidates` (worst of the three
/// calibrated variants, 0.0440).
pub const PER_TOKEN_TOL: f64 = 0.044;

/// `candle_tol.floor` of `tolerances.json` `scalars.score_candidates`.
pub const SCORE_FLOOR: f64 = 0.06;

/// Gate N.3: Top-1 text identical on at least this fraction of all queries.
pub const MIN_TOP1_AGREEMENT: f64 = 0.995;

/// Gate N.3: Acc@1 / Hit@3 / MRR may move by at most this many points (percent, or 0.01 of MRR).
pub const METRIC_TOL_POINTS: f64 = 0.3;

/// Maximum number of detailed violation lines kept in a [`ParityReport`].
const MAX_DETAILS: usize = 25;

/// Length of the candidate list `chime bench --dump-cands` keeps on the neural route.
const DUMP_TOP_K: usize = 5;

/// One candidate of a query.
#[derive(Clone, Debug, PartialEq)]
pub struct Candidate {
    /// Candidate surface text.
    pub text: String,
    /// Final score (`lm + chan` plus any bonus terms).
    pub score: f64,
    /// LM log-probability part, when the dump has it.
    pub lm: Option<f64>,
    /// Channel (typo / fuzzy) cost part, when the dump has it.
    pub chan: Option<f64>,
    /// Whether every syllable matched canonically, when the dump has it.
    pub exact: Option<bool>,
}

/// One benchmark query with the engine's ranked candidate list (rank 1 first).
#[derive(Clone, Debug, PartialEq)]
pub struct Query {
    /// Benchmark category.
    pub category: String,
    /// Input scheme (`full`, `xiaohe`, ...).
    pub scheme: String,
    /// Left context.
    pub left_ctx: String,
    /// Typed keys.
    pub keys: String,
    /// Accepted answers.
    pub expected: Vec<String>,
    /// The engine's candidates in rank order.
    pub cands: Vec<Candidate>,
}

impl Query {
    /// Identity of a query across two dumps (the dump has no row id).
    fn key(&self) -> (&str, &str, &str, &str) {
        (&self.scheme, &self.left_ctx, &self.keys, &self.category)
    }
}

fn str_field(v: &Value, name: &str, line: usize) -> Result<String> {
    match v.get(name) {
        Some(Value::String(s)) => Ok(s.clone()),
        Some(_) => Err(format!("line {line}: `{name}` is not a string")),
        None => Ok(String::new()),
    }
}

fn parse_candidate(v: &Value, line: usize) -> Result<Candidate> {
    let text = v
        .get("text")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("line {line}: candidate without `text`"))?
        .to_owned();
    let score = v
        .get("score")
        .and_then(Value::as_f64)
        .ok_or_else(|| format!("line {line}: candidate `{text}` without numeric `score`"))?;
    Ok(Candidate {
        text,
        score,
        lm: v.get("lm").and_then(Value::as_f64),
        chan: v.get("chan").and_then(Value::as_f64),
        exact: v.get("exact").and_then(Value::as_bool),
    })
}

/// Parses a `--dump-cands` JSONL document (one object per line, blank lines ignored).
///
/// # Errors
///
/// Returns a message naming the offending line if it is not valid JSON or lacks `cands`, a
/// candidate's `text` or its numeric `score`.
pub fn parse_dump(jsonl: &str) -> Result<Vec<Query>> {
    let mut out = Vec::new();
    for (i, raw) in jsonl.lines().enumerate() {
        if raw.trim().is_empty() {
            continue;
        }
        let line = i + 1;
        let v: Value = serde_json::from_str(raw).map_err(|e| format!("line {line}: {e}"))?;
        let cands = v
            .get("cands")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("line {line}: no `cands` array"))?
            .iter()
            .map(|c| parse_candidate(c, line))
            .collect::<Result<Vec<_>>>()?;
        let expected = v
            .get("expected")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        out.push(Query {
            category: str_field(&v, "category", line)?,
            scheme: str_field(&v, "scheme", line)?,
            left_ctx: str_field(&v, "left_ctx", line)?,
            keys: str_field(&v, "keys", line)?,
            expected,
            cands,
        });
    }
    Ok(out)
}

/// Reads and parses a `--dump-cands` file.
///
/// # Errors
///
/// Returns a message if the file cannot be read or [`parse_dump`] rejects it.
pub fn read_dump(path: &Path) -> Result<Vec<Query>> {
    let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_dump(&text).map_err(|e| format!("{}: {e}", path.display()))
}

/// Serializes queries in the exact shape `chime bench --dump-cands` writes (scores with five
/// decimals), so a [`Query`] list can be turned back into a dump file.
#[must_use]
pub fn to_jsonl(queries: &[Query]) -> String {
    fn esc(s: &str) -> String {
        Value::String(s.to_owned()).to_string()
    }
    let mut out = String::new();
    for q in queries {
        let cands: Vec<String> = q
            .cands
            .iter()
            .map(|c| {
                let mut s = format!("{{\"text\":{},\"score\":{:.5}", esc(&c.text), c.score);
                if let Some(lm) = c.lm {
                    let _ = write!(s, ",\"lm\":{lm:.5}");
                }
                if let Some(chan) = c.chan {
                    let _ = write!(s, ",\"chan\":{chan:.5}");
                }
                if let Some(exact) = c.exact {
                    let _ = write!(s, ",\"exact\":{exact}");
                }
                s.push('}');
                s
            })
            .collect();
        let expected: Vec<String> = q.expected.iter().map(|e| esc(e)).collect();
        let _ = writeln!(
            out,
            "{{\"category\":{},\"scheme\":{},\"left_ctx\":{},\"keys\":{},\"expected\":[{}],\"\
             cands\":[{}]}}",
            esc(&q.category),
            esc(&q.scheme),
            esc(&q.left_ctx),
            esc(&q.keys),
            expected.join(","),
            cands.join(",")
        );
    }
    out
}

// ---------------------------------------------------------------------------------------------
// tokens
// ---------------------------------------------------------------------------------------------

/// Counts the tokens of a candidate text (the `n_tokens` of the score tolerance).
pub trait TokenCounter {
    /// Number of model tokens `text` encodes to.
    fn count(&self, text: &str) -> usize;
}

impl<F: Fn(&str) -> usize> TokenCounter for F {
    fn count(&self, text: &str) -> usize {
        self(text)
    }
}

/// The Tier-1 Pinyin model's compact vocabulary (`vocab.json`: a JSON list of token strings).
///
/// [`CompactVocab::count`] re-implements the greedy longest-match tokenizer of
/// `chime_neural::CompactVocab::encode` (pieces of up to six characters, whitespace skipped, an
/// unknown character is one `<unk>` token). It is checked against the token ids of the Python
/// oracle's `score_candidates` golden (`candidates_text` / `candidates_ids`).
#[derive(Clone, Debug)]
pub struct CompactVocab {
    pieces: HashSet<String>,
}

impl CompactVocab {
    /// Builds the vocabulary from the ordered token strings.
    #[must_use]
    pub fn from_tokens<S: AsRef<str>>(tokens: &[S]) -> Self {
        Self {
            pieces: tokens.iter().map(|t| t.as_ref().to_owned()).collect(),
        }
    }

    /// Reads `vocab.json` (a JSON list of strings, or a `{token: id}` map).
    ///
    /// # Errors
    ///
    /// Returns a message if the file is missing or is neither a list nor a map of strings.
    pub fn from_file(path: &Path) -> Result<Self> {
        let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
        let v: Value =
            serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
        match v {
            Value::Array(list) => Ok(Self {
                pieces: list
                    .iter()
                    .filter_map(Value::as_str)
                    .map(str::to_owned)
                    .collect(),
            }),
            Value::Object(map) => Ok(Self {
                pieces: map.keys().cloned().collect(),
            }),
            _ => Err(format!(
                "{}: vocab.json is neither a list nor a map",
                path.display()
            )),
        }
    }
}

impl TokenCounter for CompactVocab {
    fn count(&self, text: &str) -> usize {
        let mut bounds: Vec<(usize, char)> = text.char_indices().collect();
        let n_chars = bounds.len();
        bounds.push((text.len(), '\0'));
        let (mut i, mut tokens) = (0, 0);
        while i < n_chars {
            if bounds[i].1.is_whitespace() {
                i += 1;
                continue;
            }
            let start = bounds[i].0;
            let max_span = (n_chars - i).min(6);
            let span = (1..=max_span)
                .rev()
                .find(|&span| self.pieces.contains(&text[start..bounds[i + span].0]))
                .unwrap_or(1);
            tokens += 1;
            i += span;
        }
        tokens
    }
}

// ---------------------------------------------------------------------------------------------
// rules and report
// ---------------------------------------------------------------------------------------------

/// The thresholds of gate N.3 (all defaults come from checked-in files, see the constants).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ParityRules {
    /// Floor of the per-candidate score tolerance.
    pub score_floor: f64,
    /// Per-token slope of the per-candidate score tolerance.
    pub per_token: f64,
    /// Minimum fraction of queries with an identical Top-1 text.
    pub min_top1_agreement: f64,
    /// Maximum movement of Acc@1 / Hit@3 (percent) and of MRR (x 100) in points.
    pub metric_tol_points: f64,
    /// Fail when a reference query is absent from the candidate dump (turn off to judge a prefix
    /// run such as `dev_suite:300`, the metrics are then computed on the matched queries only).
    pub require_full_coverage: bool,
}

impl Default for ParityRules {
    fn default() -> Self {
        Self {
            score_floor: SCORE_FLOOR,
            per_token: PER_TOKEN_TOL,
            min_top1_agreement: MIN_TOP1_AGREEMENT,
            metric_tol_points: METRIC_TOL_POINTS,
            require_full_coverage: true,
        }
    }
}

impl ParityRules {
    /// `max(floor, 3 x per_token x n_tokens)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn score_tol(&self, n_tokens: usize) -> f64 {
        self.score_floor.max(3.0 * self.per_token * n_tokens as f64)
    }
}

/// Accuracy metrics of one dump (percent, MRR on the 0..1 scale), computed like `chime bench` does
/// from the Top-5 list the dump keeps (MRR therefore ignores answers ranked below 5, which moves
/// it by at most 0.0002 against the bench report).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Metrics {
    /// Number of queries.
    pub n: usize,
    /// Share of queries whose first accepted answer is ranked 1, percent.
    pub acc1: f64,
    /// Same for rank <= 3, percent.
    pub hit3: f64,
    /// Same for rank <= 5, percent.
    pub hit5: f64,
    /// Mean reciprocal rank of the first accepted answer.
    pub mrr: f64,
}

impl Metrics {
    /// Computes the metrics of `queries` against each query's own `expected` answers.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn of(queries: &[&Query]) -> Self {
        let n = queries.len();
        if n == 0 {
            return Self::default();
        }
        let (mut h1, mut h3, mut h5, mut mrr) = (0_usize, 0_usize, 0_usize, 0.0_f64);
        for q in queries {
            let pos = q.cands.iter().position(|c| q.expected.contains(&c.text));
            if let Some(p) = pos {
                h1 += usize::from(p == 0);
                h3 += usize::from(p < 3);
                h5 += usize::from(p < 5);
                mrr += 1.0 / (p + 1) as f64;
            }
        }
        let n_f = n as f64;
        Self {
            n,
            acc1: 100.0 * h1 as f64 / n_f,
            hit3: 100.0 * h3 as f64 / n_f,
            hit5: 100.0 * h5 as f64 / n_f,
            mrr: mrr / n_f,
        }
    }
}

/// One named pass/fail line of the verdict.
#[derive(Clone, Debug, PartialEq)]
pub struct Check {
    /// Short rule name.
    pub name: &'static str,
    /// Whether the rule holds.
    pub passed: bool,
    /// Numbers behind the verdict.
    pub detail: String,
}

/// Outcome of [`judge_product_parity`].
#[derive(Clone, Debug)]
pub struct ParityReport {
    /// The thresholds that were applied.
    pub rules: ParityRules,
    /// Queries in the reference dump.
    pub n_reference: usize,
    /// Queries in the candidate dump.
    pub n_candidate: usize,
    /// Queries present in both.
    pub n_matched: usize,
    /// Reference queries absent from the candidate dump.
    pub n_missing: usize,
    /// Candidate queries absent from the reference dump.
    pub n_extra: usize,
    /// Matched queries whose `expected` answers differ (the two runs used different benchmark
    /// files).
    pub n_expected_mismatch: usize,
    /// Metrics of the reference restricted to the matched queries.
    pub reference: Metrics,
    /// Metrics of the candidate on the matched queries.
    pub candidate: Metrics,
    /// Candidate pairs (same text in both lists) whose scores were compared.
    pub pairs_compared: usize,
    /// Pairs outside the per-candidate tolerance.
    pub score_violations: usize,
    /// Largest `|score_candidate - score_reference|` over the compared pairs.
    pub max_abs_delta: f64,
    /// Largest `|delta| / tolerance` over the compared pairs (`<= 1` passes).
    pub worst_ratio: f64,
    /// Texts only the reference list has.
    pub only_in_reference: usize,
    /// Texts only the candidate list has.
    pub only_in_candidate: usize,
    /// Of those, the ones the Top-5 cut cannot explain (informational, not gated).
    pub membership_unexplained: usize,
    /// Queries whose Top-1 text is identical.
    pub top1_identical: usize,
    /// Queries whose Top-1 text differs inside the flip margin (allowed near-tie flips).
    pub top1_flips_allowed: usize,
    /// Queries whose Top-1 text differs although the reference margin exceeds the flip margin.
    pub top1_clear_win_violations: usize,
    /// Queries whose five candidate texts are identical and in the same order.
    pub top5_identical: usize,
    /// The first violations in words (at most 25).
    pub details: Vec<String>,
    /// The rules of the gate with their verdicts.
    pub checks: Vec<Check>,
}

impl ParityReport {
    /// `true` when every rule of the gate holds.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.checks.iter().all(|c| c.passed)
    }

    /// Fraction of matched queries with an identical Top-1 text.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn top1_agreement(&self) -> f64 {
        if self.n_matched == 0 {
            return 0.0;
        }
        self.top1_identical as f64 / self.n_matched as f64
    }
}

impl std::fmt::Display for ParityReport {
    #[allow(clippy::cast_precision_loss)]
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let (r, c) = (&self.reference, &self.candidate);
        writeln!(
            f,
            "queries   reference {}  candidate {}  matched {}  missing {}  extra {}  \
             expected-mismatch {}",
            self.n_reference,
            self.n_candidate,
            self.n_matched,
            self.n_missing,
            self.n_extra,
            self.n_expected_mismatch
        )?;
        writeln!(
            f,
            "metrics   Acc@1 {:.2} -> {:.2} ({:+.2})   Hit@3 {:.2} -> {:.2} ({:+.2})   Hit@5 \
             {:.2} -> {:.2} ({:+.2})   MRR {:.4} -> {:.4} ({:+.2} pts)",
            r.acc1,
            c.acc1,
            c.acc1 - r.acc1,
            r.hit3,
            c.hit3,
            c.hit3 - r.hit3,
            r.hit5,
            c.hit5,
            c.hit5 - r.hit5,
            r.mrr,
            c.mrr,
            100.0 * (c.mrr - r.mrr)
        )?;
        writeln!(
            f,
            "scores    pairs {}  max |d| {:.4}  worst |d|/tol {:.3}  violations {}",
            self.pairs_compared, self.max_abs_delta, self.worst_ratio, self.score_violations
        )?;
        writeln!(
            f,
            "top-1     identical {}/{} ({:.2}%)  near-tie flips {}  clear-win violations {}",
            self.top1_identical,
            self.n_matched,
            100.0 * self.top1_agreement(),
            self.top1_flips_allowed,
            self.top1_clear_win_violations
        )?;
        writeln!(
            f,
            "top-5     identical lists {}/{}  texts only in reference {} / only in candidate {} \
             (unexplained by the cut: {})",
            self.top5_identical,
            self.n_matched,
            self.only_in_reference,
            self.only_in_candidate,
            self.membership_unexplained
        )?;
        for chk in &self.checks {
            writeln!(
                f,
                "  [{}] {:<22} {}",
                if chk.passed { "PASS" } else { "FAIL" },
                chk.name,
                chk.detail
            )?;
        }
        for d in &self.details {
            writeln!(f, "  - {d}")?;
        }
        write!(
            f,
            "VERDICT: {}",
            if self.passed() { "PASS" } else { "FAIL" }
        )
    }
}

// ---------------------------------------------------------------------------------------------
// the judge
// ---------------------------------------------------------------------------------------------

/// Pairs reference queries with candidate queries by `(scheme, left_ctx, keys, category)`; the
/// k-th occurrence of a repeated key pairs with the k-th occurrence in the other dump. Returns the
/// matched index pairs and the number of unmatched candidate queries.
fn pair_queries(reference: &[Query], candidate: &[Query]) -> (Vec<(usize, usize)>, usize) {
    let mut by_key: HashMap<(&str, &str, &str, &str), VecDeque<usize>> = HashMap::new();
    for (i, q) in candidate.iter().enumerate() {
        by_key.entry(q.key()).or_default().push_back(i);
    }
    let mut pairs = Vec::new();
    for (ri, q) in reference.iter().enumerate() {
        if let Some(ci) = by_key.get_mut(&q.key()).and_then(VecDeque::pop_front) {
            pairs.push((ri, ci));
        }
    }
    let unmatched = candidate.len() - pairs.len();
    (pairs, unmatched)
}

/// A text that `other` does not list is explained by the Top-5 cut when `other` is full (it may
/// have dropped the text) and the text scores no more than `other`'s lowest listed score plus
/// `tol`.
fn explained_by_cut(other: &[Candidate], score: f64, tol: f64) -> bool {
    other.len() >= DUMP_TOP_K
        && score <= other.iter().map(|c| c.score).fold(f64::INFINITY, f64::min) + tol
}

/// Judges `candidate` against `reference` with the rules of gate N.3 (see the module docs).
///
/// `tokens` supplies `n_tokens` for the per-candidate score tolerance, e.g. a [`CompactVocab`].
#[must_use]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn judge_product_parity(
    reference: &[Query],
    candidate: &[Query],
    rules: &ParityRules,
    tokens: &dyn TokenCounter,
) -> ParityReport {
    let (pairs, n_extra) = pair_queries(reference, candidate);
    let mut rep = ParityReport {
        rules: *rules,
        n_reference: reference.len(),
        n_candidate: candidate.len(),
        n_matched: pairs.len(),
        n_missing: reference.len() - pairs.len(),
        n_extra,
        n_expected_mismatch: 0,
        reference: Metrics::default(),
        candidate: Metrics::default(),
        pairs_compared: 0,
        score_violations: 0,
        max_abs_delta: 0.0,
        worst_ratio: 0.0,
        only_in_reference: 0,
        only_in_candidate: 0,
        membership_unexplained: 0,
        top1_identical: 0,
        top1_flips_allowed: 0,
        top1_clear_win_violations: 0,
        top5_identical: 0,
        details: Vec::new(),
        checks: Vec::new(),
    };
    let note = |rep: &mut ParityReport, msg: String| {
        if rep.details.len() < MAX_DETAILS {
            rep.details.push(msg);
        }
    };

    for &(ri, ci) in &pairs {
        let (rq, cq) = (&reference[ri], &candidate[ci]);
        let label = format!("{} [{}] `{}`", rq.category, rq.scheme, rq.keys);
        if rq.expected != cq.expected {
            rep.n_expected_mismatch += 1;
            note(
                &mut rep,
                format!("{label}: expected answers differ (different benchmark file?)"),
            );
        }

        // per-candidate scores over the texts both lists have
        let cand_by_text: HashMap<&str, f64> = {
            let mut m = HashMap::new();
            for c in &cq.cands {
                m.entry(c.text.as_str()).or_insert(c.score);
            }
            m
        };
        let ref_by_text: HashMap<&str, f64> = {
            let mut m = HashMap::new();
            for c in &rq.cands {
                m.entry(c.text.as_str()).or_insert(c.score);
            }
            m
        };
        for rc in &rq.cands {
            let tol = rules.score_tol(tokens.count(&rc.text));
            if let Some(&cs) = cand_by_text.get(rc.text.as_str()) {
                rep.pairs_compared += 1;
                let d = (cs - rc.score).abs();
                if d.is_nan() {
                    rep.score_violations += 1;
                    note(&mut rep, format!("{label}: `{}` has a NaN score", rc.text));
                    continue;
                }
                rep.max_abs_delta = rep.max_abs_delta.max(d);
                rep.worst_ratio = rep.worst_ratio.max(d / tol);
                if d > tol {
                    rep.score_violations += 1;
                    note(
                        &mut rep,
                        format!(
                            "{label}: `{}` score {:.5} vs reference {:.5} (|d| {d:.4} > tol \
                             {tol:.4})",
                            rc.text, cs, rc.score
                        ),
                    );
                }
            } else {
                rep.only_in_reference += 1;
                if !explained_by_cut(&cq.cands, rc.score, tol) {
                    rep.membership_unexplained += 1;
                }
            }
        }
        for cc in &cq.cands {
            if !ref_by_text.contains_key(cc.text.as_str()) {
                rep.only_in_candidate += 1;
                let tol = rules.score_tol(tokens.count(&cc.text));
                if !explained_by_cut(&rq.cands, cc.score, tol) {
                    rep.membership_unexplained += 1;
                }
            }
        }

        // Top-1 decision
        let (r1, c1) = (rq.cands.first(), cq.cands.first());
        if r1.map(|c| &c.text) == c1.map(|c| &c.text) {
            rep.top1_identical += 1;
        } else if let Some(top1) = r1 {
            let flip_margin = rules.score_tol(tokens.count(&top1.text))
                + rq.cands
                    .get(1)
                    .map_or(0.0, |t2| rules.score_tol(tokens.count(&t2.text)));
            let margin = rq
                .cands
                .get(1)
                .map_or(f64::INFINITY, |t2| top1.score - t2.score);
            if margin > flip_margin {
                rep.top1_clear_win_violations += 1;
                note(
                    &mut rep,
                    format!(
                        "{label}: Top-1 `{}` != reference `{}` although the reference margin \
                         {margin:.4} > flip margin {flip_margin:.4}",
                        c1.map_or("<none>", |c| c.text.as_str()),
                        top1.text
                    ),
                );
            } else {
                rep.top1_flips_allowed += 1;
            }
        }
        if rq.cands.len() == cq.cands.len()
            && rq
                .cands
                .iter()
                .zip(&cq.cands)
                .all(|(a, b)| a.text == b.text)
        {
            rep.top5_identical += 1;
        }
    }

    let matched_ref: Vec<&Query> = pairs.iter().map(|&(ri, _)| &reference[ri]).collect();
    let matched_cand: Vec<&Query> = pairs.iter().map(|&(_, ci)| &candidate[ci]).collect();
    rep.reference = Metrics::of(&matched_ref);
    rep.candidate = Metrics::of(&matched_cand);

    build_checks(&mut rep, rules);
    rep
}

#[allow(clippy::cast_precision_loss)]
fn build_checks(rep: &mut ParityReport, rules: &ParityRules) {
    let mut checks = Vec::new();
    let coverage_ok = rep.n_extra == 0
        && rep.n_expected_mismatch == 0
        && rep.n_matched > 0
        && (!rules.require_full_coverage || rep.n_missing == 0);
    checks.push(Check {
        name: "coverage",
        passed: coverage_ok,
        detail: format!(
            "{} of {} reference queries matched, {} missing{}, {} extra, {} with different \
             expected answers",
            rep.n_matched,
            rep.n_reference,
            rep.n_missing,
            if rules.require_full_coverage {
                ""
            } else {
                " (allowed: prefix run)"
            },
            rep.n_extra,
            rep.n_expected_mismatch
        ),
    });
    checks.push(Check {
        name: "candidate scores",
        passed: rep.score_violations == 0,
        detail: format!(
            "{} violations of max({}, 3 x {} x n_tokens) over {} pairs (worst |d|/tol {:.3})",
            rep.score_violations,
            rules.score_floor,
            rules.per_token,
            rep.pairs_compared,
            rep.worst_ratio
        ),
    });
    checks.push(Check {
        name: "top-1 clear wins",
        passed: rep.top1_clear_win_violations == 0,
        detail: format!(
            "{} queries lost a clear MLX win ({} near-tie flips allowed)",
            rep.top1_clear_win_violations, rep.top1_flips_allowed
        ),
    });
    let agreement = rep.top1_agreement();
    checks.push(Check {
        name: "top-1 agreement",
        passed: rep.n_matched > 0 && agreement >= rules.min_top1_agreement,
        detail: format!(
            "{:.3}% identical, gate >= {:.1}%",
            100.0 * agreement,
            100.0 * rules.min_top1_agreement
        ),
    });
    let (r, c) = (rep.reference, rep.candidate);
    let (d_acc, d_hit, d_mrr) = (c.acc1 - r.acc1, c.hit3 - r.hit3, 100.0 * (c.mrr - r.mrr));
    let tol = rules.metric_tol_points;
    checks.push(Check {
        name: "Acc@1 / Hit@3 / MRR",
        passed: rep.n_matched > 0 && d_acc.abs() <= tol && d_hit.abs() <= tol && d_mrr.abs() <= tol,
        detail: format!("deltas {d_acc:+.2} / {d_hit:+.2} / {d_mrr:+.2} points, gate within {tol}"),
    });
    rep.checks = checks;
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
mod tests {
    use super::*;

    /// A deterministic stand-in tokenizer: one token per two characters.
    fn tok(text: &str) -> usize {
        text.chars().count().div_ceil(2)
    }

    fn cand(text: &str, score: f64) -> Candidate {
        Candidate {
            text: text.to_owned(),
            score,
            lm: Some(score),
            chan: Some(0.0),
            exact: Some(true),
        }
    }

    /// `n` synthetic queries with five candidates each; query `i` has Top-1 margin
    /// `margins[i % margins.len()]` and the expected answer at rank 1 (every 7th query at rank 2).
    fn synthetic(n: usize, margins: &[f64]) -> Vec<Query> {
        (0..n)
            .map(|i| {
                let m = margins[i % margins.len()];
                let base = -10.0 - (i % 13) as f64;
                let texts: Vec<String> = (0..5).map(|r| format!("答案{i}号{r}")).collect();
                let scores = [
                    base,
                    base - m,
                    base - m - 3.0,
                    base - m - 5.0,
                    base - m - 8.0,
                ];
                Query {
                    category: "cat".into(),
                    scheme: "full".into(),
                    left_ctx: String::new(),
                    keys: format!("k{i}"),
                    expected: vec![texts[usize::from(i % 7 == 6)].clone()],
                    cands: texts.iter().zip(scores).map(|(t, s)| cand(t, s)).collect(),
                }
            })
            .collect()
    }

    fn judge(r: &[Query], c: &[Query]) -> ParityReport {
        judge_product_parity(r, c, &ParityRules::default(), &tok)
    }

    #[test]
    fn identical_dumps_pass_with_zero_deviation() {
        let r = synthetic(200, &[0.4, 3.0, 7.5]);
        let rep = judge(&r, &r);
        assert!(rep.passed(), "{rep}");
        assert_eq!(rep.n_matched, 200);
        assert_eq!(rep.pairs_compared, 1000);
        assert_eq!(rep.top1_identical, 200);
        assert_eq!(rep.top5_identical, 200);
        assert!(rep.max_abs_delta.abs() < f64::EPSILON);
        assert_eq!(rep.reference, rep.candidate);
        assert!(rep.reference.acc1 > 80.0);
    }

    #[test]
    fn scores_inside_the_tolerance_pass_and_outside_fail() {
        let r = synthetic(120, &[2.0]);
        let rules = ParityRules::default();
        // every candidate moves by 0.9 x its own tolerance, alternating sign
        let mut c = r.clone();
        for (qi, q) in c.iter_mut().enumerate() {
            for (ci, cd) in q.cands.iter_mut().enumerate() {
                let tol = rules.score_tol(tok(&cd.text));
                let sign = if (qi + ci) % 2 == 0 { 1.0 } else { -1.0 };
                cd.score += 0.9 * tol * sign;
            }
        }
        let rep = judge(&r, &c);
        assert_eq!(rep.score_violations, 0, "{rep}");
        assert!(rep.worst_ratio > 0.89 && rep.worst_ratio < 0.91);
        assert!(rep.passed(), "{rep}");

        // one candidate 1.01 x tolerance away
        let tol = rules.score_tol(tok(&c[5].cands[3].text));
        c[5].cands[3].score = r[5].cands[3].score + 1.01 * tol;
        let rep = judge(&r, &c);
        assert_eq!(rep.score_violations, 1);
        assert!(!rep.passed());
        assert!(rep.details.iter().any(|d| d.contains("k5")), "{rep}");
    }

    #[test]
    fn nan_scores_are_violations() {
        let r = synthetic(10, &[2.0]);
        let mut c = r.clone();
        c[2].cands[0].score = f64::NAN;
        let rep = judge(&r, &c);
        assert_eq!(rep.score_violations, 1);
        assert!(!rep.passed());
    }

    #[test]
    fn a_swapped_top1_fails_on_a_clear_win_and_is_tolerated_on_a_near_tie() {
        let r = synthetic(400, &[0.05, 3.0]); // even queries are near-ties, odd ones clear wins
        let swap = |q: &mut Query| {
            q.cands.swap(0, 1);
            // the scores travel with the texts, so the per-candidate rule alone cannot see it
        };
        // clear win (query 1: margin 3.0 > flip margin)
        let mut c = r.clone();
        swap(&mut c[1]);
        let rep = judge(&r, &c);
        assert_eq!(rep.score_violations, 0);
        assert_eq!(rep.top1_clear_win_violations, 1, "{rep}");
        assert!(!rep.passed());

        // near tie (query 0: margin 0.05 < flip margin): one flip is fine (399/400 >= 99.5%)
        let mut c = r.clone();
        swap(&mut c[0]);
        let rep = judge(&r, &c);
        assert_eq!(rep.top1_flips_allowed, 1);
        assert_eq!(rep.top1_clear_win_violations, 0);
        assert!(rep.passed(), "{rep}");
    }

    #[test]
    fn many_near_tie_flips_fail_the_99_5_percent_rule() {
        let r = synthetic(400, &[0.05]); // every query is a near-tie
        let mut c = r.clone();
        for q in c.iter_mut().take(3) {
            q.cands.swap(0, 1);
        }
        // 3 / 400 = 0.75 % of the queries differ
        let rep = judge(&r, &c);
        assert_eq!(rep.top1_clear_win_violations, 0);
        assert!(rep.top1_agreement() < MIN_TOP1_AGREEMENT);
        assert!(!rep.passed());
        assert!(
            rep.checks
                .iter()
                .any(|c| c.name == "top-1 agreement" && !c.passed),
            "{rep}"
        );
        // 2 / 400 = 0.5 % is exactly inside the gate
        let mut c = r.clone();
        for q in c.iter_mut().take(2) {
            q.cands.swap(0, 1);
        }
        let rep = judge(&r, &c);
        assert!(rep.top1_agreement() >= MIN_TOP1_AGREEMENT);
    }

    #[test]
    fn the_flip_margin_is_the_sum_of_both_tolerances() {
        // Top-1 has 2 tokens (tol 0.264), Top-2 has 20 tokens (tol 2.64): the gate's literal
        // `2 x tol(top1)` = 0.53 would demand an identical Top-1 at margin 1.0, the sum 2.9 does
        // not.
        let q = |scores: (f64, f64), swap: bool| {
            let mut cands = vec![
                cand("好的", scores.0),
                cand(&"很长的候选".repeat(4), scores.1),
            ];
            if swap {
                cands.swap(0, 1);
            }
            Query {
                category: "c".into(),
                scheme: "full".into(),
                left_ctx: String::new(),
                keys: "x".into(),
                expected: vec!["好的".into()],
                cands,
            }
        };
        let rules = ParityRules {
            min_top1_agreement: 0.0,
            ..ParityRules::default()
        };
        let (r, c) = (vec![q((-5.0, -6.0), false)], vec![q((-5.0, -6.0), true)]);
        let rep = judge_product_parity(&r, &c, &rules, &tok);
        assert_eq!(rep.top1_clear_win_violations, 0, "{rep}");
        assert_eq!(rep.top1_flips_allowed, 1);
        // a 10-nat margin is a clear win whatever the lengths
        let (r, c) = (vec![q((-5.0, -15.0), false)], vec![q((-5.0, -15.0), true)]);
        let rep = judge_product_parity(&r, &c, &rules, &tok);
        assert_eq!(rep.top1_clear_win_violations, 1, "{rep}");
    }

    #[test]
    fn a_single_candidate_list_is_a_clear_win() {
        let mut r = synthetic(5, &[2.0]);
        r[0].cands.truncate(1);
        let mut c = r.clone();
        c[0].cands[0].text = "别的".into();
        let rep = judge(&r, &c);
        assert_eq!(rep.top1_clear_win_violations, 1, "{rep}");
    }

    #[test]
    fn metric_deltas_beyond_0_3_points_fail() {
        // 1000 queries: expected answer at rank 1 for all but the swapped ones
        let r = synthetic(1000, &[0.05]); // near-ties, so swaps are not clear-win violations
        let rules = ParityRules {
            min_top1_agreement: 0.0, // isolate the metric rule
            ..ParityRules::default()
        };
        let mut c = r.clone();
        for q in c
            .iter_mut()
            .filter(|q| q.expected[0].ends_with('0'))
            .take(4)
        {
            q.cands.swap(0, 1); // 4 / 1000 = 0.4 points of Acc@1
        }
        let rep = judge_product_parity(&r, &c, &rules, &tok);
        assert!(
            (rep.reference.acc1 - rep.candidate.acc1 - 0.4).abs() < 1e-9,
            "{rep}"
        );
        assert!(
            rep.checks
                .iter()
                .any(|c| c.name == "Acc@1 / Hit@3 / MRR" && !c.passed),
            "{rep}"
        );
        // 2 swaps = 0.2 points: inside the gate
        let mut c = r.clone();
        for q in c
            .iter_mut()
            .filter(|q| q.expected[0].ends_with('0'))
            .take(2)
        {
            q.cands.swap(0, 1);
        }
        let rep = judge_product_parity(&r, &c, &rules, &tok);
        assert!(rep.passed(), "{rep}");
    }

    #[test]
    fn coverage_missing_extra_and_repeated_queries() {
        let r = synthetic(50, &[2.0]);
        let mut prefix = r[..30].to_vec();
        let rep = judge(&r, &prefix);
        assert_eq!((rep.n_matched, rep.n_missing, rep.n_extra), (30, 20, 0));
        assert!(!rep.passed());
        let rules = ParityRules {
            require_full_coverage: false,
            ..ParityRules::default()
        };
        let rep = judge_product_parity(&r, &prefix, &rules, &tok);
        assert!(
            rep.passed(),
            "a prefix run is judged on the matched queries: {rep}"
        );
        assert_eq!(rep.reference.n, 30);

        prefix.push(Query {
            keys: "not-in-the-reference".into(),
            ..r[0].clone()
        });
        let rep = judge_product_parity(&r, &prefix, &rules, &tok);
        assert_eq!(rep.n_extra, 1);
        assert!(!rep.passed());

        // a repeated key pairs occurrence by occurrence
        let mut rep_r = vec![r[0].clone(), r[0].clone()];
        rep_r[1].cands[0].score -= 0.5;
        let mut rep_c = rep_r.clone();
        rep_c[1].cands[0].score += 0.04;
        let rep = judge(&rep_r, &rep_c);
        assert_eq!(rep.n_matched, 2);
        assert!((rep.max_abs_delta - 0.04).abs() < 1e-9, "{rep}");
        // swapping the order of the repeated records must be detected as a difference
        rep_c.swap(0, 1);
        let rep = judge(&rep_r, &rep_c);
        assert!(rep.max_abs_delta > 0.4, "{rep}");
    }

    #[test]
    fn different_benchmark_files_are_rejected() {
        let r = synthetic(10, &[2.0]);
        let mut c = r.clone();
        c[3].expected = vec!["另一个答案".into()];
        let rep = judge(&r, &c);
        assert_eq!(rep.n_expected_mismatch, 1);
        assert!(!rep.passed());
    }

    #[test]
    fn candidates_at_the_cut_are_explained_and_far_ones_are_reported() {
        let r = synthetic(4, &[2.0]);
        // the 5th place changes: the reference's 5th text is replaced by a candle text whose score
        // is within tolerance of the cut -> explained
        let mut c = r.clone();
        c[0].cands[4].text = "新的第五名".into();
        let rep = judge(&r, &c);
        assert_eq!((rep.only_in_reference, rep.only_in_candidate), (1, 1));
        assert_eq!(rep.membership_unexplained, 0, "{rep}");
        // a text the reference ranked 2nd vanishes from the candle list: not explained by the cut
        let mut c = r.clone();
        c[1].cands[1].text = "凭空出现".into();
        let rep = judge(&r, &c);
        assert!(rep.membership_unexplained >= 1, "{rep}");
        assert!(
            rep.passed(),
            "membership differences are informational, not gated: {rep}"
        );
    }

    #[test]
    fn dump_round_trips_and_rejects_malformed_lines() {
        let r = synthetic(20, &[1.0, 2.0]);
        let text = to_jsonl(&r);
        let back = parse_dump(&text).unwrap();
        assert_eq!(back.len(), r.len());
        assert_eq!(back[3].keys, r[3].keys);
        assert_eq!(back[3].expected, r[3].expected);
        assert!((back[3].cands[2].score - r[3].cands[2].score).abs() < 1e-5);
        assert!(parse_dump("{\"cands\":[{\"text\":\"a\"}]}\n").is_err());
        assert!(parse_dump("not json\n").is_err());
        assert!(parse_dump("{\"keys\":\"a\"}\n").is_err());
        assert_eq!(parse_dump("\n\n").unwrap().len(), 0);
        // the non-neural dump path only has text + score
        let min =
            parse_dump("{\"keys\":\"a\",\"cands\":[{\"text\":\"x\",\"score\":-1.5}]}\n").unwrap();
        assert_eq!(min[0].cands[0].lm, None);
    }

    #[test]
    fn compact_vocab_counts_like_the_greedy_longest_match_tokenizer() {
        let v =
            CompactVocab::from_tokens(&["<bos>", "<unk>", "今天", "天气", "天", "气", "很", "好"]);
        assert_eq!(v.count("今天天气很好"), 4); // 今天 | 天气 | 很 | 好
        assert_eq!(v.count("天气"), 1);
        assert_eq!(v.count(" 天 气 "), 2); // whitespace is skipped
        assert_eq!(v.count("今天ab"), 3); // unknown characters are one token each
        assert_eq!(v.count(""), 0);
        // the closure form is accepted too
        let f = |t: &str| t.len();
        assert_eq!(TokenCounter::count(&f, "abc"), 3);
    }

    #[test]
    fn score_tolerance_is_the_gate_formula() {
        let r = ParityRules::default();
        assert!((r.score_tol(0) - 0.06).abs() < 1e-12);
        assert!((r.score_tol(1) - 0.132).abs() < 1e-12);
        assert!((r.score_tol(10) - 1.32).abs() < 1e-12);
    }
}
