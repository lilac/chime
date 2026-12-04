//! Token-id equality with the near-tie rule, and character error rate: the judging primitives of
//! the voice and rewrite harnesses (`golden/voice`).
//!
//! # The near-tie rule
//!
//! Two correct engines can decode different greedy ids only where the model is undecided. The voice
//! tolerances (`golden/voice/tolerances.json`, `rules.parity`) turn that into a rule on the golden
//! run's own top-k list: with `tol_lp` the measured log-prob error of the decoder (`0.1834` nats
//! for the ASR decoder, `0.2051` for the rewrite model with `LoRA`, `2.556` without), the candidate
//! id MUST equal the golden id when the golden Top-1/Top-2 margin exceeds `2 * tol_lp`, and may be
//! any id within `2 * tol_lp` of the golden top otherwise. That per-step decision is
//! [`crate::judge_top1`]; [`judge_token_ids`] applies it along a free-running greedy sequence and
//! [`judge_argmax_rows`] along a teacher-forced one.
//!
//! After a legitimate divergence the two runs continue from different prefixes, so a free-running
//! comparison stops there ([`TokenVerdict::NearTieDivergence`]); to compare whole sequences despite
//! near-ties, teacher-force the golden ids and judge the per-row argmax with [`judge_argmax_rows`].
//!
//! # Character error rate
//!
//! [`cer_exact`] and [`cer_norm`] are the two scores of `golden/voice/transcripts.json`
//! (`oracle/voice/make_transcripts.py`): Levenshtein distance over characters divided by the length
//! of the reference, exact (punctuation and spaces count) or after dropping whitespace, punctuation
//! and symbols and lower-casing. The normalization approximates Python's NFKC + unicode category
//! filter with the full-width ASCII fold and the `char` predicates of `std`; it reproduces every
//! number of `transcripts.json` (checked by the fixture tests of this crate).

use crate::{Result, judge_top1};

/// The golden run's top-k list at one decoding step (log-probs sorted descending, ties by lower
/// id).
#[derive(Clone, Copy, Debug)]
pub struct GoldenStep<'a> {
    /// Token ids of the golden top-k, best first.
    pub ids: &'a [i32],
    /// Their log-probs.
    pub lp: &'a [f32],
}

/// How a candidate id sequence relates to the golden one.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TokenVerdict {
    /// Every id (and the stop) is equal.
    Identical,
    /// The sequences first differ at `step`, where the golden run was a near-tie and the
    /// candidate's id is within the tolerance of the golden top: nothing after it is comparable.
    NearTieDivergence {
        /// Zero-based decoding step of the divergence.
        step: usize,
    },
}

/// Judges a free-running greedy id sequence `got` against the golden `golden` ids.
///
/// `steps` are the golden top-k lists of every decoding row, `golden.len() + 1` of them (the last
/// row is the one that predicted the stop token, `stop_id`). A sequence that ends is treated as
/// emitting `stop_id` at the row after its last id.
///
/// # Errors
///
/// Returns a message naming the first step where the ids differ although the golden margin was
/// larger than `2 * tol_lp` (or the candidate's id is further than that from the golden top), or
/// when `steps` is inconsistent with `golden`.
pub fn judge_token_ids(
    what: &str,
    got: &[i32],
    golden: &[i32],
    steps: &[GoldenStep<'_>],
    stop_id: i32,
    tol_lp: f64,
) -> Result<TokenVerdict> {
    if steps.len() != golden.len() + 1 {
        return Err(format!(
            "{what}: {} golden rows for {} golden ids (expected one more row than ids)",
            steps.len(),
            golden.len()
        ));
    }
    for (r, (&g, step)) in golden.iter().zip(steps).enumerate() {
        if step.ids.first() != Some(&g) {
            return Err(format!(
                "{what}: golden row {r} has argmax {:?} but the golden id is {g}",
                step.ids.first()
            ));
        }
    }
    for r in 0..got.len().max(golden.len()) {
        let g = golden.get(r).copied().unwrap_or(stop_id);
        let c = got.get(r).copied().unwrap_or(stop_id);
        if c != g {
            let step = steps.get(r).ok_or_else(|| {
                format!("{what} step {r}: the candidate runs on past the golden stop row")
            })?;
            judge_top1(&format!("{what} step {r}"), c, step.ids, step.lp, tol_lp)?;
            return Ok(TokenVerdict::NearTieDivergence { step: r });
        }
    }
    Ok(TokenVerdict::Identical)
}

/// Judges the per-row argmax `got_rows` of a candidate that was teacher-forced along the golden
/// ids, one id per golden row. Returns the number of rows where the id differs inside the
/// near-tie rule.
///
/// # Errors
///
/// Returns a message for the first row that violates the rule or when the row counts differ.
pub fn judge_argmax_rows(
    what: &str,
    got_rows: &[i32],
    steps: &[GoldenStep<'_>],
    tol_lp: f64,
) -> Result<usize> {
    if got_rows.len() != steps.len() {
        return Err(format!(
            "{what}: {} candidate rows for {} golden rows",
            got_rows.len(),
            steps.len()
        ));
    }
    let mut near_ties = 0;
    for (r, (&c, step)) in got_rows.iter().zip(steps).enumerate() {
        judge_top1(&format!("{what} row {r}"), c, step.ids, step.lp, tol_lp)?;
        near_ties += usize::from(step.ids.first() != Some(&c));
    }
    Ok(near_ties)
}

/// Levenshtein distance between two sequences (insert, delete, substitute all cost 1).
#[must_use]
pub fn levenshtein<T: PartialEq>(a: &[T], b: &[T]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + usize::from(ca != cb));
        }
        prev = cur;
    }
    prev[b.len()]
}

#[allow(clippy::cast_precision_loss)]
fn rate(reference: &[char], hypothesis: &[char]) -> Option<f64> {
    if reference.is_empty() {
        return None;
    }
    Some(levenshtein(reference, hypothesis) as f64 / reference.len() as f64)
}

/// Character error rate with punctuation and spaces counting (`cer_exact` of `transcripts.json`);
/// `None` when the reference is empty.
#[must_use]
pub fn cer_exact(reference: &str, hypothesis: &str) -> Option<f64> {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    rate(&r, &h)
}

/// Character error rate after [`normalize_for_cer`] on both sides (`cer_norm`); `None` when the
/// normalized reference is empty.
#[must_use]
pub fn cer_norm(reference: &str, hypothesis: &str) -> Option<f64> {
    let r: Vec<char> = normalize_for_cer(reference).chars().collect();
    let h: Vec<char> = normalize_for_cer(hypothesis).chars().collect();
    rate(&r, &h)
}

/// Drops whitespace, punctuation and symbols, folds full-width ASCII, lower-cases: letters, digits
/// and CJK ideographs stay.
#[must_use]
pub fn normalize_for_cer(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        // NFKC folds the full-width ASCII block (U+FF01..U+FF5E) and the ideographic space.
        let ch = match ch {
            '\u{FF01}'..='\u{FF5E}' => char::from_u32(u32::from(ch) - 0xFEE0).unwrap_or(ch),
            '\u{3000}' => ' ',
            _ => ch,
        };
        if ch.is_alphanumeric() {
            out.extend(ch.to_lowercase());
        }
    }
    out
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]
mod tests {
    use super::*;

    const TOL: f64 = 0.1834;
    const STOP: i32 = 99;

    /// Golden run of ids [10, 11, 12] followed by the stop row. Row 1 is a near-tie (margin 0.1 <
    /// 2 * TOL) between 11 and 15, row 2 a clear win (margin 5).
    struct Fixture {
        ids: Vec<Vec<i32>>,
        lp: Vec<Vec<f32>>,
    }

    fn fixture() -> Fixture {
        Fixture {
            ids: vec![
                vec![10, 3, 4],
                vec![11, 15, 5],
                vec![12, 6, 7],
                vec![STOP, 8, 9],
            ],
            lp: vec![
                vec![-0.1, -3.0, -4.0],
                vec![-0.5, -0.6, -4.0],
                vec![-0.2, -5.2, -6.0],
                vec![-0.1, -4.0, -5.0],
            ],
        }
    }

    fn steps(f: &Fixture) -> Vec<GoldenStep<'_>> {
        f.ids
            .iter()
            .zip(&f.lp)
            .map(|(ids, lp)| GoldenStep { ids, lp })
            .collect()
    }

    #[test]
    fn identical_sequences_are_identical() {
        let f = fixture();
        let v = judge_token_ids("t", &[10, 11, 12], &[10, 11, 12], &steps(&f), STOP, TOL).unwrap();
        assert_eq!(v, TokenVerdict::Identical);
    }

    #[test]
    fn a_divergence_at_a_near_tie_is_allowed_and_stops_the_comparison() {
        let f = fixture();
        // row 1: golden 11 vs candidate 15, margin 0.1 <= 0.37 and 15 is within 2 tol of the top
        let v =
            judge_token_ids("t", &[10, 15, 77, 78], &[10, 11, 12], &steps(&f), STOP, TOL).unwrap();
        assert_eq!(v, TokenVerdict::NearTieDivergence { step: 1 });
    }

    #[test]
    fn a_divergence_at_a_clear_win_is_rejected() {
        let f = fixture();
        let e =
            judge_token_ids("t", &[10, 11, 6], &[10, 11, 12], &steps(&f), STOP, TOL).unwrap_err();
        assert!(e.contains("step 2"), "{e}");
        // the candidate id must also be inside the near-tie window: 5 is 0.1 below... but 77 is not
        // listed
        let e = judge_token_ids("t", &[10, 77], &[10, 11, 12], &steps(&f), STOP, TOL).unwrap_err();
        assert!(e.contains("step 1"), "{e}");
    }

    #[test]
    fn stopping_early_or_late_is_judged_as_a_divergence_at_the_stop_row() {
        let f = fixture();
        // the candidate stops after two ids: at row 2 it emits STOP, the golden emits 12 with
        // margin 5
        let e = judge_token_ids("t", &[10, 11], &[10, 11, 12], &steps(&f), STOP, TOL).unwrap_err();
        assert!(e.contains("step 2"), "{e}");
        // the candidate runs on past the golden stop: row 3's margin is 3.9, a clear win for STOP
        let e = judge_token_ids("t", &[10, 11, 12, 8], &[10, 11, 12], &steps(&f), STOP, TOL)
            .unwrap_err();
        assert!(e.contains("step 3"), "{e}");
        // near-tie stop: make the terminal row undecided between STOP and 8
        let mut f2 = fixture();
        f2.lp[3] = vec![-0.1, -0.2, -5.0];
        let v =
            judge_token_ids("t", &[10, 11, 12, 8], &[10, 11, 12], &steps(&f2), STOP, TOL).unwrap();
        assert_eq!(v, TokenVerdict::NearTieDivergence { step: 3 });
    }

    #[test]
    fn inconsistent_golden_data_is_an_error_not_a_pass() {
        let f = fixture();
        let s = steps(&f);
        assert!(judge_token_ids("t", &[10], &[10, 11, 12], &s[..3], STOP, TOL).is_err());
        assert!(judge_token_ids("t", &[10, 11, 12], &[10, 12, 11], &s, STOP, TOL).is_err());
    }

    #[test]
    fn teacher_forced_rows_count_the_near_ties() {
        let f = fixture();
        let s = steps(&f);
        assert_eq!(
            judge_argmax_rows("t", &[10, 11, 12, STOP], &s, TOL).unwrap(),
            0
        );
        assert_eq!(
            judge_argmax_rows("t", &[10, 15, 12, STOP], &s, TOL).unwrap(),
            1
        );
        assert!(judge_argmax_rows("t", &[10, 11, 6, STOP], &s, TOL).is_err());
        assert!(judge_argmax_rows("t", &[10, 11, 12], &s, TOL).is_err());
    }

    #[test]
    fn levenshtein_basics() {
        assert_eq!(levenshtein(&['a', 'b', 'c'], &['a', 'b', 'c']), 0);
        assert_eq!(levenshtein(&['a', 'b', 'c'], &['a', 'c']), 1);
        assert_eq!(levenshtein(&['k', 'i', 't'], &['s', 'i', 't', 's']), 2);
        assert_eq!(levenshtein::<char>(&[], &['a', 'b']), 2);
        assert_eq!(levenshtein::<char>(&[], &[]), 0);
    }

    #[test]
    fn cer_matches_the_oracle_definition() {
        assert_eq!(cer_exact("我知道了。", "我知道了。"), Some(0.0));
        // one substituted character out of five
        assert_eq!(cer_exact("我知道了。", "我知到了。"), Some(0.2));
        // punctuation counts in the exact score, not in the normalized one
        assert_eq!(cer_exact("我知道了。", "我知道了"), Some(0.2));
        assert_eq!(cer_norm("我知道了。", "我知道了"), Some(0.0));
        // spaces, case and full-width letters are folded
        assert_eq!(
            cer_norm("帮我 review 一下 PR", "帮我review一下pr"),
            Some(0.0)
        );
        assert_eq!(cer_norm("ＡＢＣ，１２３", "abc123"), Some(0.0));
        // no reference text: no rate
        assert_eq!(cer_exact("", "abc"), None);
        assert_eq!(cer_norm("，。", "abc"), None);
        // an empty hypothesis is a 100% error
        assert_eq!(cer_exact("你好", ""), Some(1.0));
    }
}
