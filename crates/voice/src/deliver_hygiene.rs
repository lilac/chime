//! Composable zero-copy (`Cow<str>`) deterministic hygiene pipeline for Pass 2 `mode: deliver`
//! transcripts and rolling-chunk stitch boundaries.
//!
//! Each transform returns `Cow::Borrowed` when its fast-path guard sees no matching pattern,
//! avoiding intermediate heap allocations on clean utterances.

use std::{
    borrow::Cow,
    sync::atomic::{AtomicU64, Ordering},
};

use crate::postprocess::zh_digit_value;

/// Process-lifetime trigger counters for every graduating scaffold in `deliver_hygiene`
/// (`clade:RFC-64` M3.5). When a scaffold's trigger rate drops below `0.5%` on
/// `tools/voice_real_audio_eval.py` (`N >= 150`), it meets its retirement criterion.
#[derive(Debug, Default)]
struct ScaffoldCounters {
    total_calls: AtomicU64,
    alnum_codes: AtomicU64,
    spoken_hyphen: AtomicU64,
    filler_pairs: AtomicU64,
    asymmetric_fillers: AtomicU64,
    ascii_fillers: AtomicU64,
    dangling_conj: AtomicU64,
    double_punct: AtomicU64,
}

static SCAFFOLD_COUNTERS: ScaffoldCounters = ScaffoldCounters {
    total_calls: AtomicU64::new(0),
    alnum_codes: AtomicU64::new(0),
    spoken_hyphen: AtomicU64::new(0),
    filler_pairs: AtomicU64::new(0),
    asymmetric_fillers: AtomicU64::new(0),
    ascii_fillers: AtomicU64::new(0),
    dangling_conj: AtomicU64::new(0),
    double_punct: AtomicU64::new(0),
};

/// Point-in-time snapshot of scaffold trigger counts for `stage_trace` observability (`M3.5`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ScaffoldTriggerSnapshot {
    /// Total utterances passed through [`clean_deliver_residual_artifacts`].
    pub total_calls: u64,
    /// Triggers of `normalize_context_free_alphanumeric_codes`.
    pub alnum_codes: u64,
    /// Triggers of `normalize_spoken_hyphen_identifiers`.
    pub spoken_hyphen: u64,
    /// Triggers of `clean_residual_conjunction_and_filler_pairs`.
    pub filler_pairs: u64,
    /// Triggers of `strip_asymmetric_mid_phrase_fillers`.
    pub asymmetric_fillers: u64,
    /// Triggers of `strip_ascii_adjacent_fillers`.
    pub ascii_fillers: u64,
    /// Triggers of `fix_dangling_conjunction_and_leading_fillers`.
    pub dangling_conj: u64,
    /// Triggers of permanent invariant `collapse_impossible_double_punctuation`.
    pub double_punct: u64,
}

/// Returns the cumulative scaffold trigger snapshot for this worker process.
#[must_use]
pub fn scaffold_trigger_snapshot() -> ScaffoldTriggerSnapshot {
    ScaffoldTriggerSnapshot {
        total_calls: SCAFFOLD_COUNTERS.total_calls.load(Ordering::Relaxed),
        alnum_codes: SCAFFOLD_COUNTERS.alnum_codes.load(Ordering::Relaxed),
        spoken_hyphen: SCAFFOLD_COUNTERS.spoken_hyphen.load(Ordering::Relaxed),
        filler_pairs: SCAFFOLD_COUNTERS.filler_pairs.load(Ordering::Relaxed),
        asymmetric_fillers: SCAFFOLD_COUNTERS.asymmetric_fillers.load(Ordering::Relaxed),
        ascii_fillers: SCAFFOLD_COUNTERS.ascii_fillers.load(Ordering::Relaxed),
        dangling_conj: SCAFFOLD_COUNTERS.dangling_conj.load(Ordering::Relaxed),
        double_punct: SCAFFOLD_COUNTERS.double_punct.load(Ordering::Relaxed),
    }
}

/// A single composable text transform in the Pass 2 deliver hygiene pipeline.
type TextStep = (fn(&str) -> Cow<'_, str>, &'static AtomicU64);

/// Composes a slice of [`TextStep`] transforms with zero-copy `Cow::Borrowed` pass-through while
/// incrementing each step's trigger counter whenever it mutates the transcript.
fn run_pipeline<'a>(input: &'a str, steps: &[TextStep]) -> Cow<'a, str> {
    let mut cur = Cow::Borrowed(input);
    for &(step, counter) in steps {
        match cur {
            Cow::Borrowed(s) => {
                let next = step(s);
                if matches!(next, Cow::Owned(_)) && next.as_ref() != s {
                    counter.fetch_add(1, Ordering::Relaxed);
                }
                cur = next;
            }
            Cow::Owned(ref s) => {
                if let Cow::Owned(next) = step(s)
                    && next != *s
                {
                    counter.fetch_add(1, Ordering::Relaxed);
                    cur = Cow::Owned(next);
                }
            }
        }
    }
    cur
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 10+ Mode H / M | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]` Lightweight deterministic hygiene pass after Pass 2 `deliver_text` that
/// repairs only indisputable residual artifacts (stray hesitation clusters `,嗯,` / `,呃,` and
/// asymmetric `,呃<text>`, weak-pause fake periods around coordinating conjunctions, spoken-hyphen
/// ASCII crate/identifier names, and context-free `[A-Z]+中文数字` codes) without altering
/// substantive wording.
#[must_use]
pub fn clean_deliver_residual_artifacts(text: &str) -> String {
    let steps: [TextStep; 7] = [
        (
            normalize_context_free_alphanumeric_codes,
            &SCAFFOLD_COUNTERS.alnum_codes,
        ),
        (
            normalize_spoken_hyphen_identifiers,
            &SCAFFOLD_COUNTERS.spoken_hyphen,
        ),
        (
            clean_residual_conjunction_and_filler_pairs,
            &SCAFFOLD_COUNTERS.filler_pairs,
        ),
        (
            strip_asymmetric_mid_phrase_fillers,
            &SCAFFOLD_COUNTERS.asymmetric_fillers,
        ),
        (
            strip_ascii_adjacent_fillers,
            &SCAFFOLD_COUNTERS.ascii_fillers,
        ),
        (
            fix_dangling_conjunction_and_leading_fillers,
            &SCAFFOLD_COUNTERS.dangling_conj,
        ),
        (
            collapse_impossible_double_punctuation,
            &SCAFFOLD_COUNTERS.double_punct,
        ),
    ];
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    SCAFFOLD_COUNTERS
        .total_calls
        .fetch_add(1, Ordering::Relaxed);
    run_pipeline(trimmed, &steps).into_owned()
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Rolling-chunk stitch invariant: when a >36 s continuous dictation rolls an intermediate
/// audio chunk mid-sentence, Qwen3-ASR often appends a synthetic period (`。`) because the cut
/// audio ends abruptly. Strip that synthetic period when the chunk ends on an incomplete phrase
/// modifier (`我其实并不。`, `然后再根据一款。`, `中文表达的。`) or downgrade trailing
/// conjunctions (`但是。` -> `但是，`) so the next chunk stitches seamlessly.
#[must_use]
pub fn strip_rolling_chunk_mid_phrase_period(text: &str) -> String {
    const TRAILING_CONJUNCTIONS: &[&str] = &[
        "但是",
        "而且",
        "不过",
        "因为",
        "所以",
        "如果",
        "虽然",
        "或者",
        "包括",
        "并且",
        "以及",
        "然后",
        "同时",
        "就是",
        "尤其是",
        "比如",
        "例如",
    ];
    const INCOMPLETE_MODIFIERS: &[char] = &[
        '的', '地', '得', '不', '很', '更', '最', '款', '个', '种', '把', '被', '将', '和', '与',
        '跟', '从', '在', '对', '让', '给', '向', '用', '按', '为', '于', '这', '那',
    ];
    let trimmed = text.trim();
    let Some(stem) = trimmed.strip_suffix('。') else {
        return trimmed.to_string();
    };
    if TRAILING_CONJUNCTIONS.iter().any(|c| stem.ends_with(c)) {
        return format!("{stem}，");
    }
    if stem
        .chars()
        .last()
        .is_some_and(|c| INCOMPLETE_MODIFIERS.contains(&c))
    {
        return stem.to_string();
    }
    trimmed.to_string()
}

/// Parses a short Chinese cardinal numeral (`零`..`九千九百九十九`) into its ASCII decimal value,
/// sharing [`zh_digit_value`] with `postprocess`.
fn parse_zh_cardinal_int(s: &str) -> Option<u32> {
    if s.is_empty() {
        return None;
    }
    let digit_val = |c: char| -> Option<u32> {
        if c == '两' {
            Some(2)
        } else {
            zh_digit_value(c)
        }
    };
    // Spoken digit-by-digit sequence (`四零九零` -> `4090`, `二零二六` -> `2026`).
    if s.chars().all(|c| digit_val(c).is_some()) {
        let mut acc = 0u32;
        for c in s.chars() {
            acc = acc.checked_mul(10)?.checked_add(digit_val(c)?)?;
        }
        return Some(acc);
    }
    // Standard Chinese positional cardinal (`十`, `十五`, `一百`, `两百`, `三百五十`).
    let mut total = 0u32;
    let mut cur = 0u32;
    let mut saw_unit = false;
    for c in s.chars() {
        if let Some(d) = digit_val(c) {
            cur = d;
        } else {
            let mult = match c {
                '十' => 10,
                '百' => 100,
                '千' => 1000,
                _ => return None,
            };
            let factor = if cur == 0 && mult == 10 && !saw_unit {
                1
            } else {
                cur
            };
            total = total.checked_add(factor.checked_mul(mult)?)?;
            cur = 0;
            saw_unit = true;
        }
    }
    total.checked_add(cur)
}

const ZH_NUM_CHARS: &str = "零〇一二两三四五六七八九十百千";
/// Classifiers / idiomatic collocations that follow natural Chinese `一` (`AI一般`, `UI一个`,
/// `GPU一直`, `API一下`, `A一个`) and must NOT be converted to Arabic digit `1`.
const SINGLE_YI_COLLOCATIONS: &[char] = &[
    '个', '下', '点', '般', '直', '起', '样', '种', '次', '些', '遍', '段', '句', '条', '张', '步',
    '层', '边', '会', '定', '套', '版', '轮', '波', '批', '堆', '群', '排', '串', '组', '块', '片',
    '份', '页', '行', '列', '位', '名', '人', '年', '月', '日', '天', '周', '秒', '分', '时', '倍',
    '半', '成', '共', '统', '齐', '并', '再', '度', '致', '贯', '律', '体', '览', '键', '站', '刀',
    '手', '旁', '侧', '头', '端', '角', '台', '把', '切',
];

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 10+ Mode M2 | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]` Single source of truth for context-free alphanumeric hardware/model/version
/// codes (`P零 -> P0`, `G四 -> G4`, `H一百 -> H100`, `A一百 -> A100`, `Wave九 -> Wave 9`,
/// `Qwen三 -> Qwen3`), shared across `postprocess` and `deliver_hygiene`.
pub(crate) fn normalize_context_free_alphanumeric_codes(text: &str) -> Cow<'_, str> {
    if !text.bytes().any(|b| b.is_ascii_alphabetic())
        || !text.chars().any(|c| ZH_NUM_CHARS.contains(c))
    {
        return Cow::Borrowed(text);
    }
    let after_named = normalize_named_prefix_codes(text);
    match after_named {
        Cow::Borrowed(s) => normalize_single_letter_codes(s),
        Cow::Owned(s) => match normalize_single_letter_codes(&s) {
            Cow::Borrowed(_) => Cow::Owned(s),
            Cow::Owned(final_s) => Cow::Owned(final_s),
        },
    }
}

fn normalize_named_prefix_codes(text: &str) -> Cow<'_, str> {
    const NAMED_PREFIXES: &[(&str, &str)] = &[
        ("Wave", " "),
        ("Lasso", " "),
        ("Pass", " "),
        ("Llama", " "),
        ("Claude", " "),
        ("Gemini", " "),
        ("Qwen", ""),
        ("GPT", "-"),
    ];
    let mut work = Cow::Borrowed(text);
    for &(prefix, sep) in NAMED_PREFIXES {
        let cur: &str = &work;
        let prefix_len = prefix.len();
        let bytes = cur.as_bytes();
        let mut rebuilt = String::new();
        let mut cursor = 0usize;
        let mut step_changed = false;
        while cursor + prefix_len <= bytes.len() {
            let Some(start) = (cursor..=bytes.len() - prefix_len).find(|&pos| {
                bytes[pos..pos + prefix_len].eq_ignore_ascii_case(prefix.as_bytes())
                    && !(pos > 0 && bytes[pos - 1].is_ascii_alphanumeric())
            }) else {
                break;
            };
            let after_idx = start + prefix_len;
            let rest_raw = &cur[after_idx..];
            let space_len = usize::from(rest_raw.starts_with(' '));
            let rest = &rest_raw[space_len..];
            let num_len: usize = rest
                .chars()
                .take_while(|&c| ZH_NUM_CHARS.contains(c))
                .map(char::len_utf8)
                .sum();
            if num_len > 0
                && let Some(val) = parse_zh_cardinal_int(&rest[..num_len])
            {
                let next_ch = rest[num_len..].chars().next();
                let skip_one_cls = &rest[..num_len] == "一"
                    && next_ch.is_some_and(|c| SINGLE_YI_COLLOCATIONS.contains(&c));
                let followed_by_dot = next_ch == Some('点');
                if !skip_one_cls && !followed_by_dot {
                    if !step_changed {
                        rebuilt.reserve(cur.len());
                        step_changed = true;
                    }
                    rebuilt.push_str(&cur[cursor..start]);
                    rebuilt.push_str(prefix);
                    rebuilt.push_str(sep);
                    rebuilt.push_str(&val.to_string());
                    cursor = after_idx + space_len + num_len;
                    continue;
                }
            }
            if step_changed {
                rebuilt.push_str(&cur[cursor..after_idx]);
            }
            cursor = after_idx;
        }
        if step_changed {
            rebuilt.push_str(&cur[cursor..]);
            work = Cow::Owned(rebuilt);
        }
    }
    work
}

fn normalize_single_letter_codes(text: &str) -> Cow<'_, str> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut changed = false;
    while i < chars.len() {
        let ch = chars[i];
        let prev_is_ascii_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        if ch.is_ascii_uppercase() && !prev_is_ascii_alnum && i + 1 < chars.len() {
            let mut j = i + 1;
            while j < chars.len() && ZH_NUM_CHARS.contains(chars[j]) {
                j += 1;
            }
            if j > i + 1 {
                let zh_num: String = chars[i + 1..j].iter().collect();
                let next_ch = chars.get(j).copied();
                let skip_one_cls =
                    zh_num == "一" && next_ch.is_some_and(|c| SINGLE_YI_COLLOCATIONS.contains(&c));
                let followed_by_dot = next_ch == Some('点');
                if !skip_one_cls
                    && !followed_by_dot
                    && let Some(val) = parse_zh_cardinal_int(&zh_num)
                {
                    out.push(ch);
                    out.push_str(&val.to_string());
                    i = j;
                    changed = true;
                    continue;
                }
            }
        }
        out.push(ch);
        i += 1;
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(text)
    }
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 12 Mode M3 | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]` Normalizes unambiguous spoken Chinese hyphen (`杠` / `横杠`) joining ASCII
/// identifiers (`Decision杠R S` -> `decision-rs`, `index杠tts杠R S` -> `index-tts-rs`, `colab杠ctl`
/// -> `colab-ctl`, `Qwen3杠ASR` -> `Qwen3-ASR`).
fn normalize_spoken_hyphen_identifiers(text: &str) -> Cow<'_, str> {
    if !text.contains('杠') {
        return Cow::Borrowed(text);
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut i = 0usize;
    let mut changed = false;
    while i < chars.len() {
        let is_heng_gang = i + 1 < chars.len() && chars[i] == '横' && chars[i + 1] == '杠';
        let is_gang = chars[i] == '杠';
        if is_heng_gang || is_gang {
            let gang_len = if is_heng_gang { 2 } else { 1 };
            let after_gang = i + gang_len;
            let right_idx = if after_gang < chars.len() && chars[after_gang] == ' ' {
                after_gang + 1
            } else {
                after_gang
            };
            let trimmed_out = out.trim_end_matches(' ');
            let left_is_ascii = trimmed_out
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric());
            let right_is_ascii =
                right_idx < chars.len() && chars[right_idx].is_ascii_alphanumeric();
            if left_is_ascii && right_is_ascii {
                changed = true;
                if out.ends_with(' ') {
                    out.pop();
                }
                if let Some((ext, next_i)) = match_pkg_extension(&chars, right_idx) {
                    let stem_start = out
                        .rfind(|c: char| !(c.is_ascii_alphanumeric() || c == '-' || c == '_'))
                        .map_or(0, |idx| {
                            idx + out[idx..].chars().next().map_or(0, char::len_utf8)
                        });
                    let lowered_stem = out[stem_start..].to_ascii_lowercase();
                    out.truncate(stem_start);
                    out.push_str(&lowered_stem);
                    out.push('-');
                    out.push_str(ext);
                    i = next_i;
                    continue;
                }
                out.push('-');
                i = right_idx;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(text)
    }
}

fn match_pkg_extension(chars: &[char], right_idx: usize) -> Option<(&'static str, usize)> {
    for &(c1, c2, ext) in &[
        ('r', 's', "rs"),
        ('j', 's', "js"),
        ('t', 's', "ts"),
        ('p', 'y', "py"),
    ] {
        // Spaced letters (`R S` / `r s`).
        if right_idx + 2 < chars.len()
            && chars[right_idx].to_ascii_lowercase() == c1
            && chars[right_idx + 1] == ' '
            && chars[right_idx + 2].to_ascii_lowercase() == c2
            && !chars
                .get(right_idx + 3)
                .is_some_and(char::is_ascii_alphanumeric)
        {
            return Some((ext, right_idx + 3));
        }
        // Unspaced letters (`RS` / `rs`).
        if right_idx + 1 < chars.len()
            && chars[right_idx].to_ascii_lowercase() == c1
            && chars[right_idx + 1].to_ascii_lowercase() == c2
            && !chars
                .get(right_idx + 2)
                .is_some_and(char::is_ascii_alphanumeric)
        {
            return Some((ext, right_idx + 2));
        }
    }
    None
}

fn clean_residual_conjunction_and_filler_pairs(text: &str) -> Cow<'_, str> {
    const PAIRS: &[(&str, &str)] = &[
        ("，嗯，就是", "，就是"),
        ("，呃，就是", "，就是"),
        ("，嗯，", "，"),
        ("，呃，", "，"),
        ("。或者", "，或者"),
        ("。但是", "，但是"),
        ("。而且", "，而且"),
        ("。不过", "，不过"),
        ("。包括", "，包括"),
        ("。并且", "，并且"),
        ("。然后", "，然后"),
        ("。同时", "，同时"),
        ("。尤其是", "，尤其是"),
        ("但是。", "但是，"),
        ("而且。", "而且，"),
        ("不过。", "不过，"),
        ("因为。", "因为，"),
        ("所以。", "所以，"),
        ("如果。", "如果，"),
    ];
    if !PAIRS.iter().any(|(pat, _)| text.contains(pat)) {
        return Cow::Borrowed(text);
    }
    let mut out = text.to_string();
    for &(pat, rep) in PAIRS {
        if out.contains(pat) {
            out = out.replace(pat, rep);
        }
    }
    Cow::Owned(out)
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 12 Mode H2 | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]` Strips asymmetric mid-phrase hesitation artifacts (`，呃<非标点>` /
/// `，嗯<非标点>`) while preserving clause-boundary commas before coordinating conjunctions and
/// standalone acknowledgments (`，嗯。`).
fn strip_asymmetric_mid_phrase_fillers(text: &str) -> Cow<'_, str> {
    const CLAUSE_STARTERS: &[&str] = &[
        "就是", "然后", "但是", "不过", "所以", "因为", "如果", "而且", "或者", "并且", "同时",
        "另外", "其实", "总之",
    ];
    const PATS: &[&str] = &["，呃", "，嗯", ",呃", ",嗯"];
    if !PATS.iter().any(|p| text.contains(p)) {
        return Cow::Borrowed(text);
    }
    let mut out = text.to_string();
    for pat in PATS {
        if !out.contains(pat) {
            continue;
        }
        let mut rebuilt = String::with_capacity(out.len());
        let mut cursor = 0usize;
        while let Some(rel) = out[cursor..].find(pat) {
            let start = cursor + rel;
            let after = start + pat.len();
            let rest = &out[after..];
            let next_is_content = rest.chars().next().is_some_and(|c| {
                !c.is_whitespace()
                    && !matches!(
                        c,
                        '，' | '。'
                            | '！'
                            | '？'
                            | '、'
                            | '；'
                            | '：'
                            | '…'
                            | ','
                            | '.'
                            | '!'
                            | '?'
                    )
            });
            if next_is_content {
                rebuilt.push_str(&out[cursor..start]);
                if CLAUSE_STARTERS.iter().any(|s| rest.starts_with(s)) {
                    rebuilt.push('，');
                }
            } else {
                rebuilt.push_str(&out[cursor..after]);
            }
            cursor = after;
        }
        rebuilt.push_str(&out[cursor..]);
        out = rebuilt;
    }
    Cow::Owned(out)
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 12 Mode H2 | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]` Strips isolated hesitation fillers (`呃` / `嗯`) glued immediately after an
/// ASCII letter or digit (`phase two呃还有` -> `phase two还有`, `H1呃A100` -> `H1 A100`).
///
/// Inserts a single ASCII space when both flanking characters are ASCII alphanumerics so adjacent
/// tokens (`H1` and `A100`) never fuse into one identifier.
fn strip_ascii_adjacent_fillers(text: &str) -> Cow<'_, str> {
    if !text.contains('呃') && !text.contains('嗯') {
        return Cow::Borrowed(text);
    }
    let chars: Vec<char> = text.chars().collect();
    let mut out = String::with_capacity(text.len());
    let mut changed = false;
    for i in 0..chars.len() {
        let ch = chars[i];
        let prev_is_ascii_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        let next = chars.get(i + 1).copied();
        let should_strip = prev_is_ascii_alnum
            && match ch {
                '呃' => true,
                '嗯' => next.is_some_and(|c| !matches!(c, '。' | '！' | '？' | '.' | '!' | '?')),
                _ => false,
            };
        if should_strip {
            changed = true;
            if next.is_some_and(|c| c.is_ascii_alphanumeric()) {
                out.push(' ');
            }
            continue;
        }
        out.push(ch);
    }
    if changed {
        Cow::Owned(out)
    } else {
        Cow::Borrowed(text)
    }
}

/// `[MODEL-GRADUATION SCAFFOLD -> Wave 12 Mode H2 | Retire when trigger_rate < 0.5% on N>=150
/// real-audio eval]`
fn fix_dangling_conjunction_and_leading_fillers(text: &str) -> Cow<'_, str> {
    let mut cur = Cow::Borrowed(text);
    if let Some(stem) = cur.strip_suffix("但是，") {
        cur = Cow::Owned(format!("{stem}但是。"));
    }
    for lead in ["嗯，", "呃，", "嗯,", "呃,"] {
        if let Some(rest) = cur.strip_prefix(lead)
            && !rest.trim().is_empty()
        {
            cur = Cow::Owned(rest.trim_start().to_string());
        }
    }
    cur
}

/// Algebraic precedence tier for CJK sentence/clause punctuation used by
/// [`collapse_impossible_double_punctuation`].
///
/// Strictly stronger marks override weaker neighbors (`、` < `，` < `；` < `。` < `？`/`！`);
/// equal-tier duplicates collapse to the first mark except the valid expressive pairs `？！` and
/// `！？`. Valid idioms (`……`, `——`, `”。`, `”？`) have tier `0` and pass through untouched.
#[inline]
const fn cjk_punct_collapse_tier(c: char) -> u8 {
    match c {
        '？' | '！' => 5,
        '。' => 4,
        '；' => 3,
        '，' => 2,
        '、' => 1,
        _ => 0,
    }
}

/// `[PERMANENT SYSTEMS LAYER]`
/// Single-pass `O(n)` algebraic collapse of impossible adjacent CJK punctuation pairs
/// (`，？` -> `？`, `，。` -> `。`, `。，` -> `。`, `？。` -> `？`, `，，` -> `，`, `。。` -> `。`,
/// etc.) while preserving `……`, `——`, `？！`, `！？`, and closing quotes (`”。`, `”？`).
fn collapse_impossible_double_punctuation(text: &str) -> Cow<'_, str> {
    let mut prev_tier = 0u8;
    let mut prev_ch = '\0';
    let mut needs_fix = false;
    for ch in text.chars() {
        let tier = cjk_punct_collapse_tier(ch);
        if tier > 0 && prev_tier > 0 && !matches!((prev_ch, ch), ('？', '！') | ('！', '？')) {
            needs_fix = true;
            break;
        }
        prev_tier = tier;
        prev_ch = ch;
    }
    if !needs_fix {
        return Cow::Borrowed(text);
    }

    let mut out: Vec<char> = Vec::with_capacity(text.len());
    for ch in text.chars() {
        let tier = cjk_punct_collapse_tier(ch);
        if tier > 0
            && let Some(&prev) = out.last()
        {
            let p_tier = cjk_punct_collapse_tier(prev);
            if p_tier > 0 && !matches!((prev, ch), ('？', '！') | ('！', '？')) {
                if tier > p_tier {
                    out.pop();
                    out.push(ch);
                }
                continue;
            }
        }
        out.push(ch);
    }
    Cow::Owned(out.into_iter().collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_ascii_adjacent_fillers_handles_bilingual_and_alnum_codes() {
        assert_eq!(
            clean_deliver_residual_artifacts("phase one, phase two呃还有结果"),
            "phase one, phase two还有结果"
        );
        assert_eq!(
            clean_deliver_residual_artifacts("H1呃A一百现在可用"),
            "H1 A100现在可用"
        );
        assert_eq!(
            clean_deliver_residual_artifacts("iOS嗯我想说一下"),
            "iOS我想说一下"
        );
        assert_eq!(clean_deliver_residual_artifacts("OK嗯。"), "OK嗯。");
        assert_eq!(
            clean_deliver_residual_artifacts("发一版吧，呃，备用"),
            "发一版吧，备用"
        );
    }

    #[test]
    fn algebraic_double_punct_collapse_preserves_expressive_pairs() {
        assert_eq!(clean_deliver_residual_artifacts("真的吗，？"), "真的吗？");
        assert_eq!(clean_deliver_residual_artifacts("真的吗。？"), "真的吗？");
        assert_eq!(clean_deliver_residual_artifacts("真的吗？。"), "真的吗？");
        assert_eq!(clean_deliver_residual_artifacts("真的吗？！"), "真的吗？！");
        assert_eq!(clean_deliver_residual_artifacts("真的吗！？"), "真的吗！？");
        assert_eq!(clean_deliver_residual_artifacts("好了，。"), "好了。");
        assert_eq!(clean_deliver_residual_artifacts("好了。，"), "好了。");
        assert_eq!(clean_deliver_residual_artifacts("甲、，乙"), "甲，乙");
        assert_eq!(
            clean_deliver_residual_artifacts("等等……好吧——行。"),
            "等等……好吧——行。"
        );
        assert_eq!(clean_deliver_residual_artifacts("他说“行”。"), "他说“行”。");
    }
}
