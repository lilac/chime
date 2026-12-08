//! Conservative bilingual disfluency / filler-word cleanup and ITN for offline ASR transcripts.
//!
//! Supports three user-selectable [`VoiceOutputStyle`] tiers:
//! - [`VoiceOutputStyle::Raw`]: verbatim ASR output with zero rule rewriting.
//! - [`VoiceOutputStyle::LightClean`] (default): removes standalone hesitation fillers (`呃`, `嗯`,
//!   `啊`, `额`, `唔`, `诶`, `um`, `uh`, discourse `那`), repairs obvious pause-induced mid-clause
//!   periods (`但是。这个`, `改输入法的。一些`) and stutter duplicates, and applies spoken
//!   version/decimal + alphanumeric code ITN (`0.19.1`, `P0到P2`, `G4`, `A100`).
//! - [`VoiceOutputStyle::WrittenPolish`]: builds on `LightClean` with deeper spoken-filler cleanup
//!   (plus user custom fillers) and is paired with `BI-12L` perplexity-gated semantic pruning in
//!   `chime-core`.

use serde::{Deserialize, Serialize};

/// User-selectable post-processing style for offline voice dictation.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VoiceOutputStyle {
    /// Verbatim ASR transcript without filler removal or ITN rewriting.
    Raw,
    /// Conservative hesitation-filler removal, pause-period repair, and ITN (default).
    #[default]
    LightClean,
    /// Tighter written-prose polish (deeper spoken-filler cleanup + `BI-12L` semantic pruning).
    WrittenPolish,
}

impl VoiceOutputStyle {
    /// Parses a config string (`"raw"`, `"light_clean"`, `"written_polish"`), defaulting to
    /// [`Self::LightClean`].
    #[must_use]
    pub fn from_config_str(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().as_str() {
            "raw" => Self::Raw,
            "written_polish" | "written" | "polish" => Self::WrittenPolish,
            _ => Self::LightClean,
        }
    }
}

/// Cleans standalone Chinese and English hesitation fillers using the default
/// [`VoiceOutputStyle::LightClean`] policy.
#[must_use]
pub fn clean_transcript(raw: &str) -> String {
    clean_transcript_with_style(raw, VoiceOutputStyle::LightClean)
}

/// Cleans an ASR transcript according to `style`.
#[must_use]
pub fn clean_transcript_with_style(raw: &str, style: VoiceOutputStyle) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || style == VoiceOutputStyle::Raw {
        return trimmed.to_string();
    }

    let chars: Vec<char> = trimmed.chars().collect();
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;
    let mut capitalize_next_ascii = false;

    while i < chars.len() {
        // 1. Try Chinese hesitation filler run (1..=3 chars, e.g. `呃`, `呃呃`, `嗯`, `啊`, `那`).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_zh_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        // 2. Try English hesitation filler word (`um`, `uh`, `ah`, `erm`, `hmm`, …).
        if let Some((next_i, stripped_had_sentence_start)) = try_match_en_filler(&chars, i, &out) {
            if stripped_had_sentence_start {
                capitalize_next_ascii = true;
            }
            i = next_i;
            continue;
        }

        let mut ch = chars[i];
        if capitalize_next_ascii {
            if ch.is_ascii_lowercase() {
                ch = ch.to_ascii_uppercase();
                capitalize_next_ascii = false;
            } else if !ch.is_whitespace() {
                capitalize_next_ascii = false;
            }
        }
        out.push(ch);
        i += 1;
    }

    let cleaned = tidy_punctuation(&out);
    let base = if has_meaningful_content(&cleaned) {
        cleaned
    } else {
        trimmed.to_string()
    };
    let repaired = repair_pause_periods_and_stutters(&base);
    let with_dotted = normalize_spoken_dotted_numbers(&repaired);
    let with_codes =
        crate::deliver_hygiene::normalize_context_free_alphanumeric_codes(&with_dotted);
    if style == VoiceOutputStyle::WrittenPolish {
        polish_spoken_clauses(&with_codes)
    } else {
        with_codes.into_owned()
    }
}

/// Structural precedence tier for sentence & clause punctuation (shared single source of truth
/// across [`tidy_punctuation`] and `edit_tagger::reconstruct_from_tags`).
///
/// Adjacent non-ellipsis punctuation marks are algebraically invalid in Chinese/English prose:
/// when filler deletion brings two marks together, the strictly stronger tier wins
/// (`，` + `。` -> `。`), while equal or weaker trailing marks are absorbed
/// (`？` + `，` -> `？`, `？` + `。` -> `？`, `，` + `，` -> `，`).
#[inline]
pub(crate) const fn punct_precedence(c: char) -> u8 {
    match c {
        '。' | '？' | '！' | '.' | '?' | '!' => 3,
        '；' | ';' => 2,
        '，' | ',' | '、' | '：' | ':' => 1,
        _ => 0,
    }
}

fn is_sentence_boundary(c: char) -> bool {
    matches!(c, '。' | '！' | '？' | '.' | '!' | '?' | '；' | ';' | '\n')
}

fn is_clause_punct(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '：' | ':' | '…' | '—')
}

fn is_any_punct(c: char) -> bool {
    is_sentence_boundary(c) || is_clause_punct(c)
}

fn is_zh_unconditional_filler(c: char) -> bool {
    c == '呃'
}

fn is_zh_pure_hesitation(c: char) -> bool {
    matches!(c, '呃' | '唔' | '诶' | '欸')
}

fn is_zh_ambiguous_filler(c: char) -> bool {
    matches!(c, '嗯' | '啊' | '额')
}

fn is_zh_filler_char(c: char) -> bool {
    is_zh_pure_hesitation(c) || is_zh_ambiguous_filler(c)
}

fn prev_non_ws(out: &[char]) -> Option<char> {
    out.iter().rev().copied().find(|c| !c.is_whitespace())
}

fn consume_trailing_clause_sep(chars: &[char], mut j: usize) -> usize {
    // Consume ellipsis `...` or `……` or single clause separator + trailing spaces.
    while j < chars.len() && chars[j].is_whitespace() {
        j += 1;
    }
    if j + 2 < chars.len() && chars[j] == '.' && chars[j + 1] == '.' && chars[j + 2] == '.' {
        while j < chars.len() && chars[j] == '.' {
            j += 1;
        }
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
        return j;
    }
    let mut consumed_sep = false;
    while j < chars.len() && is_clause_punct(chars[j]) {
        consumed_sep = true;
        j += 1;
    }
    if consumed_sep {
        while j < chars.len() && chars[j].is_whitespace() {
            j += 1;
        }
    }
    j
}

fn try_match_zh_discourse_na(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    const DISCOURSE_TRIGGERS: &[&str] = &[
        "你",
        "我",
        "咱",
        "大家",
        "这个",
        "这里",
        "这边",
        "这样",
        "这些",
        "这种",
        "接下来",
        "现在",
        "其实",
        "注意",
        "比如",
        "首先",
        "另外",
        "最后",
        "下面",
        "刚才",
        "刚刚",
    ];
    if chars[i] != '那' {
        return None;
    }
    let prev = prev_non_ws(out);
    if !prev.is_none_or(is_any_punct) {
        return None;
    }
    // Never strip `那` inside quotes or immediately after an opening quote/bracket.
    if prev.is_some_and(|c| matches!(c, '“' | '「' | '『' | '"' | '\'' | '（' | '(')) {
        return None;
    }
    let rest_start = i + 1;
    let next_ch = chars.get(rest_start).copied()?;
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);

    // 1. Standalone `那，` / `那、` at start or after punctuation (but NOT conditional
    //    `如果…，那，`).
    if is_clause_punct(next_ch) {
        let after_sep = consume_trailing_clause_sep(chars, rest_start);
        return Some((after_sep, at_sentence_start));
    }

    // 2. Spoken filler `那` directly before non-demonstrative discourse starters (`那你看一下`,
    //    `那这个零和二`, `那注意每一版`), strictly excluding demonstrative compounds (`那个`,
    //    `那么`, `那里`, `那样`, `那些`, `那种`, `那时`…) and conditional apodosis (`那就`).
    let rest: String = chars[rest_start..(rest_start + 3).min(chars.len())]
        .iter()
        .collect();
    if DISCOURSE_TRIGGERS.iter().any(|t| rest.starts_with(t)) {
        return Some((rest_start, at_sentence_start));
    }
    None
}

fn try_match_zh_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    if let Some(m) = try_match_zh_discourse_na(chars, i, out) {
        return Some(m);
    }
    let first = chars[i];
    if !is_zh_filler_char(first) {
        return None;
    }

    // Match 1..=3 repeated filler chars (e.g. `呃`, `呃呃`, `嗯嗯`).
    let mut end = i + 1;
    while end < chars.len() && end - i < 3 && chars[end] == first {
        end += 1;
    }

    let prev = prev_non_ws(out);
    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let bounded_before = prev.is_none_or(is_any_punct);
    let next_ch = chars.get(end).copied();

    // `呃` is virtually always a spoken hesitation filler even mid-clause (`不要让呃GPU空转`,
    // `都要呃质量`, `还有呃，其他`); only preserve the medical word `呃逆`.
    if is_zh_unconditional_filler(first) {
        if end - i == 1 && next_ch == Some('逆') {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    // `嗯` is also a pure spoken hesitation filler even mid-clause (`如果使用嗯H100`), except
    // inside quotes (`“嗯”`), verbalized onomatopoeia (`嗯了一声`), or standalone replies (`嗯。`,
    // which are preserved by `has_meaningful_content`).
    if first == '嗯' {
        let in_quote = prev.is_some_and(|c| matches!(c, '“' | '「' | '『' | '"' | '\''));
        if !in_quote && next_ch != Some('了') {
            let after_sep = consume_trailing_clause_sep(chars, end);
            return Some((after_sep, at_sentence_start));
        }
        return None;
    }

    // Mid-clause `嗯`/`诶`/`欸` immediately followed by clause punctuation (`想办法去嗯，通过`) is
    // also a hesitation filler and safe to remove; other chars (`啊`, `额`, `唔`) require a
    // boundary before so modal particles (`好啊`), lexical words (`金额`/`额头`), and Cantonese
    // (`唔好`) stay intact.
    if !bounded_before {
        let mid_clause_comma = matches!(first, '嗯' | '诶' | '欸')
            && next_ch.is_some_and(|c| is_clause_punct(c) || c == '.');
        if !mid_clause_comma {
            return None;
        }
        let after_sep = consume_trailing_clause_sep(chars, end);
        return Some((after_sep, at_sentence_start));
    }

    let bounded_after = match next_ch {
        None => true,
        Some(c) if c.is_whitespace() || is_any_punct(c) => true,
        // Pure hesitation chars (`唔`/`诶`/`欸`) after punctuation/start are safe even when ASR
        // omits the following comma (`"怎么样？诶我觉得可以"`).
        Some(_) => is_zh_pure_hesitation(first),
    };
    if !bounded_after {
        return None;
    }

    let after_sep = consume_trailing_clause_sep(chars, end);
    Some((after_sep, at_sentence_start))
}

fn is_en_filler_word(lower: &str, has_punct_neighbor: bool) -> bool {
    match lower {
        "um" | "uh" | "ah" | "erm" | "uhm" => true,
        "er" => has_punct_neighbor,
        _ => {
            let bytes = lower.as_bytes();
            if bytes.len() < 3 {
                return false;
            }
            let all_rest = |ch: u8| bytes[1..].iter().all(|&b| b == ch);
            (bytes[0] == b'u' && (all_rest(b'm') || all_rest(b'h')))
                || (bytes[0] == b'a' && all_rest(b'h'))
                || (bytes[0] == b'h' && all_rest(b'm'))
        }
    }
}

fn try_match_en_filler(chars: &[char], i: usize, out: &[char]) -> Option<(usize, bool)> {
    if !chars[i].is_ascii_alphabetic() {
        return None;
    }
    // Must begin at word boundary (start, whitespace, or punctuation; not inside hyphenated words).
    if let Some(&prev_raw) = out.last()
        && (prev_raw.is_ascii_alphanumeric() || prev_raw == '-' || prev_raw == '\'')
    {
        return None;
    }

    let mut end = i;
    while end < chars.len() && chars[end].is_ascii_alphabetic() {
        end += 1;
    }
    // Reject words followed by hyphen/apostrophe/alnum (e.g. `uh-huh`, `um's`, `ah2`).
    if let Some(&after) = chars.get(end)
        && (after.is_ascii_alphanumeric() || after == '-' || after == '\'')
    {
        return None;
    }

    let lower: String = chars[i..end].iter().map(char::to_ascii_lowercase).collect();
    let prev = prev_non_ws(out);
    let next_non_ws = chars[end..].iter().copied().find(|c| !c.is_whitespace());
    let has_punct_neighbor = prev.is_none_or(is_any_punct) || next_non_ws.is_none_or(is_any_punct);
    if !is_en_filler_word(&lower, has_punct_neighbor) {
        return None;
    }

    let at_sentence_start = prev.is_none_or(is_sentence_boundary);
    let mut after_sep = consume_trailing_clause_sep(chars, end);
    // If preceded by a space and followed by another space/word, consume one extra space so we
    // don't leave double spaces.
    if out.last().is_some_and(|c| c.is_whitespace()) {
        while after_sep < chars.len() && chars[after_sep].is_whitespace() {
            after_sep += 1;
        }
    }
    Some((after_sep, at_sentence_start))
}

fn tidy_punctuation(chars: &[char]) -> String {
    let mut res: Vec<char> = Vec::with_capacity(chars.len());
    for (idx, &ch) in chars.iter().enumerate() {
        let prec = punct_precedence(ch);
        // Drop leading whitespace or dangling punctuation at start of string.
        if res.is_empty() && (ch.is_whitespace() || is_clause_punct(ch) || prec > 0) {
            continue;
        }
        // Collapse repeated ASCII spaces.
        if ch.is_whitespace() && res.last().is_some_and(|c| c.is_whitespace()) {
            continue;
        }
        // Preserve intentional ASCII ellipsis (`...`) while still unifying all other adjacent
        // punctuation marks under the strict `punct_precedence` lattice.
        let is_ascii_ellipsis_dot =
            ch == '.' && (chars.get(idx + 1) == Some(&'.') || (idx >= 1 && chars[idx - 1] == '.'));
        if prec > 0 && !is_ascii_ellipsis_dot {
            while res.last().is_some_and(|c| c.is_whitespace()) {
                res.pop();
            }
            if res.is_empty() {
                continue;
            }
            if let Some(&prev) = res.last() {
                let prev_prec = punct_precedence(prev);
                if prev_prec > 0 {
                    if prec > prev_prec {
                        res.pop();
                        res.push(ch);
                    }
                    continue;
                }
                if is_clause_punct(prev) && prec >= 2 {
                    res.pop();
                    res.push(ch);
                    continue;
                }
            }
            res.push(ch);
            continue;
        }
        // Collapse duplicate non-lattice clause punctuation (`……`, `——` stay; spaces stripped).
        if is_clause_punct(ch) {
            while res.last().is_some_and(|c| c.is_whitespace()) {
                res.pop();
            }
            if res.last().is_some_and(|&c| is_any_punct(c)) {
                continue;
            }
        }
        res.push(ch);
    }

    while res
        .last()
        .is_some_and(|&c| c.is_whitespace() || is_clause_punct(c))
    {
        res.pop();
    }

    res.into_iter().collect()
}

fn has_meaningful_content(s: &str) -> bool {
    s.chars().any(|c| !c.is_whitespace() && !is_any_punct(c))
}

pub(crate) const fn zh_digit_value(c: char) -> Option<u32> {
    match c {
        '零' | '〇' => Some(0),
        '一' => Some(1),
        '二' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

/// Parses a spoken Chinese (or ASCII) numeric segment around `点`, supporting both digit-by-digit
/// readings (`一九` -> `"19"`, `零五` -> `"05"`) and natural compound integers (`十九` -> `"19"`,
/// `二十五` -> `"25"`).
fn parse_number_segment(
    chars: &[char],
    start: usize,
    allow_liang_single: bool,
) -> Option<(String, usize)> {
    if start >= chars.len() {
        return None;
    }

    // 1. Existing ASCII digit run (handles mixed ASR outputs like `0点19点1`).
    if chars[start].is_ascii_digit() {
        let mut end = start;
        while end < chars.len() && chars[end].is_ascii_digit() {
            end += 1;
        }
        return Some((chars[start..end].iter().collect(), end));
    }

    // 2. Single `两` before `点` (e.g. `两点五倍`).
    if allow_liang_single && chars[start] == '两' && chars.get(start + 1) == Some(&'点') {
        return Some(("2".to_string(), start + 1));
    }

    // 3. Chinese numeral run containing digits and optional `十`/`百`.
    let mut end = start;
    let mut has_unit = false;
    while end < chars.len() {
        let ch = chars[end];
        if zh_digit_value(ch).is_some() {
            end += 1;
        } else if ch == '十' || ch == '百' {
            has_unit = true;
            end += 1;
        } else {
            break;
        }
    }
    if end == start {
        return None;
    }

    let slice = &chars[start..end];
    if !has_unit {
        // Pure digit-by-digit sequence (`零` -> `"0"`, `一九` -> `"19"`, `零五` -> `"05"`).
        let digits: String = slice
            .iter()
            .filter_map(|&c| {
                zh_digit_value(c).map(|d| char::from(b'0' + u8::try_from(d).unwrap_or(0)))
            })
            .collect();
        return Some((digits, end));
    }

    // Compound Chinese integer up to 999 (`十`, `十九`, `二十`, `二百零五`).
    let mut total = 0u32;
    let mut current: Option<u32> = None;
    for &ch in slice {
        if let Some(d) = zh_digit_value(ch) {
            current = Some(d);
        } else if ch == '百' {
            let coeff = current.take().unwrap_or(1);
            total = total.saturating_add(coeff * 100);
        } else if ch == '十' {
            let coeff = current.take().unwrap_or(1);
            total = total.saturating_add(coeff * 10);
        }
    }
    if let Some(rem) = current {
        total = total.saturating_add(rem);
    }
    Some((total.to_string(), end))
}

fn has_time_prefix(chars: &[char], pos: usize) -> bool {
    const PREFIXES: &[&str] = &[
        "上午", "下午", "早上", "早晨", "中午", "傍晚", "晚上", "凌晨", "半夜", "夜里", "今晚",
        "明早", "明晚", "今天", "明天", "昨天", "每天", "每周",
    ];
    let window_start = pos.saturating_sub(4);
    let prefix_str: String = chars[window_start..pos].iter().collect();
    PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_time_suffix(chars: &[char], pos: usize) -> bool {
    const SUFFIXES: &[&str] = &[
        "分", "钟", "整", "半", "刻", "来钟", "左右", "开会", "出发", "起床",
    ];
    let window_end = (pos + 4).min(chars.len());
    let suffix_str: String = chars[pos..window_end].iter().collect();
    SUFFIXES.iter().any(|s| suffix_str.starts_with(s))
}

fn has_decimal_prefix(chars: &[char], pos: usize) -> bool {
    const ZH_PREFIXES: &[&str] = &[
        "第",
        "版本",
        "约",
        "大约",
        "大概",
        "高达",
        "超过",
        "达到",
        "低于",
        "高于",
        "涨到",
        "跌到",
        "降至",
        "升至",
        "百分之",
    ];
    let mut trimmed_end = pos;
    while trimmed_end > 0 && chars[trimmed_end - 1].is_whitespace() {
        trimmed_end -= 1;
    }
    if trimmed_end > 0 && matches!(chars[trimmed_end - 1], 'v' | 'V') {
        let before_v = trimmed_end.saturating_sub(2);
        if trimmed_end == 1 || !chars[before_v].is_ascii_alphanumeric() {
            return true;
        }
    }
    let window_start = trimmed_end.saturating_sub(4);
    let prefix_str: String = chars[window_start..trimmed_end].iter().collect();
    ZH_PREFIXES.iter().any(|p| prefix_str.ends_with(p))
}

fn has_decimal_suffix(chars: &[char], pos: usize) -> bool {
    const ZH_SUFFIXES: &[&str] = &[
        "版本",
        "版",
        "倍",
        "秒",
        "毫秒",
        "微秒",
        "纳米",
        "米",
        "厘米",
        "毫米",
        "公里",
        "千米",
        "克",
        "千克",
        "公斤",
        "吨",
        "升",
        "毫升",
        "元",
        "块",
        "美元",
        "万",
        "亿",
        "度",
        "摄氏度",
        "伏",
        "瓦",
        "安",
        "赫兹",
        "像素",
        "英寸",
        "寸",
        "匹",
        "级",
        "折",
        "成",
        "分贝",
        "兆",
        "千兆",
        "％",
        "%",
    ];
    const ASCII_UNITS: &[&str] = &[
        "b", "k", "m", "g", "t", "kb", "mb", "gb", "tb", "ms", "us", "ns", "s", "hz", "khz", "mhz",
        "ghz", "px", "pt", "em", "rem", "fps", "x", "mm", "cm", "km", "kg", "ml", "db", "v", "w",
    ];

    let mut idx = pos;
    while idx < chars.len() && chars[idx].is_whitespace() {
        idx += 1;
    }
    if idx >= chars.len() {
        return false;
    }

    let window_end = (idx + 4).min(chars.len());
    let suffix_str: String = chars[idx..window_end].iter().collect();
    if ZH_SUFFIXES.iter().any(|s| suffix_str.starts_with(s)) {
        return true;
    }

    if chars[idx].is_ascii_alphabetic() {
        let mut word_end = idx;
        while word_end < chars.len() && chars[word_end].is_ascii_alphabetic() {
            word_end += 1;
        }
        let unit: String = chars[idx..word_end]
            .iter()
            .map(char::to_ascii_lowercase)
            .collect();
        if ASCII_UNITS.contains(&unit.as_str()) {
            return true;
        }
    }
    false
}

/// Converts spoken Chinese dotted versions (`零点一九点一` -> `0.19.1`) and unambiguous decimals
/// (`零点六B` -> `0.6B`, `一点五倍` -> `1.5倍`, `三点一四一五九` -> `3.14159`) into Arabic
/// numerals while leaving clock times (`下午三点半`, `八点十五`) untouched.
fn normalize_spoken_dotted_numbers(input: &str) -> String {
    if !input.contains('点') {
        return input.to_string();
    }

    let chars: Vec<char> = input.chars().collect();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < chars.len() {
        // Don't start inside an existing ASCII word/number run (Wait: allow `v` prefix like
        // `v一点二`).
        if let Some((first_seg, mut cursor)) = parse_number_segment(&chars, i, true)
            && chars.get(cursor) == Some(&'点')
        {
            let mut segments = vec![first_seg];
            while chars.get(cursor) == Some(&'点') {
                if let Some((next_seg, next_end)) = parse_number_segment(&chars, cursor + 1, false)
                {
                    segments.push(next_seg);
                    cursor = next_end;
                } else {
                    break;
                }
            }

            if segments.len() >= 2 {
                let is_multi_dot = segments.len() >= 3;
                let has_explicit_unit = has_decimal_suffix(&chars, cursor);
                let is_time = !is_multi_dot
                    && (has_time_suffix(&chars, cursor)
                        || (has_time_prefix(&chars, i) && !has_explicit_unit));
                let single_dot_positive = segments[0] == "0"
                    || segments[1].len() >= 3
                    || has_decimal_prefix(&chars, i)
                    || has_explicit_unit;

                if is_multi_dot || (!is_time && single_dot_positive) {
                    out.push_str(&segments.join("."));
                    i = cursor;
                    continue;
                }
            }
        }

        out.push(chars[i]);
        i += 1;
    }

    out
}

/// First-principles bilingual technical Inverse Text Normalization (ITN) for Pass 2 (`< 0.1 ms`):
/// 1. Spoken Chinese decimals & percentages (`零点六B` -> `0.6B`, `百分之九十八点八` -> `98.8%`).
/// 2. Spoken Chinese integers immediately preceding explicit ASCII technical units (`六十四GB` ->
///    `64GB`, `三bit` -> `3-bit`, `五十一K` -> `51K`, `一百五十一K` -> `151K`, `四K` -> `4K`),
///    inserting a clean space when adjacent to a preceding ASCII alphanumeric token (`M5 Pro 64GB`,
///    `3-bit 51K 4-bit`), while NEVER touching idiomatic/prose Chinese numbers (`这两句`,
///    `明天下午五点`, `第一性原理`, `三言两语`).
/// 3. Spoken English integers immediately preceding clock/unit suffixes (`four p.m.` -> `4 p.m.`,
///    `five a.m.` -> `5 a.m.`, `ten percent` -> `10%`, `sixty four GB` -> `64 GB`), while leaving
///    ordinary English prose (`one of them`, `two people`) completely untouched.
#[must_use]
pub(crate) fn normalize_bilingual_technical_itn(input: &str) -> String {
    let acronyms = collapse_spaced_acronyms(input);
    let dotted = normalize_spoken_dotted_numbers(&acronyms);
    let pct = normalize_spoken_chinese_percents(&dotted);
    let zh_tech = normalize_chinese_int_before_ascii_unit(&pct);
    let ascii_pref = normalize_ascii_prefix_zh_digits(&zh_tech);
    let en_units = normalize_english_int_before_clock_or_unit(&ascii_pref);
    dedup_cjk_single_char_stutter(&en_units)
}

/// Collapses runs of 3+ space-separated single uppercase ASCII letters (`A T P` -> `ATP`,
/// `I S B N` -> `ISBN`, `R F C` -> `RFC`) emitted when ASR spells out an acronym letter-by-letter.
/// Strictly requires >= 3 single uppercase letters so 2-letter prose (`I A`, `A B test`) stays
/// untouched.
fn collapse_spaced_acronyms(input: &str) -> String {
    if !input.contains(' ') || !input.bytes().any(|b| b.is_ascii_uppercase()) {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < n {
        let prev_is_ascii_word = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        if !prev_is_ascii_word && chars[i].is_ascii_uppercase() {
            let mut end = i;
            let mut letters = String::new();
            letters.push(chars[i]);
            let mut pos = i + 1;
            while pos + 1 < n && chars[pos] == ' ' && chars[pos + 1].is_ascii_uppercase() {
                let after = pos + 2;
                if after < n && chars[after].is_ascii_alphanumeric() {
                    break;
                }
                letters.push(chars[pos + 1]);
                end = pos + 1;
                pos += 2;
            }
            if letters.len() >= 3 {
                out.push_str(&letters);
                i = end + 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Collapses unnatural single-character CJK onset stutters inside multi-character words
/// (`测测试集` -> `测试集`, `按按钮` -> `按钮`, `跟跟在` -> `跟在`) while strictly preserving
/// legitimate Chinese AA verb/adjective/noun reduplications (`看看`, `想想`, `好好`, `慢慢`,
/// `等等`, `试试`, `谢谢`, `微微`, `渐渐`, etc.).
fn dedup_cjk_single_char_stutter(input: &str) -> String {
    const LEGIT_AA_CHARS: &str = "看想说试聊问听走停改写读查算比做用点慢快好多少早晚高低长短\
        轻重真假明暗清白干整简详仔认踏稳顺完实刚常往渐偏统纷仅淡悄默紧狠远近深浅久处天年次步人\
        个家户事物时方密断陆前后上下左右里外进出反原妈爸姐哥弟妹爷奶叔婆姑舅嫂娃宝哈哈呵呵嘿嘿\
        嘻嘻呜呜咚咚啪啪叮叮嗡嗡呼呼哇哇呀呀啦啦啧啧哦哦嗯嗯谢谢拜拜微微略略稍稍等等";
    let chars: Vec<char> = input.chars().collect();
    if chars.len() < 3 {
        return input.to_string();
    }
    let is_cjk = |c: char| ('\u{4E00}'..='\u{9FFF}').contains(&c);
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        if i + 2 < chars.len()
            && is_cjk(chars[i])
            && chars[i] == chars[i + 1]
            && is_cjk(chars[i + 2])
            && chars[i + 2] != chars[i]
            && !LEGIT_AA_CHARS.contains(chars[i])
        {
            // Skip the duplicated stutter onset (`测测试集` -> `测试集`).
            i += 1;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Converts single-letter uppercase/version ASCII technical designators followed by spoken Chinese
/// numerals into canonical alphanumeric identifiers (`P零、P一` -> `P0、P1`, `L二` -> `L2`,
/// `V三` -> `V3`, `M五 Pro` -> `M5 Pro`, `T四` -> `T4`, `H一百` -> `H100`), while strictly
/// protecting ordinary Chinese collocations (`A一下`, `B一个`, `C一点`, `A和B一起`, `X一般`).
fn normalize_ascii_prefix_zh_digits(input: &str) -> String {
    if !input.bytes().any(|b| b.is_ascii_alphabetic()) {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;

    while i < n {
        let ch = chars[i];
        let prev_is_ascii_alnum = i > 0 && chars[i - 1].is_ascii_alphanumeric();
        let is_tech_prefix = !prev_is_ascii_alnum
            && (ch.is_ascii_uppercase() || ch == 'v')
            && i + 1 < n
            && !chars[i + 1].is_ascii_alphanumeric();
        if is_tech_prefix && let Some((val, end)) = parse_zh_int_value(&chars, i + 1) {
            let single_ambiguous_yi_liang = end == i + 2 && matches!(chars[i + 1], '一' | '两');
            let next_blocks_coll = chars.get(end).is_some_and(|&nc| {
                matches!(
                    nc,
                    '下' | '个'
                        | '次'
                        | '点'
                        | '起'
                        | '种'
                        | '般'
                        | '直'
                        | '样'
                        | '些'
                        | '定'
                        | '边'
                        | '会'
                        | '遍'
                        | '块'
                        | '步'
                        | '句'
                        | '段'
                        | '天'
                        | '年'
                        | '月'
                        | '周'
                        | '分'
                        | '秒'
                        | '倍'
                        | '半'
                        | '套'
                        | '份'
                        | '条'
                        | '张'
                        | '把'
                        | '位'
                        | '名'
                        | '只'
                        | '件'
                        | '家'
                        | '所'
                        | '台'
                        | '部'
                        | '颗'
                )
            });
            // Guard `一` / `两` against Chinese classifiers/collocations (`A一下`, `B一个`,
            // `C一点`), and require `val <= 999` so prose like `X万` is never rewritten.
            if val <= 999
                && !(single_ambiguous_yi_liang && next_blocks_coll)
                && !(chars[i + 1] == '两' && end == i + 2)
            {
                out.push(ch);
                out.push_str(&val.to_string());
                i = end;
                continue;
            }
        }
        out.push(ch);
        i += 1;
    }
    out
}

fn parse_zh_int_value(chars: &[char], start: usize) -> Option<(u64, usize)> {
    let digit_val = |c: char| -> Option<u64> {
        match c {
            '零' | '〇' => Some(0),
            '一' | '幺' => Some(1),
            '二' | '两' => Some(2),
            '三' => Some(3),
            '四' => Some(4),
            '五' => Some(5),
            '六' => Some(6),
            '七' => Some(7),
            '八' => Some(8),
            '九' => Some(9),
            _ => None,
        }
    };
    let unit_val = |c: char| -> Option<u64> {
        match c {
            '十' => Some(10),
            '百' => Some(100),
            '千' => Some(1000),
            '万' => Some(10_000),
            _ => None,
        }
    };
    let mut end = start;
    while end < chars.len() && (digit_val(chars[end]).is_some() || unit_val(chars[end]).is_some()) {
        end += 1;
    }
    if end == start {
        return None;
    }
    let slice = &chars[start..end];
    let has_unit = slice.iter().any(|&c| unit_val(c).is_some());
    if !has_unit {
        // Reject single `两` only when followed by non-unit? Here caller already requires an ASCII
        // tech unit right after `end`, so `两GB -> 2GB`, `六十四GB -> 64GB`, `五十一K -> 51K` work.
        let mut acc = 0u64;
        for &c in slice {
            let d = digit_val(c)?;
            acc = acc.checked_mul(10)?.checked_add(d)?;
        }
        return Some((acc, end));
    }
    let mut section = 0u64;
    let mut total = 0u64;
    let mut cur: Option<u64> = None;
    for &c in slice {
        if let Some(d) = digit_val(c) {
            cur = Some(d);
        } else if let Some(u) = unit_val(c) {
            if u == 10_000 {
                section = section.checked_add(cur.unwrap_or(0))?;
                let mult = if section == 0 { 1 } else { section };
                total = total.checked_add(mult.checked_mul(10_000)?)?;
                section = 0;
                cur = None;
            } else {
                let mult = cur.unwrap_or(1);
                section = section.checked_add(mult.checked_mul(u)?)?;
                cur = None;
            }
        }
    }
    if let Some(rem) = cur {
        section = section.checked_add(rem)?;
    }
    Some((total.checked_add(section)?, end))
}

fn normalize_spoken_chinese_percents(input: &str) -> String {
    if !input.contains("百分之") {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < n {
        if i + 3 < n && chars[i] == '百' && chars[i + 1] == '分' && chars[i + 2] == '之' {
            let num_start = i + 3;
            if chars[num_start].is_ascii_digit() {
                let mut end = num_start;
                while end < n && (chars[end].is_ascii_digit() || chars[end] == '.') {
                    end += 1;
                }
                for &c in &chars[num_start..end] {
                    out.push(c);
                }
                out.push('%');
                i = end;
                continue;
            }
            if let Some((val, end)) = parse_zh_int_value(&chars, num_start) {
                out.push_str(&val.to_string());
                out.push('%');
                i = end;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Matches an explicit ASCII technical unit starting at `chars[pos]` (allowing optional single
/// space before the unit) and returns `(canonical_unit, next_char_idx, hyphenate_bit)`.
fn match_ascii_tech_unit(chars: &[char], pos: usize) -> Option<(String, usize, bool)> {
    let mut ustart = pos;
    if chars.get(ustart) == Some(&' ') {
        ustart += 1;
    }
    if ustart >= chars.len() || !chars[ustart].is_ascii_alphabetic() {
        return None;
    }
    let mut uend = ustart;
    while uend < chars.len() && chars[uend].is_ascii_alphabetic() {
        uend += 1;
    }
    // Require non-alphanumeric boundary after the unit (never match `bitter` or `Kind`).
    if chars
        .get(uend)
        .is_some_and(|c| c.is_ascii_alphanumeric() || *c == '_')
    {
        return None;
    }
    let raw: String = chars[ustart..uend].iter().collect();
    let lower = raw.to_ascii_lowercase();
    if matches!(lower.as_str(), "bit" | "bits") {
        return Some((lower, uend, true));
    }
    // Multi-letter case-insensitive tech units (`GB`, `MB`, `KB`, `TB`, `Hz`, `ms`, `fps`, `dB`,
    // ...).
    let canonical = match lower.as_str() {
        "gb" => Some("GB"),
        "mb" => Some("MB"),
        "kb" => Some("KB"),
        "tb" => Some("TB"),
        "pb" => Some("PB"),
        "gib" => Some("GiB"),
        "mib" => Some("MiB"),
        "kib" => Some("KiB"),
        "hz" => Some("Hz"),
        "khz" => Some("kHz"),
        "mhz" => Some("MHz"),
        "ghz" => Some("GHz"),
        "ms" => Some("ms"),
        "us" => Some("us"),
        "ns" => Some("ns"),
        "fps" => Some("fps"),
        "px" => Some("px"),
        "pt" => Some("pt"),
        "db" => Some("dB"),
        "cu" => Some("CU"),
        "nm" => Some("nm"),
        "mm" => Some("mm"),
        "cm" => Some("cm"),
        "km" => Some("km"),
        "kg" => Some("kg"),
        _ => None,
    };
    if let Some(c) = canonical {
        return Some((c.to_string(), uend, false));
    }
    // Single uppercase scale/metric units (`K`, `M`, `G`, `T`, `B`, `W`, `V`, `A`) only when
    // strictly uppercase so lowercase English words (`a`, `m`) never trigger.
    if matches!(raw.as_str(), "K" | "M" | "G" | "T" | "B" | "W" | "V" | "A") {
        return Some((raw, uend, false));
    }
    None
}

fn normalize_chinese_int_before_ascii_unit(input: &str) -> String {
    if !input.bytes().any(|b| b.is_ascii_alphabetic()) {
        return input.to_string();
    }
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len() + 8);
    let mut i = 0usize;
    while i < n {
        // Never convert ordinal prefixes (`第一A`, `第三B`).
        let prev_is_ordinal = i > 0 && chars[i - 1] == '第';
        if !prev_is_ordinal
            && let Some((val, num_end)) = parse_zh_int_value(&chars, i)
            && let Some((unit, unit_end, hyphen_bit)) = match_ascii_tech_unit(&chars, num_end)
        {
            if out
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric())
            {
                out.push(' ');
            }
            out.push_str(&val.to_string());
            if hyphen_bit {
                out.push('-');
            }
            out.push_str(&unit);
            i = unit_end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

fn parse_en_number_word(lower: &str) -> Option<u64> {
    match lower {
        "zero" => Some(0),
        "one" => Some(1),
        "two" => Some(2),
        "three" => Some(3),
        "four" => Some(4),
        "five" => Some(5),
        "six" => Some(6),
        "seven" => Some(7),
        "eight" => Some(8),
        "nine" => Some(9),
        "ten" => Some(10),
        "eleven" => Some(11),
        "twelve" => Some(12),
        "thirteen" => Some(13),
        "fourteen" => Some(14),
        "fifteen" => Some(15),
        "sixteen" => Some(16),
        "seventeen" => Some(17),
        "eighteen" => Some(18),
        "nineteen" => Some(19),
        "twenty" => Some(20),
        "thirty" => Some(30),
        "forty" => Some(40),
        "fifty" => Some(50),
        "sixty" => Some(60),
        "seventy" => Some(70),
        "eighty" => Some(80),
        "ninety" => Some(90),
        _ => None,
    }
}

#[allow(clippy::too_many_lines)]
fn normalize_english_int_before_clock_or_unit(input: &str) -> String {
    if !input.bytes().any(|b| b.is_ascii_alphabetic()) {
        return input.to_string();
    }
    let bytes = input.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;

    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = input[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let w1_start = i;
        while i < n && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        let w1 = &input[w1_start..i];
        let w1_low = w1.to_ascii_lowercase();
        let prev_is_word = w1_start > 0
            && (bytes[w1_start - 1].is_ascii_alphanumeric()
                || matches!(bytes[w1_start - 1], b'-' | b'\''));
        if !prev_is_word && let Some(v1) = parse_en_number_word(&w1_low) {
            let mut val = v1;
            let mut num_end = i;
            // Optional compound tens + ones (`sixty four`, `twenty-five`).
            if v1 >= 20 && v1 % 10 == 0 && num_end + 1 < n && matches!(bytes[num_end], b' ' | b'-')
            {
                let w2_start = num_end + 1;
                let mut w2_end = w2_start;
                while w2_end < n && bytes[w2_end].is_ascii_alphabetic() {
                    w2_end += 1;
                }
                if w2_end > w2_start {
                    let w2_low = input[w2_start..w2_end].to_ascii_lowercase();
                    if let Some(v2) = parse_en_number_word(&w2_low)
                        && (1..=9).contains(&v2)
                    {
                        val += v2;
                        num_end = w2_end;
                    }
                }
            }
            // Check explicit clock/unit right after a single space (`p.m.`, `a.m.`, `pm`, `am`,
            // `percent`, `%`, `GB`, `MB`, `KB`, `TB`, `ms`, `Hz`, `fps`, `bit`, `bits`).
            if num_end < n && bytes[num_end] == b' ' {
                let tail = &input[num_end + 1..];
                let tail_low = tail.to_ascii_lowercase();
                let clock_match = ["p.m.", "a.m.", "pm", "am"].iter().find_map(|&m| {
                    if tail_low.starts_with(m) {
                        let after = tail.as_bytes().get(m.len()).copied();
                        if after.is_none_or(|b| !b.is_ascii_alphanumeric()) {
                            return Some((&tail[..m.len()], num_end + 1 + m.len()));
                        }
                    }
                    None
                });
                if let Some((clk, after_clk)) = clock_match {
                    out.push_str(&val.to_string());
                    out.push(' ');
                    out.push_str(clk);
                    i = after_clk;
                    continue;
                }
                if tail_low.starts_with("percent")
                    && tail
                        .as_bytes()
                        .get(7)
                        .is_none_or(|b| !b.is_ascii_alphanumeric())
                {
                    out.push_str(&val.to_string());
                    out.push('%');
                    i = num_end + 1 + 7;
                    continue;
                }
                let unit_match = [
                    "gb", "mb", "kb", "tb", "ms", "hz", "khz", "mhz", "ghz", "fps",
                ]
                .iter()
                .find_map(|&u| {
                    if tail_low.starts_with(u)
                        && tail
                            .as_bytes()
                            .get(u.len())
                            .is_none_or(|b| !b.is_ascii_alphanumeric())
                    {
                        return Some((&tail[..u.len()], num_end + 1 + u.len()));
                    }
                    None
                });
                if let Some((u_orig, after_u)) = unit_match {
                    out.push_str(&val.to_string());
                    out.push(' ');
                    out.push_str(u_orig);
                    i = after_u;
                    continue;
                }
                if (tail_low.starts_with("bits")
                    && tail
                        .as_bytes()
                        .get(4)
                        .is_none_or(|b| !b.is_ascii_alphanumeric()))
                    || (tail_low.starts_with("bit")
                        && tail
                            .as_bytes()
                            .get(3)
                            .is_none_or(|b| !b.is_ascii_alphanumeric()))
                {
                    let ulen = if tail_low.starts_with("bits") { 4 } else { 3 };
                    out.push_str(&val.to_string());
                    out.push('-');
                    out.push_str(&tail_low[..ulen]);
                    i = num_end + 1 + ulen;
                    continue;
                }
            }
        }
        out.push_str(w1);
    }
    out
}

/// Repairs obvious ASR pause-induced mid-clause periods (`但是。这个` -> `但是，这个`,
/// `改输入法的。一些` -> `改输入法的一些`, `去掉很多。口语化的` -> `去掉很多口语化的`),
/// repeated spoken stutters (`那个那个` -> `那个`, `输输出` -> `输出`, `古籍，古籍字` -> `古籍字`),
/// and spoken self-correction false starts (`如果比如说是` -> `比如说是`).
#[allow(clippy::too_many_lines)]
fn repair_pause_periods_and_stutters(input: &str) -> String {
    const CONJ_TO_COMMA: &[&str] = &[
        "但是。",
        "不过。",
        "而且。",
        "并且。",
        "因为。",
        "所以。",
        "如果。",
        "假如。",
        "要是。",
        "另外。",
        "然后。",
        "虽然。",
        "尽管。",
    ];
    const DE_PERIOD_CONTINUATIONS: &[&str] = &[
        "的。一些",
        "的。东西",
        "的。问题",
        "的。地方",
        "的。时候",
        "的。结果",
        "的。效果",
        "的。模型",
        "的。内容",
        "的。表达",
        "的。话",
        "一些。问题",
        "一些。情况",
        "很多。口语",
        "很多。东西",
        "很多。问题",
        "很多。地方",
        "很多。时候",
        "非常。多",
        "更加。书面",
        "更加。舒服",
    ];
    const PAUSE_PERIOD_TO_COMMA: &[(&str, &str)] =
        &[("一些。就是", "一些，就是"), ("一些。比如", "一些，比如")];
    const FALSE_START_REPAIRS: &[(&str, &str)] = &[
        ("如果，比如", "比如"),
        ("如果比如", "比如"),
        ("假如，比如", "比如"),
        ("假如比如", "比如"),
        ("要是，比如", "比如"),
        ("要是比如", "比如"),
        ("就是，比如", "比如"),
        ("就是比如", "比如"),
        ("然后，比如", "比如"),
        ("然后比如", "比如"),
        ("但是，不过", "不过"),
        ("但是不过", "不过"),
    ];

    // 1. Collapse repeated discourse/conjunction stutters (`那个那个`, `如果如果`, `比如比如`, …).
    let mut text = input.to_string();
    for dup in [
        "那个那个",
        "这个这个",
        "就是就是",
        "然后然后",
        "其实其实",
        "如果如果",
        "比如比如",
        "因为因为",
        "但是但是",
        "所以所以",
        "我们我们",
    ] {
        let half = &dup[..dup.len() / 2];
        while text.contains(dup) {
            text = text.replace(dup, half);
        }
    }
    // Common single-char technical/verb stutter (`输输出` -> `输出`, `模模型` -> `模型`).
    for (stutter, clean) in [
        ("输输出", "输出"),
        ("输输入", "输入"),
        ("模模型", "模型"),
        ("语语音", "语音"),
        ("问问题", "问题"),
        ("系系统", "系统"),
    ] {
        if text.contains(stutter) {
            text = text.replace(stutter, clean);
        }
    }

    // 2. Collapse spoken false-start introducers (`如果比如说是` -> `比如说是`) outside quotes.
    for &(pat, repl) in FALSE_START_REPAIRS {
        if text.contains(pat) {
            text = replace_outside_quotes(&text, pat, repl);
        }
    }

    // 3. Collapse cross-comma phrase restarts (`这种大量的古籍，古籍字` -> `这种大量的古籍字`,
    //    `回退，回退机制` -> `回退机制`) outside quotes.
    text = collapse_comma_prefix_restarts(&text);

    // 4. Replace spurious period immediately after a conjunction (`但是。` -> `但是，`) when more
    //    text follows.
    for pat in CONJ_TO_COMMA {
        let repl = &pat[..pat.len() - '。'.len_utf8()];
        let mut next = String::with_capacity(text.len());
        let mut rest = text.as_str();
        while let Some(pos) = rest.find(pat) {
            next.push_str(&rest[..pos]);
            let after = &rest[pos + pat.len()..];
            if after.trim().is_empty() {
                next.push_str(pat);
            } else {
                next.push_str(repl);
                next.push('，');
            }
            rest = after;
        }
        next.push_str(rest);
        text = next;
    }

    for &(pat, repl) in PAUSE_PERIOD_TO_COMMA {
        if text.contains(pat) {
            text = replace_outside_quotes(&text, pat, repl);
        }
    }

    // 5. Drop spurious period after `的` or degree adverbs (`很多`/`非常`/`更加`/`比较`) when
    //    directly followed by a continuing noun phrase (`改输入法的。一些` -> `改输入法的一些`,
    //    `去掉很多。口语化的` -> `去掉很多口语化的`).
    for pat in DE_PERIOD_CONTINUATIONS {
        if text.contains(pat) {
            let fixed = pat.replace('。', "");
            text = text.replace(pat, &fixed);
        }
    }

    text
}

fn is_cjk_hanzi(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
}

fn quoted_char_mask(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len()];
    let mut cjk_depth = 0usize;
    let mut in_ascii_dq = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if matches!(ch, '“' | '「' | '『') {
            cjk_depth += 1;
            mask[idx] = true;
            continue;
        }
        if matches!(ch, '”' | '」' | '』') {
            mask[idx] = true;
            cjk_depth = cjk_depth.saturating_sub(1);
            continue;
        }
        if ch == '"' {
            in_ascii_dq = !in_ascii_dq;
            mask[idx] = true;
            continue;
        }
        mask[idx] = cjk_depth > 0 || in_ascii_dq;
    }
    mask
}

fn replace_outside_quotes(input: &str, pat: &str, repl: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let pat_chars: Vec<char> = pat.chars().collect();
    let plen = pat_chars.len();
    if plen == 0 || chars.len() < plen {
        return input.to_string();
    }
    let quoted = quoted_char_mask(&chars);
    let mut out = String::with_capacity(input.len());
    let mut i = 0usize;
    while i < chars.len() {
        if i + plen <= chars.len()
            && !quoted[i..i + plen].iter().any(|&q| q)
            && chars[i..i + plen] == pat_chars[..]
        {
            out.push_str(repl);
            i += plen;
        } else {
            out.push(chars[i]);
            i += 1;
        }
    }
    out
}

/// Collapses spoken cross-comma prefix restarts like `古籍，古籍字` -> `古籍字` and
/// `回退，回退机制` -> `回退机制`, while preserving quoted text and natural greetings/affirmations.
fn collapse_comma_prefix_restarts(input: &str) -> String {
    const PROTECTED_REPEATS: &[&str] = &[
        "你好", "谢谢", "好的", "是的", "对的", "没错", "加油", "哈哈", "拜拜",
    ];
    let chars: Vec<char> = input.chars().collect();
    if chars.len() < 6 {
        return input.to_string();
    }
    let quoted = quoted_char_mask(&chars);
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        let mut skipped = false;
        if !quoted[i] && is_cjk_hanzi(chars[i]) {
            for len in (2..=4).rev() {
                // Match `X` + (`，` | `、`) + `X` + `<continuing CJK char>`.
                if i + len * 2 + 1 < chars.len()
                    && matches!(chars[i + len], '，' | '、')
                    && is_cjk_hanzi(chars[i + len * 2 + 1])
                    && chars[i..i + len].iter().all(|&c| is_cjk_hanzi(c))
                    && !quoted[i..=i + len * 2].iter().any(|&q| q)
                    && chars[i..i + len] == chars[(i + len + 1)..=(i + len * 2)]
                {
                    let phrase: String = chars[i..i + len].iter().collect();
                    if !PROTECTED_REPEATS.contains(&phrase.as_str()) {
                        // Skip the aborted first `X，` so only the completed `X<cont>` remains.
                        i += len + 1;
                        skipped = true;
                        break;
                    }
                }
            }
        }
        if !skipped {
            out.push(chars[i]);
            i += 1;
        }
    }
    out.into_iter().collect()
}

/// Applies deterministic written-style cleanup for [`VoiceOutputStyle::WrittenPolish`] before
/// optional `BI-12L` perplexity-gated semantic filler pruning in `chime-core`.
fn polish_spoken_clauses(input: &str) -> String {
    let mut text = input.to_string();
    // 1. Remove standalone punctuated `，那个，` / `^那个，` and spoken padding phrases.
    for (pat, repl) in [
        ("，那个，", "，"),
        ("。那个，", "。"),
        ("，就是说，", "，"),
        ("，就是说", "，"),
        ("，对吧？", "。"),
        ("，对吧，", "，"),
        ("，是吧？", "。"),
        ("，是吧，", "，"),
        ("呢呀什么的", "之类的"),
        ("，这样。", "。"),
    ] {
        if text.contains(pat) {
            text = text.replace(pat, repl);
        }
    }
    if let Some(rest) = text.strip_prefix("那个，") {
        text = rest.to_string();
    }
    // 2. Strip high-confidence clause-boundary `，那个` when followed directly by a verb/adverb
    //    (`可以，那个发布了` -> `可以发布了`, `觉得，那个可以先` -> `觉得可以先`).
    for verb in [
        "发布", "开始", "试", "做", "看", "跑", "改", "加", "删", "换", "发", "提", "合并", "升级",
        "下载", "安装", "可以", "应该", "需要", "直接", "先", "再", "把",
    ] {
        let pat = format!("，那个{verb}");
        if text.contains(&pat) {
            text = text.replace(&pat, verb);
        }
    }
    let chars: Vec<char> = text.chars().collect();
    let tidied = tidy_punctuation(&chars);
    if has_meaningful_content(&tidied) {
        tidied
    } else {
        input.to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::{VoiceOutputStyle, clean_transcript, clean_transcript_with_style};

    #[test]
    fn removes_chinese_hesitation_fillers_reported_in_live_test() {
        let input =
            "Hello，我现在觉得怎么样？呃，这个听写的效果如何？我觉得还可以再更好的improve。";
        assert_eq!(
            clean_transcript(input),
            "Hello，我现在觉得怎么样？这个听写的效果如何？我觉得还可以再更好的improve。"
        );
    }

    #[test]
    fn removes_leading_and_mid_sentence_zh_fillers_cleanly() {
        assert_eq!(clean_transcript("呃，我觉得可以。"), "我觉得可以。");
        assert_eq!(
            clean_transcript("嗯，好的，啊，我们明天见。"),
            "好的，我们明天见。"
        );
        assert_eq!(
            clean_transcript("这个方案，呃，我觉得还需要讨论一下。"),
            "这个方案，我觉得还需要讨论一下。"
        );
        assert_eq!(
            clean_transcript("额……我想一下，呃呃，算了。"),
            "我想一下，算了。"
        );
        assert_eq!(clean_transcript("好的，嗯。"), "好的。");
        assert_eq!(
            clean_transcript("这个怎么样？呃我觉得可以。"),
            "这个怎么样？我觉得可以。"
        );
    }

    #[test]
    fn preserves_modal_particles_real_words_and_single_word_replies() {
        assert_eq!(
            clean_transcript("你好啊！今天天气真好啊。"),
            "你好啊！今天天气真好啊。"
        );
        assert_eq!(
            clean_transcript("他的额头有点烫，金额是100元。"),
            "他的额头有点烫，金额是100元。"
        );
        assert_eq!(clean_transcript("他经常呃逆。"), "他经常呃逆。");
        assert_eq!(clean_transcript("嗯。"), "嗯。");
        assert_eq!(clean_transcript("啊？"), "啊？");
    }

    #[test]
    fn removes_mid_clause_hesitation_fillers_without_preceding_comma() {
        let input = "就是尽量不要让呃GPU空转。那注意每一版的这个训练，都要呃质量要比前一版要好。\
                     你要有一个很好的呃对比的标准。你要去想办法去呃，通过这个Judge去看。还有呃，\
                     其他一些周边的辅助的模型。";
        assert_eq!(
            clean_transcript(input),
            "就是尽量不要让GPU空转。注意每一版的这个训练，都要质量要比前一版要好。\
             你要有一个很好的对比的标准。你要去想办法去通过这个Judge去看。\
             还有其他一些周边的辅助的模型。"
        );
    }

    #[test]
    fn removes_discourse_na_and_normalizes_alphanumeric_codes_from_live_dictation() {
        let input = "可以把P零到P二都先做了，然后，你看一看申请GPU，如果能申请到G四，\
                     最好是G四或者是A一百的话，那就并行的去做P三。那你看一下刚才的这一段语音，\
                     对吧？P零到P二，那这个零和二应该用阿拉伯数字，而不是用中文。这里的这个“那”，\
                     也需要把它，作为filter word，移除掉，是吧？";
        assert_eq!(
            clean_transcript(input),
            "可以把P0到P2都先做了，然后，你看一看申请GPU，如果能申请到G4，最好是G4或者是A100的话，\
             那就并行的去做P3。你看一下刚才的这一段语音，对吧？P0到P2，\
             这个零和二应该用阿拉伯数字，而不是用中文。这里的这个“那”，也需要把它，作为filter \
             word，移除掉，是吧？"
        );
        // Guard against false positives on demonstratives and natural `一` collocations.
        assert_eq!(
            clean_transcript(
                "那么我们多说几句话。那个方案不错，那里也很快。AI一般不会错，UI一个按钮，\
                 GPU一直跑。"
            ),
            "那么我们多说几句话。那个方案不错，那里也很快。AI一般不会错，UI一个按钮，GPU一直跑。"
        );
        // Mid-clause `嗯` without surrounding comma (`如果使用嗯H100`), preserving `嗯了一声` /
        // `“嗯”`.
        assert_eq!(
            clean_transcript("如果使用嗯H100或者说G5，还是G4，是不是会更效率更快？他嗯了一声。"),
            "如果使用H100或者说G5，还是G4，是不是会更效率更快？他嗯了一声。"
        );
    }

    #[test]
    fn repairs_pause_periods_stutters_and_supports_three_output_styles() {
        let raw = "鉴于很多时候我们只是改输入法的。一些 bug \
                   呢呀什么的，但是。这个输输出的这个结果，可以，那个发布了。去掉很多。\
                   口语化的表达。";
        assert_eq!(clean_transcript_with_style(raw, VoiceOutputStyle::Raw), raw);
        let light = clean_transcript_with_style(raw, VoiceOutputStyle::LightClean);
        assert!(light.contains("改输入法的一些"));
        assert!(light.contains("但是，这个输出"));
        assert!(light.contains("去掉很多口语化的表达"));

        let polished = clean_transcript_with_style(raw, VoiceOutputStyle::WrittenPolish);
        assert!(polished.contains("可以发布了"));
        assert!(polished.contains("之类的"));
        // Real demonstratives must remain untouched even in WrittenPolish.
        assert_eq!(
            clean_transcript_with_style(
                "把那个模型挪掉，那个方案不错。",
                VoiceOutputStyle::WrittenPolish
            ),
            "把那个模型挪掉，那个方案不错。"
        );
    }

    #[test]
    fn removes_english_hesitation_fillers_and_fixes_capitalization() {
        assert_eq!(
            clean_transcript("Um, I think, uh, we can ship this. Ah, let's check."),
            "I think, we can ship this. Let's check."
        );
        assert_eq!(
            clean_transcript("Uh... what about umbrella and ahead?"),
            "What about umbrella and ahead?"
        );
        assert_eq!(
            clean_transcript("I have a car and an apple, uh-huh."),
            "I have a car and an apple, uh-huh."
        );
    }

    #[test]
    fn converts_spoken_versions_and_decimals_while_preserving_clock_times() {
        assert_eq!(
            clean_transcript(
                "这样可以出一个零点一九点一的版本。我看到了一个问题，就是零点一九点一。"
            ),
            "这样可以出一个0.19.1的版本。我看到了一个问题，就是0.19.1。"
        );
        assert_eq!(
            clean_transcript("零点十九点一和一点零点零，以及一九二点一六八点一点一。"),
            "0.19.1和1.0.0，以及192.168.1.1。"
        );
        assert_eq!(
            clean_transcript(
                "Qwen3 ASR零点六B模型，速度提升了两点五倍，只需零点三秒，占用约一点八GB。"
            ),
            "Qwen3 ASR0.6B模型，速度提升了2.5倍，只需0.3秒，占用约1.8GB。"
        );
        assert_eq!(
            clean_transcript("圆周率是三点一四一五九，版本二点零。"),
            "圆周率是3.14159，版本2.0。"
        );
        assert_eq!(
            clean_transcript(
                "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
            ),
            "今天下午三点半，明天早上八点十五出发，现在两点钟，零点十五分到了，他有一点累。"
        );
    }

    #[test]
    fn repairs_false_start_self_corrections_and_comma_prefix_restarts() {
        assert_eq!(
            clean_transcript(
                "如果遇到苹方字符集未收录的极生僻字，如果比如说是Unicode扩展B、C、D。\
                 这种大量的古籍，古籍字或者人名地名用字。"
            ),
            "如果遇到苹方字符集未收录的极生僻字，比如说是Unicode扩展B、C、D。\
             这种大量的古籍字或者人名地名用字。"
        );
        assert_eq!(
            clean_transcript("我在思考的过程中会有一些。就是思维的回退。"),
            "我在思考的过程中会有一些，就是思维的回退。"
        );
        // Quoted mentions and greetings must stay untouched.
        assert_eq!(
            clean_transcript("一开始是说：“如果”，然后又改口说：“比如说。”你好，你好吗？"),
            "一开始是说：“如果”，然后又改口说：“比如说。”你好，你好吗？"
        );
    }

    #[test]
    fn tidy_punctuation_enforces_precedence_lattice() {
        assert_eq!(
            clean_transcript("未来怎么办？呃，我觉得应该存下来。"),
            "未来怎么办？我觉得应该存下来。"
        );
        assert_eq!(clean_transcript("好的，呃。"), "好的。");
        assert_eq!(clean_transcript("是吗？。"), "是吗？");
        assert_eq!(clean_transcript("真的吗！？"), "真的吗！");
        assert_eq!(clean_transcript("等等...好吧。"), "等等...好吧。");
    }

    #[test]
    fn bilingual_technical_itn_normalizes_specs_and_preserves_prose() {
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "底层语音模型升级，M5 Pro六十四GB释放实力，三bit五十一K四bit完整一百五十一K词表。"
            ),
            "底层语音模型升级，M5 Pro 64GB释放实力，3-bit 51K 4-bit完整151K词表。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("Let's have a meeting, four p.m. tomorrow."),
            "Let's have a meeting, 4 p.m. tomorrow."
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "古希腊的都可以生成四K，准确率百分之九十八点八。"
            ),
            "古希腊的都可以生成4K，准确率98.8%。"
        );
        // Single-letter technical designators + Chinese digits (`P零、P一` -> `P0、P1`, `M五 Pro`
        // -> `M5 Pro`, `H一百` -> `H100`, `L二` -> `L2`) while preserving `A一下` / `B一个` prose.
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "P零、P一都可以做，M五 Pro和H一百也行，A一下B一个不动。"
            ),
            "P0、P1都可以做，M5 Pro和H100也行，A一下B一个不动。"
        );
        // Spaced uppercase acronyms & single-char CJK stutters (`A T P` -> `ATP`, `测测试集` ->
        // `测试集`) while keeping 2-letter English prose (`A B test`) and legitimate Chinese AA
        // reduplications intact.
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "A T P的首页加载很慢，I S B N数据库和测测试集，还有按按钮，好好看看慢慢想想等等。"
            ),
            "ATP的首页加载很慢，ISBN数据库和测试集，还有按钮，好好看看慢慢想想等等。"
        );
        assert_eq!(
            super::normalize_bilingual_technical_itn("We ran an A B test on this."),
            "We ran an A B test on this."
        );
        // Natural prose & idiomatic Chinese/English numbers must stay untouched.
        assert_eq!(
            super::normalize_bilingual_technical_itn(
                "我们明天下午五点开个小会，看看这两句，从第一性原理出发，one of two people。"
            ),
            "我们明天下午五点开个小会，看看这两句，从第一性原理出发，one of two people。"
        );
    }
}
