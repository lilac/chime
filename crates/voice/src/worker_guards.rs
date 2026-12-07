//! Permanent systems safety guards and Chime Deliver Protocol v1 parser extracted from
//! `worker.rs` (`clade:RFC-64` M5.4).
//!
//! Pure, deterministic functions enforcing anti-swallow, anti-truncation, anti-prev-leak,
//! rewrite validity, and doubled-character hallucination recovery invariants.

/// Exact ASCII prefixes for Chime Deliver Protocol v1 (MECE 3-action algebra) and Wave 4
/// single-pass `[REPLACE]` backwards compatibility.
pub(crate) const REPLACE_PREFIX: &str = "[REPLACE]";
pub(crate) const APPEND_PREFIX: &str = "[APPEND]";
pub(crate) const REWRITE_PREFIX: &str = "[REWRITE]";
pub(crate) const NOOP_PREFIX: &str = "[NOOP]";

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum DeliverAction<'a> {
    Append(&'a str),
    Rewrite(&'a str),
    Noop,
}

/// Parses Pass 2 (`mode: deliver`) MECE 3-action output (`[APPEND]`, `[REWRITE]`, `[NOOP]`).
///
/// Safety invariant: when `allow_rewrite` is `false` (no `prev:` utterance was provided to the
/// model), `[REWRITE]` is downgraded to `Append` so the host can never delete unrelated text.
pub(crate) fn parse_deliver_output(raw: &str, allow_rewrite: bool) -> DeliverAction<'_> {
    let trimmed = raw.trim();
    if trimmed == NOOP_PREFIX || trimmed.starts_with(NOOP_PREFIX) {
        return DeliverAction::Noop;
    }
    if let Some(rest) = trimmed.strip_prefix(REWRITE_PREFIX) {
        let body = rest.trim_start();
        if allow_rewrite {
            return DeliverAction::Rewrite(body);
        }
        return DeliverAction::Append(body);
    }
    if let Some(rest) = trimmed.strip_prefix(APPEND_PREFIX) {
        return DeliverAction::Append(rest.trim_start());
    }
    if let Some(rest) = trimmed.strip_prefix(REPLACE_PREFIX) {
        let body = rest.trim_start();
        if allow_rewrite {
            return DeliverAction::Rewrite(body);
        }
        return DeliverAction::Append(body);
    }
    // Malformed / BPE-truncated action prefixes anchored at index 0 (flight-recorder #74:
    // `[APP]app的话...` when `[APPEND]` collided with leading `app`). Strip them cleanly so
    // literal protocol brackets can never leak onto the user's screen.
    if trimmed == "[NOOP" {
        return DeliverAction::Noop;
    }
    for bad_rewrite in ["[REW]", "[REWR]", "[REPL]", "[REWRITE "] {
        if let Some(rest) = trimmed.strip_prefix(bad_rewrite) {
            let body = rest.trim_start();
            if allow_rewrite {
                return DeliverAction::Rewrite(body);
            }
            return DeliverAction::Append(body);
        }
    }
    for bad_append in ["[APP]", "[APEND]", "[APPEND "] {
        if let Some(rest) = trimmed.strip_prefix(bad_append) {
            return DeliverAction::Append(rest.trim_start());
        }
    }
    DeliverAction::Append(trimmed)
}

/// Builds the exact Pass 2 (`mode: deliver`) system prompt mirrored token-for-token with
/// `tools/train_asr_wave5_deliver.py::build_deliver_prompt_text`, optionally prepending lifetime
/// personal entities retrieved via `< 0.5 ms` Phonetic RAG (`Pass 1 -> Pass 2`).
/// Builds the Pass 2 `mode: deliver` system prompt strictly from unified phonetic RAG hits
/// (covering CJK, ASCII/alphanumeric, `.imepack` dictionaries, and active-screen entities through
/// one single `PhoneticMemoryIndex` retrieval path — never injecting unfiltered global terms).
pub(crate) fn build_deliver_system_prompt_with_rag(
    rag_terms: &[String],
    prev_commit: &str,
) -> String {
    let mut lines = Vec::with_capacity(3);
    lines.push("mode: deliver".to_string());

    let mut merged: Vec<&str> = Vec::with_capacity(rag_terms.len());
    for t in rag_terms {
        let trimmed = t.trim();
        if !trimmed.is_empty() && !merged.contains(&trimmed) {
            merged.push(trimmed);
            if merged.len() >= 14 {
                break;
            }
        }
    }
    if !merged.is_empty() {
        let terms_line = merged.join(", ");
        if terms_line.chars().count() <= 220 {
            lines.push(format!("terms: {terms_line}"));
        }
    }
    let prev = prev_commit.trim();
    if !prev.is_empty() {
        lines.push(format!("prev: {prev}"));
    }
    lines.join("\n")
}

/// Counts substantive content characters (excluding hesitation fillers and punctuation) for
/// anti-truncation and anti-swallow guards.
/// Counts substantive characters after deduplicating repeated identical clauses/words (e.g.
/// `而写一个 postmodern，postmodern，postmodern。` -> `而写一个 postmodern`), so legitimate
/// stutter cleanup by Pass 2 is never misclassified as truncation (#135).
pub(crate) fn count_dedup_substantive_chars(text: &str) -> usize {
    let mut seen: Vec<String> = Vec::new();
    let mut total = 0usize;
    for clause in text.split(|c: char| {
        matches!(
            c,
            '，' | '。' | '！' | '？' | '、' | '；' | ',' | '.' | '!' | '?' | ';'
        )
    }) {
        let norm: String = clause
            .trim()
            .to_ascii_lowercase()
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        if norm.is_empty() {
            continue;
        }
        // Skip exact duplicate clauses or standalone trailing echoes of an already-seen token.
        let is_repeat = seen.iter().any(|prev| {
            prev == &norm
                || (norm.chars().count() >= 2
                    && prev
                        .split(|c: char| !c.is_alphanumeric())
                        .any(|tok| tok == norm))
        });
        if !is_repeat {
            total += count_substantive_chars(clause);
            seen.push(norm);
        }
    }
    total
}

pub(crate) fn count_substantive_chars(text: &str) -> usize {
    text.chars()
        .filter(|&c| {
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
                        | ';'
                        | ':'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '哦'
                        | '噢'
                        | '哎'
                        | '唉'
                        | '哼'
                )
        })
        .count()
}

/// First-principles safety guard against Pass 2 or `Rewrite-LoRA` swallowing a meaningful utterance
/// with `[NOOP]` / `CANCEL`.
///
/// Lifetime flight-recorder audit (`N=763` real dictations): model-predicted semantic `[NOOP]` had
/// `0/15` (`0.0%`) precision and `15/15` (`100%`) false positives on normal sentences (`大样。`,
/// `No.`, `还是先不做了。`, `那这些可以都删掉了。`, `在听写这块。`), while macOS users already have
/// deterministic `Esc` (abort) and `Cmd+Z` (undo).
///
/// Therefore semantic `[NOOP]`/`CANCEL` is abolished: empty discard is ONLY permitted when `draft`
/// contains **0** substantive characters (empty, pure punctuation, or pure hesitation fillers
/// `呃`/`嗯`/`啊`/`哦`/`额`/`um`/`uh`/`hmm`).
pub(crate) fn should_allow_noop(draft: &str) -> bool {
    const EN_FILLERS: &[&str] = &["um", "uh", "hmm", "hm", "er", "ah", "eh", "mm"];
    let trimmed = draft.trim();
    if trimmed.is_empty() {
        return true;
    }
    let lower = trimmed.to_ascii_lowercase();
    let stripped_zh = trimmed.replace("那个", "").replace('额', "");
    if count_substantive_chars(&stripped_zh) == 0 {
        return true;
    }
    // Also allow pure English hesitation utterances (`"um, uh..."`) with no real words.
    let ascii_words: Vec<&str> = lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    !ascii_words.is_empty()
        && !stripped_zh
            .chars()
            .any(|c| !c.is_ascii() && c.is_alphanumeric())
        && ascii_words.iter().all(|w| EN_FILLERS.contains(w))
}

/// Returns `true` when `draft` contains an explicit mid-sentence self-correction (`不对` /
/// `说错了` / `应该是` / `改成` / `换成`) followed by `>= 4` substantive replacement chars (e.g.
/// flight-recorder #29: `...吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。`),
/// yet Pass 2 kept the pre-correction clause and prematurely hit EOS before the correction tail.
pub(crate) fn dropped_self_correction_tail(draft: &str, body: &str) -> bool {
    const SELF_CORRECTION_CUES: &[&str] = &["不对", "说错了", "写错了", "应该是", "改成", "换成"];
    let Some(cue_end) = SELF_CORRECTION_CUES
        .iter()
        .filter_map(|cue| draft.rfind(cue).map(|pos| pos + cue.len()))
        .max()
    else {
        return false;
    };
    let post_chars: Vec<char> = draft[cue_end..]
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '，' | '。'
                        | '！'
                        | '？'
                        | '、'
                        | ','
                        | '.'
                        | '!'
                        | '?'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '吧'
                        | '呢'
                        | '嘛'
                )
        })
        .collect();
    if post_chars.len() < 4 {
        return false;
    }
    let body_tail: String = body
        .chars()
        .rev()
        .take(post_chars.len().saturating_add(16))
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let tail_window: &[char] = &post_chars[post_chars.len().saturating_sub(4)..];
    let tail_kept = tail_window
        .iter()
        .filter(|&&c| body_tail.contains(c))
        .count();
    if tail_kept.saturating_mul(100) < tail_window.len().saturating_mul(50) {
        return true;
    }
    // Check contiguous final bigrams (`文字` / `吞文`) so a shared character from the
    // pre-correction phrase (`数字` sharing `字`) cannot mask a swallowed self-correction tail.
    // Skip when the final bigram is purely Chinese numerals that ITN legitimately rewrites to ASCII
    // digits.
    let is_zh_numeral = |c: char| "零一二两三四五六七八九十百千万点".contains(c);
    let last_two: String = post_chars[post_chars.len() - 2..].iter().collect();
    let prev_two: String = post_chars[post_chars.len() - 3..post_chars.len() - 1]
        .iter()
        .collect();
    let last_is_numeral = last_two.chars().all(is_zh_numeral);
    !last_is_numeral && !body_tail.contains(&last_two) && !body_tail.contains(&prev_two)
}

/// Permanent safety circuit breaker (#52): catches premature EOS right at a trailing hesitation
/// (`...让 GPU 能够，呃，去干那些，有高价值的事情。` -> `...让 GPU 能够。`) where overall
/// retention is high (`~88%`) yet the entire final substantive clause (`>= 6` content chars) was
/// silently dropped. Explicitly exempts Mode-K spoken gloss endings (`骨头的骨、架子的架`,
/// `工作的那个Work`) and numeral/ITN endings so native model polish is never blocked.
pub(crate) fn dropped_trailing_clause(draft: &str, body: &str) -> bool {
    const GLOSS_EXEMPT_CUES: &[&str] = &[
        "的那个",
        "那个",
        "的骨",
        "的架",
        "的张",
        "的李",
        "的伟",
        "的基",
        "的座",
        "的字",
        "的帖",
        "的贴",
        "算了",
        "不用了",
        "没事",
        "就是这样",
        "对吧",
        "好吧",
    ];
    let d_chars: Vec<char> = draft
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    '，' | '。'
                        | '！'
                        | '？'
                        | '、'
                        | ','
                        | '.'
                        | '!'
                        | '?'
                        | '呃'
                        | '嗯'
                        | '啊'
                        | '吧'
                        | '呢'
                        | '嘛'
                        | '呀'
                        | '哦'
                )
        })
        .collect();
    let b_chars: Vec<char> = body
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(c, '，' | '。' | '！' | '？' | '、' | ',' | '.' | '!' | '?')
        })
        .collect();
    if d_chars.len() < 16 || b_chars.len() + 6 > d_chars.len() {
        return false;
    }
    // Check if the trailing 18 chars of `draft` look like a Mode-K character/bilingual gloss
    // (`X的Y，Z的W` or `工作的那个Work`), which Pass 2 is SUPPOSED to elide.
    let draft_tail_str: String = draft
        .chars()
        .rev()
        .take(20)
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    let de_count = draft_tail_str.chars().filter(|&c| c == '的').count();
    if de_count >= 2 || GLOSS_EXEMPT_CUES.iter().any(|c| draft_tail_str.contains(c)) {
        return false;
    }
    let is_zh_numeral = |c: char| "零一二两三四五六七八九十百千万点".contains(c);
    let last_two: String = d_chars[d_chars.len() - 2..].iter().collect();
    let prev_two: String = d_chars[d_chars.len() - 3..d_chars.len() - 1]
        .iter()
        .collect();
    let earlier_two: String = d_chars[d_chars.len() - 4..d_chars.len() - 2]
        .iter()
        .collect();
    if last_two.chars().any(is_zh_numeral) || last_two.chars().any(|c| c.is_ascii_alphanumeric()) {
        return false;
    }
    let body_tail: String = b_chars
        .iter()
        .rev()
        .take(18)
        .copied()
        .collect::<Vec<char>>()
        .into_iter()
        .rev()
        .collect();
    !body_tail.contains(&last_two)
        && !body_tail.contains(&prev_two)
        && !body_tail.contains(&earlier_two)
}

/// Returns `true` when `seg` is a standalone Mode-K spoken spelling / character-gloss sentence
/// (e.g. flight-recorder #73: `"骨架的，呃，那两个字是骨头的骨和架构的架。"` or
/// `"骨头的骨，架子的架。"`) that Pass 2 is SUPPOSED to elide cleanly after disambiguating the
/// target word in the preceding sentence.
pub(crate) fn is_character_gloss_sentence(seg: &str) -> bool {
    const EXPLICIT_GLOSS_MARKERS: &[&str] = &[
        "那两个字是",
        "这两个字是",
        "那个字是",
        "这个字是",
        "那几个字是",
        "这几个字是",
        "怎么写",
        "的那个",
        "就是那个",
        "不是那个",
    ];
    if EXPLICIT_GLOSS_MARKERS.iter().any(|m| seg.contains(m)) {
        return true;
    }
    let sub_cnt = count_substantive_chars(seg);
    if sub_cnt > 28 {
        return false;
    }
    // Check for repeated `X的Y` single-character gloss clauses (e.g. `骨头的骨和架构的架`).
    let chars: Vec<char> = seg.chars().collect();
    let mut single_char_gloss_hits = 0usize;
    for i in 1..chars.len() {
        if chars[i] == '的' && i + 1 < chars.len() {
            let next = chars[i + 1];
            let after_next = chars.get(i + 2).copied();
            let next_is_cjk = ('\u{4E00}'..='\u{9FFF}').contains(&next);
            let ends_gloss = after_next.is_none_or(|c| {
                matches!(
                    c,
                    '，' | '。' | '、' | '和' | '跟' | '与' | '；' | ',' | '.' | ' '
                )
            });
            if next_is_cjk && ends_gloss {
                single_char_gloss_hits += 1;
            }
        }
    }
    single_char_gloss_hits >= 2
}

/// Returns `true` when Pass 2 `[APPEND]` dropped an implausibly large fraction (`> 42%`) of a
/// substantive draft (`>= 12` content chars) OR silently deleted an entire complete sentence
/// (`>= 6` substantive chars ending in `？`/`！`/`。`, e.g. live flight-recorder #15:
/// `"你觉得这个方向如何？呃，好好点评一下……"` -> `"好好点评一下……"`) without any explicit
/// contradiction/restart cue.
pub(crate) fn is_severe_append_truncation(draft: &str, body: &str) -> bool {
    const FULL_RESTART_CUES: &[&str] = &[
        "重新说，",
        "重说一遍，",
        "删掉重写",
        "算了重新",
        "不对，",
        "不是，",
        "改成",
        "换成",
    ];
    const CONTRADICTION_CUES: &[&str] = &[
        "不对",
        "不是",
        "算了",
        "重说",
        "重新说",
        "删掉",
        "去掉",
        "改成",
        "换成",
        "划掉",
        "写错了",
    ];
    let d_cnt = count_substantive_chars(draft);
    if d_cnt < 12 {
        return false;
    }
    let b_cnt = count_substantive_chars(body);

    // Split `draft` into sentence segments once so both Rule 1 (whole-sentence deletion) and
    // Rule 4 (overall retention ratio) can cleanly exempt Mode-K spoken spelling-gloss sentences
    // (flight-recorder #73: Wave 10 natively elided `骨架的，呃，那两个字是骨头的骨和架构的架。`).
    let mut sentences: Vec<&str> = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in draft.char_indices() {
        if matches!(ch, '？' | '！' | '。' | '?' | '!') {
            let end = idx + ch.len_utf8();
            let seg = draft[start..end].trim();
            if count_substantive_chars(seg) >= 6 {
                sentences.push(seg);
            }
            start = end;
        }
    }
    if start < draft.len() {
        let tail = draft[start..].trim();
        if count_substantive_chars(tail) >= 6 {
            sentences.push(tail);
        }
    }

    // 1. Whole-sentence deletion guard (#15): if `draft` has >= 2 sentences separated by
    //    `？`/`！`/`。` and NO explicit contradiction cue, Pass 2 must never wipe out an entire
    //    substantive non-gloss sentence (>= 6 content chars) while keeping only the sibling.
    if !CONTRADICTION_CUES.iter().any(|c| draft.contains(c)) && sentences.len() >= 2 {
        for &seg in &sentences {
            if is_character_gloss_sentence(seg) {
                continue;
            }
            let seg_chars: Vec<char> = seg
                .chars()
                .filter(|&c| {
                    !c.is_whitespace()
                        && !matches!(
                            c,
                            '，' | '。' | '！' | '？' | ',' | '.' | '!' | '?' | '呃' | '嗯'
                        )
                })
                .collect();
            if seg_chars.len() >= 6 {
                let kept = seg_chars.iter().filter(|&&c| body.contains(c)).count();
                if kept.saturating_mul(100) < seg_chars.len().saturating_mul(30) {
                    return true;
                }
            }
        }
    }

    // 2. Self-correction tail swallow guard (#29).
    if dropped_self_correction_tail(draft, body) {
        return true;
    }

    // 3. Premature-EOS trailing-clause swallow guard (#52).
    if dropped_trailing_clause(draft, body) {
        return true;
    }

    // 4. Overall ratio truncation guard (#5, #8, #12), discounting both elided Mode-K gloss
    //    sentences and legitimate stutter / exact-repetition deduplication (`A，A，A -> A`, #135).
    let gloss_chars: usize =
        if sentences.len() >= 2 && sentences.iter().any(|s| !is_character_gloss_sentence(s)) {
            sentences
                .iter()
                .filter(|s| is_character_gloss_sentence(s))
                .map(|s| count_substantive_chars(s))
                .sum()
        } else {
            0
        };
    let dedup_d_cnt = count_dedup_substantive_chars(draft);
    let effective_d_cnt = d_cnt.min(dedup_d_cnt).saturating_sub(gloss_chars).max(1);
    if b_cnt.saturating_mul(100) >= effective_d_cnt.saturating_mul(58) {
        return false;
    }
    let lead_prefix: String = body.trim().chars().take(6).collect();
    let is_leading_truncation =
        !lead_prefix.is_empty() && draft.trim_start().starts_with(&lead_prefix);
    if is_leading_truncation {
        return true;
    }
    !FULL_RESTART_CUES.iter().any(|c| draft.contains(c))
}

/// Validates whether a Pass 2 `[REWRITE]` output is a genuine edit of `prev` rather than a false
/// rewrite that silently swallows `draft` (`body == prev`, flight-recorder #9) or erases `prev`
/// on a normal continuation (`#6`).
pub(crate) fn is_valid_rewrite_action(prev: &str, draft: &str, body: &str) -> bool {
    const DELETE_CUES: &[&str] = &[
        "删掉",
        "去掉",
        "撤回",
        "清空",
        "不要了",
        "写错了",
        "刚才那句不要",
        "划掉",
    ];
    const REPAIR_CUES: &[&str] = &[
        "不对",
        "不是",
        "改成",
        "换成",
        "改一下",
        "应该是",
        "写错了",
        "刚才那个",
        "重说",
        "删掉",
        "去掉",
        "撤回",
    ];
    let prev_t = prev.trim();
    let body_t = body.trim();
    if prev_t.is_empty() {
        return false;
    }
    // Never accept a `[REWRITE]` that reproduces `prev` verbatim — that silently drops `draft`!
    if body_t == prev_t && count_substantive_chars(draft) >= 4 {
        return false;
    }
    // Empty deletion requires an explicit delete cue.
    if body_t.is_empty() {
        return DELETE_CUES.iter().any(|c| draft.contains(c));
    }
    // Compute character overlap ratio with `prev`.
    let prev_chars: Vec<char> = prev_t
        .chars()
        .filter(|&c| !c.is_whitespace() && !matches!(c, '，' | '。' | '！' | '？' | ',' | '.'))
        .collect();
    if prev_chars.is_empty() {
        return false;
    }
    let has_repair_cue = REPAIR_CUES.iter().any(|c| draft.contains(c));
    let has_delete_cue = DELETE_CUES.iter().any(|c| draft.contains(c));
    let shared = prev_chars.iter().filter(|&&c| body_t.contains(c)).count();
    let overlap_pct = shared.saturating_mul(100) / prev_chars.len();
    // If `< 35%` of `prev` survives in `body` AND the user gave no explicit delete/repair cue,
    // treat it as a normal `[APPEND]` continuation rather than erasing `prev`!
    if overlap_pct < 35 && !has_repair_cue {
        return false;
    }
    // Even with a repair cue like `"错了"`, if `< 25%` of `prev` survives AND no explicit delete
    // cue was spoken, it is usually a comment *about* `prev` (`但是后面的这个句号是错的。`), not
    // an instruction to wipe out `prev`.
    if overlap_pct < 25 && !has_delete_cue {
        return false;
    }
    // Hallucination / prompt-echo grounding invariant (#64, #185): a genuine `[REWRITE]` must be
    // grounded in `prev ∪ draft`.
    // 1. For `>= 5` substantive chars, reject if `< 55%` appear in `prev ∪ draft` (#64).
    // 2. For short `2..=4` char `[REWRITE]` without an explicit repair/delete cue (#185:
    //    `prev="大样。"`, `draft="小样。"`, hallucinated `[REWRITE]这样。`), reject whenever `body`
    //    fabricates a char absent from `prev ∪ draft` AND drops `draft`'s novel characters.
    let body_chars: Vec<char> = body_t
        .chars()
        .filter(|&c| {
            !c.is_whitespace()
                && !matches!(c, '，' | '。' | '！' | '？' | '、' | ',' | '.' | '!' | '?')
        })
        .collect();
    // Destructive truncation guard (#252): a non-command `draft` without any explicit repair or
    // delete cue (e.g., stray single-char `draft="看"` while `prev` mentions "回退") must NEVER
    // wipe out a large chunk of `prev` via a pure-truncation `[REWRITE]`. Legitimate short entity
    // swaps (`prev="我用的是大样。"`, `draft="小样"` -> `body="我用的是小样。"`) preserve `prev`'s
    // length and pass unaffected.
    if !has_repair_cue && !has_delete_cue {
        let draft_len = count_substantive_chars(draft);
        let prev_len = prev_chars.len();
        let body_len = body_chars.len();
        if (prev_len >= body_len + 4 && body_len.saturating_mul(100) < prev_len.saturating_mul(70))
            || (draft_len <= 2 && prev_len >= body_len + 3)
        {
            return false;
        }
    }
    if body_chars.len() >= 5 {
        let grounded = body_chars
            .iter()
            .filter(|&&c| prev_t.contains(c) || draft.contains(c))
            .count();
        if grounded.saturating_mul(100) < body_chars.len().saturating_mul(55) {
            return false;
        }
    } else if body_chars.len() >= 2 && !has_repair_cue && !has_delete_cue {
        let has_ungrounded_char = body_chars
            .iter()
            .any(|&c| !prev_t.contains(c) && !draft.contains(c));
        let draft_novel_chars: Vec<char> = draft
            .chars()
            .filter(|&c| c.is_alphanumeric() && !prev_t.contains(c))
            .collect();
        let kept_any_novel =
            draft_novel_chars.is_empty() || draft_novel_chars.iter().any(|&c| body_t.contains(c));
        if has_ungrounded_char && !kept_any_novel {
            return false;
        }
    }
    true
}

/// First-principles `[APPEND]` boundary invariant (#139, #143, #144):
/// `[APPEND]` must emit ONLY the cleaned current utterance `draft`, leaving `prev` untouched in
/// the editor. When `prev` is present, Pass 2 can occasionally choose `[APPEND]` yet either:
/// 1. Echo/leak a multi-clause verbatim span from `prev` (`weighted >= 16`, `< 45%` grounded in
///    `draft`, e.g. #139 appending 38 chars of `prev`, or #143/#144 mis-tagging a full `[REWRITE]`
///    body as `[APPEND]`), OR
/// 2. Expand a short `draft` by `>= 4` extra CJK chars (`>= 8` weighted chars) whose ungrounded
///    characters come predominantly (`>= 60%`, `>= 8` weighted) from `prev` (e.g.
///    `prev="明天上午九点"`, `draft="十点"`, mis-tagged `[APPEND]明天上午十点`).
///
/// Callers then retry Pass 2 cleanly with `prev = ""` (preserving all `rag_hits`).
pub(crate) fn has_appended_prev_leak(prev: &str, draft: &str, body: &str) -> bool {
    let to_sub = |s: &str| -> Vec<char> {
        s.chars()
            .filter(|c| c.is_alphanumeric())
            .map(|c| c.to_ascii_lowercase())
            .collect()
    };
    let char_weight = |c: char| -> usize { if c.is_ascii() { 1 } else { 2 } };
    let seq_weight = |seq: &[char]| -> usize { seq.iter().copied().map(char_weight).sum() };

    let p_seq = to_sub(prev);
    let b_seq = to_sub(body);
    if p_seq.len() < 4 || b_seq.len() < 4 {
        return false;
    }
    let d_seq = to_sub(draft);

    // Invariant 1: maximal contiguous verbatim span shared by `body` and `prev` (`weight >= 16`)
    // that is ungrounded (`< 45%`) in `draft`.
    if p_seq.len() >= 8 && b_seq.len() >= 8 {
        let mut prev_row = vec![0usize; p_seq.len() + 1];
        let mut curr_row = vec![0usize; p_seq.len() + 1];

        for (bi, &bc) in b_seq.iter().enumerate() {
            curr_row[0] = 0;
            for (pi, &pc) in p_seq.iter().enumerate() {
                if bc == pc {
                    let len = prev_row[pi] + 1;
                    curr_row[pi + 1] = len;
                    let ends_run = bi + 1 == b_seq.len()
                        || pi + 1 == p_seq.len()
                        || b_seq[bi + 1] != p_seq[pi + 1];
                    if ends_run && len >= 8 {
                        let span = &b_seq[(bi + 1 - len)..=bi];
                        let weight = seq_weight(span);
                        if weight >= 16 {
                            let mut d_pool = d_seq.clone();
                            let mut grounded = 0usize;
                            for &sc in span {
                                if let Some(pos) = d_pool.iter().position(|&dc| dc == sc) {
                                    grounded += 1;
                                    d_pool.swap_remove(pos);
                                }
                            }
                            if grounded.saturating_mul(100) < span.len().saturating_mul(45) {
                                return true;
                            }
                        }
                    }
                } else {
                    curr_row[pi + 1] = 0;
                }
            }
            std::mem::swap(&mut prev_row, &mut curr_row);
        }
    }

    // Invariant 2: short-utterance `prev` expansion guard (`body` grew by >= 4 CJK / >= 8 ASCII
    // chars beyond `draft`, and >= 60% of the ungrounded surplus comes from `prev`).
    let b_weight = seq_weight(&b_seq);
    let d_weight = seq_weight(&d_seq);
    if b_weight >= d_weight.saturating_add(8) {
        let mut d_pool = d_seq;
        let mut p_pool = p_seq;
        let mut ungrounded_w = 0usize;
        let mut from_prev_w = 0usize;
        for &bc in &b_seq {
            if let Some(pos) = d_pool.iter().position(|&dc| dc == bc) {
                d_pool.swap_remove(pos);
            } else {
                let w = char_weight(bc);
                ungrounded_w += w;
                if let Some(pos) = p_pool.iter().position(|&pc| pc == bc) {
                    p_pool.swap_remove(pos);
                    from_prev_w += w;
                }
            }
        }
        if from_prev_w >= 8 && from_prev_w.saturating_mul(100) >= ungrounded_w.saturating_mul(60) {
            return true;
        }
    }
    false
}

/// Repairs a rare 4-bit decoder stutter hallucination where Pass 2 duplicates a CJK character
/// (`XX`, e.g. `大相径径`) that appeared as a distinct bigram `XY` (`大相径庭`) in the Pass 1
/// draft.
pub(crate) fn repair_doubled_char_hallucination(draft: &str, body: &str) -> String {
    let b_chars: Vec<char> = body.chars().collect();
    if b_chars.len() < 3 {
        return body.to_string();
    }
    let mut out = b_chars.clone();
    for i in 1..(b_chars.len() - 1) {
        let ch = b_chars[i];
        if !('\u{4E00}'..='\u{9FFF}').contains(&ch) || b_chars[i + 1] != ch {
            continue;
        }
        // Check if `b_chars[i-1] + ch + ch` does NOT appear in `draft`, whereas `b_chars[i-1] +
        // ch + orig_next` DOES appear in `draft` (e.g. `相径庭` in draft vs `相径径` in body).
        let dup_tri: String = [b_chars[i - 1], ch, ch].iter().collect();
        if draft.contains(&dup_tri) {
            continue;
        }
        let prefix: String = [b_chars[i - 1], ch].iter().collect();
        if let Some(pos) = draft.find(&prefix) {
            let after = &draft[pos + prefix.len()..];
            if let Some(orig_next) = after.chars().next()
                && ('\u{4E00}'..='\u{9FFF}').contains(&orig_next)
                && orig_next != ch
            {
                out[i + 1] = orig_next;
            }
        }
    }
    out.into_iter().collect()
}
