//! Qwen3 Instruct `/no_think` `ChatML` prompt construction and post-generation safety guards.

use serde::{Deserialize, Serialize};

/// One completed follow-up refinement turn in a multi-turn rewrite session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FollowUpTurn {
    /// Spoken or typed instruction for that turn.
    pub instruction: String,
    /// Model's rewritten output produced for that turn.
    pub response: String,
}

/// System prompt instructing Qwen3 Instruct to output strictly the rewritten text with zero
/// conversational wrapper while preserving technical tokens.
pub const REWRITE_SYSTEM_PROMPT: &str =
    "\
You are an inline text rewriting engine inside a keyboard input method.\nOutput ONLY the rewritten \
     text—no greetings, explanations, labels, or surrounding quotes.\nPreserve code blocks, \
     inline code, URLs, file paths, numbers, identifiers, and technical casing unless the \
     instruction explicitly asks to change them.\nKeep the original language unless the \
     instruction asks to translate.";

/// Exact instruction prompt used by the DES-372 Voice Pass-2 unified 1-token self-repair gate
/// (`KEEP` / `EDIT:<repaired>` / `REPLACE:<repaired_prev>`) inside `Qwen3-1.7B` Rewrite/Repair
/// `LoRA`.
///
/// MUST remain byte-for-byte identical to
/// `tools/colab_train_rewrite_lora.py::VOICE_SELF_REPAIR_INSTRUCTION`.
pub const VOICE_SELF_REPAIR_INSTRUCTION: &str =
    "\
Check if the transcript asks to discard/cancel the whole dictation, contains a spoken \
     self-correction, or has ASR typos/formatting defects (such as spaced letters like 'p m'/'a \
     i' -> 'p.m.'/'AI', spoken codes/versions/filenames like 'A一百'/'v 零点二八'/'cargo 点 \
     toml', or lowercase English sentence starts). If the speaker wants to abort/cancel the \
     dictation entirely, output CANCEL only. If [PREV] and [CURR] are given and [CURR] corrects \
     [PREV], output REPLACE: followed by the corrected [PREV] sentence only. Otherwise if \
     self-repair or ASR normalization is needed, output EDIT: followed by the full cleaned \
     transcript, preserving all preceding sentences and uncorrected content verbatim. If no edit \
     is needed, output KEEP only.";

/// Exact instruction prompt used by the 1-token Selection Intent Gate (`COMMAND` vs `INSERT`)
/// inside `Qwen3-1.7B` Rewrite `LoRA`, distinguishing spoken rewrite/edit commands from directly
/// dictated replacement text when text is highlighted.
///
/// MUST remain byte-for-byte identical to
/// `tools/colab_train_rewrite_lora.py::SELECTION_INTENT_INSTRUCTION`.
pub const SELECTION_INTENT_INSTRUCTION: &str =
    "\
Decide whether [SPOKEN] is an instruction asking to rewrite, translate, polish, reformat, or edit \
     the highlighted [SELECTED] text, or brand-new dictated text meant to directly overwrite \
     [SELECTED]. Output COMMAND if [SPOKEN] is a rewrite/edit instruction for [SELECTED], or \
     INSERT if [SPOKEN] is new text to insert verbatim. Output one word only: COMMAND or INSERT.";

/// Formats the `[SELECTED]` + `[SPOKEN]` payload for the 1-token Selection Intent Gate, clamping
/// very long selections cleanly on UTF-8 boundaries so prefix prefill stays `< 25 ms`.
#[must_use]
pub fn format_selection_intent_input(selected_text: &str, spoken_utterance: &str) -> String {
    let sel = selected_text.trim();
    let sel_clamped: String = if sel.chars().count() > 360 {
        let head: String = sel.chars().take(240).collect();
        let tail: String = sel
            .chars()
            .rev()
            .take(100)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        format!("{head} ... {tail}")
    } else {
        sel.to_string()
    };
    format!(
        "[SELECTED] {sel_clamped}\n[SPOKEN] {}",
        spoken_utterance.trim()
    )
}

/// Exact instruction prompt used by the Stage 2B Unified Speculative `Qwen3-1.7B` Voice Polish
/// (`Rewrite-LoRA v12+`), replacing the legacy 6-layer `BidirEditTagger` with a single
/// context-aware `POLISH:` / `REPLACE:` / `CANCEL` pass accelerated by `k=8` prompt-lookup
/// speculative verification (`~40-80 ms`).
///
/// MUST remain byte-for-byte identical to
/// `tools/batch_label_v12_claude_haiku.py::VOICE_UNIFIED_POLISH_INSTRUCTION`.
pub const VOICE_UNIFIED_POLISH_INSTRUCTION: &str =
    "\
Polish this speech recognition transcript into clean, natural written text.\nRules:\n1. Remove \
     hesitation fillers (呃/嗯/啊/um/uh), false starts, and stutters cleanly.\n2. Preserve EVERY \
     factual clause, option, question, and meaning verbatim—NEVER delete valid content.\n3. Apply \
     spoken self-corrections ONLY when an explicit correction cue is present (e.g. \
     不对/不是/改成/oh no/actually).\n4. If [CTX] terms are given, fix acoustically confusable \
     spellings/acronyms/homophones ONLY when supported by both phonetics and context; NEVER \
     insert unrelated [CTX] distractors.\n5. Apply clean technical ITN (e.g. P零->P0, \
     六十四GB->64GB, A T P->ATP, four p.m.->4 p.m.) and natural, restrained punctuation.\n6. \
     Output ONLY `POLISH:<cleaned text>` (or `CANCEL` if aborting dictation, or `REPLACE:<cleaned \
     prev>` if [PREV] is given and [RAW] corrects [PREV]).";

/// Stage 2B Unified Speculative Voice Polish v13 instruction supporting read-only `[HISTORY]`
/// session discourse context, 1-token `KEEP` early-exit, generalized symbolic ITN (CLI/code/paths/
/// URLs/math), spoken character-disambiguation cues, and non-adjacent false starts.
pub const VOICE_UNIFIED_POLISH_V13_INSTRUCTION: &str =
    "\
Polish this speech recognition transcript into clean, natural written text.\nRules:\n1. [HISTORY] \
     is read-only prior session context for topic/terminology disambiguation—NEVER repeat, merge, \
     or replace [HISTORY].\n2. Remove hesitation fillers (呃/嗯/啊/um/uh), stutters, and spoken \
     false starts (including non-adjacent restarts) while preserving legitimate correlative \
     structures.\n3. Preserve EVERY factual clause, option, question, and meaning—NEVER delete \
     valid content.\n4. Apply spoken self-corrections (including short cues like 不/呃不 and \
     character-disambiguation cues like 瓶口的瓶) cleanly.\n5. Use [HISTORY] and [CTX] to fix \
     acoustically confusable spellings, acronyms, and cross-lingual homophones ONLY when \
     supported by both phonetics and context; NEVER insert unrelated distractors.\n6. Apply \
     generalized symbolic & technical ITN (numbers, versions, CLI flags/operators, code \
     identifiers, paths, URLs, emails, math symbols) when the local linguistic frame or context \
     is technical, while staying strictly conservative in everyday prose.\n7. Output ONLY `KEEP` \
     if [RAW] is already clean written text, `POLISH:<cleaned text>` if edited, `CANCEL` if \
     aborting dictation, or `REPLACE:<cleaned prev>` if [PREV] is given and [RAW] corrects [PREV].";

/// Formats the `[CTX]` / `[PREV]` / `[RAW]` payload for Stage 2B Unified Speculative Voice Polish.
///
/// MUST remain byte-for-byte identical to
/// `tools/batch_label_v12_claude_haiku.py::format_student_payload`.
#[must_use]
pub fn format_voice_unified_polish_input(
    raw_draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
) -> String {
    format_voice_unified_polish_input_with_history(raw_draft, ctx_terms, prev_commit, None)
}

/// Formats `[HISTORY]` (optional, placed FIRST for append-only block-sliding GPU KV prefix cache
/// reuse) + `[CTX]` + `[PREV]` + `[RAW]` for Stage 2B Unified Speculative Voice Polish (`v13+`).
#[must_use]
pub fn format_voice_unified_polish_input_with_history(
    raw_draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
    history: Option<&str>,
) -> String {
    let mut lines: Vec<String> = Vec::with_capacity(4);
    if let Some(hist) = history.map(str::trim).filter(|h| !h.is_empty()) {
        lines.push(format!("[HISTORY]\n{hist}"));
    }
    let clean_ctx: Vec<&str> = ctx_terms
        .iter()
        .map(String::as_str)
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .take(10)
        .collect();
    if !clean_ctx.is_empty() {
        lines.push(format!("[CTX] {}", clean_ctx.join(", ")));
    }
    if let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty()) {
        lines.push(format!("[PREV] {prev}"));
    }
    lines.push(format!("[RAW] {}", raw_draft.trim()));
    lines.join("\n")
}

/// Formats the user payload for the DES-372 unified self-repair gate.
#[must_use]
pub fn format_voice_self_repair_input(draft: &str, prev_commit: Option<&str>) -> String {
    match prev_commit.map(str::trim).filter(|p| !p.is_empty()) {
        Some(prev) => format!("[PREV] {prev}\n[CURR] {}", draft.trim()),
        None => draft.trim().to_string(),
    }
}

/// Builds a Qwen3 Instruct `/no_think` `ChatML` prompt for single-turn or multi-turn follow-up
/// rewriting.
///
/// The prompt ends with `<|im_start|>assistant\n<think>\n\n</think>\n` so Qwen3 skips chain-of-
/// thought tokens and streams the final rewritten text on token 0.
#[must_use]
pub fn build_qwen3_chatml_prompt(
    selected_text: &str,
    instruction: &str,
    follow_up_history: &[FollowUpTurn],
) -> String {
    let mut out = String::with_capacity(selected_text.len() + instruction.len() + 512);
    out.push_str("<|im_start|>system\n");
    out.push_str(REWRITE_SYSTEM_PROMPT);
    out.push_str("<|im_end|>\n");

    if follow_up_history.is_empty() {
        out.push_str("<|im_start|>user\n");
        append_initial_user_turn(&mut out, selected_text, instruction);
        out.push_str("<|im_end|>\n");
    } else {
        for (idx, turn) in follow_up_history.iter().enumerate() {
            out.push_str("<|im_start|>user\n");
            if idx == 0 {
                append_initial_user_turn(&mut out, selected_text, &turn.instruction);
            } else {
                out.push_str(turn.instruction.trim());
            }
            out.push_str("<|im_end|>\n");

            out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n");
            out.push_str(turn.response.trim());
            out.push_str("<|im_end|>\n");
        }

        out.push_str("<|im_start|>user\n");
        out.push_str(instruction.trim());
        out.push_str("<|im_end|>\n");
    }

    out.push_str("<|im_start|>assistant\n<think>\n\n</think>\n");
    out
}

fn append_initial_user_turn(out: &mut String, selected_text: &str, instruction: &str) {
    let instr = instruction.trim();
    if instr.is_empty() {
        out.push_str("Rewrite the following text cleanly:\n\n");
    } else {
        out.push_str("Instruction: ");
        out.push_str(instr);
        out.push_str("\n\nText:\n");
    }
    out.push_str(selected_text);
}

/// Strips accidental conversational preambles (`好的，以下是...：`, `Sure, here is...:`, etc.),
/// stray `<think>...</think>` blocks, and wrapping quotes when `original` was not wrapped in them.
#[must_use]
pub fn strip_conversational_wrapper(original: &str, output: &str) -> String {
    let mut text = strip_think_block(output).trim();

    // Strip at most two layers of conversational preamble lines/prefixes.
    for _ in 0..2 {
        let next = strip_leading_preamble(text).trim();
        if next == text {
            break;
        }
        text = next;
    }

    text = strip_unrequested_wrapping_quotes(original.trim(), text).trim();
    text.to_owned()
}

fn strip_think_block(s: &str) -> &str {
    let trimmed = s.trim_start();
    if let Some(rest) = trimmed.strip_prefix("<think>")
        && let Some(end) = rest.find("</think>")
    {
        return &rest[end + "</think>".len()..];
    }
    s
}

fn strip_leading_preamble(s: &str) -> &str {
    // Check if the first line (or prefix up to `:` / `：`) is a conversational lead-in.
    if let Some(after) = strip_chinese_preamble(s) {
        return after;
    }
    if let Some(after) = strip_english_preamble(s) {
        return after;
    }
    s
}

fn strip_chinese_preamble(s: &str) -> Option<&str> {
    let colon_idx = s
        .find('：')
        .map(|i| (i, '：'.len_utf8()))
        .or_else(|| s.find(':').map(|i| (i, 1)));
    let (idx, delim_len) = colon_idx?;
    let head = s[..idx].trim();
    // Guard: preambles are short lead-ins, never full multi-sentence paragraphs.
    if head.is_empty() || head.chars().count() > 36 || head.contains('\n') {
        return None;
    }
    let has_lead_cue = [
        "好的",
        "当然",
        "没问题",
        "以下",
        "改写",
        "润色",
        "翻译",
        "总结",
        "精简",
        "扩写",
        "整理",
        "结果如下",
        "版本如下",
        "修改后",
        "为您",
        "帮你",
    ]
    .iter()
    .any(|cue| head.contains(cue));
    let has_connector = [
        "以下是",
        "如下",
        "结果",
        "改写后",
        "翻译后",
        "润色后",
        "精简后",
        "修改后",
        "版本",
    ]
    .iter()
    .any(|cue| head.contains(cue));

    if has_lead_cue && has_connector {
        Some(s[idx + delim_len..].trim_start())
    } else {
        None
    }
}

fn strip_english_preamble(s: &str) -> Option<&str> {
    let colon_idx = s.find(':')?;
    let head = s[..colon_idx].trim();
    if head.is_empty() || head.len() > 72 || head.contains('\n') {
        return None;
    }
    let lower = head.to_ascii_lowercase();
    let is_preamble = lower.starts_with("sure")
        || lower.starts_with("certainly")
        || lower.starts_with("of course")
        || lower.starts_with("here is")
        || lower.starts_with("here's")
        || lower.starts_with("below is")
        || lower.starts_with("rewritten")
        || lower.starts_with("revised")
        || lower.starts_with("polished")
        || lower.starts_with("translation")
        || lower.starts_with("summary")
        || lower.starts_with("output");
    if is_preamble {
        Some(s[colon_idx + 1..].trim_start())
    } else {
        None
    }
}

fn strip_unrequested_wrapping_quotes<'a>(original: &str, text: &'a str) -> &'a str {
    const QUOTE_PAIRS: &[(&str, &str)] = &[
        ("\"", "\""),
        ("'", "'"),
        ("“", "”"),
        ("「", "」"),
        ("『", "』"),
    ];
    for &(open, close) in QUOTE_PAIRS {
        let orig_wrapped = original.starts_with(open) && original.ends_with(close);
        if !orig_wrapped
            && text.len() > open.len() + close.len()
            && text.starts_with(open)
            && text.ends_with(close)
        {
            let inner = &text[open.len()..text.len() - close.len()];
            // Only strip outer quotes if the same delimiter does not appear broken inside (e.g.,
            // `"foo" and "bar"` should NOT have its outer quotes stripped).
            if !inner.contains(close) {
                return inner;
            }
        }
    }
    text
}

/// Detects degenerate quantized 4-gram repetition loops: returns `true` if any 4-gram repeats at
/// least 3 times consecutively (`[a, b, c, d, a, b, c, d, a, b, c, d]`).
#[must_use]
pub fn has_repetition_loop(tokens: &[u32]) -> bool {
    const NGRAM: usize = 4;
    const MIN_LEN: usize = NGRAM * 3;
    if tokens.len() < MIN_LEN {
        return false;
    }
    for start in 0..=tokens.len() - MIN_LEN {
        let g1 = &tokens[start..start + NGRAM];
        let g2 = &tokens[start + NGRAM..start + 2 * NGRAM];
        let g3 = &tokens[start + 2 * NGRAM..start + 3 * NGRAM];
        if g1 == g2 && g2 == g3 {
            return true;
        }
    }
    false
}

/// Computes the dynamic generation token cap `(input_tokens * 5 / 2 + 64).clamp(128, 2048)`.
#[must_use]
pub const fn compute_max_tokens(input_tokens: usize) -> usize {
    let raw = (input_tokens.saturating_mul(5) / 2).saturating_add(64);
    if raw < 128 {
        128
    } else if raw > 2048 {
        2048
    } else {
        raw
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chatml_prompt_single_turn_uses_no_think_scaffold() {
        let prompt = build_qwen3_chatml_prompt("今天天气很好", "翻译成英文", &[]);
        assert!(prompt.starts_with("<|im_start|>system\n"));
        assert!(prompt.contains("Instruction: 翻译成英文\n\nText:\n今天天气很好"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
    }

    #[test]
    fn chatml_prompt_multi_turn_preserves_history_and_ends_with_no_think() {
        let history = vec![FollowUpTurn {
            instruction: "翻译成英文".into(),
            response: "The weather is very nice today.".into(),
        }];
        let prompt = build_qwen3_chatml_prompt("今天天气很好", "更简洁一点", &history);
        assert!(prompt.contains("Instruction: 翻译成英文\n\nText:\n今天天气很好"));
        assert!(prompt.contains(
            "<|im_start|>assistant\n<think>\n\n</think>\nThe weather is very nice \
             today.<|im_end|>\n"
        ));
        assert!(prompt.contains("<|im_start|>user\n更简洁一点<|im_end|>\n"));
        assert!(prompt.ends_with("<|im_start|>assistant\n<think>\n\n</think>\n"));
    }

    #[test]
    fn strip_wrapper_removes_zh_and_en_preambles() {
        assert_eq!(
            strip_conversational_wrapper("你好", "好的，以下是改写后的内容：\n您好！"),
            "您好！"
        );
        assert_eq!(
            strip_conversational_wrapper("hello", "Sure, here is the polished version:\nHello!"),
            "Hello!"
        );
        assert_eq!(
            strip_conversational_wrapper("hello", "Here's the translation: 你好"),
            "你好"
        );
        assert_eq!(
            strip_conversational_wrapper("hello", "<think>\nreasoning\n</think>\nHello world"),
            "Hello world"
        );
    }

    #[test]
    fn strip_wrapper_removes_unrequested_quotes_but_keeps_original_or_multi_quotes() {
        assert_eq!(
            strip_conversational_wrapper("Hello world", "\"Hello, world!\""),
            "Hello, world!"
        );
        assert_eq!(strip_conversational_wrapper("你好", "“您好”"), "您好");
        assert_eq!(
            strip_conversational_wrapper("\"Hello\"", "\"Hello, world!\""),
            "\"Hello, world!\""
        );
        assert_eq!(
            strip_conversational_wrapper("a and b", "\"a\" and \"b\""),
            "\"a\" and \"b\""
        );
    }

    #[test]
    fn strip_wrapper_preserves_legitimate_colons_in_rewritten_text() {
        let out = "Note: update `Cargo.toml` before merging.";
        assert_eq!(strip_conversational_wrapper("update Cargo.toml", out), out);
        let zh = "时间：下午三点\n地点：二号会议室";
        assert_eq!(strip_conversational_wrapper("下午三点二号会议室", zh), zh);
    }

    #[test]
    fn repetition_loop_triggers_only_on_three_consecutive_4grams() {
        assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4]));
        assert!(!has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 5]));
        assert!(has_repetition_loop(&[1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 4]));
        assert!(has_repetition_loop(&[
            99, 100, 10, 20, 30, 40, 10, 20, 30, 40, 10, 20, 30, 40, 7
        ]));
    }

    #[test]
    fn compute_max_tokens_clamps_correctly() {
        assert_eq!(compute_max_tokens(0), 128);
        assert_eq!(compute_max_tokens(10), 128);
        assert_eq!(compute_max_tokens(40), 164);
        assert_eq!(compute_max_tokens(200), 564);
        assert_eq!(compute_max_tokens(1000), 2048);
        assert_eq!(compute_max_tokens(usize::MAX), 2048);
    }

    #[test]
    fn voice_unified_polish_with_history_places_history_first_and_keeps_v12_identical() {
        let ctx = vec!["cargo".to_string(), "clippy".to_string()];
        let v12_base = format_voice_unified_polish_input("呃跑一下测试", &ctx, Some("上一句。"));
        let v13_none = format_voice_unified_polish_input_with_history(
            "呃跑一下测试",
            &ctx,
            Some("上一句。"),
            None,
        );
        let v13_blank = format_voice_unified_polish_input_with_history(
            "呃跑一下测试",
            &ctx,
            Some("上一句。"),
            Some("   \n  "),
        );
        assert_eq!(v12_base, v13_none);
        assert_eq!(v12_base, v13_blank);

        let with_hist = format_voice_unified_polish_input_with_history(
            "呃跑一下测试",
            &ctx,
            Some("上一句。"),
            Some("第一轮。\n第二轮。"),
        );
        assert!(with_hist.starts_with("[HISTORY]\n第一轮。\n第二轮。\n"));
        assert!(with_hist.ends_with(&v12_base));
    }
}
