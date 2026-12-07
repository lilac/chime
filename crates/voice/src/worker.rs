//! Isolated `Chime --voice-worker` subprocess main loop.
//!
//! Runs MLX `Qwen3-ASR-0.6B` completely out-of-process from the IMK daemon so:
//! - Idle exit (default 120s) returns 100% of Metal unified memory to macOS.
//! - Any Metal/OOM fault can never crash keyboard typing.
//! - Consecutive dictations within the warm window reuse resident weights with ~0 ms load time.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use chime_lexicon::CompiledDict;

use crate::{
    VoiceError, VoiceOutputStyle,
    deliver_hygiene::{clean_deliver_residual_artifacts, strip_rolling_chunk_mid_phrase_period},
    edit_tagger::{
        BidirEditTagger, EditTagDecision, normalize_script_punctuation_and_spacing,
        strip_cjk_inter_char_spaces,
    },
    mel::{SAMPLE_RATE, compress_long_silences, find_low_energy_split, has_speech_energy},
    model::{PreviewCancel, Qwen3AsrEngine, StreamCache},
    phonetic_rag::{PackDictRag, PhoneticMemoryIndex},
    postprocess::clean_transcript_with_style,
    protocol::{
        HostMsg, InboundHostFrame, VoiceDebugTrace, WorkerMsg, read_host_frame, write_json_frame,
    },
    vad::{CausalMelVad, discover_vad_model_path},
};

/// Default idle warm-residency timeout (`120` seconds) before the worker exits to reclaim RAM.
pub const DEFAULT_IDLE_EXIT_SECS: u64 = 120;
/// Target frame period between incremental streaming preview decodes on short utterances (`< 6 s`,
/// ~7.5 FPS smooth live text; lock-free `PreviewCancel` aborts immediately on `Fn` key-up).
const STREAM_PREVIEW_INTERVAL: Duration = Duration::from_millis(130);
/// Target frame period between previews on medium utterances (`6 s .. 12 s`, ~6 FPS).
const STREAM_PREVIEW_INTERVAL_MEDIUM: Duration = Duration::from_millis(170);
/// Target frame period between previews on long utterances (`>= 12 s`, ~4.5 FPS).
const STREAM_PREVIEW_INTERVAL_LONG: Duration = Duration::from_millis(220);

/// Returns the adaptive target preview frame period for the current active PCM buffer length.
const fn effective_preview_interval(active_pcm_samples: usize) -> Duration {
    if active_pcm_samples >= SAMPLE_RATE * 12 {
        STREAM_PREVIEW_INTERVAL_LONG
    } else if active_pcm_samples >= SAMPLE_RATE * 6 {
        STREAM_PREVIEW_INTERVAL_MEDIUM
    } else {
        STREAM_PREVIEW_INTERVAL
    }
}
/// Minimum newly captured audio (`0.12 s`) before triggering another live preview decode.
const STREAM_MIN_NEW_SAMPLES: usize = (SAMPLE_RATE * 12) / 100;
/// Minimum captured audio (`0.22 s`) before firing the very first preview (guarded by
/// `has_speech_energy` and Wave 5+ `0/10` silence-echo training).
const FIRST_PREVIEW_MIN_SAMPLES: usize = (SAMPLE_RATE * 22) / 100;
/// Maximum active audio window (`36 s`) before forcing an emergency low-energy rolling cut on
/// continuous breathless speech with no natural pause.
const MAX_ACTIVE_WINDOW_SAMPLES: usize = SAMPLE_RATE * 36;
/// Minimum prefix chunk length when emergency-rolling a breathless utterance (`26 s`).
const ROLL_MIN_SAMPLES: usize = SAMPLE_RATE * 26;
/// Maximum split search point (`34 s`).
const ROLL_MAX_SAMPLES: usize = SAMPLE_RATE * 34;
/// Minimum active audio (`10 s`) before a genuine long inter-sentence pause triggers an O(1)
/// incremental checkpoint commit (`CommitSegment`), keeping normal sentences intact while bounding
/// multi-sentence dictations in latency and memory.
const PAUSE_ROLL_MIN_AUDIO_SAMPLES: usize = SAMPLE_RATE * 10;
/// Contiguous true trailing silence (`1.60 s`) required to treat a pause as an intentional long
/// pause rather than continuous speech or brief mid-sentence thinking (`0.3–1.0 s`).
const PAUSE_ROLL_SILENCE_SAMPLES: usize = (SAMPLE_RATE * 160) / 100;
/// Minimum preview character count before pause-triggered sentence commit fires.
const PAUSE_ROLL_MIN_CHARS: usize = 12;
/// Maximum leading silence (`0.40 s`) retained while the user pauses before speaking the next
/// sentence, preventing long thinking pauses from bloating `active_pcm` or slowing subsequent ASR.
const IDLE_SILENCE_RING_SAMPLES: usize = (SAMPLE_RATE * 40) / 100;

/// Returns `true` when `text` ends cleanly on terminal sentence punctuation (`。/？/！/.?!`),
/// excluding decimal numbers (`0.32`).
fn ends_with_terminal_sentence_punct(text: &str) -> bool {
    let trimmed = text.trim_end_matches(|c: char| {
        c.is_whitespace() || matches!(c, '"' | '\'' | '”' | '’' | '）' | ')' | '」' | '』')
    });
    let mut chars = trimmed.chars().rev();
    match chars.next() {
        Some('。' | '？' | '！' | '?' | '!') => true,
        Some('.') => !chars.next().is_some_and(|c| c.is_ascii_digit()),
        _ => false,
    }
}

/// Measures exact contiguous trailing silence at the end of `pcm` in 20 ms frames (`rms < 0.0025`).
///
/// Scanning `active_pcm` directly from the tail is completely invariant to `CoreAudio` callback
/// chunk size (`20 ms`, `32 ms`, `100 ms`), so continuous speech NEVER gets misclassified as
/// silence even when `CoreAudio` delivers sub-60 ms callbacks.
fn trailing_silence_samples_from_tail(pcm: &[f32]) -> usize {
    const FRAME_SAMPLES: usize = SAMPLE_RATE / 50; // 20 ms (320 samples)
    const SILENCE_RMS_THRESHOLD: f32 = 0.0025;
    let full_frames = pcm.len() / FRAME_SAMPLES;
    let mut silent_frames = 0usize;
    for idx in (0..full_frames).rev() {
        let start = idx * FRAME_SAMPLES;
        let frame = &pcm[start..start + FRAME_SAMPLES];
        let sum_sq: f32 = frame.iter().map(|&s| s * s).sum();
        #[allow(clippy::cast_precision_loss)]
        let rms = (sum_sq / (FRAME_SAMPLES as f32)).sqrt();
        if rms < SILENCE_RMS_THRESHOLD {
            silent_frames += 1;
        } else {
            break;
        }
    }
    silent_frames * FRAME_SAMPLES
}

/// Exact ASCII prefixes for Chime Deliver Protocol v1 (MECE 3-action algebra) and Wave 4
/// single-pass `[REPLACE]` backwards compatibility.
const REPLACE_PREFIX: &str = "[REPLACE]";
const APPEND_PREFIX: &str = "[APPEND]";
const REWRITE_PREFIX: &str = "[REWRITE]";
const NOOP_PREFIX: &str = "[NOOP]";

#[derive(Debug, Clone, PartialEq, Eq)]
enum DeliverAction<'a> {
    Append(&'a str),
    Rewrite(&'a str),
    Noop,
}

/// Parses Pass 2 (`mode: deliver`) MECE 3-action output (`[APPEND]`, `[REWRITE]`, `[NOOP]`).
///
/// Safety invariant: when `allow_rewrite` is `false` (no `prev:` utterance was provided to the
/// model), `[REWRITE]` is downgraded to `Append` so the host can never delete unrelated text.
fn parse_deliver_output(raw: &str, allow_rewrite: bool) -> DeliverAction<'_> {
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
fn build_deliver_system_prompt_with_rag(rag_terms: &[String], prev_commit: &str) -> String {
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
fn count_dedup_substantive_chars(text: &str) -> usize {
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

fn count_substantive_chars(text: &str) -> usize {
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
fn should_allow_noop(draft: &str) -> bool {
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
fn dropped_self_correction_tail(draft: &str, body: &str) -> bool {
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
fn dropped_trailing_clause(draft: &str, body: &str) -> bool {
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
fn is_character_gloss_sentence(seg: &str) -> bool {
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
fn is_severe_append_truncation(draft: &str, body: &str) -> bool {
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
fn is_valid_rewrite_action(prev: &str, draft: &str, body: &str) -> bool {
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
fn has_appended_prev_leak(prev: &str, draft: &str, body: &str) -> bool {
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
fn repair_doubled_char_hallucination(draft: &str, body: &str) -> String {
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

/// Parsed `HostMsg::Init::system_prompt` fields prior to index construction/caching.
struct ParsedPromptPayload {
    pass1_prompt: String,
    unified_terms_key: String,
    unified_terms: Vec<String>,
    debug_dir: Option<PathBuf>,
    pack_dict_paths: Vec<PathBuf>,
    en_dict_path: Option<PathBuf>,
    history_context: Option<String>,
}

fn parse_prompt_payload(raw_prompt: &str) -> ParsedPromptPayload {
    let mut pass1_lines = Vec::new();
    let mut screen_terms: Vec<&str> = Vec::new();
    let mut memory_terms: Vec<&str> = Vec::new();
    let mut debug_dir: Option<PathBuf> = None;
    let mut pack_dict_paths: Vec<PathBuf> = Vec::new();
    let mut en_dict_path: Option<PathBuf> = None;
    let mut history_context: Option<String> = None;
    for line in raw_prompt.lines() {
        let trimmed = line.trim();
        if let Some(rest) = trimmed.strip_prefix("memory:") {
            for term in rest.split(',') {
                let t = term.trim();
                if !t.is_empty() {
                    memory_terms.push(t);
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("debug_dir:") {
            let p = rest.trim();
            if !p.is_empty() {
                debug_dir = Some(PathBuf::from(p));
            }
        } else if let Some(rest) = trimmed.strip_prefix("pack_dicts:") {
            for p in rest.split('|') {
                let pt = p.trim();
                if !pt.is_empty() {
                    pack_dict_paths.push(PathBuf::from(pt));
                }
            }
        } else if let Some(rest) = trimmed.strip_prefix("en_dict:") {
            let p = rest.trim();
            if !p.is_empty() {
                en_dict_path = Some(PathBuf::from(p));
            }
        } else if let Some(rest) = trimmed.strip_prefix("history:") {
            let unescaped = rest.trim().replace("\\n", "\n");
            if !unescaped.trim().is_empty() {
                history_context = Some(unescaped);
            }
        } else if !trimmed.is_empty() {
            if pass1_lines.is_empty() {
                for term in trimmed.split(',') {
                    let t = term.trim();
                    if !t.is_empty() {
                        screen_terms.push(t);
                    }
                }
            }
            pass1_lines.push(trimmed);
        }
    }
    let unified_terms: Vec<String> = screen_terms
        .into_iter()
        .chain(memory_terms)
        .map(str::to_owned)
        .collect();
    let unified_terms_key = unified_terms.join("\x1f");
    ParsedPromptPayload {
        pass1_prompt: pass1_lines.join("\n"),
        unified_terms_key,
        unified_terms,
        debug_dir,
        pack_dict_paths,
        en_dict_path,
        history_context,
    }
}

/// Cross-utterance cache retained on the warm `--voice-worker` loop so consecutive dictations
/// reuse `PhoneticMemoryIndex`, `mmap`-backed `PackDictRag`, and `core.imedict` in ~0 µs instead
/// of rebuilding 450+ term indices and reopening `.imedict` files on every hotkey press.
#[derive(Default)]
struct WorkerPromptCache {
    terms_key: String,
    phonetic_memory: Arc<PhoneticMemoryIndex>,
    pack_sig: Vec<(PathBuf, u64, u128)>,
    pack_rag: Arc<PackDictRag>,
    en_dict_sig: Option<(PathBuf, u64, u128)>,
    en_dict: Option<Arc<CompiledDict>>,
}

type ResolvedPromptAssets = (
    String,
    Arc<PhoneticMemoryIndex>,
    Option<PathBuf>,
    Arc<PackDictRag>,
    Option<Arc<CompiledDict>>,
    Option<String>,
);

impl WorkerPromptCache {
    fn resolve(&mut self, raw_prompt: &str) -> ResolvedPromptAssets {
        let parsed = parse_prompt_payload(raw_prompt);
        if parsed.unified_terms_key != self.terms_key {
            self.phonetic_memory = Arc::new(PhoneticMemoryIndex::from_terms(
                parsed.unified_terms.iter().map(String::as_str),
            ));
            self.terms_key = parsed.unified_terms_key;
        }
        let next_sig = pack_paths_signature(&parsed.pack_dict_paths);
        if next_sig != self.pack_sig {
            self.pack_rag = Arc::new(PackDictRag::from_paths(&parsed.pack_dict_paths));
            self.pack_sig = next_sig;
        }
        let resolved_en_path = parsed.en_dict_path.or_else(discover_default_en_dict_path);
        let next_en_sig = resolved_en_path.as_ref().and_then(|p| {
            pack_paths_signature(std::slice::from_ref(p))
                .into_iter()
                .next()
        });
        if next_en_sig != self.en_dict_sig {
            self.en_dict = resolved_en_path
                .as_deref()
                .and_then(|p| CompiledDict::open_mmap(p).ok())
                .map(Arc::new);
            self.en_dict_sig = next_en_sig;
        }
        (
            parsed.pass1_prompt,
            Arc::clone(&self.phonetic_memory),
            parsed.debug_dir,
            Arc::clone(&self.pack_rag),
            self.en_dict.clone(),
            parsed.history_context,
        )
    }
}

fn discover_default_en_dict_path() -> Option<PathBuf> {
    if let Ok(exe) = std::env::current_exe()
        && let Some(contents_dir) = exe.parent().and_then(Path::parent)
    {
        let bundle_dict = contents_dir.join("Resources/core.imedict");
        if bundle_dict.is_file() {
            return Some(bundle_dict);
        }
    }
    None
}

fn pack_paths_signature(paths: &[PathBuf]) -> Vec<(PathBuf, u64, u128)> {
    paths
        .iter()
        .map(|p| {
            let (len, mtime) = fs::metadata(p).map_or((0, 0), |m| {
                let mt = m
                    .modified()
                    .ok()
                    .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                    .map_or(0, |d| d.as_nanos());
                (m.len(), mt)
            });
            (p.clone(), len, mtime)
        })
        .collect()
}

/// Splits the incoming `HostMsg::Init::system_prompt` payload into its four components (used by
/// tests and one-shot utterance setup).
#[cfg(test)]
fn split_bias_and_memory(
    raw_prompt: &str,
) -> (String, PhoneticMemoryIndex, Option<PathBuf>, PackDictRag) {
    let parsed = parse_prompt_payload(raw_prompt);
    (
        parsed.pass1_prompt,
        PhoneticMemoryIndex::from_terms(parsed.unified_terms.iter().map(String::as_str)),
        parsed.debug_dir,
        PackDictRag::from_paths(&parsed.pack_dict_paths),
    )
}

/// Reserves the target WAV filename in `< 5 µs` without touching the filesystem so
/// `WorkerMsg::Final` can report `wav_path` immediately while the actual 16-bit RIFF write and
/// 200-clip pruning run asynchronously off the critical latency path.
fn plan_debug_wav_path(dir: &Path, pcm_len: usize) -> Option<(PathBuf, String)> {
    if pcm_len == 0 {
        return None;
    }
    let ts_ms = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis());
    let path = dir.join(format!("utt_{ts_ms}.wav"));
    let path_str = path.to_string_lossy().into_owned();
    Some((path, path_str))
}

/// Spawns a detached background thread to write `pcm_16k` as a 16-bit RIFF WAV to `path` and
/// prune older clips beyond the latest `200` utterances so key-up delivery never stalls on disk
/// I/O.
fn spawn_save_debug_wav(dir: PathBuf, path: PathBuf, pcm_16k: Vec<f32>) {
    if pcm_16k.is_empty() {
        return;
    }
    let _ = thread::Builder::new()
        .name("chime-voice-wav".into())
        .spawn(move || {
            let _ = write_debug_wav_to_path(&dir, &path, &pcm_16k);
        });
}

fn write_debug_wav_to_path(dir: &Path, path: &Path, pcm_16k: &[f32]) -> Option<()> {
    if pcm_16k.is_empty() {
        return None;
    }
    fs::create_dir_all(dir).ok()?;

    let num_samples = u32::try_from(pcm_16k.len()).ok()?;
    let data_bytes = num_samples.checked_mul(2)?;
    let riff_size = data_bytes.checked_add(36)?;
    let mut buf = Vec::with_capacity(44 + data_bytes as usize);
    buf.extend_from_slice(b"RIFF");
    buf.extend_from_slice(&riff_size.to_le_bytes());
    buf.extend_from_slice(b"WAVE");
    buf.extend_from_slice(b"fmt ");
    buf.extend_from_slice(&16u32.to_le_bytes());
    buf.extend_from_slice(&1u16.to_le_bytes()); // PCM
    buf.extend_from_slice(&1u16.to_le_bytes()); // mono
    buf.extend_from_slice(&16_000u32.to_le_bytes()); // 16 kHz
    buf.extend_from_slice(&32_000u32.to_le_bytes()); // byte rate
    buf.extend_from_slice(&2u16.to_le_bytes()); // block align
    buf.extend_from_slice(&16u16.to_le_bytes()); // bits/sample
    buf.extend_from_slice(b"data");
    buf.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in pcm_16k {
        let clamped = s.clamp(-1.0, 1.0);
        #[allow(clippy::cast_possible_truncation)]
        let q = (clamped * 32_767.0).round() as i16;
        buf.extend_from_slice(&q.to_le_bytes());
    }
    fs::write(path, &buf).ok()?;

    // Auto-prune oldest WAVs if > 200 files exist.
    if let Ok(entries) = fs::read_dir(dir) {
        let mut wavs: Vec<PathBuf> = entries
            .filter_map(Result::ok)
            .map(|e| e.path())
            .filter(|p| p.extension().is_some_and(|e| e == "wav"))
            .collect();
        if wavs.len() > 200 {
            wavs.sort();
            for old in wavs.iter().take(wavs.len() - 200) {
                let _ = fs::remove_file(old);
            }
        }
    }
    Some(())
}

/// Parses a single-pass Wave 4 model transcript for the `[REPLACE]` in-place repair signal.
///
/// Safety invariant: when `allow_replace` is `false` (no `prev:` utterance was provided to the
/// model), any accidental `[REPLACE]` prefix is stripped and `replace_prev` is forced `false` so
/// the host can never delete unrelated text.
fn parse_replace_output(raw: &str, allow_replace: bool) -> (bool, &str) {
    let trimmed = raw.trim_start();
    if let Some(rest) = trimmed.strip_prefix(REPLACE_PREFIX) {
        (allow_replace, rest.trim_start())
    } else {
        (false, raw)
    }
}

/// Returns `true` if `raw` is a partial prefix of `"[REPLACE]"` mid-stream (e.g. `"[REP"`), so
/// live preview suppresses flashing raw bracket tokens before the full marker arrives.
fn is_partial_replace_prefix(raw: &str) -> bool {
    let trimmed = raw.trim_start();
    !trimmed.is_empty()
        && trimmed.len() < REPLACE_PREFIX.len()
        && REPLACE_PREFIX.starts_with(trimmed)
}

/// Delivery execution strategy selected once from engine capabilities and user style.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeliveryPipeline {
    /// Same-model Two-Pass Self-Deliver (`mode: deliver`, Wave 5+ + `WrittenPolish`):
    /// Pass 1 pure acoustic draft + Pass 2 text-only global rewrite with Phonetic RAG.
    TwoPassDeliver,
    /// Single-pass Wave 3/4 `mode: written` acoustic rewriting (bypasses legacy rule cleanup).
    NativeWritten,
    /// Standard acoustic transcription followed by rule-based `postprocess.rs` cleanup.
    LegacyRule(VoiceOutputStyle),
}

impl DeliveryPipeline {
    fn resolve(eng: &Qwen3AsrEngine, has_edit_tagger: bool, style: VoiceOutputStyle) -> Self {
        if (eng.supports_deliver_mode() || has_edit_tagger)
            && style == VoiceOutputStyle::WrittenPolish
        {
            Self::TwoPassDeliver
        } else if eng.supports_written_style() && style == VoiceOutputStyle::WrittenPolish {
            Self::NativeWritten
        } else {
            Self::LegacyRule(style)
        }
    }

    const fn uses_native_written(self) -> bool {
        matches!(self, Self::TwoPassDeliver | Self::NativeWritten)
    }

    const fn pass1_postprocess_style(self) -> VoiceOutputStyle {
        match self {
            Self::TwoPassDeliver | Self::NativeWritten => VoiceOutputStyle::Raw,
            Self::LegacyRule(style) => style,
        }
    }

    fn pass1_prompt(self, utt: &ActiveUtterance) -> String {
        match self {
            // First-principles acoustic context conditioning (`#1257`): strip generic short
            // lowercase ASCII noise (`git`, `esc`, `ctrl`, `diff`, `log`, `opt`, ...) that
            // already lives natively in Qwen3-ASR's core vocab AND triggers prefix-collision
            // induction-head prompt copying (`GitHub` -> `git, rust, qwen4-rs, ...`). Keep up
            // to 6 high-signal OOV/proper/mixed-case/compound/CJK entities for Pass 1 while
            // Pass 2 (`Rewrite-LoRA` + Phonetic RAG) still receives the full unfiltered `rag_terms`.
            Self::TwoPassDeliver | Self::LegacyRule(_) => sanitize_pass1_prompt(&utt.system_prompt),
            Self::NativeWritten => utt.effective_prompt(true),
        }
    }
}

/// Filters Pass 1 acoustic bias prompt to high-signal entities (`<= 6` terms), stripping short
/// all-lowercase ASCII tokens (`<= 4` chars, e.g. `git`, `esc`, `ctrl`, `diff`, `opt`, `log`)
/// that cause induction-head prefix hijacking (`#1257`) while preserving proper-cased, compound,
/// hyphenated, numeric, and CJK entities (`GitHub`, `RFC`, `Qwen4`, `qwen4-rs`, `会话`).
fn sanitize_pass1_prompt(raw: &str) -> String {
    let mut kept: Vec<&str> = Vec::with_capacity(6);
    for part in raw.split([',', '，', '\n']) {
        let term = part.trim();
        if term.is_empty() || term.starts_with("mode:") || term.starts_with("prev:") {
            continue;
        }
        let is_short_lower_ascii = term.len() <= 4
            && term
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b == b' ');
        if is_short_lower_ascii {
            continue;
        }
        if !kept.iter().any(|k| k.eq_ignore_ascii_case(term)) {
            kept.push(term);
            if kept.len() >= 6 {
                break;
            }
        }
    }
    kept.join(", ")
}

struct DeliverPass2Outcome {
    text: String,
    replace_prev: bool,
    noop: bool,
    rag_hits: Vec<String>,
    pass2_raw: String,
    pass2_ms: u64,
    noop_guarded: bool,
    guard_reason: &'static str,
    post_guard_text: String,
}

fn retry_append_only_deliver(
    eng: &Qwen3AsrEngine,
    rag_hits: &[String],
    draft: &str,
    max_tokens: usize,
) -> String {
    let retry_sys = build_deliver_system_prompt_with_rag(rag_hits, "");
    let retry_raw = eng
        .deliver_text(&retry_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    match parse_deliver_output(&retry_raw, false) {
        DeliverAction::Append(b) | DeliverAction::Rewrite(b)
            if !is_severe_append_truncation(draft, b) && !b.trim().is_empty() =>
        {
            repair_doubled_char_hallucination(draft, b)
        }
        _ => clean_transcript_with_style(draft, VoiceOutputStyle::LightClean),
    }
}

/// Unified Pass 2 `mode: deliver` executor shared by BOTH rolling chunks and final flush.
///
/// Guarantees every non-NOOP branch passes through `clean_deliver_residual_artifacts` AND
/// `pack_rag.apply_exact_phonetic_repairs` in one canonical place.
/// Enforces Pass 2 schema & script-preservation invariants (#424):
/// - An ungrounded `[REWRITE]` / `[REPLACE]` when `allow_rewrite == false` (no `prev:`) is a
///   protocol violation.
/// - Stripping `>= 80%` of CJK characters from a predominantly Chinese draft (`>= 4` Han chars)
///   indicates an English-hallucination drift (`"I may be the one who has the L M."`).
fn pass2_protocol_or_script_violation(
    deliv_raw: &str,
    allow_rewrite: bool,
    draft: &str,
    body: &str,
) -> Option<&'static str> {
    if !allow_rewrite {
        let trimmed = deliv_raw.trim_start();
        if trimmed.starts_with(REWRITE_PREFIX) || trimmed.starts_with(REPLACE_PREFIX) {
            return Some("ungrounded_rewrite_without_prev");
        }
    }
    let draft_cjk = draft
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .count();
    let body_cjk = body
        .chars()
        .filter(|&c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
        .count();
    if draft_cjk >= 4 && body_cjk.saturating_mul(5) < draft_cjk {
        return Some("cjk_script_hallucination");
    }
    None
}

fn discover_edit_tagger_dir(model_dir: &Path) -> Option<PathBuf> {
    let mut candidates: Vec<PathBuf> = Vec::with_capacity(3);
    if let Ok(env_dir) = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR")
        && !env_dir.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_dir));
    }
    candidates.push(model_dir.join("edit_tagger"));
    if let Some(parent) = model_dir.parent() {
        candidates.push(parent.join("edit_tagger"));
    }
    candidates.into_iter().find(|dir| {
        dir.join("config.json").is_file()
            && dir.join("merges.txt").is_file()
            && (dir.join("model.safetensors").is_file()
                || dir.join("edit_tagger_fp16.safetensors").is_file())
    })
}

/// Repairs unambiguous ASR doubled-letter English spelling slips (e.g. `"improove"` -> `"improve"`,
/// `"commmit"` -> `"commit"`, `"differrent"` -> `"different"`) backed by zero-copy `mmap`
/// `core.imedict`:
/// - Only considers pure lowercase ASCII alphabetic words of length `>= 5` (never touches acronyms,
///   CamelCase symbols, identifiers with `_`/`-`/digits, or `protected_terms`).
/// - Never touches any word already present in `en_dict` (`google`, `apple`, `commit`, `screen`,
///   `bellow`, `follow`, ...).
/// - Replaces ONLY when removing one duplicate of an adjacent doubled letter yields a UNIQUE
///   high-frequency English word (`log_prob >= -9.5`) in `en_dict`.
fn repair_doubled_letter_english_typos(
    text: &str,
    en_dict: &CompiledDict,
    protected_terms: &[String],
) -> String {
    if !text.bytes().any(|b| b.is_ascii_lowercase()) {
        return text.to_string();
    }
    let bytes = text.as_bytes();
    let n = bytes.len();
    let mut out = String::with_capacity(n);
    let mut i = 0usize;
    while i < n {
        if !bytes[i].is_ascii_alphabetic() {
            let ch = text[i..].chars().next().unwrap_or(' ');
            out.push(ch);
            i += ch.len_utf8();
            continue;
        }
        let start = i;
        while i < n && (bytes[i].is_ascii_alphanumeric() || matches!(bytes[i], b'_' | b'-')) {
            i += 1;
        }
        let tok = &text[start..i];
        let is_pure_lower = tok.len() >= 5 && tok.bytes().all(|b| b.is_ascii_lowercase());
        if is_pure_lower
            && !protected_terms.iter().any(|t| t.eq_ignore_ascii_case(tok))
            && en_dict.lookup_english(tok).is_none()
        {
            let tb = tok.as_bytes();
            let mut matched: Option<String> = None;
            let mut ambiguous = false;
            let mut prev_dedup = String::new();
            for j in 0..tb.len().saturating_sub(1) {
                if tb[j] != tb[j + 1] {
                    continue;
                }
                let mut cand = String::with_capacity(tok.len() - 1);
                cand.push_str(&tok[..j]);
                cand.push_str(&tok[j + 1..]);
                if cand == prev_dedup {
                    continue;
                }
                prev_dedup.clone_from(&cand);
                if let Some(entry) = en_dict.lookup_english(&cand)
                    && entry.log_prob >= -9.5
                {
                    if matched.is_some() {
                        ambiguous = true;
                        break;
                    }
                    matched = Some(cand);
                }
            }
            if !ambiguous && let Some(fixed) = matched {
                out.push_str(&fixed);
                continue;
            }
        }
        out.push_str(tok);
    }
    out
}

/// Strips standalone or CJK-adjacent English hesitation fillers (`um`, `uh`, `erm`, `uhm`, e.g.
/// flight-recorder #750 `"然后um, ranging service"`) left behind by `EditTagger` without ever
/// touching real English words or hyphenated tokens.
fn strip_residual_en_hesitations(text: &str) -> String {
    if !text.bytes().any(|b| b.is_ascii_alphabetic()) {
        return text.to_string();
    }
    let chars: Vec<char> = text.chars().collect();
    let n = chars.len();
    let mut out: Vec<char> = Vec::with_capacity(n);
    let mut i = 0usize;
    let mut changed = false;

    while i < n {
        if chars[i].is_ascii_alphabetic() {
            let prev_is_ascii_word = out
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\''));
            let mut end = i;
            while end < n && chars[end].is_ascii_alphabetic() {
                end += 1;
            }
            let next_is_ascii_word = chars
                .get(end)
                .is_some_and(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '\''));
            if !prev_is_ascii_word && !next_is_ascii_word {
                let lower: String = chars[i..end].iter().map(char::to_ascii_lowercase).collect();
                let is_pure_en_filler = matches!(lower.as_str(), "um" | "uh" | "erm" | "uhm");
                let has_clause_sep_after = chars
                    .get(end)
                    .is_some_and(|c| matches!(c, ',' | '，' | '、' | ' '));
                let prev_is_cjk_or_punct = out.last().is_none_or(|&c| {
                    !c.is_ascii()
                        || c.is_whitespace()
                        || matches!(c, ',' | '.' | '!' | '?' | ';' | ':')
                });
                if is_pure_en_filler && prev_is_cjk_or_punct && (has_clause_sep_after || end == n) {
                    changed = true;
                    let mut next = end;
                    while next < n && matches!(chars[next], ',' | '，' | '、') {
                        next += 1;
                    }
                    if out.last().is_some_and(|c| c.is_whitespace()) {
                        while next < n && chars[next].is_whitespace() {
                            next += 1;
                        }
                    }
                    i = next;
                    continue;
                }
            }
            out.extend_from_slice(&chars[i..end]);
            i = end;
            continue;
        }
        out.push(chars[i]);
        i += 1;
    }
    if changed {
        out.into_iter().collect()
    } else {
        text.to_string()
    }
}

fn finalize_pass2_text(utt: &ActiveUtterance, rag_hits: &[String], raw: &str) -> String {
    let no_cjk_spaces = strip_cjk_inter_char_spaces(raw);
    let no_en_fillers = strip_residual_en_hesitations(&no_cjk_spaces);
    let pack_fixed = utt.pack_rag.apply_exact_phonetic_repairs(&no_en_fillers);
    let dropped_syl_fixed = utt
        .phonetic_memory
        .apply_dropped_syllable_entity_repairs(&pack_fixed);
    let en_oov_fixed = utt
        .phonetic_memory
        .apply_english_oov_entity_repairs(&dropped_syl_fixed, utt.en_dict.as_deref());
    let spell_fixed = match utt.en_dict.as_deref() {
        Some(dict) => repair_doubled_letter_english_typos(&en_oov_fixed, dict, rag_hits),
        None => en_oov_fixed,
    };
    let itn_fixed = crate::postprocess::normalize_bilingual_technical_itn(&spell_fixed);
    normalize_script_punctuation_and_spacing(&itn_fixed)
}

#[derive(Default)]
struct LazySemanticRepairModel {
    attempted_load: bool,
    model: Option<chime_rewrite::Qwen3RewriteModel>,
}

fn discover_rewrite_model_dir() -> Option<PathBuf> {
    let mut candidates = Vec::new();
    if let Ok(env_dir) = std::env::var("CHIME_REWRITE_MODEL_DIR")
        && !env_dir.trim().is_empty()
    {
        candidates.push(PathBuf::from(env_dir));
    }
    if let Ok(home) = std::env::var("HOME") {
        let base = PathBuf::from(home).join("Library/Application Support/Chime/rewrite-models");
        candidates.push(base.join("qwen3-1.7b-instruct-4bit-g64"));
        candidates.push(base.join("qwen3-1.7b-4bit"));
    }
    candidates
        .into_iter()
        .find(|d| d.join("config.json").is_file() && d.join("tokenizer.json").is_file())
}

fn dir_supports_unified_polish(model_dir: &Path) -> bool {
    if !model_dir.join("rewrite_lora.safetensors").is_file() {
        return false;
    }
    let cfg_path = model_dir.join("rewrite_lora_config.json");
    let Ok(bytes) = std::fs::read(cfg_path) else {
        return false;
    };
    serde_json::from_slice::<serde_json::Value>(&bytes)
        .ok()
        .and_then(|v| v.get("supports_unified_polish")?.as_bool())
        .unwrap_or(false)
}

fn has_unified_polish_backend() -> bool {
    discover_rewrite_model_dir().is_some_and(|d| dir_supports_unified_polish(&d))
}

fn has_min_repair_content_chars(draft: &str) -> bool {
    draft
        .chars()
        .filter(|c| {
            !c.is_whitespace()
                && !matches!(
                    c,
                    ',' | '.'
                        | '!'
                        | '?'
                        | ';'
                        | ':'
                        | '，'
                        | '。'
                        | '！'
                        | '？'
                        | '；'
                        | '：'
                        | '、'
                )
        })
        .count()
        > 5
}

fn drop_local_semantic_repair_model() {
    with_lazy_semantic_repair_cell(|guard| {
        if guard.model.is_some() {
            guard.model = None;
            guard.attempted_load = false;
            let _ = mlx_rs::memory::clear_cache();
        }
    });
}

fn with_lazy_semantic_repair_cell<T>(f: impl FnOnce(&mut LazySemanticRepairModel) -> T) -> T {
    thread_local! {
        static ENGINE: RefCell<LazySemanticRepairModel> = RefCell::new(LazySemanticRepairModel::default());
    }
    ENGINE.with(|cell| f(&mut cell.borrow_mut()))
}

fn with_lazy_semantic_repair_model<T>(
    f: impl FnOnce(&chime_rewrite::Qwen3RewriteModel) -> Option<T>,
) -> Option<T> {
    with_lazy_semantic_repair_cell(|guard| {
        if !guard.attempted_load {
            guard.attempted_load = true;
            if let Some(dir) = discover_rewrite_model_dir() {
                guard.model = chime_rewrite::Qwen3RewriteModel::load(&dir).ok();
            }
        }
        let model = guard.model.as_ref()?;
        f(model)
    })
}

/// Runs Stage 2B Unified Speculative `Qwen3-1.7B` Voice Polish (`POLISH:` / `REPLACE:` / `CANCEL`)
/// when a `Rewrite-LoRA v12+` with `supports_unified_polish: true` is available, bypassing the
/// legacy 6-layer `BidirEditTagger`.
fn run_unified_polish_if_supported(
    draft: &str,
    ctx_terms: &[String],
    prev_commit: Option<&str>,
    history: Option<&str>,
) -> Option<chime_rewrite::VoiceRepairDecision> {
    if let Some(remote) = chime_rewrite::try_remote_voice_unified_polish_with_history(
        draft,
        ctx_terms,
        prev_commit,
        history,
    ) {
        drop_local_semantic_repair_model();
        if !remote.supported {
            return None;
        }
        if remote.cancel {
            return Some(chime_rewrite::VoiceRepairDecision::Cancel);
        }
        return match (remote.repaired, remote.replace_prev) {
            (Some(text), true) => Some(chime_rewrite::VoiceRepairDecision::ReplacePrev(text)),
            (Some(text), false) => Some(chime_rewrite::VoiceRepairDecision::Edit(text)),
            (None, _) => Some(chime_rewrite::VoiceRepairDecision::Keep),
        };
    }
    with_lazy_semantic_repair_model(|model| {
        if !model.supports_unified_polish() {
            return None;
        }
        model
            .run_voice_unified_polish_speculative_with_history(draft, ctx_terms, prev_commit, history)
            .ok()
            .map(|(dec, _, _)| dec)
    })
}

/// Runs the DES-372 unified 1-token `KEEP` / `EDIT:` / `REPLACE:` self-repair gate when a
/// `Qwen3-1.7B` `rewrite_lora` with `supports_self_repair_gate: true` is available.
///
/// Prefers the already-resident `Chime --rewrite-worker` Unix socket (`< 0.1 ms` IPC, sharing the
/// exact same 4-bit weights + Prompt KV Prefix Cache and evicting any duplicate local copy to save
/// `~950 MB` unified memory).
fn run_semantic_repair_gate_if_supported(
    draft: &str,
    prev_commit: Option<&str>,
    rag_hits: &[String],
) -> Option<chime_rewrite::VoiceRepairDecision> {
    // Allow slightly shorter follow-up utterances when `prev_commit` is present (e.g. `四点吧。`,
    // `make it Bob`), while preserving the `> 5` char structural invariant for standalone drafts.
    let has_prev = prev_commit.is_some_and(|p| !p.trim().is_empty());
    if !has_prev && !has_min_repair_content_chars(draft) {
        return None;
    }
    if let Some(remote) = chime_rewrite::try_remote_voice_repair_gate(draft, prev_commit, rag_hits)
    {
        drop_local_semantic_repair_model();
        if !remote.supported {
            return None;
        }
        if remote.cancel {
            return Some(chime_rewrite::VoiceRepairDecision::Cancel);
        }
        return match (remote.repaired, remote.replace_prev) {
            (Some(text), true) => Some(chime_rewrite::VoiceRepairDecision::ReplacePrev(text)),
            (Some(text), false) => Some(chime_rewrite::VoiceRepairDecision::Edit(text)),
            (None, _) => None,
        };
    }
    with_lazy_semantic_repair_model(|model| {
        if !model.supports_self_repair_gate() {
            return None;
        }
        match model
            .run_voice_self_repair_gate(draft, prev_commit, rag_hits)
            .ok()?
            .0
        {
            chime_rewrite::VoiceRepairDecision::Keep => None,
            other => Some(other),
        }
    })
}

fn run_semantic_repair_slow_channel(draft: &str, rag_hits: &[String]) -> Option<String> {
    if let Some(decision) = run_semantic_repair_gate_if_supported(draft, None, rag_hits) {
        return match decision {
            chime_rewrite::VoiceRepairDecision::Edit(t)
            | chime_rewrite::VoiceRepairDecision::ReplacePrev(t) => Some(t),
            chime_rewrite::VoiceRepairDecision::Keep
            | chime_rewrite::VoiceRepairDecision::Cancel => None,
        };
    }
    with_lazy_semantic_repair_model(|model| {
        if model.supports_self_repair_gate() {
            return None;
        }
        let instruction = if rag_hits.is_empty() {
            chime_rewrite::VOICE_SELF_REPAIR_INSTRUCTION.to_string()
        } else {
            format!(
                "{}\nPreferred domain spellings if relevant: {}",
                chime_rewrite::VOICE_SELF_REPAIR_INSTRUCTION,
                rag_hits.join(", ")
            )
        };
        let mut sampling = chime_rewrite::SamplingConfig::greedy();
        sampling.max_tokens = Some(220);
        let res = model
            .generate_stream(draft, &instruction, &[], &sampling, |_| true)
            .ok()?;
        let cleaned = chime_rewrite::strip_conversational_wrapper(draft, &res.final_text);
        let trimmed = cleaned.trim();
        let draft_chars = draft.trim().chars().count();
        let out_chars = trimmed.chars().count();
        if trimmed.is_empty()
            || draft_chars == 0
            || out_chars * 5 < draft_chars
            || out_chars * 100 > draft_chars * 140 + 16
        {
            return None;
        }
        Some(trimmed.to_string())
    })
}

/// Returns `true` when `Rewrite-LoRA`'s `EDIT` output is safe to commit:
/// - If `draft` contains an explicit spoken self-repair / correction cue (`不对`, `不是`, `说错`,
///   `搞错`, `改成`, `换成`, `重说`, `重来`, `no`, `wait`, `sorry`, `actually`, `I mean`, `oops`,
///   `scratch`, `rather`, `instead`, `算了`, `不用`, `不要`), the repair is always allowed.
/// - Without any spoken repair cue (normal declarative statements or either-or questions such as
///   flight-recorder #803 `"A吗？还是说B？"` or #808 `"EKS显然不太适合，我们想做到..."`),
///   reject `EDIT` if it silently deletes `>= 6` substantive characters or injects duplicated
///   clauses.
fn is_safe_semantic_repair_edit(draft: &str, repaired: &str) -> bool {
    const ZH_REPAIR_CUES: &[&str] = &[
        "不对", "不是", "说错", "搞错", "写错", "改成", "换成", "改一下", "重说", "重来", "算了",
        "不用", "不要", "错了", "其实", "应该",
    ];
    const EN_REPAIR_CUES: &[&str] = &[
        "no", "wait", "sorry", "actually", "mean", "scratch", "oops", "rather", "instead", "nope",
    ];
    let draft_no_q = draft.replace("是不是", "").replace("要不要", "");
    let has_zh_cue = ZH_REPAIR_CUES.iter().any(|c| draft_no_q.contains(c));
    let lower = draft.to_ascii_lowercase();
    let has_en_cue = lower
        .split(|c: char| !c.is_ascii_alphabetic())
        .any(|w| EN_REPAIR_CUES.contains(&w));
    if has_zh_cue || has_en_cue {
        return true;
    }
    let clean_draft = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
    let draft_sub = count_dedup_substantive_chars(&clean_draft);
    let rep_sub = count_dedup_substantive_chars(repaired);
    // Without a repair cue, allow small cleanups/ITN/polish, but NEVER silently drop a whole clause!
    rep_sub + 5 >= draft_sub && rep_sub <= draft_sub + 4
}

fn build_semantic_repair_outcome(
    utt: &ActiveUtterance,
    rag_hits: &[String],
    repaired: String,
    replace_prev: bool,
    pass2_ms: u64,
    tag: &str,
    guard_reason: &'static str,
) -> DeliverPass2Outcome {
    // Strip any residual spoken hesitation fillers (`呃`/`嗯`) without disturbing repaired wording.
    let hygenic = clean_transcript_with_style(&repaired, VoiceOutputStyle::LightClean);
    let body = if hygenic.trim().is_empty() {
        repaired
    } else {
        hygenic
    };
    let final_text = finalize_pass2_text(utt, rag_hits, &body);
    DeliverPass2Outcome {
        text: final_text,
        replace_prev,
        noop: false,
        rag_hits: rag_hits.to_vec(),
        pass2_raw: format!("[{tag}]{body}"),
        pass2_ms,
        noop_guarded: false,
        guard_reason,
        post_guard_text: body,
    }
}

/// First-principles integrity guard on `BidirEditTagger` outputs: rejects token-level tagger
/// corruptions that break valid words or sentence boundaries (such as mid-word commas `不，对`,
/// sliced connectors `然后` -> `然，`, or dropped sentence-end periods fusing EN+ZH clauses like
/// `open library。你可以` -> `open library你可以`) by falling back to the lossless `LightClean`
/// transcript derived directly from `draft`.
fn guard_edit_tagger_integrity(draft: &str, edited: &str) -> String {
    const BROKEN_SPLITS: &[&str] = &["不，对", "不，是", "可，以", "应，该", "没，有", "因，为"];
    let introduced_broken_split = BROKEN_SPLITS
        .iter()
        .any(|pat| edited.contains(pat) && !draft.contains(pat));
    let sliced_ranhou =
        draft.contains("然后") && edited.contains("然，") && !draft.contains("然，");
    let dropped_en_sentence_boundary = has_en_sentence_boundary(draft)
        && !has_en_sentence_boundary(edited)
        && draft.chars().filter(|&c| c == '。').count()
            > edited.chars().filter(|&c| c == '。').count();
    if introduced_broken_split || sliced_ranhou || dropped_en_sentence_boundary {
        return clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
    }
    edited.to_string()
}

fn has_en_sentence_boundary(s: &str) -> bool {
    let chars: Vec<char> = s.chars().collect();
    for i in 1..chars.len().saturating_sub(1) {
        if chars[i] == '。' && chars[i - 1].is_ascii_alphanumeric() {
            let next = chars[i + 1];
            if ('\u{4E00}'..='\u{9FFF}').contains(&next)
                || next.is_ascii_alphabetic()
                || next == ' '
            {
                return true;
            }
        }
    }
    false
}

/// Splits `text` into `(completed_sentences, trailing_fragment)`, treating `。/？/！/?/!` and
/// non-decimal `.` as sentence boundaries (preserving closing quotes/brackets with the sentence).
fn split_completed_sentences(text: &str) -> (Vec<String>, String) {
    let mut completed = Vec::new();
    let mut start = 0usize;
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut i = 0usize;
    while i < len {
        let (_, ch) = chars[i];
        let is_term = match ch {
            '。' | '？' | '！' | '?' | '!' => true,
            '.' => {
                let prev_digit = i > 0 && chars[i - 1].1.is_ascii_digit();
                let next_digit = i + 1 < len && chars[i + 1].1.is_ascii_digit();
                !(prev_digit && next_digit)
                    && (i + 1 == len
                        || chars[i + 1].1.is_whitespace()
                        || ('\u{4E00}'..='\u{9FFF}').contains(&chars[i + 1].1))
            }
            _ => false,
        };
        if is_term {
            let mut end_idx = i + 1;
            while end_idx < len
                && matches!(
                    chars[end_idx].1,
                    '"' | '\'' | '”' | '’' | '）' | ')' | '」' | '』'
                )
            {
                end_idx += 1;
            }
            let byte_end = if end_idx < len {
                chars[end_idx].0
            } else {
                text.len()
            };
            let sent = text[start..byte_end].trim();
            if !sent.is_empty() {
                completed.push(sent.to_string());
            }
            start = byte_end;
            i = end_idx;
            continue;
        }
        i += 1;
    }
    let tail = text[start..].trim().to_string();
    (completed, tail)
}

/// Joins two adjacent polished sentences with a single ASCII space only when both boundaries are
/// ASCII (preserving Chinese zero-space sentence flow).
fn stitch_polished_segments(prefix: &str, tail: &str) -> String {
    let p = prefix.trim_end();
    let t = tail.trim_start();
    if p.is_empty() {
        return t.to_string();
    }
    if t.is_empty() {
        return p.to_string();
    }
    let needs_space = p.chars().last().is_some_and(|c| c.is_ascii())
        && t.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
    if needs_space {
        format!("{p} {t}")
    } else {
        format!("{p}{t}")
    }
}

#[derive(Default)]
struct PrepolishState {
    cache: HashMap<String, String>,
    inflight: HashSet<String>,
}

const PREPOLISH_INFLIGHT_WAIT: Duration = Duration::from_millis(450);
const PREPOLISH_MULTI_TURN_MIN_CHARS: usize = 36;

/// Splits `draft` against completed leading sentences already pre-polished in the background.
///
/// - When `has_prev_commit` is true and `draft` is short (`< 36` chars), returns `(None, draft)`
///   so short cross-turn `REPLACE:` corrections still inspect `prev_commit`.
/// - Always leaves at least the final sentence/clause un-cached so end-of-utterance self-repairs
///   are evaluated fresh at `fn_up`.
/// - If the next eligible leading sentence is already in-flight on `--rewrite-worker`, waits up to
///   `inflight_wait` on the `Condvar` instead of re-queuing duplicate GPU work.
fn resolve_prepolished_prefix(
    prepolish: &(Mutex<PrepolishState>, Condvar),
    draft: &str,
    has_prev_commit: bool,
    inflight_wait: Duration,
) -> (Option<String>, String) {
    if has_prev_commit && draft.chars().count() < PREPOLISH_MULTI_TURN_MIN_CHARS {
        return (None, draft.to_string());
    }
    let (completed, trailing) = split_completed_sentences(draft);
    let max_reusable = if trailing.is_empty() {
        completed.len().saturating_sub(1)
    } else {
        completed.len()
    };
    if max_reusable == 0 {
        return (None, draft.to_string());
    }
    let mut reused = 0usize;
    let mut prefix_out = String::new();
    let deadline = Instant::now() + inflight_wait;
    let (lock, cvar) = prepolish;
    if let Ok(mut guard) = lock.lock() {
        for sent in completed.iter().take(max_reusable) {
            while !guard.cache.contains_key(sent) && guard.inflight.contains(sent) {
                let Some(remaining) = deadline.checked_duration_since(Instant::now()) else {
                    break;
                };
                if remaining.is_zero() {
                    break;
                }
                match cvar.wait_timeout(guard, remaining) {
                    Ok((g, wait_res)) => {
                        guard = g;
                        if wait_res.timed_out() {
                            break;
                        }
                    }
                    Err(_) => return (None, draft.to_string()),
                }
            }
            if let Some(polished_sent) = guard.cache.get(sent) {
                prefix_out = stitch_polished_segments(&prefix_out, polished_sent);
                reused += 1;
            } else {
                break;
            }
        }
    }
    if reused > 0 {
        let mut rem = String::new();
        for sent in completed.iter().skip(reused) {
            rem = stitch_polished_segments(&rem, sent);
        }
        if !trailing.is_empty() {
            rem = stitch_polished_segments(&rem, &trailing);
        }
        (Some(prefix_out), rem)
    } else {
        (None, draft.to_string())
    }
}

fn collect_unified_ctx(rag_hits: &[String], system_prompt: &str) -> Vec<String> {
    let mut ctx: Vec<String> = Vec::with_capacity(10);
    for term in rag_hits.iter().map(String::as_str).chain(
        system_prompt
            .trim_start_matches("terms:")
            .split([',', '，', ';', '\n']),
    ) {
        let clean = term.trim();
        if !clean.is_empty() && !ctx.iter().any(|t| t.eq_ignore_ascii_case(clean)) {
            ctx.push(clean.to_string());
            if ctx.len() >= 10 {
                break;
            }
        }
    }
    ctx
}

fn try_unified_polish_pass2(
    utt: &ActiveUtterance,
    draft: &str,
    rag_hits: &[String],
    allow_rewrite: bool,
) -> Option<DeliverPass2Outcome> {
    let t_tag = Instant::now();
    let prev_opt = (!utt.prev_commit.trim().is_empty()).then_some(utt.prev_commit.as_str());
    let gate_prev = allow_rewrite.then_some(prev_opt).flatten();
    let hist_opt = utt
        .history_context
        .as_deref()
        .filter(|h| !h.trim().is_empty());
    let unified_ctx = collect_unified_ctx(rag_hits, &utt.system_prompt);

    // Background sentence pre-polish fast-path: on multi-sentence utterances, reuse
    // already-polished leading completed sentences that were silently pre-processed on the idle
    // `--rewrite-worker` while the user kept speaking. When a cached prefix is reused, do not pass
    // `prev_commit` for the tail so it cannot emit `REPLACE:` against an earlier turn.
    let (cached_prefix, active_draft) = resolve_prepolished_prefix(
        &utt.prepolish,
        draft,
        gate_prev.is_some(),
        PREPOLISH_INFLIGHT_WAIT,
    );
    let effective_prev = if cached_prefix.is_some() {
        None
    } else {
        gate_prev
    };

    let uni_dec =
        run_unified_polish_if_supported(&active_draft, &unified_ctx, effective_prev, hist_opt)?;
    let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
    match uni_dec {
        chime_rewrite::VoiceRepairDecision::ReplacePrev(repaired_prev) => {
            Some(build_semantic_repair_outcome(
                utt,
                &unified_ctx,
                repaired_prev,
                true,
                total_ms,
                "UNIFIED_POLISH_REPLACE_PREV",
                "unified_speculative_polish_replace_prev",
            ))
        }
        chime_rewrite::VoiceRepairDecision::Edit(polished_tail)
            if is_safe_semantic_repair_edit(&active_draft, &polished_tail) =>
        {
            let full_polished = match cached_prefix {
                Some(ref pre) => stitch_polished_segments(pre, &polished_tail),
                None => polished_tail,
            };
            let guard_reason = if cached_prefix.is_some() {
                "unified_speculative_polish_prepolished"
            } else {
                "unified_speculative_polish"
            };
            Some(build_semantic_repair_outcome(
                utt,
                &unified_ctx,
                full_polished,
                false,
                total_ms,
                "UNIFIED_SPECULATIVE_POLISH",
                guard_reason,
            ))
        }
        chime_rewrite::VoiceRepairDecision::Cancel if cached_prefix.is_none() && should_allow_noop(draft) => {
            Some(DeliverPass2Outcome {
                text: String::new(),
                replace_prev: false,
                noop: true,
                rag_hits: unified_ctx,
                pass2_raw: "[UNIFIED_SPECULATIVE_POLISH][CANCEL]".to_string(),
                pass2_ms: total_ms,
                noop_guarded: false,
                guard_reason: "unified_speculative_polish_cancel",
                post_guard_text: String::new(),
            })
        }
        chime_rewrite::VoiceRepairDecision::Keep => {
            let clean_tail = clean_transcript_with_style(&active_draft, utt.output_style);
            let full_clean = match cached_prefix {
                Some(ref pre) => stitch_polished_segments(pre, &clean_tail),
                None => clean_tail,
            };
            let guard_reason = if cached_prefix.is_some() {
                "unified_speculative_polish_prepolished_keep"
            } else {
                "unified_speculative_polish_keep"
            };
            Some(build_semantic_repair_outcome(
                utt,
                &unified_ctx,
                full_clean,
                false,
                total_ms,
                "UNIFIED_SPECULATIVE_POLISH_KEEP",
                guard_reason,
            ))
        }
        chime_rewrite::VoiceRepairDecision::Edit(_)
        | chime_rewrite::VoiceRepairDecision::Cancel => None,
    }
}

#[allow(clippy::too_many_lines)]
fn try_edit_tagger_pass2(
    tagger: &BidirEditTagger,
    utt: &ActiveUtterance,
    draft: &str,
    rag_hits: &[String],
    allow_rewrite: bool,
    allow_semantic_gate: bool,
) -> Option<DeliverPass2Outcome> {
    let t_tag = Instant::now();
    let prev_opt = (!utt.prev_commit.trim().is_empty()).then_some(utt.prev_commit.as_str());
    let decision = tagger
        .edit_draft_with_prev(draft, rag_hits, prev_opt, allow_rewrite)
        .ok()?;
    let pass2_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
    match decision {
        EditTagDecision::Append(edited) => {
            // Feed raw `draft` (plus `prev_opt` when `allow_rewrite` is active) into the unified
            // 1-token `KEEP`/`EDIT:`/`REPLACE:` self-repair gate; `KEEP` commits `EditTagger v3`'s
            // exact verified `edited`.
            let gate_prev = allow_rewrite.then_some(prev_opt).flatten();
            if allow_semantic_gate
                && let Some(gate_dec) =
                    run_semantic_repair_gate_if_supported(draft, gate_prev, rag_hits)
            {
                let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
                match gate_dec {
                    chime_rewrite::VoiceRepairDecision::ReplacePrev(repaired_prev) => {
                        return Some(build_semantic_repair_outcome(
                            utt,
                            rag_hits,
                            repaired_prev,
                            true,
                            total_ms,
                            "SEMANTIC_REPAIR_REPLACE_PREV",
                            "semantic_repair_gate_replace_prev",
                        ));
                    }
                    chime_rewrite::VoiceRepairDecision::Edit(repaired)
                        if is_safe_semantic_repair_edit(draft, &repaired) =>
                    {
                        return Some(build_semantic_repair_outcome(
                            utt,
                            rag_hits,
                            repaired,
                            false,
                            total_ms,
                            "SEMANTIC_REPAIR_GATE",
                            "semantic_repair_gate_edit",
                        ));
                    }
                    chime_rewrite::VoiceRepairDecision::Cancel if should_allow_noop(draft) => {
                        return Some(DeliverPass2Outcome {
                            text: String::new(),
                            replace_prev: false,
                            noop: true,
                            rag_hits: rag_hits.to_vec(),
                            pass2_raw: "[SEMANTIC_REPAIR_GATE][CANCEL]".to_string(),
                            pass2_ms: total_ms,
                            noop_guarded: false,
                            guard_reason: "semantic_repair_gate_cancel",
                            post_guard_text: String::new(),
                        });
                    }
                    chime_rewrite::VoiceRepairDecision::Edit(_)
                    | chime_rewrite::VoiceRepairDecision::Cancel
                    | chime_rewrite::VoiceRepairDecision::Keep => {}
                }
            }
            // Protect real short utterances (e.g. `#460` `"五十。"`) if the tagger ever marks
            // every atom `DEL` without an explicit spoken cancel cue.
            if edited.trim().is_empty() && !should_allow_noop(draft) {
                let fallback = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
                let final_text = finalize_pass2_text(utt, rag_hits, &fallback);
                return Some(DeliverPass2Outcome {
                    text: final_text,
                    replace_prev: false,
                    noop: false,
                    rag_hits: rag_hits.to_vec(),
                    pass2_raw: "[EDIT_TAG][EMPTY_GUARDED]".to_string(),
                    pass2_ms,
                    noop_guarded: true,
                    guard_reason: "edit_tagger_empty_guarded",
                    post_guard_text: fallback,
                });
            }
            let guarded_edited = guard_edit_tagger_integrity(draft, &edited);
            let final_text = finalize_pass2_text(utt, rag_hits, &guarded_edited);
            Some(DeliverPass2Outcome {
                text: final_text,
                replace_prev: false,
                noop: false,
                rag_hits: rag_hits.to_vec(),
                pass2_raw: format!("[EDIT_TAG]{guarded_edited}"),
                pass2_ms,
                noop_guarded: false,
                guard_reason: "bidir_edit_tagger",
                post_guard_text: guarded_edited,
            })
        }
        EditTagDecision::AbortNoop => {
            if should_allow_noop(draft) {
                return Some(DeliverPass2Outcome {
                    text: String::new(),
                    replace_prev: false,
                    noop: true,
                    rag_hits: rag_hits.to_vec(),
                    pass2_raw: "[EDIT_TAG][NOOP]".to_string(),
                    pass2_ms,
                    noop_guarded: false,
                    guard_reason: "bidir_edit_tagger_noop",
                    post_guard_text: String::new(),
                });
            }
            let gate_prev = allow_rewrite.then_some(prev_opt).flatten();
            if let Some(gate_dec) =
                run_semantic_repair_gate_if_supported(draft, gate_prev, rag_hits)
            {
                let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
                match gate_dec {
                    chime_rewrite::VoiceRepairDecision::ReplacePrev(repaired_prev) => {
                        return Some(build_semantic_repair_outcome(
                            utt,
                            rag_hits,
                            repaired_prev,
                            true,
                            total_ms,
                            "SEMANTIC_REPAIR_REPLACE_PREV",
                            "semantic_repair_gate_noop_replace_prev",
                        ));
                    }
                    chime_rewrite::VoiceRepairDecision::Edit(repaired) => {
                        return Some(build_semantic_repair_outcome(
                            utt,
                            rag_hits,
                            repaired,
                            false,
                            total_ms,
                            "SEMANTIC_REPAIR_GATE_RESCUE",
                            "semantic_repair_gate_noop_rescue",
                        ));
                    }
                    chime_rewrite::VoiceRepairDecision::Cancel if should_allow_noop(draft) => {
                        return Some(DeliverPass2Outcome {
                            text: String::new(),
                            replace_prev: false,
                            noop: true,
                            rag_hits: rag_hits.to_vec(),
                            pass2_raw: "[SEMANTIC_REPAIR_GATE][CANCEL]".to_string(),
                            pass2_ms: total_ms,
                            noop_guarded: false,
                            guard_reason: "semantic_repair_gate_noop_cancel",
                            post_guard_text: String::new(),
                        });
                    }
                    chime_rewrite::VoiceRepairDecision::Cancel
                    | chime_rewrite::VoiceRepairDecision::Keep => {}
                }
            }
            let fallback = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
            let final_text = finalize_pass2_text(utt, rag_hits, &fallback);
            Some(DeliverPass2Outcome {
                text: final_text,
                replace_prev: false,
                noop: false,
                rag_hits: rag_hits.to_vec(),
                pass2_raw: "[EDIT_TAG][NOOP]".to_string(),
                pass2_ms,
                noop_guarded: true,
                guard_reason: "edit_tagger_noop_guarded",
                post_guard_text: fallback,
            })
        }
        EditTagDecision::RewritePrev => {
            if let Some(chime_rewrite::VoiceRepairDecision::ReplacePrev(repaired_prev)) =
                run_semantic_repair_gate_if_supported(draft, prev_opt, rag_hits)
            {
                let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
                return Some(build_semantic_repair_outcome(
                    utt,
                    rag_hits,
                    repaired_prev,
                    true,
                    total_ms,
                    "SEMANTIC_REPAIR_REPLACE_PREV",
                    "semantic_repair_gate_rewrite_prev",
                ));
            }
            None
        }
        EditTagDecision::SemanticRepair {
            fast_fallback,
            score_milli,
        } => {
            if let Some(repaired) = run_semantic_repair_slow_channel(draft, rag_hits) {
                let total_ms = u64::try_from(t_tag.elapsed().as_millis()).unwrap_or(u64::MAX);
                let final_text = finalize_pass2_text(utt, rag_hits, &repaired);
                return Some(DeliverPass2Outcome {
                    text: final_text,
                    replace_prev: false,
                    noop: false,
                    rag_hits: rag_hits.to_vec(),
                    pass2_raw: format!("[SEMANTIC_REPAIR p={score_milli}m]{repaired}"),
                    pass2_ms: total_ms,
                    noop_guarded: false,
                    guard_reason: "semantic_repair_slow_path",
                    post_guard_text: repaired,
                });
            }
            let final_text = finalize_pass2_text(utt, rag_hits, &fast_fallback);
            Some(DeliverPass2Outcome {
                text: final_text,
                replace_prev: false,
                noop: false,
                rag_hits: rag_hits.to_vec(),
                pass2_raw: format!("[EDIT_TAG][REPAIR_FALLBACK p={score_milli}m]{fast_fallback}"),
                pass2_ms,
                noop_guarded: false,
                guard_reason: "semantic_repair_fallback_fast",
                post_guard_text: fast_fallback,
            })
        }
    }
}

fn retrieve_pass2_rag_hits(utt: &ActiveUtterance, draft: &str) -> Vec<String> {
    let mut rag_hits = utt.pack_rag.retrieve_for_draft(draft, 4);
    for hit in utt.phonetic_memory.retrieve_for_draft(draft, 6) {
        if !rag_hits.contains(&hit) && rag_hits.len() < 8 {
            rag_hits.push(hit);
        }
    }
    rag_hits
}

#[allow(clippy::too_many_lines)]
fn execute_deliver_pass2(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    utt: &ActiveUtterance,
    draft: &str,
    allow_rewrite: bool,
    allow_semantic_gate: bool,
    max_tokens: usize,
) -> DeliverPass2Outcome {
    let rag_hits = retrieve_pass2_rag_hits(utt, draft);

    // Stage 2B Unified Speculative `Qwen3-1.7B` Polish (`Rewrite-LoRA v12+`) is the primary Pass 2
    // neural authority whenever available — independent of whether the deprecated 6-layer
    // `BidirEditTagger` is installed.
    if allow_semantic_gate
        && let Some(outcome) = try_unified_polish_pass2(utt, draft, &rag_hits, allow_rewrite)
    {
        return outcome;
    }

    if let Some(tagger) = edit_tagger
        && let Some(outcome) = try_edit_tagger_pass2(
            tagger,
            utt,
            draft,
            &rag_hits,
            allow_rewrite,
            allow_semantic_gate,
        )
    {
        return outcome;
    }
    if !eng.supports_deliver_mode() {
        let cleaned = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
        let final_text = finalize_pass2_text(utt, &rag_hits, &cleaned);
        return DeliverPass2Outcome {
            text: final_text,
            replace_prev: false,
            noop: false,
            rag_hits,
            pass2_raw: format!("[STOCK_FALLBACK]{cleaned}"),
            pass2_ms: 0,
            noop_guarded: false,
            guard_reason: "stock_acoustic_light_clean_fallback",
            post_guard_text: cleaned,
        };
    }
    let deliv_sys = build_deliver_system_prompt_with_rag(
        &rag_hits,
        if allow_rewrite { &utt.prev_commit } else { "" },
    );
    let t_p2 = Instant::now();
    let deliv_raw = eng
        .deliver_text(&deliv_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    let pass2_ms = u64::try_from(t_p2.elapsed().as_millis()).unwrap_or(u64::MAX);

    let mut noop_guarded = false;
    let mut guard_reason: &'static str = "none";
    let mut post_guard_text = String::new();
    let mut replace_prev = false;
    let mut noop = false;

    let raw_guarded: Option<String> = match parse_deliver_output(&deliv_raw, allow_rewrite) {
        DeliverAction::Append(body) => {
            if let Some(reason) =
                pass2_protocol_or_script_violation(&deliv_raw, allow_rewrite, draft, body)
            {
                noop_guarded = true;
                guard_reason = reason;
                let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
                post_guard_text.clone_from(&pg);
                Some(pg)
            } else if allow_rewrite && has_appended_prev_leak(&utt.prev_commit, draft, body) {
                noop_guarded = true;
                guard_reason = "append_prev_leak_retry";
                let fb = retry_append_only_deliver(eng, &rag_hits, draft, max_tokens);
                post_guard_text.clone_from(&fb);
                Some(fb)
            } else if is_severe_append_truncation(draft, body) {
                noop_guarded = true;
                guard_reason = "append_truncation";
                let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
                post_guard_text.clone_from(&pg);
                Some(pg)
            } else {
                let fixed = repair_doubled_char_hallucination(draft, body);
                if fixed != body {
                    guard_reason = "doubled_char_repair";
                }
                post_guard_text.clone_from(&fixed);
                Some(fixed)
            }
        }
        DeliverAction::Rewrite(body) => {
            if is_valid_rewrite_action(&utt.prev_commit, draft, body) {
                replace_prev = true;
                if body.trim().is_empty() {
                    None
                } else {
                    let fixed = repair_doubled_char_hallucination(draft, body);
                    if fixed != body {
                        guard_reason = "doubled_char_repair";
                    }
                    post_guard_text.clone_from(&fixed);
                    Some(fixed)
                }
            } else {
                noop_guarded = true;
                guard_reason = "false_rewrite_retry";
                let fb = retry_append_only_deliver(eng, &rag_hits, draft, max_tokens);
                post_guard_text.clone_from(&fb);
                Some(fb)
            }
        }
        DeliverAction::Noop if should_allow_noop(draft) => {
            noop = true;
            None
        }
        DeliverAction::Noop => {
            noop_guarded = true;
            guard_reason = "stray_noop";
            let pg = clean_transcript_with_style(draft, VoiceOutputStyle::LightClean);
            post_guard_text.clone_from(&pg);
            Some(pg)
        }
    };

    let text = raw_guarded.map_or_else(String::new, |guarded| {
        finalize_pass2_text(utt, &rag_hits, &clean_deliver_residual_artifacts(&guarded))
    });

    DeliverPass2Outcome {
        text,
        replace_prev,
        noop,
        rag_hits,
        pass2_raw: deliv_raw,
        pass2_ms,
        noop_guarded,
        guard_reason,
        post_guard_text,
    }
}

struct ActiveUtterance {
    session_id: u64,
    system_prompt: String,
    history_context: Option<String>,
    phonetic_memory: Arc<PhoneticMemoryIndex>,
    pack_rag: Arc<PackDictRag>,
    en_dict: Option<Arc<CompiledDict>>,
    debug_dir: Option<PathBuf>,
    prev_commit: String,
    live_preview: bool,
    output_style: VoiceOutputStyle,
    max_samples: usize,
    total_samples: usize,
    committed_prefix: String,
    active_pcm: Vec<f32>,
    trailing_silence_samples: usize,
    last_preview_samples: usize,
    last_preview_at: Instant,
    last_emitted: String,
    last_emitted_replace: bool,
    prev_preview_completed: Vec<String>,
    prepolish: Arc<(Mutex<PrepolishState>, Condvar)>,
    stream_cache: StreamCache,
}

impl ActiveUtterance {
    fn new(
        session_id: u64,
        system_prompt: &str,
        prev_commit: &str,
        live_preview: bool,
        output_style: VoiceOutputStyle,
        max_record_secs: u64,
        prompt_cache: &mut WorkerPromptCache,
    ) -> Self {
        let clamped_secs = max_record_secs.clamp(10, 1800);
        let max_samples = usize::try_from(clamped_secs).unwrap_or(600) * SAMPLE_RATE;
        let (pass1_prompt, phonetic_memory, debug_dir, pack_rag, en_dict, history_context) =
            prompt_cache.resolve(system_prompt);
        Self {
            session_id,
            system_prompt: pass1_prompt,
            history_context,
            phonetic_memory,
            pack_rag,
            en_dict,
            debug_dir,
            prev_commit: prev_commit.trim().to_string(),
            live_preview,
            output_style,
            max_samples,
            total_samples: 0,
            committed_prefix: String::new(),
            active_pcm: Vec::with_capacity(SAMPLE_RATE * 10),
            trailing_silence_samples: 0,
            last_preview_samples: 0,
            last_preview_at: Instant::now()
                .checked_sub(STREAM_PREVIEW_INTERVAL)
                .unwrap_or_else(Instant::now),
            last_emitted: String::new(),
            last_emitted_replace: false,
            prev_preview_completed: Vec::new(),
            prepolish: Arc::new((Mutex::new(PrepolishState::default()), Condvar::new())),
            stream_cache: StreamCache::default(),
        }
    }

    /// Opportunistically dispatches background pre-polishing on the idle `--rewrite-worker` Unix
    /// socket for completed leading sentences that have been `LocalAgreement-2` frozen across two
    /// consecutive previews and are already followed by newer speech (zero visual interruption).
    fn maybe_dispatch_background_prepolish(&mut self, preview_text: &str) {
        if self.output_style != VoiceOutputStyle::WrittenPolish {
            return;
        }
        let (completed, trailing) = split_completed_sentences(preview_text);
        let eligible_len = if trailing.trim().is_empty() {
            completed.len().saturating_sub(1)
        } else {
            completed.len()
        };
        for (idx, sent) in completed.iter().take(eligible_len).enumerate() {
            if sent.chars().count() < 8 || self.prev_preview_completed.get(idx) != Some(sent) {
                continue;
            }
            let reserved = self.prepolish.0.lock().is_ok_and(|mut st| {
                if st.cache.contains_key(sent) || st.cache.len() >= 16 || st.inflight.len() >= 2 {
                    return false;
                }
                st.inflight.insert(sent.clone())
            });
            if !reserved {
                continue;
            }
            let rag_hits = retrieve_pass2_rag_hits(self, sent);
            let ctx = collect_unified_ctx(&rag_hits, &self.system_prompt);
            let sent_owned = sent.clone();
            let hist_owned = self.history_context.clone();
            let prepolish_ref = Arc::clone(&self.prepolish);
            let _ = thread::Builder::new()
                .name("chime-voice-prepolish".into())
                .spawn(move || {
                    let polished_opt = chime_rewrite::try_remote_voice_unified_polish_with_history(
                        &sent_owned,
                        &ctx,
                        None,
                        hist_owned.as_deref(),
                    )
                    .filter(|resp| resp.supported && !resp.cancel && !resp.replace_prev)
                    .and_then(|resp| {
                        let out = match resp.repaired {
                            Some(ref edited) if is_safe_semantic_repair_edit(&sent_owned, edited) => {
                                edited.clone()
                            }
                            None => clean_transcript_with_style(
                                &sent_owned,
                                VoiceOutputStyle::WrittenPolish,
                            ),
                            Some(_) => String::new(),
                        };
                        (!out.is_empty()).then_some(out)
                    });
                    if let Ok(mut st) = prepolish_ref.0.lock() {
                        if let Some(polished) = polished_opt {
                            st.cache.insert(sent_owned.clone(), polished);
                        }
                        st.inflight.remove(&sent_owned);
                        prepolish_ref.1.notify_all();
                    }
                });
        }
        self.prev_preview_completed = completed;
    }

    fn allows_replace(&self, native_written: bool) -> bool {
        native_written
            && self.output_style == VoiceOutputStyle::WrittenPolish
            && !self.prev_commit.is_empty()
            && self.committed_prefix.is_empty()
    }

    fn effective_prompt(&self, native_written: bool) -> String {
        if native_written && self.output_style == VoiceOutputStyle::WrittenPolish {
            let mut lines = Vec::with_capacity(3);
            lines.push("mode: written".to_string());
            if !self.prev_commit.is_empty() {
                lines.push(format!("prev: {}", self.prev_commit));
            }
            let bias = self.system_prompt.trim();
            if !bias.is_empty() {
                lines.push(bias.to_string());
            }
            lines.join("\n")
        } else {
            self.system_prompt.clone()
        }
    }

    fn join_with_prefix(&self, tail: &str) -> String {
        let tail = tail.trim();
        if self.committed_prefix.is_empty() {
            tail.to_owned()
        } else if tail.is_empty() {
            self.committed_prefix.clone()
        } else {
            let needs_space = self
                .committed_prefix
                .chars()
                .last()
                .is_some_and(|c| c.is_ascii_alphanumeric())
                && tail
                    .chars()
                    .next()
                    .is_some_and(|c| c.is_ascii_alphanumeric());
            if needs_space {
                format!("{} {tail}", self.committed_prefix)
            } else {
                format!("{}{tail}", self.committed_prefix)
            }
        }
    }
}

/// Runs Pass 2 Chime Deliver Mode (self-correction, filler removal, punctuation & ITN polish) on
/// a single Pass 1 draft for in-process mobile/embedded callers (`chime_voice_inprocess_flush`).
#[must_use]
pub fn deliver_single_utterance(
    eng: &Qwen3AsrEngine,
    raw_draft: &str,
    system_prompt: &str,
    style: VoiceOutputStyle,
) -> String {
    let draft = raw_draft.trim();
    if draft.is_empty() {
        return String::new();
    }
    if style == VoiceOutputStyle::Raw || !eng.supports_deliver_mode() {
        return clean_transcript_with_style(draft, style);
    }
    let bias_terms: Vec<&str> = system_prompt
        .lines()
        .flat_map(|line| {
            let body = line
                .trim()
                .strip_prefix("terms:")
                .or_else(|| line.trim().strip_prefix("bias:"))
                .unwrap_or(line.trim());
            body.split([',', '，', ';', '；'])
        })
        .map(str::trim)
        .filter(|t| !t.is_empty())
        .collect();
    let rag_hits = if bias_terms.is_empty() {
        Vec::new()
    } else {
        PhoneticMemoryIndex::from_terms(bias_terms).retrieve_for_draft(draft, 8)
    };
    let deliv_sys = build_deliver_system_prompt_with_rag(&rag_hits, "");
    let max_tokens = (draft.chars().count() * 2 + 48).clamp(96, 512);
    let deliv_raw = eng
        .deliver_text(&deliv_sys, draft, max_tokens)
        .unwrap_or_else(|_| format!("{APPEND_PREFIX}{draft}"));
    match parse_deliver_output(&deliv_raw, false) {
        DeliverAction::Append(body) | DeliverAction::Rewrite(body) => {
            let safe_body = if is_severe_append_truncation(draft, body) {
                clean_transcript_with_style(draft, VoiceOutputStyle::LightClean)
            } else {
                repair_doubled_char_hallucination(draft, body)
            };
            clean_deliver_residual_artifacts(&safe_body)
        }
        DeliverAction::Noop if should_allow_noop(draft) => String::new(),
        DeliverAction::Noop => clean_deliver_residual_artifacts(&clean_transcript_with_style(
            draft,
            VoiceOutputStyle::LightClean,
        )),
    }
}

/// Entry point invoked by `Chime --voice-worker`. Reads frames from `stdin`, writes replies to
/// `stdout`, and exits cleanly on `Shutdown`, EOF, or `idle_timeout`.
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal I/O errors.
#[allow(clippy::too_many_lines)]
pub fn run_stdio_worker(idle_timeout: Duration) -> Result<(), VoiceError> {
    let (tx, rx) = mpsc::channel::<Result<InboundHostFrame, VoiceError>>();
    let control_gen = Arc::new(AtomicU64::new(0));
    let control_gen_reader = Arc::clone(&control_gen);
    let _reader = thread::Builder::new()
        .name("chime-voice-stdin".into())
        .spawn(move || {
            let mut stdin = io::stdin().lock();
            loop {
                let frame = read_host_frame(&mut stdin);
                let stop = matches!(&frame, Ok(InboundHostFrame::Eof) | Err(_));
                let aborts_preview = matches!(
                    &frame,
                    Ok(InboundHostFrame::Control(
                        HostMsg::Init { .. } | HostMsg::Flush | HostMsg::Cancel | HostMsg::Shutdown
                    ) | InboundHostFrame::Eof)
                );
                let sent = tx.send(frame).is_ok();
                if aborts_preview {
                    control_gen_reader.fetch_add(1, Ordering::Release);
                }
                if !sent || stop {
                    break;
                }
            }
        });

    // Note: the voice worker is an isolated ephemeral child process that auto-exits after 120s
    // idle (reclaiming 100% of unified memory), so we intentionally do NOT impose a tight MLX
    // buffer-cache cap here that would cause mid-utterance Metal reallocation spikes.

    let mut stdout = io::stdout().lock();
    let mut loaded_dir: Option<PathBuf> = None;
    let mut engine: Option<Qwen3AsrEngine> = None;
    let mut edit_tagger: Option<BidirEditTagger> = None;
    let mut neural_vad: Option<CausalMelVad> = None;
    let mut prompt_cache = WorkerPromptCache::default();
    let mut current: Option<ActiveUtterance> = None;
    let mut pending_frame: Option<InboundHostFrame> = None;

    loop {
        let frame = if let Some(queued) = pending_frame.take() {
            queued
        } else {
            let frame_res = if current.is_some() {
                match rx.recv_timeout(Duration::from_secs(30)) {
                    Ok(f) => f,
                    Err(mpsc::RecvTimeoutError::Timeout) => continue,
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            } else {
                match rx.recv_timeout(idle_timeout) {
                    Ok(f) => f,
                    Err(mpsc::RecvTimeoutError::Timeout | mpsc::RecvTimeoutError::Disconnected) => {
                        // Idle timeout elapsed: exit cleanly so OS reclaims 100% of Metal memory.
                        break;
                    }
                }
            };

            match frame_res {
                Ok(f) => f,
                Err(e) => {
                    let _ = write_json_frame(
                        &mut stdout,
                        &WorkerMsg::Error {
                            session_id: current.as_ref().map_or(0, |u| u.session_id),
                            message: e.to_string(),
                        },
                    );
                    break;
                }
            }
        };

        match frame {
            InboundHostFrame::Eof | InboundHostFrame::Control(HostMsg::Shutdown) => break,
            InboundHostFrame::Control(HostMsg::Cancel) => {
                current = None;
            }
            InboundHostFrame::Control(HostMsg::Init {
                session_id,
                model_dir,
                system_prompt,
                live_preview,
                max_record_secs,
                output_style,
                prev_commit,
            }) => {
                let dir_path = PathBuf::from(&model_dir);
                let needs_load =
                    loaded_dir.as_deref() != Some(dir_path.as_path()) || engine.is_none();
                if needs_load {
                    match Qwen3AsrEngine::load_from_dir(Path::new(&model_dir)) {
                        Ok(loaded) => {
                            edit_tagger = discover_edit_tagger_dir(&dir_path)
                                .and_then(|d| BidirEditTagger::load_from_dir(&d).ok());
                            neural_vad = discover_vad_model_path(&dir_path)
                                .and_then(|p| CausalMelVad::load_from_file(&p).ok());
                            engine = Some(loaded);
                            loaded_dir = Some(dir_path);
                        }
                        Err(e) => {
                            write_json_frame(
                                &mut stdout,
                                &WorkerMsg::Error {
                                    session_id,
                                    message: e.to_string(),
                                },
                            )?;
                            current = None;
                            continue;
                        }
                    }
                }
                let has_pass2_neural = edit_tagger.is_some() || has_unified_polish_backend();
                let native_written = engine.as_ref().is_some_and(|e| {
                    DeliveryPipeline::resolve(e, has_pass2_neural, output_style)
                        .uses_native_written()
                });
                current = Some(ActiveUtterance::new(
                    session_id,
                    &system_prompt,
                    &prev_commit,
                    live_preview,
                    output_style,
                    max_record_secs,
                    &mut prompt_cache,
                ));
                write_json_frame(
                    &mut stdout,
                    &WorkerMsg::Ready {
                        session_id,
                        native_written,
                    },
                )?;
                if needs_load && let Some(eng) = engine.as_ref() {
                    // Pre-compile Metal shaders immediately after Ready while the user is still
                    // speaking their first ~250 ms syllable.
                    eng.warmup();
                }
            }
            InboundHostFrame::Pcm(mut samples) => {
                // Capture `control_gen` BEFORE draining `rx`: if any `Init`/`Flush`/`Cancel`
                // arrived prior to this snapshot, it is guaranteed to be observed in
                // `rx.try_recv()` below; if one arrives afterward, `PreviewCancel::is_cancelled()`
                // aborts the preview mid-decode.
                let snap_gen = control_gen.load(Ordering::Acquire);
                // Drain any additional queued PCM chunks so preview always reflects the freshest
                // audio without falling behind on long dictations; stash any trailing control frame
                // into `pending_frame` so it is ALWAYS dispatched cleanly on the next iteration!
                while let Ok(Ok(next)) = rx.try_recv() {
                    match next {
                        InboundHostFrame::Pcm(more) => samples.extend_from_slice(&more),
                        InboundHostFrame::Control(c) => {
                            pending_frame = Some(InboundHostFrame::Control(c));
                            break;
                        }
                        InboundHostFrame::Eof => return Ok(()),
                    }
                }

                if let (Some(eng), Some(utt)) = (engine.as_ref(), current.as_mut()) {
                    let room = utt.max_samples.saturating_sub(utt.total_samples);
                    let take = room.min(samples.len());
                    let accepted_pcm = &samples[..take];
                    utt.active_pcm.extend_from_slice(accepted_pcm);
                    utt.total_samples += take;
                    utt.trailing_silence_samples =
                        trailing_silence_samples_from_tail(&utt.active_pcm);

                    // Zero-bloat long-pause guard: when the active buffer contains ONLY idle
                    // silence (e.g. while thinking after a pause-commit or before speaking), ring-
                    // trim dead air down to `0.40 s` so long pauses never accumulate audio or slow
                    // subsequent recognition.
                    if utt.last_emitted.is_empty()
                        && utt.trailing_silence_samples >= utt.active_pcm.len()
                        && utt.active_pcm.len() > IDLE_SILENCE_RING_SAMPLES * 2
                    {
                        let excess = utt.active_pcm.len() - IDLE_SILENCE_RING_SAMPLES;
                        utt.active_pcm.drain(..excess);
                        utt.trailing_silence_samples = utt.active_pcm.len();
                        utt.last_preview_samples = 0;
                    }

                    // Pause-triggered O(1) semantic checkpoint rolling: when the user has spoken a
                    // complete sentence (`>= 6 s`, ends cleanly on terminal punctuation) and pauses
                    // naturally for `>= 0.95 s`, polish and commit that sentence immediately during
                    // the pause and reset `active_pcm` + `stream_cache` so long multi-sentence
                    // dictations stay O(1) in latency and memory instead of slowing down over time!
                    let should_pause_roll = pending_frame.is_none()
                        && utt.active_pcm.len() >= PAUSE_ROLL_MIN_AUDIO_SAMPLES
                        && utt.trailing_silence_samples >= PAUSE_ROLL_SILENCE_SAMPLES
                        && !utt.last_emitted_replace
                        && utt.last_emitted.chars().count() >= PAUSE_ROLL_MIN_CHARS
                        && ends_with_terminal_sentence_punct(&utt.last_emitted);
                    let should_hard_roll = utt.active_pcm.len() >= MAX_ACTIVE_WINDOW_SAMPLES;

                    if should_pause_roll || should_hard_roll {
                        let (split, is_pause_boundary) = if should_pause_roll {
                            // Keep a natural 200 ms acoustic tail and discard trailing dead silence.
                            let keep_tail = SAMPLE_RATE / 5;
                            let speech_end = utt
                                .active_pcm
                                .len()
                                .saturating_sub(utt.trailing_silence_samples.saturating_sub(keep_tail));
                            (speech_end.max(SAMPLE_RATE), true)
                        } else {
                            (
                                find_low_energy_split(
                                    &utt.active_pcm,
                                    ROLL_MIN_SAMPLES,
                                    ROLL_MAX_SAMPLES,
                                ),
                                false,
                            )
                        };
                        let head = &utt.active_pcm[..split];
                        let has_pass2_neural =
                            edit_tagger.is_some() || has_unified_polish_backend();
                        let pipeline =
                            DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
                        let eff_prompt = pipeline.pass1_prompt(utt);
                        if has_speech_energy(head)
                            && let Ok(seg_text) = eng.transcribe_streaming(
                                head,
                                &eff_prompt,
                                256,
                                &mut utt.stream_cache,
                                true,
                            )
                        {
                            let cleaned = match pipeline {
                                DeliveryPipeline::TwoPassDeliver => {
                                    let draft = seg_text.trim();
                                    if draft.is_empty() {
                                        String::new()
                                    } else {
                                        execute_deliver_pass2(
                                            eng,
                                            edit_tagger.as_ref(),
                                            utt,
                                            draft,
                                            false,
                                            true,
                                            256,
                                        )
                                        .text
                                    }
                                }
                                DeliveryPipeline::NativeWritten
                                | DeliveryPipeline::LegacyRule(_) => {
                                    let (_, seg_body) = parse_replace_output(&seg_text, false);
                                    clean_transcript_with_style(
                                        seg_body,
                                        pipeline.pass1_postprocess_style(),
                                    )
                                }
                            };
                            let cleaned = if is_pause_boundary {
                                cleaned
                            } else {
                                strip_rolling_chunk_mid_phrase_period(&cleaned)
                            };
                            if !cleaned.is_empty() {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::CommitSegment {
                                        session_id: utt.session_id,
                                        text: cleaned,
                                    },
                                )?;
                            }
                        }
                        // A multi-segment long dictation is never an in-place short repair of the
                        // prior utterance.
                        utt.prev_commit.clear();
                        if is_pause_boundary {
                            utt.active_pcm.clear();
                            utt.trailing_silence_samples = 0;
                        } else {
                            utt.active_pcm.drain(..split);
                            utt.trailing_silence_samples =
                                utt.trailing_silence_samples.min(utt.active_pcm.len());
                        }
                        utt.last_preview_samples = 0;
                        utt.last_emitted.clear();
                        utt.last_emitted_replace = false;
                        utt.prev_preview_completed.clear();
                        if let Ok(mut st) = utt.prepolish.0.lock() {
                            st.cache.clear();
                            st.inflight.clear();
                            utt.prepolish.1.notify_all();
                        }
                        utt.stream_cache.reset();
                    }

                    // Emit incremental streaming preview when live_preview is enabled and no
                    // control frame (`Init`/`Flush`/`Cancel`) arrived yet.
                    let min_required_samples = if utt.last_preview_samples == 0 {
                        FIRST_PREVIEW_MIN_SAMPLES
                    } else {
                        utt.last_preview_samples + STREAM_MIN_NEW_SAMPLES
                    };
                    let preview_interval = effective_preview_interval(utt.active_pcm.len());
                    if pending_frame.is_none()
                        && utt.live_preview
                        && utt.active_pcm.len() >= min_required_samples
                        && utt.last_preview_at.elapsed() >= preview_interval
                        && has_speech_energy(&utt.active_pcm)
                    {
                        utt.last_preview_samples = utt.active_pcm.len();
                        let approx_secs = utt.active_pcm.len().div_ceil(SAMPLE_RATE);
                        let preview_budget = (approx_secs * 10 + 12).clamp(24, 160);
                        let has_pass2_neural = edit_tagger.is_some() || has_unified_polish_backend();
                        let pipeline =
                            DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
                        // For two-pass `mode: deliver` models (Wave 5+), Pass 1 streaming preview
                        // receives ONLY compact bias entities (`system_prompt`) — NEVER `prev:`,
                        // which belongs exclusively to Pass 2 so prior sentences can never leak or
                        // echo into the live input box!
                        let eff_prompt = pipeline.pass1_prompt(utt);
                        let eff_style = pipeline.pass1_postprocess_style();
                        let allow_replace =
                            pipeline == DeliveryPipeline::NativeWritten && utt.allows_replace(true);
                        let preview_started_at = Instant::now();
                        let cancel = PreviewCancel::new(&control_gen, snap_gen);
                        let preview_res = eng.transcribe_streaming_cancellable(
                            &utt.active_pcm,
                            &eff_prompt,
                            preview_budget,
                            &mut utt.stream_cache,
                            false,
                            Some(cancel),
                        );
                        // Stamp target cadence from preview start (with a tiny 35 ms floor after
                        // completion) so live text streams smoothly at ~5–7 FPS while `PreviewCancel`
                        // guarantees instant lock-free preemption on `Fn` key-up `Flush`.
                        let min_next_stamp = Instant::now()
                            .checked_sub(preview_interval.saturating_sub(Duration::from_millis(35)))
                            .unwrap_or(preview_started_at);
                        utt.last_preview_at = preview_started_at.max(min_next_stamp);
                        match preview_res {
                            Ok(None) => {
                                // Aborted cleanly because `Flush`/`Cancel` arrived mid-preview;
                                // immediately fall through to process the control frame with zero
                                // stale-decode stall.
                            }
                            Ok(Some(tail)) => {
                                if is_partial_replace_prefix(&tail) {
                                    // Wait for full `[REPLACE]` token before flashing raw brackets.
                                } else {
                                    let (replace_prev, body) =
                                        parse_replace_output(&tail, allow_replace);
                                    let raw_combined = utt.join_with_prefix(body);
                                    let combined =
                                        clean_transcript_with_style(&raw_combined, eff_style);
                                    if combined != utt.last_emitted
                                        || replace_prev != utt.last_emitted_replace
                                    {
                                        utt.last_emitted.clone_from(&combined);
                                        utt.last_emitted_replace = replace_prev;
                                        if !replace_prev {
                                            utt.maybe_dispatch_background_prepolish(&raw_combined);
                                        }
                                        write_json_frame(
                                            &mut stdout,
                                            &WorkerMsg::Partial {
                                                session_id: utt.session_id,
                                                text: combined,
                                                replace_prev,
                                            },
                                        )?;
                                    } else if !replace_prev && !raw_combined.is_empty() {
                                        // Even when the tail hasn't changed, a second identical
                                        // preview freezes leading completed sentences under
                                        // `LocalAgreement-2` so background pre-polish can start.
                                        utt.maybe_dispatch_background_prepolish(&raw_combined);
                                    }
                                }
                            }
                            Err(e) => {
                                write_json_frame(
                                    &mut stdout,
                                    &WorkerMsg::Error {
                                        session_id: utt.session_id,
                                        message: e.to_string(),
                                    },
                                )?;
                            }
                        }
                    }
                }
            }
            InboundHostFrame::Control(HostMsg::Flush) => {
                finish_utterance(
                    engine.as_ref(),
                    edit_tagger.as_ref(),
                    neural_vad.as_ref(),
                    current.take(),
                    &mut stdout,
                )?;
            }
        }
    }

    Ok(())
}

fn finish_utterance<W: io::Write>(
    engine: Option<&Qwen3AsrEngine>,
    edit_tagger: Option<&BidirEditTagger>,
    neural_vad: Option<&CausalMelVad>,
    utt: Option<ActiveUtterance>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let Some(mut utt) = utt else {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                session_id: 0,
                text: String::new(),
                replace_prev: false,
                noop: false,
                debug: None,
            },
        )?;
        return Ok(());
    };
    let Some(eng) = engine else {
        write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: "voice model is not loaded".into(),
            },
        )?;
        return Ok(());
    };

    let planned_wav = utt
        .debug_dir
        .clone()
        .and_then(|dir| plan_debug_wav_path(&dir, utt.active_pcm.len()).map(|(p, s)| (dir, p, s)));
    let wav_path = planned_wav.as_ref().map(|(_, _, s)| s.clone());

    let res = finish_utterance_inner(eng, edit_tagger, neural_vad, &mut utt, wav_path, stdout);

    if let Some((dir, path, _)) = planned_wav {
        spawn_save_debug_wav(dir, path, utt.active_pcm);
    }
    res
}

fn finish_utterance_inner<W: io::Write>(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    neural_vad: Option<&CausalMelVad>,
    utt: &mut ActiveUtterance,
    wav_path: Option<String>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let audio_ms = (utt.total_samples as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);

    if utt.active_pcm.is_empty() || !has_speech_energy(&utt.active_pcm) {
        write_json_frame(
            stdout,
            &WorkerMsg::Final {
                session_id: utt.session_id,
                text: clean_transcript_with_style(&utt.committed_prefix, utt.output_style),
                replace_prev: false,
                noop: false,
                debug: Some(VoiceDebugTrace {
                    audio_ms,
                    wav_path,
                    model_version: eng.model_version().to_string(),
                    ..VoiceDebugTrace::default()
                }),
            },
        )?;
        return Ok(());
    }

    // Neural CausalMelVad dead-air trimming (preferred when the 80 KB VAD model is installed):
    // - Utterances >= 8.0 s preserve sample 0 so cached 8.0 s AuT windows stay 100% valid while
    //   still stripping trailing dead air (> 250 ms, 180 ms safety margin).
    // - Utterances < 8.0 s have zero cached full windows, so leading + trailing dead air and
    //   internal > 900 ms pauses are trimmed cleanly while retaining `prev_out_ids` for lossless
    //   speculative verification.
    let mut vad_stats: Option<crate::vad::VadTrimStats> = None;
    let mut final_pcm = if let Some(vad) = neural_vad {
        let preserve_leading = utt.active_pcm.len() >= SAMPLE_RATE * 8;
        let (trimmed, stats) = vad.trim_and_compress_pcm(&utt.active_pcm, preserve_leading);
        vad_stats = Some(stats);
        if stats.applied && has_speech_energy(&trimmed) {
            if !preserve_leading && (stats.saved_leading_ms > 0 || stats.saved_internal_ms > 0) {
                utt.stream_cache.reset_audio_keep_draft();
            }
            trimmed
        } else if wav_path.is_some() {
            utt.active_pcm.clone()
        } else {
            std::mem::take(&mut utt.active_pcm)
        }
    } else if utt.active_pcm.len() > SAMPLE_RATE * 6 {
        let compressed = compress_long_silences(&utt.active_pcm);
        if compressed.len() + SAMPLE_RATE * 4 <= utt.active_pcm.len()
            && has_speech_energy(&compressed)
        {
            utt.stream_cache.reset_audio_keep_draft();
            compressed
        } else if wav_path.is_some() {
            utt.active_pcm.clone()
        } else {
            std::mem::take(&mut utt.active_pcm)
        }
    } else if wav_path.is_some() {
        utt.active_pcm.clone()
    } else {
        std::mem::take(&mut utt.active_pcm)
    };
    // Pad 200 ms of trailing silence for clean end-of-utterance punctuation.
    final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);

    let has_pass2_neural = edit_tagger.is_some() || has_unified_polish_backend();
    let pipeline = DeliveryPipeline::resolve(eng, has_pass2_neural, utt.output_style);
    let allow_replace = utt.allows_replace(pipeline.uses_native_written());

    match pipeline {
        DeliveryPipeline::TwoPassDeliver => finish_two_pass_deliver(
            eng,
            edit_tagger,
            utt,
            &final_pcm,
            vad_stats,
            allow_replace,
            audio_ms,
            wav_path,
            stdout,
        ),
        DeliveryPipeline::NativeWritten | DeliveryPipeline::LegacyRule(_) => finish_single_pass(
            eng,
            utt,
            pipeline,
            &final_pcm,
            allow_replace,
            audio_ms,
            wav_path,
            stdout,
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_two_pass_deliver<W: io::Write>(
    eng: &Qwen3AsrEngine,
    edit_tagger: Option<&BidirEditTagger>,
    utt: &mut ActiveUtterance,
    final_pcm: &[f32],
    vad_stats: Option<crate::vad::VadTrimStats>,
    allow_replace: bool,
    audio_ms: u64,
    wav_path: Option<String>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let eff_prompt = DeliveryPipeline::TwoPassDeliver.pass1_prompt(utt);
    let t_p1 = Instant::now();
    // Pass ONLY the clean, compact L1 live screen/document entities (`eff_prompt`, `<= 10` terms;
    // `memory:` is stripped by `parse_prompt_payload`) into Pass 1 so acoustically ambiguous
    // bilingual entities are resolved while the audio features are still present.
    let pass1_res =
        eng.transcribe_streaming(final_pcm, &eff_prompt, 384, &mut utt.stream_cache, true);
    let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
    match pass1_res {
        Ok(raw_tail) => {
            let draft = utt.join_with_prefix(&raw_tail);
            if draft.trim().is_empty() {
                write_json_frame(
                    stdout,
                    &WorkerMsg::Final {
                        session_id: utt.session_id,
                        text: String::new(),
                        replace_prev: false,
                        noop: false,
                        debug: Some(VoiceDebugTrace {
                            pass1_ms,
                            audio_ms,
                            wav_path,
                            model_version: eng.model_version().to_string(),
                            ..VoiceDebugTrace::default()
                        }),
                    },
                )?;
                return Ok(());
            }
            let p2 = execute_deliver_pass2(eng, edit_tagger, utt, &draft, allow_replace, true, 384);
            let scaffold_changed = !p2.post_guard_text.is_empty() && p2.post_guard_text != p2.text;
            let stage_trace = serde_json::json!({
                "guard_reason": p2.guard_reason,
                "post_guard": p2.post_guard_text,
                "post_scaffold": p2.text,
                "scaffold_changed": scaffold_changed,
                "vad": vad_stats.map(|s| serde_json::json!({
                    "orig_ms": s.orig_ms,
                    "trimmed_ms": s.trimmed_ms,
                    "saved_leading_ms": s.saved_leading_ms,
                    "saved_trailing_ms": s.saved_trailing_ms,
                    "saved_internal_ms": s.saved_internal_ms,
                    "tail_eou": s.tail_eou_prob,
                    "infer_us": s.vad_infer_us,
                    "applied": s.applied,
                })),
            })
            .to_string();
            write_json_frame(
                stdout,
                &WorkerMsg::Final {
                    session_id: utt.session_id,
                    text: p2.text,
                    replace_prev: p2.replace_prev,
                    noop: p2.noop,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: draft,
                        rag_terms: p2.rag_hits,
                        pass2_raw: p2.pass2_raw,
                        noop_guarded: p2.noop_guarded,
                        pass1_ms,
                        pass2_ms: p2.pass2_ms,
                        audio_ms,
                        wav_path,
                        model_version: eng.model_version().to_string(),
                        stage_trace,
                    }),
                },
            )
        }
        Err(e) => write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: e.to_string(),
            },
        ),
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_single_pass<W: io::Write>(
    eng: &Qwen3AsrEngine,
    utt: &mut ActiveUtterance,
    pipeline: DeliveryPipeline,
    final_pcm: &[f32],
    allow_replace: bool,
    audio_ms: u64,
    wav_path: Option<String>,
    stdout: &mut W,
) -> Result<(), VoiceError> {
    let eff_prompt = pipeline.pass1_prompt(utt);
    let t_p1 = Instant::now();
    let decode_res = if pipeline == DeliveryPipeline::NativeWritten {
        eng.transcribe(final_pcm, &eff_prompt, 384)
    } else {
        eng.transcribe_streaming(final_pcm, &eff_prompt, 384, &mut utt.stream_cache, true)
    };
    let pass1_ms = u64::try_from(t_p1.elapsed().as_millis()).unwrap_or(u64::MAX);
    match decode_res {
        Ok(tail) => {
            let (replace_prev, body) = parse_replace_output(&tail, allow_replace);
            let combined = clean_transcript_with_style(
                &utt.join_with_prefix(body),
                pipeline.pass1_postprocess_style(),
            );
            write_json_frame(
                stdout,
                &WorkerMsg::Final {
                    session_id: utt.session_id,
                    text: combined,
                    replace_prev,
                    noop: false,
                    debug: Some(VoiceDebugTrace {
                        pass1_draft: tail,
                        pass1_ms,
                        audio_ms,
                        wav_path,
                        model_version: eng.model_version().to_string(),
                        ..VoiceDebugTrace::default()
                    }),
                },
            )
        }
        Err(e) => write_json_frame(
            stdout,
            &WorkerMsg::Error {
                session_id: utt.session_id,
                message: e.to_string(),
            },
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effective_prompt_formats_prev_and_bias_cleanly() {
        let mut cache = WorkerPromptCache::default();
        let utt = ActiveUtterance::new(
            1,
            "基座, Fn",
            "一直摁住F1的。",
            true,
            VoiceOutputStyle::WrittenPolish,
            60,
            &mut cache,
        );
        assert_eq!(
            utt.effective_prompt(true),
            "mode: written\nprev: 一直摁住F1的。\n基座, Fn"
        );
        assert_eq!(
            DeliveryPipeline::NativeWritten.pass1_postprocess_style(),
            VoiceOutputStyle::Raw
        );
        assert_eq!(
            DeliveryPipeline::LegacyRule(VoiceOutputStyle::LightClean).pass1_postprocess_style(),
            VoiceOutputStyle::LightClean
        );
        assert!(utt.allows_replace(true));
        assert!(!utt.allows_replace(false));

        // Second utterance with identical prompt reuses cached Arc<PhoneticMemoryIndex> &
        // Arc<PackDictRag>!
        let utt2 = ActiveUtterance::new(
            2,
            "基座, Fn",
            "",
            true,
            VoiceOutputStyle::WrittenPolish,
            60,
            &mut cache,
        );
        assert!(Arc::ptr_eq(&utt.phonetic_memory, &utt2.phonetic_memory));
        assert!(Arc::ptr_eq(&utt.pack_rag, &utt2.pack_rag));
    }

    #[test]
    fn parse_replace_output_respects_safety_guard() {
        assert_eq!(
            parse_replace_output("[REPLACE]基座字体。", true),
            (true, "基座字体。")
        );
        assert_eq!(parse_replace_output("[REPLACE]", true), (true, ""));
        // Safety invariant: when `allow_replace == false`, never emit `replace_prev = true`!
        assert_eq!(
            parse_replace_output("[REPLACE]基座字体。", false),
            (false, "基座字体。")
        );
        assert_eq!(
            parse_replace_output("正常续说下一句。", true),
            (false, "正常续说下一句。")
        );
        assert!(is_partial_replace_prefix("[REP"));
        assert!(!is_partial_replace_prefix("[REPLACE]"));
        assert!(!is_partial_replace_prefix("正常"));
    }

    #[test]
    fn parse_deliver_output_handles_mece_three_actions_and_safety_guard() {
        assert_eq!(
            parse_deliver_output("[APPEND]假设我们不想去吃饭，那该怎么办？", true),
            DeliverAction::Append("假设我们不想去吃饭，那该怎么办？")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]今天先看架构。明天下午四点测发版。", true),
            DeliverAction::Rewrite("今天先看架构。明天下午四点测发版。")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]", true),
            DeliverAction::Rewrite("")
        );
        assert_eq!(
            parse_deliver_output("[REWRITE]基座字体。", false),
            DeliverAction::Append("基座字体。")
        );
        assert_eq!(parse_deliver_output("[NOOP]", true), DeliverAction::Noop);
        // Live flight-recorder #74: BPE-truncated `[APP]` before `app的话...` must never leak.
        assert_eq!(
            parse_deliver_output("[APP]app的话有一个问题就是", true),
            DeliverAction::Append("app的话有一个问题就是")
        );
        assert_eq!(
            parse_deliver_output("[REW]改成这个版本。", true),
            DeliverAction::Rewrite("改成这个版本。")
        );
        assert_eq!(
            parse_deliver_output("[REW]改成这个版本。", false),
            DeliverAction::Append("改成这个版本。")
        );
        assert_eq!(parse_deliver_output("[NOOP", true), DeliverAction::Noop);
        // Ordinary bracketed text unrelated to protocol prefixes must remain untouched.
        assert_eq!(
            parse_deliver_output("[TODO]后面再优化。", true),
            DeliverAction::Append("[TODO]后面再优化。")
        );
        // Pass 2 `terms:` comes strictly from unified `PhoneticMemoryIndex` RAG hits — zero
        // unfiltered bypasses for either CJK or ASCII terms.
        assert_eq!(
            build_deliver_system_prompt_with_rag(&["Fn".to_string()], "机作字体。"),
            "mode: deliver\nterms: Fn\nprev: 机作字体。"
        );
        assert_eq!(
            build_deliver_system_prompt_with_rag(
                &[
                    "瘦金体".to_string(),
                    "上下文".to_string(),
                    "Gemini".to_string()
                ],
                ""
            ),
            "mode: deliver\nterms: 瘦金体, 上下文, Gemini"
        );
        assert_eq!(
            build_deliver_system_prompt_with_rag(&[], "机作字体。"),
            "mode: deliver\nprev: 机作字体。"
        );
    }

    #[test]
    #[allow(clippy::too_many_lines)]
    fn noop_anti_swallow_guard_and_residual_hygiene_work() {
        // Only empty / pure hesitation grunts permit `[NOOP]`; semantic cancel phrases are NEVER
        // swallowed because flight-recorder audit (N=763) showed 0/15 true positives and 15/15
        // false swallows on normal sentences.
        assert!(should_allow_noop(""));
        assert!(should_allow_noop("呃，嗯。"));
        assert!(should_allow_noop("um, uh..."));
        assert!(!should_allow_noop("呃……算了没事"));
        assert!(!should_allow_noop("不用写了"));
        assert!(!should_allow_noop("还是先不做了。"));
        assert!(!should_allow_noop("那这些可以都删掉了。"));
        assert!(!should_allow_noop("No."));
        // Flight-recorder #176-#178: short substantive words (`大样`, `好的`, `ok`) MUST NEVER be
        // swallowed as `[NOOP]`.
        assert!(!should_allow_noop("大样。"));
        assert!(!should_allow_noop("好的。"));
        assert!(!should_allow_noop("ok"));
        // Substantive sentences must NEVER be silently swallowed by a stray `[NOOP]`.
        assert!(!should_allow_noop(
            "能讲一下现在过去几个小时里面输入法的整体改进吗？"
        ));
        assert!(!should_allow_noop("我觉得这个方案整体非常合理。"));
        // Flight-recorder #750: CJK-adjacent English hesitation (`然后um, ...`) is stripped cleanly.
        assert_eq!(
            strip_residual_en_hesitations("然后um, ranging service"),
            "然后 ranging service"
        );
        assert_eq!(
            strip_residual_en_hesitations("medium, summary, aluminum"),
            "medium, summary, aluminum"
        );
        // Flight-recorder #135: Pass 2 stutter deduplication (`A，A，A -> A`) keeps 100% of unique
        // substantive content and must NEVER be falsely rejected as append truncation!
        assert!(!is_severe_append_truncation(
            "而写一个 postmodern，postmodern，postmodern。",
            "而写一个 postmodern。"
        ));

        // Residual hesitation clusters and obvious weak-pause conjunction periods are cleaned.
        assert_eq!(
            clean_deliver_residual_artifacts(
                "我觉得一个是，嗯，就是不必要的文字，就像瘦金体。或者写了很多。但是。没召回。"
            ),
            "我觉得一个是，就是不必要的文字，就像瘦金体，或者写了很多，但是，没召回。"
        );

        // Live flight-recorder regression guards (#4, #5, #6, #8, #9):
        // 1. Anti-truncation guard catches Pass 2 dropping 80% of #8 and 60% of #5.
        assert!(is_severe_append_truncation(
            "你也看一下飞行记录仪，呃，就是我后面说的这句话，呃，他是被吞掉了，呃，那个，\
             但是最后的这句，呃，然后我又重说了一遍。",
            "你也看一下飞行记录仪。"
        ));
        assert!(is_severe_append_truncation(
            "呃，是，整错了，呃，中间有这个虽然质量很高，但是，呃，就这个但是，\
             后面的这个逗句号是错的。",
            "中间有这个虽然质量很高但是。"
        ));
        assert!(!is_severe_append_truncation(
            "呃，我觉得这个方案整体非常合理。",
            "我觉得这个方案整体非常合理。"
        ));
        // Whole-sentence deletion guard (#15): Pass 2 dropped leading question
        // `你觉得这个方向如何？` before `呃，好好点评一下……` despite 64% overall char retention and
        // zero contradiction cue!
        assert!(is_severe_append_truncation(
            "你觉得这个方向如何？呃，好好点评一下，就是目前打算做的事情。",
            "好好点评一下，就是目前打算做的事情。"
        ));
        // Genuine explicit contradiction restart MUST still be permitted.
        assert!(!is_severe_append_truncation(
            "明天下午三点开会。不对，改成明天下午四点半开会。",
            "明天下午四点半开会。"
        ));
        // Self-correction tail swallow guard (#29): Pass 2 kept the pre-correction clause
        // `吞数字，那接下来我会。` and prematurely hit EOS, swallowing
        // `不对，我不知道它会不会吞文字。`!
        assert!(is_severe_append_truncation(
            "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
             我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
            "我现在在测试Wave \
             9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会去吞数字，那接下来我会。"
        ));
        // Proper in-place self-correction preserving the corrected tail `文字` MUST pass.
        assert!(!is_severe_append_truncation(
            "我现在在测试Wave九，呃，我感觉目前似乎跟上一版的差距不是特别的大，\
             我不知道它会不会去吞数字，那接下来我会，呃，不对，呃，我不知道它会不会吞，呃，文字。",
            "我现在在测试Wave 9，我感觉目前似乎跟上一版的差距不是特别的大，不知道它会不会吞文字。"
        ));
        // Premature-EOS trailing-clause swallow guard (#52): Pass 2 kept 88% of the sentence
        // (`...让 GPU 能够。`) yet silently swallowed `去干那些，有高价值的事情。` after `, 呃,`.
        assert!(is_severe_append_truncation(
            "还是那句话，如果说你有一个想法要在 GPU \
             上去，去做，呃，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，然后，\
             关键是要从里面能够学习到，呃，这条路是否通，是否可以 double \
             down，还是，呃，要换一条路，呃，就，总之不要让 GPU 现着，让 GPU \
             能够，呃，去干那些，有高价值的事情。",
            "还是那句话，如果说你有一个想法要在 GPU \
             上去，去做，然后十分钟之内，我还没有给你回复的话，那你就按照这个想法去干，\
             关键是要从里面能够学习到，这条路是否通，是否可以 double \
             down，还是要换一条路，总之不要让 GPU 现着，让 GPU 能够。"
        ));
        // Mode-K character / bilingual gloss elision at the end MUST remain permitted!
        assert!(!is_severe_append_truncation(
            "我认可现在的这个风格骨架，按照你的说法来做，骨头的骨架子的架。",
            "我认可现在的这个风格骨架，按照你的说法来做。"
        ));
        assert!(!is_severe_append_truncation(
            "先把这个Walk Tree合到Maing下面，然后开一个新的Walk Tree，Work，工作的那个Work。",
            "先把这个worktree合到main下面，然后开一个新的worktree。"
        ));
        // Live flight-recorder #73: Wave 10 natively elided the entire standalone Mode-K gloss
        // sentence `骨架的，呃，那两个字是骨头的骨和架构的架。`; Rule 1 & Rule 4 must NOT revert
        // it!
        assert!(!is_severe_append_truncation(
            "但是如果你看这个骨架的话，它已经没有那种神韵了。骨架的，呃，\
             那两个字是骨头的骨和架构的架。",
            "但是如果你看这个骨架的话，它已经没有那种神韵了。"
        ));

        // Live flight-recorder #77: spoken hyphen crate name + asymmetric mid-phrase `,呃<CJK>`.
        assert_eq!(
            clean_deliver_residual_artifacts("大家可以看一下Decision杠R S是不是，呃需要更新。"),
            "大家可以看一下decision-rs是不是需要更新。"
        );
        assert_eq!(
            clean_deliver_residual_artifacts(
                "把index横杠tts杠R S和colab杠ctl都跑一遍，Qwen3杠ASR也要测。"
            ),
            "把index-tts-rs和colab-ctl都跑一遍，Qwen3-ASR也要测。"
        );
        // Natural Chinese with `杠` or standalone `，嗯。` or clause-starter `，呃然后` must stay
        // safe.
        assert_eq!(
            clean_deliver_residual_artifacts(
                "别抬杠了，这个API杠杆率很高，嗯。行吧，呃然后我们继续。"
            ),
            "别抬杠了，这个API杠杆率很高，嗯。行吧，然后我们继续。"
        );

        // 2. Anti-false-`[REWRITE]` guard rejects #9 (`body == prev`) & #6 (comment about `prev`),
        //    while allowing genuine homophone/slot rewrites (`F1 -> Fn`).
        assert!(!is_valid_rewrite_action(
            "你也看一下飞行记录仪。",
            "这几句都有严重的被吞掉的情况。",
            "你也看一下飞行记录仪。"
        ));
        assert!(!is_valid_rewrite_action(
            "中间有这个虽然质量很高但是。",
            "但是后面的这个句号是错的。",
            "但是后面的这个句号是错的。"
        ));
        assert!(is_valid_rewrite_action(
            "因为我们在说话的时候是一直摁住F1的。",
            "不对，是Fn。",
            "因为我们在说话的时候是一直摁住Fn的。"
        ));
        // Prompt-echo `[REWRITE]` hallucination guard (#64): only `越好` (2/9 = 22%) came from
        // `prev ∪ draft`, while `瘦金体/似乎/全跑` were fabricated from unrelated `terms:`.
        assert!(!is_valid_rewrite_action(
            "详细越好。",
            "越详细越好。",
            "瘦金体。似乎。全跑。越好。"
        ));
        // Short unprompted `[REWRITE]` hallucination guard (#185): `prev="大样。"`,
        // `draft="小样。"` fabricated `这` and dropped `小` without any repair cue.
        assert!(!is_valid_rewrite_action("大样。", "小样。", "这样。"));
        // Explicit short `[REWRITE]` (`prev="大样。"`, `draft="不对，是小样。"`, `body="小样。"`)
        // passes.
        assert!(is_valid_rewrite_action(
            "大样。",
            "不对，是小样。",
            "小样。"
        ));

        // 2b. `[APPEND]` `prev_commit`-leak boundary guard (#139, #143, #144): Pass 2 chose
        // `[APPEND]` yet echoed `prev_commit` verbatim or mis-tagged a rewrite as `[APPEND]`.
        assert!(has_appended_prev_leak(
            "另外，出字体的话，之前已经讲过了要出一万两千字的那个版本。\
             我觉得至少要先做到这个九千多字的可能还不够。",
            "要出氢键体先出受精体然后掩开。",
            "要出瘦金体先出瘦金体然后掩开。之前已经讲过了要出一万两千字的那个版本。\
             我觉得至少要先做到这个九千多字的可能还不够。"
        ));
        assert!(has_appended_prev_leak(
            "现在GPU都有哪些工作在做。\
             另外这个瘦金圆凯兰亭行凯东坡正文颜真卿楷汉隶碑刻这些都给我一个链接我好安装。",
            "楷体字。",
            "现在GPU都有哪些工作在做。\
             另外这个瘦金圆凯兰亭行凯东坡正文颜真卿楷体字碑刻这些都给我一个链接我好安装。"
        ));
        // Short-utterance `prev` leak (Invariant 2).
        assert!(has_appended_prev_leak(
            "明天上午九点。",
            "十点。",
            "明天上午十点。"
        ));
        // Legitimate user repetition of `prev_commit` in `draft` is grounded and MUST pass.
        assert!(!has_appended_prev_leak(
            "今天下午三点开会讨论架构设计，不要迟到。",
            "今天下午三点开会讨论架构设计，记得带方案。",
            "今天下午三点开会讨论架构设计，记得带方案。"
        ));
        // Short shared proper noun from `prev_commit` repaired in `draft` MUST pass.
        assert!(!has_appended_prev_leak(
            "我们来测试Antigravity语音输入法的效果。",
            "刚才那个anti gravity识别对了。",
            "刚才那个Antigravity识别对了。"
        ));

        // 3. Doubled-character 4-bit hallucination guard (#4: `大相径径` -> `大相径庭`).
        assert_eq!(
            repair_doubled_char_hallucination(
                "跟原有的形态已经大相径庭了。",
                "跟原有的形态已经大相径径了。"
            ),
            "跟原有的形态已经大相径庭了。"
        );

        // 4. Context-free alphanumeric hardware/version code scaffold (#38, #30, #27, #26).
        assert_eq!(
            clean_deliver_residual_artifacts("G四 H一百 A一百都怎么样，价格如何？"),
            "G4 H100 A100都怎么样，价格如何？"
        );
        assert_eq!(
            clean_deliver_residual_artifacts("把Wave九从A一百迁移到G四，再去Lasso三里看看Qwen三。"),
            "把Wave 9从A100迁移到G4，再去Lasso 3里看看Qwen3。"
        );
        // Live flight-recorder #89: case-insensitive + optional space (`wave十二` -> `Wave 12`)
        // while staying boundary-safe (`microwave一` untouched).
        assert_eq!(
            clean_deliver_residual_artifacts("现在看看wave十二和qwen 三，不要碰microwave一下。"),
            "现在看看Wave 12和Qwen3，不要碰microwave一下。"
        );
        // Never touch Chinese numerals without an ASCII code prefix or `A一个` classifiers.
        assert_eq!(
            clean_deliver_residual_artifacts("一百个人排第四名，A一个一个排查，一秒抓出真凶。"),
            "一百个人排第四名，A一个一个排查，一秒抓出真凶。"
        );

        // Live flight-recorder #96: impossible adjacent CJK punctuation pairs (`，？` -> `？`,
        // `，。` -> `。`, `？。` -> `？`) must collapse cleanly while preserving `……`, `——`,
        // `？！`.
        assert_eq!(
            clean_deliver_residual_artifacts(
                "问君能有几多愁，？恰似一江春水向东流，。你说真的？！对……——好的。"
            ),
            "问君能有几多愁？恰似一江春水向东流。你说真的？！对……——好的。"
        );

        // 5. Rolling chunk mid-phrase stitch period hygiene (#32, #20, #4).
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("我其实并不。"),
            "我其实并不"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("然后再根据一款。"),
            "然后再根据一款"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("我是真的要说一个中文表达的。"),
            "我是真的要说一个中文表达的"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("虽然质量很高，但是。"),
            "虽然质量很高，但是，"
        );
        assert_eq!(
            strip_rolling_chunk_mid_phrase_period("这是一个完整的句子。"),
            "这是一个完整的句子。"
        );

        // `split_bias_and_memory` isolates lifetime `memory:`, `debug_dir:` and `pack_dicts:` from
        // Pass 1 prompt.
        let (pass1, mem, dbg_dir, pack_rag) = split_bias_and_memory(
            "基座, Fn\nmemory: 瘦金体, 上下文, 异体字\ndebug_dir: /tmp/chime-debug",
        );
        assert_eq!(pass1, "基座, Fn");
        assert_eq!(dbg_dir.as_deref(), Some(Path::new("/tmp/chime-debug")));
        assert!(pack_rag.is_empty());
        let hits = mem.retrieve_for_draft("北宋徽宗皇帝的受精体离现在的圣下门很远。", 6);
        assert!(hits.contains(&"瘦金体".to_string()), "hits={hits:?}");
        assert!(hits.contains(&"上下文".to_string()), "hits={hits:?}");

        // Flight-recorder #252: a stray 1-char draft without any repair/delete cue MUST NEVER
        // delete half of `prev` via a pure-truncation `[REWRITE]`, whereas legitimate short
        // entity swaps and explicit delete commands remain allowed.
        assert!(!is_valid_rewrite_action(
            "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
            "看",
            "把前面的那句说错的给回退。"
        ));
        assert!(is_valid_rewrite_action(
            "我用的是大样。",
            "小样",
            "我用的是小样。"
        ));
        assert!(is_valid_rewrite_action(
            "把看debug看看为什么这句话没有把前面的那句说错的给回退。",
            "删掉前半句",
            "把前面的那句说错的给回退。"
        ));
    }

    #[test]
    #[allow(clippy::expect_used)]
    fn doubled_letter_english_typo_repair_fixes_improove_without_touching_valid_words() {
        use chime_lexicon::{CompiledDictBuilder, Lexicon};
        let mut lex = Lexicon::new();
        lex.insert_english_term("improve", -5.2, false);
        lex.insert_english_term("commit", -5.8, false);
        lex.insert_english_term("screen", -5.9, false);
        lex.insert_english_term("bellow", -8.5, false);
        let dir = tempfile::tempdir().expect("tempdir");
        let path = dir.path().join("en.imedict");
        CompiledDictBuilder::from_lexicon(&lex)
            .write_to_file(&path)
            .expect("build dict");
        let dict = CompiledDict::open_mmap(&path).expect("open mmap");

        assert_eq!(
            repair_doubled_letter_english_typos("然后可以去improove的。", &dict, &[]),
            "然后可以去improve的。"
        );
        // Valid English words (`commit`, `screen`, `bellow`) and unknown proper nouns
        // (`clickhouse`) MUST remain 100% untouched.
        assert_eq!(
            repair_doubled_letter_english_typos(
                "check commit screen bellow clickhouse",
                &dict,
                &[]
            ),
            "check commit screen bellow clickhouse"
        );
    }

    #[test]
    fn adaptive_preview_interval_scales_with_audio_length() {
        assert_eq!(
            effective_preview_interval(SAMPLE_RATE * 2),
            STREAM_PREVIEW_INTERVAL
        );
        assert_eq!(
            effective_preview_interval(SAMPLE_RATE * 8),
            STREAM_PREVIEW_INTERVAL_MEDIUM
        );
        assert_eq!(
            effective_preview_interval(SAMPLE_RATE * 15),
            STREAM_PREVIEW_INTERVAL_LONG
        );
    }

    #[test]
    fn dir_supports_unified_polish_reads_lora_capability_without_loading_weights()
    -> std::io::Result<()> {
        let dir = tempfile::tempdir()?;
        assert!(!dir_supports_unified_polish(dir.path()));

        std::fs::write(dir.path().join("rewrite_lora.safetensors"), b"stub")?;
        std::fs::write(
            dir.path().join("rewrite_lora_config.json"),
            r#"{"rank": 16, "alpha": 32, "supports_unified_polish": false}"#,
        )?;
        assert!(!dir_supports_unified_polish(dir.path()));

        std::fs::write(
            dir.path().join("rewrite_lora_config.json"),
            r#"{"rank": 16, "alpha": 32, "supports_unified_polish": true}"#,
        )?;
        assert!(dir_supports_unified_polish(dir.path()));
        // Single neural decision authority invariant: when `TwoPassDeliver` is selected (whether
        // via `supports_unified_polish` or `edit_tagger`), `uses_native_written()` MUST be true so
        // downstream legacy `BI-12L` text homophone swapping is strictly bypassed.
        assert!(DeliveryPipeline::TwoPassDeliver.uses_native_written());
        Ok(())
    }

    #[test]
    fn pause_roll_sentence_boundary_and_silence_tracker_behave_cleanly() {
        assert!(ends_with_terminal_sentence_punct("这块儿需要好好想一想。"));
        assert!(ends_with_terminal_sentence_punct("对吧？"));
        assert!(ends_with_terminal_sentence_punct("Done!"));
        assert!(ends_with_terminal_sentence_punct("Let's ship it."));
        assert!(!ends_with_terminal_sentence_punct("我觉得可以发0.32"));
        assert!(!ends_with_terminal_sentence_punct("如果用户长时间的停顿，"));
        assert!(!ends_with_terminal_sentence_punct("让这个过程"));

        let mut pcm: Vec<f32> = Vec::new();
        // Simulate continuous speech delivered in tiny 32 ms CoreAudio callbacks (512 samples):
        // trailing silence MUST remain 0 while speaking continuously!
        let speech_cb: Vec<f32> = (0u16..512)
            .map(|i| 0.05 * (f32::from(i) * 0.2).sin())
            .collect();
        for _ in 0..40 {
            pcm.extend_from_slice(&speech_cb);
            assert_eq!(trailing_silence_samples_from_tail(&pcm), 0);
        }
        // Short 0.6 s pause must NOT trigger pause-roll.
        pcm.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 60) / 100));
        assert!(trailing_silence_samples_from_tail(&pcm) < PAUSE_ROLL_SILENCE_SAMPLES);
        // Genuine 1.8 s long pause crosses PAUSE_ROLL_SILENCE_SAMPLES cleanly.
        pcm.extend(std::iter::repeat_n(0.0_f32, (SAMPLE_RATE * 120) / 100));
        assert!(trailing_silence_samples_from_tail(&pcm) >= PAUSE_ROLL_SILENCE_SAMPLES);
    }

    #[test]
    fn parse_prompt_payload_extracts_history_without_leaking_to_pass1() {
        let raw = "Rust, Clippy\nmemory: Chime, Qwen3\nhistory: 第一轮对话。\\n第二轮对话。";
        let parsed = parse_prompt_payload(raw);
        assert_eq!(parsed.pass1_prompt, "Rust, Clippy");
        assert!(!parsed.pass1_prompt.contains("第一轮对话"));
        assert_eq!(
            parsed.history_context.as_deref(),
            Some("第一轮对话。\n第二轮对话。")
        );
    }

    #[test]
    fn split_completed_sentences_and_stitch_handle_decimals_quotes_and_ascii() {
        let (done, tail) = split_completed_sentences(
            "我们刚刚发布了v0.32.1版本。然后准备做v0.33“历史上下文”！接着验证一下",
        );
        assert_eq!(
            done,
            vec![
                "我们刚刚发布了v0.32.1版本。",
                "然后准备做v0.33“历史上下文”！"
            ]
        );
        assert_eq!(tail, "接着验证一下");

        let (en_done, en_tail) =
            split_completed_sentences("Ship v0.32.1 now. Check latency! Still talking");
        assert_eq!(en_done, vec!["Ship v0.32.1 now.", "Check latency!"]);
        assert_eq!(en_tail, "Still talking");

        assert_eq!(
            stitch_polished_segments("第一句。", "第二句。"),
            "第一句。第二句。"
        );
        assert_eq!(
            stitch_polished_segments("First sentence.", "Second sentence."),
            "First sentence. Second sentence."
        );
    }

    #[test]
    fn resolve_prepolished_prefix_reuses_cache_joins_inflight_and_protects_short_prev_repairs() {
        let state = Arc::new((Mutex::new(PrepolishState::default()), Condvar::new()));
        let s1 = "第一句已经说完了，而且长度足够触发后台预润色。";
        let s2 = "第二句也在后台刚刚开始处理中，马上就要完成了。";
        let s3 = "最后这一句刚刚说完。";
        let long_draft = format!("{s1}{s2}{s3}");

        if let Ok(mut st) = state.0.lock() {
            st.cache.insert(s1.to_string(), "第一句已润色。".to_string());
            st.inflight.insert(s2.to_string());
        }

        // Short utterance with `has_prev_commit == true` must NOT consume prepolish cache so
        // cross-turn `REPLACE:` can inspect `prev_commit`.
        let short_draft = "不对，改一下。好的。";
        let (short_pre, short_rem) =
            resolve_prepolished_prefix(&state, short_draft, true, Duration::from_millis(20));
        assert!(short_pre.is_none());
        assert_eq!(short_rem, short_draft);

        // Spawn a thread that finishes `s2` after 25 ms and wakes the `Condvar`.
        let bg = Arc::clone(&state);
        let s2_owned = s2.to_string();
        let handle = thread::spawn(move || {
            thread::sleep(Duration::from_millis(25));
            if let Ok(mut st) = bg.0.lock() {
                st.cache
                    .insert(s2_owned.clone(), "第二句已润色。".to_string());
                st.inflight.remove(&s2_owned);
                bg.1.notify_all();
            }
        });

        // Even with `has_prev_commit == true`, a long multi-sentence paragraph (>= 36 chars)
        // reuses `s1` from cache, waits cleanly for in-flight `s2`, and leaves only `s3` for fn_up!
        let (pre, rem) =
            resolve_prepolished_prefix(&state, &long_draft, true, Duration::from_millis(300));
        assert!(handle.join().is_ok());
        assert_eq!(pre.as_deref(), Some("第一句已润色。第二句已润色。"));
        assert_eq!(rem, s3);
    }
}
