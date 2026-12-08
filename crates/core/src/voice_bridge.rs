//! Voice closed-loop integration for [`ChimeEngine`]: personal & screen entity biasing,
//! flight-recorder debug logging, cross-modal phonetic repair learning, and `BI-12L` filler
//! pruning.

use std::collections::HashMap;
#[cfg(feature = "neural-mlx")]
use std::time::Duration;

use chime_lexicon::Lexicon;
#[cfg(feature = "neural-mlx")]
use chime_lexicon::UserStore;
#[cfg(feature = "neural-mlx")]
use chime_neural::AsyncRerankHandle;

use crate::{ChimeEngine, discover_installed_packs};

impl ChimeEngine {
    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from
    /// high-information personal entities and the active session's rolling context.
    #[must_use]
    pub fn voice_bias_prompt(&self, session_id: u64, now_epoch_secs: u64) -> String {
        self.voice_bias_prompt_with_context(session_id, "", now_epoch_secs)
    }

    /// Builds a compact, read-only system prompt for offline `Qwen3-ASR-0.6B` context biasing from:
    /// 1. High-information personal entities (`user_store`, including 2-char domain words like
    ///    `基座`/`苹方`/`幂等` filtered purely by unigram surprisal rather than length hacks),
    /// 2. High-information domain/technical entities extracted once at keydown from the focused
    ///    editor's `surrounding_text`, and
    /// 3. The session's short rolling context tail.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn voice_bias_prompt_with_context(
        &self,
        session_id: u64,
        surrounding_text: &str,
        _now_epoch_secs: u64,
    ) -> String {
        if !self.config.voice.context_biasing {
            return String::new();
        }
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or("", |s| s.app_bundle_id.as_str());
        // 1. Pre-speech Pass 1 context (Line 1): ONLY high-information entities currently visible
        //    in the focused document (`surrounding_text`) — or, when AX returns empty (terminals /
        //    Electron / canvas apps), this app's own 3-min rolling committed context — plus live
        //    entities scoped to THIS `app_id` (or explicit cross-app user corrections). Never dump
        //    stale passive text captured in another app (e.g. browser chat prose) into Pass 1's
        //    unconditional pre-speech acoustic prompt (#131/#132).
        let mut terms = extract_surrounding_entities(&self.lexicon, surrounding_text, 8);
        if terms.is_empty()
            && !app_id.is_empty()
            && let Some((rolling, ts)) = self.app_rolling_context.get(app_id)
            && ts.elapsed() < std::time::Duration::from_mins(20)
        {
            terms = extract_surrounding_entities(&self.lexicon, rolling, 8);
        }
        let app_live_entities = self.active_live_entities_for_app(app_id);
        for ent in &app_live_entities {
            if terms.len() >= 10 {
                break;
            }
            if !terms.iter().any(|t| t.eq_ignore_ascii_case(ent)) {
                terms.push(ent.clone());
            }
        }
        let live_entities = self.active_live_entities();

        // 2. Unified Lifetime Bilingual Personal Memory (`memory:` line): prioritize RAM-only live
        //    screen/clipboard & 1-correction entities at the very front, followed by up to 450
        //    high-information personal entities across BOTH CJK (2..=6 chars) AND
        //    ASCII/alphanumeric/mixed terms (`Fn`, `4-bit`, `Qwen3`, `worktree`, `Hydrogen`,
        //    `瘦金体`, `基座`). `--voice-worker` keeps this line completely out of Pass 1 (zero
        //    prompt bloat / hijack) and indexes it into `PhoneticMemoryIndex` in `< 0.5 ms` for
        //    unified Pass 1 -> Pass 2 phonetic RAG.
        let raw_entities = self.user_store.all_lifetime_personal_entities(1400);
        let weight_by_lower: HashMap<String, f32> = raw_entities
            .iter()
            .map(|(s, w)| (s.to_ascii_lowercase(), *w))
            .collect();
        let mut memory_scored: Vec<(f32, String)> = Vec::new();
        for (surface, weight) in raw_entities {
            let char_cnt = surface.chars().count();
            let is_cjk = (2..=6).contains(&char_cnt)
                && surface
                    .chars()
                    .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c));
            let is_ascii_entity =
                (2..=24).contains(&char_cnt) && surface.chars().any(|c| c.is_ascii_alphanumeric());
            if !is_cjk && !is_ascii_entity {
                continue;
            }
            let app_cnt = self.user_store.app_affinity_count(app_id, &surface);
            if is_cjk && ((char_cnt == 2 && weight < 3.0) || (char_cnt == 3 && weight < 2.0)) {
                continue;
            }
            // Information-theoretic homophone-dominance guard: never inject a global 2-char CJK
            // habit (`文体`) into unconditional voice RAG when an exact homophone (`问题`) is >= 8x
            // more common in general Chinese, UNLESS it is active in this app's L2 scene memory or
            // live L1 screen context.
            if is_cjk
                && char_cnt == 2
                && app_cnt < 2
                && !live_entities.iter().any(|l| l == &surface)
                && has_dominant_common_homophone(&self.lexicon, &surface)
            {
                continue;
            }
            if is_ascii_entity {
                // Reject single-trailing-lowercase-letter alphanumeric typos (`A100c` when `A100`
                // exists with stronger verified habit weight).
                if surface.len() >= 4
                    && surface
                        .bytes()
                        .last()
                        .is_some_and(|b| b.is_ascii_lowercase())
                    && surface
                        .as_bytes()
                        .get(surface.len() - 2)
                        .is_some_and(u8::is_ascii_digit)
                {
                    let stem = surface[..surface.len() - 1].to_ascii_lowercase();
                    if weight_by_lower.get(&stem).is_some_and(|&sw| sw > weight) {
                        continue;
                    }
                }
                let has_digit = surface.bytes().any(|b| b.is_ascii_digit());
                let upper_cnt = surface.bytes().filter(u8::is_ascii_uppercase).count();
                let has_internal_upper = surface.bytes().skip(1).any(|b| b.is_ascii_uppercase());
                let is_structural_code = has_digit || upper_cnt >= 2 || has_internal_upper;
                if !is_structural_code && weight < 2.5 {
                    continue;
                }
            }
            if !is_high_information_entity(&self.lexicon, &surface) {
                continue;
            }
            let surprisal = entity_information_score(&self.lexicon, &surface);
            let app_mult = if app_cnt >= 2 { 1.35 } else { 1.0 };
            let score = surprisal * (1.0 + weight).ln().max(0.25) * app_mult;
            memory_scored.push((score, surface));
        }
        memory_scored.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut memory_terms: Vec<String> = Vec::with_capacity(450);
        for ent in live_entities {
            if !memory_terms.iter().any(|t| t.eq_ignore_ascii_case(&ent)) {
                memory_terms.push(ent);
                if memory_terms.len() >= 450 {
                    break;
                }
            }
        }
        for (_, surface) in memory_scored {
            if !memory_terms.contains(&surface) {
                memory_terms.push(surface);
                if memory_terms.len() >= 450 {
                    break;
                }
            }
        }

        // Line 1: strictly compact high-surprisal pre-speech terms for Pass 1.
        // Line 2 (optional): `memory: ...` consumed exclusively by Pass 1 -> Pass 2 Phonetic RAG.
        // Line 3 (optional): `debug_dir: ...` when `voice.debug_mode` is enabled.
        // Line 4 (optional): `pack_dicts: ...` zero-copy `mmap` `.imepack` dictionaries (poetry,
        // idioms, xiehouyu, proverbs, developer jargon) for `< 0.5 ms` Pass 1 -> Pass 2 RAG.
        let mut out_lines = Vec::with_capacity(4);
        let line1 = terms.join(", ");
        if !line1.is_empty() {
            out_lines.push(line1);
        }
        if !memory_terms.is_empty() {
            out_lines.push(format!("memory: {}", memory_terms.join(", ")));
        }
        if self.config.voice.debug_mode
            && let Some(dir) = &self.app_support_dir
        {
            out_lines.push(format!("debug_dir: {}", dir.join("voice-debug").display()));
        }
        if let Some(dir) = &self.app_support_dir {
            let mut pack_dict_paths: Vec<String> = Vec::new();
            for pack in discover_installed_packs(dir) {
                if let Some(dict_path) = pack.dict_path {
                    pack_dict_paths.push(dict_path.display().to_string());
                }
            }
            if !pack_dict_paths.is_empty() {
                out_lines.push(format!("pack_dicts: {}", pack_dict_paths.join("|")));
            }
        }
        if let Some(core_path) = self
            .bundle_resources_dir
            .as_ref()
            .map(|r| r.join("core.imedict"))
            .filter(|p| p.exists())
        {
            out_lines.push(format!("en_dict: {}", core_path.display()));
        }
        if let Some(hist) = self.active_discourse_history(app_id) {
            let escaped = hist.trim().replace('\r', "").replace('\n', "\\n");
            if !escaped.is_empty() {
                out_lines.push(format!("history: {escaped}"));
            }
        }
        out_lines.join("\n")
    }

    /// Records a flight-recorder voice utterance trace + unified input timeline row into local
    /// `SQLite` (`voice_debug_log` & `input_timeline`), and detects cross-modal voice-after-delete
    /// repairs within a 60-second window.
    #[allow(clippy::too_many_lines)]
    pub fn record_voice_debug_event_json(
        &mut self,
        session_id: u64,
        payload_json: &str,
        now_ms: u64,
    ) {
        #[derive(serde::Deserialize)]
        struct VoiceDebugPayload {
            #[serde(default)]
            stop_reason: String,
            #[serde(default)]
            audio_ms: u64,
            #[serde(default)]
            pass1_ms: u64,
            #[serde(default)]
            pass2_ms: u64,
            #[serde(default)]
            pass1_draft: String,
            #[serde(default)]
            rag_terms: String,
            #[serde(default)]
            prev_commit: String,
            #[serde(default)]
            pass2_raw: String,
            #[serde(default)]
            final_text: String,
            #[serde(default)]
            noop_guarded: bool,
            #[serde(default)]
            wav_path: String,
            #[serde(default)]
            model_version: String,
            #[serde(default)]
            stage_trace: String,
        }

        let Ok(p) = serde_json::from_str::<VoiceDebugPayload>(payload_json) else {
            return;
        };
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or_default(|s| s.app_bundle_id.clone());

        let row_id = self.user_store.record_voice_debug_event(
            now_ms,
            &app_id,
            &p.stop_reason,
            p.audio_ms,
            p.pass1_ms,
            p.pass2_ms,
            &p.pass1_draft,
            &p.rag_terms,
            &p.prev_commit,
            &p.pass2_raw,
            &p.final_text,
            p.noop_guarded,
            &p.wav_path,
            env!("CHIME_BUILD_VERSION"),
            &p.model_version,
            &p.stage_trace,
        );

        let now_secs = now_ms / 1000;
        let final_trimmed = p.final_text.trim();
        let mut repaired_old = String::new();
        let mut repaired_new = String::new();
        let mut prior_log_id = 0i64;
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            // Detect cross-modal voice-after-delete repair (user deleted a wrong word in the
            // prior voice utterance and immediately re-spoke the corrected 2..=6 char entity).
            if let Some((prev_voice, prev_ts)) = sess.last_voice_commit.as_ref()
                && now_secs.saturating_sub(*prev_ts) <= 60
                && !final_trimmed.is_empty()
                && final_trimmed.chars().count() <= 8
                && let Some(wrong_span) = find_phonetic_repair_span(prev_voice, final_trimmed)
            {
                repaired_old = wrong_span;
                repaired_new = final_trimmed.to_string();
                prior_log_id = sess.last_voice_log_id;
            }
            if row_id > 0 {
                sess.last_voice_log_id = row_id;
            }
        }
        if repaired_new.is_empty() {
            self.user_store.record_timeline_event(
                now_ms,
                "voice",
                &app_id,
                final_trimmed,
                "",
                "",
                row_id,
            );
        } else {
            if let Some(reading) = derive_entity_reading(&repaired_new) {
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
                self.user_store
                    .record_commit(&reading, &repaired_new, &app_id, now_secs);
            }
            let _ = self.promote_live_entity(&repaired_new);
            self.user_store.record_timeline_event(
                now_ms,
                "voice_repair",
                &app_id,
                final_trimmed,
                &repaired_old,
                &repaired_new,
                prior_log_id,
            );
        }
    }

    /// Records a finalized voice dictation commit into the active session's ephemeral L1 rolling
    /// context and short-window correction tracker.
    ///
    /// First-principles memory hygiene: unverified ASR outputs NEVER write directly into
    /// persistent `user_habits` (`L3`). Otherwise ASR hallucinations (`IFC`, `NAPS`, `TestFly`,
    /// `ISDN`, `轮训`) self-poison `user_habits` and loop straight back into Phonetic RAG.
    /// Persistent `L3` memory is updated strictly by explicit keyboard commits and explicit user
    /// corrections (`record_voice_correction`).
    pub fn record_voice_commit(&mut self, session_id: u64, committed: &str, now_epoch_secs: u64) {
        let trimmed = committed.trim();
        if trimmed.is_empty() {
            return;
        }
        // Keep unverified ASR text out of `app_rolling_context` and `user_habits` so OOV ASR
        // hallucinations (`cineapps`, `IFC`) can never self-loop back into Pass 1's pre-speech
        // acoustic prompt, while recording it into Pass 2's read-only `[HISTORY]` discourse stream.
        let mut discourse_app = String::new();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            sess.record_emitted_text(trimmed);
            sess.last_voice_commit = Some((trimmed.to_string(), now_epoch_secs));
            discourse_app.clone_from(&sess.app_bundle_id);
        }
        if !discourse_app.is_empty() {
            self.record_app_discourse_history(&discourse_app, trimmed);
            self.record_app_discourse_history(&discourse_app, "\n");
        }
    }

    /// Unified closed-loop voice correction funnel invoked on pure-voice `[REPLACE]` repairs or
    /// Selection-as-Replace overrides (`old_text -> new_text`). Extracts the minimal changed span,
    /// demotes/purges the mistaken `old_span` from `user_habits`, and promotes `new_span` directly
    /// into verified personal entity memory so subsequent utterances carry it automatically.
    pub fn record_voice_correction(
        &mut self,
        session_id: u64,
        old_text: &str,
        new_text: &str,
        now_epoch_secs: u64,
    ) -> Option<String> {
        let app_id = self
            .sessions
            .iter()
            .find(|s| s.id == session_id)
            .map_or_default(|s| s.app_bundle_id.clone());
        let new_trimmed = new_text.trim();
        if let Some(sess) = self.sessions.iter_mut().find(|s| s.id == session_id) {
            if new_trimmed.is_empty() {
                sess.last_voice_commit = None;
            } else {
                sess.record_emitted_text(new_trimmed);
                sess.last_voice_commit = Some((new_trimmed.to_string(), now_epoch_secs));
            }
        }
        if !new_trimmed.is_empty() && !app_id.is_empty() {
            self.record_app_rolling_context(&app_id, new_trimmed);
            self.record_app_rolling_context(&app_id, "\n");
        }
        let (old_span, new_span) = extract_correction_diff(old_text, new_text)?;
        let reading = derive_entity_reading(&new_span)?;
        if !old_span.is_empty()
            && old_span != new_span
            && let Some(old_reading) = derive_entity_reading(&old_span)
        {
            self.user_store
                .demote_or_purge_misrecognition(&old_reading, &old_span);
        }
        // Direct user correction receives a 2x initial boost so it immediately surfaces in
        // `active_personal_entities` on the very next utterance, and records a cross-modal
        // preference (`old_span -> new_span`) in `user_store` when both spans are concise.
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        self.user_store
            .record_commit(&reading, &new_span, &app_id, now_epoch_secs);
        if !old_span.is_empty()
            && old_span != new_span
            && old_span.chars().count() <= 8
            && new_span.chars().count() <= 8
        {
            self.user_store
                .record_negative_feedback(&reading, &old_span, &new_span);
        }
        self.record_session_entity(&new_span);
        let _ = self.promote_live_entity(&new_span);
        Some(new_span)
    }

    /// Post-processes a finalized voice dictation transcript according to `voice.output_style` and
    /// `voice.custom_fillers` (legacy path assuming non-native written model).
    #[must_use]
    pub fn polish_voice_transcript(&mut self, session_id: u64, transcript: &str) -> String {
        self.polish_voice_transcript_ex(session_id, transcript, false)
    }

    /// Post-processes a finalized voice dictation transcript. When `native_written == true`
    /// (Wave 3/4 models that natively perform spoken->written rewriting from acoustics), legacy
    /// hardcoded filler-pruning heuristics are bypassed; only explicit user `custom_fillers` and
    /// probabilistic `.imepack` `BI-12L` homophone rescue remain active.
    #[must_use]
    pub fn polish_voice_transcript_ex(
        &mut self,
        session_id: u64,
        transcript: &str,
        native_written: bool,
    ) -> String {
        let trimmed = transcript.trim();
        if trimmed.is_empty() || self.config.voice.output_style == "raw" {
            return trimmed.to_string();
        }

        let text = strip_custom_voice_fillers(trimmed, &self.config.voice.custom_fillers);
        // Native two-pass `mode: deliver` / Wave 3+ models already run unified bilingual
        // `PhoneticMemoryIndex` + zero-copy `.imepack` `PackDictRag` inside Pass 2 with full
        // acoustic grounding. Bypass legacy post-hoc `BI-12L` text-only homophone swapping so it
        // neither adds hidden latency nor overwrites valid domain terms (`剪枝 -> 建制`, #136).
        if native_written {
            return text;
        }
        #[cfg(not(feature = "neural-mlx"))]
        {
            let _ = session_id;
            text
        }
        #[cfg(feature = "neural-mlx")]
        {
            let Some(worker) = self.async_reranker.as_ref() else {
                return text;
            };

            let mut running_ctx = self
                .sessions
                .iter()
                .find(|s| s.id == session_id)
                .map_or_default(|s| s.left_context.clone());

            let run_legacy_filler_pruner = self.config.voice.output_style == "written_polish";
            let sentences = split_voice_sentences(&text);
            let mut polished = String::with_capacity(text.len());
            for sent in sentences {
                // 1. Acoustic-phonetic lexicon + lifetime personal memory homophone rescue: fixes
                //    OOV ASR slips (`受精体 -> 瘦金体`, `圣下门 -> 上下文`) using BOTH lifetime
                //    `user_store` entities AND installed `.imepack` dictionaries scored by
                //    `BI-12L`.
                let rescued = rescue_lexicon_homophones_with_lm(
                    worker,
                    &self.lexicon,
                    &self.user_store,
                    &running_ctx,
                    sent,
                );
                let refined = if run_legacy_filler_pruner {
                    prune_sentence_fillers_with_lm(worker, &running_ctx, &rescued)
                } else {
                    rescued
                };
                polished.push_str(&refined);
                running_ctx.push_str(&refined);
                if running_ctx.chars().count() > 128 {
                    let tail: String = running_ctx
                        .chars()
                        .rev()
                        .take(128)
                        .collect::<Vec<_>>()
                        .into_iter()
                        .rev()
                        .collect();
                    running_ctx = tail;
                }
            }
            if polished.trim().is_empty() {
                trimmed.to_string()
            } else {
                polished
            }
        }
    }
}

/// Information-theoretic threshold: everyday 2-char Chinese words (`我们`, `这个`, `可以`) carry
/// high unigram probability (`log_prob >= -4.25`) in `core.imedict`, whereas rarer domain 2-char
/// terms (`基座`, `苹方`, `内测`, `幂等`, `古籍`) fall below `-4.25` (or are OOV) and carry high
/// surprisal worthy of ASR context biasing.
const COMMON_TWO_CHAR_LOG_PROB: f32 = -4.25;

fn is_common_ascii_two_letter_stopword(s: &str) -> bool {
    matches!(
        s.to_ascii_lowercase().as_str(),
        "is" | "in"
            | "to"
            | "of"
            | "at"
            | "on"
            | "or"
            | "an"
            | "it"
            | "be"
            | "as"
            | "by"
            | "do"
            | "go"
            | "if"
            | "no"
            | "so"
            | "up"
            | "we"
            | "he"
            | "me"
            | "my"
            | "us"
    )
}

/// Returns `true` when `tok` is an ordinary English prose word (sentence-initial `TitleCase` like
/// `"Please"` / `"Although"` / `"Below"` or plain lowercase like `"summary"` / `"candidate"`, OR a
/// doubled-letter typo of a common English word like `"improove"`) rather than a technical
/// identifier, acronym, CamelCase symbol, or rare domain entity.
fn is_ordinary_english_prose_or_typo(lexicon: &Lexicon, tok: &str) -> bool {
    if !tok.bytes().all(|b| b.is_ascii_alphabetic()) {
        return false;
    }
    let upper_count = tok.bytes().filter(u8::is_ascii_uppercase).count();
    let has_internal_upper = tok.bytes().skip(1).any(|b| b.is_ascii_uppercase());
    // Acronyms (`MLX`, `CPU`, `GPU`, `IDEA`, `PR`) and CamelCase identifiers (`BidirEditTagger`,
    // `macOS`, `iPhone`) are always high-information entities.
    if upper_count >= 2 || has_internal_upper {
        return false;
    }
    let lower = tok.to_ascii_lowercase();
    if let Some(entry) = lexicon.lookup_english(&lower) {
        return !entry.is_tech_term && entry.log_prob > -9.5;
    }
    // Reject obvious doubled-letter spelling typos (`improove` -> `improve`) from poisoning the
    // cross-modal entity bus.
    if lower.len() >= 5 && upper_count == 0 {
        let b = lower.as_bytes();
        for i in 0..b.len().saturating_sub(1) {
            if b[i] == b[i + 1] {
                let mut cand = String::with_capacity(lower.len() - 1);
                cand.push_str(&lower[..i]);
                cand.push_str(&lower[i + 1..]);
                if lexicon
                    .lookup_english(&cand)
                    .is_some_and(|e| e.log_prob > -9.5)
                {
                    return true;
                }
            }
        }
    }
    false
}

fn lexicon_cjk_unigram_log_prob(lexicon: &Lexicon, surface: &str) -> Option<f32> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(surface, &empty_overrides)?;
    let syls: Vec<chime_phonetics::SyllableId> = py
        .split_whitespace()
        .filter_map(chime_phonetics::lookup_syllable)
        .collect();
    if syls.len() != surface.chars().count() {
        return None;
    }
    lexicon
        .lookup_exact(&syls)
        .into_iter()
        .find(|e| e.surface == surface)
        .map(|e| e.log_prob)
}

fn is_common_cjk_discourse_stopword(s: &str) -> bool {
    if matches!(
        s,
        "你看看"
            | "是不是"
            | "有没有"
            | "不知道"
            | "为什么"
            | "怎么样"
            | "没有什么"
            | "一下子"
            | "没关系"
            | "的时候"
            | "就可以"
            | "其实呢"
            | "所以说"
            | "也就是说"
            | "换句话说"
            | "总的来说"
            | "什么字体"
            | "各个字体"
            | "一个是"
            | "第二个"
            | "到现在"
            | "我觉得"
            | "看一下"
            | "试一下"
            | "这一版"
            | "上一版"
            | "用这个"
            | "像一个"
            | "免得"
            | "咋样"
            | "质量更高"
            | "什么时候"
            | "先试试"
    ) {
        return true;
    }
    // Structural linguistic filter (first principles — no whack-a-mole wordlists):
    // Reject compositional 2..=3 char pronoun, demonstrative, auxiliary, or modal-particle
    // fragments (`你不要`, `要这么`, `做这个`, `可行么`, `俺呢`, `使其`, `将其`, `也能`, `以一`)
    // that carry zero domain-entity identity.
    let chars: Vec<char> = s.chars().collect();
    let char_count = chars.len();
    if let Some(&last) = chars.last()
        && (2..=3).contains(&char_count)
        && matches!(last, '么' | '呢' | '吗' | '吧' | '啊' | '呀')
    {
        return true;
    }
    if char_count == 2
        && matches!(
            chars[0],
            '以' | '使' | '将' | '也' | '俺' | '你' | '我' | '他' | '她' | '这' | '那'
        )
    {
        return true;
    }
    if char_count == 3
        && (matches!(
            chars[0],
            '你' | '我' | '他' | '她' | '这' | '那' | '像' | '用' | '不' | '没' | '也'
        ) || chars.iter().any(|&c| matches!(c, '这' | '那' | '个')))
    {
        return true;
    }
    false
}

/// Returns `true` when `surface` has an exact-reading homophone in `core.imedict` that is at least
/// `~8x` (`delta_lp >= 2.1`) more frequent in general Chinese (e.g. `问题` dominates `文体`), so
/// injecting `surface` into global unconditional voice RAG would systematically hijack the far
/// more common word outside its home app.
fn has_dominant_common_homophone(lexicon: &Lexicon, surface: &str) -> bool {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let Some(py) = chime_lexicon::annotate_chinese_word(surface, &empty_overrides) else {
        return false;
    };
    let syls: Vec<chime_phonetics::SyllableId> = py
        .split_whitespace()
        .filter_map(chime_phonetics::lookup_syllable)
        .collect();
    if syls.len() != surface.chars().count() {
        return false;
    }
    let candidates = lexicon.lookup_exact(&syls);
    let Some(self_lp) = candidates
        .iter()
        .find(|e| e.surface == surface)
        .map(|e| e.log_prob)
    else {
        return false;
    };
    candidates
        .iter()
        .any(|e| e.surface != surface && e.log_prob - self_lp >= 2.1 && e.log_prob > -5.5)
}

/// Returns `true` when an OOV 2..=3 char CJK sequence is composed exclusively of ultra-frequent
/// characters (e.g. `是要`, `给它`, `用的是`, `先发`, `做得`), using the lexicon's own single-char
/// unigram probabilities rather than any hardcoded character list.
fn is_low_surprisal_oov_composition(lexicon: &Lexicon, surface: &str) -> bool {
    const HIGH_FREQ_CHAR_LOG_PROB: f32 = -5.45;
    let mut min_char_lp = f32::INFINITY;
    let mut single_buf = [0u8; 4];
    for ch in surface.chars() {
        let s = ch.encode_utf8(&mut single_buf);
        let lp = lexicon_cjk_unigram_log_prob(lexicon, s).unwrap_or(-9.5);
        min_char_lp = min_char_lp.min(lp);
    }
    min_char_lp >= HIGH_FREQ_CHAR_LOG_PROB
}

/// Returns `true` when an OOV 4..=6 char CJK sequence decomposes via Viterbi DP over
/// `core.imedict` into at least one genuinely rare/high-surprisal word or character (e.g.
/// `瘦金体字库`, `中关村软件园`, `量化感知训练`), while rejecting everyday compositional
/// conversational clauses (`好好想想`, `你觉得呢`, `不要一个`, `明有问题`).
fn has_high_surprisal_cjk_component(lexicon: &Lexicon, surface: &str) -> bool {
    const RARE_SEG_LOG_PROB: f32 = -5.80;
    const RARE_CHAR_LOG_PROB: f32 = -6.20;
    let run: Vec<char> = surface.chars().collect();
    let m = run.len();
    if m < 2 {
        return false;
    }
    let mut best_lp = vec![f32::NEG_INFINITY; m + 1];
    let mut prev_idx = vec![0usize; m + 1];
    let mut seg_lp = vec![0.0f32; m + 1];
    best_lp[0] = 0.0;
    for i in 0..m {
        if !best_lp[i].is_finite() {
            continue;
        }
        let mut single_buf = [0u8; 4];
        let s1 = run[i].encode_utf8(&mut single_buf);
        let raw_lp1 = lexicon_cjk_unigram_log_prob(lexicon, s1).unwrap_or(-9.5);
        let cand1 = best_lp[i] + raw_lp1 - 0.5;
        if cand1 > best_lp[i + 1] {
            best_lp[i + 1] = cand1;
            prev_idx[i + 1] = i;
            seg_lp[i + 1] = raw_lp1;
        }
        for span_len in 2..=4.min(m - i) {
            let span: String = run[i..i + span_len].iter().collect();
            if let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span) {
                let cand = best_lp[i] + lp;
                if cand > best_lp[i + span_len] {
                    best_lp[i + span_len] = cand;
                    prev_idx[i + span_len] = i;
                    seg_lp[i + span_len] = lp;
                }
            }
        }
    }
    let mut cur = m;
    while cur > 0 {
        let start = prev_idx[cur];
        let span_len = cur - start;
        let lp = seg_lp[cur];
        if (span_len == 1 && lp < RARE_CHAR_LOG_PROB) || (span_len >= 2 && lp < RARE_SEG_LOG_PROB) {
            return true;
        }
        cur = start;
    }
    false
}

fn entity_information_score(lexicon: &Lexicon, surface: &str) -> f32 {
    let trimmed = surface.trim();
    if trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
        return 6.5;
    }
    // Higher Shannon surprisal (`-log_prob`) = rarer, more valuable domain entity (`瘦金体`,
    // `基座`, `苹方`). OOV personal words receive a strong 7.5 surprisal score.
    lexicon_cjk_unigram_log_prob(lexicon, trimmed).map_or(7.5, |lp| (-lp).clamp(1.0, 9.0))
}

pub(crate) fn is_high_information_entity(lexicon: &Lexicon, surface: &str) -> bool {
    const COMMON_THREE_CHAR_LOG_PROB: f32 = -5.10;
    const COMMON_FOUR_PLUS_CHAR_LOG_PROB: f32 = -5.50;
    let trimmed = surface.trim();
    let char_count = trimmed.chars().count();
    if !(2..=24).contains(&char_count) {
        return false;
    }
    if trimmed.chars().any(|c| c.is_ascii_alphanumeric()) {
        if char_count == 2 && is_common_ascii_two_letter_stopword(trimmed) {
            return false;
        }
        if is_ordinary_english_prose_or_typo(lexicon, trimmed) {
            return false;
        }
        return !trimmed.chars().all(|c| c.is_ascii_digit());
    }
    if is_common_cjk_discourse_stopword(trimmed) {
        return false;
    }
    if char_count == 2 {
        // 2-char CJK term: decide purely by Shannon surprisal (`-log_prob > 4.25`), and for OOV
        // combinations require at least one non-trivial character so everyday function fragments
        // (`是要`, `给它`, `先发`) never impersonate rare proper nouns.
        return match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
            Some(lp) => lp < COMMON_TWO_CHAR_LOG_PROB,
            None => !is_low_surprisal_oov_composition(lexicon, trimmed),
        };
    }
    if char_count == 3 {
        // 3-char CJK term: filter out common everyday phrases (`为什么`, `不知道`, `的时候`)
        // and low-surprisal OOV function compositions (`用的是`, `想一下`) while keeping genuine
        // domain entities (`瘦金体`, `上下文`, `异体字`, `输入法`).
        return match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
            Some(lp) => lp < COMMON_THREE_CHAR_LOG_PROB,
            None => !is_low_surprisal_oov_composition(lexicon, trimmed),
        };
    }
    // 4..=6 char CJK phrases: enforce the same information-theoretic Shannon surprisal discipline
    // via Viterbi DP over `core.imedict`, rejecting compositional everyday conversational clauses
    // (`好好想想`, `你觉得呢`, `不要一个`, `明有问题`) while preserving genuine multi-character
    // proper nouns and domain terminology (`瘦金体字库`, `量化感知训练`).
    if char_count > 6 {
        return false;
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if matches!(
        chars[0],
        '你' | '我' | '他' | '她' | '这' | '那' | '不' | '没'
    ) || matches!(
        chars[chars.len() - 1],
        '呢' | '吗' | '么' | '吧' | '啊' | '呀' | '了' | '的'
    ) {
        return false;
    }
    match lexicon_cjk_unigram_log_prob(lexicon, trimmed) {
        Some(lp) => lp < COMMON_FOUR_PLUS_CHAR_LOG_PROB,
        None => has_high_surprisal_cjk_component(lexicon, trimmed),
    }
}

/// Extracts high-information ASCII/technical and rare 2..=4 char CJK domain entities from focused
/// document `surrounding_text` (read once at `Fn`-down for pre-speech context immunity).
#[allow(clippy::too_many_lines)]
pub(crate) fn extract_surrounding_entities(
    lexicon: &Lexicon,
    surrounding: &str,
    max_terms: usize,
) -> Vec<String> {
    if surrounding.trim().is_empty() || max_terms == 0 {
        return Vec::new();
    }
    let mut scores: HashMap<String, f32> = HashMap::new();

    // 1. ASCII / mixed technical identifiers (e.g. `Fn`, `Chime`, `Qwen3-ASR`, `MLX`, `A100`,
    //    `BidirEditTagger`, `beam_decoder.rs -> beam_decoder`).
    let mut cur = String::new();
    for ch in surrounding.chars().chain(std::iter::once(' ')) {
        if ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.') {
            cur.push(ch);
        } else if !cur.is_empty() {
            let mut tok = cur.trim_matches(|c| matches!(c, '-' | '_' | '.'));
            for ext in [
                ".rs", ".swift", ".py", ".ts", ".tsx", ".js", ".jsx", ".md", ".json", ".toml",
                ".yaml", ".yml", ".h", ".c", ".cpp", ".txt", ".log",
            ] {
                if let Some(stem) = tok.strip_suffix(ext)
                    && stem.len() >= 2
                {
                    tok = stem;
                    break;
                }
            }
            let len = tok.chars().count();
            let has_alpha = tok.chars().any(|c| c.is_ascii_alphabetic());
            let has_upper_or_digit = tok
                .chars()
                .any(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            if (2..=28).contains(&len)
                && has_alpha
                && (has_upper_or_digit || len >= 3)
                && !is_common_ascii_two_letter_stopword(tok)
                && !is_ui_chrome_stopword(tok)
                && !is_ordinary_english_prose_or_typo(lexicon, tok)
                && !crate::sanitize::is_sensitive_or_secret_text(tok)
            {
                *scores.entry(tok.to_string()).or_insert(0.0) += 6.0;
            }
            cur.clear();
        }
    }

    // 2. Rare 2..=4 char CJK domain terms extracted ONLY along DP-segmented word boundaries so
    //    cross-boundary slices (e.g. `以一` straddling `可以` + `一目了然`) are never minted.
    let chars: Vec<char> = surrounding.chars().collect();
    let n = chars.len();
    let mut pos = 0usize;
    while pos < n {
        if !('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
            continue;
        }
        let run_start = pos;
        while pos < n && ('\u{4E00}'..='\u{9FFF}').contains(&chars[pos]) {
            pos += 1;
        }
        let run = &chars[run_start..pos];
        let m = run.len();
        // Viterbi DP maximizing summed lexicon unigram log-probability over `[0..m]`.
        let mut best_lp = vec![f32::NEG_INFINITY; m + 1];
        let mut prev_idx = vec![0usize; m + 1];
        best_lp[0] = 0.0;
        for i in 0..m {
            if !best_lp[i].is_finite() {
                continue;
            }
            // Single-char fallback keeps DP connected even on OOV characters.
            let single: String = run[i..=i].iter().collect();
            let lp1 = lexicon_cjk_unigram_log_prob(lexicon, &single).unwrap_or(-9.5) - 0.5;
            if best_lp[i] + lp1 > best_lp[i + 1] {
                best_lp[i + 1] = best_lp[i] + lp1;
                prev_idx[i + 1] = i;
            }
            for span_len in 2..=4.min(m - i) {
                let span: String = run[i..i + span_len].iter().collect();
                if let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span) {
                    let cand = best_lp[i] + lp;
                    if cand > best_lp[i + span_len] {
                        best_lp[i + span_len] = cand;
                        prev_idx[i + span_len] = i;
                    }
                }
            }
        }
        let mut cur = m;
        while cur > 0 {
            let start = prev_idx[cur];
            let span_len = cur - start;
            if (2..=4).contains(&span_len) {
                let span: String = run[start..cur].iter().collect();
                if is_high_information_entity(lexicon, &span)
                    && (span_len != 2 || !has_dominant_common_homophone(lexicon, &span))
                    && let Some(lp) = lexicon_cjk_unigram_log_prob(lexicon, &span)
                    && lp < -4.5
                {
                    let surprisal = (-lp).min(12.0);
                    *scores.entry(span).or_insert(0.0) += surprisal;
                }
            }
            cur = start;
        }
        // Short standalone OOV CJK proper noun run (e.g. a person's name `"陈晓岚"` where `陈晓`
        // exists in `core.imedict` leaving a trailing single char `岚`, or a coined term `"瘦金体"`
        // in a window title / chat header): whenever the lexicon cannot cover the intact 2..=4 char
        // delimited run as one whole word (`prev_idx[m] != 0`), preserve the whole run!
        if prev_idx[m] != 0 && (2..=4).contains(&m) {
            let whole: String = run.iter().collect();
            if is_high_information_entity(lexicon, &whole)
                && lexicon_cjk_unigram_log_prob(lexicon, &whole).is_none()
            {
                *scores.entry(whole).or_insert(0.0) += 7.5;
            }
        }
    }

    let mut ranked: Vec<(String, f32)> = scores.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.into_iter().take(max_terms).map(|(t, _)| t).collect()
}

fn is_ui_chrome_stopword(tok: &str) -> bool {
    matches!(
        tok.to_ascii_lowercase().as_str(),
        "untitled"
            | "window"
            | "finder"
            | "document"
            | "settings"
            | "preferences"
            | "downloads"
            | "desktop"
            | "applications"
            | "messages"
            | "notifications"
            | "search"
            | "google"
            | "chrome"
            | "safari"
            | "firefox"
            | "preview"
            | "notes"
            | "https"
            | "http"
            | "localhost"
            | "index"
            | "readme"
    )
}

/// Computes the minimal changed `(old_span, new_span)` between a prior utterance and its in-place
/// replacement so the corrected entity (`F1 -> Fn`, `机作 -> 基座`) can be fed back into memory.
pub(crate) fn extract_correction_diff(old_text: &str, new_text: &str) -> Option<(String, String)> {
    let old_chars: Vec<char> = old_text.trim().chars().collect();
    let new_chars: Vec<char> = new_text.trim().chars().collect();
    if old_chars.is_empty() || new_chars.is_empty() || old_chars == new_chars {
        return None;
    }
    let mut prefix = 0usize;
    let min_len = old_chars.len().min(new_chars.len());
    while prefix < min_len && old_chars[prefix] == new_chars[prefix] {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < (min_len - prefix)
        && old_chars[old_chars.len() - 1 - suffix] == new_chars[new_chars.len() - 1 - suffix]
    {
        suffix += 1;
    }
    let mut old_start = prefix;
    let mut old_end = old_chars.len() - suffix;
    let mut new_start = prefix;
    let mut new_end = new_chars.len() - suffix;

    // Expand partial intra-token ASCII edits (`F1` -> `Fn`, `0.19.5` -> `0.19.6`) to the full
    // enclosing ASCII token boundary so the learned entity is the complete identifier.
    let is_tok = |c: char| c.is_ascii_alphanumeric() || matches!(c, '-' | '_' | '.');
    while new_start > 0
        && old_start > 0
        && is_tok(new_chars[new_start - 1])
        && (new_start < new_end && is_tok(new_chars[new_start])
            || old_start < old_end && is_tok(old_chars[old_start]))
    {
        new_start -= 1;
        old_start -= 1;
    }
    while new_end < new_chars.len()
        && old_end < old_chars.len()
        && is_tok(new_chars[new_end])
        && (new_end > new_start && is_tok(new_chars[new_end - 1])
            || old_end > old_start && is_tok(old_chars[old_end - 1]))
    {
        new_end += 1;
        old_end += 1;
    }

    let old_mid: String = old_chars[old_start..old_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_mid: String = new_chars[new_start..new_end]
        .iter()
        .collect::<String>()
        .trim_matches(|c: char| c.is_whitespace() || is_voice_punct(c))
        .to_string();
    let new_len = new_mid.chars().count();
    if !(2..=16).contains(&new_len) || new_mid == old_mid {
        return None;
    }
    Some((old_mid, new_mid))
}

pub(crate) fn derive_entity_reading(surface: &str) -> Option<String> {
    let trimmed = surface.trim();
    if trimmed.is_empty() {
        return None;
    }
    if trimmed.is_ascii() {
        let key: String = trimmed
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        return (!key.is_empty()).then_some(key);
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let py = chime_lexicon::annotate_chinese_word(trimmed, &empty_overrides)?;
    let joined: String = py.split_whitespace().collect();
    (!joined.is_empty()).then_some(joined)
}

fn ascii_consonant_skeleton(word: &str) -> String {
    let bytes: Vec<u8> = word
        .bytes()
        .filter(u8::is_ascii_alphabetic)
        .map(|b| b.to_ascii_lowercase())
        .collect();
    let mut out = String::with_capacity(bytes.len());
    let mut push = |c: char| {
        if !out.ends_with(c) {
            out.push(c);
        }
    };
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let next = bytes.get(i + 1).copied().unwrap_or(0);
        if b == b'p' && next == b'h' {
            push('f');
            i += 2;
            continue;
        }
        if matches!(b, b's' | b'c' | b'z') && next == b'h' {
            push('x');
            i += 2;
            continue;
        }
        if b == b'c' && next == b'k' {
            push('k');
            i += 2;
            continue;
        }
        match b {
            b'a' | b'e' | b'i' | b'o' | b'u' | b'y' => {
                if i == 0 {
                    push(b as char);
                }
            }
            b'h' => {
                if i == 0 {
                    push('h');
                }
            }
            b'c' => push(if matches!(next, b'e' | b'i' | b'y') {
                's'
            } else {
                'k'
            }),
            b'p' | b'b' => push('b'),
            b't' | b'd' => push('t'),
            b'k' | b'g' | b'q' => push('k'),
            b'v' | b'f' => push('f'),
            b'z' | b's' => push('s'),
            other => push(other as char),
        }
        i += 1;
    }
    out
}

fn ascii_levenshtein(a: &str, b: &str) -> usize {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    let mut prev: Vec<usize> = (0..=bb.len()).collect();
    let mut cur = vec![0usize; bb.len() + 1];
    for (i, &ac) in ab.iter().enumerate() {
        cur[0] = i + 1;
        for (j, &bc) in bb.iter().enumerate() {
            let cost = usize::from(ac != bc);
            cur[j + 1] = (prev[j + 1] + 1).min(cur[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    prev[bb.len()]
}

fn find_ascii_phonetic_repair_span(voice_text: &str, typed_word: &str) -> Option<String> {
    let target_lower = typed_word.to_ascii_lowercase();
    let is_short_acronym =
        typed_word.len() == 3 && typed_word.bytes().all(|b| b.is_ascii_uppercase());
    let target_skel = ascii_consonant_skeleton(&target_lower);
    if !is_short_acronym && target_skel.len() < 2 {
        return None;
    }

    // Collect single ASCII alphabetic tokens PLUS adjacent 2-token pairs (e.g. `C NAPS` -> `CNAPS`
    // for `Synapse`, `Z Maps` -> `ZMaps`) so space-split ASR misrecognitions are captured cleanly.
    let raw_tokens: Vec<&str> = voice_text
        .split(|c: char| !c.is_ascii_alphabetic())
        .filter(|w| !w.is_empty())
        .collect();
    let mut candidates: Vec<(String, String)> = Vec::with_capacity(raw_tokens.len() * 2);
    for &tok in &raw_tokens {
        if tok.len() >= 2 {
            candidates.push((tok.to_string(), tok.to_ascii_lowercase()));
        }
    }
    for pair in raw_tokens.windows(2) {
        if pair[0].len() <= 3 && pair[1].len() >= 2 && pair[0].len() + pair[1].len() >= 4 {
            let display = format!("{} {}", pair[0], pair[1]);
            // Standalone English letter "C" before a consonant is pronounced /siː/ (`s`), not /k/.
            let p0 = if pair[0].eq_ignore_ascii_case("c") {
                "si"
            } else {
                pair[0]
            };
            let merged = format!("{p0}{}", pair[1]).to_ascii_lowercase();
            candidates.push((display, merged));
        }
    }

    for (display, tok_lower) in candidates {
        if tok_lower == target_lower {
            continue;
        }
        // 1. Short 3-letter uppercase acronyms (`IFC`/`FC` -> `RFC`, `ISDN` -> `ISBN`)
        if is_short_acronym {
            let is_upper_tok = display
                .bytes()
                .filter(u8::is_ascii_alphabetic)
                .all(|b| b.is_ascii_uppercase());
            if is_upper_tok
                && (2..=4).contains(&tok_lower.len())
                && ascii_levenshtein(&tok_lower, &target_lower) == 1
            {
                return Some(display);
            }
            continue;
        }
        if tok_lower.len() < 4 {
            continue;
        }
        // 2. Shared >= 5-char prefix on compound technical words (`TestFly` -> `TestFlight`)
        if target_lower.len() >= 7
            && tok_lower.len() >= 6
            && tok_lower.as_bytes()[..5] == target_lower.as_bytes()[..5]
            && ascii_levenshtein(&tok_lower, &target_lower) <= 4
        {
            return Some(display);
        }
        let tok_skel = ascii_consonant_skeleton(&tok_lower);
        if tok_skel.len() < 2 {
            continue;
        }
        let same_onset = tok_skel.as_bytes()[0] == target_skel.as_bytes()[0]
            || matches!(
                (tok_skel.as_bytes()[0], target_skel.as_bytes()[0]),
                (b'c' | b'z', b's') | (b's', b'c' | b'z')
            );
        if !same_onset {
            continue;
        }
        let skel_dist = ascii_levenshtein(&tok_skel, &target_skel);
        let char_dist = ascii_levenshtein(&tok_lower, &target_lower);
        let exact_long_skel = skel_dist == 0
            && target_skel.len() >= 3
            && tok_lower.len().abs_diff(target_lower.len()) <= 2
            && (target_skel.len() >= 4 || char_dist <= 4);
        if exact_long_skel
            || (skel_dist == 0 && char_dist <= 3)
            || (skel_dist <= 1 && char_dist <= 2)
        {
            return Some(display);
        }
    }
    None
}

/// Returns the misheard span inside `voice_text` when `typed_word` (either a 2..=6 char CJK word
/// or a 3..=24 char ASCII technical entity typed by keyboard / re-spoken shortly after a voice
/// commit) phonetically matches a different span inside `voice_text` (e.g. `受精体` -> `瘦金体`,
/// `cineapps`/`C NAPS` -> `Synapse`, `IFC`/`FC` -> `RFC`, `ISDN` -> `ISBN`, `TestFly` ->
/// `TestFlight`, `Phlour` -> `Fluor`, `Cilera` -> `Cilia`, `Ligan` -> `ligand`).
pub(crate) fn find_phonetic_repair_span(voice_text: &str, typed_word: &str) -> Option<String> {
    let trimmed = typed_word.trim();
    if trimmed.is_ascii()
        && (3..=24).contains(&trimmed.len())
        && trimmed.bytes().all(|b| b.is_ascii_alphabetic())
    {
        return find_ascii_phonetic_repair_span(voice_text, trimmed);
    }
    let typed_chars: Vec<char> = trimmed.chars().collect();
    let span_len = typed_chars.len();
    if !(2..=6).contains(&span_len)
        || !typed_chars
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
    {
        return None;
    }
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let typed_py = chime_lexicon::annotate_chinese_word(typed_word, &empty_overrides)?;
    let typed_syls: Vec<&str> = typed_py.split_whitespace().collect();
    if typed_syls.len() != span_len {
        return None;
    }

    let v_chars: Vec<char> = voice_text.chars().collect();
    if v_chars.len() < span_len {
        return None;
    }
    for start in 0..=(v_chars.len() - span_len) {
        if !v_chars[start..start + span_len]
            .iter()
            .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
        {
            continue;
        }
        let span: String = v_chars[start..start + span_len].iter().collect();
        if span == typed_word {
            continue;
        }
        let Some(span_py) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides) else {
            continue;
        };
        let span_syls: Vec<&str> = span_py.split_whitespace().collect();
        if span_syls.len() != span_len {
            continue;
        }
        // Match exact or Mandarin near-homophone syllables (`in<->ing`, `z<->zh`, `n<->l`, …).
        let matches = typed_syls
            .iter()
            .zip(span_syls.iter())
            .all(|(a, b)| syllables_phonetically_close(a, b));
        if matches {
            return Some(span);
        }
    }
    None
}

#[cfg(test)]
pub(crate) fn is_phonetic_repair_of_voice(voice_text: &str, typed_word: &str) -> bool {
    find_phonetic_repair_span(voice_text, typed_word).is_some()
}

fn syllables_phonetically_close(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let norm = |s: &str| -> String {
        let s = s
            .strip_prefix("zh")
            .map(|r| format!("z{r}"))
            .or_else(|| s.strip_prefix("ch").map(|r| format!("c{r}")))
            .or_else(|| s.strip_prefix("sh").map(|r| format!("s{r}")))
            .or_else(|| s.strip_prefix('l').map(|r| format!("n{r}")))
            .or_else(|| s.strip_prefix('f').map(|r| format!("h{r}")))
            .unwrap_or_else(|| s.to_string());
        s.strip_suffix("ng").map_or(s.clone(), |r| format!("{r}n"))
    };
    norm(a) == norm(b)
}

fn is_voice_punct(c: char) -> bool {
    matches!(
        c,
        '，' | ',' | '、' | '。' | '.' | '！' | '!' | '？' | '?' | '；' | ';' | '：' | ':'
    )
}

fn is_voice_quote_open(c: char) -> bool {
    matches!(c, '“' | '「' | '『')
}

fn is_voice_quote_close(c: char) -> bool {
    matches!(c, '”' | '」' | '』')
}

/// Computes a per-char mask marking positions inside quotation marks (`“...”`, `「...」`, `"..."`)
/// so quoted mentions of filler words (e.g. `我说的词儿是“那个”`) are never pruned.
fn voice_quoted_mask(chars: &[char]) -> Vec<bool> {
    let mut mask = vec![false; chars.len()];
    let mut cjk_depth = 0usize;
    let mut in_ascii_dq = false;
    for (idx, &ch) in chars.iter().enumerate() {
        if is_voice_quote_open(ch) {
            cjk_depth += 1;
            mask[idx] = true;
            continue;
        }
        if is_voice_quote_close(ch) {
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

fn tidy_voice_clause_punct(raw: &str) -> String {
    let mut out: Vec<char> = Vec::with_capacity(raw.len());
    for ch in raw.chars() {
        if matches!(ch, '，' | ',' | '、') {
            let prev = out.iter().rev().copied().find(|c| !c.is_whitespace());
            if prev.is_none_or(is_voice_punct) {
                continue;
            }
        }
        out.push(ch);
    }
    while out.last().is_some_and(|c| matches!(c, '，' | ',' | '、')) {
        out.pop();
    }
    out.into_iter().collect::<String>().trim().to_string()
}

/// Strips user-configured custom filler phrases (`voice.custom_fillers`, separated by
/// `,`/`，`/`、`/ `;`/`；`/newline) outside quotation marks, collapsing any dangling punctuation.
pub(crate) fn strip_custom_voice_fillers(input: &str, custom_fillers: &str) -> String {
    let mut fillers: Vec<&str> = custom_fillers
        .split([',', '，', '、', ';', '；', '\n'])
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .collect();
    if fillers.is_empty() {
        return input.to_string();
    }
    fillers.sort_by_key(|s| std::cmp::Reverse(s.chars().count()));
    fillers.dedup();

    let filler_chars: Vec<Vec<char>> = fillers.iter().map(|s| s.chars().collect()).collect();
    let chars: Vec<char> = input.chars().collect();
    let quoted = voice_quoted_mask(&chars);
    let mut out: Vec<char> = Vec::with_capacity(chars.len());
    let mut i = 0usize;

    while i < chars.len() {
        if !quoted[i] {
            let mut matched_len = 0usize;
            for pat in &filler_chars {
                let len = pat.len();
                if i + len <= chars.len()
                    && !quoted[i..i + len].iter().any(|&q| q)
                    && chars[i..i + len] == pat[..]
                {
                    // Guard ASCII fillers against splitting inside a longer English word.
                    let ascii_pat = pat.iter().all(char::is_ascii_alphanumeric);
                    if ascii_pat {
                        let before_ok = i == 0 || !chars[i - 1].is_ascii_alphanumeric();
                        let after_ok =
                            i + len >= chars.len() || !chars[i + len].is_ascii_alphanumeric();
                        if !before_ok || !after_ok {
                            continue;
                        }
                    }
                    matched_len = len;
                    break;
                }
            }
            if matched_len > 0 {
                // If preceded by a clause comma and followed directly by content (e.g.
                // `可以，那个发布了` -> `可以发布了`), drop the dangling pre-filler comma too.
                let next_is_punct = chars
                    .get(i + matched_len)
                    .is_some_and(|&c| is_voice_punct(c));
                if !next_is_punct && out.last().is_some_and(|&c| matches!(c, '，' | ',' | '、')) {
                    out.pop();
                }
                i += matched_len;
                while i < chars.len() && matches!(chars[i], '，' | ',' | '、') && next_is_punct {
                    i += 1;
                }
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }

    let cleaned = tidy_voice_clause_punct(&out.into_iter().collect::<String>());
    if cleaned
        .chars()
        .any(|c| !c.is_whitespace() && !is_voice_punct(c))
    {
        cleaned
    } else {
        input.to_string()
    }
}

/// Splits a transcript into sentence segments while preserving trailing terminators (`。？！\n`).
#[cfg(feature = "neural-mlx")]
fn split_voice_sentences(text: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut start = 0usize;
    for (idx, ch) in text.char_indices() {
        if matches!(ch, '。' | '！' | '？' | '\n') {
            let end = idx + ch.len_utf8();
            out.push(&text[start..end]);
            start = end;
        }
    }
    if start < text.len() {
        out.push(&text[start..]);
    }
    out
}

/// Generates single-edit deletion proposals for ambiguous spoken fillers (`那个`, `这个`, `就是`,
/// `其实`, `然后`, `的话`) outside quotes so `BI-12L` can verify whether deleting them strictly
/// lowers sentence perplexity.
#[cfg(any(test, feature = "neural-mlx"))]
pub(crate) fn generate_filler_deletion_proposals(sentence: &str) -> Vec<String> {
    const AMBIGUOUS_FILLERS: &[&str] = &["那个", "这个", "就是", "其实", "然后", "的话"];
    const FALSE_START_FIRST: &[&str] = &[
        "如果", "假如", "要是", "因为", "但是", "不过", "或者", "还是", "就是", "其实", "然后",
    ];
    const FALSE_START_SECOND: &[&str] = &[
        "比如", "其实", "就是", "但是", "不过", "所以", "或者", "还是", "应该",
    ];
    const MAX_PROPOSALS: usize = 6;

    let chars: Vec<char> = sentence.chars().collect();
    if chars.len() < 6 {
        return Vec::new();
    }
    let quoted = voice_quoted_mask(&chars);
    let mut proposals: Vec<String> = Vec::new();

    // 1. Adjacent false-start introducers (`如果比如` / `或者还是` / `因为其实`): propose dropping
    //    the abandoned first introducer so `BI-12L` verifies perplexity gain.
    for &first in FALSE_START_FIRST {
        let f_pat: Vec<char> = first.chars().collect();
        let f_len = f_pat.len();
        if chars.len() <= f_len + 3 {
            continue;
        }
        for i in 0..=chars.len() - f_len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + f_len].iter().any(|&q| q) || chars[i..i + f_len] != f_pat[..] {
                continue;
            }
            let mut next_pos = i + f_len;
            if next_pos < chars.len() && matches!(chars[next_pos], '，' | ',' | '、') {
                next_pos += 1;
            }
            let tail: String = chars[next_pos..(next_pos + 3).min(chars.len())]
                .iter()
                .collect();
            if !FALSE_START_SECOND.iter().any(|s| tail.starts_with(s)) {
                continue;
            }
            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..i]);
            cand_chars.extend_from_slice(&chars[next_pos..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }

    // 2. Ambiguous discourse fillers (`那个`, `这个`, `就是`, `其实`, `然后`, `的话`).
    for &filler in AMBIGUOUS_FILLERS {
        let pat: Vec<char> = filler.chars().collect();
        let len = pat.len();
        if chars.len() <= len + 2 {
            continue;
        }
        for i in 0..=chars.len() - len {
            if proposals.len() >= MAX_PROPOSALS {
                return proposals;
            }
            if quoted[i..i + len].iter().any(|&q| q) || chars[i..i + len] != pat[..] {
                continue;
            }
            let prev_is_comma = i > 0 && matches!(chars[i - 1], '，' | ',' | '、');
            let next_is_comma =
                i + len < chars.len() && matches!(chars[i + len], '，' | ',' | '、');

            let mut del_start = i;
            let mut del_end = i + len;
            if prev_is_comma && !next_is_comma {
                del_start -= 1;
            } else if next_is_comma {
                del_end += 1;
            }

            let mut cand_chars = Vec::with_capacity(chars.len());
            cand_chars.extend_from_slice(&chars[..del_start]);
            cand_chars.extend_from_slice(&chars[del_end..]);
            let cand = tidy_voice_clause_punct(&cand_chars.into_iter().collect::<String>());
            if cand != sentence && cand.chars().count() >= 3 && !proposals.contains(&cand) {
                proposals.push(cand);
            }
        }
    }
    proposals
}

/// Applies `BI-12L` perplexity-gated semantic filler pruning to one sentence (`<= 2` passes,
/// strictly accepting deletions only when per-character mean log-probability improves by at least
/// `0.14` nats/char).
/// Generates phonetic homophone/near-homophone replacement proposals for OOV 2..=4 CJK spans
/// using the loaded `Lexicon` (`core.imedict` + installed `.imepack` dictionaries), e.g.,
/// `受精体 (shou jing ti)` -> `瘦金体 (shou jin ti)` or `一体字` -> `异体字`.
#[cfg(feature = "neural-mlx")]
fn build_personal_fuzzy_map(
    lexicon: &Lexicon,
    user_store: &UserStore,
) -> HashMap<String, Vec<(String, f32)>> {
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut personal_by_fuzzy: HashMap<String, Vec<(String, f32)>> = HashMap::new();
    for (surf, weight) in user_store.all_lifetime_personal_entities(600) {
        let char_len = surf.chars().count();
        if !(2..=5).contains(&char_len)
            || !surf.chars().all(|c| ('\u{4E00}'..='\u{9FFF}').contains(&c))
            || !is_high_information_entity(lexicon, &surf)
        {
            continue;
        }
        if let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&surf, &empty_overrides) {
            let fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");
            if !fkey.is_empty() {
                personal_by_fuzzy
                    .entry(fkey)
                    .or_default()
                    .push((surf, weight));
            }
        }
    }
    personal_by_fuzzy
}

#[allow(clippy::too_many_lines)]
#[cfg(feature = "neural-mlx")]
fn generate_lexicon_homophone_proposals(
    lexicon: &Lexicon,
    user_store: &UserStore,
    sentence: &str,
) -> Vec<(String, f32)> {
    let chars: Vec<char> = sentence.chars().collect();
    let n = chars.len();
    if n < 2 {
        return Vec::new();
    }

    let asr_fuzzy = chime_phonetics::FuzzyConfig {
        z_zh: true,
        c_ch: true,
        s_sh: true,
        n_l: true,
        f_h: true,
        r_l: false,
        an_ang: true,
        en_eng: true,
        in_ing: true,
        ian_iang: true,
        uan_uang: true,
        ue_ve: true,
        fuzzy_penalty: 0.35,
    };
    let empty_overrides: HashMap<&str, &str> = HashMap::new();
    let mut proposals: Vec<(f32, f32, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let personal_by_fuzzy = build_personal_fuzzy_map(lexicon, user_store);

    for span_len in [4usize, 3, 2] {
        if n < span_len {
            continue;
        }
        for start in 0..=(n - span_len) {
            if !chars[start..start + span_len]
                .iter()
                .all(|c| ('\u{4E00}'..='\u{9FFF}').contains(c))
            {
                continue;
            }
            let span: String = chars[start..start + span_len].iter().collect();
            let Some(py_spaced) = chime_lexicon::annotate_chinese_word(&span, &empty_overrides)
            else {
                continue;
            };
            let span_fkey: String = py_spaced
                .split_whitespace()
                .map(fold_mandarin_fuzzy_syllable)
                .collect::<Vec<_>>()
                .join("|");

            // 1. Lifetime personal memory fuzzy-homophone proposals (`受精体 -> 瘦金体`).
            if let Some(matches) = personal_by_fuzzy.get(&span_fkey) {
                for (surf, weight) in matches {
                    if surf == &span || surf.chars().count() != span_len {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(surf);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Calibrated personal habit prior (capped at +1.8 nats so context still
                        // gates real biology usage like `受精卵`).
                        let prior = (0.45 * (1.0 + weight).ln()).clamp(0.3, 1.8);
                        #[allow(clippy::cast_precision_loss)]
                        let priority = 10.0 + prior + (span_len as f32) * 0.8;
                        proposals.push((priority, prior, cand));
                    }
                }
            }

            let syls: Vec<chime_phonetics::SyllableId> = py_spaced
                .split_whitespace()
                .filter_map(chime_phonetics::lookup_syllable)
                .collect();
            if syls.len() != span_len {
                continue;
            }

            // Skip spans that are already established words in the lexicon (for 2-char spans,
            // skip any exact match; for 3-4 char spans, skip if already a solid dictionary entry).
            let exact_entries = lexicon.lookup_exact(&syls);
            let known_exact = exact_entries
                .iter()
                .find(|e| e.surface == span)
                .is_some_and(|e| span_len == 2 || e.log_prob >= -5.5);
            if known_exact {
                continue;
            }

            // Build exact + single-syllable Mandarin acoustic confusion variants (`in<->ing`,
            // `z<->zh`, `n<->l`, etc.).
            let mut variant_syls: Vec<Vec<chime_phonetics::SyllableId>> = Vec::with_capacity(8);
            variant_syls.push(syls.clone());
            for pos in 0..span_len {
                let canon = chime_phonetics::canonical_syllable(syls[pos]);
                for (alt_id, _) in asr_fuzzy.expand(canon).into_iter().take(2) {
                    if alt_id != syls[pos] {
                        let mut alt = syls.clone();
                        alt[pos] = alt_id;
                        variant_syls.push(alt);
                    }
                }
            }

            for vs in variant_syls {
                for entry in lexicon.lookup_exact_with_limit(&vs, 4) {
                    if entry.surface == span
                        || entry.surface.chars().count() != span_len
                        || entry.log_prob < -6.5
                    {
                        continue;
                    }
                    let mut cand = String::with_capacity(sentence.len());
                    for &c in &chars[..start] {
                        cand.push(c);
                    }
                    cand.push_str(&entry.surface);
                    for &c in &chars[start + span_len..] {
                        cand.push(c);
                    }
                    if seen.insert(cand.clone()) {
                        // Prefer longer multi-char dictionary matches with strong unigram prior.
                        #[allow(clippy::cast_precision_loss)]
                        let priority = entry.log_prob + (span_len as f32) * 0.8;
                        proposals.push((priority, 0.0, cand));
                    }
                }
            }
        }
    }

    proposals.sort_by(|a, b| b.0.total_cmp(&a.0));
    proposals
        .into_iter()
        .take(12)
        .map(|(_, prior, s)| (s, prior))
        .collect()
}

#[cfg(feature = "neural-mlx")]
fn fold_mandarin_fuzzy_syllable(raw: &str) -> String {
    let mut s = raw.trim().to_ascii_lowercase();
    if let Some(rest) = s.strip_prefix("zh") {
        s = format!("z{rest}");
    } else if let Some(rest) = s.strip_prefix("ch") {
        s = format!("c{rest}");
    } else if let Some(rest) = s.strip_prefix("sh") {
        s = format!("s{rest}");
    } else if let Some(rest) = s.strip_prefix('n') {
        s = format!("l{rest}");
    } else if let Some(rest) = s.strip_prefix('f') {
        s = format!("h{rest}");
    }
    if let Some(stem) = s.strip_suffix("ng") {
        s = format!("{stem}n");
    }
    s
}

/// Applies batched `BI-12L` contextual log-prob passes (`< 5 ms`) to rescue OOV acoustic homophones
/// (`受精体 -> 瘦金体`, `一体字 -> 异体字`) using BOTH lifetime `user_store` personal memory and
/// loaded `.imepack` dictionaries.
#[cfg(feature = "neural-mlx")]
fn rescue_lexicon_homophones_with_lm(
    worker: &AsyncRerankHandle,
    lexicon: &Lexicon,
    user_store: &UserStore,
    left_context: &str,
    sentence: &str,
) -> String {
    // Length-invariant total log-probability gain (`>= +2.6` nats ≈ 13.5x higher probability under
    // `BI-12L`, plus calibrated personal habit prior up to +1.8 nats for lifetime user entities).
    const MIN_TOTAL_LP_GAIN: f32 = 2.6;

    let mut current = sentence.to_string();
    for _pass in 0..6 {
        let proposals = generate_lexicon_homophone_proposals(lexicon, user_store, &current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        let mut priors = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        priors.push(0.0_f32);
        for (cand, prior) in proposals {
            batch.push(cand);
            priors.push(prior);
        }

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(120)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };
        #[allow(clippy::cast_precision_loss)]
        let char_len = current.chars().count().max(1) as f32;

        let mut best_idx = 0usize;
        let mut best_gain = 0.0_f32;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score {
                let total_gain = (lp - base_lp) * char_len + priors[idx];
                if total_gain >= MIN_TOTAL_LP_GAIN && total_gain > best_gain {
                    best_gain = total_gain;
                    best_idx = idx;
                }
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}

#[cfg(feature = "neural-mlx")]
fn prune_sentence_fillers_with_lm(
    worker: &AsyncRerankHandle,
    left_context: &str,
    sentence: &str,
) -> String {
    const MIN_MEAN_LP_GAIN: f32 = 0.14;

    let mut current = sentence.to_string();
    for _pass in 0..2 {
        let proposals = generate_filler_deletion_proposals(&current);
        if proposals.is_empty() {
            break;
        }
        let mut batch = Vec::with_capacity(1 + proposals.len());
        batch.push(current.clone());
        batch.extend(proposals);

        let scores = worker.score_mean_char_logprob_sync(
            left_context,
            &batch,
            Some(Duration::from_millis(45)),
        );
        let Some(Some(base_lp)) = scores.first().copied() else {
            break;
        };

        let mut best_idx = 0usize;
        let mut best_lp = base_lp;
        for (idx, score) in scores.iter().enumerate().skip(1) {
            if let Some(lp) = *score
                && lp >= base_lp + MIN_MEAN_LP_GAIN
                && lp > best_lp
            {
                best_lp = lp;
                best_idx = idx;
            }
        }
        if best_idx == 0 {
            break;
        }
        current = batch.swap_remove(best_idx);
    }
    current
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ChimeConfig;

    #[test]
    fn four_char_conversational_clauses_rejected_by_shannon_surprisal() {
        let mut lex = Lexicon::new();
        for (py, surf, lp) in [
            ("hao hao", "好好", -3.8),
            ("xiang xiang", "想想", -4.1),
            ("ni", "你", -2.5),
            ("jue de", "觉得", -3.4),
            ("ne", "呢", -3.1),
            ("bu yao", "不要", -3.2),
            ("yi ge", "一个", -2.6),
            ("ming", "明", -4.2),
            ("you wen ti", "有问题", -4.0),
            ("shou jin ti", "瘦金体", -8.5),
            ("zi ku", "字库", -6.4),
            ("liang hua", "量化", -6.8),
            ("gan zhi", "感知", -5.9),
            ("xun lian", "训练", -5.2),
        ] {
            assert!(lex.insert_pinyin_word(surf, py, lp, false));
        }

        // Everyday compositional 4-char conversational clauses MUST be rejected.
        assert!(!is_high_information_entity(&lex, "好好想想"));
        assert!(!is_high_information_entity(&lex, "你觉得呢"));
        assert!(!is_high_information_entity(&lex, "不要一个"));
        assert!(!is_high_information_entity(&lex, "明有问题"));
        // Genuine high-surprisal multi-character domain entities MUST be preserved.
        assert!(is_high_information_entity(&lex, "瘦金体字库"));
        assert!(is_high_information_entity(&lex, "量化感知训练"));
    }

    #[test]
    fn extract_surrounding_entities_keeps_short_tech_tokens_and_drops_prose() {
        let mut lex = Lexicon::new();
        for (word, lp, is_tech) in [
            ("the", -2.1, false),
            ("and", -2.3, false),
            ("for", -2.8, false),
            ("test", -5.2, false),
            ("lib", -7.5, true),
            ("git", -7.2, true),
            ("sql", -7.8, true),
            ("debug", -7.0, true),
        ] {
            lex.insert_english_term(word, lp, is_tech);
        }
        let terms = extract_surrounding_entities(
            &lex,
            "run cargo test --workspace --lib and cargo clippy --all-targets for git sql debug",
            12,
        );
        for expected in [
            "cargo",
            "workspace",
            "lib",
            "clippy",
            "all-targets",
            "git",
            "sql",
            "debug",
        ] {
            assert!(
                terms.iter().any(|t| t == expected),
                "expected technical token `{expected}` in {terms:?}"
            );
        }
        for prose in ["the", "and", "for", "test"] {
            assert!(
                !terms.iter().any(|t| t == prose),
                "unexpected prose word `{prose}` in {terms:?}"
            );
        }
    }

    #[test]
    fn passive_live_entities_are_app_scoped_for_pass1_but_cross_app_for_rag() {
        let mut engine = ChimeEngine::new(ChimeConfig::default());
        let chrome_sid = engine.create_session("com.google.Chrome");
        let ghostty_sid = engine.create_session("com.mitchellh.ghostty");

        engine.sync_surrounding_context(chrome_sid, "讨论了一下 OpenLibrary 和 ClaudeHaiku");
        let _ = engine.promote_live_entity("SlimBadge");

        let ghostty_prompt = engine.voice_bias_prompt_with_context(ghostty_sid, "", 1_700_000_000);
        let mut prompt_lines = ghostty_prompt.lines();
        let pass1_line = prompt_lines.next().unwrap_or("");
        let mem_line = prompt_lines
            .find(|l| l.starts_with("memory:"))
            .unwrap_or("");

        // Explicit cross-app correction (`SlimBadge`) stays in Line 1, whereas passive Chrome
        // screen entities (`OpenLibrary`, `ClaudeHaiku`) MUST NOT leak into Ghostty's Pass 1
        // pre-speech prompt while remaining available in Line 2 (`memory:`) Phonetic RAG.
        assert!(pass1_line.contains("SlimBadge"), "pass1={pass1_line}");
        assert!(!pass1_line.contains("OpenLibrary"), "pass1={pass1_line}");
        assert!(!pass1_line.contains("ClaudeHaiku"), "pass1={pass1_line}");
        assert!(mem_line.contains("OpenLibrary"), "mem={mem_line}");
        assert!(mem_line.contains("ClaudeHaiku"), "mem={mem_line}");
    }
}
