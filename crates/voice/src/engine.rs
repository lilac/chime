//! Backend-generic Qwen3-ASR engine: prompts, retry / recovery policy, `LocalAgreement-2` stable
//! prefix, Pass-2 `deliver` prompt assembly and model-version provenance.
//!
//! This is `Qwen3AsrEngine::{load_from_dir, warmup, transcribe, deliver_text*,
//! transcribe_streaming*}` of the former `model.rs`, moved **verbatim** except that every
//! tensor-touching call is now a call on the backend's [`AsrDevice`]. The policy (when to purge
//! the stable prefix, when to retry with an empty system prompt, the 1.0 s lock-in rule, the
//! suspicious-output heuristics) therefore exists exactly once and is unit-tested against a
//! scripted mock device (see `tests` below) instead of requiring a model.

use std::{fmt, fs, path::Path};

use crate::{
    VoiceError,
    backend::{AsrDevice, AudioCache, AudioCacheOf, DecodeOut, VoiceBackend},
    mel::has_speech_energy,
    model_config::{PreviewCancel, VoiceModelConfig},
    spec_decode::{is_suspicious_asr_output, longest_common_prefix},
    tokenizer::{ASR_TEXT_TAG, Qwen3Tokenizer, parse_asr_output},
};

/// Cross-preview incremental streaming cache for a single active utterance.
///
/// Reuses:
/// 1. Finalized 8.0-second `AuT` audio encoder windows (device side, [`AudioCache`]) so long
///    dictations never re-encode completed acoustic blocks.
/// 2. `LocalAgreement-2` stable decoded prefix token IDs so subsequent streaming previews and final
///    flush prefill agreed tokens in one parallel pass instead of re-decoding them serially.
pub struct AsrStreamCache<B: VoiceBackend> {
    audio: AudioCacheOf<B>,
    last_system_prompt: String,
    prev_out_ids: Vec<i32>,
    stable_prefix_ids: Vec<i32>,
}

impl<B: VoiceBackend> Default for AsrStreamCache<B> {
    fn default() -> Self {
        Self {
            audio: AudioCacheOf::<B>::default(),
            last_system_prompt: String::new(),
            prev_out_ids: Vec::new(),
            stable_prefix_ids: Vec::new(),
        }
    }
}

impl<B: VoiceBackend> fmt::Debug for AsrStreamCache<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrStreamCache")
            .field("audio", &self.audio)
            .field("last_system_prompt", &self.last_system_prompt)
            .field("prev_out_ids", &self.prev_out_ids.len())
            .field("stable_prefix_ids", &self.stable_prefix_ids.len())
            .finish()
    }
}

impl<B: VoiceBackend> AsrStreamCache<B> {
    /// Resets all cached acoustic features and agreed decoder prefix tokens (e.g. after rolling
    /// the active 16-second PCM window).
    pub fn reset(&mut self) {
        self.audio.reset();
        self.last_system_prompt.clear();
        self.prev_out_ids.clear();
        self.stable_prefix_ids.clear();
    }

    /// Invalidates cached acoustic windows and forced prefix tokens when the PCM timeline changes
    /// (e.g. extreme dead-silence compression), while retaining `prev_out_ids` as a zero-loss
    /// speculative verification draft for final flush.
    pub fn reset_audio_keep_draft(&mut self) {
        self.audio.reset();
        self.stable_prefix_ids.clear();
    }
}

/// Complete on-device `Qwen3-ASR` engine: shared policy around a backend [`AsrDevice`].
pub struct AsrEngine<B: VoiceBackend> {
    cfg: VoiceModelConfig,
    tokenizer: Qwen3Tokenizer,
    dev: B::Asr,
    has_eagle: bool,
    active_lora_count: usize,
    model_version: String,
}

impl<B: VoiceBackend> fmt::Debug for AsrEngine<B> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AsrEngine")
            .field("backend", &B::KIND)
            .field("model_version", &self.model_version)
            .field("dev", &self.dev)
            .finish_non_exhaustive()
    }
}

impl<B: VoiceBackend> AsrEngine<B> {
    /// Loads a quantized Chime `Qwen3-ASR-0.6B` voice pack directory onto the backend device.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if required files are missing, corrupted, or fail to load.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        B::configure(dir);

        let cfg_path = dir.join("voice_config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let cfg: VoiceModelConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| VoiceError::Parse(format!("invalid voice_config.json: {e}")))?;

        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "missing {}",
                st_path.display()
            )));
        }
        // The tokenizer and the device do not depend on each other: the tokenizer (15 to 27 ms
        // built alone) is built on a thread of its own while the backend loads the weights, which a
        // backend that reads them eagerly takes as long over. An error of the tokenizer is the one
        // that is reported when both fail, as when it was built first.
        let (tokenizer, loaded) = std::thread::scope(|scope| {
            let tokenizer = scope.spawn(|| Qwen3Tokenizer::from_dir(dir));
            let loaded = B::Asr::load(dir, &cfg);
            (tokenizer.join(), loaded)
        });
        let tokenizer = match tokenizer {
            Ok(tokenizer) => tokenizer?,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        let (dev, info) = loaded?;
        let model_version = crate::model_config::resolve_model_version(dir, &info.lora_names);
        Ok(Self {
            cfg,
            tokenizer,
            dev,
            has_eagle: info.has_eagle,
            active_lora_count: info.lora_names.len(),
            model_version,
        })
    }

    /// Assembles an engine from an already-loaded device (tests, mock devices).
    #[must_use]
    pub fn from_parts(cfg: VoiceModelConfig, tokenizer: Qwen3Tokenizer, dev: B::Asr) -> Self {
        Self {
            cfg,
            tokenizer,
            dev,
            has_eagle: false,
            active_lora_count: 0,
            model_version: "from_parts".to_string(),
        }
    }

    /// The backend device (conformance tests, provenance).
    #[must_use]
    pub const fn device(&self) -> &B::Asr {
        &self.dev
    }

    /// Returns `true` when an optional 1L/2L `EAGLE-3` speculative draft head is mounted.
    #[must_use]
    pub const fn has_eagle_drafter(&self) -> bool {
        self.has_eagle
    }

    /// Returns the loaded voice pack version stamp (e.g. `wave9-a8e8d4@fb1977f5`, plus any active
    /// external `LoRA` adapters) for flight-recorder provenance logging.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Returns the number of external pluggable `LoRA` adapters currently attached on top of the
    /// immutable quantized base pack.
    #[must_use]
    pub const fn active_lora_count(&self) -> usize {
        self.active_lora_count
    }

    /// Returns `true` when this voice pack natively supports end-to-end `mode: written`
    /// spoken-to-written prose conditioning via `system_prompt`.
    #[must_use]
    pub const fn supports_written_style(&self) -> bool {
        self.cfg.supports_written_style
    }

    /// Returns `true` when this voice pack natively supports two-pass `mode: deliver` pure-text
    /// global delivery (`[APPEND]`/`[REWRITE]`/`[NOOP]`) on the resident 28-layer Qwen3 decoder.
    #[must_use]
    pub const fn supports_deliver_mode(&self) -> bool {
        self.cfg.supports_deliver_mode
    }

    /// Runs a tiny 1-token forward pass to pre-compile device pipelines right after loading
    /// while the user is speaking their first syllable, eliminating first-utterance cold jitter.
    pub fn warmup(&self) {
        let silence = vec![0.0_f32; 3200]; // 0.2s
        if let Ok((mel, _)) = self.dev.mel_with_max(&silence)
            && let Ok(feats) = self.dev.encode_audio(&mel)
        {
            let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts("");
            let _ = self.decode_greedy(&prefix_ids, &feats, &suffix_ids, 2);
        }
        if self.supports_deliver_mode() {
            // Pre-compile the fixed `L = 8` (`qmv` warp-aligned) Prompt-Lookup Speculative
            // Verification kernel so the very first Pass 2 `deliver_text` and Pass 1 final
            // flush have zero JIT stall.
            let _ = self.deliver_text("mode: deliver", "测试一下语音输入速度。", 20);
        }
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &<B::Asr as AsrDevice>::AudioFeats,
        suffix_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let out = self.dev.decode_greedy(
            prefix_ids,
            audio_feats,
            suffix_ids,
            &[],
            &[],
            max_tokens,
            None,
        )?;
        Ok((out.ids, out.hit_loop))
    }

    /// Transcribes `16 kHz` mono `f32` PCM into UTF-8 text (with native punctuation and ITN).
    ///
    /// Optional `system_prompt` injects personal entities / domain terms / recent context for
    /// biasing without altering model weights.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if inference fails.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(String::new());
        }
        let (mel, _) = self.dev.mel_with_max(pcm_16k)?;
        let audio_feats = self.dev.encode_audio(&mel)?;
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);
        let (mut out_ids, mut hit_loop) =
            self.decode_greedy(&prefix_ids, &audio_feats, &suffix_ids, max_tokens)?;
        if !system_prompt.is_empty()
            && is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
        {
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (retry_ids, retry_loop) =
                self.decode_greedy(&empty_prefix, &audio_feats, &empty_suffix, max_tokens)?;
            out_ids = retry_ids;
            hit_loop = retry_loop;
        }
        let _ = hit_loop;
        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(text)
    }

    /// Runs Pass 2 (`mode: deliver`) pure text-to-text global delivery directly on the resident
    /// 28-layer Qwen3 decoder (skipping `audio_tower`, zero extra memory).
    ///
    /// Uses zero-weight *Prompt-Lookup Speculative Decoding* over the tokenized `(prev, draft)`
    /// source span: every forward pass verifies up to `K = 6` contiguous copied draft tokens in
    /// one memory-bandwidth read with O(1) `KvCache` rewind, yielding 100% bit-exact greedy
    /// equivalence at `2x-3.5x` lower latency.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if inference fails.
    pub fn deliver_text(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, true)
    }

    /// Standard autoregressive greedy Pass 2 delivery (reference baseline for bit-exactness and
    /// speedup verification against [`Self::deliver_text`]).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if inference fails.
    pub fn deliver_text_greedy(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, false)
    }

    fn deliver_text_inner(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
        speculative: bool,
    ) -> Result<String, VoiceError> {
        if user_text.trim().is_empty() {
            return Ok(String::new());
        }
        let prompt_ids = self
            .tokenizer
            .build_chat_prompt_ids(system_prompt, user_text);
        let DecodeOut { ids: out_ids, .. } = if speculative {
            let draft_ids = self.tokenizer.encode_plain(user_text);
            let prev_ids = system_prompt
                .lines()
                .find_map(|ln| ln.strip_prefix("prev:"))
                .map_or_default(|p| self.tokenizer.encode_plain(p.trim()));
            let append_tag = self.tokenizer.encode_plain("[APPEND]");
            let rewrite_tag = self.tokenizer.encode_plain("[REWRITE]");
            self.dev.deliver_speculative(
                &prompt_ids,
                &prev_ids,
                &draft_ids,
                append_tag,
                rewrite_tag,
                max_tokens,
            )?
        } else {
            self.dev.deliver_greedy(&prompt_ids, max_tokens)?
        };
        Ok(self.tokenizer.decode_raw(&out_ids).trim().to_string())
    }

    /// Incremental streaming transcription backed by [`AsrStreamCache`]:
    /// - Reuses cached 8.0-second completed `AuT` audio windows when peak loudness is stable.
    /// - Prefills `LocalAgreement-2` stable prefix tokens in ONE parallel pass instead of
    ///   re-decoding them serially, reducing long-utterance preview and final-flush latency by
    ///   `3x-5x` while preserving full context on the trailing window.
    /// - Automatically detects multi-token repetition loops or implausible token/sec prompt-echo
    ///   hallucinations, purging any poisoned `stable_prefix_ids` and retrying cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if inference fails.
    pub fn transcribe_streaming(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut AsrStreamCache<B>,
        is_final: bool,
    ) -> Result<String, VoiceError> {
        Ok(self
            .transcribe_streaming_cancellable(
                pcm_16k,
                system_prompt,
                max_tokens,
                cache,
                is_final,
                None,
            )?
            .unwrap_or_default())
    }

    /// Cancellable variant of [`Self::transcribe_streaming`]: returns `Ok(None)` immediately when
    /// `cancel` fires (e.g. key-up `HostMsg::Flush` arriving mid-preview), leaving `cache`
    /// uncorrupted so finalization starts with zero stale-preview wait.
    ///
    /// On `is_final == true`, also runs mathematically bit-exact speculative prefix verification
    /// over `cache.prev_out_ids[forced_len..]` in parallel batches (`L = 16` / `L = 32`),
    /// eliminating serial re-decoding of the trailing preview window with zero accuracy loss.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if inference fails.
    #[allow(clippy::too_many_lines)]
    pub fn transcribe_streaming_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut AsrStreamCache<B>,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(Some(String::new()));
        }
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        if cache.last_system_prompt != system_prompt {
            cache.reset();
            system_prompt.clone_into(&mut cache.last_system_prompt);
        }

        let (mel, mel_max) = self.dev.mel_with_max(pcm_16k)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let audio_feats = self
            .dev
            .encode_audio_cached(&mel, mel_max, &mut cache.audio)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);

        // On live preview (`is_final == false`), LocalAgreement-2 `stable_prefix_ids` accelerates
        // responsiveness. On final flush (`is_final == true`), NEVER teacher-force unverified
        // mid-speech preview tokens (`forced_len = 0`) — instead pass the entire `prev_out_ids`
        // through lossless parallel `PreviewVerifyDrafter` (`verify_draft`). This runs in the same
        // single parallel verification pass on the happy path (~60 ms) while mathematically
        // guaranteeing 100% bit-exactness with cold full-audio decoding whenever a mid-speech
        // pause hallucinated or misheard a boundary syllable (#470, #473).
        let forced_len = if is_final {
            0
        } else {
            cache.stable_prefix_ids.len()
        };
        let had_forced_prefix = forced_len > 0;
        let forced_prefix = &cache.stable_prefix_ids[..forced_len];
        let decode_budget = max_tokens.saturating_sub(forced_prefix.len()).max(24);
        // On final flush, speculatively verify the entire latest streaming preview in parallel
        // batches instead of blindly forcing `stable_prefix_ids` — guaranteed 100% bit-exact
        // with full-audio cold greedy decoding.
        let verify_draft: &[i32] = if is_final && !cache.prev_out_ids.is_empty() {
            &cache.prev_out_ids
        } else {
            &[]
        };

        let DecodeOut {
            ids: mut out_ids,
            mut hit_loop,
            cancelled,
        } = self.dev.decode_greedy(
            &prefix_ids,
            &audio_feats,
            &suffix_ids,
            forced_prefix,
            verify_draft,
            decode_budget,
            cancel,
        )?;
        if cancelled {
            return Ok(None);
        }
        let mut suspicious =
            is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());

        // Recovery 1: if a repetition loop or abnormal token/sec hallucination occurs with a
        // cached prefix, purge `stable_prefix_ids` and re-decode cleanly from scratch.
        if suspicious && had_forced_prefix {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let r = self.dev.decode_greedy(
                &prefix_ids,
                &audio_feats,
                &suffix_ids,
                &[],
                &[],
                max_tokens,
                cancel,
            )?;
            if r.cancelled {
                return Ok(None);
            }
            out_ids = r.ids;
            hit_loop = r.hit_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        // Recovery 2: if prompt-echo / loop still persists (e.g. quiet onset with bias prompt),
        // retry with an empty system prompt so the decoder attends purely to acoustics.
        if suspicious && !system_prompt.is_empty() {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let r = self.dev.decode_greedy(
                &empty_prefix,
                &audio_feats,
                &empty_suffix,
                &[],
                &[],
                max_tokens,
                cancel,
            )?;
            if r.cancelled {
                return Ok(None);
            }
            out_ids = r.ids;
            hit_loop = r.hit_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        // Never freeze `LocalAgreement-2` prefix tokens during the first 1.0 s of audio onset or
        // whenever output is flagged as suspicious/looping.
        if !is_final {
            if suspicious {
                cache.stable_prefix_ids.clear();
                cache.prev_out_ids.clear();
            } else {
                const MIN_STABLE_LOCK_SAMPLES: usize = 16_000;
                if pcm_16k.len() >= MIN_STABLE_LOCK_SAMPLES {
                    let lcp = longest_common_prefix(&cache.prev_out_ids, &out_ids);
                    if let Some(tag_pos) = out_ids[..lcp].iter().position(|&id| id == asr_tag_id) {
                        const TAIL_SAFETY_MARGIN: usize = 6;
                        let candidate_stable = lcp.saturating_sub(TAIL_SAFETY_MARGIN);
                        if candidate_stable > cache.stable_prefix_ids.len()
                            && candidate_stable > tag_pos + 1
                        {
                            cache.stable_prefix_ids = out_ids[..candidate_stable].to_vec();
                        }
                    }
                }
                cache.prev_out_ids.clone_from(&out_ids);
            }
        }

        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(Some(text))
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::AtomicU64;

    use super::*;
    use crate::testing::{Call, MockBackend, MockDevice};

    const TAG: i32 = 151_704;

    const CFG_JSON: &str = r#"{"format":"t","quantization":{"mode":"affine","group_size":64,"audio_bits":4,
            "embed_bits":8,"decoder_bits":4},"eos_token_ids":[151645,151643],
            "audio":{"num_mel_bins":128,"d_model":896,"downsample_hidden_size":480,
            "encoder_attention_heads":14,"encoder_ffn_dim":3584,"encoder_layers":18,
            "max_source_positions":1500,"n_window":50,"n_window_infer":800,"output_dim":1024},
            "text":{"vocab_size":151936,"hidden_size":1024,"intermediate_size":3072,
            "num_hidden_layers":28,"num_attention_heads":16,"num_key_value_heads":8,
            "head_dim":128,"rms_norm_eps":1e-6,"rope_theta":1000000.0}}"#;

    fn cfg() -> VoiceModelConfig {
        serde_json::from_str(CFG_JSON).unwrap_or_else(|_| std::process::abort())
    }

    /// Writes the files of a byte-level tokenizer over a 256-symbol vocabulary with no merges
    /// (id == byte value).
    fn write_tokenizer_files(dir: &Path) {
        let enc = chime_nn::build_gpt2_byte_encoder();
        let vocab: std::collections::HashMap<String, u32> = enc
            .iter()
            .enumerate()
            .map(|(i, c)| (c.to_string(), u32::try_from(i).unwrap_or(0)))
            .collect();
        std::fs::write(
            dir.join("vocab.json"),
            serde_json::to_vec(&vocab).unwrap_or_default(),
        )
        .unwrap_or_else(|_| std::process::abort());
        std::fs::write(dir.join("merges.txt"), "#version: 0.2\n")
            .unwrap_or_else(|_| std::process::abort());
    }

    /// Byte-level tokenizer over a 256-symbol vocabulary with no merges (id == byte value).
    fn tokenizer() -> Qwen3Tokenizer {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        write_tokenizer_files(dir.path());
        Qwen3Tokenizer::from_dir(dir.path()).unwrap_or_else(|_| std::process::abort())
    }

    /// The directory of a pack that `load_from_dir` gets as far as the tokenizer and the device
    /// with: a valid `voice_config.json` and a `model.safetensors` that the mock device never
    /// reads, and the tokenizer files only when asked for.
    fn pack_dir(with_tokenizer: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        std::fs::write(dir.path().join("voice_config.json"), CFG_JSON)
            .unwrap_or_else(|_| std::process::abort());
        std::fs::write(dir.path().join("model.safetensors"), b"")
            .unwrap_or_else(|_| std::process::abort());
        if with_tokenizer {
            write_tokenizer_files(dir.path());
        }
        dir
    }

    /// The tokenizer and the device are built side by side, and when both fail the error of the
    /// tokenizer is the one that comes back, as when the tokenizer was built first.
    #[test]
    fn load_reports_the_error_of_the_tokenizer_when_the_tokenizer_and_the_device_both_fail() {
        let dir = pack_dir(false);
        let err = AsrEngine::<MockBackend>::load_from_dir(dir.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(
            matches!(&err, VoiceError::InvalidPack(m) if m.contains("vocab.json")),
            "{err:?}"
        );
    }

    /// With a tokenizer that loads, the error of the device is the one that comes back.
    #[test]
    fn load_reports_the_error_of_the_device_when_only_the_device_fails() {
        let dir = pack_dir(true);
        let err = AsrEngine::<MockBackend>::load_from_dir(dir.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(
            matches!(&err, VoiceError::InvalidPack(m) if m == "mock device cannot load"),
            "{err:?}"
        );
    }

    fn tone(secs: f32) -> Vec<f32> {
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let n = (16_000.0 * secs) as usize;
        #[allow(clippy::cast_precision_loss)]
        (0..n).map(|i| 0.2 * (i as f32 * 0.1).sin()).collect()
    }

    fn ids(s: &str) -> Vec<i32> {
        let mut v = vec![TAG];
        v.extend(s.bytes().map(i32::from));
        v
    }

    fn engine() -> AsrEngine<MockBackend> {
        AsrEngine::from_parts(cfg(), tokenizer(), MockDevice::default())
    }

    fn decodes(eng: &AsrEngine<MockBackend>) -> Vec<(usize, Vec<i32>, Vec<i32>)> {
        eng.device()
            .calls
            .borrow()
            .iter()
            .filter_map(|c| match c {
                Call::Decode {
                    prefix,
                    forced,
                    verify,
                } => Some((prefix.len(), forced.clone(), verify.clone())),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn local_agreement_locks_prefix_then_loop_purges_and_redecodes_cleanly() {
        let eng = engine();
        let pcm = tone(2.0);
        let mut cache = AsrStreamCache::<MockBackend>::default();
        let hello = ids("hello world");
        eng.device().push(hello.clone(), false); // preview 1
        eng.device().push(hello.clone(), false); // preview 2 -> LCP = full -> lock-in
        // preview 3 hallucinates a repetition loop on top of the locked prefix ...
        eng.device().push(ids("hello xxxxxxxxxxxx"), true);
        // ... so the policy must purge and re-decode from scratch (Recovery 1).
        eng.device().push(ids("ok"), false);

        let t1 = eng.transcribe_streaming(&pcm, "", 256, &mut cache, false);
        assert!(t1.is_ok());
        let t2 = eng.transcribe_streaming(&pcm, "", 256, &mut cache, false);
        assert!(t2.is_ok());
        let t3 = eng.transcribe_streaming(&pcm, "", 256, &mut cache, false);
        assert_eq!(t3.unwrap_or_default(), "ok");

        let d = decodes(&eng);
        assert_eq!(
            d.len(),
            4,
            "3 previews + exactly one recovery re-decode: {d:?}"
        );
        assert!(
            d[0].1.is_empty() && d[1].1.is_empty(),
            "no forced prefix before agreement"
        );
        assert_eq!(
            d[2].1,
            hello[..hello.len() - 6],
            "preview 3 teacher-forces the agreed prefix"
        );
        assert!(
            d[3].1.is_empty() && d[3].2.is_empty(),
            "Recovery 1 decodes cold: {d:?}"
        );
    }

    #[test]
    fn suspicious_output_with_bias_prompt_retries_with_empty_system_prompt() {
        let eng = engine();
        let pcm = tone(1.0);
        let mut cache = AsrStreamCache::<MockBackend>::default();
        eng.device().push(ids("yyyyyyyyyyyy"), true); // prompt-echo loop under the bias prompt
        eng.device().push(ids("clean"), false);
        let out = eng.transcribe_streaming(&pcm, "bias: foo", 256, &mut cache, true);
        assert_eq!(out.unwrap_or_default(), "clean");
        let d = decodes(&eng);
        assert_eq!(d.len(), 2);
        assert_ne!(
            d[0].0, d[1].0,
            "retry must use the shorter empty-system-prompt prefix"
        );
    }

    #[test]
    fn final_flush_never_teacher_forces_and_verifies_previous_preview() {
        let eng = engine();
        let pcm = tone(2.0);
        let mut cache = AsrStreamCache::<MockBackend>::default();
        let hello = ids("hello world");
        eng.device().push(hello.clone(), false);
        eng.device().push(hello.clone(), false);
        eng.device().push(hello.clone(), false);
        for _ in 0..2 {
            let _ = eng.transcribe_streaming(&pcm, "", 256, &mut cache, false);
        }
        let _ = eng.transcribe_streaming(&pcm, "", 256, &mut cache, true);
        let last = decodes(&eng).pop().unwrap_or_default();
        assert!(
            last.1.is_empty(),
            "final flush must not teacher-force stable_prefix_ids"
        );
        assert_eq!(
            last.2, hello,
            "final flush verifies the whole previous preview losslessly"
        );
    }

    #[test]
    fn cancelled_preview_touches_no_device_state() {
        let eng = engine();
        let generation = AtomicU64::new(1);
        let cancel = PreviewCancel::new(&generation, 0); // already stale
        let mut cache = AsrStreamCache::<MockBackend>::default();
        let out = eng.transcribe_streaming_cancellable(
            &tone(1.0),
            "",
            256,
            &mut cache,
            false,
            Some(cancel),
        );
        assert!(matches!(out, Ok(None)));
        assert!(eng.device().calls.borrow().is_empty());
    }
}
