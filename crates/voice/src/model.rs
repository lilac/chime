//! Pure-Rust Apple Silicon Metal 3.1 GPU inference for `Qwen3-ASR-0.6B` (zero MLX).
//!
//! Supports arbitrary per-component affine quantization (`3`/`4`/`6`/`8`-bit, `group_size=64`)
//! matching the packs produced by `tools/quantize_qwen3_asr.py`.

use std::{
    fs,
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use chime_metal::{MetalAsrAudioCache, MetalQwen3Asr};
use serde::{Deserialize, Serialize};

use crate::{
    VoiceError,
    hotword_trie::{HotwordBiasTrie, HotwordTrieConfig},
    mel::{WhisperMelExtractor, has_speech_energy, normalize_low_gain_speech_pcm},
    tokenizer::{ASR_TEXT_TAG, Qwen3Tokenizer, parse_asr_output},
};

/// Per-utterance Pass-1 acoustic decoding confidence summary computed from exact chosen-token
/// log-probabilities (`max(logits) - logsumexp(logits)`) over content tokens after `<asr_text>`
/// (`clade:RFC-64` M3.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptConfidence {
    /// Chosen-token log-probabilities (`<= 0.0`, closer to `0.0` = higher confidence) for every
    /// content token after `<asr_text>`.
    pub token_logprobs: Vec<f32>,
    /// Arithmetic mean of `token_logprobs` (`0.0` if empty).
    pub mean_logprob: f32,
    /// Minimum (worst-token) log-probability (`0.0` if empty).
    pub min_logprob: f32,
    /// Number of content tokens measured.
    pub token_count: usize,
}

impl TranscriptConfidence {
    /// Builds summary statistics from a vector of content-token log-probabilities.
    #[must_use]
    pub fn from_logprobs(token_logprobs: Vec<f32>) -> Self {
        let token_count = token_logprobs.len();
        if token_count == 0 {
            return Self::default();
        }
        let mut sum = 0.0_f64;
        let mut min_lp = f32::INFINITY;
        for &lp in &token_logprobs {
            sum += f64::from(lp);
            if lp < min_lp {
                min_lp = lp;
            }
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let mean_logprob = (sum / (token_count as f64)) as f32;
        Self {
            token_logprobs,
            mean_logprob,
            min_logprob: if min_lp.is_finite() { min_lp } else { 0.0 },
            token_count,
        }
    }
}

/// Lock-free generation-token cancellation handle allowing `HostMsg::Flush` / `Cancel` from the
/// stdin reader thread to immediately abort an in-flight non-final streaming preview decode
/// without blocking key-up finalization.
#[derive(Debug, Clone, Copy)]
pub struct PreviewCancel<'a> {
    generation: &'a AtomicU64,
    expected: u64,
}

impl<'a> PreviewCancel<'a> {
    /// Captures the current control generation; any subsequent increment marks this preview stale.
    #[must_use]
    pub const fn new(generation: &'a AtomicU64, expected: u64) -> Self {
        Self {
            generation,
            expected,
        }
    }

    /// Returns `true` once a newer control frame (`Flush`, `Cancel`, `Shutdown`, or `Eof`) arrived.
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.generation.load(Ordering::Acquire) != self.expected
    }
}

/// Quantization specification stored in `voice_config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceQuantConfig {
    /// Quantization mode (`"affine"`).
    pub mode: String,
    /// Group size for MLX affine quantization (default `64`).
    pub group_size: i32,
    /// Bit-width for `audio_tower` linear weights (`4`, `8`, or `16`).
    pub audio_bits: i32,
    /// Bit-width for tied `embed_tokens` / `lm_head` (`4`, `8`, or `16`).
    pub embed_bits: i32,
    /// Bit-width for Qwen3 decoder linear weights (`4`, `8`, or `16`).
    pub decoder_bits: i32,
}

/// `AuT` audio encoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioTowerConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Transformer hidden dim (`896`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention heads (`14`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate size (`3584`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder layers (`18`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Base chunk half-window (`50`, giving `chunk_size = 100` frames = 1 s).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = 8 s).
    pub n_window_infer: usize,
    /// Output projection dimension matching text decoder hidden size (`1024`).
    pub output_dim: usize,
}

/// Qwen3 text decoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDecoderConfig {
    /// Vocabulary size (`151936`).
    pub vocab_size: usize,
    /// Hidden dimension (`1024`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072`).
    pub intermediate_size: usize,
    /// Number of transformer decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Key/value attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceModelConfig {
    /// Pack format identifier (`"chime-qwen3-asr-mlx-v1"`).
    pub format: String,
    /// Whether this voice pack was trained with native `mode: written` end-to-end spoken->written
    /// conditioning (Wave 2+). Defaults to `false` for legacy packs.
    #[serde(default)]
    pub supports_written_style: bool,
    /// Whether this voice pack was trained with two-pass `mode: deliver` pure-text global
    /// written polish & MECE 3-action (`[APPEND]`/`[REWRITE]`/`[NOOP]`) delivery (Wave 5+).
    #[serde(default)]
    pub supports_deliver_mode: bool,
    /// Quantization config.
    pub quantization: VoiceQuantConfig,
    /// Stop token IDs (`[151645, 151643]`).
    pub eos_token_ids: Vec<i32>,
    /// Audio encoder config.
    pub audio: AudioTowerConfig,
    /// Text decoder config.
    pub text: TextDecoderConfig,
}

/// Reads the human-readable voice model version stamp (`manifest.json`'s `model_version` or
/// `pack_id@sha8`) and appends any attached external `LoRA` adapter names.
fn resolve_model_version(dir: &Path, lora_names: &[String]) -> String {
    let manifest_path = dir.join("manifest.json");
    let mut base = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map_or_else(
            || {
                dir.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            },
            |v| {
                if let Some(mv) = v.get("model_version").and_then(|x| x.as_str())
                    && !mv.trim().is_empty()
                {
                    return mv.trim().to_string();
                }
                let pid = v
                    .get("pack_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("qwen3-asr");
                let sha8 = v
                    .get("files")
                    .and_then(|x| x.as_array())
                    .and_then(|arr| {
                        arr.iter().find(|item| {
                            item.get("name").and_then(|n| n.as_str()) == Some("model.safetensors")
                        })
                    })
                    .and_then(|item| item.get("sha256").and_then(|s| s.as_str()))
                    .map_or("unknown", |s| &s[..s.len().min(8)]);
                format!("{pid}@{sha8}")
            },
        );
    if !lora_names.is_empty() {
        base.push_str("+lora:");
        base.push_str(&lora_names.join(","));
    }
    base
}

/// Cross-preview incremental streaming cache for a single active utterance.
///
/// Reuses:
/// 1. Finalized 8.0-second `AuT` audio encoder windows (`[n_full * 104, 1024]`) so long dictations
///    never re-encode completed acoustic blocks (auto-invalidated if utterance peak loudness shifts
///    by more than `0.25` log10 units).
/// 2. `LocalAgreement-2` stable decoded prefix token IDs so subsequent streaming previews and final
///    flush prefill agreed tokens in one parallel Metal pass instead of re-decoding them serially
///    one token at a time.
#[derive(Debug, Default)]
pub struct StreamCache {
    metal_audio_cache: MetalAsrAudioCache,
    last_system_prompt: String,
    prev_out_ids: Vec<i32>,
    stable_prefix_ids: Vec<i32>,
    last_confidence: Option<TranscriptConfidence>,
}

impl StreamCache {
    /// Returns the most recent final-pass Pass-1 token-level confidence summary (`clade:RFC-64`
    /// M3.1).
    #[must_use]
    pub const fn last_confidence(&self) -> Option<&TranscriptConfidence> {
        self.last_confidence.as_ref()
    }

    /// Resets all cached acoustic features and agreed decoder prefix tokens (e.g. after rolling
    /// the active 16-second PCM window).
    pub fn reset(&mut self) {
        self.metal_audio_cache.reset();
        self.last_system_prompt.clear();
        self.prev_out_ids.clear();
        self.stable_prefix_ids.clear();
        self.last_confidence = None;
    }

    /// Invalidates cached acoustic windows and forced prefix tokens when the PCM timeline changes
    /// (e.g. extreme dead-silence compression), while retaining `prev_out_ids` as a zero-loss
    /// speculative verification draft for final flush.
    pub fn reset_audio_keep_draft(&mut self) {
        self.metal_audio_cache.reset();
        self.stable_prefix_ids.clear();
    }
}

/// Default max KV length for native Metal 3.1 `Qwen3-ASR` (`~16s` audio `208` tok + prompt +
/// decoded output, generous safety margin for up to `30s` rolling windows).
const METAL_ASR_MAX_KV_SLOTS: usize = 2048;

fn ids_to_u32(ids: &[i32]) -> Vec<u32> {
    ids.iter()
        .map(|&id| u32::try_from(id).unwrap_or(0))
        .collect()
}

/// Complete on-device Apple Silicon `Qwen3-ASR` engine (pure-Rust Mel + `AuT` Encoder + Qwen3
/// Decoder + Tokenizer), running natively on AOT Metal 3.1 (`clade:RFC-67`, zero MLX).
#[derive(Debug)]
pub struct Qwen3AsrEngine {
    cfg: VoiceModelConfig,
    mel: WhisperMelExtractor,
    tokenizer: Qwen3Tokenizer,
    metal: Box<Mutex<MetalQwen3Asr>>,
    active_lora_count: usize,
    model_version: String,
    /// `(language_id, zh_id, none_id, asr_tag_id)` whitelist for normalizing Pass 1 Token 1
    /// (`language <Lang>`). For Chime's Chinese+English IME, the only valid language tokens are
    /// `Chinese` (verified bit-exact on pure English + ZH/EN code-switching) and `None` (silence
    /// detection). Rewriting ANY other language token (`English`, `Arabic`, `Korean`, `Japanese`,
    /// `Russian`, etc.) to `Chinese` structurally eliminates cross-language hallucinations
    /// (`#1257`).
    asr_lang_whitelist: Option<(i32, i32, i32, i32)>,
}

impl Qwen3AsrEngine {
    /// Loads a quantized Chime `Qwen3-ASR` voice pack directory into Metal 3.1 GPU memory.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if required files are missing, corrupted, or fail to load on Metal.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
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

        let mel = WhisperMelExtractor::new()?;
        let tokenizer = Qwen3Tokenizer::from_dir(dir)?;
        let asr_tag_id = tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let asr_lang_whitelist = match (
            tokenizer.encode_plain("language").as_slice(),
            tokenizer.encode_plain(" Chinese").as_slice(),
            tokenizer.encode_plain(" None").as_slice(),
        ) {
            ([lang_id], [zh_id], [none_id]) => Some((*lang_id, *zh_id, *none_id, asr_tag_id)),
            _ => None,
        };

        let metal_asr = MetalQwen3Asr::load_from_dir(dir, METAL_ASR_MAX_KV_SLOTS)?;
        let lora_names = metal_asr.active_lora_names().to_vec();
        let active_lora_count = lora_names.len();
        let model_version = resolve_model_version(dir, &lora_names);
        Ok(Self {
            cfg,
            mel,
            tokenizer,
            metal: Box::new(Mutex::new(metal_asr)),
            active_lora_count,
            model_version,
            asr_lang_whitelist,
        })
    }

    /// Returns `true` (always running on the zero-MLX native Metal 3.1 runtime `chime-metal`).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        true
    }

    /// Releases transient GPU scratch buffers & KV pool between idle periods.
    pub fn trim_memory(&self) {
        if let Ok(mut guard) = self.metal.lock() {
            guard.trim_memory();
        }
    }

    /// Returns `false` (`EAGLE-3` legacy MLX drafter was retired in Stage 3C).
    #[must_use]
    pub const fn has_eagle_drafter(&self) -> bool {
        false
    }

    /// Returns the loaded voice pack version stamp (e.g. `wave9-a8e8d4@fb1977f5`, plus any active
    /// external `LoRA` adapters) for flight-recorder provenance logging.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Returns the number of external pluggable MLX `LoRA` adapters (`lora.safetensors` and
    /// `adapters/*.safetensors`) currently attached on top of the immutable quantized base pack.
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

    /// Runs a tiny 1-token forward pass to pre-compile Metal GPU pipelines right after loading
    /// while the user is speaking their first syllable, eliminating first-utterance cold jitter.
    pub fn warmup(&self) {
        let silence = vec![0.0_f32; 3200]; // 0.2s
        let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(&silence);
        if feat_len > 0
            && let Ok(mut guard) = self.metal.lock()
            && let Ok((feats, seq_len)) = guard.encode_audio_f32(&mel_f32, feat_len, mel_max, None)
        {
            let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts("");
            let p_u32 = ids_to_u32(&prefix_ids);
            let s_u32 = ids_to_u32(&suffix_ids);
            let _ =
                guard.prefill_prompt_and_audio(&p_u32, &feats, seq_len, &s_u32, &[], &[], false);
        }
        if self.supports_deliver_mode() {
            // Pre-compile the fixed `L = 8` (`qmv` warp-aligned) Prompt-Lookup Speculative
            // Verification Metal kernel so the very first Pass 2 `deliver_text` and Pass 1 final
            // flush have zero JIT stall.
            let _ = self.deliver_text("mode: deliver", "测试一下语音输入速度。", 20);
        }
    }

    /// Transcribes `16 kHz` mono `f32` PCM into UTF-8 text (with native punctuation and ITN).
    ///
    /// Optional `system_prompt` injects personal entities / domain terms / recent context for
    /// biasing without altering model weights.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(String::new());
        }
        let normalized_pcm = normalize_low_gain_speech_pcm(pcm_16k);
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);
        let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(&normalized_pcm);
        let mut guard = self
            .metal
            .lock()
            .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
        let (audio_feats, audio_len) = guard.encode_audio_f32(&mel_f32, feat_len, mel_max, None)?;
        let (mut out_ids, _lps, lp_hit, _) = self.decode_metal_with_prefix_inner(
            &mut guard,
            &prefix_ids,
            &audio_feats,
            audio_len,
            &suffix_ids,
            &[],
            &[],
            max_tokens,
            None,
            false,
            None,
        )?;
        let raw_check = self.tokenizer.decode_raw(&out_ids);
        let (_, text_check) = parse_asr_output(&raw_check);
        if !system_prompt.is_empty()
            && (is_suspicious_asr_output(&out_ids, lp_hit, asr_tag_id, pcm_16k.len())
                || is_pass1_prompt_echo(&text_check, system_prompt))
        {
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (retry_ids, _, _, _) = self.decode_metal_with_prefix_inner(
                &mut guard,
                &empty_prefix,
                &audio_feats,
                audio_len,
                &empty_suffix,
                &[],
                &[],
                max_tokens,
                None,
                false,
                None,
            )?;
            out_ids = retry_ids;
        }
        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(text)
    }

    /// Runs Pass 2 (`mode: deliver`) pure text-to-text global delivery directly on the resident
    /// 28-layer Qwen3 decoder (skipping `audio_tower`, zero extra memory).
    ///
    /// Uses zero-weight *Prompt-Lookup Speculative Decoding* over the tokenized `(prev, draft)`
    /// source span: every forward pass verifies up to `K = 6` contiguous copied draft tokens in
    /// one Metal memory-bandwidth read with O(1) `KvCache` rewind, yielding 100% bit-exact greedy
    /// equivalence at `2x-3.5x` lower latency.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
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
    /// Returns [`VoiceError::Mlx`] if inference fails.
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
        let mut guard = self
            .metal
            .lock()
            .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
        let p_u32 = ids_to_u32(&prompt_ids);
        let (out_ids, _hit_loop) = if speculative {
            let draft_ids = self.tokenizer.encode_plain(user_text);
            let prev_ids = system_prompt
                .lines()
                .find_map(|ln| ln.strip_prefix("prev:"))
                .map_or_default(|p| self.tokenizer.encode_plain(p.trim()));
            self.decode_metal_speculative_text(
                &mut guard, &p_u32, &prev_ids, &draft_ids, max_tokens,
            )?
        } else {
            self.decode_metal_greedy_text(&mut guard, &p_u32, max_tokens)?
        };
        Ok(self.tokenizer.decode_raw(&out_ids).trim().to_string())
    }

    /// Incremental streaming transcription backed by [`StreamCache`]:
    /// - Reuses cached 8.0-second completed `AuT` audio windows when peak loudness is stable.
    /// - Prefills `LocalAgreement-2` stable prefix tokens in ONE parallel Metal pass instead of
    ///   re-decoding them serially, reducing long-utterance preview and final-flush latency by
    ///   `3x-5x` while preserving full context on the trailing window.
    /// - Automatically detects multi-token repetition loops or implausible token/sec prompt-echo
    ///   hallucinations, purging any poisoned `stable_prefix_ids` and retrying cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe_streaming(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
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

    /// Returns the loaded `Qwen3Tokenizer` (used for preflight token-budget estimation and hotword
    /// prefix trie construction).
    #[must_use]
    pub const fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    /// Cancellable variant of [`Self::transcribe_streaming`]: returns `Ok(None)` immediately when
    /// `cancel` fires (e.g. key-up `HostMsg::Flush` arriving mid-preview), leaving `cache`
    /// uncorrupted so finalization starts with zero stale-preview wait.
    ///
    /// On `is_final == true`, also runs mathematically bit-exact speculative prefix verification
    /// over `cache.prev_out_ids[forced_len..]` in parallel Metal batches (`L = 16` / `L = 32`),
    /// eliminating serial re-decoding of the trailing preview window with zero accuracy loss.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe_streaming_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        self.transcribe_streaming_with_hotwords(
            pcm_16k,
            system_prompt,
            &[],
            max_tokens,
            cache,
            is_final,
            cancel,
        )
    }

    /// Final-pass hotword-trie-biased & confidence-retaining variant of
    /// [`Self::transcribe_streaming_cancellable`] (`clade:RFC-64` M3.1 & M3.2).
    ///
    /// - Builds a decoding-time [`HotwordBiasTrie`] over `hotword_terms` ONLY when `is_final ==
    ///   true` (never on live previews), applying bounded additive logit boosts without touching
    ///   the system prompt.
    /// - Retains exact per-token chosen log-probabilities in `cache.last_confidence()`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn transcribe_streaming_with_hotwords(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        hotword_terms: &[String],
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            cache.last_confidence = None;
            return Ok(Some(String::new()));
        }
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        if cache.last_system_prompt != system_prompt {
            // Audio encoder features (`metal_audio_cache`) depend strictly on PCM audio, never on
            // `system_prompt`; and `prev_out_ids` is losslessly verified token-by-token under the
            // new prompt by `PreviewVerifyDrafter`. Only forced-prefill `stable_prefix_ids` must
            // be invalidated when `system_prompt` changes.
            cache.stable_prefix_ids.clear();
            cache.last_confidence = None;
            system_prompt.clone_into(&mut cache.last_system_prompt);
        }

        let normalized_pcm = normalize_low_gain_speech_pcm(pcm_16k);
        let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(&normalized_pcm);
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let mut guard = self
            .metal
            .lock()
            .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
        let (audio_feats, audio_len) = guard.encode_audio_f32(
            &mel_f32,
            feat_len,
            mel_max,
            Some(&mut cache.metal_audio_cache),
        )?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);

        let trie_owned = if is_final && !hotword_terms.is_empty() {
            let t = HotwordBiasTrie::build(
                hotword_terms,
                &self.tokenizer,
                HotwordTrieConfig::default(),
            );
            (!t.is_empty()).then_some(t)
        } else {
            None
        };
        let hotword_trie = trie_owned.as_ref();

        let forced_len = if is_final {
            0
        } else {
            cache.stable_prefix_ids.len()
        };
        let had_forced_prefix = forced_len > 0;
        let forced_prefix = &cache.stable_prefix_ids[..forced_len];
        let decode_budget = max_tokens.saturating_sub(forced_prefix.len()).max(24);
        let verify_draft: &[i32] = if is_final && !cache.prev_out_ids.is_empty() {
            &cache.prev_out_ids
        } else if !is_final && cache.prev_out_ids.len() > forced_len + 1 {
            let tail_end = cache.prev_out_ids.len().saturating_sub(1);
            &cache.prev_out_ids[forced_len..tail_end]
        } else {
            &[]
        };

        let (mut out_ids, mut out_lps, mut hit_loop, cancelled) = self
            .decode_metal_with_prefix_inner(
                &mut guard,
                &prefix_ids,
                &audio_feats,
                audio_len,
                &suffix_ids,
                forced_prefix,
                verify_draft,
                decode_budget,
                cancel,
                is_final,
                hotword_trie,
            )?;
        if cancelled {
            return Ok(None);
        }
        let is_echo = |ids: &[i32]| -> bool {
            if system_prompt.is_empty() {
                return false;
            }
            let raw = self.tokenizer.decode_raw(ids);
            let (_, txt) = parse_asr_output(&raw);
            is_pass1_prompt_echo(&txt, system_prompt)
        };
        let mut suspicious =
            is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                || is_echo(&out_ids);

        if suspicious && had_forced_prefix {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_metal_with_prefix_inner(
                &mut guard,
                &prefix_ids,
                &audio_feats,
                audio_len,
                &suffix_ids,
                &[],
                &[],
                max_tokens,
                cancel,
                is_final,
                hotword_trie,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            out_lps = r_lps;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                || is_echo(&out_ids);
        }

        if suspicious && (!system_prompt.is_empty() || hotword_trie.is_some()) {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_metal_with_prefix_inner(
                &mut guard,
                &empty_prefix,
                &audio_feats,
                audio_len,
                &empty_suffix,
                &[],
                &[],
                max_tokens,
                cancel,
                is_final,
                None,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            out_lps = r_lps;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        if is_final {
            let content_start = out_ids
                .iter()
                .position(|&id| id == asr_tag_id)
                .map_or(0, |pos| pos + 1);
            let content_lps = if content_start < out_lps.len() {
                out_lps[content_start..].to_vec()
            } else {
                Vec::new()
            };
            cache.last_confidence = Some(TranscriptConfidence::from_logprobs(content_lps));
        }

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

    /// Native Metal 3.1 decoder path:
    /// supports forced prefix, lossless parallel `PreviewVerifyDrafter`, sparse GPU
    /// `HotwordBiasTrie`, fused GPU `argmax + logsumexp`, `asr_lang_whitelist`, repetition-loop
    /// detection, and lock-free `PreviewCancel`.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_metal_with_prefix_inner(
        &self,
        metal: &mut MetalQwen3Asr,
        prefix_ids: &[i32],
        audio_feats: &[chime_metal::f16],
        audio_len: usize,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
        collect_logprobs: bool,
        hotword_trie: Option<&HotwordBiasTrie>,
    ) -> Result<(Vec<i32>, Vec<f32>, bool, bool), VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok((Vec::new(), Vec::new(), false, true));
        }

        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut out_lps: Vec<f32> = if collect_logprobs {
            vec![0.0_f32; forced_prefix.len()]
        } else {
            Vec::new()
        };
        let mut hit_repetition_loop = false;

        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut trie_state = hotword_trie.map(HotwordBiasTrie::new_state);
        if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
            && let Some(pos) = out_ids.iter().position(|&id| id == asr_tag_id)
        {
            for &id in &out_ids[pos + 1..] {
                trie.advance(st, id);
            }
        }

        let p_u32 = ids_to_u32(prefix_ids);
        let s_u32 = ids_to_u32(suffix_ids);
        let f_u32 = ids_to_u32(forced_prefix);
        let (first_u32, mut cur_lp, mut kv_pos) = metal.prefill_prompt_and_audio(
            &p_u32,
            audio_feats,
            audio_len,
            &s_u32,
            &f_u32,
            &[],
            collect_logprobs,
        )?;
        let mut cur_tok = i32::try_from(first_u32).unwrap_or(0);

        // 1. Lossless parallel speculative verification over `verify_draft`
        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut drafter = PreviewVerifyDrafter::new(verify_draft);
            let outcome = self.run_metal_speculative_verify_loop(
                metal,
                &mut drafter,
                cur_tok,
                cur_lp,
                &mut out_ids,
                if collect_logprobs {
                    Some(&mut out_lps)
                } else {
                    None
                },
                total_cap,
                &mut kv_pos,
                cancel,
                hotword_trie,
                trie_state.as_mut(),
            )?;
            hit_repetition_loop |= outcome.hit_repetition_loop;
            if outcome.cancelled {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            if outcome.stopped
                || out_ids.len() >= total_cap
                || self.cfg.eos_token_ids.contains(&outcome.next_tok)
            {
                return Ok((out_ids, out_lps, hit_repetition_loop, false));
            }
            cur_tok = outcome.next_tok;
            cur_lp = outcome.next_lp;
        }

        // 2. Remaining tail tokens (fused GPU sparse hotword bias + argmax + logprob)
        let remaining_steps = total_cap.saturating_sub(out_ids.len());
        let mut past_asr_tag = out_ids.contains(&asr_tag_id);
        for step in 0..remaining_steps {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            if out_ids.len() == 1 && self.asr_lang_whitelist.is_some() {
                cur_tok = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    &out_ids,
                    cur_tok,
                );
            }
            if self.cfg.eos_token_ids.contains(&cur_tok) {
                break;
            }
            out_ids.push(cur_tok);
            if collect_logprobs {
                out_lps.push(cur_lp);
            }
            if cur_tok == asr_tag_id {
                past_asr_tag = true;
            } else if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
            {
                trie.advance(st, cur_tok);
            }
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                if collect_logprobs {
                    out_lps.truncate(trimmed_len);
                }
                hit_repetition_loop = true;
                break;
            }
            if step + 1 >= remaining_steps {
                break;
            }
            let biases_u32: Vec<(u32, f32)> = if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_ref())
            {
                trie.next_biases(st)
                    .into_iter()
                    .filter_map(|(id, b)| u32::try_from(id).ok().map(|u| (u, b)))
                    .collect()
            } else {
                Vec::new()
            };
            let tid_u32 = u32::try_from(cur_tok).unwrap_or(0);
            let (next_u32, next_lp) =
                metal.decode_step_with_biases(tid_u32, kv_pos, &biases_u32, collect_logprobs)?;
            kv_pos += 1;
            cur_tok = i32::try_from(next_u32).unwrap_or(0);
            cur_lp = next_lp;
        }
        Ok((out_ids, out_lps, hit_repetition_loop, false))
    }

    fn decode_metal_greedy_text(
        &self,
        metal: &mut MetalQwen3Asr,
        prompt_ids: &[u32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (first_u32, _lp, mut kv_pos) = metal.prefill_text_only(prompt_ids)?;
        let mut cur_tok = i32::try_from(first_u32).unwrap_or(0);
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let mut hit_loop = false;
        for step in 0..max_tokens {
            if self.cfg.eos_token_ids.contains(&cur_tok) {
                break;
            }
            out_ids.push(cur_tok);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_loop = true;
                break;
            }
            if step + 1 >= max_tokens {
                break;
            }
            let tid_u32 = u32::try_from(cur_tok).unwrap_or(0);
            let (next_u32, _) = metal.decode_step_with_biases(tid_u32, kv_pos, &[], false)?;
            kv_pos += 1;
            cur_tok = i32::try_from(next_u32).unwrap_or(0);
        }
        Ok((out_ids, hit_loop))
    }

    fn decode_metal_speculative_text(
        &self,
        metal: &mut MetalQwen3Asr,
        prompt_ids: &[u32],
        prev_ids: &[i32],
        draft_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (first_u32, _lp, mut kv_pos) = metal.prefill_text_only(prompt_ids)?;
        let next_tok = i32::try_from(first_u32).unwrap_or(0);
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let append_tag = self.tokenizer.encode_plain("[APPEND]");
        let rewrite_tag = self.tokenizer.encode_plain("[REWRITE]");
        let mut drafter = PromptLookupDrafter::new(prev_ids, draft_ids, append_tag, rewrite_tag);
        let outcome = self.run_metal_speculative_verify_loop(
            metal,
            &mut drafter,
            next_tok,
            0.0,
            &mut out_ids,
            None,
            max_tokens,
            &mut kv_pos,
            None,
            None,
            None,
        )?;
        Ok((out_ids, outcome.hit_repetition_loop))
    }

    /// Native Metal 3.1 speculative verification loop with O(1) `kv_pos` rewind, sparse GPU
    /// hotword biases, and fused GPU `argmax + logsumexp`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_metal_speculative_verify_loop<D: SpeculativeDrafter>(
        &self,
        metal: &mut MetalQwen3Asr,
        drafter: &mut D,
        mut next_tok: i32,
        mut next_lp: f32,
        out_ids: &mut Vec<i32>,
        mut out_lps: Option<&mut Vec<f32>>,
        total_cap: usize,
        kv_pos: &mut usize,
        cancel: Option<PreviewCancel<'_>>,
        hotword_trie: Option<&HotwordBiasTrie>,
        mut trie_state: Option<&mut crate::hotword_trie::HotwordTrieState>,
    ) -> Result<SpecVerifyOutcome, VoiceError> {
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut past_asr_tag = out_ids.contains(&asr_tag_id);
        while out_ids.len() < total_cap {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(SpecVerifyOutcome::cancelled(next_tok, next_lp, false));
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }
            if !drafter.can_accept_anchor(next_tok) {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            let room_after = total_cap.saturating_sub(out_ids.len() + 1);
            let spec_draft = drafter.propose(out_ids, next_tok, room_after.min(MAX_SPEC_DRAFT))?;
            if spec_draft.is_empty() && drafter.stop_when_empty() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            out_ids.push(next_tok);
            if let Some(lps) = out_lps.as_deref_mut() {
                lps.push(next_lp);
            }
            if next_tok == asr_tag_id {
                past_asr_tag = true;
            } else if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
            {
                trie.advance(st, next_tok);
            }
            if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                out_ids.truncate(trimmed_len);
                if let Some(lps) = out_lps.as_deref_mut() {
                    lps.truncate(trimmed_len);
                }
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
            }
            if out_ids.len() >= total_cap {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }

            let step_biases_owned: Option<Vec<Vec<(u32, f32)>>> =
                if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref()) {
                    let mut sim = st.clone();
                    let mut sim_past_tag = past_asr_tag;
                    let mut per_pos = Vec::with_capacity(spec_draft.len() + 1);
                    let map_b = |v: Vec<(i32, f32)>| -> Vec<(u32, f32)> {
                        v.into_iter()
                            .filter_map(|(id, b)| u32::try_from(id).ok().map(|u| (u, b)))
                            .collect()
                    };
                    per_pos.push(if sim_past_tag {
                        map_b(trie.next_biases(&sim))
                    } else {
                        Vec::new()
                    });
                    for &draft_tok in &spec_draft {
                        if draft_tok == asr_tag_id {
                            sim_past_tag = true;
                        } else if sim_past_tag {
                            trie.advance(&mut sim, draft_tok);
                        }
                        per_pos.push(if sim_past_tag {
                            map_b(trie.next_biases(&sim))
                        } else {
                            Vec::new()
                        });
                    }
                    Some(per_pos)
                } else {
                    None
                };

            let mut verify_tokens = Vec::with_capacity(spec_draft.len() + 1);
            verify_tokens.push(u32::try_from(next_tok).unwrap_or(0));
            for &dt in &spec_draft {
                verify_tokens.push(u32::try_from(dt).unwrap_or(0));
            }

            let base_pos = *kv_pos;
            let (preds_u32, lps_batch) = metal.verify_batch_with_biases(
                &verify_tokens,
                base_pos,
                step_biases_owned.as_deref(),
                out_lps.is_some(),
            )?;

            let mut matched_all = true;
            let mut accepted = 0usize;
            for (j, &expected_tok) in spec_draft.iter().enumerate() {
                let raw_pred = i32::try_from(preds_u32[j]).unwrap_or(0);
                let cand = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    raw_pred,
                );
                let cand_lp = lps_batch.get(j).copied().unwrap_or(0.0);
                if self.cfg.eos_token_ids.contains(&cand) {
                    return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                }
                if cand == expected_tok {
                    out_ids.push(cand);
                    if let Some(lps) = out_lps.as_deref_mut() {
                        lps.push(cand_lp);
                    }
                    if cand == asr_tag_id {
                        past_asr_tag = true;
                    } else if past_asr_tag
                        && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
                    {
                        trie.advance(st, cand);
                    }
                    accepted += 1;
                    if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                        out_ids.truncate(trimmed_len);
                        if let Some(lps) = out_lps.as_deref_mut() {
                            lps.truncate(trimmed_len);
                        }
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
                    }
                    if out_ids.len() >= total_cap {
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                    }
                } else {
                    *kv_pos = base_pos + j + 1;
                    next_tok = cand;
                    next_lp = cand_lp;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                *kv_pos = base_pos + spec_draft.len() + 1;
                let last_raw = i32::try_from(preds_u32[spec_draft.len()]).unwrap_or(0);
                next_tok = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    last_raw,
                );
                next_lp = lps_batch.get(spec_draft.len()).copied().unwrap_or(0.0);
            }

            drafter.on_verify_result(out_ids, &spec_draft, accepted, matched_all, next_tok)?;

            if !matched_all && drafter.stop_on_mismatch() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }
        }

        Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false))
    }
}

struct SpecVerifyOutcome {
    next_tok: i32,
    next_lp: f32,
    hit_repetition_loop: bool,
    stopped: bool,
    cancelled: bool,
}

impl SpecVerifyOutcome {
    const fn stopped(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: true,
            cancelled: false,
        }
    }

    const fn handoff(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: false,
            cancelled: false,
        }
    }

    const fn cancelled(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: true,
            cancelled: true,
        }
    }
}

/// Unified draft strategy for lossless speculative verification on Apple Silicon Metal.
trait SpeculativeDrafter {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        true
    }

    fn stop_when_empty(&self) -> bool {
        false
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError>;

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        next_tok: i32,
    ) -> Result<(), VoiceError>;
}

/// Verifies the latest streaming preview continuation in parallel warp-aligned (`L = 8`) Metal
/// batches on final flush, resyncing forward across local 1-token insertions/substitutions so a
/// single mid-sentence diff in a 100-char utterance never falls back to cold token-by-token decode.
struct PreviewVerifyDrafter<'a> {
    verify_draft: &'a [i32],
    vpos: usize,
    miss_streak: usize,
}

impl<'a> PreviewVerifyDrafter<'a> {
    const MAX_RESYNC_LOOKAHEAD: usize = 12;
    const MAX_MISS_STREAK: usize = 6;

    const fn new(verify_draft: &'a [i32]) -> Self {
        Self {
            verify_draft,
            vpos: 0,
            miss_streak: 0,
        }
    }

    /// Finds the earliest forward position `p >= vpos` (within `MAX_RESYNC_LOOKAHEAD`) matching
    /// `next_tok`, preferring a 2-token `(prev_tok, next_tok)` alignment when available.
    fn find_resync_pos(&self, out_ids: &[i32], next_tok: i32) -> Option<usize> {
        let len = self.verify_draft.len();
        if self.vpos >= len {
            return None;
        }
        if self.verify_draft[self.vpos] == next_tok {
            return Some(self.vpos);
        }
        let end = (self.vpos + Self::MAX_RESYNC_LOOKAHEAD).min(len);
        if let Some(&prev_tok) = out_ids.last() {
            for p in self.vpos.max(1)..end {
                if self.verify_draft[p] == next_tok && self.verify_draft[p - 1] == prev_tok {
                    return Some(p);
                }
            }
        }
        (self.vpos..end).find(|&p| self.verify_draft[p] == next_tok)
    }
}

impl SpeculativeDrafter for PreviewVerifyDrafter<'_> {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        self.vpos < self.verify_draft.len() && self.miss_streak < Self::MAX_MISS_STREAK
    }

    fn stop_when_empty(&self) -> bool {
        self.vpos >= self.verify_draft.len() || self.miss_streak >= Self::MAX_MISS_STREAK
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let Some(anchor_pos) = self.find_resync_pos(out_ids, next_tok) else {
            self.miss_streak += 1;
            return Ok(Vec::new());
        };
        self.vpos = anchor_pos;
        self.miss_streak = 0;
        let rem_after = self.verify_draft.len().saturating_sub(self.vpos + 1);
        let k = rem_after.min(max_draft);
        if k == 0 {
            self.vpos = self.verify_draft.len();
            return Ok(Vec::new());
        }
        Ok(self.verify_draft[(self.vpos + 1)..(self.vpos + 1 + k)].to_vec())
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        _next_tok: i32,
    ) -> Result<(), VoiceError> {
        if spec_draft.is_empty() {
            return Ok(());
        }
        if matched_all {
            self.vpos = (self.vpos + 1 + spec_draft.len()).min(self.verify_draft.len());
        } else {
            // Advance past the anchor plus all accepted tokens so the very next `propose` resyncs
            // immediately from the exact mismatch boundary instead of abandoning the rest of the
            // long-utterance preview.
            self.vpos = (self.vpos + 1 + accepted).min(self.verify_draft.len());
        }
        Ok(())
    }
}

/// Cursor-guided Prompt-Lookup Speculative Drafter (`PLD`) for Pass 2 `mode: deliver`.
struct PromptLookupDrafter<'a> {
    prev_ids: &'a [i32],
    draft_ids: &'a [i32],
    append_tag: Vec<i32>,
    rewrite_tag: Vec<i32>,
    is_rewrite: bool,
    header_done: bool,
    primary_cursor: usize,
    matched_header_spec: bool,
    matched_end: Option<usize>,
}

impl<'a> PromptLookupDrafter<'a> {
    const fn new(
        prev_ids: &'a [i32],
        draft_ids: &'a [i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
    ) -> Self {
        Self {
            prev_ids,
            draft_ids,
            append_tag,
            rewrite_tag,
            is_rewrite: false,
            header_done: false,
            primary_cursor: 0,
            matched_header_spec: false,
            matched_end: None,
        }
    }
}

impl SpeculativeDrafter for PromptLookupDrafter<'_> {
    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let mut with_anchor = Vec::with_capacity(out_ids.len() + 1);
        with_anchor.extend_from_slice(out_ids);
        with_anchor.push(next_tok);

        let mut just_finished_header = false;
        if !self.header_done {
            if !self.append_tag.is_empty() && with_anchor == self.append_tag {
                self.header_done = true;
                self.is_rewrite = false;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if !self.rewrite_tag.is_empty() && with_anchor == self.rewrite_tag {
                self.header_done = true;
                self.is_rewrite = true;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if with_anchor.len() >= self.append_tag.len().max(self.rewrite_tag.len()) + 2 {
                self.header_done = true;
            }
        }

        self.matched_header_spec = false;
        self.matched_end = None;
        if max_draft == 0 {
            return Ok(Vec::new());
        }

        if !self.header_done
            && !self.append_tag.is_empty()
            && with_anchor.len() < self.append_tag.len()
            && self.append_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.append_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            buf.extend_from_slice(&self.draft_ids[..self.draft_ids.len().min(body_room)]);
            return Ok(buf);
        }

        if !self.header_done
            && !self.rewrite_tag.is_empty()
            && with_anchor.len() < self.rewrite_tag.len()
            && self.rewrite_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.rewrite_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            let primary = if self.prev_ids.is_empty() {
                self.draft_ids
            } else {
                self.prev_ids
            };
            buf.extend_from_slice(&primary[..primary.len().min(body_room)]);
            return Ok(buf);
        }

        if just_finished_header {
            let primary = if self.is_rewrite && !self.prev_ids.is_empty() {
                self.prev_ids
            } else {
                self.draft_ids
            };
            let take = primary.len().min(max_draft);
            self.matched_end = Some(0);
            return Ok(primary[..take].to_vec());
        }

        let (primary, secondary) = if self.is_rewrite {
            (self.prev_ids, self.draft_ids)
        } else {
            (self.draft_ids, self.prev_ids)
        };
        let (draft, matched_end) = lookup_prompt_draft(
            primary,
            secondary,
            &with_anchor,
            self.primary_cursor,
            max_draft,
        );
        self.matched_end = matched_end;
        Ok(draft)
    }

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        _spec_draft: &[i32],
        accepted: usize,
        _matched_all: bool,
        _next_tok: i32,
    ) -> Result<(), VoiceError> {
        if self.matched_header_spec && !self.header_done {
            if !self.append_tag.is_empty() && out_ids.starts_with(&self.append_tag) {
                self.header_done = true;
                self.is_rewrite = false;
                self.primary_cursor = out_ids.len() - self.append_tag.len();
            } else if !self.rewrite_tag.is_empty() && out_ids.starts_with(&self.rewrite_tag) {
                self.header_done = true;
                self.is_rewrite = true;
                self.primary_cursor = out_ids.len() - self.rewrite_tag.len();
            }
        }
        if let Some(start_pos) = self.matched_end
            && accepted > 0
        {
            self.primary_cursor = start_pos + accepted;
        }
        Ok(())
    }
}

/// Normalizes Qwen3-ASR's Token-1 language tag (`language English` -> `language Chinese`) while
/// keeping `language None` (silence) and every post-header token 100% untouched.
fn normalize_asr_lang_token(
    lang_whitelist: Option<(i32, i32, i32, i32)>,
    eos_token_ids: &[i32],
    out_ids: &[i32],
    tok: i32,
) -> i32 {
    if let Some((lang_id, zh_id, none_id, asr_tag_id)) = lang_whitelist
        && out_ids.len() == 1
        && out_ids[0] == lang_id
        && tok != zh_id
        && tok != none_id
        && tok != asr_tag_id
        && !eos_token_ids.contains(&tok)
    {
        return zh_id;
    }
    tok
}

/// First-principles content-aware Prompt-Echo detector for Pass 1 autoregressive LLM-ASR
/// (`#1257`: induction-head prefix hijacking where the decoder parrots the comma-separated
/// `system_prompt` entity list verbatim instead of transcribing audio).
#[must_use]
pub(crate) fn is_pass1_prompt_echo(transcript: &str, system_prompt: &str) -> bool {
    let t = transcript.trim();
    let p = system_prompt.trim();
    if t.is_empty() || p.is_empty() {
        return false;
    }
    let prompt_terms: Vec<String> = p
        .lines()
        .filter(|ln| {
            let l = ln.trim();
            !l.is_empty() && !l.starts_with("mode:") && !l.starts_with("prev:")
        })
        .flat_map(|ln| ln.split([',', '，', ';', '；']))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if prompt_terms.len() < 2 {
        return false;
    }

    let t_clean = t
        .trim_end_matches(['.', '。', ',', '，', '!', '！', '?', '？'])
        .trim()
        .to_ascii_lowercase();
    let p_lower = p.to_ascii_lowercase();

    // Invariant 1: transcript verbatim/substring-copies >= 2 comma-joined prompt terms.
    if t_clean.contains(',') || t_clean.contains('，') {
        if p_lower.contains(&t_clean) && t_clean.split([',', '，']).count() >= 2 {
            return true;
        }
        let t_parts: Vec<&str> = t_clean
            .split([',', '，'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if t_parts.len() >= 3 {
            let matched = t_parts
                .iter()
                .filter(|part| prompt_terms.iter().any(|pt| pt == *part))
                .count();
            if matched * 10 >= t_parts.len() * 6 {
                return true;
            }
        }
    }

    // Invariant 2: >= 3 distinct prompt terms appear in exact sequential prompt order and account
    // for >= 65% of the transcript's alphanumeric/CJK characters (catches space-separated copies).
    let mut cursor = 0usize;
    let mut ordered_hits = 0usize;
    let mut matched_chars = 0usize;
    for pt in &prompt_terms {
        if let Some(pos) = t_clean[cursor..].find(pt.as_str()) {
            ordered_hits += 1;
            matched_chars += pt.chars().filter(|c| c.is_alphanumeric()).count();
            cursor += pos + pt.len();
        }
    }
    let total_alnum = t_clean.chars().filter(|c| c.is_alphanumeric()).count();
    ordered_hits >= 3 && total_alnum > 0 && matched_chars * 100 >= total_alnum * 65
}

/// Warp-aligned speculative verification window (`1` anchor token + up to `7` draft tokens =
/// `L = 8`), matching Apple Silicon Metal's fast `M <= 8` `qmv` matrix-vector kernel for both
/// 4-bit decoder layers and the 8-bit `120k` `lm_head`.
const MAX_SPEC_DRAFT: usize = 7;

/// Searches `primary` forward from `cursor` (then wrapping around, then `secondary`) for the
/// longest matching suffix of `generated` (`n = 3, 2, 1`) and returns `(draft_tokens,
/// matched_primary_start)` so repeated particles (`的`, `，`) advance monotonically through long
/// utterances instead of colliding with earlier occurrences.
fn lookup_prompt_draft(
    primary: &[i32],
    secondary: &[i32],
    generated: &[i32],
    cursor: usize,
    max_draft: usize,
) -> (Vec<i32>, Option<usize>) {
    if max_draft == 0 || generated.is_empty() {
        return (Vec::new(), None);
    }
    for n in (1..=3.min(generated.len())).rev() {
        let needle = &generated[generated.len() - n..];
        if primary.len() > n {
            let max_i = primary.len() - n;
            let start_i = cursor.saturating_sub(n).min(max_i);
            // Scan forward from monotonic cursor first, then earlier prefix if needed.
            for i in (start_i..max_i).chain(0..start_i) {
                if &primary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(primary.len());
                    return (primary[start..end].to_vec(), Some(start));
                }
            }
        }
        if secondary.len() > n {
            for i in 0..(secondary.len() - n) {
                if &secondary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(secondary.len());
                    return (secondary[start..end].to_vec(), None);
                }
            }
        }
    }
    (Vec::new(), None)
}

fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Detects trailing single-token (`>= 8` identical tokens) or multi-token n-gram (`period 2..=8`,
/// `>= 4` consecutive identical blocks, e.g. `用户，继续，用户，继续，...`) repetition loops.
/// Returns the trimmed length keeping only the first copy of the repeated cycle.
fn detect_repetition_loop(ids: &[i32]) -> Option<usize> {
    let n = ids.len();
    if n >= 8 && ids[n - 8..].iter().all(|&t| t == ids[n - 1]) {
        return Some(n - 7);
    }
    for period in 2..=8 {
        let span = period * 4;
        if n < span {
            continue;
        }
        let tail = &ids[n - period..n];
        if ids[n - period * 2..n - period] == *tail
            && ids[n - period * 3..n - period * 2] == *tail
            && ids[n - span..n - period * 3] == *tail
        {
            return Some(n - period * 3);
        }
    }
    None
}

/// Flags ASR outputs that either entered a repetition loop or emitted physically implausible
/// token counts relative to audio duration (a reliable signature of system-prompt echo
/// hallucinations on quiet audio onset).
fn is_suspicious_asr_output(
    out_ids: &[i32],
    hit_loop: bool,
    asr_tag_id: i32,
    pcm_len: usize,
) -> bool {
    if hit_loop {
        return true;
    }
    let text_tokens = out_ids
        .iter()
        .position(|&id| id == asr_tag_id)
        .map_or(out_ids.len(), |pos| out_ids.len().saturating_sub(pos + 1));
    let max_plausible = (pcm_len * 10 / 16_000).saturating_add(18);
    text_tokens > max_plausible
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lookup_prompt_draft_advances_cursor_past_repeated_tokens() {
        // Repeated token `99` (e.g. `的` / `，`) appears at index 1 and index 5.
        let primary = [10, 99, 20, 21, 22, 99, 30, 31, 32];
        let secondary = [50, 51, 52, 53];
        // At cursor=0, matching `99` picks the first span `[20, 21, 22]`.
        let (d1, pos1) = lookup_prompt_draft(&primary, &secondary, &[99], 0, 3);
        assert_eq!(d1, vec![20, 21, 22]);
        assert_eq!(pos1, Some(2));
        // After advancing cursor to 5, matching `99` picks the forward span `[30, 31, 32]`!
        let (d2, pos2) = lookup_prompt_draft(&primary, &secondary, &[99], 5, 3);
        assert_eq!(d2, vec![30, 31, 32]);
        assert_eq!(pos2, Some(6));
        // Secondary fallback works when primary has no match.
        let (d3, pos3) = lookup_prompt_draft(&primary, &secondary, &[50, 51], 5, 2);
        assert_eq!(d3, vec![52, 53]);
        assert_eq!(pos3, None);
    }

    #[test]
    fn test_detect_repetition_loop_single_and_multi_token() {
        // Normal speech with natural 2x repetition must never trigger.
        assert_eq!(detect_repetition_loop(&[10, 20, 30, 10, 20, 30]), None);
        assert_eq!(detect_repetition_loop(&[5, 5, 5, 5, 5, 5, 5]), None);

        // Single-token 8x run triggers and trims to 1 copy.
        assert_eq!(
            detect_repetition_loop(&[1, 2, 5, 5, 5, 5, 5, 5, 5, 5]),
            Some(3)
        );

        // 4-token cycle (`用户，继续，`) repeated 4x triggers and trims to 1 copy.
        let mut cycle = vec![100, 101];
        for _ in 0..4 {
            cycle.extend_from_slice(&[11, 12, 13, 12]);
        }
        assert_eq!(detect_repetition_loop(&cycle), Some(6));
    }

    #[test]
    fn test_is_suspicious_asr_output_token_rate_guard() {
        // 0.5s of audio (`8000` samples) allows at most 5 + 18 = 23 text tokens.
        let mut ok_ids = vec![151_704];
        ok_ids.extend(0..10);
        assert!(!is_suspicious_asr_output(&ok_ids, false, 151_704, 8_000));
        assert!(is_suspicious_asr_output(&ok_ids, true, 151_704, 8_000));

        // 40 tokens on 0.5s of audio is a clear prompt-echo hallucination.
        let mut echo_ids = vec![151_704];
        echo_ids.extend(0..40);
        assert!(is_suspicious_asr_output(&echo_ids, false, 151_704, 8_000));
    }

    #[test]
    fn test_preview_cancel_atomic_token() {
        let generation = AtomicU64::new(4);
        let tok = PreviewCancel::new(&generation, 4);
        assert!(!tok.is_cancelled());
        generation.fetch_add(1, Ordering::Release);
        assert!(tok.is_cancelled());
    }

    #[test]
    fn test_preview_verify_drafter_resyncs_past_mid_sentence_diff() {
        let preview: Vec<i32> = (100..130).collect();
        let mut drafter = PreviewVerifyDrafter::new(&preview);
        // Step 1: exact match on anchor 100 -> proposes 101..=107
        let p1 = drafter.propose(&[], 100, 7).unwrap_or_default();
        assert_eq!(p1, vec![101, 102, 103, 104, 105, 106, 107]);
        // Suppose token 103 mismatched (only 2 draft tokens 101, 102 accepted) -> next_tok = 999
        let _ = drafter.on_verify_result(&[100, 101, 102], &p1, 2, false, 999);
        assert!(!drafter.stop_on_mismatch());
        // Token 999 is a 1-token substitution: propose returns empty without aborting
        assert!(drafter.can_accept_anchor(999));
        let p_miss = drafter
            .propose(&[100, 101, 102], 999, 7)
            .unwrap_or_default();
        assert_eq!(p_miss, Vec::<i32>::new());
        assert!(!drafter.stop_when_empty());
        // Next token 104 resyncs cleanly into preview and proposes 105..=111!
        let p2 = drafter
            .propose(&[100, 101, 102, 999], 104, 7)
            .unwrap_or_default();
        assert_eq!(p2, vec![105, 106, 107, 108, 109, 110, 111]);
    }

    #[test]
    fn test_normalize_asr_lang_token_whitelists_chinese_and_none_only() {
        // (lang_id=11425, zh_id=8384, none_id=2232, asr_tag_id=151704)
        let wl = Some((11425, 8384, 2232, 151_704));
        let eos = &[151_645];
        // Token 1 after `language`: ` English` (6321) -> ` Chinese` (8384)
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 6321), 8384);
        // Token 1 after `language`: ` Arabic` (23456) / ` Korean` (34567) -> ` Chinese` (8384)
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 23456), 8384);
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 34567), 8384);
        // Token 1 after `language`: ` None` (silence) stays untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 2232), 2232);
        // Token 1 after `language`: ` Chinese` stays untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 8384), 8384);
        // EOS and `<asr_text>` stay untouched!
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425], 151_645),
            151_645
        );
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425], 151_704),
            151_704
        );
        // Later body tokens stay untouched!
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425, 8384, 123_455], 6321),
            6321
        );
        // Pass 2 `[APPEND]` / `[REWRITE]` outputs never start with `language` -> untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[999], 6321), 6321);
    }

    #[test]
    fn test_is_pass1_prompt_echo_catches_id1257_without_false_positives() {
        let prompt = "git, rust, qwen4-rs, mycode, agy, invoking, esc, diff, ctrl, cellis";
        // Live #1257 verbatim prompt copy
        assert!(is_pass1_prompt_echo(prompt, prompt));
        // Partial prefix prompt copy
        assert!(is_pass1_prompt_echo("git, rust, qwen4-rs", prompt));
        // Space-separated ordered prompt copy
        assert!(is_pass1_prompt_echo("git rust qwen4-rs mycode agy", prompt));
        // Normal user sentences mentioning 1-2 prompt terms MUST NOT trigger!
        assert!(!is_pass1_prompt_echo("GitHub CI 的问题搞定了吗？", prompt));
        assert!(!is_pass1_prompt_echo(
            "帮我看看 rust 里的 git diff 有没有问题。",
            prompt
        ));
        assert!(!is_pass1_prompt_echo("今天把 qwen4-rs 编过了。", prompt));
    }
}
