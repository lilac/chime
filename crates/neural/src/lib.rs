//! On-device Causal Small Language Model (SLM) reranker powered by Apple Silicon Metal (`mlx-rs`)
//! with persistent `MlxPrefixCache` and actor-isolated background worker for sub-5ms rescoring.

#![forbid(unsafe_code)]
// Builds without the MLX engine (backend-free shared-logic tests, candle-only skeleton builds)
// leave the helpers that only the MLX engine consumes unused; the candle engines will use them.
#![cfg_attr(
    not(chime_mlx),
    allow(dead_code, unused_variables, clippy::needless_pass_by_value)
)]

pub mod backend;
pub mod beam_decoder;
#[cfg(feature = "candle")]
mod candle;
#[cfg(any(test, feature = "conformance"))]
pub mod conformance;
#[cfg(any(test, feature = "conformance"))]
pub mod golden;
pub mod lora;
#[cfg(chime_mlx)]
pub mod mlx_backend;
#[cfg(chime_mlx)]
mod mlx_impl;
pub mod pinyin_trie;
#[cfg(any(test, feature = "ref-backend"))]
pub mod ref_backend;
#[cfg(test)]
mod test_support;
pub mod tier2;
pub mod transformer;
pub mod worker;

use std::{collections::HashMap, path::Path};

#[cfg(chime_mlx)]
pub use chime_mlx::MlxBackend;
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use serde::{Deserialize, Serialize};
use thiserror::Error;

#[cfg(chime_mlx)]
pub use crate::mlx_backend::{
    EagleGhostHead, MlxBeamKv, MlxLoraAdapter, MlxPrefixCache, MlxTransformer, SmartPunctHead,
};
pub use crate::{
    backend::{
        AttentionMask, BeamKvOf, CausalLm, GhostDrafter, ListwiseJudge, NeuralBackend, PrefixCache,
        PrefixCacheOf, SMART_PUNCT_LABELS, SmartPunct,
    },
    beam_decoder::{
        BeamCancelToken, BeamSearchConfig, DynamicEntity, NeuralBeamCandidate, RouteABeamCache,
        apply_session_entity_bonus, decode_constrained_beam, decode_constrained_beam_cancellable,
    },
    lora::{LoraAdapterInfo, LoraMountSpec, LoraRouting},
    pinyin_trie::{ChannelConfig, TokenEdge, TokenPinyinIndex},
    tier2::{HfBpeTokenizer, Tier2Config, Tier2Reranker},
    transformer::{ModelConfig, QuantizationConfig, TinyModelBuilder},
    worker::{
        AsyncRerankHandle, GhostJob, GhostResult, RerankJob, RerankResult, RouteADecodeRequest,
        RouteAResult,
    },
};

/// The backend used by the non-generic convenience API (`SafetensorsReranker`,
/// `AsyncRerankHandle::spawn_from_dir*`): `mlx` while it is compiled in (today's behaviour), else
/// `candle`. Flipping the project default to candle = swapping these two `cfg` conditions (and the
/// default features of `core`/`ffi`/`cli`); no other source changes.
#[cfg(chime_mlx)]
pub type DefaultBackend = chime_mlx::MlxBackend;
/// The backend used by the non-generic convenience API.
#[cfg(all(feature = "candle", not(chime_mlx)))]
pub type DefaultBackend = chime_candle::CandleBackend;

/// A task that must run monomorphized on the compute backend chosen **at runtime** (a rank-2
/// polymorphic callback: Rust has no generic closures, so the generic method lives on a trait).
///
/// `chime-cli bench --backend mlx|candle|reference` implements this for the benchmark so one
/// binary can A/B two engines on the same data without any `dyn` in the engines themselves.
pub trait BackendVisitor {
    /// What the task returns.
    type Out;

    /// Runs the task on backend `B`.
    fn visit<B: NeuralBackend>(self) -> Self::Out;
}

/// Runs `visitor` on the engine named by `kind`, or fails with
/// [`chime_nn::NnError::BackendUnavailable`] when that engine is not compiled into this binary.
///
/// # Errors
///
/// Returns [`NeuralError`] if `kind` is not compiled in.
pub fn visit_backend<V: BackendVisitor>(
    kind: chime_nn::BackendKind,
    visitor: V,
) -> Result<V::Out, NeuralError> {
    match kind {
        #[cfg(chime_mlx)]
        chime_nn::BackendKind::Mlx => Ok(visitor.visit::<chime_mlx::MlxBackend>()),
        #[cfg(feature = "candle")]
        chime_nn::BackendKind::Candle => Ok(visitor.visit::<chime_candle::CandleBackend>()),
        #[cfg(any(test, feature = "ref-backend"))]
        chime_nn::BackendKind::Reference => Ok(visitor.visit::<ref_backend::RefBackend>()),
        #[allow(unreachable_patterns)]
        other => Err(chime_nn::NnError::BackendUnavailable(other.as_str()).into()),
    }
}

/// Scoring mode controlling right-boundary punctuation closure and logit calibration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ScoringMode {
    /// Complete candidate phrase or sentence: applies right-boundary punctuation closure.
    #[default]
    ClosedSentence,
    /// Mid-sentence single-syllable or OOV stepwise continuation: disables right-boundary
    /// punctuation closure (`closure_weight = 0.0`) while retaining full contextual scale (`1.18`)
    /// so verbs, copulas (`是`, `有`, `在`), and cross-boundary characters (`玉` + `桂`) are never
    /// penalized for not ending a clause.
    OpenContextual,
    /// Lightweight mid-beam prefix guidance (`closure_weight = 0.0`, `scale = 0.42`).
    BeamPrefixGuidance,
}

/// Errors raised when loading or running a `.safetensors` neural reranker bundle.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NeuralError {
    /// Failed to read model files from disk.
    #[error("neural model I/O error: {0}")]
    Io(#[from] std::io::Error),
    /// Invalid `config.json` or `vocab.json`.
    #[error("invalid neural config/vocab JSON: {0}")]
    Json(#[from] serde_json::Error),
    /// Invalid or missing tensor in `model.safetensors` or MLX runtime failure.
    #[error("safetensors / MLX error: {0}")]
    Safetensors(String),
}

#[cfg(chime_mlx)]
impl From<chime_mlx::MlxError> for NeuralError {
    fn from(err: chime_mlx::MlxError) -> Self {
        Self::Safetensors(err.to_string())
    }
}

impl From<chime_nn::NnError> for NeuralError {
    fn from(err: chime_nn::NnError) -> Self {
        Self::Safetensors(err.to_string())
    }
}

/// Compact vocabulary mapping UTF-8 word/character/subword pieces to token indices
/// (`0..vocab_size`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompactVocab {
    pieces: HashMap<String, u32>,
    unk_token: u32,
    bos_token: u32,
}

impl CompactVocab {
    /// Constructs a vocabulary from an ordered slice of token strings (`[BOS, UNK, ...]`).
    #[must_use]
    pub fn from_tokens(tokens: &[String]) -> Self {
        let mut pieces = HashMap::with_capacity(tokens.len());
        for (idx, tok) in tokens.iter().enumerate() {
            if let Ok(id) = u32::try_from(idx) {
                pieces.insert(tok.clone(), id);
            }
        }
        Self {
            pieces,
            bos_token: 0,
            unk_token: 1.min(u32::try_from(tokens.len().saturating_sub(1)).unwrap_or(0)),
        }
    }

    /// Greedy longest-match subword/character tokenizer over `text` (up to 6-char pieces).
    #[must_use]
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut char_bounds: smallvec::SmallVec<[(usize, char); 64]> =
            text.char_indices().collect();
        let n_chars = char_bounds.len();
        let mut ids = Vec::with_capacity(n_chars + usize::from(prepend_bos));
        if prepend_bos {
            ids.push(self.bos_token);
        }
        // Append sentinel end-of-string byte offset for branch-free slicing `&text[b0..b1]`.
        char_bounds.push((text.len(), '\0'));
        let mut i = 0usize;
        while i < n_chars {
            if char_bounds[i].1.is_whitespace() {
                i += 1;
                continue;
            }
            let b_start = char_bounds[i].0;
            let max_span = (n_chars - i).min(6);
            let mut matched = None;
            for span in (1..=max_span).rev() {
                let b_end = char_bounds[i + span].0;
                if let Some(&id) = self.pieces.get(&text[b_start..b_end]) {
                    matched = Some((id, span));
                    break;
                }
            }
            if let Some((id, span)) = matched {
                ids.push(id);
                i += span;
            } else {
                ids.push(self.unk_token);
                i += 1;
            }
        }
        ids
    }

    /// Looks up the exact token ID for a single piece (e.g. clause-boundary punctuation).
    #[must_use]
    pub fn token_id(&self, piece: &str) -> Option<u32> {
        self.pieces.get(piece).copied()
    }
}

/// Thread-confined Qwen2.5/Qwen3 reranker, generic over the compute backend `B`, owned exclusively
/// by the worker actor.
#[derive(Debug)]
pub struct Reranker<B: NeuralBackend> {
    model: B::Lm,
    vocab: CompactVocab,
    vocab_tokens: Vec<String>,
    kv_cache: PrefixCacheOf<B>,
    beam_cache: RouteABeamCache<BeamKvOf<B>>,
    pinyin_index: Option<TokenPinyinIndex>,
    tier2: Option<Tier2Reranker<B>>,
    smart_punct: Option<B::SmartPunct>,
    eagle_ghost: Option<B::Eagle>,
    closure_token_ids: Vec<u32>,
    closure_weight: f32,
    weight_scale: f32,
}

/// Source-compatible alias of the reranker on the build's [`DefaultBackend`].
#[cfg(any(chime_mlx, feature = "candle"))]
pub type SafetensorsReranker = Reranker<DefaultBackend>;

impl<B: NeuralBackend> Reranker<B> {
    /// Drops transient prefix/beam KV-cache snapshots and releases device cached buffers back
    /// to the OS (called on idle timeout and OS memory pressure).
    pub fn trim_memory(&mut self) {
        self.kv_cache = PrefixCacheOf::<B>::default();
        self.beam_cache = RouteABeamCache::default();
        B::clear_cache();
    }

    /// Loads a `Chime` neural reranker directory (`config.json`, `vocab.json`, `model.safetensors`)
    /// directly onto Apple Silicon Metal unified memory!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if any required file or tensor is missing or malformed.
    pub fn load_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        Self::load_dir_with_loras(model_dir, &[])
    }

    /// Loads the frozen base neural reranker directory and mounts zero or more `Multi-LoRA` sidecar
    /// adapters (`lora.safetensors`) onto Apple Silicon Metal unified memory!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the base model fails. Corrupt optional `LoRAs` are
    /// skipped.
    pub fn load_dir_with_loras(
        model_dir: &Path,
        loras: &[LoraMountSpec],
    ) -> Result<Self, NeuralError> {
        B::configure(model_dir);
        // Cap MLX Metal buffer-cache hoarding to 64 MiB so macOS IMK processes keep hot KV-cache
        // slabs warm even on 40-char long sentences without accumulating 1.5+ GiB of stale
        // variable-length IOAccelerator buffers (and idle 10s trim releases cached buffers to 0).
        B::set_cache_limit(64 * 1024 * 1024);

        let cfg_bytes = std::fs::read(model_dir.join("config.json"))?;
        let config: ModelConfig = serde_json::from_slice(&cfg_bytes)?;

        let vocab_bytes = std::fs::read(model_dir.join("vocab.json"))?;
        let tokens: Vec<String> = serde_json::from_slice(&vocab_bytes)?;
        let vocab = CompactVocab::from_tokens(&tokens);
        let vocab_tokens = tokens.clone();
        let pinyin_index = if model_dir.join("token_pinyin.json").is_file() {
            TokenPinyinIndex::load_from_dir(model_dir, tokens).ok()
        } else {
            None
        };
        let smart_punct_path = model_dir.join("smart_punct_head_fp16.safetensors");
        let smart_punct = if smart_punct_path.is_file() {
            B::SmartPunct::load_safetensors(&smart_punct_path).ok()
        } else {
            None
        };
        let eagle_ghost = if model_dir.join("eagle_ghost.safetensors").is_file() {
            B::Eagle::load_dir(model_dir, &config).ok()
        } else {
            None
        };
        let closure_token_ids: Vec<u32> = ["。", "，", "？", "！"]
            .into_iter()
            .filter_map(|p| vocab.token_id(p))
            .collect();
        let closure_weight = 1.05_f32;

        let mut model = B::Lm::load_file(&config, &model_dir.join("model.safetensors"))?;
        for spec in loras {
            if spec.path.exists() {
                let _ = model.mount_lora(spec);
            }
        }
        let mut kv_cache = PrefixCacheOf::<B>::default();
        // Warm up all Metal GPU shader shape buckets (`past_kv=None` causal, `past_kv=Some`
        // single-step, and `past_kv=Some` multi-step causal + closure gather across typical batch
        // sizes) during background initialization so the first keystroke never hits Metal JIT!
        if config.vocab_size >= 2 {
            let t1 = 1.min(u32::try_from(config.vocab_size - 1).unwrap_or(0));
            let default_scales: Vec<f32> = loras.iter().map(|s| s.scale).collect();
            let _ = model.ensure_prefix_cached_with_scales(&[0], &default_scales, &mut kv_cache);
            let _ = model.ensure_prefix_cached_with_scales(
                &[0, t1, t1],
                &default_scales,
                &mut kv_cache,
            );
            let _ =
                model.ensure_prefix_cached_with_scales(&[t1; 16], &default_scales, &mut kv_cache);
            for b in [2usize, 6, 8] {
                let dummy_batch: Vec<Vec<u32>> = vec![vec![0, t1, t1, 0]; b];
                let _ = model.score_candidates_with_closure(
                    &kv_cache,
                    &dummy_batch,
                    &default_scales,
                    &closure_token_ids,
                    closure_weight,
                );
            }
            kv_cache = PrefixCacheOf::<B>::default();
            B::clear_cache();
        }

        Ok(Self {
            model,
            vocab,
            vocab_tokens,
            kv_cache,
            beam_cache: RouteABeamCache::default(),
            pinyin_index,
            tier2: None,
            smart_punct,
            eagle_ghost,
            closure_token_ids,
            closure_weight,
            weight_scale: 1.02,
        })
    }

    /// Returns `true` when the optional `SmartPunctHead` (`~1.06 MB`) sidecar is loaded.
    #[must_use]
    pub const fn has_smart_punct(&self) -> bool {
        self.smart_punct.is_some()
    }

    /// Returns `true` when the optional `EagleGhostHead` (`~8.27 MB` 4-bit) sidecar is loaded.
    #[must_use]
    pub const fn has_eagle_ghost(&self) -> bool {
        self.eagle_ghost.is_some()
    }

    /// Runs a single shared Tier-1 backbone forward pass over `left_context` and evaluates both
    /// `SmartPunctHead` (`< 0.2 ms`) and `EagleGhostHead` (`~1.5 ms`) with strict confidence
    /// gating so post-commit `⇥ Tab` suggestions are always high-signal and never noisy.
    #[must_use]
    pub fn predict_post_commit_ghost(
        &self,
        left_context: &str,
        enable_eagle: bool,
        enable_smart_punct: bool,
    ) -> Option<String> {
        let want_punct = enable_smart_punct && self.smart_punct.is_some();
        let want_eagle = enable_eagle && self.eagle_ghost.is_some();
        if !want_punct && !want_eagle {
            return None;
        }
        let trimmed = left_context.trim_end();
        let last_ch = trimmed.chars().next_back()?;
        // Only trigger after a non-punctuation CJK character (never double-punctuate!).
        if !('\u{4e00}'..='\u{9fff}').contains(&last_ch) {
            return None;
        }
        let clause_len = trimmed
            .rsplit(['，', '。', '？', '！', '；', '：', '\n', ',', '.', '?', '!'])
            .next()
            .unwrap_or(trimmed)
            .chars()
            .count();
        if clause_len < 3 {
            return None;
        }
        // Keep the trailing ~40 characters for fast ~3 ms 12L forward pass.
        let tail: String = trimmed
            .chars()
            .rev()
            .take(40)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let prompt_ids = self.vocab.encode(&tail, true);
        if prompt_ids.len() < 2 {
            return None;
        }
        let h_seq = self.model.forward_hidden_sequence(&prompt_ids).ok()?;

        let punct_pred = if want_punct {
            self.smart_punct
                .as_ref()
                .and_then(|head| head.predict_last(&h_seq).ok())
        } else {
            None
        };

        // 1. Expressive sentence-ending smart punctuation (`？`, `！`, or high-certainty `。`)
        if let Some((cls, prob)) = punct_pred {
            let strong_end = match cls {
                3 => prob >= 0.75,                    // ？
                4 => prob >= 0.72,                    // ！
                2 => prob >= 0.84 && clause_len >= 6, // 。
                _ => false,
            };
            if strong_end {
                return Some(SMART_PUNCT_LABELS[cls].to_string());
            }
        }

        // 2. High-confidence anti-repetition EAGLE-1L multi-char phrase continuation
        if want_eagle
            && let Some(eagle) = &self.eagle_ghost
            && let Ok(Some(phrase)) =
                eagle.draft_phrase(&self.model, &prompt_ids, &h_seq, &self.vocab_tokens)
        {
            return Some(phrase);
        }

        // 3. Clause pause smart punctuation (`，` or `、`) when no phrase continuation fired
        if let Some((cls, prob)) = punct_pred {
            let strong_pause = match cls {
                1 => prob >= 0.80 && clause_len >= 5, // ，
                5 => prob >= 0.78,                    // 、
                _ => false,
            };
            if strong_pause {
                return Some(SMART_PUNCT_LABELS[cls].to_string());
            }
        }

        None
    }

    /// Mounts an optional local Tier-2 MLX reranker (`Qwen3-1.7B/4B-Base` 4-bit) for
    /// confidence-gated Top-K rescoring.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading the Tier-2 bundle fails.
    pub fn attach_tier2(&mut self, model_dir: &Path, cfg: Tier2Config) -> Result<(), NeuralError> {
        let t2 = Tier2Reranker::<B>::load_dir(model_dir, cfg)?;
        self.tier2 = Some(t2);
        Ok(())
    }

    /// Unloads any currently mounted Tier-2 reranker and releases its unified memory.
    pub fn detach_tier2(&mut self) {
        self.tier2 = None;
    }

    /// Returns `true` when an optional Tier-2 local reranker is mounted.
    #[must_use]
    pub const fn has_tier2(&self) -> bool {
        self.tier2.is_some()
    }

    /// Returns `(escalations, total_queries)` for the mounted Tier-2 reranker, if any.
    #[must_use]
    pub fn tier2_stats(&self) -> Option<(u64, u64)> {
        self.tier2.as_ref().map(Tier2Reranker::stats)
    }

    /// Returns true if `token_pinyin.json` was loaded and Route A constrained neural beam
    /// decoding is available.
    #[must_use]
    pub const fn has_constrained_decoder(&self) -> bool {
        self.pinyin_index.is_some()
    }

    /// Returns true if the loaded model bundle uses full-sentence Pinyin lookahead conditioning
    /// (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.model.config().is_pinyin_conditioned()
    }

    fn build_route_a_prefix_ids(
        &self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
    ) -> Vec<u32> {
        let trimmed_ctx = left_context.trim();
        let unk = self.vocab.unk_token;
        if self.is_pinyin_conditioned() {
            // Exact `pinyin_char_v1` contract:
            // `[0] + ctx_ids + [51('|'), 52('~'), scheme_tid, 51('|')] + char_ids(X) + [52('~'),
            // 50('=')]`
            let mut prefix_ids = Vec::with_capacity(raw_input.len() + 48);
            prefix_ids.push(self.vocab.bos_token);
            if !trimmed_ctx.is_empty() {
                let chars: Vec<char> = trimmed_ctx.chars().collect();
                let start = chars.len().saturating_sub(88);
                let slice: String = chars[start..].iter().collect();
                let mut c_ids = self.vocab.encode(&slice, false);
                c_ids.retain(|&id| id != unk);
                if c_ids.len() > 96 {
                    let drop = c_ids.len() - 96;
                    c_ids.drain(..drop);
                }
                prefix_ids.extend_from_slice(&c_ids);
            }
            let bar = self.vocab.token_id("|").unwrap_or(51);
            let tilde = self.vocab.token_id("~").unwrap_or(52);
            let eq = self.vocab.token_id("=").unwrap_or(50);
            let scheme_str = match scheme {
                ShuangpinScheme::Full => "p",
                ShuangpinScheme::Xiaohe => "x",
                ShuangpinScheme::Ziranma => "z",
                ShuangpinScheme::Microsoft => "m",
            };
            let scheme_tid = self
                .vocab
                .token_id(scheme_str)
                .unwrap_or(self.vocab.bos_token);
            prefix_ids.extend_from_slice(&[bar, tilde, scheme_tid, bar]);
            let mut char_buf = [0u8; 4];
            for ch in raw_input.to_ascii_lowercase().chars() {
                let s = ch.encode_utf8(&mut char_buf);
                if let Some(tid) = self.vocab.token_id(s) {
                    prefix_ids.push(tid);
                } else if ch == ';'
                    && let Some(tid) = self.vocab.token_id(":")
                {
                    prefix_ids.push(tid);
                }
            }
            prefix_ids.extend_from_slice(&[tilde, eq]);
            return prefix_ids;
        }

        let has_left_ctx = !trimmed_ctx.is_empty();
        let bounded_ctx: String = if has_left_ctx {
            let chars: Vec<char> = trimmed_ctx.chars().collect();
            let start = chars.len().saturating_sub(96);
            let slice: String = chars[start..].iter().collect();
            if slice.starts_with('。') {
                slice
            } else {
                format!("。{slice}")
            }
        } else {
            "。，".to_string()
        };
        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }
        prefix_ids
    }

    /// Runs Route A (First-Principles Pinyin-Constrained Autoregressive Neural Beam Search)
    /// directly inside the on-device MLX Transformer + Multi-LoRA, optionally refined by Tier-2.
    #[allow(clippy::too_many_arguments)]
    pub fn decode_constrained(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
    ) -> Vec<NeuralBeamCandidate> {
        let mut cands = self.decode_constrained_inner(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            &[],
            None,
        );
        if let Some(t2) = &mut self.tier2 {
            t2.rerank_candidates(left_context, raw_input, scheme, mode, &mut cands);
        }
        cands
    }

    /// Pre-tokenizes personal/session entity pairs `(compact_pinyin, surface, boost)` into
    /// [`DynamicEntity`] entries ready for direct Route A beam injection.
    #[must_use]
    pub fn prepare_dynamic_entities(&self, raw: &[(String, String, f32)]) -> Vec<DynamicEntity> {
        let unk = self.vocab.unk_token;
        raw.iter()
            .filter_map(|(py, surf, boost)| {
                let ids = self.vocab.encode(surf, false);
                if ids.is_empty() || ids.contains(&unk) {
                    return None;
                }
                #[allow(clippy::cast_precision_loss)]
                let scaled_bonus = (*boost * (ids.len().max(1) as f32)).min(9.5);
                Some(DynamicEntity {
                    pinyin: py.to_ascii_lowercase(),
                    surface: surf.clone(),
                    token_ids: ids,
                    bonus: scaled_bonus,
                    is_ascii: surf.is_ascii(),
                })
            })
            .collect()
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_constrained_inner(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        dynamic_entities: &[DynamicEntity],
        cancel: Option<BeamCancelToken<'_>>,
    ) -> Vec<NeuralBeamCandidate> {
        let Some(pinyin_index) = &self.pinyin_index else {
            return Vec::new();
        };
        if cancel.is_some_and(BeamCancelToken::is_cancelled) {
            return Vec::new();
        }
        let is_pc = self.is_pinyin_conditioned();
        let prefix_ids = self.build_route_a_prefix_ids(left_context, raw_input, scheme);
        let lora_scales = self
            .model
            .compute_lora_scales(app_bundle_id, left_context, &[]);

        let eos_slice = [self.vocab.bos_token];
        let (eff_closure_ids, eff_closure_w): (&[u32], f32) = if is_pc {
            (&eos_slice, 1.0)
        } else {
            (&self.closure_token_ids, self.closure_weight)
        };
        let cache_opt = if is_pc {
            None
        } else {
            Some(&mut self.beam_cache)
        };

        decode_constrained_beam_cancellable(
            &self.model,
            &mut self.kv_cache,
            pinyin_index,
            left_context,
            app_bundle_id,
            &prefix_ids,
            &lora_scales,
            eff_closure_ids,
            eff_closure_w,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            is_pc,
            cache_opt,
            dynamic_entities,
            cancel,
        )
    }

    /// Dual-Proposal Exact Bayesian Decoding: combines Route A autoregressive BPE neural beam
    /// search with complementary Stage-1 word-level Viterbi proposals (`Exact`, `Fuzzy`,
    /// `TypoCorrected`), scoring every novel proposal under the exact same Bayesian objective
    /// `log P_LM(Y | C) + closure + exact_channel_cost(X | Y)`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            &[],
        )
    }

    /// Dual-Proposal Route A decoding with dynamically injected personal/session entities.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
    ) -> Vec<NeuralBeamCandidate> {
        let mut ncands = self.decode_constrained_with_proposals_and_entities_tier1_only(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            dynamic_entities,
        );
        self.rerank_with_tier2(left_context, raw_input, scheme, mode, &mut ncands);
        ncands
    }

    /// Runs Tier-1 Route A + Stage-1 proposal fusion WITHOUT invoking optional Tier-2 reranking,
    /// enabling the live async worker to emit fast Tier-1 candidates immediately and defer Tier-2
    /// until a brief typing pause.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_tier1_only(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities_tier1_only(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            &[],
        )
    }

    /// Tier-1-only Route A + Stage-1 proposal fusion with dynamically injected personal/session
    /// entities.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities_tier1_only(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
    ) -> Vec<NeuralBeamCandidate> {
        self.decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            extra_stage1_candidates,
            dynamic_entities,
            None,
        )
    }

    /// Cancellable Tier-1-only Route A + Stage-1 proposal fusion with cooperative mid-beam
    /// preemption for fast burst typing.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn decode_constrained_with_proposals_and_entities_tier1_only_cancellable(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        fuzzy: chime_phonetics::FuzzyConfig,
        pangu_spacing: bool,
        mode: ScoringMode,
        beam_width: usize,
        extra_stage1_candidates: &[(String, f32, bool)],
        dynamic_entities: &[DynamicEntity],
        cancel: Option<BeamCancelToken<'_>>,
    ) -> Vec<NeuralBeamCandidate> {
        let mut ncands = self.decode_constrained_inner(
            left_context,
            app_bundle_id,
            raw_input,
            scheme,
            fuzzy,
            pangu_spacing,
            mode,
            beam_width,
            dynamic_entities,
            cancel,
        );
        if extra_stage1_candidates.is_empty() || cancel.is_some_and(BeamCancelToken::is_cancelled) {
            return ncands;
        }

        let mut to_score: Vec<(String, f32, bool)> = Vec::new();
        let ch_cfg = pinyin_trie::ChannelConfig::default();
        let mut primary_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let mut neighbor_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let mut mixed_jp_lattice: Option<Vec<Vec<pinyin_trie::TokenEdge>>> = None;
        let is_canonical_raw = chime_phonetics::can_segment_exact(&raw_input.to_ascii_lowercase());
        let has_vowel_pinyin = raw_input.bytes().any(|b| {
            matches!(
                b.to_ascii_lowercase(),
                b'a' | b'e' | b'i' | b'o' | b'u' | b'v'
            )
        });
        let unk = self.vocab.unk_token;
        for (txt, fallback_chan, fallback_exact) in extra_stage1_candidates {
            if ncands.iter().any(|c| c.text == *txt)
                || to_score.iter().any(|(existing, _, _)| existing == txt)
            {
                continue;
            }
            let aligned = self.pinyin_index.as_ref().and_then(|idx| {
                let prim = primary_lattice.get_or_insert_with(|| {
                    idx.build_token_lattice_with_config(raw_input, scheme, fuzzy, false, ch_cfg)
                });
                if let Some(res) = idx.exact_channel_cost_with_lattice(raw_input, txt, prim) {
                    return Some(res);
                }
                if scheme == ShuangpinScheme::Full && !is_canonical_raw {
                    let jp = mixed_jp_lattice.get_or_insert_with(|| {
                        idx.build_token_lattice_with_config(
                            raw_input,
                            scheme,
                            fuzzy,
                            false,
                            pinyin_trie::ChannelConfig {
                                allow_mixed_jianpin: true,
                                ..ch_cfg
                            },
                        )
                    });
                    if let Some(res) = idx.exact_channel_cost_with_lattice(raw_input, txt, jp) {
                        return Some(res);
                    }
                }
                if scheme == ShuangpinScheme::Full {
                    let neigh = neighbor_lattice.get_or_insert_with(|| {
                        idx.build_token_lattice_with_config(
                            raw_input,
                            scheme,
                            fuzzy,
                            false,
                            pinyin_trie::ChannelConfig {
                                enable_canonical_neighbor_typos: true,
                                canonical_neighbor_window: None,
                                ..ch_cfg
                            },
                        )
                    });
                    return idx.exact_channel_cost_with_lattice(raw_input, txt, neigh);
                }
                None
            });
            let (chan_cost, is_exact) = if let Some(res) = aligned {
                res
            } else {
                // Skip unaligned non-exact Stage-1 proposals (`Fuzzy`/`TypoCorrected` like
                // `nanning -> 南京`) that neither `primary_lattice` nor `neighbor_lattice`
                // accepted, as well as standalone single-char archaic/bound ghost readings from
                // `core.imedict` (`kuai -> 会`, `ji -> 给`) that `token_pinyin.json` excluded,
                // while keeping multi-char Stage-1 exact compounds (`会计`, `便宜`, `给予`) intact!
                let is_single_cjk = txt.chars().count() == 1
                    && txt.chars().all(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c));
                let all_in_vocab = !self.vocab.encode(txt, false).contains(&unk);
                if !ncands.is_empty()
                    && all_in_vocab
                    && (!*fallback_exact || (has_vowel_pinyin && is_single_cjk))
                {
                    continue;
                }
                (*fallback_chan, *fallback_exact)
            };
            to_score.push((txt.clone(), chan_cost, is_exact));
        }

        if !to_score.is_empty() {
            let bcfg = beam_decoder::BeamSearchConfig::default();
            let lower_raw = raw_input.to_ascii_lowercase();
            let is_single_syl = scheme == ShuangpinScheme::Full
                && !raw_input.contains('\'')
                && chime_phonetics::is_valid_syllable(&lower_raw);
            let eff_mode = if is_single_syl
                || (!left_context.trim().is_empty()
                    && raw_input.len() <= bcfg.contextual_short_phrase_max_bytes)
            {
                ScoringMode::OpenContextual
            } else {
                mode
            };
            let texts: Vec<String> = to_score.iter().map(|(t, _, _)| t.clone()).collect();
            let lps = self.score_candidates_exact_bayesian_with_pinyin(
                left_context,
                app_bundle_id,
                raw_input,
                scheme,
                &texts,
                eff_mode,
            );
            let mut extra_scored: Vec<NeuralBeamCandidate> = Vec::new();
            for ((txt, chan_cost, is_exact), lp) in to_score.into_iter().zip(lps) {
                if lp.is_finite() {
                    extra_scored.push(NeuralBeamCandidate {
                        text: txt,
                        score: lp + chan_cost,
                        lm_log_prob: lp,
                        channel_cost: chan_cost,
                        is_exact,
                        consumed_bytes: raw_input.len(),
                    });
                }
            }
            if !extra_scored.is_empty() {
                // Apply the same Cache-LM left-context repetition prior to Stage-1 proposals so
                // Route A and Stage-1 candidates compete on an identical Bayesian manifold!
                beam_decoder::apply_left_context_cache_bonus(left_context, &mut extra_scored);
                ncands.extend(extra_scored);
                ncands.sort_by(|a, b| b.score.total_cmp(&a.score));
                beam_decoder::apply_pronoun_symmetry(left_context, &mut ncands);
            }
        }
        ncands
    }

    /// Returns `true` if a mounted Tier-2 reranker would escalate for `cands` (zero GPU work).
    #[must_use]
    pub fn should_escalate_tier2(&self, cands: &[NeuralBeamCandidate]) -> bool {
        self.tier2
            .as_ref()
            .is_some_and(|t2| t2.should_escalate(cands))
    }

    /// Runs mounted Tier-2 reranking in place on `cands`. Returns `true` if Tier-2 ran.
    pub fn rerank_with_tier2(
        &mut self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        mode: ScoringMode,
        cands: &mut [NeuralBeamCandidate],
    ) -> bool {
        self.tier2
            .as_mut()
            .is_some_and(|t2| t2.rerank_candidates(left_context, raw_input, scheme, mode, cands))
    }

    /// Computes exact unnormalized Bayesian log-likelihoods `log P_LM(Y | C) (+ closure)` on the
    /// exact same `"。，"` / `left_context` manifold as [`Self::decode_constrained`], used to score
    /// exact-pinyin multi-character lexicon / `.imepack` / custom phrase hypotheses without any
    /// static unigram or bigram bias!
    pub fn score_candidates_exact_bayesian(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        self.score_candidates_exact_bayesian_with_pinyin(
            left_context,
            app_bundle_id,
            "",
            ShuangpinScheme::Full,
            candidate_texts,
            mode,
        )
    }

    /// Computes exact unnormalized Bayesian log-likelihoods `log P(Y | C, X) (+ closure)` matching
    /// both legacy text-LM and `pinyin_char_v1` Pinyin-conditioned bundles.
    pub fn score_candidates_exact_bayesian_with_pinyin(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let is_pc = self.is_pinyin_conditioned();
        let unk = self.vocab.unk_token;
        let prefix_ids = self.build_route_a_prefix_ids(left_context, raw_input, scheme);

        let lora_scales =
            self.model
                .compute_lora_scales(app_bundle_id, left_context, candidate_texts);

        if self
            .model
            .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales, &mut self.kv_cache)
            .is_err()
        {
            return vec![f32::NEG_INFINITY; candidate_texts.len()];
        }

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            valid_mask.push(valid);
            encoded.push(if valid { ids } else { Vec::new() });
        }

        let eos_slice = [self.vocab.bos_token];
        let (eff_closure_ids, eff_closure_weight): (&[u32], f32) = if is_pc {
            (&eos_slice, 1.0)
        } else {
            let w = match mode {
                ScoringMode::ClosedSentence => self.closure_weight,
                ScoringMode::OpenContextual | ScoringMode::BeamPrefixGuidance => 0.0,
            };
            (&self.closure_token_ids, w)
        };
        let Ok(joint_lps) = self.model.score_candidates_with_closure(
            &self.kv_cache,
            &encoded,
            &lora_scales,
            eff_closure_ids,
            eff_closure_weight,
        ) else {
            return vec![f32::NEG_INFINITY; candidate_texts.len()];
        };

        joint_lps
            .into_iter()
            .zip(valid_mask)
            .map(|(lp, ok)| if ok { lp } else { f32::NEG_INFINITY })
            .collect()
    }

    /// Number of mounted `Multi-LoRA` sidecar adapters.
    #[must_use]
    pub fn lora_count(&self) -> usize {
        self.model.lora_count()
    }

    /// Computes zero-meaned conditional log-likelihood bonuses `log P(cand | left_context)` on
    /// the device while mutating the owned prefix cache in place (zero locks!).
    pub fn score_candidates(&mut self, left_context: &str, candidate_texts: &[String]) -> Vec<f32> {
        self.score_candidates_with_app(left_context, "", candidate_texts)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses with dynamic `Multi-LoRA` routing
    /// conditioned on `(app_bundle_id, left_context, candidate_texts)`.
    pub fn score_candidates_with_app(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        self.score_candidates_with_mode(left_context, app_bundle_id, candidate_texts, false)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses, optionally disabling right-boundary
    /// punctuation closure when `open_prefix` is true (used for mid-sentence beam guidance).
    pub fn score_candidates_with_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        open_prefix: bool,
    ) -> Vec<f32> {
        let mode = if open_prefix {
            ScoringMode::BeamPrefixGuidance
        } else {
            ScoringMode::ClosedSentence
        };
        self.score_candidates_with_scoring_mode(left_context, app_bundle_id, candidate_texts, mode)
    }

    /// Computes zero-meaned conditional log-likelihood bonuses under an explicit [`ScoringMode`].
    #[allow(clippy::too_many_lines)]
    pub fn score_candidates_with_scoring_mode(
        &mut self,
        left_context: &str,
        app_bundle_id: &str,
        candidate_texts: &[String],
        mode: ScoringMode,
    ) -> Vec<f32> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let trimmed_ctx = left_context.trim();
        let has_left_ctx = !trimmed_ctx.is_empty();
        let unk = self.vocab.unk_token;

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut char_lens = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        let mut max_char_len = 0usize;
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let c_len = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            if valid && text.chars().any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c)) {
                max_char_len = max_char_len.max(c_len);
            }
            valid_mask.push(valid);
            char_lens.push(c_len);
            if valid {
                encoded.push(ids);
            } else {
                encoded.push(Vec::new());
            }
        }

        // For short 1-3 character standalone words with no left context (`zidao`, `gen`, `sihu`),
        // Stage-1 `core.imedict` already holds calibrated multi-corpus + 28-layer Qwen3 priors!
        let valid_count = valid_mask.iter().filter(|&&v| v).count();
        if valid_count < 2 || (!has_left_ctx && max_char_len <= 3) {
            return vec![0.0; candidate_texts.len()];
        }

        // Bound sliding context window to the trailing 96 characters and always anchor RoPE
        // position 0 with `"。"` so prefix-conditioned scoring shares the exact same positional
        // manifold as standalone scoring and `Qwen3-6L` distillation!
        let bounded_ctx: String = if has_left_ctx {
            let chars: Vec<char> = trimmed_ctx.chars().collect();
            let start = chars.len().saturating_sub(96);
            let slice: String = chars[start..].iter().collect();
            if slice.starts_with('。') {
                slice
            } else {
                format!("。{slice}")
            }
        } else {
            "。".to_string()
        };

        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }

        let lora_scales =
            self.model
                .compute_lora_scales(app_bundle_id, left_context, candidate_texts);

        // Candidate Longest Common Prefix (LCP) KV-Cache reuse: when all valid candidates share
        // the same character length and at least 1 common leading token (typical for long-sentence
        // homophone beams where only the last 2-3 chars diverge), prefill `left_context + LCP`
        // once at batch=1 and score only the diverging suffixes! Mathematically 100% exact.
        let (min_valid_clen, max_valid_clen, min_tok_len) = encoded
            .iter()
            .zip(char_lens.iter())
            .zip(valid_mask.iter())
            .filter(|&((_, _), &v)| v)
            .fold(
                (usize::MAX, 0usize, usize::MAX),
                |(min_c, max_c, min_t), ((ids, &clen), _)| {
                    (min_c.min(clen), max_c.max(clen), min_t.min(ids.len()))
                },
            );
        let lcp_len = if min_valid_clen == max_valid_clen && min_tok_len >= 2 {
            let max_lcp = min_tok_len - 1;
            let mut valid_iter = encoded
                .iter()
                .zip(valid_mask.iter())
                .filter_map(|(ids, &v)| v.then_some(ids.as_slice()));
            if let Some(first) = valid_iter.next() {
                let mut common = max_lcp;
                for other in valid_iter {
                    common = first[..common]
                        .iter()
                        .zip(other.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    if common == 0 {
                        break;
                    }
                }
                common
            } else {
                0
            }
        } else {
            0
        };

        let (effective_prefix, scoring_encoded): (Vec<u32>, Vec<Vec<u32>>) = if lcp_len > 0 {
            let first_valid = encoded
                .iter()
                .zip(valid_mask.iter())
                .find_map(|(ids, &v)| v.then_some(ids.as_slice()))
                .unwrap_or(&[]);
            let mut ext_prefix = Vec::with_capacity(prefix_ids.len() + lcp_len);
            ext_prefix.extend_from_slice(&prefix_ids);
            ext_prefix.extend_from_slice(&first_valid[..lcp_len]);
            let suffixes = encoded
                .iter()
                .zip(valid_mask.iter())
                .map(|(ids, &v)| {
                    if v {
                        ids[lcp_len..].to_vec()
                    } else {
                        Vec::new()
                    }
                })
                .collect();
            (ext_prefix, suffixes)
        } else {
            (prefix_ids, encoded.clone())
        };

        if self
            .model
            .ensure_prefix_cached_with_scales(&effective_prefix, &lora_scales, &mut self.kv_cache)
            .is_err()
        {
            return vec![0.0; candidate_texts.len()];
        }

        let eff_closure_weight = match mode {
            ScoringMode::ClosedSentence => self.closure_weight,
            ScoringMode::OpenContextual | ScoringMode::BeamPrefixGuidance => 0.0,
        };
        let Ok(joint_lps) = self.model.score_candidates_with_closure(
            &self.kv_cache,
            &scoring_encoded,
            &lora_scales,
            &self.closure_token_ids,
            eff_closure_weight,
        ) else {
            return vec![0.0; candidate_texts.len()];
        };

        // Lossless-CJK vocabularies (`>= 32K`, retaining 100% of all Qwen3 CJK BPE tokens) have
        // no pruned-word subword-split inflation, so `split_pen = 0.0`; compact pruned `< 32K`
        // vocabularies retain the `1.85` subword-compression compensation.
        let split_pen = if self.model.config().vocab_size >= 32_768 {
            0.0
        } else {
            1.85
        };
        let (norm_scores, mean_lp) = Self::normalize_with_bpe_compression_prior(
            joint_lps,
            &char_lens,
            &encoded,
            &valid_mask,
            valid_count,
            split_pen,
        );

        let eff_scale = match mode {
            ScoringMode::BeamPrefixGuidance => 0.42,
            ScoringMode::OpenContextual => 1.18,
            ScoringMode::ClosedSentence => {
                if has_left_ctx {
                    1.18
                } else {
                    self.weight_scale
                }
            }
        };

        norm_scores
            .into_iter()
            .zip(valid_mask)
            .map(|(lp, valid)| {
                if valid {
                    (lp - mean_lp) * eff_scale
                } else {
                    0.0
                }
            })
            .collect()
    }

    /// Computes exact length-normalized per-character mean log-probability
    /// (`log P(text | left_context) / char_len`) for variable-length candidate comparisons (e.g.
    /// perplexity-gated voice filler pruning). Returns `None` for empty or OOV candidates.
    pub fn score_mean_char_logprob(
        &mut self,
        left_context: &str,
        candidate_texts: &[String],
    ) -> Vec<Option<f32>> {
        if candidate_texts.is_empty() {
            return Vec::new();
        }
        let unk = self.vocab.unk_token;
        let trimmed_ctx = left_context.trim();
        let bounded_ctx: String = if trimmed_ctx.is_empty() {
            "。".to_string()
        } else {
            let chars: Vec<char> = trimmed_ctx.chars().collect();
            let start = chars.len().saturating_sub(96);
            let slice: String = chars[start..].iter().collect();
            if slice.starts_with('。') {
                slice
            } else {
                format!("。{slice}")
            }
        };

        let mut prefix_ids = self.vocab.encode(&bounded_ctx, false);
        prefix_ids.retain(|&id| id != unk);
        if prefix_ids.is_empty() {
            prefix_ids.push(self.vocab.bos_token);
        }

        let mut valid_mask = Vec::with_capacity(candidate_texts.len());
        let mut char_lens = Vec::with_capacity(candidate_texts.len());
        let mut encoded = Vec::with_capacity(candidate_texts.len());
        for text in candidate_texts {
            let ids = self.vocab.encode(text, false);
            let c_len = text.chars().filter(|c| !c.is_whitespace()).count().max(1);
            let valid = !ids.is_empty() && !ids.contains(&unk);
            valid_mask.push(valid);
            char_lens.push(c_len);
            encoded.push(if valid { ids } else { Vec::new() });
        }

        if !valid_mask.iter().any(|&v| v) {
            return vec![None; candidate_texts.len()];
        }

        let lora_scales = self
            .model
            .compute_lora_scales("", left_context, candidate_texts);
        if self
            .model
            .ensure_prefix_cached_with_scales(&prefix_ids, &lora_scales, &mut self.kv_cache)
            .is_err()
        {
            return vec![None; candidate_texts.len()];
        }

        let Ok(joint_lps) = self.model.score_candidates_with_closure(
            &self.kv_cache,
            &encoded,
            &lora_scales,
            &self.closure_token_ids,
            0.0,
        ) else {
            return vec![None; candidate_texts.len()];
        };

        joint_lps
            .into_iter()
            .zip(char_lens)
            .zip(valid_mask)
            .map(|((lp, c_len), valid)| {
                #[allow(clippy::cast_precision_loss)]
                if valid && lp.is_finite() {
                    Some(lp / (c_len as f32))
                } else {
                    None
                }
            })
            .collect()
    }

    fn normalize_with_bpe_compression_prior(
        joint_lps: Vec<f32>,
        char_lens: &[usize],
        encoded: &[Vec<u32>],
        valid_mask: &[bool],
        valid_count: usize,
        split_pen: f32,
    ) -> (Vec<f32>, f32) {
        #[allow(clippy::cast_precision_loss)]
        let mean_clen: f32 = char_lens
            .iter()
            .zip(valid_mask.iter())
            .filter_map(|(&c, &v)| v.then_some(c as f32))
            .sum::<f32>()
            / (valid_count as f32);
        #[allow(clippy::cast_precision_loss)]
        let min_tok_per_char: f32 = encoded
            .iter()
            .zip(char_lens.iter())
            .zip(valid_mask.iter())
            .filter_map(|((ids, &clen), &v)| {
                (v && clen >= 2).then_some((ids.len() as f32) / (clen as f32))
            })
            .fold(1.0_f32, f32::min);
        let norm_scores: Vec<f32> = joint_lps
            .into_iter()
            .zip(char_lens.iter())
            .zip(encoded.iter())
            .map(|((lp, &clen), ids)| {
                #[allow(clippy::cast_precision_loss)]
                let rel_denom = ((clen as f32) / mean_clen.max(1.0)).powf(0.42);
                #[allow(clippy::cast_precision_loss)]
                let extra_splits = if clen >= 2 {
                    ((ids.len() as f32) - min_tok_per_char * (clen as f32)).max(0.0)
                } else {
                    0.0
                };
                (lp - split_pen * extra_splits) / rel_denom
            })
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let mean_lp: f32 = norm_scores
            .iter()
            .zip(valid_mask.iter())
            .filter_map(|(&s, &v)| v.then_some(s))
            .sum::<f32>()
            / (valid_count as f32);
        (norm_scores, mean_lp)
    }

    /// Returns the loaded model configuration.
    #[must_use]
    pub fn config(&self) -> &ModelConfig {
        self.model.config()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Instantiates every generic backend test once per compiled-in engine. Adding a backend
    /// means adding one `#[cfg(feature = ...)] mod` arm below; no test body changes. The candle
    /// arm is added by the PR that lands `CandleLm` (the skeleton cannot pass these tests, and
    /// `--all-features` must stay green until then):
    ///
    /// ```text
    /// #[cfg(feature = "candle")]
    /// mod on_candle { $( #[test] fn $name() { super::$name::<chime_candle::CandleBackend>(); } )+ }
    /// ```
    macro_rules! backend_tests {
        ($($name:ident),+ $(,)?) => {
            mod on_ref {
                $( #[test] fn $name() { super::$name::<crate::ref_backend::RefBackend>(); } )+
            }
            #[cfg(chime_mlx)]
            mod on_mlx {
                $( #[test] fn $name() { super::$name::<chime_mlx::MlxBackend>(); } )+
            }
        };
    }

    fn should_load_safetensors_and_batch_score<B: NeuralBackend>() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")])
            .unwrap_or_else(|_| std::process::abort());

        let mut reranker =
            Reranker::<B>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());

        let cands = vec!["量化".to_string(), "亮化".to_string()];
        let scores1 = reranker.score_candidates("端侧模型", &cands);
        let scores2 = reranker.score_candidates("端侧模型", &cands);
        assert_eq!(scores1.len(), 2);
        assert!((scores1[0] - scores2[0]).abs() < 1e-4);
        assert!(
            scores1[0] > scores1[1],
            "trained pair 量化 should outscore 亮化: {scores1:?}"
        );
    }

    fn should_mount_multi_lora_sidecar_and_shift_scores_with_routing<B: NeuralBackend>() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("端侧", "量化")])
            .unwrap_or_else(|_| std::process::abort());

        let mut base_reranker =
            Reranker::<B>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
        let cands = vec!["量化".to_string(), "亮化".to_string()];
        let base_scores =
            base_reranker.score_candidates_with_app("端侧模型", "md.obsidian", &cands);

        // Synthesize a Rank-4 LoRA adapter across layer 0 `gate_proj`, `up_proj`, and `down_proj`
        // with the backend-neutral `safetensors` writer (no `mlx_rs::Array` in test code).
        let lora_path = dir.path().join("lora.safetensors");
        let inter = base_reranker.config().intermediate_size;
        let d = base_reranker.config().hidden_size;
        TinyModelBuilder::write_demo_lora(&lora_path, d, inter, 4)
            .unwrap_or_else(|_| std::process::abort());

        let spec = LoraMountSpec {
            id: "dev-test".to_string(),
            path: lora_path,
            scale: 2.0,
            routing: LoraRouting::Developer,
        };
        let mut lora_reranker = Reranker::<B>::load_dir_with_loras(dir.path(), &[spec])
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(lora_reranker.lora_count(), 1);

        let prose_scores =
            lora_reranker.score_candidates_with_app("端侧模型", "md.obsidian", &cands);
        let dev_scores =
            lora_reranker.score_candidates_with_app("端侧模型", "com.mitchellh.ghostty", &cands);
        assert!(
            (dev_scores[0] - base_scores[0]).abs() > 1e-4,
            "mounted LoRA should alter Metal log-probs: base={base_scores:?} dev={dev_scores:?}"
        );
        assert!(
            (dev_scores[0] - prose_scores[0]).abs() > 1e-5,
            "Developer routing should apply stronger weight in Ghostty than Obsidian"
        );
    }

    fn batched_candidate_scoring_matches_individual_and_poetic_cadence_routing<B: NeuralBackend>() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "使用"), ("使用", "模型")])
            .unwrap_or_else(|_| std::process::abort());
        let reranker =
            Reranker::<B>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
        let mut cache = PrefixCacheOf::<B>::default();
        reranker
            .model
            .ensure_prefix_cached(&[0, 2, 3], &mut cache)
            .unwrap_or_else(|_| std::process::abort());

        let batch = vec![vec![2_u32], vec![2, 3], vec![3, 2, 3, 2]];
        let batched_lps = reranker
            .model
            .score_candidates_joint_lps(&cache, &batch)
            .unwrap_or_else(|_| std::process::abort());
        for (idx, single) in batch.iter().enumerate() {
            let solo = reranker
                .model
                .score_candidates_joint_lps(&cache, std::slice::from_ref(single))
                .unwrap_or_else(|_| std::process::abort());
            assert!(
                (batched_lps[idx] - solo[0]).abs() < 5e-3,
                "batched score {} != solo {} at idx {idx}",
                batched_lps[idx],
                solo[0]
            );
        }

        // Verify 5/7-char poetic cadence routing vs colloquial modern Mandarin
        let poem_scale = LoraRouting::Classical.effective_scale(
            1.0,
            "md.obsidian",
            "空山新雨后，",
            &["天气晚来秋".to_string()],
        );
        let colloq_scale = LoraRouting::Classical.effective_scale(
            1.0,
            "md.obsidian",
            "今天吃什么，",
            &["火锅".to_string()],
        );
        assert!(
            poem_scale >= 0.70,
            "expected poetic cadence activation, got {poem_scale}"
        );
        assert!(
            colloq_scale.abs() < 1e-6,
            "expected 0.0 on colloquial prose, got {colloq_scale}"
        );
    }

    #[allow(clippy::too_many_lines)]
    fn route_a_constrained_beam_and_incremental_kv_cache<B: NeuralBackend>() {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "使用"), ("使用", "模型")])
            .unwrap_or_else(|_| std::process::abort());

        let vocab_bytes =
            std::fs::read(dir.path().join("vocab.json")).unwrap_or_else(|_| std::process::abort());
        let vocab_tokens: Vec<String> =
            serde_json::from_slice(&vocab_bytes).unwrap_or_else(|_| std::process::abort());
        let tid_of = |s: &str| -> u32 {
            u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap_or(0)).unwrap_or(0)
        };
        let tp_json = serde_json::json!({
            "vocab_size": vocab_tokens.len(),
            "cjk": [
                [tid_of("今天"), [["jin", "tian"]]],
                [tid_of("使用"), [["shi", "yong"]]],
                [tid_of("模型"), [["mo", "xing"]]],
                [tid_of("端侧"), [["duan", "ce"]]],
                [tid_of("量化"), [["liang", "hua"]]],
                [tid_of("亮化"), [["liang", "hua"]]]
            ],
            "trad": [],
            "en": [],
            "en_multi": []
        });
        std::fs::write(
            dir.path().join("token_pinyin.json"),
            serde_json::to_string(&tp_json).unwrap_or_else(|_| std::process::abort()),
        )
        .unwrap_or_else(|_| std::process::abort());

        let mut slm_fresh =
            Reranker::<B>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
        assert!(slm_fresh.has_constrained_decoder());

        let fresh = slm_fresh.decode_constrained(
            "",
            "md.obsidian",
            "jintianshiyongmoxing",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            true,
            ScoringMode::ClosedSentence,
            6,
        );
        assert!(
            fresh.first().is_some_and(|c| c.text == "今天使用模型"),
            "Route A should decode trained sequence: {fresh:?}"
        );

        // Incremental keystroke path (`jintianshiyongmo` -> `jintianshiyongmoxing`) must match
        // fresh decode via `RouteABeamCache`!
        let mut slm_inc =
            Reranker::<B>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
        let _prefix = slm_inc.decode_constrained(
            "",
            "md.obsidian",
            "jintianshiyongmo",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            true,
            ScoringMode::ClosedSentence,
            6,
        );
        let inc = slm_inc.decode_constrained(
            "",
            "md.obsidian",
            "jintianshiyongmoxing",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            true,
            ScoringMode::ClosedSentence,
            6,
        );
        assert_eq!(inc.first().map(|c| c.text.as_str()), Some("今天使用模型"));
        assert!(
            (inc[0].score - fresh[0].score).abs() < 5e-3,
            "incremental RouteABeamCache score {} != fresh {}",
            inc[0].score,
            fresh[0].score
        );

        // Divergent sentence sharing a >6-byte prefix (`jintianshi...`) must never be corrupted by
        // `RouteABeamCache` (regression guard for `feikuaidesudu...` -> `feikuaidipaoxiang...`).
        let diverged = slm_inc.decode_constrained(
            "",
            "md.obsidian",
            "jintianshiyongduance",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            true,
            ScoringMode::ClosedSentence,
            6,
        );
        let diverged_fresh = slm_fresh.decode_constrained(
            "",
            "md.obsidian",
            "jintianshiyongduance",
            ShuangpinScheme::Full,
            FuzzyConfig::default(),
            true,
            ScoringMode::ClosedSentence,
            6,
        );
        assert_eq!(
            diverged.first().map(|c| c.text.as_str()),
            Some("今天使用端侧"),
            "divergent prefix decode should not lose cross-boundary prefix tokens"
        );
        assert_eq!(
            diverged.first().map(|c| c.text.as_str()),
            diverged_fresh.first().map(|c| c.text.as_str()),
            "divergent prefix decode diverged from fresh decode"
        );
        assert!(
            (diverged[0].score - diverged_fresh[0].score).abs() < 5e-3,
            "divergent prefix score {} != fresh {}",
            diverged[0].score,
            diverged_fresh[0].score
        );
    }

    fn smart_punct_and_eagle_ghost_on_real_bundle<B: NeuralBackend>() {
        // The reference backend is dense-f32 only and cannot load the quantized production bundle.
        if B::KIND == chime_nn::BackendKind::Reference {
            return;
        }
        let model_dir =
            std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../dist/base_neural");
        if !model_dir
            .join("smart_punct_head_fp16.safetensors")
            .is_file()
            || !model_dir.join("eagle_ghost.safetensors").is_file()
        {
            return;
        }
        let slm = Reranker::<B>::load_dir(&model_dir).unwrap_or_else(|_| std::process::abort());
        assert!(slm.has_smart_punct());
        assert!(slm.has_eagle_ghost());

        // 1. Expressive question mark via SmartPunctHead (`你明天下午有空吗` -> `？`)
        let q = slm.predict_post_commit_ghost("你明天下午有空吗", true, true);
        assert_eq!(
            q.as_deref(),
            Some("？"),
            "expected SmartPunct question mark for interrogative sentence, got {q:?}"
        );

        // 2. Clause pause via SmartPunctHead when EAGLE disabled (`如果明天不下雨的话` -> `，`)
        let comma = slm.predict_post_commit_ghost("如果明天不下雨的话", false, true);
        assert_eq!(
            comma.as_deref(),
            Some("，"),
            "expected SmartPunct comma pause, got {comma:?}"
        );

        // 3. Never double-punctuate when left_context already ends with punctuation
        assert_eq!(
            slm.predict_post_commit_ghost("你明天下午有空吗？", true, true),
            None
        );

        // 4. EAGLE-1L 4-bit draft produces crisp anti-repetition phrase (`周末有空的话我们一起` ->
        //    `出去玩`)
        let draft = slm.predict_post_commit_ghost("周末有空的话我们一起", true, false);
        assert_eq!(
            draft.as_deref(),
            Some("出去玩"),
            "expected clean anti-repetition EAGLE-1L phrase, got {draft:?}"
        );
    }

    /// Side-by-side A/B: the same bundle, the same inputs, two backends in ONE test binary.
    /// This is the pattern the conformance suite uses (`RefBackend` vs `MlxBackend` today,
    /// `MlxBackend` vs `CandleBackend` tomorrow).
    #[cfg(chime_mlx)]
    #[test]
    fn ab_ref_vs_mlx_scores_and_route_a_match() {
        use crate::ref_backend::RefBackend;
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        TinyModelBuilder::write_demo_bundle(dir.path(), &[("今天", "使用"), ("使用", "模型")])
            .unwrap_or_else(|_| std::process::abort());
        let vocab_tokens: Vec<String> = serde_json::from_slice(
            &std::fs::read(dir.path().join("vocab.json")).unwrap_or_else(|_| std::process::abort()),
        )
        .unwrap_or_else(|_| std::process::abort());
        let tid = |s: &str| {
            u32::try_from(vocab_tokens.iter().position(|t| t == s).unwrap_or(0)).unwrap_or(0)
        };
        let tp = serde_json::json!({
            "vocab_size": vocab_tokens.len(),
            "cjk": [[tid("今天"), [["jin", "tian"]]], [tid("使用"), [["shi", "yong"]]], [tid("模型"), [["mo", "xing"]]]],
            "trad": [], "en": [], "en_multi": []
        });
        std::fs::write(dir.path().join("token_pinyin.json"), tp.to_string())
            .unwrap_or_else(|_| std::process::abort());

        let mut a =
            Reranker::<RefBackend>::load_dir(dir.path()).unwrap_or_else(|_| std::process::abort());
        let mut b = Reranker::<chime_mlx::MlxBackend>::load_dir(dir.path())
            .unwrap_or_else(|_| std::process::abort());

        let cands: Vec<String> = ["今天", "使用", "模型"]
            .iter()
            .map(ToString::to_string)
            .collect();
        let (sa, sb) = (
            a.score_candidates("今天使用", &cands),
            b.score_candidates("今天使用", &cands),
        );
        for (x, y) in sa.iter().zip(&sb) {
            assert!(
                (x - y).abs() < 1e-3,
                "score_candidates ref={sa:?} mlx={sb:?}"
            );
        }
        let run = |r: &mut dyn FnMut() -> Vec<NeuralBeamCandidate>| r();
        let ra = run(&mut || {
            a.decode_constrained(
                "",
                "",
                "jintianshiyongmoxing",
                ShuangpinScheme::Full,
                FuzzyConfig::default(),
                true,
                ScoringMode::ClosedSentence,
                6,
            )
        });
        let rb = run(&mut || {
            b.decode_constrained(
                "",
                "",
                "jintianshiyongmoxing",
                ShuangpinScheme::Full,
                FuzzyConfig::default(),
                true,
                ScoringMode::ClosedSentence,
                6,
            )
        });
        assert_eq!(
            ra.first().map(|c| c.text.as_str()),
            rb.first().map(|c| c.text.as_str())
        );
        assert!(
            (ra[0].score - rb[0].score).abs() < 5e-3,
            "route-a score ref={} mlx={}",
            ra[0].score,
            rb[0].score
        );
        assert_eq!(
            ra.len(),
            rb.len(),
            "candidate list length ref={} mlx={}",
            ra.len(),
            rb.len()
        );
    }

    #[test]
    fn visit_backend_runs_the_task_on_the_requested_engine_and_rejects_missing_ones() {
        struct KindOf;
        impl BackendVisitor for KindOf {
            type Out = chime_nn::BackendKind;

            fn visit<B: NeuralBackend>(self) -> chime_nn::BackendKind {
                B::KIND
            }
        }
        assert_eq!(
            visit_backend(chime_nn::BackendKind::Reference, KindOf).ok(),
            Some(chime_nn::BackendKind::Reference)
        );
        #[cfg(not(feature = "candle"))]
        assert!(visit_backend(chime_nn::BackendKind::Candle, KindOf).is_err());
    }

    /// Documents and enforces the `DefaultBackend` selection rule: `mlx` while it is compiled in,
    /// otherwise `candle`.
    #[cfg(any(chime_mlx, feature = "candle"))]
    #[test]
    fn default_backend_is_mlx_while_compiled_in_else_candle() {
        use chime_nn::{Backend, BackendKind};
        let want = if cfg!(chime_mlx) {
            BackendKind::Mlx
        } else {
            BackendKind::Candle
        };
        assert_eq!(<DefaultBackend as Backend>::KIND, want);
    }

    backend_tests!(
        should_load_safetensors_and_batch_score,
        should_mount_multi_lora_sidecar_and_shift_scores_with_routing,
        batched_candidate_scoring_matches_individual_and_poetic_cadence_routing,
        route_a_constrained_beam_and_incremental_kv_cache,
        smart_punct_and_eagle_ghost_on_real_bundle,
    );
}
