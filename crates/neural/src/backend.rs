//! The compute-backend seam of `chime-neural`.
//!
//! Everything above this file (Route-A beam search, `Reranker`, Tier-2, the actor worker) is
//! written once, generic over [`NeuralBackend`] and monomorphized per backend. Everything below it
//! (`MlxTransformer`, `CandleTransformer`, ...) is free to use its own tensor type, fused kernels
//! and caching strategy: **no tensor type, dtype or op crosses this boundary**.
//!
//! Granularity rule: a method belongs in these traits if (a) shared logic calls it, and (b) its
//! inputs and outputs are host values (`&[u32]`, `&[f32]`, `Vec<f32>`, `String`) or opaque
//! associated types the shared code only stores, clones and hands back.

use std::{fmt::Debug, path::Path};

use chime_nn::Backend;

use crate::{
    ModelConfig, NeuralError,
    lora::{LoraAdapterInfo, LoraMountSpec, compute_lora_scales},
};

/// Self-attention masking mode (moved verbatim from `mlx_backend.rs`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMask {
    /// Standard autoregressive causal mask (`step_len > 1`).
    Causal,
    /// Full bidirectional unmasked self-attention (used by `BidirListwiseJudge` cross-encoders).
    Bidirectional,
}

/// Seven output classes predicted by the smart-punctuation head (moved from `mlx_backend.rs`).
pub const SMART_PUNCT_LABELS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];

/// Aggregates every neural engine type of one compute backend. Implemented for the zero-sized
/// marker of each backend (`chime_mlx::MlxBackend`, `chime_candle::CandleBackend`).
pub trait NeuralBackend: Backend {
    /// Causal Qwen3-architecture LM: Tier-1 SNLM reranker *and* Tier-2 Qwen3-Base.
    type Lm: CausalLm;
    /// Optional 7-class post-commit punctuation head (`smart_punct_head_fp16.safetensors`).
    type SmartPunct: SmartPunct<Self::Lm>;
    /// Optional EAGLE ghost-Tab draft head (`eagle_ghost.safetensors`).
    type Eagle: GhostDrafter<Self::Lm>;
    /// Bidirectional listwise Tier-2 judge (`score_head.*` + bidirectional backbone).
    type Judge: ListwiseJudge;
}

/// Shorthand for the prefix-cache type of a backend's LM.
pub type PrefixCacheOf<B> = <<B as NeuralBackend>::Lm as CausalLm>::PrefixCache;
/// Shorthand for the per-beam KV handle type of a backend's LM.
pub type BeamKvOf<B> = <<B as NeuralBackend>::Lm as CausalLm>::BeamKv;

/// Persistent prefix state: prefilled KV tensors plus the next-token log-probability vector.
pub trait PrefixCache: Default + Debug {
    /// Cheap per-beam KV handle sharing this cache's tensors (see [`CausalLm::BeamKv`]).
    type BeamKv;

    /// `log P(token | cached prefix)` over the whole vocabulary (`[vocab_size]`), host side.
    /// Empty until the first successful `ensure_prefix_cached_with_scales`.
    fn next_token_log_probs(&self) -> &[f32];

    /// Zero-copy root handle sharing the prefilled prefix KV tensors.
    fn to_beam_kv(&self) -> Self::BeamKv;
}

/// Causal Qwen3/Qwen2.5-architecture language model with prefix cache, per-beam KV and
/// rank-concatenated multi-LoRA.
///
/// # Contract (identical for every backend, enforced by the conformance suite)
///
/// * `BeamKv::clone` is O(layers) reference-count bumps: it must never copy device memory. Beam
///   search clones KV handles on every hypothesis expansion
///   (`beam_decoder.rs:629,1310,1676,1828,1948,2006`).
/// * `step_beams_gather_lps` must accept parents of *different* `seq_len` (heterogeneous beams) and
///   returns, per parent, `log P(allowed[j] | parent, step_token)` row-major `[B * M]` plus child
///   KV handles with `seq_len = parent.seq_len + 1`.
/// * Log-probabilities are natural-log, `f32`, exact (`logits - logsumexp`) unless
///   `ModelConfig::snlm_log_z` is set, in which case `logit - C` (self-normalizing head).
pub trait CausalLm: Sized + Debug {
    /// Persistent prefix KV + next-token log-probs.
    type PrefixCache: PrefixCache<BeamKv = Self::BeamKv>;
    /// Owned per-beam KV state, cheap to clone (reference counted tensors).
    type BeamKv: Clone + Debug;
    /// Opaque hidden-state tensor `[1, L, D]` produced by [`Self::forward_hidden_sequence`] and
    /// consumed only by [`SmartPunct`] / [`GhostDrafter`] heads. Shared code never inspects it.
    type Hidden;

    /// Loads `model.safetensors` (MLX-affine quantized, FP16 or F32) onto the backend device.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a tensor is missing or the device runtime fails.
    fn load_file(cfg: &ModelConfig, st_path: &Path) -> Result<Self, NeuralError>;

    /// Loads either a single `model.safetensors` or sharded `model.safetensors.index.json`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading fails.
    fn load_dir(cfg: &ModelConfig, model_dir: &Path) -> Result<Self, NeuralError>;

    /// Hot-mounts a `lora.safetensors` low-rank adapter next to the frozen base weights.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if the adapter is incompatible with the base model.
    fn mount_lora(&mut self, spec: &LoraMountSpec) -> Result<(), NeuralError>;

    /// Model hyperparameters.
    fn config(&self) -> &ModelConfig;

    /// Routing metadata of the mounted adapters, in mount order (tensors stay private).
    fn lora_adapters(&self) -> impl ExactSizeIterator<Item = LoraAdapterInfo<'_>>;

    /// Number of mounted adapters.
    fn lora_count(&self) -> usize {
        self.lora_adapters().len()
    }

    /// Simplex-bounded per-adapter effective scales (shared algorithm, see
    /// [`crate::lora::compute_lora_scales`]).
    fn compute_lora_scales(
        &self,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        compute_lora_scales(
            self.lora_adapters(),
            app_bundle_id,
            left_context,
            candidate_texts,
        )
    }

    /// Incrementally prefills `prefix_ids` under explicit `lora_scales`, reusing cached KV when
    /// the leading tokens *and* the rounded `LoRA` signature (`round(s * 1000)`) match.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut Self::PrefixCache,
    ) -> Result<(), NeuralError>;

    /// Same as above with each mounted adapter's default `base_scale`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn ensure_prefix_cached(
        &self,
        prefix_ids: &[u32],
        cache: &mut Self::PrefixCache,
    ) -> Result<(), NeuralError> {
        let default_scales: Vec<f32> = self.lora_adapters().map(|a| a.base_scale).collect();
        self.ensure_prefix_cached_with_scales(prefix_ids, &default_scales, cache)
    }

    /// Batched exact joint log-likelihoods of `cands` after the cached prefix, plus
    /// `closure_weight * clamp(logsumexp_p log P(p | ...), -9.5, 0)` when `closure_token_ids` is
    /// non-empty and `closure_weight > 0`. One result per candidate.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn score_candidates_with_closure(
        &self,
        cache: &Self::PrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError>;

    /// `score_candidates_with_closure` without closure, using each adapter's `base_scale`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn score_candidates_joint_lps(
        &self,
        cache: &Self::PrefixCache,
        cands: &[Vec<u32>],
    ) -> Result<Vec<f32>, NeuralError> {
        let default_scales: Vec<f32> = self.lora_adapters().map(|a| a.base_scale).collect();
        self.score_candidates_with_closure(cache, cands, &default_scales, &[], 0.0)
    }

    /// Advances `B` beams by one token each in a single batched forward pass (parents may have
    /// heterogeneous `seq_len`). Returns `(lps [B * M] row-major over parents then
    /// allowed ids, child KV handles)`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn step_beams_gather_lps(
        &self,
        beam_parents: &[&Self::BeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<Self::BeamKv>), NeuralError>;

    /// Like [`Self::step_beams_gather_lps`] but never materializes child KV (closure scoring).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn step_beams_gather_lps_no_kv(
        &self,
        beam_parents: &[&Self::BeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError>;

    /// Causal forward over `tokens`, returning final-RMS-normalized hidden states `[1, L, D]`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if `tokens` is empty or a device kernel fails.
    fn forward_hidden_sequence(&self, tokens: &[u32]) -> Result<Self::Hidden, NeuralError>;
}

/// 2-layer MLP head predicting the post-commit punctuation class.
pub trait SmartPunct<M: CausalLm>: Sized + Debug {
    /// Loads `smart_punct_head_fp16.safetensors` / `smart_punct_v2_fp16.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading or tensor shapes fail.
    fn load_safetensors(path: &Path) -> Result<Self, NeuralError>;

    /// Predicts `(class_idx, softmax_prob)` from the **last position** of `h_seq` (`[1, L, D]`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn predict_last(&self, h_seq: &M::Hidden) -> Result<(usize, f32), NeuralError>;
}

/// EAGLE 1L/2L draft head producing a short anti-repetition phrase continuation.
pub trait GhostDrafter<M: CausalLm>: Sized + Debug {
    /// Loads `eagle_ghost.safetensors` (+ optional `eagle_config.json`) from `model_dir`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading or weight fusion fails.
    fn load_dir(model_dir: &Path, base_cfg: &ModelConfig) -> Result<Self, NeuralError>;

    /// Drafts a `2..=10` char continuation off `h_seq`, or `None` below the confidence gates.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn draft_phrase(
        &self,
        backbone: &M,
        prompt_ids: &[u32],
        h_seq: &M::Hidden,
        vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError>;
}

/// Bidirectional listwise Tier-2 judge: one unmasked forward over
/// `[bos] ctx |keys |1:cand1 |2:cand2 ...` and an MLP score head read at the marker positions.
pub trait ListwiseJudge: Sized + Debug {
    /// Loads the judge bundle if `model_dir` contains one (`score_head.0.weight` present),
    /// `Ok(None)` for a plain causal Tier-2 bundle. Detection must be header-only
    /// (`chime_nn::st_header::has_tensor`), never a full tensor load.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if the bundle is a judge but fails to load.
    fn try_load(model_dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>, NeuralError>;

    /// Raw (uncentered) scores at each `markers[i]` token position of `ids`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if a device kernel fails.
    fn score_markers(&self, ids: &[u32], markers: &[usize]) -> Result<Vec<f32>, NeuralError>;
}
