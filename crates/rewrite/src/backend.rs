//! The compute-backend seam of `chime-rewrite`.
//!
//! The streaming generation loop (prompt assembly, repetition guard, UTF-8 delta chunking,
//! cancellation, wrapper stripping, host-side nucleus sampling) is written once in `model.rs`.
//! A backend only supplies the causal decoder forward over a chunked KV cache and a way to pick
//! the next token from its logits.

use std::{fmt::Debug, path::Path};

use chime_nn::Backend;

use crate::{
    RewriteError,
    model::{Qwen3Config, SamplingConfig},
};

/// Aggregates the engine types of one compute backend.
pub trait RewriteBackend: Backend {
    /// Qwen3 Instruct decoder (dense or affine-quantized, optional fused rewrite `LoRA`).
    type Lm: ChatLm;
}

/// Causal Qwen3 Instruct decoder with a per-request KV cache.
pub trait ChatLm: Sized + Debug {
    /// Per-layer growing KV cache for one generation request.
    type Kv;
    /// Opaque last-position logits `[vocab_size]` produced by [`Self::forward_tokens`].
    type Logits;

    /// Loads weights from `model_dir` (single or sharded `model.safetensors`, optional
    /// `rewrite_lora.safetensors`), validating tensor shapes against `cfg`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if a tensor is missing or the device runtime fails.
    fn load(model_dir: &Path, cfg: &Qwen3Config) -> Result<Self, RewriteError>;

    /// A fresh empty KV cache (one entry per decoder layer).
    fn new_kv(&self) -> Self::Kv;

    /// Runs `tokens` after the cached positions and returns the last position's logits.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] on device failure.
    fn forward_tokens(
        &self,
        tokens: &[i32],
        kv: &mut Self::Kv,
    ) -> Result<Self::Logits, RewriteError>;

    /// Picks the next token: greedy argmax for `temperature <= 1e-5` (device side, so only a
    /// scalar crosses back), otherwise host-side nucleus sampling via
    /// [`crate::model::sample_from_host_logits`] over the logits read back as `f32`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] on device failure.
    fn sample_next(
        &self,
        logits: &Self::Logits,
        sampling: &SamplingConfig,
        rng_state: &mut u64,
    ) -> Result<u32, RewriteError>;
}
