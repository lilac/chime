//! 100% offline selected-text voice rewrite engine (`chime-rewrite`), generic over the compute
//! backend (MLX Metal or candle).
//!
//! Provides:
//! - [`classify_selection_intent`]: deterministic `< 0.2 ms` router distinguishing spoken Zh/En
//!   rewrite instructions from direct typo/phrase replacements.
//! - [`build_qwen3_chatml_prompt`], [`strip_conversational_wrapper`], [`has_repetition_loop`], and
//!   [`compute_max_tokens`]: Qwen3 Instruct `/no_think` prompting and safety guards.
//! - [`Qwen3RewriteModel`]: pure-Rust MLX Metal Qwen3 Instruct generator reusing `chime-mlx`
//!   primitives (fused `Linear`, `Embedding`, `ChunkedKvCache`, `ByteLevelBpe`,
//!   `configure_metallib`).
//! - [`run_worker_main`]: isolated `Chime --rewrite-worker` NDJSON subprocess with immediate atomic
//!   cancellation and 60-second idle auto-exit.

#![forbid(unsafe_code)]
// Builds without the MLX engine (backend-free shared-logic tests, candle-only skeleton builds)
// leave the helpers that only the MLX engine consumes unused; the candle engines will use them.
#![cfg_attr(
    not(chime_mlx),
    allow(dead_code, unused_variables, clippy::needless_pass_by_value)
)]

pub mod backend;
#[cfg(feature = "candle")]
mod candle;
pub mod error;
pub mod intent;
#[cfg(chime_mlx)]
mod mlx_impl;
#[cfg(chime_mlx)]
mod mlx_lm;
pub mod model;
pub mod prompt;
#[cfg(test)]
mod testing;
pub mod worker;

pub use backend::{ChatLm, RewriteBackend};
pub use error::RewriteError;
pub use intent::{SelectionIntent, classify_selection_intent};
pub use model::{
    EosTokenIds, Qwen3Config, Qwen3RewriteModel, RewriteGenerationResult, RewriteQuantConfig,
    RewriteTokenizer, SamplingConfig, sample_from_host_logits,
};
pub use prompt::{
    FollowUpTurn, REWRITE_SYSTEM_PROMPT, build_qwen3_chatml_prompt, compute_max_tokens,
    has_repetition_loop, strip_conversational_wrapper,
};
pub use worker::{
    DEFAULT_IDLE_EXIT_SECS, InboundRewriteCommand, OutboundRewriteEvent, run_worker_main_with,
};

/// The backend behind the non-generic convenience API: `mlx` while it is compiled in, else
/// `candle` (see `chime_neural::DefaultBackend`; the three crates must agree).
#[cfg(chime_mlx)]
pub type DefaultBackend = chime_mlx::MlxBackend;
/// The backend behind the non-generic convenience API.
#[cfg(all(feature = "candle", not(chime_mlx)))]
pub type DefaultBackend = chime_candle::CandleBackend;

/// Source-compatible alias: the rewrite model on the build's [`DefaultBackend`].
#[cfg(any(chime_mlx, feature = "candle"))]
pub type DefaultRewriteModel = Qwen3RewriteModel<DefaultBackend>;

/// Runs the isolated `Chime --rewrite-worker` loop on the build's [`DefaultBackend`].
#[cfg(any(chime_mlx, feature = "candle"))]
#[must_use]
pub fn run_worker_main() -> i32 {
    run_worker_main_with::<DefaultBackend>()
}
