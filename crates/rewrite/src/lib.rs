//! 100% offline Apple Silicon Native Metal 3.1 selected-text voice rewrite engine
//! (`chime-rewrite`).
//!
//! Provides:
//! - [`classify_selection_intent`]: deterministic `< 0.2 ms` router distinguishing spoken Zh/En
//!   rewrite instructions from direct typo/phrase replacements.
//! - [`build_qwen3_chatml_prompt`], [`strip_conversational_wrapper`], [`has_repetition_loop`], and
//!   [`compute_max_tokens`]: Qwen3 Instruct `/no_think` prompting and safety guards.
//! - [`Qwen3RewriteModel`]: pure-Rust Native Metal 3.1 Qwen3 Instruct generator powered by
//!   `chime-metal` primitives (fused `Linear`, `Embedding`, `ChunkedKvCache`, `ByteLevelBpe`,
//!   `configure_metallib`).
//! - [`run_worker_main`]: isolated `Chime --rewrite-worker` NDJSON subprocess with immediate atomic
//!   cancellation and 60-second idle auto-exit.

#![forbid(unsafe_code)]

pub mod error;
pub mod intent;
pub mod model;
pub mod prompt;
pub mod worker;

pub use error::RewriteError;
pub use intent::{SelectionIntent, classify_selection_intent};
pub use model::{
    EosTokenIds, Qwen3Config, Qwen3RewriteModel, RewriteGenerationResult, RewriteQuantConfig,
    RewriteTokenizer, SamplingConfig, VoiceRepairDecision,
};
pub use prompt::{
    FollowUpTurn, REWRITE_SYSTEM_PROMPT, SELECTION_INTENT_INSTRUCTION,
    VOICE_SELF_REPAIR_INSTRUCTION, VOICE_UNIFIED_POLISH_INSTRUCTION,
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION, build_qwen3_chatml_prompt, compute_max_tokens,
    format_selection_intent_input, format_voice_self_repair_input,
    format_voice_unified_polish_input, format_voice_unified_polish_input_with_history,
    has_repetition_loop, strip_conversational_wrapper,
};
pub use worker::{
    DEFAULT_IDLE_EXIT_SECS, InboundRewriteCommand, OutboundRewriteEvent, VoiceRepairRpcRequest,
    VoiceRepairRpcResponse, default_repair_socket_path, run_worker_main,
    run_worker_main_with_idle_timeout, try_remote_selection_intent_gate,
    try_remote_voice_repair_gate, try_remote_voice_unified_polish,
    try_remote_voice_unified_polish_with_history, try_remote_voice_unified_prepolish_with_history,
};
