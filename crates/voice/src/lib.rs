//! 100% offline `Qwen3-ASR-0.6B` voice dictation engine (MLX Metal or candle) and isolated
//! worker protocol for Chime. Everything above the [`AsrDevice`] / [`TaggerNet`] seam is written
//! once, generic over the compute backend.
//!
//! Architecture (`clade:DES-358`):
//! - Reuses Chime's existing `mlx-rs 0.34` Metal runtime with zero third-party `.dylib` bundles.
//! - Runs inference inside the same binary invoked with `--voice-worker`, keeping `.app` bundle
//!   growth near zero while reclaiming 100% of Metal unified memory after idle exit.
//! - Supports native punctuation, ITN, bilingual ZH/EN code-switching, streaming live preview, and
//!   read-only personal-entity system prompt biasing.

#![forbid(unsafe_code)]
// Builds without the MLX engine (backend-free shared-logic tests, candle-only skeleton builds)
// leave the helpers that only the MLX engine consumes unused; the candle engines will use them.
#![cfg_attr(
    not(chime_mlx),
    allow(dead_code, unused_variables, clippy::needless_pass_by_value)
)]

mod backend;
#[cfg(feature = "candle")]
mod candle;
mod deliver_hygiene;
mod edit_tagger;
#[cfg(chime_mlx)]
mod edit_tagger_mlx;
mod engine;
mod error;
pub mod host_mel;
mod mel;
#[cfg(chime_mlx)]
mod mel_mlx;
#[cfg(chime_mlx)]
mod mlx_impl;
#[cfg(chime_mlx)]
mod model;
mod model_config;
mod phonetic_rag;
mod postprocess;
mod protocol;
mod session;
mod spec_decode;
#[cfg(test)]
mod testing;
mod tokenizer;
mod vad;
mod worker;

#[cfg(chime_mlx)]
pub use crate::mel_mlx::WhisperMelExtractor;
pub use crate::{
    backend::{
        AsrDevice, AsrLoadInfo, AudioCache, AudioCacheOf, DecodeOut, TagHeads, TaggerNet,
        VoiceBackend,
    },
    edit_tagger::{EditTagDecision, EditTagger, reconstruct_from_tags, split_edit_atoms},
    engine::{AsrEngine, AsrStreamCache},
    error::VoiceError,
    mel::{HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, compute_level, has_speech_energy},
    model_config::{
        AudioTowerConfig, PreviewCancel, TextDecoderConfig, VoiceModelConfig, VoiceQuantConfig,
    },
    phonetic_rag::{PackDictRag, PhoneticMemoryIndex, normalize_fuzzy_syllable},
    postprocess::{VoiceOutputStyle, clean_transcript, clean_transcript_with_style},
    protocol::{HostMsg, VoiceDebugTrace, WorkerMsg},
    session::{StartSessionRequest, VoiceCoordinator, VoiceSnapshot, VoiceState},
    tokenizer::{Qwen3Tokenizer, parse_asr_output},
    vad::{CausalMelVad, VadFrame, VadStreamState, VadTrimStats, discover_vad_model_path},
    worker::{DEFAULT_IDLE_EXIT_SECS, deliver_single_utterance, run_stdio_worker_with},
};

/// The backend behind the non-generic convenience aliases: `mlx` while it is compiled in, else
/// `candle` (see `chime_neural::DefaultBackend`; the three crates must agree).
#[cfg(chime_mlx)]
pub type DefaultBackend = chime_mlx::MlxBackend;
/// The backend behind the non-generic convenience aliases.
#[cfg(all(feature = "candle", not(chime_mlx)))]
pub type DefaultBackend = chime_candle::CandleBackend;

/// Source-compatible alias: the ASR engine on the build's [`DefaultBackend`].
#[cfg(any(chime_mlx, feature = "candle"))]
pub type Qwen3AsrEngine = AsrEngine<DefaultBackend>;
/// Source-compatible alias: the streaming cache of [`Qwen3AsrEngine`].
#[cfg(any(chime_mlx, feature = "candle"))]
pub type StreamCache = AsrStreamCache<DefaultBackend>;
/// Source-compatible alias: the edit tagger on the build's [`DefaultBackend`].
#[cfg(any(chime_mlx, feature = "candle"))]
pub type BidirEditTagger = EditTagger<DefaultBackend>;

/// Runs the isolated stdio ASR worker on the build's [`DefaultBackend`] (what
/// `Chime --voice-worker` executes).
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal protocol or I/O failure.
#[cfg(any(chime_mlx, feature = "candle"))]
pub fn run_stdio_worker(idle_timeout: std::time::Duration) -> Result<(), VoiceError> {
    run_stdio_worker_with::<DefaultBackend>(idle_timeout)
}
