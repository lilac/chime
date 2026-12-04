//! 100% offline MLX Metal `Qwen3-ASR-0.6B` voice dictation engine and isolated worker protocol
//! for Chime.
//!
//! Architecture (`clade:DES-358`):
//! - Reuses Chime's existing `mlx-rs 0.34` Metal runtime with zero third-party `.dylib` bundles.
//! - Runs inference inside the same binary invoked with `--voice-worker`, keeping `.app` bundle
//!   growth near zero while reclaiming 100% of Metal unified memory after idle exit.
//! - Supports native punctuation, ITN, bilingual ZH/EN code-switching, streaming live preview, and
//!   read-only personal-entity system prompt biasing.

#![forbid(unsafe_code)]

mod backend;
#[cfg(feature = "candle")]
mod candle;
mod deliver_hygiene;
mod edit_tagger;
mod edit_tagger_mlx;
mod engine;
mod error;
pub mod host_mel;
mod mel;
mod mel_mlx;
mod mlx_impl;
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

pub use crate::{
    backend::{
        AsrDevice, AsrLoadInfo, AudioCache, AudioCacheOf, DecodeOut, TagHeads, TaggerNet,
        VoiceBackend,
    },
    edit_tagger::{EditTagDecision, EditTagger, reconstruct_from_tags, split_edit_atoms},
    engine::{AsrEngine, AsrStreamCache},
    error::VoiceError,
    mel::{HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, compute_level, has_speech_energy},
    mel_mlx::WhisperMelExtractor,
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

/// The backend behind the non-generic convenience aliases (`mlx`, today's behaviour).
pub type DefaultBackend = chime_mlx::MlxBackend;

/// Source-compatible alias: the edit tagger on the build's [`DefaultBackend`].
pub type BidirEditTagger = EditTagger<DefaultBackend>;

/// Source-compatible alias: the ASR engine on the build's [`DefaultBackend`].
pub type Qwen3AsrEngine = AsrEngine<DefaultBackend>;

/// Source-compatible alias: the streaming cache of [`Qwen3AsrEngine`].
pub type StreamCache = AsrStreamCache<DefaultBackend>;

/// Runs the isolated stdio ASR worker on the build's [`DefaultBackend`] (what
/// `Chime --voice-worker` executes).
///
/// # Errors
///
/// Returns [`VoiceError`] on fatal protocol or I/O failure.
pub fn run_stdio_worker(idle_timeout: std::time::Duration) -> Result<(), VoiceError> {
    run_stdio_worker_with::<DefaultBackend>(idle_timeout)
}
