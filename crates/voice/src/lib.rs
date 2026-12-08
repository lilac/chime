//! 100% offline MLX Metal `Qwen3-ASR-0.6B` voice dictation engine and isolated worker protocol
//! for Chime.
//!
//! Architecture (`clade:DES-358`):
//! - Runs 100% natively on Chime's zero-MLX AOT Metal 3.1 runtime (`chime-metal`) with zero
//!   third-party `.dylib` bundles.
//! - Runs inference inside the same binary invoked with `--voice-worker`, keeping `.app` bundle
//!   growth near zero while reclaiming 100% of Metal unified memory after idle exit.
//! - Supports native punctuation, ITN, bilingual ZH/EN code-switching, streaming live preview, and
//!   read-only personal-entity system prompt biasing.

#![forbid(unsafe_code)]

mod deliver_hygiene;
mod edit_tagger;
mod error;
mod hotword_trie;
mod mel;
mod model;
mod phonetic_rag;
mod postprocess;
mod protocol;
mod session;
mod tokenizer;
mod vad;
mod worker;
mod worker_guards;

pub use crate::{
    edit_tagger::{BidirEditTagger, EditTagDecision, reconstruct_from_tags, split_edit_atoms},
    error::VoiceError,
    hotword_trie::{HotwordBiasTrie, HotwordTrieConfig, HotwordTrieState},
    mel::{
        HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE, WhisperMelExtractor, compute_level,
        has_speech_energy, normalize_low_gain_speech_pcm,
    },
    model::{
        AudioTowerConfig, Qwen3AsrEngine, StreamCache, TextDecoderConfig, TranscriptConfidence,
        VoiceModelConfig, VoiceQuantConfig,
    },
    phonetic_rag::{PackDictRag, PhoneticMemoryIndex, normalize_fuzzy_syllable},
    postprocess::{VoiceOutputStyle, clean_transcript, clean_transcript_with_style},
    protocol::{HostMsg, VoiceDebugTrace, WorkerMsg},
    session::{StartSessionRequest, VoiceCoordinator, VoiceSnapshot, VoiceState},
    tokenizer::{Qwen3Tokenizer, parse_asr_output},
    vad::{CausalMelVad, VadFrame, VadStreamState, VadTrimStats, discover_vad_model_path},
    worker::{DEFAULT_IDLE_EXIT_SECS, deliver_single_utterance, run_stdio_worker},
};

/// Canonical cross-platform offline voice transcript polishing pipeline (`postprocess` +
/// `deliver_hygiene` + optional CJK/Latin spacing), shared identically by macOS and iOS.
#[must_use]
pub fn polish_voice_transcript(raw: &str, style: VoiceOutputStyle, pangu_spacing: bool) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() || style == VoiceOutputStyle::Raw {
        return trimmed.to_string();
    }
    let cleaned = postprocess::clean_transcript_with_style(trimmed, style);
    let hygiened = deliver_hygiene::clean_deliver_residual_artifacts(&cleaned);
    if pangu_spacing {
        edit_tagger::normalize_script_punctuation_and_spacing(&hygiened)
    } else {
        hygiened
    }
}
