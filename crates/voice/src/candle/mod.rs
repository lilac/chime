//! Candle implementation of the voice backend seam: `impl VoiceBackend for CandleBackend`.
//!
//! Ownership: WS-V2 for this file and `asr`, `decoder`, `dec_lora`, `stream`, `spec` and `tests`;
//! WS-V1 for `audio_tower` and `audio_lora`; WS-E for `eagle` and `tagger`. The seam landing ships
//! a compiling skeleton whose entry points return a descriptive error, so that `--features
//! candle` builds, and a candle-only voice worker fails loudly instead of silently falling back to
//! another engine, from day one. Replace the bodies; do not change the trait signatures
//! (`crate::backend`) without a seam-owner review.
//!
//! Every file below is declared here so that no workstream edits a file it does not own: the
//! placeholder types live in the file of the workstream that will replace them.

mod asr;
mod audio_lora;
mod audio_tower;
mod dec_lora;
mod decoder;
mod eagle;
mod spec;
mod stream;
mod tagger;
#[cfg(test)]
mod tests;

use chime_candle::CandleBackend;

use crate::{VoiceBackend, VoiceError};

impl VoiceBackend for CandleBackend {
    type Asr = asr::CandleAsrDevice;
    type Tagger = tagger::CandleTaggerNet;
}

/// The error every skeleton entry point returns until its owner lands the real implementation.
fn not_implemented<T>(what: &str) -> Result<T, VoiceError> {
    Err(VoiceError::Backend {
        backend: "candle",
        message: format!("{what}: the candle voice engine is not implemented yet"),
    })
}
