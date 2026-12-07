//! Candle implementation of the voice backend seam: `impl VoiceBackend for CandleBackend`.
//!
//! Ownership: WS-V2 for this file and `asr`, `decoder`, `dec_lora`, `stream`, `spec` and `tests`;
//! WS-V1 for `audio_tower` and `audio_lora`; WS-E for `eagle` and `tagger`. The candle voice engine
//! is `AsrEngine<CandleBackend>` (the shared policy of `engine.rs`: prompts, retry and recovery,
//! `LocalAgreement-2`, provenance) over two device types:
//!
//! * [`asr::CandleAsrDevice`], the `AsrDevice`: host log-mel, audio tower (`audio_tower`, with its
//!   adapters from `audio_lora`), the 28-layer decoder (`decoder`, `dec_lora`), the greedy loop,
//!   the lossless verification loop (`spec`) and the window cache (`stream`);
//! * [`tagger::CandleTaggerNet`], the edit tagger (WS-E).
//!
//! The decoder is the kit's [`chime_candle::block::Qwen3Block`] stacked 28 times over affine
//! quantized weights, one preallocated KV arena per call appended in place (no concatenation per
//! token), one host synchronization per generated token (the `u32` argmax), and no `unsafe`.
//! Read the module docs of `decoder` and `spec` for the numerics and the speculative contract.

mod asr;
mod audio_lora;
mod audio_tower;
mod dec_lora;
mod decoder;
mod eagle;
mod one_row;
#[cfg(test)]
mod poll_hook;
#[cfg(test)]
mod probe;
mod spec;
mod stream;
mod tagger;
#[cfg(test)]
mod tests;

use chime_candle::CandleBackend;

use crate::VoiceBackend;

impl VoiceBackend for CandleBackend {
    type Asr = asr::CandleAsrDevice;
    type Tagger = tagger::CandleTaggerNet;
}
