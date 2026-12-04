//! Candle ASR device (ownership: WS-V2). Landing skeleton: every method returns an error.
//!
//! To come: `load` (`model.safetensors`, `lora.safetensors`, `adapters/*.safetensors`,
//! `eagle_draft*.safetensors`), `mel_with_max` through `crate::host_mel`, `encode_audio(_cached)`
//! over the audio tower and the 104-feature window cache, `decode_greedy` with forced prefix,
//! parallel preview verification and `EAGLE` drafting, `deliver_greedy` and `deliver_speculative`
//! on the shared drafters of `crate::spec_decode`.

use std::path::Path;

use super::{not_implemented, stream::CandleAudioCache};
use crate::{AsrDevice, AsrLoadInfo, DecodeOut, PreviewCancel, VoiceError, VoiceModelConfig};

/// Candle ASR device: mel front-end, audio tower, Qwen3 decoder, `EAGLE` drafter and `LoRA`.
#[derive(Debug)]
pub struct CandleAsrDevice;

impl AsrDevice for CandleAsrDevice {
    type Mel = ();
    type AudioFeats = ();
    type AudioCache = CandleAudioCache;

    fn load(_dir: &Path, _cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError> {
        not_implemented("AsrDevice::load")
    }

    fn mel_with_max(&self, _pcm_16k: &[f32]) -> Result<((), f32), VoiceError> {
        not_implemented("AsrDevice::mel_with_max")
    }

    fn encode_audio(&self, _mel: &()) -> Result<(), VoiceError> {
        not_implemented("AsrDevice::encode_audio")
    }

    fn encode_audio_cached(
        &self,
        _mel: &(),
        _mel_max: f32,
        _cache: &mut CandleAudioCache,
    ) -> Result<(), VoiceError> {
        not_implemented("AsrDevice::encode_audio_cached")
    }

    fn decode_greedy(
        &self,
        _prefix_ids: &[i32],
        _audio_feats: &(),
        _suffix_ids: &[i32],
        _forced_prefix: &[i32],
        _verify_draft: &[i32],
        _max_tokens: usize,
        _cancel: Option<PreviewCancel<'_>>,
    ) -> Result<DecodeOut, VoiceError> {
        not_implemented("AsrDevice::decode_greedy")
    }

    fn deliver_greedy(
        &self,
        _prompt_ids: &[i32],
        _max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        not_implemented("AsrDevice::deliver_greedy")
    }

    fn deliver_speculative(
        &self,
        _prompt_ids: &[i32],
        _prev_ids: &[i32],
        _draft_ids: &[i32],
        _append_tag: Vec<i32>,
        _rewrite_tag: Vec<i32>,
        _max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        not_implemented("AsrDevice::deliver_speculative")
    }
}
