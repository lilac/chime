//! Test-only mock backend: a scripted [`AsrDevice`] that records every call, so the shared
//! orchestration policy (`engine.rs`) is unit-testable without any model or tensor library.

use std::{cell::RefCell, collections::VecDeque, path::Path};

use chime_nn::{Backend, BackendKind, ComputeDevice, NnError};

use crate::{
    VoiceError,
    backend::{AsrDevice, AsrLoadInfo, AudioCache, DecodeOut, TagHeads, TaggerNet, VoiceBackend},
    edit_tagger::EditTaggerConfig,
    model_config::{PreviewCancel, VoiceModelConfig},
};

/// Zero-sized mock backend marker.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockBackend;

impl Backend for MockBackend {
    const KIND: BackendKind = BackendKind::Reference;

    fn configure(_model_dir: &Path) {}

    fn set_cache_limit(_bytes: usize) {}

    fn clear_cache() {}

    fn set_compute_device(_device: ComputeDevice) -> Result<(), NnError> {
        Ok(())
    }
}

impl VoiceBackend for MockBackend {
    type Asr = MockDevice;
    type Tagger = MockTagger;
}

/// One recorded device call.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Call {
    /// `mel_with_max`.
    Mel,
    /// `encode_audio`.
    Encode,
    /// `encode_audio_cached`.
    EncodeCached,
    /// `decode_greedy`.
    Decode {
        /// Prompt prefix token ids.
        prefix: Vec<i32>,
        /// Teacher-forced stable prefix.
        forced: Vec<i32>,
        /// Previous-preview verification draft.
        verify: Vec<i32>,
    },
}

/// Per-utterance cache mock counting resets.
#[derive(Debug, Default)]
pub struct MockAudioCache {
    /// Number of `reset()` calls observed.
    pub resets: usize,
}

impl AudioCache for MockAudioCache {
    fn reset(&mut self) {
        self.resets += 1;
    }
}

/// Scripted ASR device.
#[derive(Debug, Default)]
pub struct MockDevice {
    /// Queue of `decode_greedy` results.
    pub script: RefCell<VecDeque<DecodeOut>>,
    /// Calls in order.
    pub calls: RefCell<Vec<Call>>,
}

impl MockDevice {
    /// Queues one decode result.
    pub fn push(&self, ids: Vec<i32>, hit_loop: bool) {
        self.script.borrow_mut().push_back(DecodeOut {
            ids,
            hit_loop,
            cancelled: false,
        });
    }
}

impl AsrDevice for MockDevice {
    type Mel = ();
    type AudioFeats = ();
    type AudioCache = MockAudioCache;

    fn load(_dir: &Path, _cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError> {
        Err(VoiceError::InvalidPack("mock device cannot load".into()))
    }

    fn mel_with_max(&self, _pcm_16k: &[f32]) -> Result<((), f32), VoiceError> {
        self.calls.borrow_mut().push(Call::Mel);
        Ok(((), -1.0))
    }

    fn encode_audio(&self, _mel: &()) -> Result<(), VoiceError> {
        self.calls.borrow_mut().push(Call::Encode);
        Ok(())
    }

    fn encode_audio_cached(
        &self,
        _mel: &(),
        _mel_max: f32,
        _cache: &mut MockAudioCache,
    ) -> Result<(), VoiceError> {
        self.calls.borrow_mut().push(Call::EncodeCached);
        Ok(())
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        _audio_feats: &(),
        _suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        _max_tokens: usize,
        _cancel: Option<PreviewCancel<'_>>,
    ) -> Result<DecodeOut, VoiceError> {
        self.calls.borrow_mut().push(Call::Decode {
            prefix: prefix_ids.to_vec(),
            forced: forced_prefix.to_vec(),
            verify: verify_draft.to_vec(),
        });
        self.script
            .borrow_mut()
            .pop_front()
            .ok_or_else(|| VoiceError::Protocol("mock script exhausted".into()))
    }

    fn deliver_greedy(
        &self,
        _prompt_ids: &[i32],
        _max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        Err(VoiceError::Protocol("mock: deliver not scripted".into()))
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
        Err(VoiceError::Protocol("mock: deliver not scripted".into()))
    }
}

/// Mock edit-tagging network (never loaded in unit tests).
#[derive(Debug)]
pub struct MockTagger;

impl TaggerNet for MockTagger {
    fn load(_dir: &Path, _cfg: &EditTaggerConfig) -> Result<Self, VoiceError> {
        Ok(Self)
    }

    fn tag(
        &self,
        _ids: &[u32],
        atom_pos: &[usize],
        _ent_pos: &[usize],
    ) -> Result<TagHeads, VoiceError> {
        let a = atom_pos.len();
        Ok(TagHeads {
            act_logits: [2.0, -2.0, -9.0, -9.0].repeat(a),
            act_pred: vec![0; a],
            punct_pred: vec![0; a],
            utt_pred: 0,
            ptr_pred: None,
            has_null_slot: false,
        })
    }
}
