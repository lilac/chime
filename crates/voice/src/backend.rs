//! The compute-backend seam of `chime-voice`.
//!
//! Two layers, both monomorphized (no `dyn`, nothing allocates because of the seam):
//!
//! * [`AsrDevice`] is the *narrow waist* of the ASR engine: mel front-end, audio tower, and the
//!   decoder loops (greedy, speculative-verify, deliver). A backend implements these with its own
//!   tensors, lazy/eager execution model and fused kernels. Opaque associated types (`Mel`,
//!   `AudioFeats`, `AudioCache`) carry device tensors between calls; shared code never looks inside
//!   them.
//! * Everything above it (`Qwen3AsrEngine<B>`: prompts, retry/recovery policy, `LocalAgreement-2`
//!   stable prefix, model-version provenance) is written once in `engine.rs`.
//!
//! The edit tagger ([`TaggerNet`]) follows the same rule: the device returns *head outputs*; the
//! linguistic guards (`apply_coherent_del_margins`, prosody invariants, reconstruction) are shared
//! pure functions in `edit_tagger.rs`.

use std::{fmt::Debug, path::Path};

use chime_nn::Backend;

use crate::{VoiceError, edit_tagger::EditTaggerConfig, model_config::VoiceModelConfig};

/// Aggregates the voice engine types of one compute backend.
pub trait VoiceBackend: Backend {
    /// Mel + audio tower + Qwen3 decoder (+ `EAGLE` drafter, + external `LoRA` overlays).
    type Asr: AsrDevice;
    /// Bidirectional edit-tagging network.
    type Tagger: TaggerNet;
}

/// Shorthand for the per-utterance audio cache type of a backend.
pub type AudioCacheOf<B> = <<B as VoiceBackend>::Asr as AsrDevice>::AudioCache;

/// Device-side per-utterance cache of finalized `AuT` windows (`[n_full * 104, d_text]` features,
/// `d_text` being the text hidden size: 1024 for the 0.6B pack, 2048 for Pro).
pub trait AudioCache: Default + Debug {
    /// Drops all cached windows (utterance reset, system-prompt change, PCM timeline change).
    fn reset(&mut self);
}

/// What the device reports back after loading, so shared code can stamp provenance.
#[derive(Debug, Clone, Default)]
pub struct AsrLoadInfo {
    /// File stems of the external `LoRA` adapters attached on top of the base pack.
    pub lora_names: Vec<String>,
    /// Whether an `EAGLE` draft head was mounted.
    pub has_eagle: bool,
}

/// Lock-free cancellation probe shared by every device loop (`HostMsg::Flush` / `Cancel`).
pub use crate::model_config::PreviewCancel;

/// Tokens and flags returned by a device decode loop.
#[derive(Debug, Clone, Default)]
pub struct DecodeOut {
    /// Emitted token ids (including any forced prefix).
    pub ids: Vec<i32>,
    /// A repetition loop was detected and trimmed.
    pub hit_loop: bool,
    /// The loop observed `cancel` and stopped early. `ids` is then unspecified (the reference
    /// device returns the tokens decoded so far on its `EAGLE` path, nothing on the others), so
    /// callers must ignore it.
    pub cancelled: bool,
}

/// ASR device: everything that touches tensors.
///
/// All token ids are `i32` (the embedding gather dtype used throughout the engine today).
pub trait AsrDevice: Sized + Debug {
    /// Log-mel spectrogram `[128, T]` living on the device.
    type Mel;
    /// Audio-tower output `[T', d_text]` living on the device. Cloning is a refcount bump.
    type AudioFeats: Clone;
    /// Per-utterance finalized-window cache.
    type AudioCache: AudioCache;

    /// Loads the voice pack (`model.safetensors`, `lora.safetensors`, `adapters/*.safetensors`,
    /// `eagle_draft*.safetensors`).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if a tensor is missing or the device runtime fails.
    fn load(dir: &Path, cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError>;

    /// `([128, T] log-mel, global_log10_max)` for 16 kHz mono PCM.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn mel_with_max(&self, pcm_16k: &[f32]) -> Result<(Self::Mel, f32), VoiceError>;

    /// Full audio tower over `mel`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn encode_audio(&self, mel: &Self::Mel) -> Result<Self::AudioFeats, VoiceError>;

    /// Audio tower reusing finalized 8-second windows from `cache`.
    ///
    /// The cache is dropped, and rebuilt by a full encode, when it holds more windows than `mel`
    /// has completed or when the utterance peak loudness shifted by more than `0.05` log10 units:
    /// `|mel_max - cached_mel_max| > 0.05` (strict, in `f32`). `cached_mel_max` is the `mel_max` of
    /// the call that last filled or extended the cache; a cache hit does not refresh it. This is
    /// the rule of the reference device (`MlxAsrDevice::encode_audio_cached_impl`). It decides
    /// whether finalized windows are re-encoded from the current mel or reused from an earlier
    /// call, so every device must apply the same rule.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn encode_audio_cached(
        &self,
        mel: &Self::Mel,
        mel_max: f32,
        cache: &mut Self::AudioCache,
    ) -> Result<Self::AudioFeats, VoiceError>;

    /// Greedy decode of `[prefix_ids] [audio] [suffix_ids] [forced_prefix]`; when `verify_draft`
    /// is non-empty the previous streaming preview is verified losslessly in parallel batches
    /// instead of decoded token by token. EAGLE drafting is used when mounted and
    /// `verify_draft` is empty. Bit-exact with cold greedy decoding.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    #[allow(clippy::too_many_arguments)]
    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Self::AudioFeats,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<DecodeOut, VoiceError>;

    /// Text-to-text Pass 2 (`mode: deliver`) over a tokenized chat prompt, standard greedy.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn deliver_greedy(
        &self,
        prompt_ids: &[i32],
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError>;

    /// Same as [`Self::deliver_greedy`] with zero-weight cursor-guided Prompt-Lookup speculative
    /// decoding over `(prev_ids, draft_ids)`; bit-exact with greedy.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn deliver_speculative(
        &self,
        prompt_ids: &[i32],
        prev_ids: &[i32],
        draft_ids: &[i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError>;
}

/// Head outputs of one bidirectional edit-tagging pass (all small host arrays).
#[derive(Debug, Clone)]
pub struct TagHeads {
    /// `[A * 4]` action logits (`KEEP`, `DEL`, `SUB_B`, `SUB_I`), row-major per atom.
    pub act_logits: Vec<f32>,
    /// Per-atom action argmax (KEEP/DEL only when no entities were supplied).
    pub act_pred: Vec<i32>,
    /// Per-atom trailing-punctuation class (`0..7`).
    pub punct_pred: Vec<i32>,
    /// Utterance-level class (`KEEP` / `ABORT` / `REWRITE`).
    pub utt_pred: i32,
    /// Per-atom entity pointer argmax (`None` when no entities were supplied).
    pub ptr_pred: Option<Vec<i32>>,
    /// The network has a learnable `NULL` entity slot 0 (`null_ent_key`), so raw pointer ids are
    /// shifted by one.
    pub has_null_slot: bool,
}

/// Bidirectional edit-tagging network (6-layer Qwen3-0.6B Full-BPE + 4 small heads).
pub trait TaggerNet: Sized + Debug {
    /// Loads `model.safetensors` / `edit_tagger_fp16.safetensors` next to `config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if any weight or config is missing.
    fn load(dir: &Path, cfg: &EditTaggerConfig) -> Result<Self, VoiceError>;

    /// ONE unmasked bidirectional forward over `ids`; heads are read at `atom_pos` / `ent_pos` /
    /// the BOS position.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] on device failure.
    fn tag(
        &self,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
    ) -> Result<TagHeads, VoiceError>;
}
