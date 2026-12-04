//! The compute-backend seam of `chime-voice`.
//!
//! Monomorphized (no `dyn`, nothing allocates because of the seam): the edit tagger
//! ([`TaggerNet`]) returns *head outputs*; the linguistic guards (`apply_coherent_del_margins`,
//! prosody invariants, reconstruction) are shared pure functions in `edit_tagger.rs`.

use std::{fmt::Debug, path::Path};

use chime_nn::Backend;

use crate::{VoiceError, edit_tagger::EditTaggerConfig};

/// Aggregates the voice engine types of one compute backend.
pub trait VoiceBackend: Backend {
    /// Bidirectional edit-tagging network.
    type Tagger: TaggerNet;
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
