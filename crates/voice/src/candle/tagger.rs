//! Candle edit-tagging network (ownership: WS-E). Landing skeleton: every method returns an error.
//!
//! To come: the 6-layer bidirectional Qwen3 backbone (`chime_candle::bidir`), the four small `f32`
//! MLP heads and the unmasked forward behind `TaggerNet::tag`.

use std::path::Path;

use super::not_implemented;
use crate::{TagHeads, TaggerNet, VoiceError, edit_tagger::EditTaggerConfig};

/// Candle edit-tagging network.
#[derive(Debug)]
pub struct CandleTaggerNet;

impl TaggerNet for CandleTaggerNet {
    fn load(_dir: &Path, _cfg: &EditTaggerConfig) -> Result<Self, VoiceError> {
        not_implemented("TaggerNet::load")
    }

    fn tag(
        &self,
        _ids: &[u32],
        _atom_pos: &[usize],
        _ent_pos: &[usize],
    ) -> Result<TagHeads, VoiceError> {
        not_implemented("TaggerNet::tag")
    }
}
