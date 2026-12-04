//! MLX implementation of the voice backend seam: names the MLX device types.

use chime_mlx::MlxBackend;

use crate::{VoiceBackend, edit_tagger_mlx::MlxTaggerNet, model::MlxAsrDevice};

impl VoiceBackend for MlxBackend {
    type Asr = MlxAsrDevice;
    type Tagger = MlxTaggerNet;
}
