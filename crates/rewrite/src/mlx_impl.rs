//! MLX implementation of the rewrite backend seam: names the MLX decoder type.

use chime_mlx::MlxBackend;

use crate::{RewriteBackend, mlx_lm::MlxChatLm};

impl RewriteBackend for MlxBackend {
    type Lm = MlxChatLm;
}
