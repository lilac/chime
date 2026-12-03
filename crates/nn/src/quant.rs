//! Affine group-wise weight quantization parameters shared by every backend.

use serde::{Deserialize, Serialize};

/// Affine group-wise weight quantization parameters (`w ~= scale * q + bias`).
///
/// Moved verbatim from `chime-mlx` (`linear.rs`); `chime_mlx::QuantConfig` is re-exported from
/// here so existing call sites keep compiling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantConfig {
    /// Elements per quantization group (e.g. `64`).
    pub group_size: i32,
    /// Bit-width per weight (`3`, `4`, `6`, or `8`).
    pub bits: i32,
}
