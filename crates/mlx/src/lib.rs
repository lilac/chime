//! Shared Apple Silicon `MLX` Metal primitives reused across `chime-neural` and `chime-voice`.
//!
//! Centralizes fused dense/quantized [`Linear`] projections (`QKV` / `GateUp`), tied [`Embedding`]
//! lookup + projection, pre-allocated [`ChunkedKvCache`], and `mlx.metallib` discovery so both the
//! Pinyin and Voice engines share one zero-duplication, batched-eval Metal kernel layer.
#![cfg(target_vendor = "apple")]

mod eagle;
mod embedding;
mod kv_cache;
mod linear;

use std::{collections::HashMap, hash::BuildHasher, path::Path};

pub use chime_nn::{ByteLevelBpe, QuantConfig, build_gpt2_byte_encoder, pretokenize_qwen3};
pub use eagle::{EagleBackboneShape, EagleConfig, EagleDraftHead, EagleKvState};
pub use embedding::Embedding;
pub use kv_cache::ChunkedKvCache;
pub use linear::{Linear, LoraOverlay};
use mlx_rs::{Array, transforms::eval};

/// Errors produced by shared `chime-mlx` Metal primitives.
#[derive(Debug, thiserror::Error)]
pub enum MlxError {
    /// Missing required tensor key in a `.safetensors` weight map.
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    /// Invalid or overflowing MLX `i32` dimension.
    #[error("invalid MLX dimension `{name}` = {value}")]
    InvalidDim {
        /// Dimension name for diagnostics.
        name: &'static str,
        /// Out-of-range value.
        value: usize,
    },
    /// Underlying `mlx-rs` / Metal runtime error.
    #[error("MLX error: {0}")]
    Mlx(String),
}

impl From<chime_nn::NnError> for MlxError {
    fn from(err: chime_nn::NnError) -> Self {
        match err {
            chime_nn::NnError::MissingTensor(k) => Self::MissingTensor(k),
            chime_nn::NnError::InvalidDim { name, value } => Self::InvalidDim { name, value },
            other => Self::Mlx(other.to_string()),
        }
    }
}

/// Zero-sized marker selecting the MLX compute backend in backend-generic code.
#[derive(Debug, Clone, Copy, Default)]
pub struct MlxBackend;

impl chime_nn::Backend for MlxBackend {
    const KIND: chime_nn::BackendKind = chime_nn::BackendKind::Mlx;

    fn configure(model_dir: &Path) {
        configure_metallib(model_dir);
    }

    fn set_cache_limit(bytes: usize) {
        let _ = mlx_rs::memory::set_cache_limit(bytes);
    }

    fn clear_cache() {
        let _ = mlx_rs::memory::clear_cache();
    }

    fn set_compute_device(device: chime_nn::ComputeDevice) -> Result<(), chime_nn::NnError> {
        let dev = match device {
            chime_nn::ComputeDevice::Cpu => mlx_rs::Device::cpu(),
            chime_nn::ComputeDevice::Gpu => mlx_rs::Device::gpu(),
        };
        // SAFETY: callers serialize device changes (the Swift actor), exactly as the previous
        // `chime_voice_inprocess_set_cpu_mode` FFI wrapper required.
        unsafe { mlx_rs::Device::set_default(&dev) }.map_err(|e| chime_nn::NnError::Backend {
            backend: "mlx",
            message: e.to_string(),
        })
    }
}

/// Converts a `usize` tensor dimension into MLX's `i32` shape type without lossy `as` casts.
///
/// # Errors
///
/// Returns [`MlxError::InvalidDim`] if `value` exceeds `i32::MAX`.
#[inline]
pub fn mlx_dim(name: &'static str, value: usize) -> Result<i32, MlxError> {
    i32::try_from(value).map_err(|_| MlxError::InvalidDim { name, value })
}

/// Maps any `mlx-rs` error into [`MlxError::Mlx`].
#[inline]
pub fn map_mlx_err(err: impl std::fmt::Display) -> MlxError {
    MlxError::Mlx(err.to_string())
}

/// Removes and returns tensor `key` from `raw`, returning [`MlxError::MissingTensor`] if absent.
///
/// # Errors
///
/// Returns [`MlxError::MissingTensor`] when `key` is not present in `raw`.
pub fn take_tensor<S: BuildHasher>(
    raw: &mut HashMap<String, Array, S>,
    key: &str,
) -> Result<Array, MlxError> {
    raw.remove(key)
        .ok_or_else(|| MlxError::MissingTensor(key.to_string()))
}

/// Transposes a 2-D `[out, in]` weight matrix into `[in, out]` for `x @ W^T`.
///
/// # Errors
///
/// Returns [`MlxError::Mlx`] if the transpose fails.
pub fn transpose_2d(w: &Array) -> Result<Array, MlxError> {
    w.transpose_axes(&[1, 0]).map_err(map_mlx_err)
}

/// Evaluates a slice of MLX arrays in a single batched Metal synchronization barrier.
///
/// # Errors
///
/// Returns [`MlxError::Mlx`] if Metal evaluation fails.
pub fn eval_batch(arrays: &[&Array]) -> Result<(), MlxError> {
    if arrays.is_empty() {
        return Ok(());
    }
    eval(arrays.iter().copied()).map_err(map_mlx_err)
}

/// Locates and registers `mlx.metallib` from the app bundle `Resources/`, executable sibling
/// directory, or `model_dir` hierarchy before constructing Metal arrays.
pub fn configure_metallib(model_dir: &Path) {
    let exe_dir = std::env::current_exe()
        .ok()
        .and_then(|p| p.parent().map(Path::to_path_buf));
    let bundle_resources_metallib = exe_dir
        .as_ref()
        .and_then(|d| d.parent())
        .map(|c| c.join("Resources").join("mlx.metallib"));
    let exe_sibling_metallib = exe_dir.map(|d| d.join("mlx.metallib"));

    for candidate in [
        bundle_resources_metallib,
        exe_sibling_metallib,
        Some(model_dir.join("mlx.metallib")),
        model_dir.parent().map(|p| p.join("mlx.metallib")),
    ]
    .into_iter()
    .flatten()
    {
        if candidate.is_file()
            && let Some(path_str) = candidate.to_str()
        {
            let _ = mlx_rs::metal::set_metallib_path(path_str);
            break;
        }
    }
}
