//! Safetensors loading onto a candle device.
//!
//! Replaces `Array::load_safetensors`, `chime_mlx::take_tensor` and the sharded-index handling of
//! `MlxTransformer::load_safetensors_dir`. A file is parsed header first and then read tensor by
//! tensor with positional reads into one reusable host buffer, so the peak host memory is the
//! largest tensor (not the file) and nothing in this module needs `unsafe` (no memory map).
//! Every dtype of the Chime packs is supported: `U32` (packed affine weights), `F16`, `BF16`,
//! `F32`, `I32` and the other integer and float types candle has.
//!
//! The loaders are **bit exact**: the tensor bytes on the device equal the bytes in the file
//! (tested tensor for tensor against the `safetensors` crate on the real model packs).

use std::{collections::HashMap, path::Path};

use crate::device::{DType, Device, Result, Tensor, not_implemented};

/// The tensors of one or several safetensors files by name (the analogue of
/// `HashMap<String, mlx_rs::Array>`). Loaders and `load` constructors take entries out of the map
/// with `remove` / [`take`], so a leftover entry means "the file has a tensor nobody asked for".
pub type RawTensors = HashMap<String, Tensor>;

/// Header information of one tensor of a safetensors file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name.
    pub name: String,
    /// Element type.
    pub dtype: DType,
    /// Dimensions.
    pub shape: Vec<usize>,
    /// Offset of the tensor data from the start of the data section.
    pub offset: u64,
    /// Size of the tensor data in bytes.
    pub bytes: u64,
}

/// Reads the header of a safetensors file without touching the tensor data. The result is sorted
/// by data offset (file order); the `__metadata__` entry is not included.
///
/// # Errors
///
/// Fails on I/O errors, a malformed header, an implausible header size (> 64 MiB) or a dtype
/// candle has no equivalent for.
pub fn read_header(path: &Path) -> Result<Vec<TensorInfo>> {
    let _ = path;
    not_implemented("loader::read_header")
}

/// Loads every tensor of one safetensors file onto `device`.
///
/// # Errors
///
/// Fails on I/O errors, a malformed or truncated file, or when a tensor cannot be created on the
/// device.
pub fn load_raw_tensors(path: &Path, device: &Device) -> Result<RawTensors> {
    let _ = (path, device);
    not_implemented("loader::load_raw_tensors")
}

/// Loads a model directory: `model.safetensors` when it exists, otherwise every shard named in
/// the `weight_map` of `model.safetensors.index.json` (shards in sorted order, each loaded as by
/// [`load_raw_tensors`]; a tensor present in several shards keeps the last one).
///
/// # Errors
///
/// Fails when neither the file nor a readable index exists, on a malformed index, or on any error
/// of [`load_raw_tensors`].
pub fn load_sharded(dir: &Path, device: &Device) -> Result<RawTensors> {
    let _ = (dir, device);
    not_implemented("loader::load_sharded")
}

/// Removes and returns the tensor `key` (`chime_mlx::take_tensor`).
///
/// # Errors
///
/// Fails with the message ``missing tensor `key` `` when `raw` has no such tensor.
pub fn take(raw: &mut RawTensors, key: &str) -> Result<Tensor> {
    raw.remove(key)
        .ok_or_else(|| crate::device::Error::Msg(format!("missing tensor `{key}`")))
}
