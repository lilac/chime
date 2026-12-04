//! Safetensors loading onto a candle device.
//!
//! Replaces `Array::load_safetensors`, `chime_mlx::take_tensor` and the sharded-index handling of
//! `MlxTransformer::load_safetensors_dir`. A file is parsed header first and then read tensor by
//! tensor with sequential reads into one reusable host buffer, so the peak host memory is the
//! largest tensor (not the file) and nothing in this module needs `unsafe` (no memory map).
//! Every dtype of the Chime packs is supported: `U32` (packed affine weights), `F16`, `BF16`,
//! `F32`, `I32` and the other integer and float types candle has.
//!
//! The loaders are **bit exact**: the tensor bytes on the device equal the bytes in the file
//! (tested tensor for tensor against the `safetensors` crate on the real model packs).

use std::{
    collections::{BTreeSet, HashMap},
    fs::File,
    io::{Read, Seek, SeekFrom},
    path::Path,
};

use serde_json::Value;

use crate::device::{DType, Device, Error, Result, Tensor};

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

/// Largest header the loaders accept (the format itself allows 100 MB; the Chime packs have
/// 30 to 160 KB).
const MAX_HEADER_BYTES: u64 = 64 * 1024 * 1024;

fn io_error(path: &Path, e: &std::io::Error) -> Error {
    Error::Msg(format!("{}: {e}", path.display()))
}

fn bad(path: &Path, what: impl std::fmt::Display) -> Error {
    Error::Msg(format!(
        "{}: malformed safetensors file: {what}",
        path.display()
    ))
}

/// Maps a safetensors dtype name to candle's.
fn parse_dtype(path: &Path, name: &str) -> Result<DType> {
    Ok(match name {
        "F16" => DType::F16,
        "BF16" => DType::BF16,
        "F32" => DType::F32,
        "F64" => DType::F64,
        "I64" => DType::I64,
        "I32" => DType::I32,
        "I16" => DType::I16,
        "U32" => DType::U32,
        "U8" => DType::U8,
        other => {
            return Err(Error::Msg(format!(
                "{}: unsupported safetensors dtype `{other}`",
                path.display()
            )));
        }
    })
}

/// Reads the header of an open file: the tensors sorted by data offset, and the file offset of the
/// data section.
fn read_header_from(file: &mut File, path: &Path) -> Result<(Vec<TensorInfo>, u64)> {
    let file_len = file.metadata().map_err(|e| io_error(path, &e))?.len();
    let mut len_buf = [0u8; 8];
    file.read_exact(&mut len_buf)
        .map_err(|e| io_error(path, &e))?;
    let header_len = u64::from_le_bytes(len_buf);
    if header_len > MAX_HEADER_BYTES || header_len + 8 > file_len {
        return Err(bad(path, format!("implausible header size {header_len}")));
    }
    let header_len_usize = usize::try_from(header_len).map_err(|_| bad(path, "header size"))?;
    let mut header = vec![0u8; header_len_usize];
    file.read_exact(&mut header)
        .map_err(|e| io_error(path, &e))?;
    let json: Value = serde_json::from_slice(&header).map_err(|e| bad(path, e))?;
    let obj = json
        .as_object()
        .ok_or_else(|| bad(path, "header is not a JSON object"))?;
    let data_start = 8 + header_len;
    let data_len = file_len - data_start;
    let mut infos = Vec::with_capacity(obj.len());
    for (name, entry) in obj {
        if name == "__metadata__" {
            continue;
        }
        let dtype = parse_dtype(
            path,
            entry
                .get("dtype")
                .and_then(Value::as_str)
                .ok_or_else(|| bad(path, format!("`{name}` has no dtype")))?,
        )?;
        let shape: Vec<usize> = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| bad(path, format!("`{name}` has no shape")))?
            .iter()
            .map(|d| d.as_u64().and_then(|d| usize::try_from(d).ok()))
            .collect::<Option<_>>()
            .ok_or_else(|| bad(path, format!("`{name}` has an invalid shape")))?;
        let offsets = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .filter(|a| a.len() == 2)
            .and_then(|a| Some((a[0].as_u64()?, a[1].as_u64()?)))
            .ok_or_else(|| bad(path, format!("`{name}` has invalid data_offsets")))?;
        let (begin, end) = offsets;
        let numel: u64 = shape
            .iter()
            .try_fold(1u64, |acc, &d| acc.checked_mul(d as u64))
            .ok_or_else(|| bad(path, format!("`{name}` has an overflowing shape")))?;
        let expected = numel * dtype.size_in_bytes() as u64;
        if end < begin || end - begin != expected || end > data_len {
            return Err(bad(
                path,
                format!(
                    "`{name}` data range {begin}..{end} does not match {expected} bytes of its \
                     shape {shape:?} in {data_len} data bytes"
                ),
            ));
        }
        infos.push(TensorInfo {
            name: name.clone(),
            dtype,
            shape,
            offset: begin,
            bytes: end - begin,
        });
    }
    infos.sort_by(|a, b| a.offset.cmp(&b.offset).then_with(|| a.name.cmp(&b.name)));
    Ok((infos, data_start))
}

/// Reads the header of a safetensors file without touching the tensor data. The result is sorted
/// by data offset (file order); the `__metadata__` entry is not included.
///
/// # Errors
///
/// Fails on I/O errors, a malformed header, an implausible header size (> 64 MiB) or a dtype
/// candle has no equivalent for.
pub fn read_header(path: &Path) -> Result<Vec<TensorInfo>> {
    let mut file = File::open(path).map_err(|e| io_error(path, &e))?;
    Ok(read_header_from(&mut file, path)?.0)
}

/// Loads every tensor of one safetensors file onto `device`.
///
/// # Errors
///
/// Fails on I/O errors, a malformed or truncated file, or when a tensor cannot be created on the
/// device.
pub fn load_raw_tensors(path: &Path, device: &Device) -> Result<RawTensors> {
    let mut file = File::open(path).map_err(|e| io_error(path, &e))?;
    let (infos, data_start) = read_header_from(&mut file, path)?;
    let max_bytes = infos.iter().map(|i| i.bytes).max().unwrap_or(0);
    let mut buf = vec![0u8; usize::try_from(max_bytes).map_err(|_| bad(path, "tensor size"))?];
    let mut out = RawTensors::with_capacity(infos.len());
    // Position of the file cursor relative to the data section; tensors are visited in file
    // order, so the reads are sequential and a seek is only needed over gaps.
    let mut cursor = 0u64;
    for info in infos {
        let len = usize::try_from(info.bytes).map_err(|_| bad(path, "tensor size"))?;
        let tensor = if len == 0 {
            Tensor::zeros(info.shape.as_slice(), info.dtype, device)?
        } else {
            if info.offset != cursor {
                file.seek(SeekFrom::Start(data_start + info.offset))
                    .map_err(|e| io_error(path, &e))?;
            }
            file.read_exact(&mut buf[..len])
                .map_err(|e| io_error(path, &e))?;
            cursor = info.offset + info.bytes;
            Tensor::from_raw_buffer(&buf[..len], info.dtype, &info.shape, device)?
        };
        out.insert(info.name, tensor);
    }
    Ok(out)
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
    let single = dir.join("model.safetensors");
    if single.is_file() {
        return load_raw_tensors(&single, device);
    }
    let index_path = dir.join("model.safetensors.index.json");
    let bytes = std::fs::read(&index_path).map_err(|e| io_error(&index_path, &e))?;
    let index: Value = serde_json::from_slice(&bytes)
        .map_err(|e| Error::Msg(format!("{}: {e}", index_path.display())))?;
    let weight_map = index
        .get("weight_map")
        .and_then(Value::as_object)
        .ok_or_else(|| Error::Msg(format!("{}: no weight_map", index_path.display())))?;
    let shards: BTreeSet<&str> = weight_map.values().filter_map(Value::as_str).collect();
    let mut all = RawTensors::new();
    for shard in shards {
        all.extend(load_raw_tensors(&dir.join(shard), device)?);
    }
    Ok(all)
}

/// Removes and returns the tensor `key` (`chime_mlx::take_tensor`).
///
/// # Errors
///
/// Fails with the message ``missing tensor `key` `` when `raw` has no such tensor.
pub fn take(raw: &mut RawTensors, key: &str) -> Result<Tensor> {
    raw.remove(key)
        .ok_or_else(|| Error::Msg(format!("missing tensor `{key}`")))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use std::path::PathBuf;

    use safetensors::{Dtype, tensor::TensorView};

    use super::*;
    use crate::device::testing::devices;

    fn scratch(name: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chime-candle-loader-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    /// Bytes of `n` pseudo-random elements of `elem` bytes (no NaN / Inf patterns for floats:
    /// the exponent bits are masked away by construction of small integers).
    fn pattern(n: usize, elem: usize, seed: u8) -> Vec<u8> {
        (0..n * elem)
            .map(|i| match (elem, i % elem) {
                // keep f16 / bf16 / f32 values finite: top byte of the little-endian value small
                (2 | 4 | 8, last) if last == elem - 1 => 0x3c,
                _ => u8::try_from((i * 31 + usize::from(seed) * 7) % 251).unwrap(),
            })
            .collect()
    }

    fn write_sample(path: &Path) -> Vec<(String, Dtype, Vec<usize>, Vec<u8>)> {
        let specs: [(&str, Dtype, Vec<usize>, usize); 7] = [
            ("w.u32", Dtype::U32, vec![3, 5], 4),
            ("w.f16", Dtype::F16, vec![2, 7], 2),
            ("w.bf16", Dtype::BF16, vec![4], 2),
            ("w.f32", Dtype::F32, vec![2, 2, 3], 4),
            ("w.i32", Dtype::I32, vec![6], 4),
            ("w.u8", Dtype::U8, vec![9], 1),
            ("w.empty", Dtype::F16, vec![0, 4], 2),
        ];
        let tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = specs
            .iter()
            .enumerate()
            .map(|(i, (n, d, s, e))| {
                let numel: usize = s.iter().product();
                (
                    (*n).to_string(),
                    *d,
                    s.clone(),
                    pattern(numel, *e, u8::try_from(i).unwrap()),
                )
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = tensors
            .iter()
            .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
        tensors
    }

    #[test]
    fn header_lists_every_tensor_in_file_order() {
        let dir = scratch("header");
        let path = dir.join("m.safetensors");
        let written = write_sample(&path);
        let infos = read_header(&path).unwrap();
        assert_eq!(infos.len(), written.len());
        for w in infos.windows(2) {
            assert!(w[0].offset <= w[1].offset);
        }
        let u32_info = infos.iter().find(|i| i.name == "w.u32").unwrap();
        assert_eq!(
            (u32_info.dtype, u32_info.shape.clone(), u32_info.bytes),
            (DType::U32, vec![3, 5], 60)
        );
    }

    #[test]
    fn tensors_load_bit_exactly_on_every_device() {
        let dir = scratch("exact");
        let path = dir.join("m.safetensors");
        let written = write_sample(&path);
        for device in devices() {
            let raw = load_raw_tensors(&path, &device).unwrap();
            assert_eq!(raw.len(), written.len());
            // Round-trip through candle's own writer (CPU) and compare the bytes with the
            // `safetensors` crate: shape, dtype and data of every tensor.
            let host: HashMap<String, Tensor> = raw
                .iter()
                .map(|(k, t)| {
                    assert!(t.device().same_device(&device), "{k} device");
                    (k.clone(), t.to_device(&Device::Cpu).unwrap())
                })
                .collect();
            let back = dir.join(format!("back-{}.safetensors", crate::device::name(&device)));
            candle_core::safetensors::save(&host, &back).unwrap();
            let bytes = std::fs::read(&back).unwrap();
            let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
            for (name, dtype, shape, data) in &written {
                let view = st.tensor(name).unwrap();
                assert_eq!(view.dtype(), *dtype, "{name} dtype");
                assert_eq!(view.shape(), shape.as_slice(), "{name} shape");
                assert_eq!(
                    view.data(),
                    data.as_slice(),
                    "{name} bytes on {}",
                    crate::device::name(&device)
                );
            }
        }
    }

    #[test]
    fn take_reports_the_missing_key() {
        let mut raw = RawTensors::new();
        let err = take(&mut raw, "model.norm.weight").unwrap_err().to_string();
        assert!(err.contains("missing tensor `model.norm.weight`"), "{err}");
    }

    #[test]
    fn truncated_and_corrupt_files_are_errors_not_panics() {
        let dir = scratch("corrupt");
        let path = dir.join("m.safetensors");
        write_sample(&path);
        let bytes = std::fs::read(&path).unwrap();
        let cut = dir.join("cut.safetensors");
        std::fs::write(&cut, &bytes[..bytes.len() - 5]).unwrap();
        assert!(
            read_header(&cut).is_err(),
            "data range beyond the file must be rejected"
        );
        let junk = dir.join("junk.safetensors");
        std::fs::write(&junk, b"not a safetensors file at all").unwrap();
        assert!(read_header(&junk).is_err());
        assert!(load_raw_tensors(&junk, &Device::Cpu).is_err());
        assert!(load_raw_tensors(&dir.join("absent.safetensors"), &Device::Cpu).is_err());
    }

    #[test]
    fn sharded_index_merges_the_shards() {
        let dir = scratch("sharded");
        let a = [1u8, 2, 3, 4];
        let b = [5u8, 6, 7, 8, 9, 10, 11, 12];
        let va = [(
            "a".to_string(),
            TensorView::new(Dtype::U8, vec![4], &a).unwrap(),
        )];
        let vb = [(
            "b".to_string(),
            TensorView::new(Dtype::U8, vec![8], &b).unwrap(),
        )];
        safetensors::serialize_to_file(va, None, &dir.join("model-00001-of-00002.safetensors"))
            .unwrap();
        safetensors::serialize_to_file(vb, None, &dir.join("model-00002-of-00002.safetensors"))
            .unwrap();
        std::fs::write(
            dir.join("model.safetensors.index.json"),
            r#"{"metadata": {}, "weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();
        let raw = load_sharded(&dir, &Device::Cpu).unwrap();
        assert_eq!(raw.len(), 2);
        assert_eq!(raw["b"].to_vec1::<u8>().unwrap(), b);
        // A single file wins over an index.
        let single = [[1u8, 1]; 1].concat();
        let v = [(
            "only".to_string(),
            TensorView::new(Dtype::U8, vec![2], &single).unwrap(),
        )];
        safetensors::serialize_to_file(v, None, &dir.join("model.safetensors")).unwrap();
        let raw = load_sharded(&dir, &Device::Cpu).unwrap();
        assert_eq!(raw.keys().collect::<Vec<_>>(), vec!["only"]);
        assert!(load_sharded(&scratch("empty"), &Device::Cpu).is_err());
    }
}
