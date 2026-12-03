//! Header-only `.safetensors` inspection: answers "which tensors does this file contain?"
//! without reading (or, for MLX, evaluating) any tensor data.

use std::{
    collections::HashMap,
    fs::File,
    io::{self, Read},
    path::Path,
};

use crate::NnError;

fn read_header_json(path: &Path) -> Result<serde_json::Value, NnError> {
    let io_err = |e: io::Error| NnError::Parse(format!("{}: {e}", path.display()));
    let mut f = File::open(path).map_err(io_err)?;
    let mut len_buf = [0u8; 8];
    f.read_exact(&mut len_buf).map_err(io_err)?;
    let header_len = usize::try_from(u64::from_le_bytes(len_buf))
        .map_err(|_| NnError::Parse("safetensors header length overflow".into()))?;
    if header_len > 64 * 1024 * 1024 {
        return Err(NnError::Parse(format!(
            "implausible safetensors header length {header_len}"
        )));
    }
    let mut header = vec![0u8; header_len];
    f.read_exact(&mut header).map_err(io_err)?;
    serde_json::from_slice(&header).map_err(|e| NnError::Parse(e.to_string()))
}

/// Returns the tensor names stored in `path` (excludes the `__metadata__` entry).
///
/// # Errors
///
/// Returns [`NnError::Parse`] if the file cannot be read or has a malformed header.
pub fn tensor_names(path: &Path) -> Result<Vec<String>, NnError> {
    let json = read_header_json(path)?;
    let obj = json
        .as_object()
        .ok_or_else(|| NnError::Parse("safetensors header is not a JSON object".into()))?;
    Ok(obj
        .keys()
        .filter(|k| k.as_str() != "__metadata__")
        .cloned()
        .collect())
}

/// Returns `true` if `path` contains a tensor called `name` (header read only).
///
/// # Errors
///
/// Returns [`NnError::Parse`] if the file cannot be read or has a malformed header.
pub fn has_tensor(path: &Path, name: &str) -> Result<bool, NnError> {
    let json = read_header_json(path)?;
    Ok(json.get(name).is_some())
}

/// One decoded tensor: `(shape, row-major f32 data)`.
pub type HostTensor = (Vec<usize>, Vec<f32>);

fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    let out = if exp == 0 {
        if frac == 0 {
            sign
        } else {
            // Subnormal half: renormalize.
            let mut e = 127 - 15 + 1;
            let mut f = frac;
            while f & 0x400 == 0 {
                f <<= 1;
                e -= 1;
            }
            sign | (e << 23) | ((f & 0x3ff) << 13)
        }
    } else if exp == 0x1f {
        sign | 0x7f80_0000 | (frac << 13)
    } else {
        sign | ((exp + 127 - 15) << 23) | (frac << 13)
    };
    f32::from_bits(out)
}

/// Reads every tensor of a `.safetensors` file into host `f32` (accepts `F32`, `F16`, `BF16`, and
/// `I32`/`U32`/`I64` id tensors, converted exactly for magnitudes below 2^24).
///
/// Intended for small CPU-resident weights (VAD, heads, reference backend); large model weights
/// go through each backend's own loader.
///
/// # Errors
///
/// Returns [`NnError::Parse`] on I/O errors, malformed files or unsupported dtypes.
pub fn read_all_f32(path: &Path) -> Result<HashMap<String, HostTensor>, NnError> {
    let bytes =
        std::fs::read(path).map_err(|e| NnError::Parse(format!("{}: {e}", path.display())))?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| NnError::Parse(format!("{}: {e}", path.display())))?;
    let mut out = HashMap::new();
    for (name, view) in st.tensors() {
        let data: Vec<f32> = match view.dtype() {
            safetensors::Dtype::F32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            safetensors::Dtype::F16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            safetensors::Dtype::BF16 => view
                .data()
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
                .collect(),
            #[allow(clippy::cast_precision_loss)]
            safetensors::Dtype::I32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as f32)
                .collect(),
            #[allow(clippy::cast_precision_loss)]
            safetensors::Dtype::U32 => view
                .data()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| u32::from_le_bytes(*c) as f32)
                .collect(),
            #[allow(clippy::cast_precision_loss)]
            safetensors::Dtype::I64 => view
                .data()
                .as_chunks::<8>()
                .0
                .iter()
                .map(|c| i64::from_le_bytes(*c) as f32)
                .collect(),
            other => {
                return Err(NnError::Parse(format!(
                    "{name}: unsupported dtype {other:?} for host f32 read"
                )));
            }
        };
        out.insert(name, (view.shape().to_vec(), data));
    }
    Ok(out)
}

#[cfg(test)]
#[allow(clippy::expect_used)]
mod tests {
    use super::*;

    #[test]
    fn peeks_tensor_names_without_reading_data() {
        let data = [0u8; 8];
        let view = safetensors::tensor::TensorView::new(safetensors::Dtype::F32, vec![2], &data)
            .expect("view");
        let bytes = safetensors::serialize([("score_head.0.weight", view)], None).expect("ser");
        let dir = std::env::temp_dir().join(format!("chime-nn-st-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("m.safetensors");
        std::fs::write(&path, bytes).expect("write");
        assert!(has_tensor(&path, "score_head.0.weight").expect("peek"));
        assert!(!has_tensor(&path, "nope").expect("peek"));
        assert_eq!(
            tensor_names(&path).expect("names"),
            vec!["score_head.0.weight"]
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
