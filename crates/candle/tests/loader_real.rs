//! Gate K.3: the loader reads the real model packs tensor for tensor equal to the `safetensors`
//! crate (shape, dtype and a checksum of every element) on CPU and Metal:
//! `models/base/neural/model.safetensors`, the Pro 1.7B and the 0.6B voice packs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]

mod common;

use std::{path::Path, time::Instant};

use chime_candle::{
    device::{DType, Device, name},
    loader::{load_raw_tensors, read_header},
};
use common::{devices, model_path, reference, seen_from_loaded};
use safetensors::{Dtype, SafeTensors};

const FNV_OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

/// FNV-1a over 32-bit words.
fn fnv(words: impl IntoIterator<Item = u32>, mut h: u64) -> u64 {
    for w in words {
        for b in w.to_le_bytes() {
            h = (h ^ u64::from(b)).wrapping_mul(FNV_PRIME);
        }
    }
    h
}

/// Exact `f16` -> `f32` bit pattern.
fn f16_bits_to_f32(bits: u16) -> u32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    match exp {
        0 if frac == 0 => sign,
        0 => {
            let shift = frac.leading_zeros() - 21; // normalize the subnormal
            sign | ((113 - shift) << 23) | (((frac << shift) & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    }
}

/// The 32-bit words that identify the elements of a file tensor (the raw word for
/// `U32`/`F32`/`I32`, the exactly widened `f32` for `F16`/`BF16`).
fn file_words(dtype: Dtype, data: &[u8]) -> Vec<u32> {
    match dtype {
        Dtype::U32 | Dtype::F32 | Dtype::I32 => data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| u32::from_le_bytes(*c))
            .collect(),
        Dtype::F16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_bits_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        Dtype::BF16 => data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| u32::from(u16::from_le_bytes(*c)) << 16)
            .collect(),
        other => panic!("unexpected dtype {other:?} in a model pack"),
    }
}

/// The same words for a tensor loaded on a device.
fn device_words(t: &chime_candle::device::Tensor) -> Vec<u32> {
    let host = t
        .to_device(&Device::Cpu)
        .expect("to cpu")
        .flatten_all()
        .expect("flatten");
    match t.dtype() {
        DType::U32 => host.to_vec1::<u32>().expect("u32"),
        DType::I32 => host
            .to_vec1::<i32>()
            .expect("i32")
            .into_iter()
            .map(i32::cast_unsigned)
            .collect(),
        DType::F32 => host
            .to_vec1::<f32>()
            .expect("f32")
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        DType::F16 | DType::BF16 => host
            .to_dtype(DType::F32)
            .expect("widen")
            .to_vec1::<f32>()
            .expect("f32")
            .into_iter()
            .map(f32::to_bits)
            .collect(),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn check_pack(path: &Path) {
    let bytes = std::fs::read(path).expect("read pack");
    let st = SafeTensors::deserialize(&bytes).expect("safetensors");
    let header = read_header(path).expect("header");
    assert_eq!(header.len(), st.len(), "the header lists every tensor");
    for device in devices() {
        let start = Instant::now();
        let raw = load_raw_tensors(path, &device).expect("load");
        let loaded = start.elapsed();
        // the device work of the loads (uploads) is complete before the comparison starts
        chime_candle::device::synchronize(&device).expect("sync");
        assert_eq!(raw.len(), st.len(), "tensor count");
        let (mut checksum_file, mut checksum_dev, mut elements) = (FNV_OFFSET, FNV_OFFSET, 0usize);
        let mut names: Vec<&String> = raw.keys().collect();
        names.sort();
        for name_ in names {
            let view = st.tensor(name_).expect("tensor in file");
            let t = &raw[name_];
            assert_eq!(t.dims(), view.shape(), "{name_}: shape");
            let want_dtype = match view.dtype() {
                Dtype::U32 => DType::U32,
                Dtype::F16 => DType::F16,
                Dtype::BF16 => DType::BF16,
                Dtype::F32 => DType::F32,
                Dtype::I32 => DType::I32,
                other => panic!("unexpected {other:?}"),
            };
            assert_eq!(t.dtype(), want_dtype, "{name_}: dtype");
            assert!(t.device().same_device(&device), "{name_}: device");
            let (a, b) = (file_words(view.dtype(), view.data()), device_words(t));
            assert!(a == b, "{name_}: elements differ");
            elements += a.len();
            checksum_file = fnv(a, checksum_file);
            checksum_dev = fnv(b, checksum_dev);
        }
        assert_eq!(checksum_file, checksum_dev);
        let mb = bytes.len() as f64 / 1e6;
        eprintln!(
            "{} on {}: {} tensors, {elements} elements, {mb:.0} MB equal to the safetensors crate \
             (FNV-1a {checksum_dev:016x}); loaded in {loaded:?} ({:.0} MB/s)",
            path.file_name().and_then(|n| n.to_str()).unwrap_or("?"),
            name(&device),
            st.len(),
            mb / loaded.as_secs_f64()
        );
    }
}

#[test]
fn the_pinyin_pack_loads_tensor_for_tensor_equal() {
    if let Some(dir) = model_path("base/neural") {
        check_pack(&dir.join("model.safetensors"));
    }
}

#[test]
fn the_voice_packs_load_tensor_for_tensor_equal() {
    for rel in [
        "voice-pro-1.7b/pro-1.7b-a4e8d4-g64/model.safetensors",
        "voice-0.6b/qwen3-asr-0.6b-a4e8d4-g64/model.safetensors",
    ] {
        if let Some(path) = model_path(rel) {
            check_pack(&path);
        }
    }
}

/// Every `*.safetensors` file below `dir`, recursively.
fn safetensors_files(dir: &Path, out: &mut Vec<std::path::PathBuf>) {
    let mut entries: Vec<_> = std::fs::read_dir(dir)
        .expect("read_dir")
        .map(|e| e.expect("entry").path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            safetensors_files(&path, out);
        } else if path.extension().is_some_and(|e| e == "safetensors") {
            out.push(path);
        }
    }
}

/// Every model file on this machine (the packs, the adapters, the drafters, the VAD weights of the
/// app bundle, ...) passes the strict validation of the loader: the header the loader reads is the
/// one the `safetensors` crate reads (names, dtypes, shapes, byte ranges), and the files up to
/// 64 MB load tensor for tensor equal to the crate on every device (the three big packs are
/// covered above).
#[test]
fn every_local_safetensors_file_is_read_like_the_crate() {
    let Some(root) = model_path("") else {
        return;
    };
    let mut files = Vec::new();
    safetensors_files(&root, &mut files);
    assert!(!files.is_empty(), "no safetensors file below {root:?}");
    let (mut headers, mut loaded, mut tensors) = (0, 0, 0);
    for path in &files {
        let bytes = std::fs::read(path).expect("read");
        let (n, meta) = SafeTensors::read_metadata(&bytes)
            .unwrap_or_else(|e| panic!("{}: the crate rejects a real file: {e}", path.display()));
        let header = read_header(path)
            .unwrap_or_else(|e| panic!("{}: the loader rejects a real file: {e}", path.display()));
        assert_eq!(header.len(), meta.tensors().len(), "{}", path.display());
        let data_len = (bytes.len() - 8 - n) as u64;
        let mut end = 0;
        for info in &header {
            let want = meta.info(&info.name).expect("the crate lists the tensor");
            assert_eq!(
                (info.offset, info.offset + info.bytes),
                (want.data_offsets.0 as u64, want.data_offsets.1 as u64),
                "{}: {} byte range",
                path.display(),
                info.name
            );
            assert_eq!(info.shape, want.shape, "{} {}", path.display(), info.name);
            assert_eq!(
                safetensors::Dtype::from(info.dtype),
                want.dtype,
                "{} {}",
                path.display(),
                info.name
            );
            end = end.max(info.offset + info.bytes);
        }
        assert_eq!(
            end,
            data_len,
            "{}: the tensors tile the data",
            path.display()
        );
        headers += 1;
        tensors += header.len();
        if bytes.len() <= 64 << 20 {
            let want = reference(&bytes).expect("the crate reads it");
            for device in devices() {
                let raw = load_raw_tensors(path, &device)
                    .unwrap_or_else(|e| panic!("{}: {e}", path.display()));
                assert!(
                    seen_from_loaded(&raw) == want,
                    "{} on {}: tensors differ",
                    path.display(),
                    name(&device)
                );
            }
            loaded += 1;
        }
    }
    eprintln!(
        "{headers} files / {tensors} tensors validated like the crate, {loaded} of them loaded \
         bit-exactly on {:?}",
        devices().iter().map(name).collect::<Vec<_>>()
    );
}
