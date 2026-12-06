//! Gate K.3: the loader reads the real model packs tensor for tensor equal to the `safetensors`
//! crate (shape, dtype and a checksum of every element) on CPU and Metal:
//! `models/base/neural/model.safetensors`, the Pro 1.7B and the 0.6B voice packs; and, with the
//! options the engines load with (`Qwen3Block::load_options`: the `q`, `k` and `v` and the `gate`
//! and `up` projections read into the rows of one tensor each, the bounds of the quantization
//! parameters), the fused tensors are the concatenation of what the crate reads and the bounds are
//! the largest magnitudes of the values of the file (the packs of the Pinyin, voice, edit tagger
//! and rewrite engines, 1 and 4 threads, chunks of 4 MiB and 256 KiB).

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

use std::{
    collections::{HashMap, HashSet},
    path::Path,
    time::Instant,
};

use chime_candle::{
    block::Qwen3Block,
    device::{DType, Device, name, synchronize},
    loader::{BOUND_SUFFIX, load_raw_tensors, load_raw_tensors_with, read_header},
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

/// The element type of the loader for the one of the file.
fn candle_dtype(dtype: Dtype) -> DType {
    match dtype {
        Dtype::U32 => DType::U32,
        Dtype::F16 => DType::F16,
        Dtype::BF16 => DType::BF16,
        Dtype::F32 => DType::F32,
        Dtype::I32 => DType::I32,
        other => panic!("unexpected {other:?}"),
    }
}

/// The tensors of the file that the fused tensor `name` is made of, in row order.
fn fusion_parts(name: &str) -> Option<Vec<String>> {
    const FUSED: [(&str, &[&str]); 2] = [
        (
            "self_attn.qkv_proj",
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        ),
        ("mlp.gate_up_proj", &["mlp.gate_proj", "mlp.up_proj"]),
    ];
    FUSED.iter().find_map(|(fused, parts)| {
        let (layer, parameter) = name.split_once(&format!(".{fused}."))?;
        Some(
            parts
                .iter()
                .map(|part| format!("{layer}.{part}.{parameter}"))
                .collect(),
        )
    })
}

/// The largest magnitude of the values (widened to `f32`), infinite when one is not finite.
fn largest_magnitude(words: &[u32]) -> f32 {
    let mut largest = 0.0_f32;
    for &word in words {
        let v = f32::from_bits(word);
        if !v.is_finite() {
            return f32::INFINITY;
        }
        largest = largest.max(v.abs());
    }
    largest
}

/// The options of the engines on a real pack: every tensor of the result is what the `safetensors`
/// crate reads (a fused one is the concatenation of its parts, byte for byte), every tensor of the
/// file is in the result or a part of a fused tensor of it (never both), and the bounds are the
/// largest magnitudes of the values of the file.
fn check_fused_pack(path: &Path, bounds: bool) {
    let bytes = std::fs::read(path).expect("read pack");
    let st = SafeTensors::deserialize(&bytes).expect("safetensors");
    let mut layers = 0;
    while st
        .tensor(&format!("model.layers.{layers}.self_attn.q_proj.weight"))
        .is_ok()
    {
        layers += 1;
    }
    assert!(layers > 0, "{}: no layer", path.display());
    for device in devices() {
        for (threads, chunk) in [(1, 4 << 20), (4, 256 << 10)] {
            let options = if bounds {
                Qwen3Block::load_options("model.layers", layers)
            } else {
                Qwen3Block::fusion_options("model.layers", layers)
            }
            .threads(threads)
            .chunk_bytes(chunk);
            let start = Instant::now();
            let raw = load_raw_tensors_with(path, &device, &options).expect("load");
            let loaded = start.elapsed();
            synchronize(&device).expect("sync");
            let label = format!(
                "{} on {}, {threads} threads, chunks of {chunk} B",
                path.display(),
                name(&device)
            );
            let mut consumed: HashSet<String> = HashSet::new();
            let mut expected: HashMap<String, f32> = HashMap::new();
            let (mut fused, mut sides) = (0usize, 0usize);
            for (name_, t) in &raw {
                if name_.ends_with(BOUND_SUFFIX) {
                    sides += 1;
                    continue;
                }
                assert!(t.device().same_device(&device), "{label}: {name_}: device");
                let (words, dtype, dims) = if let Ok(view) = st.tensor(name_) {
                    (
                        file_words(view.dtype(), view.data()),
                        view.dtype(),
                        view.shape().to_vec(),
                    )
                } else {
                    let parts = fusion_parts(name_).unwrap_or_else(|| {
                        panic!("{label}: {name_} is neither in the file nor a fusion")
                    });
                    let views: Vec<_> = parts
                        .iter()
                        .map(|p| st.tensor(p).expect("a part is in the file"))
                        .collect();
                    let (mut words, mut rows) = (Vec::new(), 0);
                    for (part, view) in parts.iter().zip(&views) {
                        assert_eq!(view.dtype(), views[0].dtype(), "{label}: {part}: dtype");
                        assert_eq!(view.shape()[1..], views[0].shape()[1..], "{label}: {part}");
                        rows += view.shape()[0];
                        words.extend(file_words(view.dtype(), view.data()));
                        assert!(consumed.insert(part.clone()), "{label}: {part} fused twice");
                    }
                    let mut dims = views[0].shape().to_vec();
                    dims[0] = rows;
                    fused += 1;
                    (words, views[0].dtype(), dims)
                };
                assert_eq!(t.dims(), dims.as_slice(), "{label}: {name_}: shape");
                assert_eq!(t.dtype(), candle_dtype(dtype), "{label}: {name_}: dtype");
                assert!(
                    words == device_words(t),
                    "{label}: {name_}: elements differ"
                );
                if matches!(dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32) {
                    expected.insert(name_.clone(), largest_magnitude(&words));
                }
            }
            for name_ in st.names() {
                let (in_result, in_fusion) = (raw.contains_key(name_), consumed.contains(name_));
                assert!(
                    in_result != in_fusion,
                    "{label}: {name_}: in the result {in_result}, in a fusion {in_fusion}"
                );
            }
            assert_eq!(
                raw.len(),
                st.len() - consumed.len() + fused + sides,
                "{label}"
            );
            assert_eq!(
                fused,
                layers * 6,
                "{label}: weight, scales and biases of 2 fusions"
            );
            if bounds {
                for (name_, t) in &raw {
                    let Some(base) = name_.strip_suffix(BOUND_SUFFIX) else {
                        continue;
                    };
                    assert_eq!(t.dtype(), DType::F32, "{label}: {name_}");
                    assert!(t.device().is_cpu(), "{label}: {name_}: on the host");
                    let got = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
                    let want = expected
                        .get(base)
                        .unwrap_or_else(|| panic!("{label}: {name_}: no float tensor {base}"));
                    assert_eq!(got.len(), 1, "{label}: {name_}");
                    assert_eq!(got[0].to_bits(), want.to_bits(), "{label}: {name_}");
                }
                // the bounds that the check of the fused norm products of every layer needs
                for layer in 0..layers {
                    for what in [
                        "input_layernorm.weight",
                        "post_attention_layernorm.weight",
                        "self_attn.qkv_proj.scales",
                        "self_attn.qkv_proj.biases",
                        "mlp.gate_up_proj.scales",
                        "mlp.gate_up_proj.biases",
                    ] {
                        let side = format!("model.layers.{layer}.{what}{BOUND_SUFFIX}");
                        assert!(raw.contains_key(&side), "{label}: {side} is missing");
                    }
                }
            } else {
                assert_eq!(sides, 0, "{label}: no side entry was asked for");
            }
            eprintln!(
                "{label}: {} tensors of the file -> {} in the result ({fused} fused, {sides} \
                 bounds), equal to the safetensors crate; loaded in {loaded:?}",
                st.len(),
                raw.len() - sides,
            );
        }
    }
}

#[test]
fn the_fused_loads_of_the_real_packs_are_the_concatenations_of_what_the_crate_reads() {
    for (rel, bounds) in [
        ("base/neural/model.safetensors", true),
        (
            "voice-0.6b/qwen3-asr-0.6b-a4e8d4-g64/model.safetensors",
            true,
        ),
        ("voice-pro-1.7b/pro-1.7b-a4e8d4-g64/model.safetensors", true),
        ("edit-tagger/edit_tagger/model.safetensors", true),
        ("rewrite-run-nolora/model.safetensors", false),
    ] {
        if let Some(path) = model_path(rel) {
            check_fused_pack(&path, bounds);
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
