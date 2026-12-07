//! The options of the engines (`Qwen3Block::load_options`: the `q`/`k`/`v` and `gate`/`up`
//! projections read into the rows of one tensor each, and the bounds of the norm parameters)
//! against files that look like the layers of a Qwen3 model and are odd in every way the format
//! allows: quantized, dense, with and without biases, parts of different widths, dtypes, ranks,
//! without a weight, with zero rows, with the fused tensor already in the file, with a fused name
//! that collides.
//!
//! The reference is an independent planner written from the documented rules (a group of parts
//! fuses when every part has its weight, the fused weight is not in the file, the quantization
//! tensors are in all parts or none, the bias in all parts or none, and every tensor kind agrees in
//! dtype and in the dimensions after the first; the group happens whole or not at all), the bytes
//! of the `safetensors` crate, and the largest magnitudes computed from the bytes of the file. For
//! every case, on 1 and several threads with tiny chunks, on the CPU and on the GPU:
//!
//! 1. nothing panics;
//! 2. when a fused name collides with a tensor of the file the load is an `Err`, else it is `Ok`;
//! 3. every tensor of the result is a tensor of the file or the concatenation of the parts that the
//!    planner fused, byte for byte, with the shape and dtype that go with it, and every tensor of
//!    the file is in the result or consumed by exactly one fused tensor;
//! 4. the bounds are the entries that the engines need, with the exact value.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

mod common;

use std::{
    collections::{BTreeMap, BTreeSet, HashMap},
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
};

use chime_candle::{
    block::Qwen3Block,
    device::{Device, Tensor, name},
    loader::{BOUND_SUFFIX, load_raw_tensors_with},
};
use common::{Seen, devices, seen_from_loaded};
use safetensors::{Dtype, tensor::TensorView};

/// `SplitMix64`: a tiny deterministic generator, so that every run builds the same files.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }
}

/// A scratch directory removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new() -> Self {
        // (one directory per test: the tests of this file run at the same time)
        static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "chime-candle-fusion-fuzz-{}-{}",
            std::process::id(),
            NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// A tensor of the file as the generator makes it.
#[derive(Clone)]
struct Part {
    dtype: Dtype,
    shape: Vec<usize>,
    data: Vec<u8>,
}

type File = BTreeMap<String, Part>;

fn size_of(dtype: Dtype) -> usize {
    dtype.bitsize() / 8
}

fn random_bytes(rng: &mut Rng, n: usize) -> Vec<u8> {
    (0..n).map(|_| (rng.next() >> 24) as u8).collect()
}

fn put(file: &mut File, rng: &mut Rng, name: &str, dtype: Dtype, shape: &[usize]) {
    let n: usize = shape.iter().product::<usize>() * size_of(dtype);
    let data = random_bytes(rng, n);
    file.insert(
        name.to_string(),
        Part {
            dtype,
            shape: shape.to_vec(),
            data,
        },
    );
}

/// What a group is made of in the file.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Scenario {
    Quantized,
    QuantizedWithBias,
    Dense,
    WiderPart,
    PartWithoutWeight,
    ScalesOfAnotherDtype,
    BiasInSomeParts,
    DensePartAmongQuantized,
    FusedWeightInFile,
    FusedScalesInFile,
    ScalarWeight,
    NarrowerPart,
    ZeroRows,
}

fn scenario(rng: &mut Rng) -> Scenario {
    match rng.below(100) {
        0..40 => Scenario::Quantized,
        40..50 => Scenario::QuantizedWithBias,
        50..58 => Scenario::Dense,
        58..64 => Scenario::WiderPart,
        64..69 => Scenario::PartWithoutWeight,
        69..75 => Scenario::ScalesOfAnotherDtype,
        75..80 => Scenario::BiasInSomeParts,
        80..85 => Scenario::DensePartAmongQuantized,
        85..88 => Scenario::FusedWeightInFile,
        88..91 => Scenario::FusedScalesInFile,
        91..94 => Scenario::ScalarWeight,
        94..97 => Scenario::NarrowerPart,
        _ => Scenario::ZeroRows,
    }
}

/// The tensors of one group of projections (`q`, `k`, `v` or `gate`, `up`) of one layer.
fn add_group(file: &mut File, rng: &mut Rng, prefix: &str, fused: &str, parts: &[&str]) {
    let kind = scenario(rng);
    let bits = [3usize, 4, 8][rng.below(3)];
    let inp = [64usize, 128][rng.below(2)];
    let (wcols, gcols) = (inp * bits / 32, inp / 64);
    let sdtype = if rng.below(2) == 0 {
        Dtype::F16
    } else {
        Dtype::BF16
    };
    let rows: Vec<usize> = parts
        .iter()
        .map(|_| {
            if kind == Scenario::ZeroRows {
                0
            } else {
                rng.below(6)
            }
        })
        .collect();
    let odd = rng.below(parts.len());
    let dense = matches!(kind, Scenario::Dense);
    for (i, part) in parts.iter().enumerate() {
        let p = format!("{prefix}.{part}");
        let quantized_part = !dense && (kind != Scenario::DensePartAmongQuantized || i != odd);
        let weight_cols = match kind {
            Scenario::WiderPart if i == odd => wcols + 1,
            Scenario::NarrowerPart if i == odd => 0,
            _ if dense => inp,
            _ => wcols,
        };
        let weight_dtype = if dense { Dtype::F16 } else { Dtype::U32 };
        if kind == Scenario::ScalarWeight && i == odd {
            put(file, rng, &format!("{p}.weight"), Dtype::U32, &[]);
        } else if !(kind == Scenario::PartWithoutWeight && i == odd) {
            put(
                file,
                rng,
                &format!("{p}.weight"),
                weight_dtype,
                &[rows[i], weight_cols],
            );
        }
        if quantized_part {
            let this = if kind == Scenario::ScalesOfAnotherDtype && i == odd {
                if sdtype == Dtype::F16 {
                    Dtype::BF16
                } else {
                    Dtype::F16
                }
            } else {
                sdtype
            };
            put(file, rng, &format!("{p}.scales"), this, &[rows[i], gcols]);
            put(file, rng, &format!("{p}.biases"), this, &[rows[i], gcols]);
        }
        let has_bias = match kind {
            Scenario::QuantizedWithBias => true,
            Scenario::BiasInSomeParts => i != odd,
            _ => false,
        };
        if has_bias {
            put(file, rng, &format!("{p}.bias"), Dtype::F16, &[rows[i]]);
        }
    }
    let f = format!("{prefix}.{fused}");
    match kind {
        Scenario::FusedWeightInFile => {
            put(file, rng, &format!("{f}.weight"), Dtype::U32, &[2, wcols]);
        }
        Scenario::FusedScalesInFile => put(file, rng, &format!("{f}.scales"), sdtype, &[2, gcols]),
        _ => {}
    }
}

/// A layer, a file of `layers` of them, and a few tensors that are not part of any group.
fn random_file(rng: &mut Rng) -> (File, usize) {
    let layers = 1 + rng.below(3);
    let mut file = File::new();
    for layer in 0..layers {
        let prefix = format!("model.layers.{layer}");
        let hidden = 8 + rng.below(3);
        for norm in ["input_layernorm", "post_attention_layernorm"] {
            let dtype = [Dtype::F16, Dtype::BF16, Dtype::F32][rng.below(3)];
            put(
                &mut file,
                rng,
                &format!("{prefix}.{norm}.weight"),
                dtype,
                &[hidden],
            );
        }
        put(
            &mut file,
            rng,
            &format!("{prefix}.self_attn.q_norm.weight"),
            Dtype::F16,
            &[4],
        );
        add_group(
            &mut file,
            rng,
            &prefix,
            "self_attn.qkv_proj",
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        );
        add_group(
            &mut file,
            rng,
            &prefix,
            "mlp.gate_up_proj",
            &["mlp.gate_proj", "mlp.up_proj"],
        );
        for proj in ["self_attn.o_proj", "mlp.down_proj"] {
            put(
                &mut file,
                rng,
                &format!("{prefix}.{proj}.weight"),
                Dtype::U32,
                &[3, 8],
            );
            put(
                &mut file,
                rng,
                &format!("{prefix}.{proj}.scales"),
                Dtype::F16,
                &[3, 1],
            );
            put(
                &mut file,
                rng,
                &format!("{prefix}.{proj}.biases"),
                Dtype::F16,
                &[3, 1],
            );
        }
    }
    put(
        &mut file,
        rng,
        "model.embed_tokens.weight",
        Dtype::U32,
        &[3, 8],
    );
    put(&mut file, rng, "model.norm.weight", Dtype::F16, &[8]);
    (file, layers)
}

/// The result that the documented rules give: the tensors (without the bounds), the bounds, or
/// `None` when the load must be refused.
fn plan(file: &File, layers: usize) -> Option<(BTreeMap<String, Part>, BTreeSet<String>)> {
    let mut result = file.clone();
    let mut fused_names = BTreeSet::new();
    for layer in 0..layers {
        let prefix = format!("model.layers.{layer}");
        for (fused, parts) in [
            (
                "self_attn.qkv_proj",
                vec!["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            ),
            ("mlp.gate_up_proj", vec!["mlp.gate_proj", "mlp.up_proj"]),
        ] {
            let fused = format!("{prefix}.{fused}");
            let parts: Vec<String> = parts.iter().map(|p| format!("{prefix}.{p}")).collect();
            let has = |p: &str, suffix: &str| file.contains_key(&format!("{p}.{suffix}"));
            let all = |suffix: &str| parts.iter().all(|p| has(p, suffix));
            let none = |suffix: &str| parts.iter().all(|p| !has(p, suffix));
            if !all("weight") || has(&fused, "weight") {
                continue;
            }
            let quantized = all("scales") && all("biases");
            let dense = none("scales") && none("biases");
            if !quantized && !dense {
                continue;
            }
            let biased = all("bias");
            if !biased && !none("bias") {
                continue;
            }
            let mut suffixes = vec!["weight"];
            if quantized {
                suffixes.extend(["scales", "biases"]);
            }
            if biased {
                suffixes.push("bias");
            }
            // a fused name that the file has already is an error, whether or not the group fuses
            if suffixes.iter().any(|s| has(&fused, s)) {
                return None;
            }
            let compatible = suffixes.iter().all(|s| {
                let first = &file[&format!("{}.{s}", parts[0])];
                parts.iter().all(|p| {
                    let t = &file[&format!("{p}.{s}")];
                    t.dtype == first.dtype
                        && !t.shape.is_empty()
                        && !first.shape.is_empty()
                        && t.shape[1..] == first.shape[1..]
                })
            });
            if !compatible {
                continue;
            }
            for s in suffixes {
                let tensors: Vec<&Part> =
                    parts.iter().map(|p| &file[&format!("{p}.{s}")]).collect();
                let mut shape = tensors[0].shape.clone();
                shape[0] = tensors.iter().map(|t| t.shape[0]).sum();
                let data: Vec<u8> = tensors.iter().flat_map(|t| t.data.clone()).collect();
                for p in &parts {
                    result.remove(&format!("{p}.{s}"));
                }
                let key = format!("{fused}.{s}");
                result.insert(
                    key.clone(),
                    Part {
                        dtype: tensors[0].dtype,
                        shape,
                        data,
                    },
                );
                fused_names.insert(key);
            }
        }
    }
    Some((result, fused_names))
}

/// `f16` bits widened to `f32` bits.
fn f16_to_f32(bits: u16) -> f32 {
    let sign = u32::from(bits >> 15) << 31;
    let exp = u32::from((bits >> 10) & 0x1f);
    let frac = u32::from(bits & 0x3ff);
    f32::from_bits(match exp {
        0 if frac == 0 => sign,
        0 => {
            let shift = frac.leading_zeros() - 21;
            sign | ((113 - shift) << 23) | (((frac << shift) & 0x3ff) << 13)
        }
        0x1f => sign | 0x7f80_0000 | (frac << 13),
        _ => sign | ((exp + 112) << 23) | (frac << 13),
    })
}

/// The largest magnitude of the values of a float tensor, infinite when one is not finite.
fn largest(t: &Part) -> f32 {
    let values: Vec<f32> = match t.dtype {
        Dtype::F16 => t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
            .collect(),
        Dtype::BF16 => t
            .data
            .as_chunks::<2>()
            .0
            .iter()
            .map(|c| f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16))
            .collect(),
        Dtype::F32 => t
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect(),
        other => panic!("{other:?} has no bound"),
    };
    if values.iter().all(|v| v.is_finite()) {
        values.iter().fold(0.0, |m, v| m.max(v.abs()))
    } else {
        f32::INFINITY
    }
}

/// Whether the engines need the bound of the tensor `name` of the result.
fn wants_bound(name: &str, t: &Part) -> bool {
    let float = matches!(t.dtype, Dtype::F16 | Dtype::BF16 | Dtype::F32);
    let projection = [
        "q_proj",
        "k_proj",
        "v_proj",
        "qkv_proj",
        "gate_proj",
        "up_proj",
        "gate_up_proj",
    ]
    .iter()
    .any(|p| name.contains(&format!(".{p}.")));
    // (the head: the final norm and the scales and biases of the embedding table)
    let head = name.starts_with("model.embed_tokens.");
    float
        && (name.ends_with("layernorm.weight")
            || name == "model.norm.weight"
            || ((name.ends_with(".scales") || name.ends_with(".biases")) && (projection || head)))
}

fn write(path: &Path, file: &File) {
    let views: Vec<(String, TensorView<'_>)> = file
        .iter()
        .map(|(n, t)| {
            (
                n.clone(),
                TensorView::new(t.dtype, t.shape.clone(), &t.data).unwrap(),
            )
        })
        .collect();
    safetensors::serialize_to_file(views, None, path).unwrap();
}

fn check_case(
    case: usize,
    file: &File,
    layers: usize,
    path: &Path,
    device: &Device,
    threads: usize,
    chunk: usize,
) {
    let label = format!(
        "case {case} on {} with {threads} threads and chunks of {chunk}",
        name(device)
    );
    let planned = plan(file, layers);
    let options = Qwen3Block::load_options("model.layers", layers)
        .threads(threads)
        .chunk_bytes(chunk);
    let loaded = catch_unwind(AssertUnwindSafe(|| {
        load_raw_tensors_with(path, device, &options)
    }))
    .unwrap_or_else(|_| panic!("{label}: the loader panicked"));
    let Some((expected, fused)) = planned else {
        let e = loaded.err().unwrap_or_else(|| {
            panic!("{label}: a fused name collides with the file and the load succeeded")
        });
        assert!(
            e.to_string().contains("already a tensor"),
            "{label}: the wrong error: {e}"
        );
        return;
    };
    let raw = loaded.unwrap_or_else(|e| panic!("{label}: the load failed: {e}"));
    let mut sides: BTreeMap<String, Tensor> = BTreeMap::new();
    let mut tensors: HashMap<String, Tensor> = HashMap::new();
    for (n, t) in raw {
        if n.ends_with(BOUND_SUFFIX) {
            sides.insert(n, t);
        } else {
            tensors.insert(n, t);
        }
    }
    // the tensors: names, dtypes, shapes and every byte
    let got: Vec<Seen> = seen_from_loaded(&tensors);
    let want: Vec<Seen> = expected
        .iter()
        .map(|(n, t)| (n.clone(), t.dtype, t.shape.clone(), t.data.clone()))
        .collect();
    assert_eq!(
        got.iter().map(|s| (&s.0, s.1, &s.2)).collect::<Vec<_>>(),
        want.iter().map(|s| (&s.0, s.1, &s.2)).collect::<Vec<_>>(),
        "{label}: names, dtypes or shapes (fused: {fused:?})"
    );
    for (g, w) in got.iter().zip(&want) {
        assert!(g.3 == w.3, "{label}: the bytes of {} differ", g.0);
    }
    // the bounds: exactly the entries that the engines need, with the exact value
    let want_sides: BTreeMap<String, f32> = expected
        .iter()
        .filter(|(n, t)| wants_bound(n, t))
        .map(|(n, t)| (format!("{n}{BOUND_SUFFIX}"), largest(t)))
        .collect();
    assert_eq!(
        sides.keys().collect::<Vec<_>>(),
        want_sides.keys().collect::<Vec<_>>(),
        "{label}: the side entries"
    );
    for (n, t) in &sides {
        let v = t.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        assert_eq!(v.len(), 1, "{label}: {n}");
        assert_eq!(v[0].to_bits(), want_sides[n].to_bits(), "{label}: {n}");
    }
}

#[test]
fn odd_layer_files_load_like_the_concatenation_of_their_parts() {
    let scratch = Scratch::new();
    let path = scratch.0.join("m.safetensors");
    let devices = devices();
    let mut rng = Rng(0x00C0_FFEE);
    let (mut fused_cases, mut refused_cases, mut collisions) = (0, 0, 0);
    for case in 0..240 {
        let (file, layers) = random_file(&mut rng);
        write(&path, &file);
        match plan(&file, layers) {
            None => collisions += 1,
            Some((_, fused)) if fused.is_empty() => refused_cases += 1,
            Some(_) => fused_cases += 1,
        }
        for (i, device) in devices.iter().enumerate() {
            // the GPU gets a third of the cases
            if i > 0 && case % 3 != 0 {
                continue;
            }
            for (threads, chunk) in [(1, 4 << 20), (3, 7), (4, 64)] {
                check_case(case, &file, layers, &path, device, threads, chunk);
            }
        }
    }
    eprintln!(
        "240 files: {fused_cases} with fused tensors, {refused_cases} where every group stayed as \
         it is, {collisions} refused for a fused name that the file has; {} devices",
        devices.len()
    );
    assert!(fused_cases > 100 && refused_cases > 0 && collisions > 0);
}

/// The layer count of a configuration file is what a hostile pack says it is: with 50 million
/// layers the planner of the options plans the layers that the file HAS, and the load of the same
/// file is the one of the true count, bit for bit, in no time (the planner used to walk the
/// numbers up to the count, minutes for 10^9, before the first error of a load that was bound to
/// fail at the first layer that the file lacks). With fewer layers than the file has it plans the
/// first ones only, as the independent planner does.
#[test]
fn a_layer_count_far_beyond_the_file_is_planned_from_the_file() {
    let scratch = Scratch::new();
    let path = scratch.0.join("m.safetensors");
    let mut rng = Rng(0x0DD_5EED);
    let (file, layers) = loop {
        let (file, layers) = random_file(&mut rng);
        if layers >= 2 && plan(&file, layers).is_some_and(|(_, fused)| fused.len() >= 2) {
            break (file, layers);
        }
    };
    write(&path, &file);
    for count in [0, 1, layers, 50_000_000] {
        let started = std::time::Instant::now();
        let raw = load_raw_tensors_with(
            &path,
            &Device::Cpu,
            &Qwen3Block::load_options("model.layers", count),
        )
        .unwrap();
        let took = started.elapsed();
        let tensors: HashMap<String, Tensor> = raw
            .into_iter()
            .filter(|(n, _)| !n.ends_with(BOUND_SUFFIX))
            .collect();
        let got = seen_from_loaded(&tensors);
        let (expected, _) = plan(&file, count.min(layers)).unwrap();
        let want: Vec<Seen> = expected
            .into_iter()
            .map(|(n, t)| (n, t.dtype, t.shape, t.data))
            .collect();
        assert!(
            got == want,
            "a count of {count} layers (the file has {layers}): the tensors of the load are not \
             the planned ones"
        );
        assert!(
            took < std::time::Duration::from_secs(5),
            "a count of {count} layers: the load took {took:?}"
        );
    }
}
