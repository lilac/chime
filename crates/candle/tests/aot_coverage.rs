//! The quantized Metal kernels of every pack that Chime ships are compiled when the kit is built,
//! not by the first product of the process that loads the pack.
//!
//! A format that the build did not compile makes the process compile a kernel library the first
//! time it computes with a pack that has it (0.1 to 0.5 s each, more on a loaded machine: the
//! voice engines of the Pro pack would pay for two, the tagger and the rewrite engine for
//! three). Which formats are compiled is decided by `CANDLE_METAL_AOT_AFFINE` of the build, set
//! for every build of this repository in `.cargo/config.toml`. These tests fail when the list is
//! missing a format that a pack needs:
//!
//! * `PACKS` is the table of what each pack needs: bits, group size, the data type of the scales in
//!   the file, and the activation types the engines compute with on a GPU (the engine code and the
//!   pipelines recorded in `warmup/*.txt` say which: f16 for the Pinyin and voice engines, f32 or
//!   bf16 for the tagger and the rewrite engine; `chime_candle::tf32` has the same table, and a
//!   test below keeps the two in step);
//! * with the packs at hand (`CHIME_MODELS`), the table is checked against their headers and
//!   configs, so that a new pack, or a new quantization of an old one, makes it fail until it is
//!   updated;
//! * the formats of the pipelines in the warm-up manifests are needed as well;
//! * every format that is needed must be in `candle_nn::affine::precompiled_metal_formats()`, and a
//!   product of each, on a device of its own, compiles no kernel library from source;
//! * the kernels for the neural accelerators of the M5 (the sources `affine_quantized_nax` and
//!   `gemm_nax`, Metal 4) are compiled ahead of time into a second table of libraries, which exists
//!   only when the build had Xcode 26 or later (`CANDLE_METAL_AOT_NAX=off` leaves it out): every
//!   pipeline of the manifests, the NAX ones included, must have its library in a table, every
//!   source of the fork must have one, and on a machine with the accelerators the products that
//!   reach them compile nothing from source either: the `f16` ones of every pack, and the `f32`
//!   ones of the two engines that run them at the precision of TF32 (the rewrite model and the edit
//!   tagger ask for it when they load, `chime_candle::tf32`).
//!
//! A build without precompiled kernels (no Xcode or no Metal toolchain at build time: the build
//! only warns) has nothing to check: the tests print `SKIP` and pass, unless `CHIME_REQUIRE_AOT=1`
//! (what a release build and CI should set, next to `CANDLE_METAL_AOT=require`), which turns the
//! skip into a failure. The same goes for the second table (Xcode 26 or later), unless the build
//! was told to leave it out (`CANDLE_METAL_AOT_NAX=off`). `CHIME_REQUIRE_FIXTURES=1` does the same
//! for the missing packs.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::too_many_lines
)]

mod common;

use std::{
    collections::{BTreeSet, HashMap, HashSet},
    path::Path,
};

#[cfg(target_vendor = "apple")]
use candle_metal_kernels::{
    aot::{is_precompiled, precompiled_libraries, precompiled_metal4_libraries},
    nax_supported, parse_manifest,
    source::Source,
};
#[cfg(target_vendor = "apple")]
use candle_nn::affine::AffineQTensor;
use candle_nn::affine::{precompiled_metal_formats, precompiled_metal_nax_formats};
#[cfg(target_vendor = "apple")]
use chime_candle::device::{Device, Tensor};
use chime_candle::{
    device::{DType, manifests::ALL as MANIFESTS},
    loader::read_header,
    tf32::{self, Engine},
};
use common::model_path;

/// A quantized format and the types it is used with: bits, group size, activation type, scale type.
type Format = (usize, usize, DType, DType);

/// What a pack of the product needs.
struct Pack {
    name: &'static str,
    /// The engine that runs the pack (its row of the table of the TF32 policy).
    engine: Engine,
    /// The weights and the config with `quantization.group_size`, relative to `CHIME_MODELS`.
    weights: &'static str,
    config: &'static str,
    /// The bits per value of every quantized matrix of the pack, from the headers.
    bits: &'static [usize],
    /// The scale type in the file.
    scales: DType,
    /// The activation types the engines of the pack compute with on a GPU.
    activations: &'static [DType],
}

const GROUP: usize = 64;

/// The packs of the product, from their safetensors headers (checked by
/// `the_table_is_what_the_headers_of_the_packs_say`).
const PACKS: &[Pack] = &[
    Pack {
        name: "Pinyin reranker (4 bit layers, 8 bit embedding)",
        engine: Engine::Pinyin,
        weights: "base/neural/model.safetensors",
        config: "base/neural/config.json",
        bits: &[4, 8],
        scales: DType::F16,
        activations: &[DType::F16],
    },
    Pack {
        name: "Pinyin draft head (EAGLE ghost)",
        engine: Engine::Pinyin,
        weights: "base/neural/eagle_ghost.safetensors",
        config: "base/neural/eagle_config.json",
        bits: &[4],
        scales: DType::F16,
        activations: &[DType::F16],
    },
    Pack {
        name: "voice 0.6B (4 bit decoder, 8 bit audio tower and embedding)",
        engine: Engine::Voice,
        weights: "voice-0.6b/qwen3-asr-0.6b-a4e8d4-g64/model.safetensors",
        config: "voice-0.6b/qwen3-asr-0.6b-a4e8d4-g64/voice_config.json",
        bits: &[4, 8],
        scales: DType::F16,
        activations: &[DType::F16],
    },
    Pack {
        name: "voice Pro 1.7B (3 bit decoder, 4 bit audio tower, 6 bit embedding)",
        engine: Engine::Voice,
        weights: "voice-pro-1.7b/pro-1.7b-a4e8d4-g64/model.safetensors",
        config: "voice-pro-1.7b/pro-1.7b-a4e8d4-g64/voice_config.json",
        bits: &[3, 4, 6],
        scales: DType::F16,
        activations: &[DType::F16],
    },
    Pack {
        name: "voice draft head (EAGLE)",
        engine: Engine::Voice,
        weights: "voice-0.6b+eagle-mechanics/eagle_draft.safetensors",
        config: "voice-0.6b+eagle-mechanics/eagle_config.json",
        bits: &[4],
        scales: DType::F16,
        activations: &[DType::F16],
    },
    Pack {
        name: "edit tagger (4 bit, bf16 scales; f32 or bf16 backbone)",
        engine: Engine::Tagger,
        weights: "edit-tagger/edit_tagger/model.safetensors",
        config: "edit-tagger/edit_tagger/config.json",
        bits: &[4],
        scales: DType::BF16,
        activations: &[DType::F32, DType::BF16],
    },
    Pack {
        name: "rewrite Qwen3-1.7B (4 bit, bf16 scales; f32 or bf16 compute)",
        engine: Engine::Rewrite,
        weights: "rewrite-base/Qwen3-1.7B-4bit/model.safetensors",
        config: "rewrite-base/Qwen3-1.7B-4bit/config.json",
        bits: &[4],
        scales: DType::BF16,
        activations: &[DType::F32, DType::BF16],
    },
];

/// Formats that the engines use and that no pack's header says: the tagger converts the scales of
/// its embedding to f32 for the lookup (found in the manifest `warmup/edit_tagger.txt`).
const EXTRA: &[Format] = &[(4, GROUP, DType::F32, DType::F32)];

fn require_aot() -> bool {
    std::env::var_os("CHIME_REQUIRE_AOT").is_some_and(|v| !v.is_empty() && v != "0")
}

fn require_fixtures() -> bool {
    std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
}

/// The formats that the packs of `PACKS` need, from the table.
#[cfg(target_vendor = "apple")]
fn table_formats() -> HashSet<Format> {
    let mut formats: HashSet<Format> = EXTRA.iter().copied().collect();
    for pack in PACKS {
        for &bits in pack.bits {
            for &activation in pack.activations {
                formats.insert((bits, GROUP, activation, pack.scales));
            }
        }
    }
    formats
}

/// `(bits, group, activation, scale type)` of a pipeline of a manifest that is an affine kernel.
fn manifest_formats(manifest: &str) -> HashSet<Format> {
    manifest_formats_of(manifest, "AffineQuantized")
}

/// Like [`manifest_formats`] for the lines of another affine source (`AffineQuantizedNax`).
fn manifest_formats_of(manifest: &str, source: &str) -> HashSet<Format> {
    let mut formats = HashSet::new();
    for line in manifest.lines().filter(|l| !l.starts_with('#')) {
        let mut fields = line.split('\t');
        if fields.next() != Some(source) {
            continue;
        }
        let defines = fields.nth(2).unwrap_or_default().replace("\\n", "\n");
        let value = |name: &str| {
            defines.lines().find_map(|l| {
                l.strip_prefix("#define ")?
                    .strip_prefix(name)?
                    .strip_prefix(' ')
            })
        };
        let dtype = |name: &str| match value(name) {
            Some("half") => DType::F16,
            Some("bfloat") => DType::BF16,
            Some("float") => DType::F32,
            other => panic!("{name} of {line:?} is {other:?}"),
        };
        let number = |name: &str| value(name).and_then(|v| v.trim().parse::<usize>().ok());
        formats.insert((
            number("AFFINE_BITS").unwrap_or_else(|| panic!("no bits in {line:?}")),
            number("AFFINE_GROUP").unwrap_or_else(|| panic!("no group in {line:?}")),
            dtype("AFFINE_T"),
            dtype("AFFINE_S"),
        ));
    }
    formats
}

fn describe(format: Format) -> String {
    let (bits, group, dtype, scale_dtype) = format;
    format!("{bits}:{group}:{dtype:?}:{scale_dtype:?}")
}

/// The product of a tensor of `format` with one row, on `device`.
#[cfg(target_vendor = "apple")]
fn product(device: &Device, format: Format) {
    product_of(device, format, 1, (8, format.1));
}

/// The product of a matrix `[n, k]` of `format` with `rows` rows, on `device`.
#[cfg(target_vendor = "apple")]
#[allow(clippy::many_single_char_names)]
fn product_of(
    device: &Device,
    (bits, group, dtype, scale_dtype): Format,
    rows: usize,
    (n, k): (usize, usize),
) {
    let w = Tensor::randn(0f32, 1f32, (n, k), device)
        .unwrap()
        .to_dtype(scale_dtype)
        .unwrap();
    let q = AffineQTensor::quantize(&w, bits, group).unwrap();
    let x = Tensor::randn(0f32, 1f32, (rows, k), device)
        .unwrap()
        .to_dtype(dtype)
        .unwrap();
    q.matmul_t(&x).unwrap().to_device(&Device::Cpu).unwrap();
}

/// What the build did, or `None` (and a `SKIP` line, or a failure with `CHIME_REQUIRE_AOT`) when it
/// compiled no affine kernels at all.
fn compiled() -> Option<Vec<Format>> {
    let have = precompiled_metal_formats();
    if have.is_empty() {
        assert!(
            !require_aot(),
            "CHIME_REQUIRE_AOT is set, but this build has no precompiled affine Metal kernels: \
             build with Xcode's Metal toolchain \
             (`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`, `xcodebuild \
             -downloadComponent MetalToolchain`; `cargo clean -p candle-metal-kernels` if the \
             toolchain came after the first build) and CANDLE_METAL_AOT=require"
        );
        eprintln!("SKIP: this build has no precompiled affine Metal kernels");
        return None;
    }
    Some(have)
}

#[test]
fn every_format_of_the_shipped_packs_is_compiled_ahead_of_time() {
    let Some(have) = compiled() else { return };
    eprintln!(
        "{} affine formats compiled ahead of time: {:?}",
        have.len(),
        have.iter().map(|f| describe(*f)).collect::<Vec<_>>()
    );
    let mut needed: HashMap<Format, Vec<String>> = HashMap::new();
    for pack in PACKS {
        for &bits in pack.bits {
            for &activation in pack.activations {
                needed
                    .entry((bits, GROUP, activation, pack.scales))
                    .or_default()
                    .push(pack.name.to_string());
            }
        }
    }
    for &format in EXTRA {
        needed
            .entry(format)
            .or_default()
            .push("EXTRA (the tagger's embedding)".to_string());
    }
    for (name, manifest) in MANIFESTS {
        for format in manifest_formats(manifest) {
            needed
                .entry(format)
                .or_default()
                .push(format!("pipelines of warmup/{name}.txt"));
        }
    }
    let mut missing: Vec<String> = needed
        .iter()
        .filter(|(format, _)| !have.contains(format))
        .map(|(format, users)| format!("{} (needed by {})", describe(*format), users.join(", ")))
        .collect();
    missing.sort();
    assert!(
        missing.is_empty(),
        "not compiled ahead of time: the first product with it compiles its kernels when the \
         process runs. Missing: {missing:#?}. Compiled: {:?}. Add them to CANDLE_METAL_AOT_AFFINE \
         in .cargo/config.toml (bits:group:activation[:scales])",
        have.iter().map(|f| describe(*f)).collect::<Vec<_>>()
    );
}

/// The table is what the headers of the packs say: the bits per value of every quantized matrix
/// (the scales are `K / group_size` wide, the packed values `K * bits / 32`), the type of the
/// scales, and the group size of the config. With the packs absent there is nothing to check.
#[test]
fn the_table_is_what_the_headers_of_the_packs_say() {
    let mut seen_a_pack = false;
    for pack in PACKS {
        let (Some(weights), Some(config)) = (model_path(pack.weights), model_path(pack.config))
        else {
            assert!(
                !require_fixtures(),
                "CHIME_REQUIRE_FIXTURES is set but {} is unavailable",
                pack.weights
            );
            continue;
        };
        seen_a_pack = true;
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&config).unwrap()).unwrap();
        let group = config["quantization"]["group_size"]
            .as_u64()
            .unwrap_or_else(|| panic!("{}: no quantization.group_size in the config", pack.name));
        assert_eq!(group, GROUP as u64, "{}", pack.name);
        let header = read_header(Path::new(&weights)).unwrap();
        let find = |name: &str| header.iter().find(|t| t.name == name);
        let mut bits_seen = BTreeSet::new();
        let mut scales_seen = BTreeSet::new();
        for packed in header
            .iter()
            .filter(|t| t.name.ends_with(".weight") && t.dtype == DType::U32)
        {
            let stem = packed.name.trim_end_matches(".weight");
            let scales = find(&format!("{stem}.scales"))
                .unwrap_or_else(|| panic!("{}: {} has no scales", pack.name, packed.name));
            let (packed_cols, scale_cols) =
                (*packed.shape.last().unwrap(), *scales.shape.last().unwrap());
            // packed_cols * 32 = k * bits and scale_cols = k / group
            let k_times_bits = packed_cols * 32;
            let k = scale_cols * GROUP;
            assert_eq!(k_times_bits % k, 0, "{}: {}", pack.name, packed.name);
            bits_seen.insert(k_times_bits / k);
            scales_seen.insert(format!("{:?}", scales.dtype));
        }
        assert_eq!(
            bits_seen.iter().copied().collect::<Vec<_>>(),
            pack.bits,
            "{}: the bits per value of its quantized matrices",
            pack.name
        );
        assert_eq!(
            scales_seen.into_iter().collect::<Vec<_>>(),
            [format!("{:?}", pack.scales)],
            "{}: the type of its scales",
            pack.name
        );
    }
    if !seen_a_pack {
        eprintln!("SKIP: no pack found (CHIME_MODELS)");
    }
}

/// A product of every needed format, each on a device of its own (so that nothing was created
/// before), makes the process compile no library from source: the affine kernels, and the
/// others that a product uses, are all from the data of the build. (Apple targets only: the
/// statistics of the kernels are those of the Metal device, which other targets do not have.)
#[cfg(target_vendor = "apple")]
#[test]
fn a_product_of_every_needed_format_compiles_no_kernel_library() {
    if compiled().is_none() {
        return;
    }
    if std::env::var("CANDLE_METAL_ENABLE_AOT").is_ok_and(|v| v == "0")
        || std::env::var("CANDLE_METAL_ENABLE_FAST_MATH").is_ok_and(|v| v == "0")
    {
        eprintln!("SKIP: precompiled libraries are switched off in the environment");
        return;
    }
    let mut needed = table_formats();
    for (_, manifest) in MANIFESTS {
        needed.extend(manifest_formats(manifest));
    }
    let mut needed: Vec<Format> = needed.into_iter().collect();
    needed.sort_by_key(|f| describe(*f));
    for format in needed {
        let Ok(device) = Device::new_metal(0) else {
            eprintln!("SKIP: no Metal device");
            return;
        };
        product(&device, format);
        let stats = device.as_metal_device().unwrap().kernel_stats();
        assert_eq!(
            stats.source_libraries,
            0,
            "{}: {} libraries were compiled from source, {} came from the build: {stats:?}",
            describe(format),
            stats.source_libraries,
            stats.aot_libraries
        );
        assert!(stats.aot_libraries >= 1, "{}: {stats:?}", describe(format));
    }
}

/// The libraries of the sources for the neural accelerators are in a second table that only a build
/// with Xcode 26 or later has. `None` (and a `SKIP` line) when this build has none, which is a
/// failure with `CHIME_REQUIRE_AOT` unless the build was told to leave the table out
/// (`CANDLE_METAL_AOT_NAX=off`, the way to build with `CANDLE_METAL_AOT=require` on an older
/// Xcode).
#[cfg(target_vendor = "apple")]
fn second_table() -> Option<usize> {
    compiled()?;
    let libraries = precompiled_metal4_libraries().count();
    if libraries > 0 {
        return Some(libraries);
    }
    let left_out = option_env!("CANDLE_METAL_AOT_NAX")
        .is_some_and(|v| matches!(v.trim(), "off" | "0" | "false" | "no"));
    assert!(
        left_out || !require_aot(),
        "CHIME_REQUIRE_AOT is set, but this build has no second table of precompiled libraries \
         (the kernels for the neural accelerators of the M5): build with Xcode 26 or later, or \
         say CANDLE_METAL_AOT_NAX=off to leave them out"
    );
    eprintln!("SKIP: this build has no precompiled kernels for the neural accelerators");
    None
}

/// The kernels for the accelerators are not in the first table, whatever the build.
#[cfg(target_vendor = "apple")]
fn is_nax(source: Source) -> bool {
    source.file_stem().ends_with("_nax")
}

/// Every pipeline of every manifest has its library in this build: in the first table, or, for the
/// sources of the accelerators, in the second.
#[cfg(target_vendor = "apple")]
#[test]
fn every_pipeline_of_the_manifests_has_its_library_compiled_ahead_of_time() {
    if compiled().is_none() {
        return;
    }
    let nax_table = second_table();
    let mut checked = 0;
    for (name, manifest) in MANIFESTS {
        let (specs, unreadable) = parse_manifest(manifest);
        assert!(unreadable.is_empty(), "warmup/{name}.txt: {unreadable:?}");
        for spec in specs {
            if is_nax(spec.source) && nax_table.is_none() {
                continue;
            }
            checked += 1;
            assert!(
                is_precompiled(spec.source, spec.defines.as_deref()),
                "warmup/{name}.txt: the library of `{spec}` is not compiled ahead of time in this \
                 build: add its format to CANDLE_METAL_AOT_AFFINE in .cargo/config.toml (or, for \
                 a kernel of the accelerators, to CANDLE_METAL_AOT_AFFINE_NAX)"
            );
        }
    }
    assert!(checked > 100, "{checked} pipelines checked");
}

/// Every source of the kernels has a precompiled library in this build (a source that the fork
/// adds, and that the build does not compile, is found here and not by a slow first dictation).
#[cfg(target_vendor = "apple")]
#[test]
fn every_kernel_source_has_a_precompiled_library() {
    if compiled().is_none() {
        return;
    }
    let nax_table = second_table();
    let first: BTreeSet<&str> = precompiled_libraries().map(|(stem, _)| stem).collect();
    let second: BTreeSet<&str> = precompiled_metal4_libraries()
        .map(|(stem, _)| stem)
        .collect();
    assert!(
        first.iter().all(|stem| !stem.ends_with("_nax")),
        "a source for the accelerators in the first table: {first:?}"
    );
    for source in Source::ALL {
        if is_nax(source) {
            if nax_table.is_some() {
                assert!(
                    second.contains(source.file_stem()),
                    "{source:?} (`{}`) is not in the second table: {second:?}",
                    source.file_stem()
                );
            }
        } else {
            assert!(
                first.contains(source.file_stem()),
                "{source:?} (`{}`) has no precompiled library: {first:?}",
                source.file_stem()
            );
        }
    }
}

/// The table of this file and the table of the policy of TF32 (`chime_candle::tf32`) say the same
/// about the activations of each engine on a GPU: the pack of an engine has the dtype of its row
/// among its activations, only the packs of the f32 engines have `f32` among them, and the packs of
/// an f16 engine have nothing else (the accelerator formats that the test below needs, and the
/// engines that ask for TF32, follow from it).
#[test]
fn the_activations_of_the_packs_are_those_of_the_table_of_the_tf32_policy() {
    for pack in PACKS {
        let row = pack.engine.gpu_activations();
        assert!(
            pack.activations.contains(&row),
            "{}: the table of the policy says {} computes in {row:?}, this table says {:?}",
            pack.name,
            pack.engine.name(),
            pack.activations
        );
        assert_eq!(
            pack.activations.contains(&DType::F32),
            tf32::F32_ENGINES.contains(&pack.engine),
            "{}: only the packs of the engines that ask for TF32 compute in f32 on a GPU",
            pack.name
        );
        if row == DType::F16 {
            assert_eq!(pack.activations, [DType::F16], "{}", pack.name);
        }
    }
    // every engine of the table has a pack here
    for engine in Engine::ALL {
        assert!(
            PACKS.iter().any(|p| p.engine == engine),
            "{} has no pack in the table",
            engine.name()
        );
    }
}

/// The formats of the accelerator kernels that the packs reach are in the second table; the table
/// that the build derives from `CANDLE_METAL_AOT_AFFINE` has them. The activations are `f16`, and
/// `f32` for the two engines that ask for TF32 when they load (`chime_candle::tf32::F32_ENGINES`:
/// an `f32` product reaches the accelerators only at the precision of TF32); `bf16` never reaches
/// them.
#[test]
fn the_formats_the_accelerators_serve_are_compiled_for_them() {
    #[cfg(target_vendor = "apple")]
    if second_table().is_none() {
        return;
    }
    #[cfg(not(target_vendor = "apple"))]
    if precompiled_metal_nax_formats().is_empty() {
        eprintln!("SKIP: not an Apple target");
        return;
    }
    let have = precompiled_metal_nax_formats();
    let mut needed: HashSet<Format> = HashSet::new();
    for pack in PACKS {
        for &bits in pack.bits {
            for activation in [DType::F16, DType::F32] {
                if pack.activations.contains(&activation) {
                    needed.insert((bits, GROUP, activation, pack.scales));
                }
            }
        }
    }
    for (_, manifest) in MANIFESTS {
        // the manifests of the accelerators' GPUs: the lines of the part for them
        for format in manifest_formats_of(
            &chime_candle::device::manifests::select(manifest, true),
            "AffineQuantizedNax",
        ) {
            needed.insert(format);
        }
    }
    let mut missing: Vec<String> = needed
        .iter()
        .filter(|f| !have.contains(f))
        .map(|f| describe(*f))
        .collect();
    missing.sort();
    assert!(
        missing.is_empty(),
        "not compiled for the accelerators: {missing:?}. Compiled: {:?}. Add them to \
         CANDLE_METAL_AOT_AFFINE_NAX (or to CANDLE_METAL_AOT_AFFINE, which it follows)",
        have.iter().map(|f| describe(*f)).collect::<Vec<_>>()
    );
}

/// On a machine with the accelerators the products that reach them compile no library from source
/// either: every format of the second table, a few rows (the matrix-vector kernel), many rows (the
/// tile kernel), and the dense product of the convolutions of the audio tower (`gemm_nax`). The
/// `f32` formats are run after the request that the rewrite model and the edit tagger make when
/// they load (`chime_candle::tf32::allow_for`: an `f32` product reaches the accelerators only at
/// the precision of TF32); the switch stays on for the rest of this process, whose other tests run
/// no product of four rows or more.
#[cfg(target_vendor = "apple")]
#[test]
fn a_product_on_the_accelerators_compiles_no_kernel_library() {
    if second_table().is_none() {
        return;
    }
    if std::env::var("CANDLE_METAL_ENABLE_AOT").is_ok_and(|v| v == "0")
        || std::env::var("CANDLE_METAL_DISABLE_NAX").is_ok_and(|v| !v.is_empty() && v != "0")
        || std::env::var("CANDLE_METAL_NAX_FAIL_BUILD").is_ok_and(|v| !v.is_empty() && v != "0")
    {
        eprintln!(
            "SKIP: precompiled libraries or the accelerators are switched off in the environment"
        );
        return;
    }
    let mut formats = precompiled_metal_nax_formats();
    formats.retain(|&(_, _, dtype, _)| matches!(dtype, DType::F16 | DType::F32));
    for dtype in [DType::F16, DType::F32] {
        assert!(
            formats.iter().any(|f| f.2 == dtype),
            "no {dtype:?} format in the second table"
        );
    }
    formats.sort_by_key(|f| describe(*f));
    for format in formats {
        for rows in [8usize, 96] {
            let Ok(device) = Device::new_metal(0) else {
                eprintln!("SKIP: no Metal device");
                return;
            };
            let metal = device.as_metal_device().unwrap();
            if !nax_supported(metal.device()) {
                eprintln!("SKIP: this GPU or system has no neural accelerators");
                return;
            }
            if format.2 == DType::F32 {
                // what the f32 engines do when they load: ask for TF32 (the variable of the
                // environment, when it is set, decides instead)
                let decision = tf32::allow_for(Engine::Rewrite, &device, DType::F32);
                if decision == tf32::Decision::Environment && !tf32::in_force(&device) {
                    eprintln!(
                        "SKIP {}: CANDLE_METAL_ALLOW_TF32 forbids TF32 in the environment",
                        describe(format)
                    );
                    continue;
                }
                assert!(
                    tf32::in_force(&device),
                    "{}: the request of an f32 engine did not turn TF32 on ({decision:?})",
                    describe(format)
                );
            }
            product_of(&device, format, rows, (256, 256));
            assert!(
                metal.kernels_manifest().contains("AffineQuantizedNax"),
                "{} with {rows} rows did not reach the kernels of the accelerators:\n{}",
                describe(format),
                metal.kernels_manifest()
            );
            let stats = metal.kernel_stats();
            assert_eq!(
                stats.source_libraries,
                0,
                "{} with {rows} rows: {} libraries were compiled from source, {} came from the \
                 build: {stats:?}",
                describe(format),
                stats.source_libraries,
                stats.aot_libraries
            );
            assert!(stats.aot_libraries >= 1, "{}: {stats:?}", describe(format));
        }
    }
    // the dense products (f16 and bf16 activations) of the convolutions
    let Ok(device) = Device::new_metal(0) else {
        return;
    };
    for dtype in [DType::F16, DType::BF16] {
        let a = Tensor::randn(0f32, 1f32, (160, 256), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        // the weights as `[n, k]`, used transposed (`x @ w^T`, the layout of the products of the
        // tower)
        let w = Tensor::randn(0f32, 1f32, (192, 256), &device)
            .unwrap()
            .to_dtype(dtype)
            .unwrap();
        a.matmul(&w.t().unwrap())
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
    }
    let metal = device.as_metal_device().unwrap();
    assert!(
        metal.kernels_manifest().contains("GemmNax"),
        "the dense products did not reach gemm_nax:\n{}",
        metal.kernels_manifest()
    );
    let stats = metal.kernel_stats();
    assert_eq!(
        stats.source_libraries, 0,
        "the dense products compiled a library from source: {stats:?}"
    );
}
