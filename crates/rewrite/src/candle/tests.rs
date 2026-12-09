//! Candle arms of the rewrite test suites and the gates R.1 to R.3 of WS-R (ownership: WS-R).
//!
//! Three layers, from cheap to expensive:
//!
//! 1. **Self-contained** (no fixtures, run everywhere, on the CPU and on Metal): [`reference`]
//!    compares a random tiny pack (dense or 4-bit, tied or not, with and without the rewrite
//!    `LoRA`) logit for logit with an independent `f64` host implementation of the Qwen3 decoder,
//!    through prefill, incremental decode and KV arena growth; [`adapter`] checks the low-rank
//!    adapter of the layer at the shapes of Qwen3-1.7B; [`generic`] runs the generation tests of
//!    `model.rs` on a zero-weight pack; [`sampling`] pins the greedy tie rule and the sampler.
//! 2. **Gates with the real packs and the real engine's dumps** ([`golden`], `golden/voice/
//!    real_engine`, `models/rewrite-run-{lora,nolora}`): R.1 greedy token ids and first-step logits
//!    per prompt under the near-tie rule of `golden/voice/tolerances.json`, the `rewrite_sampler`
//!    dump bit for bit (in [`sampling`]), R.2 the three greedy rewrites of the A/B driver equal to
//!    the MLX transcripts. Without the variables below every fixture test prints `SKIP` and passes;
//!    `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure.
//! 3. **R.3 latency** ([`latency`], `#[ignore]`, run by hand under `with-bench-lock`), and the
//!    numerics of TF32 against `f32` on the real packs ([`tf32_policy`], `#[ignore]`: the policy of
//!    the kit turns TF32 on when the model loads on a GPU with the neural accelerators, and the
//!    tests of that module are about it).
//!
//! | variable | meaning |
//! |---|---|
//! | `CHIME_VOICE_GOLDEN_DIR` | `golden/voice` (default: `CHIME_GOLDEN_DIR` itself or its sibling `../voice`) |
//! | `CHIME_MODELS` | the model packs (`rewrite-run-lora`, `rewrite-run-nolora`; default `<golden/voice>/../../models`) |
//! | `CHIME_TEST_DEVICES` | `cpu` (CPU only, product-API tests included), `all` (CPU and GPU); default: the GPU when there is one |
//!
//! ```text
//! source $CHIME_PORT/env.sh
//! CHIME_GOLDEN_DIR=$CHIME_PORT/golden/voice CHIME_REQUIRE_FIXTURES=1 \
//!     cargo test -p chime-rewrite --no-default-features --features candle --lib candle::
//! ```
//!
//! The two generic tests of `model.rs` (`synthetic_tiny_qwen3_streams_and_cancels`,
//! `sharded_safetensors_and_tokenizer_json_load_end_to_end`) are instantiated for the candle
//! engine below on a pack of the same shape (their builders are private to `model.rs`, which the
//! shared-logic steward owns: the one-line `on_candle` arm its `backend_tests!` doc comment shows
//! would make them redundant).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::cognitive_complexity,
    clippy::too_many_arguments,
    missing_docs
)]

mod adapter;
mod ahead;
mod generic;
mod golden;
mod latency;
mod reference;
mod sampling;
mod tf32_policy;
mod wiring;

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use chime_candle::{
    device::{self, DType, Device, Tensor},
    quant::{AffineQTensor, QuantSpec},
    tf32,
};
use chime_nn::ComputeDevice;
use safetensors::{Dtype, SafeTensors, tensor::TensorView};
use serde_json::Value;

// ---------------------------------------------------------------------------------------------
// Fixtures, devices and small helpers
// ---------------------------------------------------------------------------------------------

fn require_fixtures() -> bool {
    std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
}

fn skip<T>(what: &str) -> Option<T> {
    assert!(
        !require_fixtures(),
        "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
    );
    eprintln!("SKIP: {what}");
    None
}

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from)
}

/// `golden/voice`: it holds `real_engine/rewrite_*.json` and `tolerances.json`.
fn voice_golden_dir() -> Option<PathBuf> {
    let golden = env_path("CHIME_GOLDEN_DIR");
    [
        env_path("CHIME_VOICE_GOLDEN_DIR"),
        golden.clone(),
        golden.map(|g| g.join("..").join("voice")),
    ]
    .into_iter()
    .flatten()
    .find(|d| {
        d.join("real_engine/rewrite_lora.json").is_file() && d.join("tolerances.json").is_file()
    })
    .or_else(|| skip("CHIME_VOICE_GOLDEN_DIR (golden/voice) / CHIME_GOLDEN_DIR"))
}

/// The pack `models/<name>` of the port workspace.
fn model_pack(voice_golden: &Path, name: &str) -> Option<PathBuf> {
    [
        env_path("CHIME_MODELS"),
        Some(voice_golden.join("..").join("..").join("models")),
    ]
    .into_iter()
    .flatten()
    .map(|m| m.join(name))
    .find(|d| d.join("model.safetensors").is_file() && d.join("config.json").is_file())
    .or_else(|| skip(&format!("the pack models/{name} (CHIME_MODELS)")))
}

fn device_name(device: &Device) -> &'static str {
    device::name(device)
}

/// The relative tolerance (to `1 + logit scale`) of the logits of a tiny pack against an
/// independent `f64` reference: a few `1e-6` of the largest logit where the products are computed
/// at the precision of `f32`, and 1e-3 where they may be TF32 (the quantized products of several
/// rows of a GPU with the neural accelerators: the kit's policy, `chime_candle::tf32`, turns it
/// on in the first test of the process that loads the engine, and tests run in threads next to
/// each other, so it is `may_apply` and not `in_force` that decides; the worst of the 3 packs
/// and 2 devices that the tests compare was 8.4e-4 of `1 + scale`). A dense pack has no product
/// that TF32 reaches and keeps the tolerance of `f32` on every device.
fn logit_tolerance(device: &Device, quantized: bool) -> f64 {
    if quantized && tf32::may_apply(device) {
        TF32_LOGIT_TOLERANCE
    } else {
        F32_LOGIT_TOLERANCE
    }
}

/// The bound of [`logit_tolerance`] where the products may be TF32.
const TF32_LOGIT_TOLERANCE: f64 = 4e-3;
/// The bound of [`logit_tolerance`] where they are computed at the precision of `f32`: what the
/// `CANDLE_METAL_ALLOW_TF32=0` and `CANDLE_METAL_DISABLE_NAX=1` lanes, the CPU and a dense pack
/// are held to (`tf32_policy::the_tight_bound_is_selected_where_tf32_cannot_apply` pins it).
const F32_LOGIT_TOLERANCE: f64 = 5e-4;

fn gpu() -> Option<Device> {
    device::select(ComputeDevice::Gpu).ok()
}

/// CPU and GPU for the cheap tests (`CHIME_TEST_DEVICES=cpu`: CPU only).
fn tiny_devices() -> Vec<Device> {
    let mut v = vec![Device::Cpu];
    if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
        return v;
    }
    v.extend(gpu());
    v
}

/// Makes the tests that load through the product API (`Qwen3RewriteModel::load`, which picks
/// `device::default_device()`) honour `CHIME_TEST_DEVICES=cpu`. The switch is process-wide and is
/// never released, so tests running in parallel threads agree with each other.
fn apply_device_request() {
    if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
        device::set_force_cpu(true);
    }
}

/// The devices of the real-pack gates: the GPU when there is one (`cpu`: the CPU, `all`: both).
fn real_devices() -> Vec<Device> {
    match std::env::var("CHIME_TEST_DEVICES").as_deref() {
        Ok("cpu") => vec![Device::Cpu],
        Ok("all") => tiny_devices(),
        _ => vec![device::default_device()],
    }
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

type F32Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// The `f32` and `i32` tensors of a golden safetensors file (integers widened to `f32`).
fn read_golden(path: &Path) -> F32Tensors {
    let bytes = fs::read(path).unwrap();
    let st = SafeTensors::deserialize(&bytes).unwrap();
    st.tensors()
        .into_iter()
        .map(|(name, view)| {
            let words = view.data().as_chunks::<4>().0;
            let data = match view.dtype() {
                Dtype::F32 => words.iter().map(|c| f32::from_le_bytes(*c)).collect(),
                Dtype::I32 => words
                    .iter()
                    .map(|c| i32::from_le_bytes(*c) as f32)
                    .collect(),
                other => panic!("{name}: unexpected dtype {other:?}"),
            };
            (name, (view.shape().to_vec(), data))
        })
        .collect()
}

fn host(t: &Tensor) -> Vec<f32> {
    t.to_dtype(DType::F32)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap()
}

/// `xorshift64*` pseudo-random numbers (deterministic fixtures).
struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    fn uniform(&mut self) -> f32 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        let x = self.0.wrapping_mul(0x2545_F491_4F6C_DD1D);
        (x >> 40) as f32 / (1u64 << 24) as f32
    }

    /// Roughly `N(0, std^2)` (sum of twelve uniforms).
    fn normal(&mut self, std: f32) -> f32 {
        ((0..12).map(|_| self.uniform()).sum::<f32>() - 6.0) * std
    }

    fn vec(&mut self, n: usize, std: f32) -> Vec<f32> {
        (0..n).map(|_| self.normal(std)).collect()
    }

    fn below(&mut self, n: usize) -> usize {
        ((self.uniform() * n as f32) as usize).min(n - 1)
    }
}

/// `x` rounded to `bf16` (round to nearest even), as raw little-endian bits.
fn bf16_bits(x: f32) -> u16 {
    if x.is_nan() {
        return 0x7fc0;
    }
    let b = x.to_bits();
    (b.wrapping_add(0x7fff + ((b >> 16) & 1)) >> 16) as u16
}

/// A safetensors file under construction.
#[derive(Default)]
struct Pack {
    tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
}

impl Pack {
    fn add(&mut self, name: &str, dtype: Dtype, shape: &[usize], bytes: Vec<u8>) {
        self.tensors
            .push((name.to_owned(), dtype, shape.to_vec(), bytes));
    }

    fn f32(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
        self.add(
            name,
            Dtype::F32,
            shape,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
    }

    fn bf16(&mut self, name: &str, shape: &[usize], v: &[f32]) {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
        self.add(
            name,
            Dtype::BF16,
            shape,
            v.iter().flat_map(|&x| bf16_bits(x).to_le_bytes()).collect(),
        );
    }

    fn u32(&mut self, name: &str, shape: &[usize], v: &[u32]) {
        assert_eq!(v.len(), shape.iter().product::<usize>(), "{name}");
        self.add(
            name,
            Dtype::U32,
            shape,
            v.iter().flat_map(|x| x.to_le_bytes()).collect(),
        );
    }

    /// `w` `[n, k]` quantized like `mx.quantize` (scales and biases stored `bf16`, as in the real
    /// pack).
    fn quantized(&mut self, prefix: &str, w: &[f32], n: usize, k: usize, spec: QuantSpec) {
        let t = Tensor::from_vec(w.to_vec(), (n, k), &Device::Cpu).unwrap();
        let q = AffineQTensor::quantize(&t, spec.bits, spec.group_size).unwrap();
        let words = q.weight().flatten_all().unwrap().to_vec1::<u32>().unwrap();
        self.u32(
            &format!("{prefix}.weight"),
            &[n, k * spec.bits / 32],
            &words,
        );
        let groups = k / spec.group_size;
        self.bf16(&format!("{prefix}.scales"), &[n, groups], &host(q.scales()));
        self.bf16(&format!("{prefix}.biases"), &[n, groups], &host(q.biases()));
    }

    fn save(&self, path: &Path) {
        let views: Vec<(&str, TensorView<'_>)> = self
            .tensors
            .iter()
            .map(|(name, dtype, shape, bytes)| {
                (
                    name.as_str(),
                    TensorView::new(*dtype, shape.clone(), bytes).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }
}
