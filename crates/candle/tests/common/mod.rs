//! Helpers shared by the integration tests of the kit: devices, golden fixtures, real model packs.
//!
//! Fixtures come from the environment, as for every backend (`chime-golden`):
//! `CHIME_GOLDEN_DIR` (e.g. `$CHIME_PORT/golden/neural`) and `CHIME_MODELS` (e.g.
//! `$CHIME_PORT/models`). A test whose fixtures are absent prints a `SKIP` line and passes, so the
//! suite runs everywhere.

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]

pub mod model;

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use chime_candle::device::{DType, Device, Tensor, name, select};
use chime_golden::{Golden, HostTensor, judge};
use chime_nn::ComputeDevice;

/// The golden builds a gate is judged on: the shipped MLX build first (`alt_mlx_0.32.2`, non-NAX,
/// what the Rust engine links), then the primary NAX build as a cross-check.
pub const BUILDS: [(&str, Option<&str>); 2] = [
    ("alt_mlx_0.32.2 (shipped, non-NAX)", Some("alt_mlx_0.32.2")),
    ("primary 0.32.5 NAX", None),
];

/// The CPU and, unless `CHIME_TEST_DEVICES=cpu`, the GPU.
pub fn devices() -> Vec<Device> {
    let mut v = vec![Device::Cpu];
    if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
        return v;
    }
    if let Ok(gpu) = select(ComputeDevice::Gpu) {
        v.push(gpu);
    }
    v
}

/// Opens the golden directory in the environment with the requested build, `None` (after printing
/// a SKIP line) when `CHIME_GOLDEN_DIR` is unset.
pub fn golden(build: Option<&str>) -> Option<Golden> {
    let Some(root) = std::env::var_os("CHIME_GOLDEN_DIR") else {
        eprintln!("SKIP: CHIME_GOLDEN_DIR is not set");
        return None;
    };
    Some(Golden::open(Path::new(&root), build).expect("golden directory"))
}

/// A directory of the real model packs: `$CHIME_MODELS/<rel>`, `None` (after printing a SKIP line)
/// when the variable is unset or the path is missing.
pub fn model_path(rel: &str) -> Option<PathBuf> {
    let Some(root) = std::env::var_os("CHIME_MODELS") else {
        eprintln!("SKIP: CHIME_MODELS is not set");
        return None;
    };
    let p = Path::new(&root).join(rel);
    if p.exists() {
        Some(p)
    } else {
        eprintln!("SKIP: {} does not exist", p.display());
        None
    }
}

/// A golden tensor on `device` in `dtype` (the oracle stores float16 values widened to f32).
pub fn to_device(t: &HostTensor, dtype: DType, device: &Device) -> Tensor {
    Tensor::from_slice(&t.data, t.shape.as_slice(), &Device::Cpu)
        .and_then(|t| t.to_dtype(dtype))
        .and_then(|t| t.to_device(device))
        .expect("golden tensor upload")
}

/// The values of a tensor on the host as f32.
pub fn host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("readback")
}

/// Collects the verdicts of a golden comparison so that a failing test reports every violation.
#[derive(Default)]
pub struct Verdicts {
    /// Tensors judged so far.
    pub judged: Vec<String>,
    /// One message per violation.
    pub failures: Vec<String>,
    /// Worst `max|C-G| / max_abs` and `rms / rms_tol` ratios seen.
    pub worst: (f64, f64),
    /// The tensors that produced them.
    pub worst_names: (String, String),
}

impl Verdicts {
    /// Judges `got` against golden tensor `<group>/<tensor>` with its calibrated tolerance.
    pub fn judge(
        &mut self,
        golden: &Golden,
        group: &str,
        tensor: &str,
        want: &HostTensor,
        got: &[f32],
        device: &Device,
    ) {
        let tol = golden
            .tolerances()
            .get(group, tensor)
            .unwrap_or_else(|| panic!("{group}/{tensor} has no tolerance"));
        self.judged.push(format!("{group}/{tensor}"));
        let (mut max, mut sq) = (0f64, 0f64);
        for (c, g) in got.iter().zip(&want.data) {
            let d = (f64::from(*c) - f64::from(*g)).abs();
            max = max.max(d);
            sq += d * d;
        }
        let rms = (sq / got.len().max(1) as f64).sqrt();
        if max / tol.max_abs > self.worst.0 {
            self.worst.0 = max / tol.max_abs;
            self.worst_names.0 = format!("{group}/{tensor}");
        }
        if rms / tol.rms > self.worst.1 {
            self.worst.1 = rms / tol.rms;
            self.worst_names.1 = format!("{group}/{tensor}");
        }
        if let Err(e) = judge(
            &format!("{group}/{tensor} on {}", name(device)),
            got,
            &want.data,
            tol,
        ) {
            self.failures.push(e);
        }
    }

    /// Asserts that nothing failed and that exactly the tolerance-carrying tensors of `group` were
    /// judged.
    pub fn finish(
        &self,
        golden: &Golden,
        group: &str,
        label: &str,
        device: &Device,
        expected: usize,
    ) {
        eprintln!(
            "{group} on {} vs {label}: {} tensors judged, worst max_abs ratio {:.3} ({}), worst \
             rms ratio {:.3} ({})",
            name(device),
            self.judged.len(),
            self.worst.0,
            self.worst_names.0,
            self.worst.1,
            self.worst_names.1
        );
        assert!(
            self.failures.is_empty(),
            "{} violations:\n{}",
            self.failures.len(),
            self.failures.join("\n")
        );
        assert_eq!(
            self.judged.len(),
            expected,
            "{group}: number of judged output tensors"
        );
        let g = golden.group(group).expect("group");
        let with_tol: Vec<String> = g
            .tensors
            .keys()
            .filter(|t| golden.tolerances().get(group, t).is_some())
            .map(|t| format!("{group}/{t}"))
            .collect();
        let mut judged = self.judged.clone();
        judged.sort();
        assert_eq!(
            judged, with_tol,
            "every tolerance-carrying tensor of {group} must be judged"
        );
    }
}

/// One tensor as a reader sees it: name, dtype, shape, bytes.
pub type Seen = (String, safetensors::Dtype, Vec<usize>, Vec<u8>);

/// The tensors of a safetensors file according to the reference reader
/// (`safetensors::SafeTensors::deserialize`), sorted by name; `Err` when it rejects the file.
pub fn reference(bytes: &[u8]) -> Result<Vec<Seen>, String> {
    let st = safetensors::SafeTensors::deserialize(bytes).map_err(|e| e.to_string())?;
    let mut out: Vec<Seen> = st
        .tensors()
        .into_iter()
        .map(|(n, v)| (n, v.dtype(), v.shape().to_vec(), v.data().to_vec()))
        .collect();
    out.sort_by(|a, b| a.0.cmp(&b.0));
    Ok(out)
}

/// Loaded tensors as a reader sees them: serialized back through the `safetensors` crate (the
/// bytes of every tensor are read back from its device) and parsed again.
pub fn seen_from_loaded(raw: &HashMap<String, Tensor>) -> Vec<Seen> {
    let views: Vec<(&str, &Tensor)> = raw.iter().map(|(k, t)| (k.as_str(), t)).collect();
    let bytes = safetensors::serialize(views, None).unwrap();
    reference(&bytes).unwrap()
}

/// The weights of a 4 bit matrix of group 64 as `f32`, decoded exactly (`scale * q + bias` in
/// `f64` with the scales and biases as they are in the file: not rounded to their own type, which
/// is what `dequantize` does). For the tests that judge a product against an exact one.
pub fn decode_4bit(q: &candle_nn::affine::AffineQTensor) -> Vec<f32> {
    let (n, k) = q.dims();
    let words: Vec<u32> = q
        .weight()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<u32>()
        .unwrap();
    let scales = host(q.scales());
    let biases = host(q.biases());
    let groups = k / 64;
    let mut out = vec![0f32; n * k];
    for row in 0..n {
        for col in 0..k {
            let word = words[row * (k / 8) + col / 8];
            let value = f64::from((word >> (4 * (col % 8))) & 0xF);
            let g = row * groups + col / 64;
            // (an f32 holds the product of a 16 bit float and a value below 16 exactly, and the
            // sum nearly so: the rounding to f32 is 1e-7 of the value, 2 orders below the error of
            // TF32)
            out[row * k + col] = (f64::from(scales[g]) * value + f64::from(biases[g])) as f32;
        }
    }
    out
}

/// `f64` product `x @ w^T` of host data (`x` is `[m, k]`, `w` is `[n, k]`).
pub fn exact_product(x: &[f32], w: &[f32], (m, n, k): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k)
                .map(|l| f64::from(x[i * k + l]) * f64::from(w[j * k + l]))
                .sum();
        }
    }
    out
}

/// The largest difference of `got` from `want` as a fraction of the largest value of `want`: the
/// error of `f32` products is about 1e-6 of it, the error of TF32 about 1e-3.
pub fn relative_error(got: &[f32], want: &[f64]) -> f64 {
    let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let worst = got
        .iter()
        .zip(want)
        .fold(0f64, |m, (g, w)| m.max((f64::from(*g) - w).abs()));
    worst / peak
}

/// The slope of `got` on `want` (`sum(got * want) / sum(want * want)`): 1 is no bias, and the
/// products of TF32 are 0.9996 times the exact ones on average (0.9993 in the fork's own
/// figures).
pub fn slope(got: &[f32], want: &[f64]) -> f64 {
    let dot: f64 = got.iter().zip(want).map(|(g, w)| f64::from(*g) * w).sum();
    dot / want.iter().map(|w| w * w).sum::<f64>()
}
