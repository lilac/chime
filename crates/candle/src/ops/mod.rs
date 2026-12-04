//! Fused operators (ownership: WS-O).
//!
//! One file per fused op. Each is reached through a function with the signature of the composed
//! kit code it replaces and **falls back to it**, so correctness never depends on a kernel; the
//! kernels themselves live in the candle fork (`candle_nn::affine::AffineQTensor::matmul_t_fused`
//! and the Metal kernels behind it) and these files decide when to use them and what to do
//! otherwise.
//!
//! | op | replaces | fused work |
//! |---|---|---|
//! | [`rms_norm_linear`] | `norm::rms_norm` + `Linear::forward` | input norm + fused QKV projection |
//! | [`rms_norm_gate_up_swiglu`] | `norm::rms_norm` + `Linear::forward` + `block::silu_mul` | post-attention norm + fused gate/up projection + `silu(gate) * up` |
//! | [`linear_residual`] | `Linear::forward` + residual `add` | `o_proj` / `down_proj` + the residual connection |
//!
//! [`FusionPolicy`] says which of them a [`Qwen3Block`](crate::block::Qwen3Block) uses; it
//! defaults to all of them (the ops are exact fallbacks on the CPU, for dense weights, for sizes
//! the kernels do not cover and, in the block, whenever an adapter is active on a fused projection)
//! and can be turned off for an A/B comparison with the environment variable `CHIME_CANDLE_FUSION`
//! (`0` / `off` / `none`, or a comma separated list of `norm_linear`, `gate_up`, `residual`).
//!
//! Numerics: the kernels keep the normalized activations, the products and the activations in `f32`
//! and round once; the composed code rounds to the activation dtype after every operation. The two
//! agree up to that rounding (tests: `tests/fused_ops.rs`, and the model goldens of
//! `tests/model_goldens.rs` run through the fused path).

mod gate_up_swiglu;
mod linear_residual;
mod rms_norm_linear;

/// The fewest activation rows from which the fused products are used. With fewer rows the product
/// kernels of the fork that take the work around the product (the simdgroup-matrix kernel, which
/// wastes 7 of every 8 columns of its multiply on one row) are slower than the vector kernels that
/// the composed code runs, by more than the saved dispatches are worth (measured on an Apple M5
/// Max: a step of one beam is 7 to 11 % slower with the fused ops, with 6 and more beams 12 to 18
/// % faster).
pub const MIN_FUSED_ROWS: usize = 5;

/// Number of rows of `x` (the product of its leading dimensions).
fn rows_of(x: &crate::device::Tensor) -> usize {
    x.dims()
        .split_last()
        .map_or(0, |(_, lead)| lead.iter().product())
}

use std::sync::OnceLock;

pub use gate_up_swiglu::rms_norm_gate_up_swiglu;
pub use linear_residual::linear_residual;
pub use rms_norm_linear::rms_norm_linear;

/// Which fused operations a block runs (see the [module documentation](self)).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FusionPolicy {
    /// [`rms_norm_linear`] for the input norm + QKV projection.
    pub norm_linear: bool,
    /// [`rms_norm_gate_up_swiglu`] for the post-attention norm + gate/up + `SwiGLU`.
    pub gate_up: bool,
    /// [`linear_residual`] for `o_proj` and `down_proj` with their residual connections.
    pub residual: bool,
}

impl FusionPolicy {
    /// Every fusion on.
    #[must_use]
    pub const fn all() -> Self {
        Self {
            norm_linear: true,
            gate_up: true,
            residual: true,
        }
    }

    /// No fusion: the composed kit code (the reference of the fused ops).
    #[must_use]
    pub const fn none() -> Self {
        Self {
            norm_linear: false,
            gate_up: false,
            residual: false,
        }
    }

    /// Parses the value of `CHIME_CANDLE_FUSION`: `0` / `off` / `none` / `false` for none, `1` /
    /// `on` / `all` / `true` / empty for all, otherwise a comma separated list of `norm_linear`,
    /// `gate_up` and `residual` (unknown names are ignored).
    #[must_use]
    pub fn parse(value: &str) -> Self {
        let v = value.trim().to_ascii_lowercase();
        match v.as_str() {
            "" | "1" | "on" | "all" | "true" => Self::all(),
            "0" | "off" | "none" | "false" => Self::none(),
            list => {
                let has = |name: &str| list.split(',').any(|n| n.trim() == name);
                Self {
                    norm_linear: has("norm_linear"),
                    gate_up: has("gate_up"),
                    residual: has("residual"),
                }
            }
        }
    }
}

impl Default for FusionPolicy {
    /// The policy of the environment (`CHIME_CANDLE_FUSION`, read once per process), all on when it
    /// is not set.
    fn default() -> Self {
        static POLICY: OnceLock<FusionPolicy> = OnceLock::new();
        *POLICY.get_or_init(|| {
            std::env::var("CHIME_CANDLE_FUSION").map_or(Self::all(), |v| Self::parse(&v))
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub(crate) mod testing {
    //! Helpers of the tests of the fused ops: affine-quantized projections and the f64 truth.

    use crate::{
        device::{
            DType, Device, Tensor,
            testing::{noise, tensor, to_f32},
        },
        loader::RawTensors,
        quant::{AffineQTensor, Linear, QuantSpec},
    };

    /// A quantized projection `[n, k]` with random weights (and a bias when asked) on `device`.
    pub(crate) fn linear(n: usize, k: usize, seed: u64, bias: bool, device: &Device) -> Linear {
        let spec = QuantSpec::new(4, 64);
        let w = tensor(&noise(n * k, seed, 0.5), &[n, k], DType::F16, &Device::Cpu).unwrap();
        let q = AffineQTensor::quantize(&w, spec.bits, spec.group_size).unwrap();
        let mut raw = RawTensors::new();
        raw.insert("p.weight".into(), q.weight().to_device(device).unwrap());
        raw.insert("p.scales".into(), q.scales().to_device(device).unwrap());
        raw.insert("p.biases".into(), q.biases().to_device(device).unwrap());
        if bias {
            let b = tensor(&noise(n, seed + 99, 0.25), &[n], DType::F16, device).unwrap();
            raw.insert("p.bias".into(), b);
        }
        Linear::load(&mut raw, "p", Some(spec)).unwrap()
    }

    /// The same weights as a dense projection (the composed code runs for it).
    pub(crate) fn dense(lin: &Linear, device: &Device) -> Linear {
        let w = lin
            .dense_weight(DType::F16)
            .unwrap()
            .to_device(device)
            .unwrap();
        let mut raw = RawTensors::new();
        raw.insert("d.weight".into(), w);
        if let Some(b) = lin.bias() {
            raw.insert("d.bias".into(), b.clone());
        }
        Linear::load(&mut raw, "d", None).unwrap()
    }

    /// `x` of `rows` rows of `k` values as an F16 tensor of shape `[1, rows, k]`.
    pub(crate) fn activations(rows: usize, k: usize, seed: u64, device: &Device) -> Tensor {
        tensor(
            &noise(rows * k, seed, 2.0),
            &[1, rows, k],
            DType::F16,
            device,
        )
        .unwrap()
    }

    /// f64 `rms_norm(x) * weight` rows.
    pub(crate) fn norm_truth(x: &Tensor, weight: &Tensor, eps: f32) -> Vec<f64> {
        let xv = to_f32(x).unwrap();
        let wv = to_f32(weight).unwrap();
        let k = wv.len();
        xv.chunks(k)
            .flat_map(|row| {
                let ms = row.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / k as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                row.iter()
                    .zip(&wv)
                    .map(move |(&v, &w)| f64::from(v) * inv * f64::from(w))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// f64 `x @ W^T (+ bias)` for rows of `k` values.
    pub(crate) fn linear_truth(lin: &Linear, x: &[f64]) -> Vec<f64> {
        let w = to_f32(
            &lin.dense_weight(DType::F32)
                .unwrap()
                .to_device(&Device::Cpu)
                .unwrap(),
        )
        .unwrap();
        let (n, k) = (lin.out_features(), lin.in_features());
        let bias = lin.bias().map(|b| to_f32(b).unwrap());
        x.chunks(k)
            .flat_map(|row| {
                (0..n)
                    .map(|o| {
                        let dot: f64 = (0..k).map(|i| row[i] * f64::from(w[o * k + i])).sum();
                        dot + bias.as_ref().map_or(0.0, |b| f64::from(b[o]))
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// `(max, rms)` of the difference between `got` and the truth.
    pub(crate) fn errors(got: &Tensor, truth: &[f64]) -> (f64, f64) {
        let g = to_f32(got).unwrap();
        assert_eq!(g.len(), truth.len(), "length");
        let (mut max, mut sq) = (0f64, 0f64);
        for (a, b) in g.iter().zip(truth) {
            let d = (f64::from(*a) - b).abs();
            max = max.max(d);
            sq += d * d;
        }
        (max, (sq / g.len() as f64).sqrt())
    }

    /// Two f16 ulps of the largest magnitude of the truth (a floor for the allowed error).
    pub(crate) fn floor(truth: &[f64]) -> f64 {
        let big = truth.iter().fold(0f64, |m, v| m.max(v.abs()));
        2.0 * 2f64.powi(-10) * 2f64.powf(big.max(1e-3).log2().floor())
    }
}

#[cfg(test)]
mod tests {
    use super::FusionPolicy;

    #[test]
    fn the_policy_parses_the_environment_value() {
        assert_eq!(FusionPolicy::parse("0"), FusionPolicy::none());
        assert_eq!(FusionPolicy::parse(" Off "), FusionPolicy::none());
        assert_eq!(FusionPolicy::parse("all"), FusionPolicy::all());
        assert_eq!(FusionPolicy::parse(""), FusionPolicy::all());
        assert_eq!(
            FusionPolicy::parse("gate_up, residual"),
            FusionPolicy {
                norm_linear: false,
                gate_up: true,
                residual: true
            }
        );
        assert_eq!(FusionPolicy::parse("bogus"), FusionPolicy::none());
    }
}
