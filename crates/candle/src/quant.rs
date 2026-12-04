//! Dense and MLX-affine-quantized linear projections (the analogue of `chime_mlx::Linear`).
//!
//! A quantized weight is the fork's [`AffineQTensor`] (`candle_nn::affine`): MLX's affine format,
//! bits {3, 4, 6, 8}, groups {32, 64, 128}, any `k` that is a multiple of the group (896, 1024,
//! 3072, 2048 ... no GGML K-quant constraints), with CPU kernels (NEON, AVX2, portable) and Metal
//! kernels (matrix-vector for 1 to a few rows, simdgroup kernels up to 48 rows, a tiled matrix
//! kernel above). Every method here works on the CPU and on Metal.
//!
//! # Performance contract
//!
//! * **Fused projections.** [`Linear::concat_outputs`] fuses q/k/v and gate/up into one weight by
//!   concatenating the packed rows, so a layer needs two dispatches for four projections.
//! * **Activations stay in their dtype** (F16 in the Chime models); accumulation is F32 inside the
//!   kernels; [`Linear::forward`] returns the dtype of its input.
//! * **No host round trips**: nothing here reads a device tensor back.

pub use candle_nn::affine::AffineQTensor;
use chime_nn::QuantConfig;

use crate::{
    device::{Device, Error, Result, Tensor, not_implemented},
    loader::RawTensors,
};

/// Bit width and group size of an affine-quantized tensor (`chime_nn::QuantConfig` with `usize`
/// fields, the types candle wants).
///
/// `bits` is validated against the shapes of the tensors when a projection is loaded: a packed
/// weight `[n, k * bits / 32]` with scales `[n, k / group_size]` determines the bit width, and a
/// spec that disagrees is an error (a wrong spec would silently compute garbage).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct QuantSpec {
    /// Bits per quantized value: 3, 4, 6 or 8 in the Chime packs (1, 2, 5 also work).
    pub bits: usize,
    /// Number of consecutive values sharing a scale and a bias: 32, 64 or 128.
    pub group_size: usize,
}

impl QuantSpec {
    /// A spec of `bits` bits and groups of `group_size` values.
    #[must_use]
    pub const fn new(bits: usize, group_size: usize) -> Self {
        Self { bits, group_size }
    }
}

impl TryFrom<QuantConfig> for QuantSpec {
    type Error = Error;

    fn try_from(cfg: QuantConfig) -> Result<Self> {
        let conv = |v: i32, what: &str| {
            usize::try_from(v)
                .ok()
                .filter(|&v| v > 0)
                .ok_or_else(|| Error::Msg(format!("invalid quantization {what} {v}")))
        };
        Ok(Self::new(
            conv(cfg.bits, "bits")?,
            conv(cfg.group_size, "group size")?,
        ))
    }
}

/// A linear projection `y = x @ W^T (+ bias)`, dense or affine-quantized.
///
/// Mirrors `chime_mlx::Linear::{Dense, Quantized}`; the optional `bias` is the projection's own
/// bias (`{prefix}.bias`, singular: not to be confused with the quantization `.biases`).
#[derive(Debug, Clone)]
pub enum Linear {
    /// An unquantized weight, stored pre-transposed as `[in_features, out_features]` (a view of
    /// the `[out, in]` file tensor, so the memory layout stays row-per-output).
    Dense {
        /// `W^T`, `[in_features, out_features]`, F16, BF16 or F32.
        weight_t: Tensor,
        /// Optional bias `[out_features]`, same dtype as the weight.
        bias: Option<Tensor>,
    },
    /// An MLX-affine-quantized weight.
    Affine {
        /// The quantized weight `[out_features, in_features]`.
        w: AffineQTensor,
        /// Optional bias `[out_features]` (in the activation dtype).
        bias: Option<Tensor>,
    },
}

impl Linear {
    /// Loads the projection at `prefix` out of `raw`: `{prefix}.weight`, plus
    /// `{prefix}.scales` and `{prefix}.biases` when `q` is `Some` and both exist (affine
    /// quantized), plus the optional bias `{prefix}.bias`. Without `q`, or when the quantization
    /// tensors are absent, the weight is loaded dense. All consumed tensors are removed from
    /// `raw`.
    ///
    /// # Errors
    ///
    /// Fails when `{prefix}.weight` is missing, when a packed `U32` weight has no quantization
    /// spec, when `q.bits` or `q.group_size` disagree with the tensor shapes, or when the
    /// tensors are inconsistent.
    pub fn load(raw: &mut RawTensors, prefix: &str, q: Option<QuantSpec>) -> Result<Self> {
        let _ = (raw, prefix, q);
        not_implemented("quant::Linear::load")
    }

    /// Fuses projections that share their input along the output axis (`q_proj + k_proj + v_proj`
    /// and `gate_proj + up_proj`): the packed rows, scales and biases are concatenated
    /// (`AffineQTensor::concat_rows`), dense weights are concatenated along the output axis, and
    /// biases are concatenated (a part without a bias contributes zeros). The output columns of
    /// the fused projection are the output columns of the parts, in order.
    ///
    /// # Errors
    ///
    /// Fails on an empty list, on mixed dense and quantized parts, or on parts that differ in
    /// `in_features`, bits, group size, scale dtype, weight dtype or device.
    pub fn concat_outputs(parts: &[&Self]) -> Result<Self> {
        let _ = parts;
        not_implemented("quant::Linear::concat_outputs")
    }

    /// `x[..., k] @ W^T (+ bias)` -> `[..., n]`.
    ///
    /// `x` may have any number of leading dimensions and may be non-contiguous; its dtype is the
    /// dtype of the result and is accumulated in F32. For several rows the weights are read once
    /// (the Metal kernels are chosen by the row count).
    ///
    /// # Errors
    ///
    /// Fails when the last dimension of `x` is not `in_features`, or on a dtype or device
    /// mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _ = x;
        not_implemented("quant::Linear::forward")
    }

    /// Number of inputs `k`.
    #[must_use]
    pub fn in_features(&self) -> usize {
        match self {
            Self::Dense { weight_t, .. } => weight_t.dims().first().copied().unwrap_or(0),
            Self::Affine { w, .. } => w.dims().1,
        }
    }

    /// Number of outputs `n`.
    #[must_use]
    pub fn out_features(&self) -> usize {
        match self {
            Self::Dense { weight_t, .. } => weight_t.dims().get(1).copied().unwrap_or(0),
            Self::Affine { w, .. } => w.dims().0,
        }
    }

    /// The bias, if any.
    #[must_use]
    pub fn bias(&self) -> Option<&Tensor> {
        match self {
            Self::Dense { bias, .. } | Self::Affine { bias, .. } => bias.as_ref(),
        }
    }

    /// The quantized weight, `None` for a dense projection.
    #[must_use]
    pub fn quantized(&self) -> Option<&AffineQTensor> {
        match self {
            Self::Dense { .. } => None,
            Self::Affine { w, .. } => Some(w),
        }
    }

    /// The dense weight `[out_features, in_features]` in `dtype` (a dequantized copy for a
    /// quantized projection). Meant for tests and for fallbacks, not for the hot path.
    ///
    /// # Errors
    ///
    /// Fails when the conversion fails.
    pub fn dense_weight(&self, dtype: crate::device::DType) -> Result<Tensor> {
        let _ = dtype;
        not_implemented("quant::Linear::dense_weight")
    }

    /// Moves the projection to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let _ = device;
        not_implemented("quant::Linear::to_device")
    }
}
