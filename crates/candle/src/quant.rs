//! Dense and MLX-affine-quantized linear projections (the analogue of `chime_mlx::Linear`).
//!
//! A quantized weight is the fork's [`AffineQTensor`] (`candle_nn::affine`): MLX's affine format,
//! bits {3, 4, 6, 8}, groups {32, 64, 128}, any `k` that is a multiple of the group (896, 1024,
//! 3072, 2048 ... no GGML K-quant constraints), with CPU kernels (NEON, AVX2, portable) and Metal
//! kernels (matrix-vector for 1 to a few rows, simdgroup kernels up to 48 rows, a tiled matrix
//! kernel above; on the GPUs with neural accelerators, M5 and later, kernels on those units from 4
//! rows). Every method here works on the CPU and on Metal.
//!
//! # Performance contract
//!
//! * **Fused projections.** [`Linear::concat_outputs`] fuses q/k/v and gate/up into one weight by
//!   concatenating the packed rows, so a layer needs two dispatches for four projections.
//! * **Activations stay in their dtype** (F16 in the Chime models); accumulation is F32 inside the
//!   kernels; [`Linear::forward`] returns the dtype of its input.
//! * **No host round trips**: nothing here reads a device tensor back.

use std::collections::HashSet;

pub use candle_nn::affine::AffineQTensor;
use chime_nn::QuantConfig;

use crate::{
    device::{DType, Device, Error, Result, Tensor, cast},
    loader::{Fusion, RawTensors, take},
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
    ///
    /// On the CPU, F16 and BF16 weights are promoted to F32 when the projection is loaded or
    /// moved there: candle's CPU matmul (Accelerate) has no half-precision kernel, and the CPU is
    /// the fallback device, not the fast one. The result is cast back to the dtype of the input.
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
        let weight = take(raw, &format!("{prefix}.weight"))?;
        let bias = raw.remove(&format!("{prefix}.bias"));
        if let Some(spec) = q
            && let Some((scales, biases)) = take_quant_tensors(raw, prefix)
        {
            let w = affine_from_tensors(prefix, weight, scales, biases, spec)?;
            return Ok(Self::Affine { w, bias });
        }
        if weight.dtype() == DType::U32 {
            return Err(Error::Msg(format!(
                "`{prefix}.weight` is a packed U32 weight but `{prefix}.scales` / \
                 `{prefix}.biases` or the quantization spec are missing"
            )));
        }
        check_float(prefix, &weight)?;
        let (weight, bias) = promote_on_cpu(weight, bias)?;
        Ok(Self::Dense {
            weight_t: weight.t()?,
            bias,
        })
    }

    /// [`Self::load`] when `{prefix}.weight` is in `raw`, else `None`: for a projection that a load
    /// may have fused (see [`Self::fusion`]), whose parts are in `raw` under their own names when
    /// it did not.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_if_present(
        raw: &mut RawTensors,
        prefix: &str,
        q: Option<QuantSpec>,
    ) -> Result<Option<Self>> {
        if raw.contains_key(&format!("{prefix}.weight")) {
            Self::load(raw, prefix, q).map(Some)
        } else {
            Ok(None)
        }
    }

    /// The group of fusions with which a load reads the projections `parts` of a file (prefixes
    /// such as `model.layers.0.self_attn.q_proj`) into the one projection `fused` (prefix
    /// `model.layers.0.self_attn.qkv_proj`): the packed rows, the scales, the biases and the bias
    /// are the rows of the fused tensors, in the order of `parts`, which is what
    /// [`Self::concat_outputs`] makes of the loaded parts without building them (see
    /// `loader::LoadOptions::fuse`). `None` when the parts of the file cannot be fused as a group:
    /// a part has no weight, the file has the fused projection already, or the quantization
    /// tensors or the bias are in some of the parts and not in the others (a quantized projection
    /// next to a dense one; a bias that only some parts have is zero filled by
    /// [`Self::concat_outputs`] and not by a read of the file).
    #[must_use]
    pub fn fusion(tensors: &HashSet<&str>, fused: &str, parts: &[String]) -> Option<Vec<Fusion>> {
        let has = |part: &str, suffix: &str| tensors.contains(format!("{part}.{suffix}").as_str());
        let all = |suffix: &str| parts.iter().all(|p| has(p, suffix));
        let none = |suffix: &str| parts.iter().all(|p| !has(p, suffix));
        // (a file that has the fused projection already, as some checkpoints do, needs no fusion)
        if parts.is_empty() || !all("weight") || has(fused, "weight") {
            return None;
        }
        let quantized = all("scales") && all("biases");
        let dense = none("scales") && none("biases");
        if !quantized && !dense {
            return None;
        }
        let biased = all("bias");
        if !biased && !none("bias") {
            return None;
        }
        let suffixes = ["weight", "scales", "biases", "bias"];
        let wanted = |suffix: &str| match suffix {
            "weight" => true,
            "scales" | "biases" => quantized,
            _ => biased,
        };
        Some(
            suffixes
                .into_iter()
                .filter(|s| wanted(s))
                .map(|suffix| {
                    Fusion::new(
                        format!("{fused}.{suffix}"),
                        parts.iter().map(|p| format!("{p}.{suffix}")),
                    )
                })
                .collect(),
        )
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
        let Some(first) = parts.first() else {
            return Err(Error::Msg(
                "cannot fuse an empty list of projections".into(),
            ));
        };
        let bias = concat_biases(parts)?;
        match first {
            Self::Affine { .. } => {
                let mut ws = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        Self::Affine { w, .. } => ws.push(w),
                        Self::Dense { .. } => {
                            return Err(Error::Msg(
                                "cannot fuse quantized and dense projections".into(),
                            ));
                        }
                    }
                }
                Ok(Self::Affine {
                    w: AffineQTensor::concat_rows(&ws)?,
                    bias,
                })
            }
            Self::Dense { .. } => {
                let mut rows = Vec::with_capacity(parts.len());
                for p in parts {
                    match p {
                        Self::Dense { weight_t, .. } => rows.push(weight_t.t()?),
                        Self::Affine { .. } => {
                            return Err(Error::Msg(
                                "cannot fuse dense and quantized projections".into(),
                            ));
                        }
                    }
                }
                let refs: Vec<&Tensor> = rows.iter().collect();
                Ok(Self::Dense {
                    weight_t: Tensor::cat(&refs, 0)?.t()?,
                    bias,
                })
            }
        }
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
        match self {
            Self::Affine { w, bias } => add_bias(w.matmul_t(x)?, bias.as_ref()),
            Self::Dense { weight_t, bias } => add_bias(dense_matmul(x, weight_t)?, bias.as_ref()),
        }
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
    pub fn dense_weight(&self, dtype: DType) -> Result<Tensor> {
        match self {
            Self::Affine { w, .. } => w.dequantize(dtype),
            Self::Dense { weight_t, .. } => cast(&weight_t.t()?, dtype)?.contiguous(),
        }
    }

    /// Moves the projection to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let bias = |b: &Option<Tensor>| b.as_ref().map(|t| t.to_device(device)).transpose();
        Ok(match self {
            Self::Dense { weight_t, bias: b } => {
                let (w, b) = promote_on_cpu(weight_t.to_device(device)?, bias(b)?)?;
                Self::Dense {
                    weight_t: w,
                    bias: b,
                }
            }
            Self::Affine { w, bias: b } => Self::Affine {
                w: w.to_device(device)?,
                bias: bias(b)?,
            },
        })
    }
}

/// Removes `{prefix}.scales` and `{prefix}.biases` from `raw` when both exist.
pub(crate) fn take_quant_tensors(raw: &mut RawTensors, prefix: &str) -> Option<(Tensor, Tensor)> {
    let (sk, bk) = (format!("{prefix}.scales"), format!("{prefix}.biases"));
    if raw.contains_key(&sk) && raw.contains_key(&bk) {
        Some((raw.remove(&sk)?, raw.remove(&bk)?))
    } else {
        None
    }
}

/// Builds an [`AffineQTensor`] from the three stored tensors, checking the spec against their
/// shapes (a packed weight `[n, k * bits / 32]` with scales `[n, k / group_size]` fixes `bits`).
pub(crate) fn affine_from_tensors(
    prefix: &str,
    weight: Tensor,
    scales: Tensor,
    biases: Tensor,
    spec: QuantSpec,
) -> Result<AffineQTensor> {
    let (_, packed) = weight.dims2()?;
    let (_, groups) = scales.dims2()?;
    // The spec is caller input: every product is overflow checked (a spec that overflows cannot
    // match any tensor).
    let mismatch = |implied: Option<usize>, k: Option<usize>| {
        Error::Msg(format!(
            "`{prefix}`: weight {:?} with scales {:?} is not {}-bit with groups of {} (the shapes \
             imply {} bits over k = {})",
            weight.shape(),
            scales.shape(),
            spec.bits,
            spec.group_size,
            implied.map_or_else(|| "?".to_string(), |v| v.to_string()),
            k.map_or_else(|| "?".to_string(), |v| v.to_string()),
        ))
    };
    let k = groups
        .checked_mul(spec.group_size)
        .ok_or_else(|| mismatch(None, None))?;
    let bits_of_weight = packed
        .checked_mul(32)
        .ok_or_else(|| mismatch(None, Some(k)))?;
    let implied = bits_of_weight.checked_div(k).unwrap_or(0);
    if implied != spec.bits || Some(bits_of_weight) != spec.bits.checked_mul(k) {
        return Err(mismatch(Some(implied), Some(k)));
    }
    AffineQTensor::new(weight, scales, biases, spec.bits, spec.group_size)
        .map_err(|e| Error::Msg(format!("`{prefix}`: {e}")))
}

/// `x[.., k] @ w_t[k, n]` -> `[.., n]` in the dtype of `x` (a dense projection): the CPU multiplies
/// in F32 (candle's Accelerate matmul has no half kernel), a GPU in the weight dtype.
pub(crate) fn dense_matmul(x: &Tensor, w_t: &Tensor) -> Result<Tensor> {
    let dims = x.dims();
    let Some((&k, lead_dims)) = dims.split_last() else {
        return Err(Error::Msg("matmul: input has no dimension".into()));
    };
    let compute = if x.device().is_cpu() && w_t.dtype() != DType::F64 {
        DType::F32
    } else {
        w_t.dtype()
    };
    let rows: usize = lead_dims.iter().product();
    let x2 = cast(&x.contiguous()?, compute)?.reshape((rows, k))?;
    let y = x2.matmul(&cast(w_t, compute)?)?;
    let mut out_dims = lead_dims.to_vec();
    out_dims.push(w_t.dim(1)?);
    cast(&y.reshape(out_dims)?, x.dtype())
}

/// Promotes F16 / BF16 dense parameters that live on the CPU to F32 (see [`Linear::Dense`]).
fn promote_on_cpu(weight: Tensor, bias: Option<Tensor>) -> Result<(Tensor, Option<Tensor>)> {
    if !weight.device().is_cpu() || !matches!(weight.dtype(), DType::F16 | DType::BF16) {
        return Ok((weight, bias));
    }
    let bias = bias.map(|b| cast(&b, DType::F32)).transpose()?;
    Ok((cast(&weight, DType::F32)?, bias))
}

/// F16, BF16 or F32 only.
fn check_float(prefix: &str, weight: &Tensor) -> Result<()> {
    match weight.dtype() {
        DType::F16 | DType::BF16 | DType::F32 => Ok(()),
        other => Err(Error::Msg(format!(
            "`{prefix}.weight`: a dense projection needs an F16, BF16 or F32 weight, got {other:?}"
        ))),
    }
}

/// `y + bias` over the last dimension (in the dtype of `y`).
fn add_bias(y: Tensor, bias: Option<&Tensor>) -> Result<Tensor> {
    let Some(b) = bias else {
        return Ok(y);
    };
    y.broadcast_add(&cast(b, y.dtype())?)
}

/// Concatenates the biases of fused parts; a part without bias contributes zeros. `None` when no
/// part has a bias.
fn concat_biases(parts: &[&Linear]) -> Result<Option<Tensor>> {
    let Some(proto) = parts.iter().find_map(|p| p.bias()) else {
        return Ok(None);
    };
    let mut cols = Vec::with_capacity(parts.len());
    for p in parts {
        cols.push(match p.bias() {
            Some(b) => cast(b, proto.dtype())?,
            None => Tensor::zeros(p.out_features(), proto.dtype(), proto.device())?,
        });
    }
    let refs: Vec<&Tensor> = cols.iter().collect();
    Ok(Some(Tensor::cat(&refs, 0)?))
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
    use super::*;
    use crate::device::testing::{devices, diff, noise, tensor, to_f32};

    /// `[n, k]` random weights quantized on the CPU, as raw tensors under `prefix`.
    fn quantized_raw(
        prefix: &str,
        n: usize,
        k: usize,
        spec: QuantSpec,
        seed: u64,
        device: &Device,
        bias: bool,
    ) -> RawTensors {
        let w = tensor(&noise(n * k, seed, 0.5), &[n, k], DType::F16, &Device::Cpu).unwrap();
        let q = AffineQTensor::quantize(&w, spec.bits, spec.group_size).unwrap();
        let mut raw = RawTensors::new();
        raw.insert(
            format!("{prefix}.weight"),
            q.weight().to_device(device).unwrap(),
        );
        raw.insert(
            format!("{prefix}.scales"),
            q.scales().to_device(device).unwrap(),
        );
        raw.insert(
            format!("{prefix}.biases"),
            q.biases().to_device(device).unwrap(),
        );
        if bias {
            let b = tensor(&noise(n, seed + 99, 0.25), &[n], DType::F16, device).unwrap();
            raw.insert(format!("{prefix}.bias"), b);
        }
        raw
    }

    /// Reference `x @ dense_weight^T (+ bias)` computed on the CPU in f32.
    fn reference(lin: &Linear, x: &Tensor) -> Vec<f32> {
        let w = lin
            .dense_weight(DType::F32)
            .unwrap()
            .to_device(&Device::Cpu)
            .unwrap();
        let x = x
            .to_device(&Device::Cpu)
            .unwrap()
            .to_dtype(DType::F32)
            .unwrap();
        let dims = x.dims().to_vec();
        let k = *dims.last().unwrap();
        let rows: usize = dims[..dims.len() - 1].iter().product();
        let mut y = x
            .reshape((rows, k))
            .unwrap()
            .matmul(&w.t().unwrap())
            .unwrap();
        if let Some(b) = lin.bias() {
            y = y
                .broadcast_add(
                    &b.to_device(&Device::Cpu)
                        .unwrap()
                        .to_dtype(DType::F32)
                        .unwrap(),
                )
                .unwrap();
        }
        to_f32(&y).unwrap()
    }

    #[test]
    fn affine_forward_matches_the_dequantized_reference() {
        for device in devices() {
            for (bits, group, k) in [(4, 64, 256), (8, 64, 192), (3, 64, 256), (6, 32, 96)] {
                let spec = QuantSpec::new(bits, group);
                let mut raw = quantized_raw("p", 80, k, spec, 3, &device, true);
                let lin = Linear::load(&mut raw, "p", Some(spec)).unwrap();
                assert!(raw.is_empty(), "every tensor of the projection is consumed");
                assert_eq!((lin.in_features(), lin.out_features()), (k, 80));
                assert!(lin.quantized().is_some() && lin.bias().is_some());
                for m in [1usize, 2, 8, 17, 48] {
                    let x = tensor(
                        &noise(m * k, 7 + m as u64, 1.0),
                        &[m, k],
                        DType::F16,
                        &device,
                    )
                    .unwrap();
                    let y = lin.forward(&x).unwrap();
                    assert_eq!(y.dims(), &[m, 80]);
                    assert_eq!(y.dtype(), DType::F16, "output keeps the input dtype");
                    let (max, rms) = diff(&to_f32(&y).unwrap(), &reference(&lin, &x));
                    assert!(
                        max < 0.02 && rms < 0.005,
                        "{bits}-bit g{group} k={k} m={m}: max {max} rms {rms}"
                    );
                }
                // leading dimensions are preserved
                let x = tensor(&noise(3 * 5 * k, 5, 1.0), &[3, 5, k], DType::F16, &device).unwrap();
                assert_eq!(lin.forward(&x).unwrap().dims(), &[3, 5, 80]);
            }
        }
    }

    #[test]
    fn dense_forward_matches_the_reference_with_and_without_bias() {
        for device in devices() {
            for bias in [false, true] {
                let (n, k) = (48, 64);
                let mut raw = RawTensors::new();
                raw.insert(
                    "d.weight".into(),
                    tensor(&noise(n * k, 1, 0.5), &[n, k], DType::F16, &device).unwrap(),
                );
                if bias {
                    raw.insert(
                        "d.bias".into(),
                        tensor(&noise(n, 2, 0.5), &[n], DType::F16, &device).unwrap(),
                    );
                }
                let lin = Linear::load(&mut raw, "d", None).unwrap();
                assert!(raw.is_empty() && lin.quantized().is_none());
                assert_eq!(lin.bias().is_some(), bias);
                for m in [1usize, 5, 33] {
                    let x = tensor(&noise(2 * m * k, 11, 1.0), &[2, m, k], DType::F16, &device)
                        .unwrap();
                    let y = lin.forward(&x).unwrap();
                    assert_eq!(y.dims(), &[2, m, n]);
                    let (max, _) = diff(&to_f32(&y).unwrap(), &reference(&lin, &x));
                    assert!(max < 0.05, "dense m={m} bias={bias} max {max}");
                }
                // f32 projections (smart-punct style heads) are exact to f32 rounding
                let w32 = tensor(&noise(n * k, 1, 0.5), &[n, k], DType::F32, &device).unwrap();
                let mut raw = RawTensors::from([("h.weight".to_string(), w32)]);
                let lin = Linear::load(&mut raw, "h", None).unwrap();
                let x = tensor(&noise(k, 4, 1.0), &[1, k], DType::F32, &device).unwrap();
                let (max, _) = diff(
                    &to_f32(&lin.forward(&x).unwrap()).unwrap(),
                    &reference(&lin, &x),
                );
                assert!(max < 1e-4, "f32 dense max {max}");
            }
        }
    }

    /// A projection of no row is empty whatever the activation dtype (a zero-length cast or
    /// matmul dispatch panics on Metal and poisons the device for the process).
    #[test]
    fn forward_of_no_rows_is_empty_in_every_activation_dtype() {
        for device in devices() {
            let (n, k) = (48, 64);
            let spec = QuantSpec::new(4, 64);
            let mut raw = quantized_raw("a", n, k, spec, 3, &device, true);
            let affine = Linear::load(&mut raw, "a", Some(spec)).unwrap();
            let mut raw = RawTensors::from([(
                "d.weight".to_string(),
                tensor(&noise(n * k, 1, 0.5), &[n, k], DType::F16, &device).unwrap(),
            )]);
            let dense = Linear::load(&mut raw, "d", None).unwrap();
            for lin in [&affine, &dense] {
                for dtype in [DType::F16, DType::BF16, DType::F32] {
                    let none = tensor(&[], &[0, k], dtype, &device).unwrap();
                    let y = lin.forward(&none).unwrap();
                    assert_eq!((y.dims(), y.dtype()), (&[0, n][..], dtype));
                    let y = lin
                        .forward(&tensor(&[], &[2, 0, k], dtype, &device).unwrap())
                        .unwrap();
                    assert_eq!((y.dims(), y.dtype()), (&[2, 0, n][..], dtype));
                    // an empty input of the wrong width is still an error
                    let wrong = tensor(&[], &[3, 0], dtype, &device).unwrap();
                    assert!(lin.forward(&wrong).is_err());
                }
                // the device still computes
                let x = tensor(&noise(k, 2, 1.0), &[1, k], DType::F16, &device).unwrap();
                assert_eq!(lin.forward(&x).unwrap().dims(), &[1, n]);
            }
        }
    }

    #[test]
    fn fused_projection_equals_the_parts() {
        for device in devices() {
            let spec = QuantSpec::new(4, 64);
            let k = 128;
            let mut raw = RawTensors::new();
            for (name, n, seed, bias) in
                [("q", 64, 1, true), ("k", 32, 2, false), ("v", 32, 3, true)]
            {
                raw.extend(quantized_raw(name, n, k, spec, seed, &device, bias));
            }
            let parts: Vec<Linear> = ["q", "k", "v"]
                .iter()
                .map(|p| Linear::load(&mut raw, p, Some(spec)).unwrap())
                .collect();
            let fused = Linear::concat_outputs(&[&parts[0], &parts[1], &parts[2]]).unwrap();
            assert_eq!((fused.in_features(), fused.out_features()), (k, 128));
            assert_eq!(
                fused.bias().unwrap().dims(),
                &[128],
                "a part without bias contributes zeros"
            );
            for m in [1usize, 4, 20] {
                let x = tensor(&noise(m * k, 21, 1.0), &[m, k], DType::F16, &device).unwrap();
                let y = to_f32(&fused.forward(&x).unwrap()).unwrap();
                let mut want = Vec::new();
                for r in 0..m {
                    for p in &parts {
                        let row = x.narrow(0, r, 1).unwrap();
                        want.extend(to_f32(&p.forward(&row).unwrap()).unwrap());
                    }
                }
                let (max, _) = diff(&y, &want);
                assert!(max < 0.02, "fused vs parts m={m}: {max}");
            }
            // dense parts fuse too
            let dense: Vec<Linear> = (0..2)
                .map(|i| {
                    let mut r = RawTensors::from([(
                        "w.weight".to_string(),
                        tensor(&noise(16 * 24, i + 5, 0.5), &[16, 24], DType::F16, &device)
                            .unwrap(),
                    )]);
                    Linear::load(&mut r, "w", None).unwrap()
                })
                .collect();
            let f = Linear::concat_outputs(&[&dense[0], &dense[1]]).unwrap();
            assert_eq!((f.in_features(), f.out_features()), (24, 32));
            let x = tensor(&noise(3 * 24, 8, 1.0), &[3, 24], DType::F16, &device).unwrap();
            let (max, _) = diff(
                &to_f32(&f.forward(&x).unwrap()).unwrap(),
                &reference(&f, &x),
            );
            assert!(max < 0.05, "dense fused {max}");
        }
    }

    /// The fusion plan of a file: which tensors fuse as a group, and when nothing does.
    #[test]
    fn the_fusion_plan_follows_what_the_file_has() {
        let names =
            |list: &[&str]| -> HashSet<String> { list.iter().map(|s| (*s).to_string()).collect() };
        let plan = |set: &HashSet<String>| {
            let refs: HashSet<&str> = set.iter().map(String::as_str).collect();
            let parts = ["l.q".to_string(), "l.k".to_string()];
            Linear::fusion(&refs, "l.qk", &parts)
                .map(|group| group.into_iter().map(|f| f.name).collect::<Vec<_>>())
        };
        let quantized = [
            "l.q.weight",
            "l.q.scales",
            "l.q.biases",
            "l.k.weight",
            "l.k.scales",
            "l.k.biases",
        ];
        assert_eq!(
            plan(&names(&quantized)).unwrap(),
            ["l.qk.weight", "l.qk.scales", "l.qk.biases"]
        );
        // a bias of every part is fused as well, one that only some parts have is not (nothing is)
        let biased = [&quantized[..], &["l.q.bias", "l.k.bias"]].concat();
        assert_eq!(plan(&names(&biased)).unwrap().len(), 4);
        let lopsided = [&quantized[..], &["l.q.bias"]].concat();
        assert!(plan(&names(&lopsided)).is_none());
        // dense parts fuse their weights only
        assert_eq!(
            plan(&names(&["l.q.weight", "l.k.weight"])).unwrap(),
            ["l.qk.weight"]
        );
        // a quantized part next to a dense one, a part without a weight, a lone scales tensor
        assert!(
            plan(&names(&[
                "l.q.weight",
                "l.q.scales",
                "l.q.biases",
                "l.k.weight"
            ]))
            .is_none()
        );
        assert!(plan(&names(&["l.q.weight"])).is_none());
        assert!(plan(&names(&["l.q.weight", "l.k.weight", "l.k.scales"])).is_none());
        // a file that has the fused projection already needs no fusion
        let prefused = [&quantized[..], &["l.qk.weight"]].concat();
        assert!(plan(&names(&prefused)).is_none());
        assert!(Linear::fusion(&HashSet::new(), "x", &[]).is_none());
    }

    #[test]
    fn invalid_loads_and_fusions_are_reported() {
        let device = Device::Cpu;
        let spec = QuantSpec::new(4, 64);
        // a spec that disagrees with the shapes
        let mut raw = quantized_raw("p", 8, 128, spec, 1, &device, false);
        let err = Linear::load(&mut raw, "p", Some(QuantSpec::new(8, 64)))
            .unwrap_err()
            .to_string();
        assert!(err.contains("8-bit") && err.contains("4 bits"), "{err}");
        // a packed weight without quantization spec
        let mut raw = quantized_raw("p", 8, 128, spec, 1, &device, false);
        let err = Linear::load(&mut raw, "p", None).unwrap_err().to_string();
        assert!(err.contains("packed"), "{err}");
        // missing weight
        let err = Linear::load(&mut RawTensors::new(), "p", None)
            .unwrap_err()
            .to_string();
        assert!(err.contains("missing tensor `p.weight`"), "{err}");
        // empty and mixed fusions
        assert!(Linear::concat_outputs(&[]).is_err());
        let mut raw = quantized_raw("a", 8, 128, spec, 1, &device, false);
        let a = Linear::load(&mut raw, "a", Some(spec)).unwrap();
        let mut raw = RawTensors::from([(
            "d.weight".to_string(),
            tensor(&noise(8 * 128, 1, 0.5), &[8, 128], DType::F16, &device).unwrap(),
        )]);
        let d = Linear::load(&mut raw, "d", None).unwrap();
        assert!(Linear::concat_outputs(&[&a, &d]).is_err());
        assert!(Linear::concat_outputs(&[&d, &a]).is_err());
        // spec conversion
        assert_eq!(
            QuantSpec::try_from(QuantConfig {
                group_size: 64,
                bits: 4
            })
            .unwrap(),
            spec
        );
        assert!(
            QuantSpec::try_from(QuantConfig {
                group_size: 64,
                bits: 0
            })
            .is_err()
        );
        assert!(
            QuantSpec::try_from(QuantConfig {
                group_size: -1,
                bits: 4
            })
            .is_err()
        );
    }

    #[test]
    fn to_device_moves_the_projection() {
        let devs = devices();
        let Some(gpu) = devs.get(1) else {
            return;
        };
        let spec = QuantSpec::new(4, 64);
        let mut raw = quantized_raw("p", 16, 128, spec, 5, &Device::Cpu, true);
        let cpu = Linear::load(&mut raw, "p", Some(spec)).unwrap();
        let moved = cpu.to_device(gpu).unwrap();
        assert!(moved.quantized().unwrap().device().same_device(gpu));
        let x = tensor(&noise(2 * 128, 3, 1.0), &[2, 128], DType::F16, gpu).unwrap();
        let (max, _) = diff(
            &to_f32(&moved.forward(&x).unwrap()).unwrap(),
            &reference(&cpu, &x),
        );
        assert!(max < 0.02, "{max}");
    }
}
