//! Normalization layers (the analogue of `mlx_rs::fast::{rms_norm, layer_norm}`).
//!
//! Every function normalizes over the **last dimension**, keeps the input dtype (F16 in the Chime
//! models; the reduction is done in F32 inside the kernels) and works on the CPU and on Metal.
//!
//! # Fusion points
//!
//! The functions are the single call sites the Qwen3 block uses, so a fused kernel (`ops/`, WS-O)
//! can replace the composed code behind the same signature: [`rms_norm_heads`] (q/k norm) and
//! [`add_rms_norm`] (residual add + norm) are the two that the profile of the real engine asks
//! for first. Until then they are composed from the candle kernels.

use candle_nn::ops;

use crate::device::{Result, Tensor, cast};

/// `x * rsqrt(mean(x^2) + eps) * weight` over the last dimension (`weight` has that size).
///
/// `x` of any rank; a non-contiguous `x` is made contiguous first. The product with the F16 weight
/// is rounded like MLX's `fast::rms_norm` (normalize, round to the activation dtype, then scale).
///
/// # Errors
///
/// Fails when `weight` is not `[x.dim(last)]`, or on a dtype or device mismatch.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let weight = same_dtype(weight, x)?;
    ops::rms_norm(&x.contiguous()?, &weight, eps)
}

/// `t` in the dtype of `like` (a clone when it already is).
fn same_dtype(t: &Tensor, like: &Tensor) -> Result<Tensor> {
    cast(t, like.dtype())
}

/// Per-head RMS norm of a `[.., n_heads, head_dim]` (or `[.., head_dim]`) tensor: the q-norm and
/// k-norm of Qwen3 (`weight` is `[head_dim]`, shared by all heads, applied **before** `RoPE`).
/// Identical to [`rms_norm`]; a separate function so that the fused q/k-norm + `RoPE` + KV-append
/// kernel of WS-O replaces exactly this call.
///
/// # Errors
///
/// As [`rms_norm`].
pub fn rms_norm_heads(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    rms_norm(x, weight, eps)
}

/// `(x - mean) * rsqrt(var + eps) * weight + bias` over the last dimension (the Whisper-style
/// audio encoder layer norm). A missing `bias` is zero.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn layer_norm(x: &Tensor, weight: &Tensor, bias: Option<&Tensor>, eps: f32) -> Result<Tensor> {
    let weight = same_dtype(weight, x)?;
    let bias = match bias {
        Some(b) => same_dtype(b, x)?,
        None => weight.zeros_like()?,
    };
    ops::layer_norm(&x.contiguous()?, &weight, &bias, eps)
}

/// Residual add followed by RMS norm: returns `(sum, normed)` with `sum = residual + delta` (the
/// new residual stream) and `normed = rms_norm(sum, weight, eps)`. The `post_attention_layernorm`
/// of a block takes `(h, attn_out)`.
///
/// This is the two generic operations on every device: on the CPU the vectorized addition of
/// candle followed by the row kernel of the fork's `rms_norm` takes less time than a kernel that
/// does both in one pass (measured at 1 to 12 rows of 1024: 1.2 to 7.0 microseconds against 1.8 to
/// 11.3), the data being in the cache the pass over the memory that fusion saves costs nothing,
/// and the conversions to and from `f32` that it needs more.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn add_rms_norm(
    residual: &Tensor,
    delta: &Tensor,
    weight: &Tensor,
    eps: f32,
) -> Result<(Tensor, Tensor)> {
    let sum = residual.broadcast_add(delta)?;
    let normed = rms_norm(&sum, weight, eps)?;
    Ok((sum, normed))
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
mod tests {
    use super::*;
    use crate::device::{
        DType,
        testing::{devices, diff, noise, tensor, to_f32},
    };

    /// f64 reference of an RMS norm over rows of `n` values.
    fn ref_rms(x: &[f32], w: &[f32], n: usize, eps: f32) -> Vec<f32> {
        x.chunks(n)
            .flat_map(|row| {
                let ms: f64 = row
                    .iter()
                    .map(|&v| f64::from(v) * f64::from(v))
                    .sum::<f64>()
                    / n as f64;
                let inv = 1.0 / (ms + f64::from(eps)).sqrt();
                row.iter()
                    .zip(w)
                    .map(move |(&v, &g)| (f64::from(v) * inv * f64::from(g)) as f32)
            })
            .collect()
    }

    #[test]
    fn rms_norm_matches_the_reference_on_every_device() {
        for device in devices() {
            for (rows, n, dtype) in [
                (4usize, 1024usize, DType::F16),
                (7, 128, DType::F16),
                (3, 896, DType::F32),
            ] {
                let xv = noise(rows * n, 1, 3.0);
                let wv: Vec<f32> = noise(n, 2, 0.5).iter().map(|v| v + 1.0).collect();
                let x = tensor(&xv, &[rows, n], dtype, &device).unwrap();
                let w = tensor(&wv, &[n], dtype, &device).unwrap();
                let want = ref_rms(&to_f32(&x).unwrap(), &to_f32(&w).unwrap(), n, 1e-6);
                let y = rms_norm(&x, &w, 1e-6).unwrap();
                assert_eq!((y.dims(), y.dtype()), (&[rows, n][..], dtype));
                let (max, rms) = diff(&to_f32(&y).unwrap(), &want);
                let tol = if dtype == DType::F16 { 0.02 } else { 1e-4 };
                assert!(
                    max < tol && rms < tol / 4.0,
                    "{rows}x{n} {dtype:?}: max {max} rms {rms}"
                );
                // the per-head variant is the same function
                let yh = rms_norm_heads(&x, &w, 1e-6).unwrap();
                assert_eq!(to_f32(&yh).unwrap(), to_f32(&y).unwrap());
            }
            // a weight in another dtype is converted, a non-contiguous input is made contiguous
            let x = tensor(
                &noise(4 * 8 * 128, 3, 2.0),
                &[4, 8, 128],
                DType::F16,
                &device,
            )
            .unwrap();
            let w32 = tensor(&noise(128, 4, 0.5), &[128], DType::F32, &device).unwrap();
            let xt = x.transpose(0, 1).unwrap();
            assert!(!xt.is_contiguous());
            let y = rms_norm(&xt, &w32, 1e-6).unwrap();
            assert_eq!(y.dims(), &[8, 4, 128]);
            let direct = rms_norm(&x, &w32, 1e-6).unwrap().transpose(0, 1).unwrap();
            assert_eq!(to_f32(&y).unwrap(), to_f32(&direct).unwrap());
        }
    }

    #[test]
    fn layer_norm_matches_the_reference() {
        for device in devices() {
            let (rows, n) = (5usize, 256usize);
            let xv = noise(rows * n, 5, 2.0);
            let wv: Vec<f32> = noise(n, 6, 0.3).iter().map(|v| v + 1.0).collect();
            let bv = noise(n, 7, 0.3);
            let x = tensor(&xv, &[rows, n], DType::F16, &device).unwrap();
            let w = tensor(&wv, &[n], DType::F16, &device).unwrap();
            let b = tensor(&bv, &[n], DType::F16, &device).unwrap();
            let (xh, wh, bh) = (
                to_f32(&x).unwrap(),
                to_f32(&w).unwrap(),
                to_f32(&b).unwrap(),
            );
            for with_bias in [true, false] {
                let want: Vec<f32> = xh
                    .chunks(n)
                    .flat_map(|row| {
                        let mean = row.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
                        let var = row
                            .iter()
                            .map(|&v| (f64::from(v) - mean).powi(2))
                            .sum::<f64>()
                            / n as f64;
                        let inv = 1.0 / (var + 1e-5).sqrt();
                        (0..n)
                            .map(|i| {
                                let bias = if with_bias { f64::from(bh[i]) } else { 0.0 };
                                ((f64::from(row[i]) - mean) * inv * f64::from(wh[i]) + bias) as f32
                            })
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let y = layer_norm(&x, &w, with_bias.then_some(&b), 1e-5).unwrap();
                let (max, _) = diff(&to_f32(&y).unwrap(), &want);
                assert!(max < 0.03, "layer_norm bias={with_bias}: {max}");
            }
        }
    }

    #[test]
    fn add_rms_norm_returns_the_sum_and_its_norm() {
        for device in devices() {
            let (rows, n) = (3usize, 128usize);
            let r = tensor(&noise(rows * n, 8, 1.0), &[rows, n], DType::F16, &device).unwrap();
            let d = tensor(&noise(rows * n, 9, 1.0), &[rows, n], DType::F16, &device).unwrap();
            let w = tensor(
                &noise(n, 10, 0.2)
                    .iter()
                    .map(|v| v + 1.0)
                    .collect::<Vec<_>>(),
                &[n],
                DType::F16,
                &device,
            )
            .unwrap();
            let (sum, normed) = add_rms_norm(&r, &d, &w, 1e-6).unwrap();
            let want_sum: Vec<f32> = to_f32(&r)
                .unwrap()
                .iter()
                .zip(to_f32(&d).unwrap())
                .map(|(a, b)| a + b)
                .collect();
            let (max, _) = diff(&to_f32(&sum).unwrap(), &want_sum);
            assert!(max < 2e-3, "sum {max}");
            let want = to_f32(&rms_norm(&sum, &w, 1e-6).unwrap()).unwrap();
            assert_eq!(to_f32(&normed).unwrap(), want);
        }
    }

    /// `add_rms_norm` is the two generic operations on every device and in every dtype: the same
    /// bits as `broadcast_add` followed by `rms_norm`.
    #[test]
    fn add_rms_norm_is_the_two_generic_operations() {
        for device in devices() {
            for dtype in [DType::F16, DType::BF16, DType::F32] {
                let (rows, n) = (5usize, 96usize);
                let r = tensor(&noise(rows * n, 11, 3.0), &[rows, n], dtype, &device).unwrap();
                let d = tensor(&noise(rows * n, 12, 1.0), &[rows, n], dtype, &device).unwrap();
                let w = tensor(&noise(n, 13, 0.3), &[n], dtype, &device).unwrap();
                let (sum, normed) = add_rms_norm(&r, &d, &w, 1e-6).unwrap();
                let want_sum = r.broadcast_add(&d).unwrap();
                let want = rms_norm(&want_sum, &w, 1e-6).unwrap();
                assert_eq!(
                    to_f32(&sum).unwrap(),
                    to_f32(&want_sum).unwrap(),
                    "{dtype:?}"
                );
                assert_eq!(
                    to_f32(&normed).unwrap(),
                    to_f32(&want).unwrap(),
                    "{dtype:?}"
                );
            }
        }
    }
}
