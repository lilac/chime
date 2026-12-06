//! `Linear::forward(rms_norm(x))`: the input norm and the fused QKV projection of a layer.

use candle_nn::affine::Fusion;

use super::OneRowOps;
use crate::{
    device::{Result, Tensor},
    norm::rms_norm,
    quant::Linear,
};

/// `linear.forward(&rms_norm(x, norm_weight, eps))`, with the norm done inside the product kernel
/// (the activations are read once and the normalized ones never written) when the projection is
/// an affine-quantized one on Metal that the kernel covers (K a multiple of 128, 1 to 48 rows, or
/// up to 128 on a GPU with neural accelerators, the norm weight in the dtype of `x`); every other
/// case is the composed code.
///
/// The projection's own bias is fused too.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn rms_norm_linear(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    linear: &Linear,
) -> Result<Tensor> {
    fused_or_composed(x, norm_weight, eps, linear, false)
}

/// [`rms_norm_linear`] for the decode step of a single sequence: when `one_row` fuses the products
/// of one row (`OneRowOps::norm_linear`) the product of ONE row is fused as well, with the
/// matrix-vector kernel of the fork (the norm inside the product, `K` a multiple of 32, any `N`,
/// every bit width, the activations kept in `f32` and rounded once). Two and three rows are the
/// composed code (the fused norm is slower there), four to sixteen rows the same as
/// [`rms_norm_linear`].
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn rms_norm_linear_decode(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    linear: &Linear,
    one_row: OneRowOps,
) -> Result<Tensor> {
    fused_or_composed(x, norm_weight, eps, linear, one_row.norm_linear)
}

/// [`rms_norm_linear_decode`] for the final norm and the head of a decoder (the tied embedding as a
/// projection): the switch of the head (`OneRowOps::head`) decides whether the product of one row
/// is fused, not the one of the input norm + QKV product of the layers.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn rms_norm_head_decode(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    head: &Linear,
    one_row: OneRowOps,
) -> Result<Tensor> {
    fused_or_composed(x, norm_weight, eps, head, one_row.head)
}

fn fused_or_composed(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    linear: &Linear,
    one_row: bool,
) -> Result<Tensor> {
    if let Linear::Affine { w, bias } = linear
        && norm_weight.dtype() == x.dtype()
        && super::fusable(x)
        && super::fused_rows()
            .norm_linear
            .wants(super::rows_of(x), one_row)
    {
        let fusion = Fusion::new().rms_norm(norm_weight, eps);
        let fusion = match bias {
            Some(b) if b.dtype() == x.dtype() => fusion.bias(b),
            Some(_) => return composed(x, norm_weight, eps, linear),
            None => fusion,
        };
        if w.fused_kernel_available(x, &fusion) {
            let y = w.matmul_t_fused(x, &fusion)?;
            super::record(super::FusedOp::NormLinear);
            return Ok(y);
        }
    }
    composed(x, norm_weight, eps, linear)
}

/// The kit code that the fused kernel replaces.
pub(super) fn composed(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    linear: &Linear,
) -> Result<Tensor> {
    linear.forward(&rms_norm(x, norm_weight, eps)?)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::float_cmp
)]
mod tests {
    use super::*;
    use crate::{
        device::{
            DType,
            testing::{devices, noise, tensor, to_f32},
        },
        ops::{
            FusedCalls, fused_rows,
            testing::{
                activations, activations_with_outliers, counted, dense, encoders, errors, floor,
                linear, linear_truth, norm_truth, private_gpu,
            },
        },
    };

    /// The fused op is as accurate as the composed code (against an f64 truth), exactly the
    /// composed code on the CPU and for dense weights, with and without the projection's bias.
    #[test]
    fn matches_the_composed_code() {
        for device in devices() {
            let (k, n) = (256usize, 512usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            for (bias, decode) in [(false, false), (true, false), (false, true), (true, true)] {
                let lin = linear(n, k, 5, bias, &device);
                let dense_lin = dense(&lin, &device);
                // the decode variant also fuses the product of one row
                let op = |x: &Tensor, lin: &Linear| {
                    if decode {
                        rms_norm_linear_decode(x, &weight, 1e-6, lin, OneRowOps::ALL)
                    } else {
                        rms_norm_linear(x, &weight, 1e-6, lin)
                    }
                    .unwrap()
                };
                for rows in [1usize, 2, 5, 8, 12, 18, 24, 48, 49] {
                    let x = activations(rows, k, 10 + rows as u64, &device);
                    let got = op(&x, &lin);
                    let want = composed(&x, &weight, 1e-6, &lin).unwrap();
                    assert_eq!((got.dims(), got.dtype()), (&[1, rows, n][..], DType::F16));
                    if device.is_cpu() {
                        assert_eq!(
                            to_f32(&got).unwrap(),
                            to_f32(&want).unwrap(),
                            "cpu rows={rows}"
                        );
                    }
                    let truth = linear_truth(&lin, &norm_truth(&x, &weight, 1e-6));
                    let (fused_max, _) = errors(&got, &truth);
                    let (composed_max, _) = errors(&want, &truth);
                    assert!(
                        fused_max <= 1.3 * composed_max + floor(&truth),
                        "{device:?} bias={bias} decode={decode} rows={rows}: fused {fused_max} \
                         composed {composed_max}"
                    );
                    // dense weights run the composed code
                    let a = op(&x, &dense_lin);
                    let b = composed(&x, &weight, 1e-6, &dense_lin).unwrap();
                    assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
                }
            }
        }
    }

    /// Rows with a value of 30000 and a norm weight of about 4: `x * weight` (120000) is beyond the
    /// range of `f16` (65504), where the normalized product is not (the value is 32 times the
    /// weight at most): the fused op is finite and as accurate as the composed code (a kernel that
    /// rounds `x * weight` to `f16` first gives infinities).
    #[test]
    fn activations_beyond_the_range_of_f16_stay_finite_and_accurate() {
        for device in devices() {
            let (k, n) = (256usize, 512usize);
            let weight = tensor(
                &noise(k, 3, 1.0).iter().map(|v| 4.0 + v).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            for (bias, decode) in [(false, false), (true, false), (false, true), (true, true)] {
                let lin = linear(n, k, 5, bias, &device);
                for size in [20000.0_f32, 30000.0] {
                    for rows in [1usize, 4, 8, 12, 16, 18] {
                        let x = activations_with_outliers(rows, k, 10 + rows as u64, size, &device);
                        let got = if decode {
                            rms_norm_linear_decode(&x, &weight, 1e-6, &lin, OneRowOps::ALL)
                        } else {
                            rms_norm_linear(&x, &weight, 1e-6, &lin)
                        }
                        .unwrap();
                        let want = composed(&x, &weight, 1e-6, &lin).unwrap();
                        let truth = linear_truth(&lin, &norm_truth(&x, &weight, 1e-6));
                        let (fused_max, _) = errors(&got, &truth);
                        let (composed_max, _) = errors(&want, &truth);
                        assert!(
                            fused_max.is_finite()
                                && fused_max <= 2.0 * composed_max + floor(&truth),
                            "{device:?} bias={bias} decode={decode} rows={rows} outlier={size}: \
                             fused {fused_max} composed {composed_max}"
                        );
                    }
                }
            }
        }
    }

    /// On a GPU the fused kernel is what runs: one per call for the rows of `FusedRows` (K = 256 is
    /// covered by the kernels of every GPU up to 48 rows), none outside them, none on the CPU, for
    /// a dense projection or for a norm weight of another dtype. The composed code gives the same
    /// answer up to rounding, so no comparison of results can tell an op that has stopped reaching
    /// its kernel.
    #[test]
    fn the_fused_kernel_runs_where_it_covers_the_product() {
        for device in devices() {
            let (k, n) = (256usize, 512usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            for bias in [false, true] {
                let lin = linear(n, k, 5, bias, &device);
                for rows in [1usize, 2, 3, 4, 8, 16, 17, 24, 48] {
                    let x = activations(rows, k, 10 + rows as u64, &device);
                    let run = counted(&device, || {
                        rms_norm_linear(&x, &weight, 1e-6, &lin).unwrap()
                    });
                    let want =
                        usize::from(device.is_metal() && fused_rows().norm_linear.contains(rows));
                    assert_eq!(
                        run.calls,
                        FusedCalls {
                            norm_linear: want,
                            ..FusedCalls::default()
                        },
                        "{device:?} bias={bias} rows={rows}"
                    );
                }
            }
            // dense weights and a norm weight of another dtype are the composed code
            let lin = linear(n, k, 5, false, &device);
            let x = activations(8, k, 20, &device);
            let f32_weight = tensor(&noise(k, 4, 0.3), &[k], DType::F32, &device).unwrap();
            let run = counted(&device, || {
                rms_norm_linear(&x, &weight, 1e-6, &dense(&lin, &device)).unwrap();
                rms_norm_linear(&x, &f32_weight, 1e-6, &lin).unwrap();
            });
            assert_eq!(run.calls, FusedCalls::default(), "{device:?}");
        }
    }

    /// The products of one row are fused by the decode variant only: one dispatch instead of two
    /// (the norm and the product), and the same for two and three rows (the fused norm is slower
    /// there) and from four rows on for both.
    #[test]
    fn only_the_decode_variant_fuses_the_product_of_one_row() {
        if let Some(device) = private_gpu() {
            let (k, n) = (256usize, 512usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            let lin = linear(n, k, 5, false, &device);
            for (rows, plain, decode) in [(1usize, 2u64, 1u64), (2, 2, 2), (3, 2, 2), (4, 1, 1)] {
                let x = activations(rows, k, 10 + rows as u64, &device);
                let count = |f: &dyn Fn() -> Tensor| {
                    let _ = f(); // the pipelines of the kernels exist from here on
                    let before = encoders(&device);
                    let _ = f();
                    encoders(&device) - before
                };
                assert_eq!(
                    count(&|| rms_norm_linear(&x, &weight, 1e-6, &lin).unwrap()),
                    plain,
                    "rows={rows}: the plain op"
                );
                assert_eq!(
                    count(
                        &|| rms_norm_linear_decode(&x, &weight, 1e-6, &lin, OneRowOps::ALL)
                            .unwrap()
                    ),
                    decode,
                    "rows={rows}: the decode variant"
                );
            }
        }
    }

    /// A norm weight of another dtype is not fused (and still gives the composed result).
    #[test]
    fn another_weight_dtype_runs_the_composed_code() {
        for device in devices() {
            let (k, n) = (128usize, 256usize);
            let lin = linear(n, k, 6, false, &device);
            let weight = tensor(&noise(k, 4, 0.3), &[k], DType::F32, &device).unwrap();
            let x = activations(8, k, 20, &device);
            let a = rms_norm_linear(&x, &weight, 1e-6, &lin).unwrap();
            let b = composed(&x, &weight, 1e-6, &lin).unwrap();
            assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
        }
    }
}
