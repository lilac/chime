//! `Linear::forward(x) + residual`: a projection and the residual connection that follows it.

use candle_nn::affine::Fusion;

use super::OneRowOps;
use crate::{
    device::{Result, Tensor},
    quant::Linear,
};

/// `linear.forward(x) + residual` (`residual` has the shape of the result and the dtype of `x`),
/// with the addition done inside the product kernel when the projection is an affine-quantized one
/// on Metal that the kernel covers (K a multiple of 128 and 1 to 48 rows, or on a GPU with neural
/// accelerators K a multiple of 64 and any number of rows) and the GPU has the accelerators
/// ([`super::residual_fusion_allowed`]), and the composed code otherwise. The projection's own
/// bias is fused too.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn linear_residual(x: &Tensor, linear: &Linear, residual: &Tensor) -> Result<Tensor> {
    fused_or_composed(x, linear, residual, false, false)
}

/// [`linear_residual`] for the decode step of a single sequence: when `one_row` fuses the
/// products of one row (`OneRowOps::residual`) the product of ONE row is fused as well, with the
/// matrix-vector kernel of the fork (`K` a multiple of 32, any `N`, every bit width, the sum formed
/// in `f32` and rounded once), on every GPU when `OneRowOps::residual_everywhere` says so (the
/// matrix-vector kernel is the same on the GPUs without accelerators, and the reason for which
/// [`super::residual_fusion_allowed`] keeps the residual of more rows composed there, the near ties
/// of the beam search of the Pinyin model, is not one of a greedy decode: a waiver that no GPU
/// without the accelerators has tested, see the field). Two rows and more are the same as
/// [`linear_residual`].
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn linear_residual_decode(
    x: &Tensor,
    linear: &Linear,
    residual: &Tensor,
    one_row: OneRowOps,
) -> Result<Tensor> {
    fused_or_composed(
        x,
        linear,
        residual,
        one_row.residual,
        one_row.residual_everywhere,
    )
}

fn fused_or_composed(
    x: &Tensor,
    linear: &Linear,
    residual: &Tensor,
    one_row: bool,
    one_row_everywhere: bool,
) -> Result<Tensor> {
    if let Linear::Affine { w, bias } = linear
        && residual.dtype() == x.dtype()
        && super::fusable(x)
        && super::fused_rows()
            .residual
            .wants(super::rows_of(x), one_row)
        && ((one_row && super::rows_of(x) == 1 && one_row_everywhere)
            || super::residual_fusion_allowed(x.device()))
        && residual.dims().last() == Some(&w.dims().0)
    {
        let fusion = Fusion::new().residual(residual);
        let fusion = match bias {
            Some(b) if b.dtype() == x.dtype() => Some(fusion.bias(b)),
            Some(_) => None,
            None => Some(fusion),
        };
        if let Some(fusion) = fusion
            && w.fused_kernel_available(x, &fusion)
        {
            let y = w.matmul_t_fused(x, &fusion)?;
            super::record(super::FusedOp::Residual);
            return Ok(y);
        }
    }
    composed(x, linear, residual)
}

/// The kit code that the fused kernel replaces.
pub(super) fn composed(x: &Tensor, linear: &Linear, residual: &Tensor) -> Result<Tensor> {
    linear.forward(x)?.broadcast_add(residual)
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
            testing::{devices, to_f32},
        },
        ops::{
            FusedCalls, fused_rows, residual_fusion_allowed,
            testing::{
                activations, counted, dense, encoders, errors, floor, linear, linear_truth,
                private_gpu,
            },
        },
    };

    /// On a GPU with the accelerators (or where the environment asks for the fusion) the fused
    /// kernel is what runs, one per call from 2 rows (`FusedRows`) up to the 48 rows that the
    /// kernels of every GPU cover; on the other GPUs, on the CPU, for one row and for a dense
    /// projection the composed code runs (see the same test of `rms_norm_linear`).
    #[test]
    fn the_fused_kernel_runs_where_it_covers_the_product() {
        for device in devices() {
            let (k, n) = (384usize, 256usize);
            for bias in [false, true] {
                let lin = linear(n, k, 9, bias, &device);
                for rows in [1usize, 2, 3, 5, 8, 12, 18, 24, 48] {
                    let x = activations(rows, k, 50 + rows as u64, &device);
                    let residual = activations(rows, n, 60 + rows as u64, &device);
                    let run = counted(&device, || linear_residual(&x, &lin, &residual).unwrap());
                    let products = usize::from(fused_rows().residual.contains(rows));
                    assert!(
                        run.residual_is(products) && run.calls.total() == run.calls.residual,
                        "{device:?} bias={bias} rows={rows}: {:?}",
                        run.calls
                    );
                }
            }
            let lin = linear(n, k, 9, false, &device);
            let x = activations(8, k, 70, &device);
            let residual = activations(8, n, 71, &device);
            let run = counted(&device, || {
                linear_residual(&x, &dense(&lin, &device), &residual).unwrap()
            });
            assert_eq!(run.calls, FusedCalls::default(), "{device:?} dense");
        }
    }

    #[test]
    fn matches_the_composed_code() {
        for device in devices() {
            let (k, n) = (384usize, 256usize);
            for (bias, decode) in [(false, false), (true, false), (false, true), (true, true)] {
                let lin = linear(n, k, 9, bias, &device);
                let dense_lin = dense(&lin, &device);
                let op = |x: &Tensor, lin: &Linear, residual: &Tensor| {
                    if decode {
                        linear_residual_decode(x, lin, residual, OneRowOps::ALL)
                    } else {
                        linear_residual(x, lin, residual)
                    }
                    .unwrap()
                };
                for rows in [1usize, 2, 5, 8, 12, 18, 24, 48, 49] {
                    let x = activations(rows, k, 50 + rows as u64, &device);
                    let residual = activations(rows, n, 60 + rows as u64, &device);
                    let got = op(&x, &lin, &residual);
                    let want = composed(&x, &lin, &residual).unwrap();
                    assert_eq!((got.dims(), got.dtype()), (&[1, rows, n][..], DType::F16));
                    if device.is_cpu() {
                        assert_eq!(
                            to_f32(&got).unwrap(),
                            to_f32(&want).unwrap(),
                            "cpu rows={rows}"
                        );
                    }
                    let xs: Vec<f64> = to_f32(&x).unwrap().iter().map(|&v| f64::from(v)).collect();
                    let truth: Vec<f64> = linear_truth(&lin, &xs)
                        .iter()
                        .zip(to_f32(&residual).unwrap())
                        .map(|(a, b)| a + f64::from(b))
                        .collect();
                    let (fused_max, _) = errors(&got, &truth);
                    let (composed_max, _) = errors(&want, &truth);
                    assert!(
                        fused_max <= 1.3 * composed_max + floor(&truth),
                        "{device:?} bias={bias} decode={decode} rows={rows}: fused {fused_max} \
                         composed {composed_max}"
                    );
                    let a = op(&x, &dense_lin, &residual);
                    let b = composed(&x, &dense_lin, &residual).unwrap();
                    assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
                }
            }
        }
    }

    /// The product of one row and its residual are one dispatch in the decode variant (on every
    /// GPU with `OneRowOps::ALL`), two in the plain op; from two
    /// rows on both are one dispatch where the GPU fuses the residual at all
    /// ([`residual_fusion_allowed`]).
    #[test]
    fn only_the_decode_variant_fuses_the_product_of_one_row() {
        if let Some(device) = private_gpu() {
            let (k, n) = (384usize, 256usize);
            let lin = linear(n, k, 9, false, &device);
            let fused = residual_fusion_allowed(&device);
            // (`OneRowOps::ALL` fuses the residual of one row on every GPU)
            let one_row = 1;
            for (rows, plain, decode) in [
                (1usize, 2u64, one_row),
                (2, if fused { 1 } else { 2 }, if fused { 1 } else { 2 }),
                (8, if fused { 1 } else { 2 }, if fused { 1 } else { 2 }),
            ] {
                let x = activations(rows, k, 50 + rows as u64, &device);
                let residual = activations(rows, n, 60 + rows as u64, &device);
                let count = |f: &dyn Fn() -> Tensor| {
                    let _ = f(); // the pipelines of the kernels exist from here on
                    let before = encoders(&device);
                    let _ = f();
                    encoders(&device) - before
                };
                assert_eq!(
                    count(&|| linear_residual(&x, &lin, &residual).unwrap()),
                    plain,
                    "rows={rows}: the plain op"
                );
                assert_eq!(
                    count(&|| linear_residual_decode(&x, &lin, &residual, OneRowOps::ALL).unwrap()),
                    decode,
                    "rows={rows}: the decode variant"
                );
            }
        }
    }

    /// The residual may be a view of a bigger tensor (the residual stream of the block).
    #[test]
    fn a_non_contiguous_residual_is_handled() {
        for device in devices() {
            let (k, n) = (128usize, 128usize);
            let lin = linear(n, k, 11, false, &device);
            let x = activations(6, k, 70, &device);
            let big = activations(6, 2 * n, 71, &device);
            let residual = big.narrow(2, 0, n).unwrap();
            assert!(!residual.is_contiguous());
            let got = linear_residual(&x, &lin, &residual).unwrap();
            let want = composed(&x, &lin, &residual).unwrap();
            let (max, _) = errors(
                &got,
                &to_f32(&want)
                    .unwrap()
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect::<Vec<_>>(),
            );
            assert!(max < 0.05, "{device:?}: {max}");
        }
    }
}
