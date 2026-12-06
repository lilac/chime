//! `silu(gate) * up` of `Linear::forward(rms_norm(x))` for a fused gate/up projection.

use candle_nn::affine::{Activation, Fusion};

use super::OneRowOps;
use crate::{
    block::silu_mul,
    device::{Error, Result, Tensor},
    norm::rms_norm,
    quant::Linear,
};

/// `silu(gate) * up` where `[gate | up] = gate_up.forward(&rms_norm(x, norm_weight, eps))` and the
/// fused projection has `2 * intermediate` outputs (the gate rows first): the post-attention norm,
/// the projection and the `SwiGLU` activation in one kernel when `gate_up` is an affine-quantized
/// projection without bias on Metal that the kernel covers (K a multiple of 128, 1 to 24 rows, or
/// up to 128 on a GPU with neural accelerators, the norm weight in the dtype of `x`), the composed
/// code otherwise. The result has `intermediate` columns.
///
/// # Errors
///
/// Fails when the projection does not have `2 * intermediate` outputs, or on a shape, dtype or
/// device mismatch.
pub fn rms_norm_gate_up_swiglu(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    gate_up: &Linear,
    intermediate: usize,
) -> Result<Tensor> {
    fused_or_composed(x, norm_weight, eps, gate_up, intermediate, false)
}

/// [`rms_norm_gate_up_swiglu`] for the decode step of a single sequence: when `one_row` fuses the
/// products of one row (`OneRowOps::gate_up`) the product of ONE row is fused as well, with the
/// matrix-vector kernel of the fork (the norm, both halves of the product and `silu(gate) * up` in
/// one dispatch, `K` a multiple of 32, every bit width, the activations kept in `f32` and rounded
/// once). Two rows and more are the same as [`rms_norm_gate_up_swiglu`].
///
/// # Errors
///
/// Fails when the projection does not have `2 * intermediate` outputs, or on a shape, dtype or
/// device mismatch.
pub fn rms_norm_gate_up_swiglu_decode(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    gate_up: &Linear,
    intermediate: usize,
    one_row: OneRowOps,
) -> Result<Tensor> {
    fused_or_composed(x, norm_weight, eps, gate_up, intermediate, one_row.gate_up)
}

fn fused_or_composed(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    gate_up: &Linear,
    intermediate: usize,
    one_row: bool,
) -> Result<Tensor> {
    if gate_up.out_features() != 2 * intermediate {
        return Err(Error::Msg(format!(
            "gate/up projection has {} outputs, expected 2 * {intermediate}",
            gate_up.out_features()
        )));
    }
    if let Linear::Affine { w, bias: None } = gate_up
        && norm_weight.dtype() == x.dtype()
        && super::fusable(x)
        && super::fused_rows()
            .gate_up
            .wants(super::rows_of(x), one_row)
    {
        let fusion = Fusion::new()
            .rms_norm(norm_weight, eps)
            .activation(Activation::GatedSilu);
        if w.fused_kernel_available(x, &fusion) {
            let y = w.matmul_t_fused(x, &fusion)?;
            super::record(super::FusedOp::GateUp);
            return Ok(y);
        }
    }
    composed(x, norm_weight, eps, gate_up, intermediate)
}

/// The kit code that the fused kernel replaces: norm, projection, two slices, `silu_mul`.
pub(super) fn composed(
    x: &Tensor,
    norm_weight: &Tensor,
    eps: f32,
    gate_up: &Linear,
    intermediate: usize,
) -> Result<Tensor> {
    let post = rms_norm(x, norm_weight, eps)?;
    let gu = gate_up.forward(&post)?;
    let last = gu.rank() - 1;
    let gate = gu.narrow(last, 0, intermediate)?;
    let up = gu.narrow(last, intermediate, intermediate)?;
    silu_mul(&gate, &up)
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

    fn silu(v: f64) -> f64 {
        v / (1.0 + (-v).exp())
    }

    /// Rows with a value of 30000 and a norm weight of about 4 (see the test of `rms_norm_linear`):
    /// finite and as accurate as the composed code, from 1 row to 128 (the rows of the fused
    /// kernels of both generations).
    #[test]
    fn activations_beyond_the_range_of_f16_stay_finite_and_accurate() {
        for device in devices() {
            let (k, inter) = (256usize, 192usize);
            let weight = tensor(
                &noise(k, 3, 1.0).iter().map(|v| 4.0 + v).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            let lin = linear(2 * inter, k, 8, false, &device);
            for (rows, size, decode) in [1usize, 4, 8, 16, 18, 24, 48, 100, 128]
                .into_iter()
                .flat_map(|rows| [(rows, 20000.0_f32), (rows, 30000.0)])
                .flat_map(|(rows, size)| [(rows, size, false), (rows, size, true)])
            {
                let x = activations_with_outliers(rows, k, 30 + rows as u64, size, &device);
                let got = if decode {
                    rms_norm_gate_up_swiglu_decode(&x, &weight, 1e-6, &lin, inter, OneRowOps::ALL)
                } else {
                    rms_norm_gate_up_swiglu(&x, &weight, 1e-6, &lin, inter)
                }
                .unwrap();
                let want = composed(&x, &weight, 1e-6, &lin, inter).unwrap();
                let gu = linear_truth(&lin, &norm_truth(&x, &weight, 1e-6));
                let truth: Vec<f64> = gu
                    .chunks(2 * inter)
                    .flat_map(|row| {
                        (0..inter)
                            .map(|i| silu(row[i]) * row[inter + i])
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let (fused_max, _) = errors(&got, &truth);
                let (composed_max, _) = errors(&want, &truth);
                assert!(
                    fused_max.is_finite() && fused_max <= 2.0 * composed_max + floor(&truth),
                    "{device:?} rows={rows} outlier={size} decode={decode}: fused {fused_max} \
                     composed {composed_max}"
                );
            }
        }
    }

    /// The product of one row is fused by the decode variant only: the norm, the product and the
    /// gated activation are one dispatch instead of four (norm, product, `silu`, the product with
    /// `up`).
    #[test]
    fn only_the_decode_variant_fuses_the_product_of_one_row() {
        if let Some(device) = private_gpu() {
            let (k, inter) = (256usize, 192usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            let lin = linear(2 * inter, k, 8, false, &device);
            for (rows, plain, decode) in [(1usize, 4u64, 1u64), (2, 1, 1), (3, 1, 1), (8, 1, 1)] {
                let x = activations(rows, k, 30 + rows as u64, &device);
                let count = |f: &dyn Fn() -> Tensor| {
                    let _ = f(); // the pipelines of the kernels exist from here on
                    let before = encoders(&device);
                    let _ = f();
                    encoders(&device) - before
                };
                assert_eq!(
                    count(&|| rms_norm_gate_up_swiglu(&x, &weight, 1e-6, &lin, inter).unwrap()),
                    plain,
                    "rows={rows}: the plain op"
                );
                assert_eq!(
                    count(&|| {
                        rms_norm_gate_up_swiglu_decode(
                            &x,
                            &weight,
                            1e-6,
                            &lin,
                            inter,
                            OneRowOps::ALL,
                        )
                        .unwrap()
                    }),
                    decode,
                    "rows={rows}: the decode variant"
                );
            }
        }
    }

    /// On a GPU the fused kernel is what runs (see the same test of `rms_norm_linear`): one per
    /// call from 2 rows (`FusedRows`) up to the 24 rows that the kernels of every GPU cover, none
    /// for one row, on the CPU, for a dense projection or for a norm weight of another dtype.
    #[test]
    fn the_fused_kernel_runs_where_it_covers_the_product() {
        for device in devices() {
            let (k, inter) = (256usize, 192usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            let lin = linear(2 * inter, k, 8, false, &device);
            for rows in [1usize, 2, 3, 5, 8, 12, 18, 24] {
                let x = activations(rows, k, 30 + rows as u64, &device);
                let run = counted(&device, || {
                    rms_norm_gate_up_swiglu(&x, &weight, 1e-6, &lin, inter).unwrap()
                });
                let want = usize::from(device.is_metal() && fused_rows().gate_up.contains(rows));
                assert_eq!(
                    run.calls,
                    FusedCalls {
                        gate_up: want,
                        ..FusedCalls::default()
                    },
                    "{device:?} rows={rows}"
                );
            }
            let x = activations(8, k, 40, &device);
            let f32_weight = tensor(&noise(k, 4, 0.3), &[k], DType::F32, &device).unwrap();
            let run = counted(&device, || {
                rms_norm_gate_up_swiglu(&x, &weight, 1e-6, &dense(&lin, &device), inter).unwrap();
                rms_norm_gate_up_swiglu(&x, &f32_weight, 1e-6, &lin, inter).unwrap();
            });
            assert_eq!(run.calls, FusedCalls::default(), "{device:?}");
        }
    }

    #[test]
    fn matches_the_composed_code() {
        for device in devices() {
            let (k, inter) = (256usize, 192usize);
            let weight = tensor(
                &noise(k, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
                &[k],
                DType::F16,
                &device,
            )
            .unwrap();
            let lin = linear(2 * inter, k, 8, false, &device);
            let dense_lin = dense(&lin, &device);
            for (rows, decode) in [1usize, 2, 5, 8, 12, 18, 24, 25, 48]
                .into_iter()
                .flat_map(|rows| [(rows, false), (rows, true)])
            {
                let op = |x: &Tensor, lin: &Linear| {
                    if decode {
                        rms_norm_gate_up_swiglu_decode(x, &weight, 1e-6, lin, inter, OneRowOps::ALL)
                    } else {
                        rms_norm_gate_up_swiglu(x, &weight, 1e-6, lin, inter)
                    }
                    .unwrap()
                };
                let x = activations(rows, k, 30 + rows as u64, &device);
                let got = op(&x, &lin);
                let want = composed(&x, &weight, 1e-6, &lin, inter).unwrap();
                assert_eq!(
                    (got.dims(), got.dtype()),
                    (&[1, rows, inter][..], DType::F16)
                );
                if device.is_cpu() {
                    assert_eq!(
                        to_f32(&got).unwrap(),
                        to_f32(&want).unwrap(),
                        "cpu rows={rows}"
                    );
                }
                let gu = linear_truth(&lin, &norm_truth(&x, &weight, 1e-6));
                let truth: Vec<f64> = gu
                    .chunks(2 * inter)
                    .flat_map(|row| {
                        (0..inter)
                            .map(|i| silu(row[i]) * row[inter + i])
                            .collect::<Vec<_>>()
                    })
                    .collect();
                let (fused_max, _) = errors(&got, &truth);
                let (composed_max, _) = errors(&want, &truth);
                assert!(
                    fused_max <= 1.3 * composed_max + floor(&truth),
                    "{device:?} rows={rows} decode={decode}: fused {fused_max} composed \
                     {composed_max}"
                );
                let a = op(&x, &dense_lin);
                let b = composed(&x, &weight, 1e-6, &dense_lin, inter).unwrap();
                assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
            }
            // the projection must have 2 * intermediate outputs
            let x = activations(2, k, 40, &device);
            assert!(rms_norm_gate_up_swiglu(&x, &weight, 1e-6, &lin, inter + 1).is_err());
        }
    }
}
