//! `gelu(Linear::forward(x))`: a projection and the exact (erf) GELU that follows it (the first
//! layer of a feed-forward block with a GELU, as in the audio tower).

use candle_nn::affine::{Activation, Fusion};

use crate::{
    conv::gelu,
    device::{Result, Tensor},
    quant::Linear,
};

/// `gelu(linear.forward(x))` with the bias and the exact (erf) GELU done inside the product kernel
/// when the projection is an affine-quantized one on Metal that the kernel covers (K a multiple of
/// 128 and up to 48 rows, or on a GPU with neural accelerators K a multiple of 64 and any number of
/// rows) and the composed code (`conv::gelu` of the output of the projection) otherwise.
///
/// # Errors
///
/// Fails on a shape, dtype or device mismatch.
pub fn linear_gelu(x: &Tensor, linear: &Linear) -> Result<Tensor> {
    if let Linear::Affine { w, bias } = linear
        && super::fusable(x)
        && super::fused_rows().gelu.contains(super::rows_of(x))
    {
        let fusion = Fusion::new().activation(Activation::GeluErf);
        let fusion = match bias {
            Some(b) if b.dtype() == x.dtype() => Some(fusion.bias(b)),
            Some(_) => None,
            None => Some(fusion),
        };
        if let Some(fusion) = fusion
            && w.fused_kernel_available(x, &fusion)
        {
            let y = w.matmul_t_fused(x, &fusion)?;
            super::record(super::FusedOp::Gelu);
            return Ok(y);
        }
    }
    composed(x, linear)
}

/// The kit code that the fused kernel replaces.
pub(super) fn composed(x: &Tensor, linear: &Linear) -> Result<Tensor> {
    gelu(&linear.forward(x)?)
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
            FusedCalls, fused_rows,
            testing::{activations, counted, dense, errors, floor, linear, linear_truth},
        },
    };

    /// The exact GELU `x (1 + erf(x / sqrt(2))) / 2` in f64 (the series of erf: the arguments are
    /// small).
    fn gelu_truth(x: f64) -> f64 {
        let z = x / std::f64::consts::SQRT_2;
        let (mut sum, mut term) = (z, z);
        for n in 1..60 {
            term *= -z * z / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        0.5 * x * (1.0 + 2.0 / std::f64::consts::PI.sqrt() * sum)
    }

    /// On a GPU the fused kernel is what runs: one per call from 4 rows (`FusedRows`) up to the 48
    /// rows that the kernels of every GPU cover (K = 384, a multiple of 128), none below, on the
    /// CPU or for a dense projection (see the same test of `rms_norm_linear`).
    #[test]
    fn the_fused_kernel_runs_where_it_covers_the_product() {
        for device in devices() {
            let (k, n) = (384usize, 256usize);
            for bias in [false, true] {
                let lin = linear(n, k, 13, bias, &device);
                for rows in [1usize, 2, 3, 4, 5, 8, 12, 24, 48] {
                    let x = activations(rows, k, 80 + rows as u64, &device);
                    let run = counted(&device, || linear_gelu(&x, &lin).unwrap());
                    let want = usize::from(device.is_metal() && fused_rows().gelu.contains(rows));
                    assert_eq!(
                        run.calls,
                        FusedCalls {
                            gelu: want,
                            ..FusedCalls::default()
                        },
                        "{device:?} bias={bias} rows={rows}"
                    );
                }
            }
            let lin = linear(n, k, 13, false, &device);
            let x = activations(8, k, 90, &device);
            let run = counted(&device, || linear_gelu(&x, &dense(&lin, &device)).unwrap());
            assert_eq!(run.calls, FusedCalls::default(), "{device:?} dense");
        }
    }

    #[test]
    fn matches_the_composed_code() {
        for device in devices() {
            // 320 is a multiple of 64 but not of 128: only the tile kernel of the accelerators
            // covers it, from 32 rows.
            for (k, n) in [(384usize, 256usize), (320, 192)] {
                for bias in [false, true] {
                    let lin = linear(n, k, 13, bias, &device);
                    let dense_lin = dense(&lin, &device);
                    for rows in [1usize, 2, 5, 8, 12, 18, 24, 48, 49, 100, 300] {
                        let x = activations(rows, k, 80 + rows as u64, &device);
                        let got = linear_gelu(&x, &lin).unwrap();
                        let want = composed(&x, &lin).unwrap();
                        assert_eq!((got.dims(), got.dtype()), (&[1, rows, n][..], DType::F16));
                        if device.is_cpu() {
                            assert_eq!(
                                to_f32(&got).unwrap(),
                                to_f32(&want).unwrap(),
                                "cpu rows={rows}"
                            );
                        }
                        let xs: Vec<f64> =
                            to_f32(&x).unwrap().iter().map(|&v| f64::from(v)).collect();
                        let truth: Vec<f64> = linear_truth(&lin, &xs)
                            .into_iter()
                            .map(gelu_truth)
                            .collect();
                        let (fused_max, _) = errors(&got, &truth);
                        let (composed_max, _) = errors(&want, &truth);
                        assert!(
                            fused_max <= 1.3 * composed_max + floor(&truth),
                            "{device:?} k={k} bias={bias} rows={rows}: fused {fused_max} composed \
                             {composed_max}"
                        );
                        let a = linear_gelu(&x, &dense_lin).unwrap();
                        let b = composed(&x, &dense_lin).unwrap();
                        assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
                    }
                }
            }
        }
    }
}
