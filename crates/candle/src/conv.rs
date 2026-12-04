//! 2-D convolution in the layout the MLX packs use (the audio tower front end of the voice
//! engine): activations `NHWC`, weights `[out_channels, kh, kw, in_channels]`, stored in F16.
//!
//! The Chime audio tower has three stride-2, pad-1, 3x3 stages
//! (`[chunks, 128, 100, 1] -> [.., 64, 50, 480] -> [.., 32, 25, 480] -> [.., 16, 13, 480]`).
//! candle computes convolutions in `NCHW`, so [`Conv2dNhwc`] converts the weight **once** at
//! construction and the activations around the call; candle's Metal convolution is composed
//! (im2col + matmul) and about 3.4x slower than MLX's, which makes it a WS-O target, hence the
//! single entry point.
//!
//! The activation of that tower, [`gelu`], lives here too: it is the exact (erf) GELU of
//! `mlx_rs::nn::gelu`, not candle's tanh approximation.

use crate::device::{DType, Device, Error, Result, Tensor, is_empty};

/// A prepared 2-D convolution with an optional bias (`mlx_rs::ops::conv2d` + bias add).
#[derive(Debug, Clone)]
pub struct Conv2dNhwc {
    /// `[out_channels, in_channels, kh, kw]` (candle's layout), converted from the MLX layout.
    weight: Tensor,
    bias: Option<Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
}

impl Conv2dNhwc {
    /// Prepares a convolution from the MLX weight `[out, kh, kw, in]` and an optional bias
    /// `[out]`, with `stride` and symmetric `pad` as `(height, width)`.
    ///
    /// # Errors
    ///
    /// Fails when the weight is not 4-D or has no element, the bias is not `[out]`, the strides
    /// or paddings differ between the axes, the stride is zero, the padding is wider than the
    /// kernel (every extra row would be a window over zeros only, and a hostile width would make
    /// the output as large as the padding), or on a device error.
    pub fn new(
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Result<Self> {
        let (c_out, _, kh, kw) = weight.dims4()?;
        if is_empty(weight) {
            return Err(Error::Msg(format!(
                "conv2d: the weight {:?} has no element",
                weight.shape()
            )));
        }
        if stride.0 != stride.1 || pad.0 != pad.1 || stride.0 == 0 {
            // candle takes one stride and one padding for both spatial axes.
            return Err(Error::Msg(format!(
                "conv2d: only equal strides and paddings are supported, got stride {stride:?} pad \
                 {pad:?}"
            )));
        }
        if pad.0 > kh.max(kw) {
            return Err(Error::Msg(format!(
                "conv2d: the padding {} is wider than the {kh}x{kw} kernel",
                pad.0
            )));
        }
        if let Some(b) = bias
            && b.dims() != [c_out]
        {
            return Err(Error::Msg(format!(
                "conv2d: bias {:?} for {c_out} output channels",
                b.shape()
            )));
        }
        // The CPU convolves in F32 (candle's CPU matmul has no half kernel): convert once.
        let promote = |t: &Tensor| -> Result<Tensor> {
            if t.device().is_cpu() && matches!(t.dtype(), DType::F16 | DType::BF16) {
                t.to_dtype(DType::F32)
            } else {
                Ok(t.clone())
            }
        };
        Ok(Self {
            weight: promote(&weight.permute((0, 3, 1, 2))?.contiguous()?)?,
            bias: bias.map(promote).transpose()?,
            stride,
            pad,
        })
    }

    /// Applies the convolution (and the bias) to `x[N, H, W, in]`, returning
    /// `[N, H', W', out]` in the dtype of `x` (an empty batch, `N == 0`, gives the empty result).
    ///
    /// # Errors
    ///
    /// Fails when `x` is not 4-D with `in` channels, when a spatial dimension is empty or smaller
    /// than the kernel (also for a non-empty `x`: candle's own arithmetic underflows there), or on
    /// a dtype or device mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, height, width, c_in) = x.dims4()?;
        let (c_out, w_in, kh, kw) = self.weight.dims4()?;
        if c_in != w_in {
            return Err(Error::Msg(format!(
                "conv2d: input {:?} has {c_in} channels, the weight takes {w_in}",
                x.shape()
            )));
        }
        // The output extent of one axis. candle computes it with plain arithmetic that underflows
        // (a panic, or a wrapped size in a release build) when the kernel does not fit.
        let extent = |len: usize, kernel: usize| -> Option<usize> {
            if len == 0 {
                return None;
            }
            len.checked_add(self.pad.0.checked_mul(2)?)?
                .checked_sub(kernel)
                .map(|span| span / self.stride.0 + 1)
        };
        let (Some(ho), Some(wo)) = (extent(height, kh), extent(width, kw)) else {
            return Err(Error::Msg(format!(
                "conv2d: input {:?} has an empty spatial dimension or one smaller than the \
                 {kh}x{kw} kernel",
                x.shape()
            )));
        };
        if is_empty(x) {
            // A zero-length convolution panics on Metal: size the empty result by hand.
            return if batch == 0 {
                Tensor::zeros((0, ho, wo, c_out), x.dtype(), x.device())
            } else {
                Err(Error::Msg(format!(
                    "conv2d: input {:?} has no element",
                    x.shape()
                )))
            };
        }
        let compute = self.weight.dtype();
        let to_compute = |t: &Tensor| -> Result<Tensor> {
            if t.dtype() == compute {
                Ok(t.clone())
            } else {
                t.to_dtype(compute)
            }
        };
        let nchw = to_compute(x)?.permute((0, 3, 1, 2))?.contiguous()?;
        let mut y = nchw.conv2d(&self.weight, self.pad.0, self.stride.0, 1, 1)?;
        if let Some(b) = &self.bias {
            y = y.broadcast_add(&b.reshape((1, c_out, 1, 1))?)?;
        }
        let y = y.permute((0, 2, 3, 1))?.contiguous()?;
        if y.dtype() == x.dtype() {
            Ok(y)
        } else {
            y.to_dtype(x.dtype())
        }
    }

    /// Moves the convolution to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            weight: self.weight.to_device(device)?,
            bias: self
                .bias
                .as_ref()
                .map(|b| b.to_device(device))
                .transpose()?,
            stride: self.stride,
            pad: self.pad,
        })
    }
}

/// One-shot convolution (`mlx_rs::ops::conv2d` with `[N, H, W, C]` activations): prepares the
/// weight and applies it. Inside a model prepare a [`Conv2dNhwc`] once instead.
///
/// # Errors
///
/// As [`Conv2dNhwc::new`] and [`Conv2dNhwc::forward`].
pub fn conv2d_nhwc(
    x: &Tensor,
    weight: &Tensor,
    bias: Option<&Tensor>,
    stride: (usize, usize),
    pad: (usize, usize),
) -> Result<Tensor> {
    Conv2dNhwc::new(weight, bias, stride, pad)?.forward(x)
}

/// The exact (erf) GELU, `x * (1 + erf(x / sqrt(2))) / 2`: the activation after every stage and in
/// every feed-forward of the audio tower, the analogue of `mlx_rs::nn::gelu`.
///
/// Engines call this function and never `Tensor::gelu`: candle's `gelu` is the *tanh
/// approximation*, which differs from the exact form by up to 4.7e-4 (measured on `[-4, 4]`,
/// F32), while this function is within 5e-7 of the exact value on the CPU and on Metal.
///
/// # Errors
///
/// Fails on a non-float dtype or a device error.
pub fn gelu(x: &Tensor) -> Result<Tensor> {
    x.gelu_erf()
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
    clippy::too_many_arguments,
    clippy::needless_range_loop,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
mod tests {
    use super::*;
    use crate::device::testing::{devices, diff, noise, tensor, to_f32};

    /// Direct f64 convolution of `x[n][h][w][ci]` with `w[co][kh][kw][ci]`.
    fn reference(
        x: &[f32],
        (n, h, w, ci): (usize, usize, usize, usize),
        wt: &[f32],
        (co, k): (usize, usize),
        bias: Option<&[f32]>,
        stride: usize,
        pad: usize,
    ) -> (Vec<f32>, usize, usize) {
        let ho = (h + 2 * pad - k) / stride + 1;
        let wo = (w + 2 * pad - k) / stride + 1;
        let mut out = vec![0f32; n * ho * wo * co];
        for b in 0..n {
            for oy in 0..ho {
                for ox in 0..wo {
                    for o in 0..co {
                        let mut acc = bias.map_or(0.0, |b| f64::from(b[o]));
                        for ky in 0..k {
                            for kx in 0..k {
                                let (iy, ix) = (
                                    (oy * stride + ky) as isize - pad as isize,
                                    (ox * stride + kx) as isize - pad as isize,
                                );
                                if iy < 0 || ix < 0 || iy >= h as isize || ix >= w as isize {
                                    continue;
                                }
                                for c in 0..ci {
                                    acc += f64::from(
                                        x[((b * h + iy as usize) * w + ix as usize) * ci + c],
                                    ) * f64::from(wt[((o * k + ky) * k + kx) * ci + c]);
                                }
                            }
                        }
                        out[((b * ho + oy) * wo + ox) * co + o] = acc as f32;
                    }
                }
            }
        }
        (out, ho, wo)
    }

    #[test]
    fn convolution_matches_the_direct_reference_on_every_device() {
        for device in devices() {
            for (n, h, w, ci, co, stride, pad, with_bias) in [
                (2usize, 8usize, 7usize, 3usize, 5usize, 2usize, 1usize, true),
                (1, 16, 12, 1, 4, 2, 1, false),
                (3, 9, 9, 6, 6, 1, 1, true),
                (1, 5, 5, 2, 3, 1, 0, true),
            ] {
                let x = tensor(
                    &noise(n * h * w * ci, 1, 1.0),
                    &[n, h, w, ci],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let wt = tensor(
                    &noise(co * 9 * ci, 2, 0.5),
                    &[co, 3, 3, ci],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let b = tensor(&noise(co, 3, 0.5), &[co], DType::F16, &device).unwrap();
                let bias = with_bias.then_some(&b);
                let y = conv2d_nhwc(&x, &wt, bias, (stride, stride), (pad, pad)).unwrap();
                let (want, ho, wo) = reference(
                    &to_f32(&x).unwrap(),
                    (n, h, w, ci),
                    &to_f32(&wt).unwrap(),
                    (co, 3),
                    bias.map(|b| to_f32(b).unwrap()).as_deref(),
                    stride,
                    pad,
                );
                assert_eq!((y.dims(), y.dtype()), (&[n, ho, wo, co][..], DType::F16));
                let (max, _) = diff(&to_f32(&y).unwrap(), &want);
                assert!(
                    max < 0.03,
                    "{n}x{h}x{w}x{ci} -> {co} stride {stride} pad {pad} on {}: {max}",
                    crate::device::name(&device)
                );
            }
        }
    }

    /// `erf` by its Maclaurin series: exact to f64 rounding for `|z| < 3`.
    fn erf(z: f64) -> f64 {
        let (mut term, mut sum) = (z, z);
        for n in 1..80u32 {
            term *= -z * z / f64::from(n);
            sum += term / f64::from(2 * n + 1);
        }
        sum * 2.0 / std::f64::consts::PI.sqrt()
    }

    fn exact_gelu(x: f32) -> f32 {
        let x = f64::from(x);
        (x * 0.5 * (1.0 + erf(x / std::f64::consts::SQRT_2))) as f32
    }

    #[test]
    fn gelu_is_the_exact_erf_form_and_not_the_tanh_approximation() {
        // |x| <= 4 keeps |x / sqrt(2)| < 3, where the reference series is exact.
        let xs: Vec<f32> = (-80..=80).map(|i| i as f32 * 0.05).collect();
        for device in devices() {
            let name = crate::device::name(&device);
            let x = tensor(&xs, &[xs.len()], DType::F32, &device).unwrap();
            let y = gelu(&x).unwrap();
            assert_eq!((y.dims(), y.dtype()), (&[xs.len()][..], DType::F32));
            let want: Vec<f32> = xs.iter().map(|&v| exact_gelu(v)).collect();
            let (max, _) = diff(&to_f32(&y).unwrap(), &want);
            let (approx, _) = diff(&to_f32(&x.gelu().unwrap()).unwrap(), &want);
            println!(
                "gelu on {name}: exact form within {max:.2e}, tanh approximation off by \
                 {approx:.2e}"
            );
            assert!(max < 1e-5, "gelu on {name}: {max}");
            assert!(
                approx > 1e-4,
                "candle's gelu is expected to be the tanh approximation, off by {approx} on {name}"
            );
            // F16 in, F16 out: compare with the exact function of the F16-rounded inputs.
            let xh = tensor(&xs, &[xs.len()], DType::F16, &device).unwrap();
            let yh = gelu(&xh).unwrap();
            assert_eq!(yh.dtype(), DType::F16);
            let want_h: Vec<f32> = to_f32(&xh)
                .unwrap()
                .iter()
                .map(|&v| exact_gelu(v))
                .collect();
            let (max_h, _) = diff(&to_f32(&yh).unwrap(), &want_h);
            assert!(max_h < 4e-3, "f16 gelu on {name}: {max_h}");
        }
    }

    #[test]
    fn the_audio_front_end_shapes_follow_the_documented_stages() {
        for device in devices() {
            let mut x = tensor(
                &noise(128 * 100, 1, 1.0),
                &[1, 128, 100, 1],
                DType::F16,
                &device,
            )
            .unwrap();
            let mut c_in = 1;
            let mut shapes = Vec::new();
            for stage in 0..3 {
                let wt = tensor(
                    &noise(16 * 9 * c_in, 10 + stage, 0.3),
                    &[16, 3, 3, c_in],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let conv = Conv2dNhwc::new(&wt, None, (2, 2), (1, 1)).unwrap();
                x = conv.forward(&x).unwrap();
                shapes.push(x.dims().to_vec());
                c_in = 16;
            }
            assert_eq!(
                shapes,
                vec![
                    vec![1, 64, 50, 16],
                    vec![1, 32, 25, 16],
                    vec![1, 16, 13, 16]
                ]
            );
        }
    }

    /// An empty batch convolves to an empty result (a zero-length convolution panics on Metal and
    /// poisons the device for the process); an empty or too small spatial dimension is an error.
    #[test]
    fn a_convolution_of_an_empty_batch_is_empty() {
        for device in devices() {
            let w = tensor(
                &noise(3 * 3 * 3 * 2, 1, 0.5),
                &[3, 3, 3, 2],
                DType::F16,
                &device,
            )
            .unwrap();
            let b = tensor(&noise(3, 2, 0.5), &[3], DType::F16, &device).unwrap();
            for dtype in [DType::F16, DType::F32] {
                let none = tensor(&[], &[0, 8, 8, 2], dtype, &device).unwrap();
                let y = conv2d_nhwc(&none, &w, Some(&b), (2, 2), (1, 1)).unwrap();
                assert_eq!((y.dims(), y.dtype()), (&[0, 4, 4, 3][..], dtype));
                let conv = Conv2dNhwc::new(&w, None, (1, 1), (0, 0)).unwrap();
                assert_eq!(conv.forward(&none).unwrap().dims(), &[0, 6, 6, 3]);
                assert_eq!(gelu(&none).unwrap().dims(), &[0, 8, 8, 2]);
                // an empty spatial dimension, a kernel larger than the input, a wrong channel count
                let flat = tensor(&[], &[1, 0, 8, 2], dtype, &device).unwrap();
                assert!(conv2d_nhwc(&flat, &w, None, (2, 2), (1, 1)).is_err());
                let tiny = tensor(&[], &[0, 1, 1, 2], dtype, &device).unwrap();
                assert!(conv2d_nhwc(&tiny, &w, None, (1, 1), (0, 0)).is_err());
                let wide = tensor(&[], &[0, 8, 8, 5], dtype, &device).unwrap();
                assert!(conv2d_nhwc(&wide, &w, None, (2, 2), (1, 1)).is_err());
            }
            // the device still computes
            let x = tensor(
                &noise(8 * 8 * 2, 3, 1.0),
                &[1, 8, 8, 2],
                DType::F16,
                &device,
            )
            .unwrap();
            assert_eq!(
                conv2d_nhwc(&x, &w, Some(&b), (2, 2), (1, 1))
                    .unwrap()
                    .dims(),
                &[1, 4, 4, 3]
            );
        }
    }

    #[test]
    fn invalid_convolutions_are_rejected_and_convolutions_move() {
        let device = Device::Cpu;
        let wt = tensor(
            &noise(4 * 9 * 3, 1, 0.3),
            &[4, 3, 3, 3],
            DType::F16,
            &device,
        )
        .unwrap();
        assert!(
            Conv2dNhwc::new(&wt, None, (2, 1), (1, 1)).is_err(),
            "anisotropic stride"
        );
        assert!(
            Conv2dNhwc::new(&wt, None, (1, 1), (1, 0)).is_err(),
            "anisotropic padding"
        );
        let bad_bias = tensor(&noise(5, 2, 1.0), &[5], DType::F16, &device).unwrap();
        assert!(Conv2dNhwc::new(&wt, Some(&bad_bias), (1, 1), (1, 1)).is_err());
        let conv = Conv2dNhwc::new(&wt, None, (1, 1), (1, 1)).unwrap();
        let x = tensor(
            &noise(6 * 6 * 2, 3, 1.0),
            &[1, 6, 6, 2],
            DType::F16,
            &device,
        )
        .unwrap();
        assert!(conv.forward(&x).is_err(), "2 channels for a weight of 3");
        let devs = devices();
        if let Some(gpu) = devs.get(1) {
            let x3 = tensor(
                &noise(6 * 6 * 3, 4, 1.0),
                &[1, 6, 6, 3],
                DType::F16,
                &device,
            )
            .unwrap();
            let moved = conv.to_device(gpu).unwrap();
            let a = to_f32(&conv.forward(&x3).unwrap()).unwrap();
            let b = to_f32(&moved.forward(&x3.to_device(gpu).unwrap()).unwrap()).unwrap();
            let (max, _) = diff(&a, &b);
            assert!(max < 0.03, "{max}");
        }
    }
}
