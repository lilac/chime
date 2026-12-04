//! 2-D convolution in the layout the MLX packs use (the audio tower front end of the voice
//! engine): activations `NHWC`, weights `[out_channels, kh, kw, in_channels]`, stored in F16.
//!
//! The Chime audio tower has three stride-2, pad-1, 3x3 stages
//! (`[chunks, 128, 100, 1] -> [.., 64, 50, 480] -> [.., 32, 25, 480] -> [.., 16, 13, 480]`).
//! candle computes convolutions in `NCHW`, so [`Conv2dNhwc`] converts the weight **once** at
//! construction and the activations around the call; candle's Metal convolution is composed
//! (im2col + matmul) and about 3.4x slower than MLX's, which makes it a WS-O target, hence the
//! single entry point.

use crate::device::{DType, Device, Error, Result, Tensor};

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
    /// Fails when the weight is not 4-D, the bias is not `[out]`, or on a device error.
    pub fn new(
        weight: &Tensor,
        bias: Option<&Tensor>,
        stride: (usize, usize),
        pad: (usize, usize),
    ) -> Result<Self> {
        let (c_out, _, _, _) = weight.dims4()?;
        if stride.0 != stride.1 || pad.0 != pad.1 || stride.0 == 0 {
            // candle takes one stride and one padding for both spatial axes.
            return Err(Error::Msg(format!(
                "conv2d: only equal strides and paddings are supported, got stride {stride:?} pad \
                 {pad:?}"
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
    /// `[N, H', W', out]` in the dtype of `x`.
    ///
    /// # Errors
    ///
    /// Fails when `x` is not 4-D with `in` channels, or on a dtype or device mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let (_, _, _, c_in) = x.dims4()?;
        let (c_out, w_in, _, _) = self.weight.dims4()?;
        if c_in != w_in {
            return Err(Error::Msg(format!(
                "conv2d: input {:?} has {c_in} channels, the weight takes {w_in}",
                x.shape()
            )));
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
