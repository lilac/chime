//! 2-D convolution in the layout the MLX packs use (the audio tower front end of the voice
//! engine): activations `NHWC`, weights `[out_channels, kh, kw, in_channels]`, stored in F16.
//!
//! The Chime audio tower has three stride-2, pad-1, 3x3 stages
//! (`[chunks, 128, 100, 1] -> [.., 64, 50, 480] -> [.., 32, 25, 480] -> [.., 16, 13, 480]`).
//! candle computes convolutions in `NCHW`, so [`Conv2dNhwc`] converts the weight **once** at
//! construction and the activations around the call; candle's Metal convolution is composed
//! (im2col + matmul) and about 3.4x slower than MLX's, which makes it a WS-O target, hence the
//! single entry point.

use crate::device::{Device, Result, Tensor, not_implemented};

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
        let _ = (weight, bias, stride, pad);
        not_implemented("conv::Conv2dNhwc::new")
    }

    /// Applies the convolution (and the bias) to `x[N, H, W, in]`, returning
    /// `[N, H', W', out]` in the dtype of `x`.
    ///
    /// # Errors
    ///
    /// Fails when `x` is not 4-D with `in` channels, or on a dtype or device mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let _ = (x, &self.weight, &self.bias, self.stride, self.pad);
        not_implemented("conv::Conv2dNhwc::forward")
    }

    /// Moves the convolution to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let _ = device;
        not_implemented("conv::Conv2dNhwc::to_device")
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
