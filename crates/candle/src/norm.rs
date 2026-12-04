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

use crate::device::{Result, Tensor, not_implemented};

/// `x * rsqrt(mean(x^2) + eps) * weight` over the last dimension (`weight` has that size).
///
/// `x` of any rank; a non-contiguous `x` is made contiguous first. The product with the F16 weight
/// is rounded like MLX's `fast::rms_norm` (normalize, round to the activation dtype, then scale).
///
/// # Errors
///
/// Fails when `weight` is not `[x.dim(last)]`, or on a dtype or device mismatch.
pub fn rms_norm(x: &Tensor, weight: &Tensor, eps: f32) -> Result<Tensor> {
    let _ = (x, weight, eps);
    not_implemented("norm::rms_norm")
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
    let _ = (x, weight, bias, eps);
    not_implemented("norm::layer_norm")
}

/// Residual add followed by RMS norm: returns `(sum, normed)` with `sum = residual + delta` (the
/// new residual stream) and `normed = rms_norm(sum, weight, eps)`. The `post_attention_layernorm`
/// of a block takes `(h, attn_out)`; WS-O can fuse the pair into one kernel.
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
    let _ = (residual, delta, weight, eps);
    not_implemented("norm::add_rms_norm")
}
