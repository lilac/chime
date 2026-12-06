//! Candle audio tower, the `AuT` encoder of `Qwen3-ASR` (ownership: WS-V1).
//!
//! The candle twin of `MlxAsrDevice::{encode_audio, encode_audio_cached_impl,
//! run_audio_encoder_block}` (`model.rs`): it turns the log-mel `[128, T]` of an utterance into
//! the audio features `[S, d_text]` that the decoder prompt splices between its two token runs.
//! The structure is specified in `golden/voice/ARCHITECTURE.md` section 4 and pinned by the dumps
//! `golden/voice/real_engine/{unit_cases,asr_*}`.
//!
//! # Pipeline
//!
//! 1. **Chunks.** The mel is cut into 100-frame chunks (1 s); the last short chunk is zero-padded
//!    to 100 frames when there is more than one chunk. The chunks are stacked into the `NHWC` batch
//!    `[n, 128, 100, 1]` (height = mel bins) and rounded to `f16`.
//! 2. **Three stride-2 convolutions**, `3x3`, padding 1, 480 channels, each followed by a bias and
//!    the exact (erf) GELU: `[n, 128, 100, 1] -> [n, 64, 50, 480] -> [n, 32, 25, 480] -> [n, 16,
//!    13, 480]`. They run as `StridedConv` (an `NHWC` gather for the first stage, nine shifted
//!    windows of parity planes for the others, one matrix product each), not through the kit's
//!    `conv2d_nhwc`, which is the reference of the tests and 5 times slower on Metal.
//! 3. **`conv_out`**, a bias-free quantized projection of the channel-major flatten `[n, 13, 480 *
//!    16]` (index `c * 16 + f`) to `[n, 13, d_model]`, plus the sinusoidal position table `[..13]`,
//!    which restarts at 0 in every chunk.
//! 4. **Valid frames.** Chunk `j` keeps `feat_out_len(len_j)` of its 13 rows (the padded tail of a
//!    short last chunk is dropped) and the chunks are concatenated into `hidden [S, d_model]`; this
//!    is `audio.hidden_in` of the goldens.
//! 5. **Windowed encoder.** Windows of `win_cnn = max(valid) * 8` rows (104, 8 seconds) attend only
//!    inside themselves (block-diagonal attention): one window `[1, S, d]` without a mask when `S
//!    <= win_cnn`, otherwise `[ceil(S / win_cnn), win_cnn, d]` with the rows of the last window
//!    zero-padded and an additive `-1e4` key mask `[n_win, 1, 1, win_cnn]` over the padding. Each
//!    layer is pre-norm: `h += out(sdpa(q, k, v))`, `h += fc2(gelu(fc1(ln(h))))`, with `LayerNorm`
//!    (eps 1e-5), `q`, `k`, `v` projections with bias (the reference engine runs them as three
//!    products; here one product over the packed rows of the three when no adapter touches them,
//!    the same arithmetic), 14 or 16 heads of 64, no `RoPE`, no causal mask, and an exact GELU.
//! 6. **Projector.** `ln_post`, dense `proj1` + GELU, dense `proj2`: the `[S, d_text]` features.
//!
//! # Numerics and devices
//!
//! The reference engine computes in `f16` end to end (accumulation in `f32` inside the kernels,
//! one rounding per op). On a GPU this tower does the same: every activation is `f16`. The CPU
//! has no half-precision matmul (the kit promotes its dense weights, convolutions and attention
//! to `f32`), so on the CPU the activations are `f32`; the mel is still rounded to `f16` first
//! (the input rounding is part of the reference), and positions, biases and norms are the
//! `f16` parameters of the pack widened exactly. The features are returned in the activation
//! dtype (`f16` on a GPU, `f32` on the CPU).
//!
//! A projection is the quantized (or, for the projector, dense) matmul, then the `LoRA` overlays,
//! then the bias, in this order, like the MLX engine (`Linear::forward_with_bias_and_loras`): the
//! kit's `Linear` is loaded without its bias and the bias is added after the overlays.
//!
//! # For WS-V2: wiring
//!
//! * `AudioTower::load(raw, overlays, cfg)` consumes the `audio_tower.*` tensors of the one
//!   `RawTensors` map that V2 loads from `model.safetensors` (the decoder takes its own keys from
//!   the same map) and the audio overlays of `audio_lora::load_audio_overlays`:
//!
//!   ```text
//!   let device = chime_candle::device::default_device();
//!   let mut raw = load_raw_tensors(&dir.join("model.safetensors"), &device)?;
//!   let dtype = activation_dtype(&device);
//!   let mut audio = audio_lora::load_audio_overlays(dir, dtype, &device)?;
//!   let tower = AudioTower::load(&mut raw, &mut audio.overlays, &cfg)?;
//!   // the rest of `raw` is the decoder's; AsrLoadInfo::lora_names is audio.names merged with
//!   // the decoder's, in adapter order, without duplicates
//!   ```
//!
//! * `CandleAsrDevice::Mel` is the `f32` tensor `[128, T]` (`mel_tensor` turns a
//!   `crate::host_mel::HostMel` into it), `AudioFeats` the `[S, d_text]` tensor of
//!   [`AudioTower::encode`].
//! * `encode_audio_cached` is [`AudioTower::encode_cached`] over an [`AudioWindowCache`]: V2's
//!   `CandleAudioCache` holds one and implements `AudioCache::reset` with
//!   [`AudioWindowCache::reset`]. The loudness rule is the 0.05 log10 one of the reference device
//!   (`LOUDNESS_THRESHOLD`; the `0.25` of an old doc comment is stale), `cached_mel_max` is
//!   refreshed only when windows are cached or extended, never on a hit, and the cancelled-preview
//!   behavior stays V2's (the cache is only touched inside this call).
//! * Everything here runs eagerly on the command queue of the device and never synchronizes: the
//!   caller's readback is the only wait.
//! * Warm the tower up when the model is loaded. Candle builds its Metal kernel libraries from
//!   source at the first use of a kernel, so the first `encode` of a process is slow and the first
//!   multi-window one slower still: measured in fresh release processes on an M5 Max, a first 1 s
//!   encode took 15 to 20 ms with a warm system shader cache, but 191 ms once and 1.9 s once (0.6B
//!   pack), and the first 15 s encode added 11 to 45 ms. The steady state is 4 to 6 ms for 1 s and
//!   18 to 28 ms for 15 s (0.6B to Pro with the adapter). One short and one 15 s dummy `encode` at
//!   load time takes this off the first dictation.

// Remove when `CandleAsrDevice` (WS-V2) mounts the audio tower: until then only the tests use it.
#![allow(dead_code)]

use std::{
    collections::HashMap,
    fmt::Display,
    sync::{Mutex, PoisonError},
};

use chime_candle::{
    attn::{Mask, sdpa},
    conv::gelu,
    device::{DType, Device, Result as DeviceResult, Tensor},
    loader::RawTensors,
    lora::{LoraOverlay, apply_loras},
    norm::layer_norm,
    ops::{linear_gelu, linear_residual},
    profile,
    quant::{Linear, QuantSpec},
};

use super::audio_lora::OverlayMap;
use crate::{
    VoiceError,
    host_mel::HostMel,
    model_config::{AudioTowerConfig, VoiceModelConfig},
    spec_decode::feat_out_len,
};

/// `LayerNorm` epsilon of every norm of the tower (`fast::layer_norm(.., 1e-5)`).
const LAYER_NORM_EPS: f32 = 1e-5;
/// Additive key-mask value of the zero-padded rows of the last window (`f16`-exact).
const MASK_VALUE: f32 = -1e4;
/// The utterance peak loudness (`log10` of the largest mel energy) may move by this much before
/// the cached windows are dropped: `|mel_max - cached_mel_max| > 0.05`.
pub(super) const LOUDNESS_THRESHOLD: f32 = 0.05;
/// Number of stride-2 convolution stages.
const CONV_STAGES: usize = 3;

/// A device failure as the voice engine reports it.
pub(super) fn backend_err(context: &str, e: impl Display) -> VoiceError {
    VoiceError::Backend {
        backend: "candle",
        message: format!("{context}: {e}"),
    }
}

/// The activation dtype of a device: `f16` on a GPU (as the reference engine), `f32` on the CPU
/// (whose matmul has no half-precision kernel).
pub(super) fn activation_dtype(device: &Device) -> DType {
    if device.is_cpu() {
        DType::F32
    } else {
        DType::F16
    }
}

/// `y + other` where `other` broadcasts to the shape of `y` (a bias row, the position table).
///
/// On a GPU candle's `broadcast_add` runs the strided binary kernel, about 10 times slower per
/// element than the contiguous one: 40 to 60 us for a `[208, n]` activation, 72 of them per tower
/// call (3.2 of 11.8 ms of the 0.6B encoder). Materializing the broadcast (a stride-0 view is a
/// uniform-block copy) and adding contiguously takes 12 to 15 us; the additions are the same.
fn add_broadcast(y: &Tensor, other: &Tensor) -> DeviceResult<Tensor> {
    if y.device().is_cpu() {
        y.broadcast_add(other)
    } else {
        y.add(&other.broadcast_as(y.shape())?.contiguous()?)
    }
}

/// The mel of the host front end as the `f32` tensor `[128, T]` the tower takes, on `device`.
///
/// # Errors
///
/// Fails when the tensor cannot be created (an empty mel included).
pub(super) fn mel_tensor(mel: &HostMel, device: &Device) -> Result<Tensor, VoiceError> {
    Tensor::from_slice(&mel.data, (mel.n_mels, mel.n_frames), device)
        .map_err(|e| backend_err("mel upload", e))
}

fn missing(key: &str) -> VoiceError {
    VoiceError::InvalidPack(format!("missing tensor `{key}` in model.safetensors"))
}

/// Removes `key` from `raw` and converts it to the activation dtype.
fn take_param(raw: &mut RawTensors, key: &str, dtype: DType) -> Result<Tensor, VoiceError> {
    raw.remove(key)
        .ok_or_else(|| missing(key))?
        .to_dtype(dtype)
        .map_err(|e| backend_err(key, e))
}

/// A projection `y = x W^T + sum_i (x A_i^T) B_i^T (+ bias)`.
#[derive(Debug)]
struct AudioLinear {
    /// The (quantized or dense) base weight, loaded without its bias.
    base: Linear,
    /// The bias, added after the overlays.
    bias: Option<Tensor>,
    /// `LoRA` overlays in mount order (scale folded into `B`).
    loras: Vec<LoraOverlay>,
    /// The factor of every overlay: 1 (the scale is part of the matrices).
    ones: Vec<f32>,
    /// The projection with its bias, for the fused products (`ops::linear_gelu`,
    /// `ops::linear_residual`: bias, GELU or residual inside the product kernel), when no overlay
    /// is mounted.
    fused: Option<Linear>,
}

impl AudioLinear {
    fn load(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        prefix: &str,
        spec: Option<QuantSpec>,
        dtype: DType,
    ) -> Result<Self, VoiceError> {
        if !raw.contains_key(&format!("{prefix}.weight")) {
            return Err(missing(&format!("{prefix}.weight")));
        }
        let bias = raw
            .remove(&format!("{prefix}.bias"))
            .map(|b| b.to_dtype(dtype))
            .transpose()
            .map_err(|e| backend_err(prefix, e))?;
        let base = Linear::load(raw, prefix, spec).map_err(|e| backend_err(prefix, e))?;
        let loras = overlays.remove(prefix).unwrap_or_default();
        for overlay in &loras {
            let (n_in, n_out) = (overlay.in_features(), overlay.out_features());
            if n_in != base.in_features() || n_out != base.out_features() {
                return Err(VoiceError::InvalidPack(format!(
                    "LoRA overlay of `{prefix}` maps {n_in} to {n_out} features (rank {}), the \
                     projection maps {} to {}",
                    overlay.rank(),
                    base.in_features(),
                    base.out_features()
                )));
            }
        }
        let ones = vec![1.0; loras.len()];
        let fused = match (&base, loras.is_empty()) {
            (Linear::Affine { w, bias: None }, true) => Some(Linear::Affine {
                w: w.clone(),
                bias: bias.clone(),
            }),
            _ => None,
        };
        Ok(Self {
            base,
            bias,
            loras,
            ones,
            fused,
        })
    }

    /// `gelu(self.forward(x))`, with the bias and the GELU inside the product kernel where there is
    /// one.
    fn forward_gelu(&self, x: &Tensor) -> DeviceResult<Tensor> {
        match &self.fused {
            Some(fused) => linear_gelu(x, fused),
            None => gelu(&self.forward(x)?),
        }
    }

    /// `residual + self.forward(x)`, with the bias and the residual inside the product kernel where
    /// there is one.
    fn forward_residual(&self, x: &Tensor, residual: &Tensor) -> DeviceResult<Tensor> {
        match &self.fused {
            Some(fused) => linear_residual(x, fused, residual),
            None => residual.add(&self.forward(x)?),
        }
    }

    fn forward(&self, x: &Tensor) -> DeviceResult<Tensor> {
        let mut y = self.base.forward(x)?;
        if !self.loras.is_empty() {
            y = apply_loras(&y, x, &self.loras, &self.ones)?;
        }
        match &self.bias {
            Some(b) => add_broadcast(&y, b),
            None => Ok(y),
        }
    }
}

/// A `3x3` convolution with stride 2 and padding 1 over `NHWC` activations (`conv + bias`), in the
/// weight layout of the pack, `[c_out, 3, 3, c_in]` (OHWI).
///
/// The kit's `conv2d_nhwc` is not used in the tower. It converts to candle's `NCHW` around the
/// convolution (two transposing copies of the activations, which run at about 5 GB/s) and candle's
/// Metal `im2col` reads the channel planes of an `NCHW` tensor with the channel as its fastest
/// destination index (one 2-byte read per thread from a new cache line). Measured on the 15 s
/// clip (0.6B pack, M5 Max, quiet machine) the three stages cost 15.7 + 23.8 + 5.8 ms through the
/// kit, 0.4 + 6.2 + 1.8 ms with the strategies below, and their matrix products alone take
/// 0.1 + 4.2 + 1.3 ms. Both strategies keep the `NHWC` layout from end to end, so every
/// activation is read and written along contiguous channel rows and nothing is transposed; the
/// arithmetic is that of the kit (products accumulated in f32 over all the taps, one rounding to
/// the activation dtype). The kit stays the reference of the tests, and a fused kernel (WS-O)
/// would replace both strategies.
#[derive(Debug)]
enum StridedConv {
    /// Few input channels (the first stage, `c_in = 1`): one gather and one product.
    Gather(GatherConv),
    /// Many input channels: nine shifted products over the four parity planes.
    Planes(PlaneConv),
    /// The kit's `conv2d_nhwc`: the reference of the tests and of the A/B benchmark.
    #[cfg(test)]
    Kit(chime_candle::conv::Conv2dNhwc),
}

impl StridedConv {
    /// Prepares the convolution from the file weight `[c_out, 3, 3, c_in]` and bias `[c_out]`.
    fn new(weight: &Tensor, bias: &Tensor, dtype: DType) -> DeviceResult<Self> {
        let (c_out, kh, kw, c_in) = weight.dims4()?;
        if (kh, kw) != (3, 3) || bias.dims() != [c_out] {
            return Err(device_msg(format!(
                "convolution weight {:?} / bias {:?}: a 3x3 kernel and one bias per output \
                 channel are required",
                weight.shape(),
                bias.shape()
            )));
        }
        let weight = weight.to_dtype(dtype)?.contiguous()?;
        let bias = bias.to_dtype(dtype)?;
        if c_in < PLANE_MIN_CHANNELS {
            GatherConv::new(&weight, &bias, c_in).map(Self::Gather)
        } else {
            PlaneConv::new(&weight, &bias, c_in).map(Self::Planes)
        }
    }

    /// `conv(x) + bias` for `x [n, h, w, c_in]`: `[n, ceil(h / 2), ceil(w / 2), c_out]`.
    fn forward(&self, x: &Tensor) -> DeviceResult<Tensor> {
        match self {
            Self::Gather(conv) => conv.forward(x),
            Self::Planes(conv) => conv.forward(x),
            #[cfg(test)]
            Self::Kit(conv) => conv.forward(x),
        }
    }
}

/// From this many input channels on a convolution runs as shifted products over parity planes.
const PLANE_MIN_CHANNELS: usize = 16;

/// The extents of the output of a stride-2, `3x3`, padding-1 convolution.
fn conv_out_extent(extent: usize) -> usize {
    extent.div_ceil(2)
}

/// The gather strategy: the 9 taps of every output position are gathered as rows of channels
/// (`index_select` over the pixels, a pixel being a contiguous row of `c_in` channels) into
/// `[positions, 10 * c_in]`, whose tenth block is a pixel of ones that multiplies the bias (kept in
/// the first column of the last weight block), and one product with the weight
/// `[c_out, 10 * c_in]` gives `conv + bias` in `NHWC` order.
///
/// `index_select` moves one element per thread (about 4 G elements/s), which is fine for the
/// first stage (460k elements) and not for 55M.
#[derive(Debug)]
struct GatherConv {
    /// `[c_out, 10 * c_in]`: the OHWI weight flattened, then the bias block.
    weight: Tensor,
    c_in: usize,
    /// Tap rows of one chunk by input `(height, width)`: `[1, out_h * out_w * 10]` `u32` pixel
    /// numbers: `height * width` is the zero pixel (padding), `height * width + 1` the ones.
    taps: Mutex<HashMap<(usize, usize), Tensor>>,
}

impl GatherConv {
    fn new(weight: &Tensor, bias: &Tensor, c_in: usize) -> DeviceResult<Self> {
        let c_out = weight.dim(0)?;
        let taps = weight.reshape((c_out, 9 * c_in))?;
        // the bias multiplies the pixel of ones: a block of c_in columns, bias in the first
        Ok(Self {
            weight: Tensor::cat(&[&taps, &bias_block(bias, c_in)?], 1)?,
            c_in,
            taps: Mutex::new(HashMap::new()),
        })
    }

    /// The pixel number of every tap of one chunk of `height x width` pixels.
    fn tap_rows(&self, height: usize, width: usize) -> DeviceResult<Tensor> {
        let mut cache = self.taps.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(hit) = cache.get(&(height, width)) {
            return Ok(hit.clone());
        }
        let (out_h, out_w) = (conv_out_extent(height), conv_out_extent(width));
        let pixels = height * width;
        let mut ids = Vec::with_capacity(out_h * out_w * 10);
        for oy in 0..out_h {
            for ox in 0..out_w {
                for ky in 0..3 {
                    for kx in 0..3 {
                        // the input row and column of the tap, shifted by the padding of 1
                        let (iy, ix) = ((2 * oy + ky).checked_sub(1), (2 * ox + kx).checked_sub(1));
                        let pixel = match (iy, ix) {
                            (Some(iy), Some(ix)) if iy < height && ix < width => iy * width + ix,
                            _ => pixels,
                        };
                        ids.push(u32::try_from(pixel).unwrap_or(u32::MAX));
                    }
                }
                ids.push(u32::try_from(pixels + 1).unwrap_or(u32::MAX));
            }
        }
        let len = ids.len();
        let tensor = Tensor::from_vec(ids, (1, len), self.weight.device())?;
        cache.insert((height, width), tensor.clone());
        Ok(tensor)
    }

    fn forward(&self, x: &Tensor) -> DeviceResult<Tensor> {
        let (n, height, width, c_in) = x.dims4()?;
        if c_in != self.c_in {
            return Err(device_msg(format!(
                "convolution: input {:?} has {c_in} channels, the weight takes {}",
                x.shape(),
                self.c_in
            )));
        }
        let (out_h, out_w) = (conv_out_extent(height), conv_out_extent(width));
        let c_out = self.weight.dim(0)?;
        let pixels = height * width;
        // every chunk gets two more pixels at its end: zeros (the padding) and ones (the bias)
        let mut tail = vec![0.0_f32; n * 2 * c_in];
        for chunk in tail.chunks_mut(2 * c_in) {
            chunk[c_in..].fill(1.0);
        }
        let tail = Tensor::from_vec(tail, (n, 2, c_in), &Device::Cpu)?
            .to_dtype(x.dtype())?
            .to_device(x.device())?;
        let rows = Tensor::cat(&[&x.reshape((n, pixels, c_in))?, &tail], 1)?
            .reshape((n * (pixels + 2), c_in))?;
        let offsets: Vec<u32> = (0..n)
            .map(|j| u32::try_from(j * (pixels + 2)).unwrap_or(u32::MAX))
            .collect();
        let offsets = Tensor::from_vec(offsets, (n, 1), x.device())?;
        let ids = self
            .tap_rows(height, width)?
            .broadcast_add(&offsets)?
            .flatten_all()?;
        rows.index_select(&ids, 0)?
            .reshape((n * out_h * out_w, 10 * c_in))?
            .matmul(&self.weight.t()?)?
            .reshape((n, out_h, out_w, c_out))
    }
}

/// The values of a tensor on the host as `f32`.
fn host_f32(t: &Tensor) -> DeviceResult<Vec<f32>> {
    t.to_device(&Device::Cpu)?
        .to_dtype(DType::F32)?
        .flatten_all()?
        .to_vec1::<f32>()
}

/// The parity-plane strategy. With padding 1 and stride 2 the input pixel `(2 oy + ky, 2 ox + kx)`
/// (padded coordinates) of tap `(ky, kx)` lies in the plane of the pixels with the parities
/// `(ky % 2, kx % 2)`, at the plane position `(oy + ky / 2, ox + kx / 2)`. So after extracting the
/// four parity planes (two contiguous-block copies each, no transposition), the tap of the output
/// row `r = (n * h2 + oy) * w2 + ox` is the plane row `r + (ky / 2) * w2 + kx / 2`: a *shifted
/// window of consecutive rows* of one plane, every row being a pixel of `c_in` contiguous
/// channels. The nine windows and a block of ones (the bias) are concatenated along the channels
/// (ten row copies into the `[rows, 9 * c_in + 32]` patch matrix, in the `(ky, kx, c)` order of the
/// weight) and one product with the weight `[c_out, 9 * c_in + 32]` gives `conv + bias` in `NHWC`
/// order, accumulated in `f32` over the whole `9 * c_in + 32` like the kit and the reference
/// engine. The planes are one block wider and taller than the output (`h2 = ceil(h / 2) + 1`,
/// `w2 = ceil(w / 2) + 1`), so the last row and the last column of every image compute garbage
/// that two block copies drop.
#[derive(Debug)]
struct PlaneConv {
    /// `[c_out, 9 * c_in + ONES_BLOCK]`: the OHWI weight flattened, then the bias block.
    weight: Tensor,
    c_in: usize,
}

/// Width of the block of ones that carries the bias in a patch matrix: the first column holds the
/// bias, the others zero, and `9 * c_in + 32` stays a multiple of the tile depth of the product.
const ONES_BLOCK: usize = 32;

/// `[c_out, width]` with the bias in the first column and zeros elsewhere, in the bias dtype.
fn bias_block(bias: &Tensor, width: usize) -> DeviceResult<Tensor> {
    let values = host_f32(bias)?;
    let mut block = vec![0.0_f32; values.len() * width];
    for (row, b) in block.chunks_mut(width).zip(values) {
        row[0] = b;
    }
    Tensor::from_vec(block, (bias.dim(0)?, width), &Device::Cpu)?
        .to_dtype(bias.dtype())?
        .to_device(bias.device())
}

impl PlaneConv {
    fn new(weight: &Tensor, bias: &Tensor, c_in: usize) -> DeviceResult<Self> {
        let c_out = weight.dim(0)?;
        let taps = weight.reshape((c_out, 9 * c_in))?;
        Ok(Self {
            weight: Tensor::cat(&[&taps, &bias_block(bias, ONES_BLOCK)?], 1)?,
            c_in,
        })
    }

    fn forward(&self, x: &Tensor) -> DeviceResult<Tensor> {
        let (n, height, width, c_in) = x.dims4()?;
        if c_in != self.c_in {
            return Err(device_msg(format!(
                "convolution: input {:?} has {c_in} channels, the weight takes {}",
                x.shape(),
                self.c_in
            )));
        }
        let (out_h, out_w) = (conv_out_extent(height), conv_out_extent(width));
        let (h2, w2) = (out_h + 1, out_w + 1);
        let c_out = self.weight.dim(0)?;
        // padding: one zero row / column before, the rest after, up to 2 * h2 and 2 * w2
        let padded = x
            .pad_with_zeros(1, 1, 2 * h2 - height - 1)?
            .pad_with_zeros(2, 1, 2 * w2 - width - 1)?;
        // parity planes: first the column parity (adjacent pixels pair up along the width), then
        // the row parity (adjacent rows pair up in groups of `w2 * c_in`)
        let pairs = padded.reshape((n * 2 * h2 * w2, 2, c_in))?;
        let mut by_column = Vec::with_capacity(2);
        for col in 0..2 {
            by_column.push(pairs.narrow(1, col, 1)?.contiguous()?.reshape((
                n * h2,
                2,
                w2 * c_in,
            ))?);
        }
        let mut planes = Vec::with_capacity(4); // index = row parity * 2 + column parity
        for row in 0..2 {
            for cols in &by_column {
                planes.push(
                    cols.narrow(1, row, 1)?
                        .contiguous()?
                        .reshape((n * h2 * w2, c_in))?,
                );
            }
        }
        // the nine tap windows and the ones, side by side
        let rows = n * h2 * w2 - (w2 + 1);
        let mut patches = Vec::with_capacity(10);
        for ky in 0..3 {
            for kx in 0..3 {
                patches.push(planes[(ky % 2) * 2 + kx % 2].narrow(
                    0,
                    (ky / 2) * w2 + kx / 2,
                    rows,
                )?);
            }
        }
        patches.push(Tensor::ones((rows, ONES_BLOCK), x.dtype(), x.device())?);
        let rows_full = Tensor::cat(&patches, 1)?
            .matmul(&self.weight.t()?)?
            .pad_with_zeros(0, 0, w2 + 1)?;
        // drop the garbage column of every row of blocks, then the garbage row of every image: two
        // block copies (a strided elementwise kernel does the same at a fifth of the speed)
        rows_full
            .reshape((n * h2, w2 * c_out))?
            .narrow(1, 0, out_w * c_out)?
            .contiguous()?
            .reshape((n, h2, out_w * c_out))?
            .narrow(1, 0, out_h)?
            .contiguous()?
            .reshape((n, out_h, out_w, c_out))
    }
}

/// The `q`, `k` and `v` projections of one layer, which share their input.
#[derive(Debug)]
enum QkvProjections {
    /// One product with the packed rows of the three weights (`Linear::concat_outputs`, rows `q`,
    /// then `k`, then `v`) and one bias add: 232 us instead of 3 x 75 us and 3 bias adds per layer
    /// on the 15 s clip. Used when no `LoRA` overlay touches the three projections.
    Fused { proj: Linear, bias: Option<Tensor> },
    /// `q`, `k`, `v` (boxed: the variant is much larger than the fused one).
    Split(Box<[AudioLinear; 3]>),
}

impl QkvProjections {
    fn new(q: AudioLinear, k: AudioLinear, v: AudioLinear) -> DeviceResult<Self> {
        let plain = q.loras.is_empty() && k.loras.is_empty() && v.loras.is_empty();
        let biases = match (&q.bias, &k.bias, &v.bias) {
            (Some(bq), Some(bk), Some(bv)) => Some(Some(Tensor::cat(&[bq, bk, bv], 0)?)),
            (None, None, None) => Some(None),
            _ => None,
        };
        match (plain, biases) {
            (true, Some(bias)) => Ok(Self::Fused {
                proj: Linear::concat_outputs(&[&q.base, &k.base, &v.base])?,
                bias,
            }),
            _ => Ok(Self::Split(Box::new([q, k, v]))),
        }
    }

    /// `q`, `k`, `v` of `hn [B, S, d]` as `[B, heads, S, head_dim]` views.
    fn heads(&self, hn: &Tensor, n_heads: usize) -> DeviceResult<(Tensor, Tensor, Tensor)> {
        let (batch, seq, dim) = hn.dims3()?;
        let head_dim = dim / n_heads;
        match self {
            Self::Fused { proj, bias } => {
                let mut y = proj.forward(hn)?;
                if let Some(b) = bias {
                    y = add_broadcast(&y, b)?;
                }
                // `[B, S, 3, heads, head_dim]`: the three projections are views of one buffer
                let y = y.reshape((batch, seq, 3, n_heads, head_dim))?;
                let part = |i: usize| y.narrow(2, i, 1)?.squeeze(2)?.transpose(1, 2);
                Ok((part(0)?, part(1)?, part(2)?))
            }
            Self::Split(parts) => {
                let split = |t: Tensor| t.reshape((batch, seq, n_heads, head_dim))?.transpose(1, 2);
                let [q, k, v] = &**parts;
                Ok((
                    split(q.forward(hn)?)?,
                    split(k.forward(hn)?)?,
                    split(v.forward(hn)?)?,
                ))
            }
        }
    }
}

/// One pre-norm encoder layer.
#[derive(Debug)]
struct EncoderLayer {
    attn_ln_w: Tensor,
    attn_ln_b: Tensor,
    qkv: QkvProjections,
    out: AudioLinear,
    final_ln_w: Tensor,
    final_ln_b: Tensor,
    fc1: AudioLinear,
    fc2: AudioLinear,
}

impl EncoderLayer {
    /// Loads layer `index` (`audio_tower.layers.<index>`) out of `raw`.
    fn load(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        index: usize,
        spec: Option<QuantSpec>,
        dtype: DType,
    ) -> Result<Self, VoiceError> {
        let prefix = format!("audio_tower.layers.{index}");
        let mut lin =
            |name: &str| AudioLinear::load(raw, overlays, &format!("{prefix}.{name}"), spec, dtype);
        let q = lin("self_attn.q_proj")?;
        let k = lin("self_attn.k_proj")?;
        let v = lin("self_attn.v_proj")?;
        let out = lin("self_attn.out_proj")?;
        let fc1 = lin("fc1")?;
        let fc2 = lin("fc2")?;
        let mut param = |name: &str| take_param(raw, &format!("{prefix}.{name}"), dtype);
        Ok(Self {
            attn_ln_w: param("self_attn_layer_norm.weight")?,
            attn_ln_b: param("self_attn_layer_norm.bias")?,
            qkv: QkvProjections::new(q, k, v).map_err(|e| backend_err(&prefix, e))?,
            out,
            final_ln_w: param("final_layer_norm.weight")?,
            final_ln_b: param("final_layer_norm.bias")?,
            fc1,
            fc2,
        })
    }

    /// `(h after the attention residual, h after the feed-forward residual)` for `x [B, S, d]`
    /// and an optional additive key mask `[B, 1, 1, S]`.
    fn forward(
        &self,
        x: &Tensor,
        mask: Option<&Tensor>,
        n_heads: usize,
    ) -> DeviceResult<(Tensor, Tensor)> {
        let (batch, seq, dim) = x.dims3()?;
        let head_dim = dim / n_heads;
        #[allow(clippy::cast_precision_loss)]
        let scale = (head_dim as f32).powf(-0.5);
        let hn = layer_norm(x, &self.attn_ln_w, Some(&self.attn_ln_b), LAYER_NORM_EPS)?;
        let (query, key, value) = self.qkv.heads(&hn, n_heads)?;
        let mask = mask.map_or(Mask::None, Mask::Additive);
        let attn = sdpa(&query, &key, &value, scale, mask)?
            .transpose(1, 2)?
            .reshape((batch, seq, dim))?;
        let h_attn = self.out.forward_residual(&attn, x)?;
        let hn = layer_norm(
            &h_attn,
            &self.final_ln_w,
            Some(&self.final_ln_b),
            LAYER_NORM_EPS,
        )?;
        let h_out = self
            .fc2
            .forward_residual(&self.fc1.forward_gelu(&hn)?, &h_attn)?;
        Ok((h_attn, h_out))
    }
}

/// The sinusoidal position table `[length, channels]` (`build_sinusoidal_pos_emb`): `sin` in the
/// first half of a row, `cos` in the second, frequencies `exp(-ln(10000) / (half - 1) * i)`,
/// computed in `f64`.
fn sinusoidal_table(length: usize, channels: usize) -> Vec<f32> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = 10_000.0_f64.ln() / (half.saturating_sub(1).max(1) as f64);
    #[allow(clippy::cast_precision_loss)]
    let inv: Vec<f64> = (0..half).map(|i| (-log_inc * i as f64).exp()).collect();
    let mut data = vec![0.0_f32; length * channels];
    for (pos, row) in data.chunks_mut(channels).enumerate() {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        for (i, &w) in inv.iter().enumerate() {
            let angle = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                row[i] = angle.sin() as f32;
                row[half + i] = angle.cos() as f32;
            }
        }
    }
    data
}

/// Height (mel bins) after the three stride-2, padding-1, `3x3` convolutions.
fn conv_out_height(bins: usize) -> usize {
    (0..CONV_STAGES).fold(bins, |h, _| h.div_ceil(2))
}

/// The additive key mask `[n_win, 1, 1, win]` of the zero-padded rows of the last window.
fn key_mask(
    n_win: usize,
    win: usize,
    pad_rows: usize,
    dtype: DType,
    device: &Device,
) -> DeviceResult<Tensor> {
    let mut data = vec![0.0_f32; n_win * win];
    let tail = (n_win - 1) * win;
    for c in (win - pad_rows)..win {
        data[tail + c] = MASK_VALUE;
    }
    Tensor::from_vec(data, (n_win, 1, 1, win), &Device::Cpu)?
        .to_dtype(DType::F16)?
        .to_dtype(dtype)?
        .to_device(device)
}

/// The convolutional front end's result: `hidden_in [S, d_model]` and the attention window size.
#[derive(Debug)]
pub(super) struct FrontEnd {
    /// Valid frames of all chunks, after the position table (`audio.hidden_in`).
    pub(super) hidden: Tensor,
    /// Rows per attention window: `max(valid frames per chunk) * max(n_window_infer / chunk, 1)`.
    pub(super) win_cnn: usize,
}

/// The audio tower of one voice pack.
#[derive(Debug)]
pub(super) struct AudioTower {
    cfg: AudioTowerConfig,
    device: Device,
    dtype: DType,
    conv: Vec<StridedConv>,
    conv_out: AudioLinear,
    /// `[rows of a chunk, d_model]` (at most `max_source_positions`), activation dtype.
    pos_emb: Tensor,
    layers: Vec<EncoderLayer>,
    ln_post_w: Tensor,
    ln_post_b: Tensor,
    proj1: AudioLinear,
    proj2: AudioLinear,
}

impl AudioTower {
    /// Takes the `audio_tower.*` tensors out of `raw` (the map of `model.safetensors`, already on
    /// the device the tower will run on) and the overlays of its projections out of `overlays`.
    ///
    /// # Errors
    ///
    /// [`VoiceError::InvalidPack`] for a missing tensor or an inconsistent configuration,
    /// [`VoiceError::Backend`] for a device or shape error.
    pub(super) fn load(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        cfg: &VoiceModelConfig,
    ) -> Result<Self, VoiceError> {
        let audio = &cfg.audio;
        let to_usize = |v: i32, what: &str| {
            usize::try_from(v)
                .map_err(|_| VoiceError::InvalidPack(format!("voice_config: invalid {what} {v}")))
        };
        let group = to_usize(cfg.quantization.group_size, "group_size")?;
        let bits = to_usize(cfg.quantization.audio_bits, "audio_bits")?;
        if audio.encoder_attention_heads == 0
            || !audio.d_model.is_multiple_of(audio.encoder_attention_heads)
        {
            return Err(VoiceError::InvalidPack(format!(
                "voice_config: audio d_model {} is not a multiple of {} heads",
                audio.d_model, audio.encoder_attention_heads
            )));
        }
        if audio.n_window == 0 || audio.n_window_infer == 0 {
            return Err(VoiceError::InvalidPack(
                "voice_config: audio n_window and n_window_infer must be positive".into(),
            ));
        }
        // 16 bits = not quantized (the MLX loader reads such a tensor as a dense one).
        let spec = (bits < 16).then(|| QuantSpec::new(bits, group));

        let first = raw
            .get("audio_tower.conv2d1.weight")
            .ok_or_else(|| missing("audio_tower.conv2d1.weight"))?;
        let device = first.device().clone();
        let dtype = activation_dtype(&device);

        let conv_span = profile::span("conv");
        let mut conv = Vec::with_capacity(CONV_STAGES);
        for stage in 1..=CONV_STAGES {
            let prefix = format!("audio_tower.conv2d{stage}");
            let weight = raw
                .remove(&format!("{prefix}.weight"))
                .ok_or_else(|| missing(&format!("{prefix}.weight")))?;
            let offset = raw
                .remove(&format!("{prefix}.bias"))
                .ok_or_else(|| missing(&format!("{prefix}.bias")))?;
            conv.push(
                StridedConv::new(&weight, &offset, dtype).map_err(|e| backend_err(&prefix, e))?,
            );
        }
        drop(conv_span);
        let conv_out_span = profile::span("conv_out");
        let conv_out = AudioLinear::load(raw, overlays, "audio_tower.conv_out", spec, dtype)?;
        drop(conv_out_span);
        let flat = audio.downsample_hidden_size * conv_out_height(audio.num_mel_bins);
        if conv_out.base.in_features() != flat || conv_out.base.out_features() != audio.d_model {
            return Err(VoiceError::InvalidPack(format!(
                "audio_tower.conv_out is [{}, {}], the configuration needs [{}, {flat}]",
                conv_out.base.out_features(),
                conv_out.base.in_features(),
                audio.d_model
            )));
        }

        let layers_span = profile::span("layers");
        let layers = (0..audio.encoder_layers)
            .map(|index| EncoderLayer::load(raw, overlays, index, spec, dtype))
            .collect::<Result<Vec<_>, _>>()?;
        drop(layers_span);

        let projector_span = profile::span("projector");
        let ln_post_w = take_param(raw, "audio_tower.ln_post.weight", dtype)?;
        let ln_post_b = take_param(raw, "audio_tower.ln_post.bias", dtype)?;
        let proj1 = AudioLinear::load(raw, overlays, "audio_tower.proj1", None, dtype)?;
        let proj2 = AudioLinear::load(raw, overlays, "audio_tower.proj2", None, dtype)?;
        drop(projector_span);

        // The table is rounded to f16 first, as the reference engine stores it.
        let _pos_span = profile::span("pos_table");
        // (a chunk of `n_window * 2` mel frames has `feat_out_len` rows after the convolutions and
        // the position table restarts in every chunk: the rows of the table that are ever read are
        // the first of them, computing the 1500 of `max_source_positions` took 6 ms)
        let pos_rows = audio
            .max_source_positions
            .min(feat_out_len(2 * audio.n_window).max(1));
        let pos_emb = Tensor::from_vec(
            sinusoidal_table(pos_rows, audio.d_model),
            (pos_rows, audio.d_model),
            &Device::Cpu,
        )
        .and_then(|t| t.to_dtype(DType::F16)?.to_dtype(dtype)?.to_device(&device))
        .map_err(|e| backend_err("position table", e))?;

        Ok(Self {
            cfg: audio.clone(),
            device,
            dtype,
            conv,
            conv_out,
            pos_emb,
            layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
        })
    }

    /// The device the tower runs on.
    pub(super) fn device(&self) -> &Device {
        &self.device
    }

    /// The dtype of the activations and of the returned features.
    pub(super) fn dtype(&self) -> DType {
        self.dtype
    }

    /// Width of the returned features (`audio.output_dim`, the decoder's hidden size).
    pub(super) fn output_dim(&self) -> usize {
        self.cfg.output_dim
    }

    /// Mel frames per chunk (`n_window * 2`).
    fn chunk_size(&self) -> usize {
        self.cfg.n_window * 2
    }

    /// Mel frames per attention window (`n_window_infer`, 800 = 8 s).
    pub(super) fn window_mel_frames(&self) -> usize {
        self.cfg.n_window_infer
    }

    /// Feature rows per full attention window of a long utterance (104).
    pub(super) fn window_rows(&self) -> usize {
        feat_out_len(self.chunk_size()) * (self.cfg.n_window_infer / self.chunk_size()).max(1)
    }

    /// Stacks the mel `[128, T]` into the `NHWC` chunk batch `[n, 128, Lc, 1]` (activation dtype,
    /// after the `f16` rounding of the reference) and returns the real length of every chunk.
    fn chunk_mel(&self, mel: &Tensor) -> DeviceResult<(Tensor, Vec<usize>)> {
        let (bins, frames) = mel.dims2()?;
        if bins != self.cfg.num_mel_bins {
            return Err(device_msg(format!(
                "the mel has {bins} bins, the audio tower takes {}",
                self.cfg.num_mel_bins
            )));
        }
        if frames == 0 {
            return Err(device_msg("empty mel spectrogram"));
        }
        let chunk = self.chunk_size();
        let n = frames.div_ceil(chunk);
        let len = if n > 1 { chunk } else { frames };
        let mel = if n * len > frames {
            mel.pad_with_zeros(1, 0, n * len - frames)?
        } else {
            mel.clone()
        };
        let x = mel
            .reshape((bins, n, len))?
            .transpose(0, 1)?
            .contiguous()?
            .unsqueeze(3)?
            .to_dtype(DType::F16)?
            .to_dtype(self.dtype)?;
        let lens = (0..n).map(|j| chunk.min(frames - j * chunk)).collect();
        Ok((x, lens))
    }

    /// Convolution stage `i` (0-based): `(conv + bias, gelu(conv + bias))`.
    fn conv_stage(&self, i: usize, x: &Tensor) -> DeviceResult<(Tensor, Tensor)> {
        let pre = self.conv[i].forward(x)?;
        let post = gelu(&pre)?;
        Ok((pre, post))
    }

    /// `conv_out` over the channel-major flatten of the last stage `[n, F, T, C]`, plus the
    /// position table: `[n, T, d_model]`.
    fn project_frames(&self, x: &Tensor) -> DeviceResult<Tensor> {
        let (chunks, freqs, frames, channels) = x.dims4()?;
        let table_rows = self.pos_emb.dim(0)?;
        if frames > self.cfg.max_source_positions || frames > table_rows {
            return Err(device_msg(format!(
                "{frames} frames per chunk exceed the {} source positions ({table_rows} of them \
                 are the rows of a chunk)",
                self.cfg.max_source_positions
            )));
        }
        let flat =
            x.permute((0, 2, 3, 1))?
                .contiguous()?
                .reshape((chunks, frames, channels * freqs))?;
        let projected = self.conv_out.forward(&flat)?;
        add_broadcast(
            &projected,
            &self.pos_emb.narrow(0, 0, frames)?.unsqueeze(0)?,
        )
    }

    /// Keeps the valid rows of every chunk of `x [n, T, d]` and concatenates them: `[S, d]`,
    /// plus the attention window size.
    fn valid_rows(&self, x: &Tensor, chunk_lens: &[usize]) -> DeviceResult<FrontEnd> {
        let (n, t, d) = x.dims3()?;
        let valid: Vec<usize> = chunk_lens.iter().map(|&l| feat_out_len(l)).collect();
        // Every chunk but the last has the full 100 frames, hence all `t` rows.
        let hidden = if valid.iter().all(|&v| v == t) {
            x.reshape((n * t, d))?
        } else {
            let last = x.narrow(0, n - 1, 1)?.narrow(1, 0, valid[n - 1])?;
            let last = last.reshape((valid[n - 1], d))?;
            if n == 1 {
                last
            } else {
                let head = x.narrow(0, 0, n - 1)?.reshape(((n - 1) * t, d))?;
                Tensor::cat(&[&head, &last], 0)?
            }
        };
        let max_valid = valid.iter().copied().max().unwrap_or(1);
        let win_cnn = max_valid * (self.cfg.n_window_infer / self.chunk_size()).max(1);
        Ok(FrontEnd { hidden, win_cnn })
    }

    /// Chunks, convolutions, `conv_out`, positions and valid rows: `hidden_in`.
    pub(super) fn front_end(&self, mel: &Tensor) -> Result<FrontEnd, VoiceError> {
        self.front_end_inner(mel)
            .map_err(|e| backend_err("audio tower front end", e))
    }

    fn front_end_inner(&self, mel: &Tensor) -> DeviceResult<FrontEnd> {
        let mel = if mel.device().same_device(&self.device) {
            mel.clone()
        } else {
            mel.to_device(&self.device)?
        };
        let (mut x, chunk_lens) = self.chunk_mel(&mel)?;
        for i in 0..CONV_STAGES {
            x = self.conv_stage(i, &x)?.1;
        }
        let x = self.project_frames(&x)?;
        self.valid_rows(&x, &chunk_lens)
    }

    /// The attention windows of `hidden [S, d]`: `[n_win, win, d]` (or `[1, S, d]` when `S`
    /// fits one window) and the key mask of the padded rows of the last window, if any.
    fn windows(&self, hidden: &Tensor, win_cnn: usize) -> DeviceResult<(Tensor, Option<Tensor>)> {
        let (seq, d) = hidden.dims2()?;
        if seq <= win_cnn {
            return Ok((hidden.reshape((1, seq, d))?, None));
        }
        let n_win = seq.div_ceil(win_cnn);
        let pad = n_win * win_cnn - seq;
        if pad == 0 {
            return Ok((hidden.reshape((n_win, win_cnn, d))?, None));
        }
        let batched = hidden
            .pad_with_zeros(0, 0, pad)?
            .reshape((n_win, win_cnn, d))?;
        let mask = key_mask(n_win, win_cnn, pad, self.dtype, &self.device)?;
        Ok((batched, Some(mask)))
    }

    /// `ln_post`, `proj1`, GELU, `proj2` over `h [B, S, d]`: `[B * S, output_dim]`.
    fn head(&self, h: &Tensor) -> DeviceResult<Tensor> {
        let (b, s, d) = h.dims3()?;
        let flat = h.reshape((b * s, d))?;
        let post = layer_norm(
            &flat,
            &self.ln_post_w,
            Some(&self.ln_post_b),
            LAYER_NORM_EPS,
        )?;
        let p1 = gelu(&self.proj1.forward(&post)?)?;
        self.proj2.forward(&p1)
    }

    /// The windowed encoder and the projector over `hidden [S, d]`: the audio features `[S, D]`.
    ///
    /// `win_cnn` comes from [`Self::front_end`].
    pub(super) fn encode_hidden(
        &self,
        hidden: &Tensor,
        win_cnn: usize,
    ) -> Result<Tensor, VoiceError> {
        self.encode_hidden_inner(hidden, win_cnn)
            .map_err(|e| backend_err("audio tower encoder", e))
    }

    fn encode_hidden_inner(&self, hidden: &Tensor, win_cnn: usize) -> DeviceResult<Tensor> {
        let seq = hidden.dim(0)?;
        let (mut h, mask) = self.windows(hidden, win_cnn)?;
        for layer in &self.layers {
            h = layer
                .forward(&h, mask.as_ref(), self.cfg.encoder_attention_heads)?
                .1;
        }
        let out = self.head(&h)?;
        if out.dim(0)? == seq {
            Ok(out)
        } else {
            out.narrow(0, 0, seq)
        }
    }

    /// One encoder layer on its own (`x [B, S, d]`, optional key mask `[B, 1, 1, S]`): the
    /// residual streams after the attention and after the feed-forward block.
    pub(super) fn encoder_layer(
        &self,
        index: usize,
        x: &Tensor,
        mask: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), VoiceError> {
        let layer = self.layers.get(index).ok_or_else(|| {
            VoiceError::InvalidPack(format!("the audio tower has no layer {index}"))
        })?;
        layer
            .forward(x, mask, self.cfg.encoder_attention_heads)
            .map_err(|e| backend_err(&format!("audio encoder layer {index}"), e))
    }

    /// The full audio tower over the mel `[128, T]`: the audio features `[S, output_dim]`
    /// (`MlxAsrDevice::encode_audio`).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] for an empty or mis-shaped mel and for device failures.
    pub(super) fn encode(&self, mel: &Tensor) -> Result<Tensor, VoiceError> {
        let FrontEnd { hidden, win_cnn } = self.front_end(mel)?;
        self.encode_hidden(&hidden, win_cnn)
    }

    /// The audio tower reusing the finalized 8-second windows of `cache`
    /// (`MlxAsrDevice::encode_audio_cached_impl`): the result equals [`Self::encode`] of the
    /// same mel up to the rounding of the cached rows.
    ///
    /// # Errors
    ///
    /// As [`Self::encode`].
    pub(super) fn encode_cached(
        &self,
        mel: &Tensor,
        mel_max: f32,
        cache: &mut AudioWindowCache,
    ) -> Result<Tensor, VoiceError> {
        let context = "encode_audio_cached";
        let feat_len = mel.dim(1).map_err(|e| backend_err(context, e))?;
        let action = cache
            .state
            .step(feat_len, mel_max, self.window_mel_frames());
        let full = match action {
            CacheAction::Plain | CacheAction::Cold { .. } => {
                cache.feats = None;
                self.encode(mel)?
            }
            CacheAction::Hit => {
                return cache
                    .feats
                    .clone()
                    .ok_or_else(|| backend_err(context, "cache without features"));
            }
            CacheAction::Tail { start_mel, .. } => {
                let cached = cache
                    .feats
                    .clone()
                    .ok_or_else(|| backend_err(context, "cache without features"))?;
                let tail = mel
                    .narrow(1, start_mel, feat_len - start_mel)
                    .map_err(|e| backend_err("tail mel slice", e))?;
                let tail_feats = self.encode(&tail)?;
                Tensor::cat(&[&cached, &tail_feats], 0)
                    .map_err(|e| backend_err("concat cached audio features", e))?
            }
        };
        if let Some(windows) = action.stored_windows()
            && let Ok(prefix) = full.narrow(0, 0, windows * self.window_rows())
        {
            cache.store(windows, mel_max, prefix);
        }
        Ok(full)
    }
}

/// A device-level error carrying `message`.
fn device_msg(message: impl Into<String>) -> chime_candle::device::Error {
    chime_candle::device::Error::Msg(message.into())
}

/// What [`CacheState::step`] decided for one `encode_audio_cached` call.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum CacheAction {
    /// No window of the mel is finished yet: encode the whole mel and cache nothing.
    Plain,
    /// Nothing reusable: encode the whole mel and cache its first `windows` windows.
    Cold {
        /// Number of finished windows of this mel.
        windows: usize,
    },
    /// Reuse the cached windows: encode `mel[:, start_mel..]`, append it to the cached rows and,
    /// when `extend_to` is set, cache the first `extend_to` windows of the result.
    Tail {
        /// First mel frame of the part that is not cached (a multiple of the window length).
        start_mel: usize,
        /// New number of cached windows, when more windows finished since the last call.
        extend_to: Option<usize>,
    },
    /// The cached windows cover the whole mel: return the cached rows.
    Hit,
}

impl CacheAction {
    /// The number of windows the call (re)caches after it computed the features: `Some(n)` when
    /// the cache is filled (`Cold`) or extended (`Tail` with finished windows), else `None`.
    pub(super) fn stored_windows(self) -> Option<usize> {
        match self {
            Self::Cold { windows } => Some(windows),
            Self::Tail { extend_to, .. } => extend_to,
            Self::Plain | Self::Hit => None,
        }
    }
}

/// The decision logic of the window cache, independent of any tensor: the number of finalized
/// windows held, and the peak loudness they were stored under.
///
/// `mel_max` is refreshed by [`Self::store`] only, i.e. when windows are cached or extended and
/// never on a hit or on a reuse that adds no window (the streaming goldens bracket this:
/// `previews[49..=58]` and the final flush keep `cached_mel_max` at 1.43862 although their own
/// `mel_max` is 1.47338).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct CacheState {
    full_windows: usize,
    mel_max: f32,
}

impl CacheState {
    /// Number of finalized windows held.
    pub(super) fn windows(&self) -> usize {
        self.full_windows
    }

    /// The peak loudness of the call that last stored windows.
    pub(super) fn mel_max(&self) -> f32 {
        self.mel_max
    }

    /// Decides what a call with a mel of `feat_len` frames and peak loudness `mel_max` does with
    /// the cache; drops the cached windows when they cannot be reused (the caller applies
    /// [`Self::store`] after the tensors were computed).
    ///
    /// A window is finished once the mel holds `window_mel + 2` frames beyond the previous ones:
    /// `completed = (feat_len - 2) / window_mel`. The cache is dropped when it holds more windows
    /// than that (the mel shrank) or when `|mel_max - cached_mel_max| > 0.05` (a loudness shift
    /// changes the normalization of the finished windows).
    pub(super) fn step(&mut self, feat_len: usize, mel_max: f32, window_mel: usize) -> CacheAction {
        let completed = feat_len.saturating_sub(2) / window_mel;
        if completed == 0 {
            self.full_windows = 0;
            return CacheAction::Plain;
        }
        if self.full_windows > completed
            || (self.full_windows > 0 && (mel_max - self.mel_max).abs() > LOUDNESS_THRESHOLD)
        {
            self.full_windows = 0;
        }
        if self.full_windows == 0 {
            return CacheAction::Cold { windows: completed };
        }
        let start_mel = self.full_windows * window_mel;
        if start_mel < feat_len {
            CacheAction::Tail {
                start_mel,
                extend_to: (completed > self.full_windows).then_some(completed),
            }
        } else {
            CacheAction::Hit
        }
    }

    /// Records that `windows` windows were cached under `mel_max`.
    pub(super) fn store(&mut self, windows: usize, mel_max: f32) {
        self.full_windows = windows;
        self.mel_max = mel_max;
    }
}

/// The per-utterance cache of finalized audio-tower windows: `[windows * 104, d_text]` rows and
/// the [`CacheState`] that decides whether they can be reused.
#[derive(Debug, Default)]
pub(super) struct AudioWindowCache {
    state: CacheState,
    feats: Option<Tensor>,
}

impl AudioWindowCache {
    /// Forgets everything (`StreamCache::reset`).
    pub(super) fn reset(&mut self) {
        *self = Self::default();
    }

    /// The decision state (finalized windows, loudness).
    pub(super) fn state(&self) -> CacheState {
        self.state
    }

    /// The cached feature rows `[windows * 104, d_text]`, if any.
    pub(super) fn features(&self) -> Option<&Tensor> {
        self.feats.as_ref()
    }

    fn store(&mut self, windows: usize, mel_max: f32, feats: Tensor) {
        self.state.store(windows, mel_max);
        self.feats = Some(feats);
    }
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
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::needless_range_loop
)]
mod tests {
    use std::{
        collections::HashMap,
        fs,
        path::{Path, PathBuf},
        sync::{Arc, Mutex, MutexGuard, OnceLock},
    };

    use chime_candle::{
        device::select,
        loader::load_raw_tensors,
        ops::{FusedCalls, fused_calls, has_accelerators, residual_fusion_allowed},
        quant::AffineQTensor,
    };
    use chime_nn::ComputeDevice;
    use serde_json::Value;

    use super::{super::audio_lora, *};
    use crate::host_mel::host_log_mel;

    // ----------------------------------------------------------------------------------------
    // Fixture plumbing. The golden dumps and the model packs come from the environment, as for
    // every backend (`CHIME_VOICE_GOLDEN_DIR` or `CHIME_GOLDEN_DIR`, `CHIME_MODELS`,
    // `CHIME_AUDIO_DIR` or `CHIME_AUDIO`). A test whose fixtures are absent prints a SKIP line and
    // passes; `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure. `CHIME_TEST_DEVICES=cpu`
    // restricts the device list to the CPU.
    // ----------------------------------------------------------------------------------------

    fn require_fixtures() -> bool {
        std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
    }

    fn skip<T>(what: &str) -> Option<T> {
        assert!(
            !require_fixtures(),
            "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
        );
        eprintln!("SKIP: {what}");
        None
    }

    fn env_path(var: &str) -> Option<PathBuf> {
        std::env::var_os(var).map(PathBuf::from)
    }

    /// Serializes the tests that load model packs or run the big forward passes (one GPU, one
    /// memory budget).
    fn serial() -> MutexGuard<'static, ()> {
        static LOCK: Mutex<()> = Mutex::new(());
        LOCK.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
    }

    /// The CPU and, unless `CHIME_TEST_DEVICES=cpu`, the GPU.
    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return v;
        }
        if let Ok(gpu) = select(ComputeDevice::Gpu) {
            v.push(gpu);
        }
        v
    }

    fn device_name(device: &Device) -> &'static str {
        chime_candle::device::name(device)
    }

    /// Runs `work` and returns its result with the fused kernels it ran on this thread (the tower
    /// runs on the thread of the test) and whether the GPU allowed the fused residual add before
    /// and after it (the accelerator kernels that cannot be built turn the accelerators off at
    /// their first product: the first work of such a process can see the answer change).
    fn fused_during<R>(device: &Device, work: impl FnOnce() -> R) -> (R, FusedCalls, [bool; 2]) {
        let before = fused_calls();
        let allowed_before = residual_fusion_allowed(device);
        let out = work();
        (
            out,
            fused_calls().since(before),
            [allowed_before, residual_fusion_allowed(device)],
        )
    }

    /// What the fused products of a tower without adapters did on `device` (`ran`): never a norm
    /// product (the tower has layer norms), nothing at all on the CPU, and on a GPU the first
    /// feed-forward projection ran `ops::linear_gelu` and, where the GPU fuses the residual add,
    /// the attention output and the second projection ran `ops::linear_residual`. The composed
    /// tower gives the same features up to rounding, so only the count can tell that the tower
    /// reaches the fused ops (`positive`: false for a pack whose projections carry adapters).
    fn assert_tower_fused(
        what: &str,
        device: &Device,
        positive: bool,
        (ran, allowed): (FusedCalls, [bool; 2]),
    ) {
        assert_eq!(
            (ran.norm_linear, ran.gate_up),
            (0, 0),
            "{what}: the tower has no RMS norm products"
        );
        if !device.is_metal() {
            assert_eq!(ran, FusedCalls::default(), "{what}: the CPU fuses nothing");
            return;
        }
        if !positive {
            return;
        }
        if std::env::var_os("CHIME_CANDLE_FUSION_ROWS").is_some() {
            eprintln!("SKIP the count of {what}: CHIME_CANDLE_FUSION_ROWS changes the row ranges");
            return;
        }
        assert!(ran.gelu > 0, "{what}: no fused GELU product ran ({ran:?})");
        if !allowed[0] {
            assert_eq!(
                ran.residual, 0,
                "{what}: the residual add is not fused here"
            );
        } else if allowed[1] {
            assert!(
                ran.residual > 0,
                "{what}: no fused residual product ran ({ran:?})"
            );
        }
    }

    struct Fixtures {
        /// `golden/voice`
        voice: PathBuf,
        /// the model packs
        models: PathBuf,
        /// the 14 clips
        audio: PathBuf,
    }

    fn fixtures() -> Option<&'static Fixtures> {
        static CELL: OnceLock<Option<Fixtures>> = OnceLock::new();
        CELL.get_or_init(|| {
            let golden = env_path("CHIME_GOLDEN_DIR");
            let voice = [
                env_path("CHIME_VOICE_GOLDEN_DIR"),
                golden.clone(),
                golden.map(|g| g.join("..").join("voice")),
            ]
            .into_iter()
            .flatten()
            .find(|d| d.join("real_engine/unit_cases.json").is_file())
            .or_else(|| skip("CHIME_VOICE_GOLDEN_DIR (golden/voice) / CHIME_GOLDEN_DIR"))?;
            let models = [
                env_path("CHIME_MODELS"),
                Some(voice.join("..").join("..").join("models")),
            ]
            .into_iter()
            .flatten()
            .find(|d| d.join("voice-0.6b").is_dir())
            .or_else(|| skip("CHIME_MODELS (the voice packs)"))?;
            let audio = [
                env_path("CHIME_AUDIO_DIR"),
                env_path("CHIME_AUDIO"),
                Some(voice.join("..").join("..").join("audio")),
            ]
            .into_iter()
            .flatten()
            .find(|d| d.join("zh_short_1s.wav").is_file())
            .or_else(|| skip("CHIME_AUDIO_DIR (the 14 wav clips)"))?;
            Some(Fixtures {
                voice,
                models,
                audio,
            })
        })
        .as_ref()
    }

    fn read_json(path: &Path) -> Value {
        serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
    }

    fn tolerances(fx: &Fixtures) -> &'static Value {
        static CELL: OnceLock<Value> = OnceLock::new();
        CELL.get_or_init(|| read_json(&fx.voice.join("tolerances.json")))
    }

    /// 16 kHz mono 16-bit WAV as `f32` samples `s16 / 32768` (the `RIFF` chunks are walked).
    fn read_wav(path: &Path) -> Vec<f32> {
        let b = fs::read(path).unwrap();
        assert!(b.len() > 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE");
        let mut pos = 12;
        while pos + 8 <= b.len() {
            let size =
                u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
            let body = &b[pos + 8..(pos + 8 + size).min(b.len())];
            if &b[pos..pos + 4] == b"data" {
                return body
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                    .collect();
            }
            pos += 8 + size + (size & 1);
        }
        panic!("{}: no data chunk", path.display());
    }

    /// The values of a tensor on the host as `f32`.
    fn host(t: &Tensor) -> Vec<f32> {
        t.to_device(&Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .unwrap()
    }

    /// The tensors of one safetensors file on `device`, cached per (file, device).
    fn load_file(path: &Path, device: &Device) -> Arc<RawTensors> {
        static CACHE: OnceLock<Mutex<HashMap<(PathBuf, &'static str), Arc<RawTensors>>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (path.to_path_buf(), device_name(device));
        if let Some(hit) = cache.lock().unwrap().get(&key) {
            return Arc::clone(hit);
        }
        let loaded = Arc::new(load_raw_tensors(path, device).unwrap());
        cache.lock().unwrap().insert(key, Arc::clone(&loaded));
        loaded
    }

    // ----------------------------------------------------------------------------------------
    // Tolerance judges (the rules of `golden/voice/tolerances.json`)
    // ----------------------------------------------------------------------------------------

    /// What a comparison measured: the worst absolute error, the rms error and the rms of the
    /// golden.
    #[derive(Clone, Copy, Debug)]
    struct Measured {
        max: f64,
        rms: f64,
        ref_rms: f64,
    }

    fn measure(what: &str, got: &[f32], want: &[f32]) -> Result<Measured, String> {
        if got.len() != want.len() {
            return Err(format!(
                "{what}: length {} != golden {}",
                got.len(),
                want.len()
            ));
        }
        let (mut max, mut sq, mut refsq) = (0.0_f64, 0.0_f64, 0.0_f64);
        for (i, (&c, &g)) in got.iter().zip(want).enumerate() {
            let d = f64::from(c) - f64::from(g);
            if d.is_nan() {
                return Err(format!("{what}: NaN at [{i}] (got {c}, golden {g})"));
            }
            max = max.max(d.abs());
            sq += d * d;
            refsq += f64::from(g) * f64::from(g);
        }
        let n = got.len().max(1) as f64;
        Ok(Measured {
            max,
            rms: (sq / n).sqrt(),
            ref_rms: (refsq / n).sqrt(),
        })
    }

    /// Per-tensor `candle_tol` of a unit case: `max|C-G| <= max_abs && rms(C-G) <= rms`.
    fn unit_tol(fx: &Fixtures, name: &str) -> (f64, f64) {
        let c = &tolerances(fx)["tensors"][format!("unit_cases/{name}")]["candle_tol"];
        (
            c["max_abs"]
                .as_f64()
                .unwrap_or_else(|| panic!("no tolerance for {name}")),
            c["rms"].as_f64().unwrap(),
        )
    }

    /// Judges against a unit-case golden; the returned ratios (measured / allowed) are the margin.
    fn judge_unit(
        fx: &Fixtures,
        name: &str,
        got: &Tensor,
        want: &Tensor,
    ) -> Result<(f64, f64), String> {
        let (max_abs, rms_tol) = unit_tol(fx, name);
        let (g, w) = (host(got), host(want));
        if got.dims() != want.dims() {
            return Err(format!(
                "{name}: shape {:?} != golden {:?}",
                got.dims(),
                want.dims()
            ));
        }
        let m = measure(name, &g, &w)?;
        if m.max > max_abs || m.rms > rms_tol {
            return Err(format!(
                "{name}: max|C-G| = {:.3e} (tol {max_abs:.3e}), rms = {:.3e} (tol {rms_tol:.3e})",
                m.max, m.rms
            ));
        }
        Ok((m.max / max_abs, m.rms / rms_tol))
    }

    /// Collects verdicts so that a failing gate reports every violation and the worst margins.
    #[derive(Default)]
    struct Board {
        failures: Vec<String>,
        judged: usize,
        worst_max: (f64, String),
        worst_rms: (f64, String),
    }

    impl Board {
        fn record(&mut self, name: &str, verdict: Result<(f64, f64), String>) {
            self.judged += 1;
            match verdict {
                Ok((rm, rr)) => {
                    if rm > self.worst_max.0 {
                        self.worst_max = (rm, name.to_string());
                    }
                    if rr > self.worst_rms.0 {
                        self.worst_rms = (rr, name.to_string());
                    }
                }
                Err(e) => self.failures.push(e),
            }
        }

        fn finish(&self, what: &str, expected: usize) {
            eprintln!(
                "{what}: {} tensors judged, worst max_abs ratio {:.3} ({}), worst rms ratio {:.3} \
                 ({})",
                self.judged, self.worst_max.0, self.worst_max.1, self.worst_rms.0, self.worst_rms.1
            );
            assert!(
                self.failures.is_empty(),
                "{} violations:\n{}",
                self.failures.len(),
                self.failures.join("\n")
            );
            assert_eq!(self.judged, expected, "{what}: number of judged tensors");
        }
    }

    // ----------------------------------------------------------------------------------------
    // The real packs
    // ----------------------------------------------------------------------------------------

    /// The models of the goldens: tag, pack directory.
    fn packs(fx: &Fixtures) -> [(&'static str, PathBuf); 3] {
        let m = &fx.models;
        [
            (
                "0.6b",
                m.join("voice-0.6b").join("qwen3-asr-0.6b-a4e8d4-g64"),
            ),
            ("pro", m.join("voice-pro-1.7b").join("pro-1.7b-a4e8d4-g64")),
            ("pro-lora", m.join("voice-pro-1.7b+acoustic-lora")),
        ]
    }

    /// Loads the audio tower of a pack on `device`.
    fn load_tower(pack: &Path, device: &Device) -> AudioTower {
        let cfg: VoiceModelConfig = serde_json::from_slice(
            &fs::read(pack.join("voice_config.json")).expect("voice_config.json"),
        )
        .unwrap();
        let mut raw = load_raw_tensors(&pack.join("model.safetensors"), device).unwrap();
        raw.retain(|k, _| k.starts_with("audio_tower."));
        let mut loaded =
            audio_lora::load_audio_overlays(pack, activation_dtype(device), device).unwrap();
        let tower = AudioTower::load(&mut raw, &mut loaded.overlays, &cfg).unwrap();
        assert!(
            raw.is_empty(),
            "audio tensors nobody took: {:?}",
            raw.keys().collect::<Vec<_>>()
        );
        assert!(
            loaded.overlays.is_empty(),
            "overlays nobody took: {:?}",
            loaded.overlays.keys().collect::<Vec<_>>()
        );
        tower
    }

    /// The tower of a pack on `device`, loaded once per pack and device.
    fn tower(pack: &Path, device: &Device) -> Arc<AudioTower> {
        static CACHE: OnceLock<Mutex<HashMap<(PathBuf, &'static str), Arc<AudioTower>>>> =
            OnceLock::new();
        let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
        let key = (pack.to_path_buf(), device_name(device));
        if let Some(hit) = cache.lock().unwrap().get(&key) {
            return Arc::clone(hit);
        }
        let tower = Arc::new(load_tower(pack, device));
        cache.lock().unwrap().insert(key, Arc::clone(&tower));
        tower
    }

    fn to_act(t: &Tensor, tower: &AudioTower) -> Tensor {
        t.to_dtype(tower.dtype()).unwrap()
    }

    /// The `q`, `k` and `v` projections of a layer as three separate matrices (a copy of the
    /// fused rows when the layer runs them as one product).
    fn split_qkv(layer: &EncoderLayer, dim: usize) -> [Linear; 3] {
        match &layer.qkv {
            QkvProjections::Split(parts) => {
                let [q, k, v] = &**parts;
                [q.base.clone(), k.base.clone(), v.base.clone()]
            }
            QkvProjections::Fused { proj, .. } => split_qkv_of(proj, dim),
        }
    }

    /// The three row blocks of a fused `[3 * dim, in]` projection.
    fn split_qkv_of(proj: &Linear, dim: usize) -> [Linear; 3] {
        std::array::from_fn(|i| match proj {
            Linear::Affine { w, .. } => Linear::Affine {
                w: w.narrow_rows(i * dim, dim).unwrap(),
                bias: None,
            },
            Linear::Dense { weight_t, .. } => Linear::Dense {
                weight_t: weight_t
                    .narrow(1, i * dim, dim)
                    .unwrap()
                    .contiguous()
                    .unwrap(),
                bias: None,
            },
        })
    }

    // ----------------------------------------------------------------------------------------
    // V1.2: the `conv.*`, `enc.*` and `encode.*` unit cases
    // ----------------------------------------------------------------------------------------

    #[test]
    fn conv_unit_cases_match_the_real_engine() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in devices() {
            let unit = load_file(
                &fx.voice.join("real_engine/unit_cases.safetensors"),
                &device,
            );
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue; // the golden has no separate conv set: the stages are the Pro ones
                }
                let tower = tower(&pack, &device);
                let mut board = Board::default();
                let mut x = to_act(&unit[&format!("conv.{tag}.in")], &tower);
                for stage in 0..3 {
                    let (pre, post) = tower.conv_stage(stage, &x).unwrap();
                    for (suffix, got) in [("_pre", &pre), ("", &post)] {
                        let name = format!("conv.{tag}.c{}{suffix}", stage + 1);
                        let verdict = judge_unit(fx, &name, got, &unit[&name]);
                        board.record(&name, verdict);
                    }
                    x = post;
                }
                board.finish(&format!("conv {tag} on {}", device_name(&device)), 6);
            }
        }
    }

    #[test]
    fn encoder_layer_unit_cases_match_the_real_engine() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let layers = [
            ("0.6b", vec![0usize, 9, 17]),
            ("pro", vec![0, 12, 23]),
            ("pro-lora", vec![16, 20, 23]),
        ];
        for device in devices() {
            let unit = load_file(
                &fx.voice.join("real_engine/unit_cases.safetensors"),
                &device,
            );
            for ((tag, pack), (tag2, layer_list)) in packs(fx).into_iter().zip(layers.clone()) {
                assert_eq!(tag, tag2);
                let tower = tower(&pack, &device);
                let x = to_act(&unit[&format!("enc.{tag}.x")], &tower);
                let single = to_act(&unit[&format!("enc.{tag}.x_single")], &tower);
                let mask = to_act(&unit[&format!("enc.{tag}.mask")], &tower);
                let mut board = Board::default();
                let ((), ran, allowed) = fused_during(&device, || {
                    for &li in &layer_list {
                        for (kind, input, m) in
                            [("single", &single, None), ("masked", &x, Some(&mask))]
                        {
                            let (attn_h, out) = tower.encoder_layer(li, input, m).unwrap();
                            for (what, got) in [("attn_h", &attn_h), ("out", &out)] {
                                let name = format!("enc.{tag}.l{li}.{kind}.{what}");
                                let verdict = judge_unit(fx, &name, got, &unit[&name]);
                                board.record(&name, verdict);
                            }
                        }
                    }
                });
                board.finish(
                    &format!("encoder layers {tag} on {}", device_name(&device)),
                    12,
                );
                // the inputs have the rows of one and of two windows (104 and 208): the fused
                // kernels that cover so many rows are the ones of the neural accelerators
                assert_tower_fused(
                    &format!("encoder layers {tag} on {}", device_name(&device)),
                    &device,
                    tag != "pro-lora" && has_accelerators(&device),
                    (ran, allowed),
                );
            }
        }
    }

    const ENCODE_LENGTHS: [usize; 13] =
        [1, 7, 50, 99, 100, 101, 199, 250, 799, 800, 801, 1000, 1500];
    /// The feature rows of those mel lengths (`ARCHITECTURE.md` 4.1).
    const ENCODE_ROWS: [usize; 13] = [1, 1, 7, 13, 13, 14, 26, 33, 104, 104, 105, 130, 195];

    #[test]
    fn whole_tower_unit_cases_match_the_real_engine() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in devices() {
            let unit = load_file(
                &fx.voice.join("real_engine/unit_cases.safetensors"),
                &device,
            );
            for (tag, pack) in packs(fx) {
                let tower = tower(&pack, &device);
                let mut board = Board::default();
                let ((), ran, allowed) = fused_during(&device, || {
                    for (&t, &rows) in ENCODE_LENGTHS.iter().zip(&ENCODE_ROWS) {
                        let mel = &unit[&format!("encode.mel_T{t}")];
                        let got = tower.encode(mel).unwrap();
                        assert_eq!(got.dims(), [rows, tower.output_dim()], "T = {t}");
                        assert_eq!(got.dtype(), tower.dtype());
                        let name = format!("encode.{tag}.T{t}");
                        let verdict = judge_unit(fx, &name, &got, &unit[&name]);
                        board.record(&name, verdict);
                    }
                });
                board.finish(
                    &format!("whole tower {tag} on {}", device_name(&device)),
                    ENCODE_LENGTHS.len(),
                );
                eprintln!(
                    "fused products of the whole tower {tag} on {}: {ran:?}",
                    device_name(&device)
                );
                assert_tower_fused(
                    &format!("whole tower {tag} on {}", device_name(&device)),
                    &device,
                    tag != "pro-lora",
                    (ran, allowed),
                );
            }
        }
    }

    #[test]
    fn audio_projections_and_norms_match_the_real_engine() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in devices() {
            let unit = load_file(
                &fx.voice.join("real_engine/unit_cases.safetensors"),
                &device,
            );
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue;
                }
                let tower = tower(&pack, &device);
                let mut board = Board::default();
                // The quantized matmuls with the real weights, without bias and overlays.
                let q0 = &split_qkv(&tower.layers[0], tower.cfg.d_model)[0];
                let linears: [(&str, &Linear, &[usize]); 4] = [
                    ("audio_conv_out", &tower.conv_out.base, &[1, 7, 26]),
                    ("audio_l0_q", q0, &[1, 104]),
                    ("audio_l0_fc1", &tower.layers[0].fc1.base, &[1, 104]),
                    ("audio_l0_fc2", &tower.layers[0].fc2.base, &[104]),
                ];
                for (name, lin, ms) in linears {
                    for &m in ms {
                        let x = to_act(&unit[&format!("qmm.{tag}.{name}.x_M{m}")], &tower);
                        let got = lin.forward(&x).unwrap();
                        let key = format!("qmm.{tag}.{name}.out_M{m}");
                        let verdict = judge_unit(fx, &key, &got, &unit[&key]);
                        board.record(&key, verdict);
                    }
                }
                // ln_post
                let x = to_act(&unit[&format!("norm.{tag}.ln_x")], &tower);
                let got = layer_norm(&x, &tower.ln_post_w, Some(&tower.ln_post_b), LAYER_NORM_EPS)
                    .unwrap();
                let key = format!("norm.{tag}.ln_out");
                let verdict = judge_unit(fx, &key, &got, &unit[&key]);
                board.record(&key, verdict);
                board.finish(
                    &format!("projections {tag} on {}", device_name(&device)),
                    3 + 2 + 2 + 1 + 1,
                );
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // V1.3 / V1.4: the 13 real clips, `audio.hidden_in` and `audio.proj_out`
    // ----------------------------------------------------------------------------------------

    const CLIPS: [&str; 13] = [
        "mixed_codeswitch_01",
        "mixed_codeswitch_02",
        "noise_only_pink",
        "zh_daily_01",
        "zh_daily_01_noisy_10dB",
        "zh_daily_02",
        "zh_fast_rate",
        "zh_long_15s",
        "zh_numbers_itn",
        "zh_short_1s",
        "zh_taiwan_voice",
        "zh_tech_01",
        "zh_tech_02",
    ];

    /// The `real_data` rule: `max|C-G| <= max_abs` and `rms(C-G) <= rel_rms * rms(G)`.
    fn judge_real(
        fx: &Fixtures,
        tag: &str,
        what: &str,
        clip: &str,
        got: &Tensor,
        want: &Tensor,
    ) -> Result<(f64, f64), String> {
        let c = &tolerances(fx)["real_data"][tag]["candle_tol"][format!("audio.{what}")];
        let (max_abs, rel_rms) = (
            c["max_abs"].as_f64().unwrap(),
            c["rel_rms"].as_f64().unwrap(),
        );
        let label = format!("{tag}/{clip}.audio.{what}");
        if got.dims() != want.dims() {
            return Err(format!(
                "{label}: shape {:?} != golden {:?}",
                got.dims(),
                want.dims()
            ));
        }
        let m = measure(&label, &host(got), &host(want))?;
        let rms_tol = rel_rms * m.ref_rms;
        if m.max > max_abs || m.rms > rms_tol {
            return Err(format!(
                "{label}: max|C-G| = {:.3e} (tol {max_abs:.3e}), rms = {:.3e} (tol {rms_tol:.3e}; \
                 rel {:.3e} of {:.3e})",
                m.max,
                m.rms,
                m.rms / m.ref_rms,
                m.ref_rms
            ));
        }
        Ok((m.max / max_abs, m.rms / rms_tol))
    }

    /// Runs the 13 clips of one model through `features(clip, mel)` and judges both tensors.
    fn judge_clips(
        fx: &Fixtures,
        tag: &str,
        device: &Device,
        what: &str,
        features: impl Fn(&str, &Tensor) -> (Tensor, Tensor),
    ) {
        let asr = load_file(
            &fx.voice.join(format!("real_engine/asr_{tag}.safetensors")),
            device,
        );
        let mels = load_file(&fx.voice.join("real_engine/mel.safetensors"), device);
        let mut board = Board::default();
        for clip in CLIPS {
            let mel = &mels[&format!("{clip}.mel")];
            let (hidden, proj) = features(clip, mel);
            for (name, got) in [("hidden_in", &hidden), ("proj_out", &proj)] {
                let want = &asr[&format!("{clip}.audio.{name}")];
                let verdict = judge_real(fx, tag, name, clip, got, want);
                board.record(&format!("{tag}/{clip}.{name}"), verdict);
            }
        }
        board.finish(
            &format!("{what} {tag} on {}", device_name(device)),
            2 * CLIPS.len(),
        );
    }

    #[test]
    fn real_clips_match_the_real_engine_from_the_golden_mel() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in devices() {
            for (tag, pack) in packs(fx) {
                let tower = tower(&pack, &device);
                judge_clips(fx, tag, &device, "real clips (golden mel)", |_, mel| {
                    let FrontEnd { hidden, win_cnn } = tower.front_end(mel).unwrap();
                    let proj = tower.encode_hidden(&hidden, win_cnn).unwrap();
                    (hidden, proj)
                });
            }
        }
    }

    /// The whole chain from the samples: wav, 200 ms of zeros, host log-mel, tower.
    #[test]
    fn real_clips_match_the_real_engine_from_the_samples() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in devices() {
            for (tag, pack) in packs(fx) {
                let tower = tower(&pack, &device);
                judge_clips(
                    fx,
                    tag,
                    &device,
                    "real clips (host mel)",
                    |clip, golden_mel| {
                        let mut pcm = read_wav(&fx.audio.join(format!("{clip}.wav")));
                        pcm.extend(std::iter::repeat_n(0.0, 3200));
                        let mel = host_log_mel(&pcm);
                        let t = mel_tensor(&mel, tower.device()).unwrap();
                        assert_eq!(t.dims(), golden_mel.dims(), "{clip}: mel frames");
                        let FrontEnd { hidden, win_cnn } = tower.front_end(&t).unwrap();
                        let proj = tower.encode_hidden(&hidden, win_cnn).unwrap();
                        (hidden, proj)
                    },
                );
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // The window cache against the streaming goldens (no tensors: the decision logic only)
    // ----------------------------------------------------------------------------------------

    /// Applies one `encode_audio_cached` call to a bare state, as `encode_cached` does.
    fn replay_call(state: &mut CacheState, feat_len: usize, mel_max: f32) -> CacheAction {
        let action = state.step(feat_len, mel_max, 800);
        if let Some(windows) = action.stored_windows() {
            state.store(windows, mel_max);
        }
        action
    }

    /// The `(cached_full_windows, cached_mel_max, cached_feats_rows)` of a golden cache record.
    fn golden_cache(record: &Value) -> (usize, f32, Option<usize>) {
        (
            record["cached_full_windows"].as_u64().unwrap() as usize,
            record["cached_mel_max"].as_f64().unwrap() as f32,
            record["cached_feats_rows"].as_u64().map(|v| v as usize),
        )
    }

    #[test]
    fn cache_decisions_replay_the_streaming_goldens() {
        let Some(fx) = fixtures() else {
            return;
        };
        for tag in ["0.6b", "pro"] {
            let golden = read_json(
                &fx.voice
                    .join(format!("real_engine/streaming_{tag}_zh_long_15s.json")),
            );
            let previews = golden["previews"].as_array().unwrap();
            assert_eq!(previews.len(), 59);
            let mut state = CacheState::default();
            let mut actions = Vec::new();
            for (i, p) in previews.iter().enumerate() {
                let call = &p["stream_call"];
                let feat_len = call["mel_frames"].as_u64().unwrap() as usize;
                let mel_max = call["mel_max"].as_f64().unwrap() as f32;
                // The state before the call is the state after the previous one.
                let (windows, mel_before, rows) = golden_cache(&call["cache_before"]);
                assert_eq!(
                    (state.windows(), state.mel_max()),
                    (windows, mel_before),
                    "{tag} #{i} before"
                );
                assert_eq!(rows, (windows > 0).then_some(windows * 104));
                actions.push(replay_call(&mut state, feat_len, mel_max));
                let (windows, mel_after, rows) = golden_cache(&call["cache_after"]);
                assert_eq!(
                    (state.windows(), state.mel_max()),
                    (windows, mel_after),
                    "{tag} preview #{i} (feat_len {feat_len}, mel_max {mel_max}) after"
                );
                assert_eq!(rows, (windows > 0).then_some(windows * 104));
            }
            // The first finished window appears at preview 31, the loudness shift of 0.0588 at
            // preview 32 rebuilds the cache, the later shifts of 0.0348 keep it.
            assert!(
                actions[..31].iter().all(|a| *a == CacheAction::Plain),
                "{tag}"
            );
            assert_eq!(actions[31], CacheAction::Cold { windows: 1 }, "{tag}");
            assert_eq!(actions[32], CacheAction::Cold { windows: 1 }, "{tag}");
            for (i, a) in actions.iter().enumerate().skip(33) {
                assert_eq!(
                    *a,
                    CacheAction::Tail {
                        start_mel: 800,
                        extend_to: None
                    },
                    "{tag} #{i}"
                );
            }
            // The final flush continues from the state of the last preview (cache hit on the
            // first window, mel_max stays) ...
            let fin = &golden["final"];
            let (windows, mel_before, _) = golden_cache(&fin["cache_before_final"]);
            assert_eq!(
                (state.windows(), state.mel_max()),
                (windows, mel_before),
                "{tag}"
            );
            let call = &fin["stream_call"];
            let feat_len = call["mel_frames"].as_u64().unwrap() as usize;
            replay_call(
                &mut state,
                feat_len,
                call["mel_max"].as_f64().unwrap() as f32,
            );
            let (windows, mel_after, _) = golden_cache(&call["cache_after"]);
            assert_eq!(
                (state.windows(), state.mel_max()),
                (windows, mel_after),
                "{tag} final"
            );
            // ... and a fresh cache builds the first window at the final loudness.
            let call = &fin["fresh_cache_stream_call"];
            let mut fresh = CacheState::default();
            let action = replay_call(
                &mut fresh,
                call["mel_frames"].as_u64().unwrap() as usize,
                call["mel_max"].as_f64().unwrap() as f32,
            );
            assert_eq!(action, CacheAction::Cold { windows: 1 }, "{tag}");
            let (windows, mel_after, _) = golden_cache(&call["cache_after"]);
            assert_eq!(
                (fresh.windows(), fresh.mel_max()),
                (windows, mel_after),
                "{tag} fresh"
            );
        }
    }

    #[test]
    fn cache_rules_follow_the_reference_device() {
        let step = |s: &mut CacheState, t, m| replay_call(s, t, m);
        let mut s = CacheState::default();
        // 801 frames hold no finished window, 802 hold the first.
        assert_eq!(step(&mut s, 801, 1.0), CacheAction::Plain);
        assert_eq!((s.windows(), s.mel_max()), (0, 0.0));
        assert_eq!(step(&mut s, 802, 1.0), CacheAction::Cold { windows: 1 });
        assert_eq!((s.windows(), s.mel_max()), (1, 1.0));
        // A hit keeps the stored loudness, even when the call is a little louder.
        assert_eq!(
            step(&mut s, 900, 1.046_875),
            CacheAction::Tail {
                start_mel: 800,
                extend_to: None
            }
        );
        assert_eq!(s.mel_max(), 1.0);
        // The shift must exceed 0.05 strictly: 0.0625 rebuilds, an exact 0.05 would not.
        let mut edge = CacheState::default();
        edge.store(1, 0.0);
        assert!(matches!(
            edge.step(900, 0.05, 800),
            CacheAction::Tail { .. }
        ));
        edge.store(1, 0.0);
        assert!(matches!(
            edge.step(900, 0.0625, 800),
            CacheAction::Cold { .. }
        ));
        // A second window extends the cache and refreshes the loudness.
        assert_eq!(
            step(&mut s, 1602, 1.01),
            CacheAction::Tail {
                start_mel: 800,
                extend_to: Some(2)
            }
        );
        assert_eq!((s.windows(), s.mel_max()), (2, 1.01));
        // A shorter mel (a new utterance on the same cache) drops the windows it cannot reuse.
        assert_eq!(step(&mut s, 900, 1.01), CacheAction::Cold { windows: 1 });
        assert_eq!(s.windows(), 1);
        // Below 802 frames nothing is cached and the windows go, the loudness stays.
        assert_eq!(step(&mut s, 100, 0.2), CacheAction::Plain);
        assert_eq!((s.windows(), s.mel_max()), (0, 1.01));
    }

    // ----------------------------------------------------------------------------------------
    // The cached tower against the real clip: structure of the reuse
    // ----------------------------------------------------------------------------------------

    #[test]
    fn cached_encoding_reuses_finished_windows_on_the_real_clip() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let golden = read_json(&fx.voice.join("real_engine/streaming_0.6b_zh_long_15s.json"));
        let previews = golden["previews"].as_array().unwrap();
        let mut pcm = read_wav(&fx.audio.join("zh_long_15s.wav"));
        let pack = &packs(fx)[0].1;
        for device in devices() {
            let tower = tower(pack, &device);
            let mut cache = AudioWindowCache::default();
            // The CPU replays the calls around every state change (a subsequence of the calls is
            // a valid call sequence), the GPU all of them.
            let on_cpu = [0, 30, 31, 32, 33, 34, 49, 58];
            let mut worst = 0.0_f64;
            for (i, p) in previews.iter().enumerate() {
                if device.is_cpu() && !on_cpu.contains(&i) {
                    continue;
                }
                let active = p["active_samples"].as_u64().unwrap() as usize;
                let mel = host_log_mel(&pcm[..active]);
                let t = mel_tensor(&mel, tower.device()).unwrap();
                let golden_max = p["stream_call"]["mel_max"].as_f64().unwrap() as f32;
                assert!((mel.log10_max - golden_max).abs() < 1e-5, "#{i}: mel_max");
                let before = cache.state();
                let before_rows = cache.features().cloned();
                let got = tower.encode_cached(&t, mel.log10_max, &mut cache).unwrap();
                let cold = tower.encode(&t).unwrap();
                assert_eq!(got.dims(), cold.dims(), "#{i}");
                let rows = got.dim(0).unwrap();
                let mut probe = before;
                let action = probe.step(mel.n_frames, mel.log10_max, 800);
                match action {
                    CacheAction::Plain | CacheAction::Cold { .. } => {
                        // a plain or cold encode IS the cold encode
                        assert_eq!(host(&got), host(&cold), "#{i} {action:?}");
                    }
                    CacheAction::Tail { start_mel, .. } => {
                        // the cached windows are reused verbatim ...
                        let kept = before.windows() * 104;
                        let want = host(&before_rows.expect("cached rows"));
                        assert_eq!(host(&got.narrow(0, 0, kept).unwrap()), want, "#{i}");
                        // ... and the tail is the encoding of the tail mel
                        let tail = t.narrow(1, start_mel, mel.n_frames - start_mel).unwrap();
                        let want_tail = host(&tower.encode(&tail).unwrap());
                        let got_tail = host(&got.narrow(0, kept, rows - kept).unwrap());
                        assert_eq!(got_tail, want_tail, "#{i}");
                    }
                    CacheAction::Hit => unreachable!(),
                }
                let m = measure(&format!("#{i}"), &host(&got), &host(&cold)).unwrap();
                let rel = m.rms / m.ref_rms;
                // Exact up to rounding when the cached windows were stored at the loudness of
                // this call and the tail ends on a chunk boundary: then every row is a function
                // of the same mel frames in the same chunking.
                let aligned = matches!(action, CacheAction::Tail { start_mel, .. }
                    if (mel.n_frames - start_mel).is_multiple_of(100)
                        && (mel.log10_max - before.mel_max()).abs() < 1e-5);
                if aligned {
                    let tol = if device.is_cpu() { 1e-5 } else { 5e-3 };
                    assert!(rel < tol, "#{i} {action:?}: relative rms {rel:.3e}");
                }
                worst = worst.max(rel);
                assert_eq!(
                    cache.features().map(|f| f.dim(0).unwrap()),
                    (cache.state().windows() > 0).then_some(cache.state().windows() * 104),
                    "#{i}"
                );
            }
            eprintln!(
                "cached vs cold encode of the streaming previews on {}: worst relative rms \
                 {worst:.3e}",
                device_name(&device)
            );
            // Otherwise the reference device is only approximately cache-invariant, and so is
            // this one: a tail shorter than one chunk is encoded unpadded (its last rows see the
            // convolution zero padding instead of the activations of padded zeros: 4e-2 on the
            // call that follows a rebuild at 875 frames) and cached rows keep the normalization
            // floor of their call (a loudness shift below 0.05 is accepted by design: 3e-3).
            assert!(worst < 8e-2, "{worst}");
            cache.reset();
            assert_eq!(cache.state(), CacheState::default());
            assert!(cache.features().is_none());
        }
        pcm.clear();
    }

    // ----------------------------------------------------------------------------------------
    // A tiny tower with synthetic weights: no fixtures, every device
    // ----------------------------------------------------------------------------------------

    /// Deterministic values in `[-scale, scale]` (xorshift).
    fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }

    fn f16_tensor(data: &[f32], shape: &[usize], device: &Device) -> Tensor {
        Tensor::from_slice(data, shape, &Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F16)?.to_device(device))
            .unwrap()
    }

    /// The configuration of the tiny tower: 64-wide, 2 heads, 2 layers, 8 conv channels, 48
    /// output features; `bits` 16 = dense weights, else affine of that width (groups of 32).
    fn tiny_config(bits: i32) -> VoiceModelConfig {
        serde_json::from_value(serde_json::json!({
            "format": "chime-qwen3-asr-mlx-v1",
            "quantization": {"mode": "affine", "group_size": 32, "audio_bits": bits,
                             "embed_bits": 8, "decoder_bits": 4},
            "eos_token_ids": [1],
            "audio": {"num_mel_bins": 128, "d_model": 64, "downsample_hidden_size": 8,
                      "encoder_attention_heads": 2, "encoder_ffn_dim": 96, "encoder_layers": 2,
                      "max_source_positions": 1500, "n_window": 50, "n_window_infer": 800,
                      "output_dim": 48},
            "text": {"vocab_size": 16, "hidden_size": 48, "intermediate_size": 96,
                     "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
                     "head_dim": 8, "rms_norm_eps": 1e-6, "rope_theta": 1e6}
        }))
        .unwrap()
    }

    /// Inserts `{prefix}.weight` (+ `.scales` / `.biases` when `bits < 16`) and the bias, quantized
    /// in groups of 32.
    fn put_linear(
        raw: &mut RawTensors,
        prefix: &str,
        (n, k): (usize, usize),
        bits: i32,
        bias: bool,
        seed: u64,
        device: &Device,
    ) {
        put_linear_group(raw, prefix, (n, k), (bits, 32), bias, seed, device);
    }

    /// [`put_linear`] with the quantization `(bits, group size)` of the caller (the shipped packs
    /// use groups of 64).
    fn put_linear_group(
        raw: &mut RawTensors,
        prefix: &str,
        (n, k): (usize, usize),
        (bits, group): (i32, usize),
        bias: bool,
        seed: u64,
        device: &Device,
    ) {
        let w = Tensor::from_slice(
            &noise(n * k, seed, 1.5 / (k as f32).sqrt()),
            (n, k),
            &Device::Cpu,
        )
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
        if bits < 16 {
            let q = AffineQTensor::quantize(&w, bits as usize, group).unwrap();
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
        } else {
            raw.insert(format!("{prefix}.weight"), w.to_device(device).unwrap());
        }
        if bias {
            raw.insert(
                format!("{prefix}.bias"),
                f16_tensor(&noise(n, seed + 1, 0.1), &[n], device),
            );
        }
    }

    /// The tensors of a tiny tower (weights quantized when `bits < 16`).
    fn tiny_raw(bits: i32, device: &Device) -> RawTensors {
        let mut raw = RawTensors::new();
        let mut cin = 1;
        for stage in 1..=3 {
            let p = format!("audio_tower.conv2d{stage}");
            raw.insert(
                format!("{p}.weight"),
                f16_tensor(
                    &noise(8 * 9 * cin, 10 + stage, 1.2 / ((9 * cin) as f32).sqrt()),
                    &[8, 3, 3, cin],
                    device,
                ),
            );
            raw.insert(
                format!("{p}.bias"),
                f16_tensor(&noise(8, 20 + stage, 0.2), &[8], device),
            );
            cin = 8;
        }
        put_linear(
            &mut raw,
            "audio_tower.conv_out",
            (64, 128),
            bits,
            false,
            30,
            device,
        );
        for l in 0..2u64 {
            let p = format!("audio_tower.layers.{l}");
            for (j, name) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                .iter()
                .enumerate()
            {
                put_linear(
                    &mut raw,
                    &format!("{p}.self_attn.{name}"),
                    (64, 64),
                    bits,
                    true,
                    100 + 10 * l + j as u64,
                    device,
                );
            }
            put_linear(
                &mut raw,
                &format!("{p}.fc1"),
                (96, 64),
                bits,
                true,
                150 + l,
                device,
            );
            put_linear(
                &mut raw,
                &format!("{p}.fc2"),
                (64, 96),
                bits,
                true,
                160 + l,
                device,
            );
            for (j, name) in ["self_attn_layer_norm", "final_layer_norm"]
                .iter()
                .enumerate()
            {
                let w: Vec<f32> = noise(64, 200 + 2 * l + j as u64, 0.2)
                    .iter()
                    .map(|v| 1.0 + v)
                    .collect();
                raw.insert(format!("{p}.{name}.weight"), f16_tensor(&w, &[64], device));
                raw.insert(
                    format!("{p}.{name}.bias"),
                    f16_tensor(&noise(64, 210 + 2 * l + j as u64, 0.1), &[64], device),
                );
            }
        }
        raw.insert(
            "audio_tower.ln_post.weight".into(),
            f16_tensor(&vec![1.0; 64], &[64], device),
        );
        raw.insert(
            "audio_tower.ln_post.bias".into(),
            f16_tensor(&noise(64, 230, 0.1), &[64], device),
        );
        put_linear(
            &mut raw,
            "audio_tower.proj1",
            (64, 64),
            16,
            true,
            240,
            device,
        );
        put_linear(
            &mut raw,
            "audio_tower.proj2",
            (48, 64),
            16,
            true,
            250,
            device,
        );
        raw
    }

    fn tiny_tower(bits: i32, device: &Device) -> AudioTower {
        let mut raw = tiny_raw(bits, device);
        AudioTower::load(&mut raw, &mut OverlayMap::new(), &tiny_config(bits)).unwrap()
    }

    /// A mel whose frame `f` does not depend on the number of frames: prefixes agree.
    fn synth_mel(frames: usize, device: &Device) -> Tensor {
        let data: Vec<f32> = (0..128)
            .flat_map(|b| {
                (0..frames).map(move |f| 0.3 + 0.4 * (0.021 * f as f32 + 0.17 * b as f32).sin())
            })
            .collect();
        Tensor::from_slice(&data, (128, frames), device).unwrap()
    }

    /// Largest and relative-rms difference of two tensors.
    fn gap(a: &Tensor, b: &Tensor) -> (f64, f64) {
        let m = measure("gap", &host(a), &host(b)).unwrap();
        (m.max, m.rms / m.ref_rms.max(1e-12))
    }

    /// Relative-rms bound between two computations of one tensor: tight on the CPU (`f32`),
    /// `f16` noise on a GPU.
    fn same_math(device: &Device) -> f64 {
        if device.is_cpu() { 1e-5 } else { 1.5e-2 }
    }

    #[test]
    fn tiny_tower_row_counts_follow_the_chunk_and_window_rules() {
        let _serial = serial();
        for device in devices() {
            for bits in [16, 4] {
                let tower = tiny_tower(bits, &device);
                for (&t, &rows) in ENCODE_LENGTHS.iter().zip(&ENCODE_ROWS) {
                    let out = tower.encode(&synth_mel(t, &device)).unwrap();
                    assert_eq!(
                        (out.dims(), out.dtype(), out.device().same_device(&device)),
                        (&[rows, 48][..], tower.dtype(), true),
                        "{bits} bits, T = {t}"
                    );
                    let v = host(&out);
                    assert!(v.iter().all(|x| x.is_finite()), "{bits} bits, T = {t}");
                    assert!(
                        v.iter().any(|x| x.abs() > 1e-3),
                        "{bits} bits, T = {t}: all zero"
                    );
                }
            }
        }
    }

    #[test]
    fn attention_windows_are_independent_of_each_other_and_of_the_padding() {
        let _serial = serial();
        for device in devices() {
            for bits in [16, 4] {
                let tower = tiny_tower(bits, &device);
                // 1000 frames: 104 + 26 rows; 1500: 104 + 91 (13 padded); 1700: 104 + 104 + 13.
                for t in [801, 1000, 1500, 1700, 2400] {
                    let mel = synth_mel(t, &device);
                    let FrontEnd { hidden, win_cnn } = tower.front_end(&mel).unwrap();
                    assert_eq!(win_cnn, 104);
                    let rows = hidden.dim(0).unwrap();
                    let all = tower.encode_hidden(&hidden, win_cnn).unwrap();
                    for start in (0..rows).step_by(104) {
                        let len = (rows - start).min(104);
                        // a window on its own: one batch row, no padding, no mask
                        let alone = tower
                            .encode_hidden(&hidden.narrow(0, start, len).unwrap(), win_cnn)
                            .unwrap();
                        let (max, rel) = gap(&all.narrow(0, start, len).unwrap(), &alone);
                        assert!(
                            rel < same_math(&device),
                            "{bits} bits, T {t}, window at {start}: max {max:.3e} rel {rel:.3e}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn a_single_short_utterance_is_one_unmasked_window() {
        let _serial = serial();
        for device in devices() {
            let tower = tiny_tower(4, &device);
            // 50 frames: one chunk, 7 rows, window size 7 * 8 = 56 >= 7.
            let FrontEnd { hidden, win_cnn } = tower.front_end(&synth_mel(50, &device)).unwrap();
            assert_eq!((hidden.dims(), win_cnn), (&[7, 64][..], 56));
            // 101 frames: 13 + 1 rows over two chunks, window 104.
            let FrontEnd { hidden, win_cnn } = tower.front_end(&synth_mel(101, &device)).unwrap();
            assert_eq!((hidden.dims(), win_cnn), (&[14, 64][..], 104));
        }
    }

    #[test]
    fn tiny_tower_cached_encoding_equals_the_cold_encoding_at_constant_loudness() {
        let _serial = serial();
        for device in devices() {
            let tower = tiny_tower(4, &device);
            let mut cache = AudioWindowCache::default();
            // Frames that are multiples of 100 beyond the last window make cached and cold
            // chunkings coincide; the others differ only by the short-tail edge effect, which
            // this smooth synthetic input does not trigger beyond the f16 noise.
            for t in [
                100, 500, 801, 802, 850, 1000, 1500, 1602, 1700, 2400, 2402, 3000, 3100,
            ] {
                let mel = synth_mel(t, &device);
                let cold = tower.encode(&mel).unwrap();
                let got = tower.encode_cached(&mel, 1.0, &mut cache).unwrap();
                assert_eq!(got.dims(), cold.dims(), "T {t}");
                let (max, rel) = gap(&got, &cold);
                // the short-tail edge effect of the reference device (see the real-clip test)
                // stays small here: 8e-2 on a rough synthetic signal
                assert!(rel < 8e-2, "T {t}: max {max:.3e} rel {rel:.3e}");
                let windows = t.saturating_sub(2) / 800;
                assert_eq!(cache.state().windows(), windows, "T {t}");
                assert_eq!(
                    cache.features().map(|f| f.dim(0).unwrap()),
                    (windows > 0).then_some(windows * 104),
                    "T {t}"
                );
            }
            // a louder utterance drops the windows and rebuilds them at the new loudness
            let mel = synth_mel(2000, &device);
            tower.encode_cached(&mel, 1.2, &mut cache).unwrap();
            assert_eq!((cache.state().windows(), cache.state().mel_max()), (2, 1.2));
            cache.reset();
            assert_eq!(cache.state(), CacheState::default());
        }
    }

    /// Whether a work that should have run `products` residual products ran as many of them as the
    /// GPU can fuse: that many where it allows the fused residual add, none on the CPU and where it
    /// does not, and anything between when the answer changed during the work (see
    /// [`fused_during`]).
    fn residual_ran(device: &Device, ran: FusedCalls, allowed: [bool; 2], products: usize) -> bool {
        let fused = |allowed: bool| {
            if device.is_metal() && allowed {
                products
            } else {
                0
            }
        };
        (fused(allowed[1])..=fused(allowed[0])).contains(&ran.residual)
    }

    /// The call sites of the fused products of the tower, without model files: an encoder layer of
    /// quantized projections with widths that the fused kernels of every GPU cover (128 and 256)
    /// runs the GELU of its first feed-forward projection and its two residual adds inside the
    /// products and gives the features of the composed layer up to rounding, a projection that
    /// carries an adapter runs the composed code (and only that one), and the composed layer runs
    /// none. The composed layer gives the same features, so only the count tells that the layer
    /// reaches the fused ops.
    #[test]
    fn an_encoder_layer_runs_its_epilogues_inside_the_products() {
        let (d, ffn, heads) = (128usize, 256usize, 2usize);
        for device in devices() {
            let dtype = activation_dtype(&device);
            let spec = Some(QuantSpec::new(4, 64));
            let layer_raw = || {
                let mut raw = RawTensors::new();
                let p = "audio_tower.layers.0";
                for (j, name) in ["q_proj", "k_proj", "v_proj", "out_proj"]
                    .iter()
                    .enumerate()
                {
                    let prefix = format!("{p}.self_attn.{name}");
                    put_linear_group(
                        &mut raw,
                        &prefix,
                        (d, d),
                        (4, 64),
                        true,
                        100 + j as u64,
                        &device,
                    );
                }
                put_linear_group(
                    &mut raw,
                    &format!("{p}.fc1"),
                    (ffn, d),
                    (4, 64),
                    true,
                    150,
                    &device,
                );
                put_linear_group(
                    &mut raw,
                    &format!("{p}.fc2"),
                    (d, ffn),
                    (4, 64),
                    true,
                    160,
                    &device,
                );
                for (j, name) in ["self_attn_layer_norm", "final_layer_norm"]
                    .iter()
                    .enumerate()
                {
                    let w: Vec<f32> = noise(d, 200 + j as u64, 0.2)
                        .iter()
                        .map(|v| 1.0 + v)
                        .collect();
                    raw.insert(format!("{p}.{name}.weight"), f16_tensor(&w, &[d], &device));
                    raw.insert(
                        format!("{p}.{name}.bias"),
                        f16_tensor(&noise(d, 210 + j as u64, 0.1), &[d], &device),
                    );
                }
                raw
            };
            // a layer with an adapter (rank 2) on the projection `name`, or none
            let load = |adapter: Option<(&str, usize, usize)>| {
                let mut overlays = OverlayMap::new();
                if let Some((name, n_in, n_out)) = adapter {
                    let a = f16_tensor(&noise(2 * n_in, 21, 0.3), &[2, n_in], &device);
                    let b = f16_tensor(&noise(n_out * 2, 22, 0.3), &[n_out, 2], &device);
                    overlays.insert(
                        format!("audio_tower.layers.0.{name}"),
                        vec![LoraOverlay::from_raw(&a, &b, dtype).unwrap()],
                    );
                }
                EncoderLayer::load(&mut layer_raw(), &mut overlays, 0, spec, dtype).unwrap()
            };
            let fused = load(None);
            let mut composed = load(None);
            for lin in [&mut composed.out, &mut composed.fc1, &mut composed.fc2] {
                lin.fused = None;
            }
            let metal = usize::from(device.is_metal());
            for rows in [4usize, 8, 24] {
                let x = f16_tensor(&noise(rows * d, 9, 1.0), &[1, rows, d], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let name = device_name(&device);
                let (want, ran, _) =
                    fused_during(&device, || composed.forward(&x, None, heads).unwrap());
                assert_eq!(
                    ran,
                    FusedCalls::default(),
                    "{name} rows={rows}: the composed layer"
                );
                let (got, ran, allowed) =
                    fused_during(&device, || fused.forward(&x, None, heads).unwrap());
                assert!(
                    (ran.gelu, ran.norm_linear, ran.gate_up) == (metal, 0, 0)
                        && residual_ran(&device, ran, allowed, 2),
                    "{name} rows={rows}: ran {ran:?}, expected one fused GELU and two residual \
                     products"
                );
                for (a, b, what) in [
                    (&got.0, &want.0, "after the attention"),
                    (&got.1, &want.1, "out"),
                ] {
                    let (max, rel) = gap(a, b);
                    assert!(
                        rel < same_math(&device),
                        "{name} rows={rows} {what}: max {max:.3e} rel {rel:.3e}"
                    );
                }
                // an adapter keeps the fused op of its projection out, and only that one
                for (adapter, gelu, residual) in [
                    (("fc1", d, ffn), 0, 2),
                    (("self_attn.out_proj", d, d), metal, 1),
                    (("fc2", ffn, d), metal, 1),
                ] {
                    let layer = load(Some(adapter));
                    let (_, ran, allowed) =
                        fused_during(&device, || layer.forward(&x, None, heads).unwrap());
                    assert!(
                        ran.gelu == gelu && residual_ran(&device, ran, allowed, residual),
                        "{name} rows={rows} adapter on {}: ran {ran:?}, expected {gelu} fused \
                         GELU and {residual} residual products",
                        adapter.0
                    );
                }
            }
        }
    }

    #[test]
    fn the_tower_validates_its_input_and_its_weights() {
        let _serial = serial();
        let device = Device::Cpu;
        let tower = tiny_tower(16, &device);
        let wrong_bins = Tensor::zeros((64, 100), DType::F32, &device).unwrap();
        let err = tower.encode(&wrong_bins).unwrap_err().to_string();
        assert!(err.contains("64 bins"), "{err}");
        let empty = Tensor::zeros((128, 0), DType::F32, &device).unwrap();
        let err = tower.encode(&empty).unwrap_err().to_string();
        assert!(err.contains("empty mel"), "{err}");
        let not_a_matrix = Tensor::zeros((1, 128, 10), DType::F32, &device).unwrap();
        assert!(tower.encode(&not_a_matrix).is_err());

        // a missing tensor is an invalid pack, named
        let mut raw = tiny_raw(16, &device);
        raw.remove("audio_tower.layers.1.fc2.weight");
        let err = AudioTower::load(&mut raw, &mut OverlayMap::new(), &tiny_config(16)).unwrap_err();
        assert!(
            matches!(&err, VoiceError::InvalidPack(m)
                if m.contains("audio_tower.layers.1.fc2.weight") && m.contains("missing tensor")),
            "{err}"
        );
        let mut raw = tiny_raw(16, &device);
        raw.remove("audio_tower.conv2d2.bias");
        assert!(matches!(
            AudioTower::load(&mut raw, &mut OverlayMap::new(), &tiny_config(16)),
            Err(VoiceError::InvalidPack(_))
        ));
        // a configuration the weights do not fit
        let mut cfg = tiny_config(16);
        cfg.audio.downsample_hidden_size = 6;
        let mut raw = tiny_raw(16, &device);
        let err = AudioTower::load(&mut raw, &mut OverlayMap::new(), &cfg).unwrap_err();
        assert!(err.to_string().contains("conv_out"), "{err}");
        let mut cfg = tiny_config(16);
        cfg.audio.encoder_attention_heads = 5;
        let mut raw = tiny_raw(16, &device);
        assert!(matches!(
            AudioTower::load(&mut raw, &mut OverlayMap::new(), &cfg),
            Err(VoiceError::InvalidPack(_))
        ));
        // a quantized tensor with a dense configuration is an error, not garbage
        let mut raw = tiny_raw(4, &device);
        assert!(AudioTower::load(&mut raw, &mut OverlayMap::new(), &tiny_config(16)).is_err());
    }

    #[test]
    fn the_host_mel_converts_to_the_tower_input() {
        let pcm: Vec<f32> = (0..4000).map(|i| (i as f32 * 0.05).sin() * 0.3).collect();
        let mel = host_log_mel(&pcm);
        let t = mel_tensor(&mel, &Device::Cpu).unwrap();
        assert_eq!(t.dims(), [128, mel.n_frames]);
        assert_eq!(t.dtype(), DType::F32);
        assert_eq!(host(&t), mel.data);
    }

    #[test]
    fn a_projection_is_the_base_matmul_plus_the_overlays_plus_the_bias() {
        let _serial = serial();
        for device in devices() {
            let dtype = activation_dtype(&device);
            for (bits, k) in [(16, 8), (4, 32), (8, 64)] {
                let (n, rank, rows) = (6, 2, 5);
                let mut raw = RawTensors::new();
                put_linear(&mut raw, "p", (n, k), bits, true, 7, &device);
                let w = if bits < 16 {
                    let q = AffineQTensor::new(
                        raw["p.weight"].clone(),
                        raw["p.scales"].clone(),
                        raw["p.biases"].clone(),
                        bits as usize,
                        32,
                    )
                    .unwrap();
                    host(&q.dequantize(DType::F32).unwrap())
                } else {
                    host(&raw["p.weight"])
                };
                let bias = host(&raw["p.bias"]);
                let a = f16_tensor(&noise(rank * k, 8, 0.5), &[rank, k], &device);
                let b = f16_tensor(&noise(n * rank, 9, 0.5), &[n, rank], &device);
                let mut overlays = OverlayMap::new();
                overlays.insert(
                    "p".into(),
                    vec![LoraOverlay::from_raw(&a, &b, dtype).unwrap()],
                );
                let spec = (bits < 16).then(|| QuantSpec::new(bits as usize, 32));
                let lin = AudioLinear::load(&mut raw, &mut overlays, "p", spec, dtype).unwrap();
                assert!(raw.is_empty() && overlays.is_empty(), "everything is taken");
                assert_eq!((lin.loras.len(), lin.bias.is_some()), (1, true));
                let x_vals = noise(rows * k, 10, 1.0);
                let x = f16_tensor(&x_vals, &[rows, k], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let got = host(&lin.forward(&x).unwrap());
                let (x16, (a16, b16)) = (host(&x), (host(&a), host(&b)));
                for r in 0..rows {
                    for o in 0..n {
                        let base: f64 = (0..k)
                            .map(|i| f64::from(x16[r * k + i]) * f64::from(w[o * k + i]))
                            .sum();
                        let low: f64 = (0..rank)
                            .map(|j| {
                                let xa: f64 = (0..k)
                                    .map(|i| f64::from(x16[r * k + i]) * f64::from(a16[j * k + i]))
                                    .sum();
                                xa * f64::from(b16[o * rank + j])
                            })
                            .sum();
                        let want = base + low + f64::from(bias[o]);
                        let have = f64::from(got[r * n + o]);
                        assert!(
                            (have - want).abs() <= 1.5e-2 * want.abs().max(1.0),
                            "{bits} bits on {} ({r},{o}): {have} vs {want}",
                            device_name(&device)
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn an_overlay_that_does_not_fit_its_projection_is_rejected_at_load() {
        let _serial = serial();
        let device = Device::Cpu;
        let mut raw = RawTensors::new();
        put_linear(&mut raw, "p", (6, 8), 16, true, 7, &device);
        let a = f16_tensor(&noise(2 * 9, 8, 0.5), &[2, 9], &device); // 9 inputs, the projection has 8
        let b = f16_tensor(&noise(6 * 2, 9, 0.5), &[6, 2], &device);
        let mut overlays = OverlayMap::new();
        overlays.insert(
            "p".into(),
            vec![LoraOverlay::from_raw(&a, &b, DType::F32).unwrap()],
        );
        let err = AudioLinear::load(&mut raw, &mut overlays, "p", None, DType::F32).unwrap_err();
        assert!(
            matches!(&err, VoiceError::InvalidPack(m) if m.contains("`p`") && m.contains("9 to 6")),
            "{err}"
        );
    }

    /// `erf` (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7).
    fn erf(x: f64) -> f64 {
        let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
        let poly = t
            * (0.254_829_592
                + t * (-0.284_496_736
                    + t * (1.421_413_741 + t * (-1.453_152_027 + t * 1.061_405_429))));
        let y = 1.0 - poly * (-x * x).exp();
        if x >= 0.0 { y } else { -y }
    }

    #[test]
    fn the_activations_are_the_exact_erf_gelu() {
        // Candle's `Tensor::gelu` is the tanh approximation, 4.7e-4 off the exact function: the
        // golden tolerances (f16 noise, 3e-3 and up) cannot tell the two apart, so the activation
        // of every stage is pinned here on the `f32` CPU path, where the exact form is within 1e-6.
        let device = Device::Cpu;
        let tower = tiny_tower(4, &device);
        let x = synth_mel(100, &device);
        let (chunks, _) = tower.chunk_mel(&x).unwrap();
        let mut input = chunks;
        for stage in 0..3 {
            let (pre, post) = tower.conv_stage(stage, &input).unwrap();
            let (pre_v, post_v) = (host(&pre), host(&post));
            let worst = pre_v
                .iter()
                .zip(&post_v)
                .map(|(&p, &q)| {
                    let p = f64::from(p);
                    (p * 0.5 * (1.0 + erf(p / std::f64::consts::SQRT_2)) - f64::from(q)).abs()
                })
                .fold(0.0, f64::max);
            assert!(
                worst < 1e-5,
                "stage {stage}: worst deviation from erf-GELU {worst:.2e}"
            );
            input = post;
        }
        // The encoder and the projector call the same function; keep the tanh form out of them.
        let source = include_str!("audio_tower.rs");
        let production = source.split("#[cfg(test)]").next().unwrap();
        assert!(
            !production.contains(".gelu()"),
            "Tensor::gelu is the tanh approximation"
        );
    }

    #[test]
    fn both_convolution_strategies_equal_the_kit_convolution() {
        let _serial = serial();
        for device in devices() {
            let dtype = activation_dtype(&device);
            // odd and even extents, few channels (gather) and many (parity planes), one chunk and
            // several, degenerate sizes
            for (n, h, w, c_in, c_out) in [
                (2usize, 8usize, 7usize, 3usize, 5usize),
                (1, 9, 9, 6, 6),
                (3, 128, 100, 1, 16),
                (2, 64, 33, 8, 8),
                (1, 1, 1, 2, 3),
                (2, 5, 1, 4, 4),
                (2, 8, 7, 16, 5),
                (1, 9, 9, 24, 6),
                (3, 64, 50, 32, 8),
                (2, 32, 25, 16, 12),
                (1, 16, 13, 48, 16),
                (1, 1, 1, 16, 3),
                (2, 6, 1, 32, 4),
                (1, 2, 2, 17, 2),
            ] {
                let x = f16_tensor(&noise(n * h * w * c_in, 3, 1.0), &[n, h, w, c_in], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let weight = f16_tensor(
                    &noise(c_out * 9 * c_in, 4, 0.5),
                    &[c_out, 3, 3, c_in],
                    &device,
                );
                let bias = f16_tensor(&noise(c_out, 5, 0.5), &[c_out], &device);
                let conv = StridedConv::new(&weight, &bias, dtype).unwrap();
                assert_eq!(
                    matches!(conv, StridedConv::Gather(_)),
                    c_in < PLANE_MIN_CHANNELS
                );
                let got = conv.forward(&x).unwrap();
                let kit = chime_candle::conv::conv2d_nhwc(&x, &weight, Some(&bias), (2, 2), (1, 1))
                    .unwrap();
                assert_eq!(got.dims(), kit.dims(), "{n}x{h}x{w}x{c_in}");
                assert_eq!(got.dtype(), dtype);
                let (max, rel) = gap(&got, &kit);
                assert!(
                    rel < same_math(&device),
                    "{n}x{h}x{w}x{c_in} -> {c_out} on {}: max {max:.3e} rel {rel:.3e}",
                    device_name(&device)
                );
                // a second call (the cache of tap rows) gives the same result
                assert_eq!(host(&conv.forward(&x).unwrap()), host(&got));
            }
        }
    }

    #[test]
    fn the_fused_qkv_projection_equals_the_three_separate_ones() {
        let _serial = serial();
        for device in devices() {
            let dtype = activation_dtype(&device);
            for bits in [16, 4] {
                let load = |seed: u64| {
                    let mut raw = RawTensors::new();
                    put_linear(&mut raw, "p", (64, 64), bits, true, seed, &device);
                    let spec = (bits < 16).then(|| QuantSpec::new(bits as usize, 32));
                    AudioLinear::load(&mut raw, &mut OverlayMap::new(), "p", spec, dtype).unwrap()
                };
                let (q, k, v) = (load(1), load(2), load(3));
                let separate = QkvProjections::Split(Box::new([load(1), load(2), load(3)]));
                let fused = QkvProjections::new(q, k, v).unwrap();
                assert!(matches!(fused, QkvProjections::Fused { .. }));
                let hn = f16_tensor(&noise(2 * 20 * 64, 9, 1.0), &[2, 20, 64], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let (a, b) = (
                    fused.heads(&hn, 2).unwrap(),
                    separate.heads(&hn, 2).unwrap(),
                );
                for (got, want) in [(&a.0, &b.0), (&a.1, &b.1), (&a.2, &b.2)] {
                    assert_eq!(got.dims(), [2, 2, 20, 32]);
                    assert_eq!(got.dims(), want.dims());
                    let (max, rel) = gap(&got.contiguous().unwrap(), want);
                    assert!(
                        rel < same_math(&device),
                        "{bits} bits on {}: max {max:.3e} rel {rel:.3e}",
                        device_name(&device)
                    );
                }
            }
            // an adapter on any of the three keeps them apart
            let mut raw = RawTensors::new();
            put_linear(&mut raw, "p", (64, 64), 16, true, 5, &device);
            let a = f16_tensor(&noise(2 * 64, 8, 0.5), &[2, 64], &device);
            let b = f16_tensor(&noise(64 * 2, 9, 0.5), &[64, 2], &device);
            let mut overlays = OverlayMap::new();
            overlays.insert(
                "p".into(),
                vec![LoraOverlay::from_raw(&a, &b, dtype).unwrap()],
            );
            let adapted = AudioLinear::load(&mut raw, &mut overlays, "p", None, dtype).unwrap();
            let mut raw = RawTensors::new();
            put_linear(&mut raw, "p", (64, 64), 16, true, 6, &device);
            let plain =
                AudioLinear::load(&mut raw, &mut OverlayMap::new(), "p", None, dtype).unwrap();
            let mut raw = RawTensors::new();
            put_linear(&mut raw, "p", (64, 64), 16, true, 7, &device);
            let plain2 =
                AudioLinear::load(&mut raw, &mut OverlayMap::new(), "p", None, dtype).unwrap();
            assert!(matches!(
                QkvProjections::new(plain, adapted, plain2).unwrap(),
                QkvProjections::Split(_)
            ));
        }
    }

    #[test]
    fn broadcast_adds_equal_candles_broadcast_add_bit_for_bit() {
        let _serial = serial();
        for device in devices() {
            let dtype = activation_dtype(&device);
            for (shape, other) in [
                (vec![208usize, 896], vec![896usize]),
                (vec![2, 104, 2688], vec![2688]),
                (vec![1, 13, 64], vec![1, 13, 64]),
                (vec![16, 13, 896], vec![1, 13, 896]),
                (vec![1, 3], vec![3]),
            ] {
                let n: usize = shape.iter().product();
                let m: usize = other.iter().product();
                let y = f16_tensor(&noise(n, 1, 4.0), &shape, &device)
                    .to_dtype(dtype)
                    .unwrap();
                let b = f16_tensor(&noise(m, 2, 4.0), &other, &device)
                    .to_dtype(dtype)
                    .unwrap();
                let got = add_broadcast(&y, &b).unwrap();
                let want = y.broadcast_add(&b).unwrap();
                assert_eq!((got.dims(), got.dtype()), (want.dims(), want.dtype()));
                assert_eq!(host(&got), host(&want), "{shape:?} + {other:?}");
            }
        }
    }

    // ----------------------------------------------------------------------------------------
    // Benchmarks (ignored). Release build, one at a time, under `with-bench-lock`:
    //   with-bench-lock cargo test --release -p chime-voice --no-default-features \
    //     --features candle --lib -- --ignored --nocapture --test-threads=1 bench_
    // `CHIME_BENCH_CPU=1` adds the CPU, `CHIME_BENCH_ITERS` sets the number of timed runs.
    // ----------------------------------------------------------------------------------------

    use std::time::Instant;

    fn bench_devices() -> Vec<Device> {
        let cpu = std::env::var("CHIME_BENCH_CPU").is_ok_and(|v| v == "1");
        devices()
            .into_iter()
            .filter(|d| cpu || !d.is_cpu())
            .collect()
    }

    fn bench_iters(default: usize) -> usize {
        std::env::var("CHIME_BENCH_ITERS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    }

    fn percentile(sorted: &[f64], p: f64) -> f64 {
        sorted[((sorted.len() - 1) as f64 * p).round() as usize]
    }

    fn summary(label: &str, mut ms: Vec<f64>) {
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "{label}: min {:.3} p10 {:.3} p50 {:.3} p90 {:.3} ms (n = {})",
            ms[0],
            percentile(&ms, 0.1),
            percentile(&ms, 0.5),
            percentile(&ms, 0.9),
            ms.len()
        );
    }

    /// Wall time of `f` followed by a device synchronization, `n` times after `warm` runs.
    fn time_synced(device: &Device, warm: usize, n: usize, mut f: impl FnMut()) -> Vec<f64> {
        for _ in 0..warm {
            f();
            device.synchronize().unwrap();
        }
        (0..n)
            .map(|_| {
                let t0 = Instant::now();
                f();
                device.synchronize().unwrap();
                t0.elapsed().as_secs_f64() * 1e3
            })
            .collect()
    }

    /// Host time of `f` alone (the encoding of the work, the GPU still runs behind it), the
    /// device is drained before every run so that runs do not queue behind each other.
    fn time_enqueue(device: &Device, warm: usize, n: usize, mut f: impl FnMut()) -> Vec<f64> {
        for _ in 0..warm {
            f();
            device.synchronize().unwrap();
        }
        (0..n)
            .map(|_| {
                device.synchronize().unwrap();
                let t0 = Instant::now();
                f();
                let ms = t0.elapsed().as_secs_f64() * 1e3;
                device.synchronize().unwrap();
                ms
            })
            .collect()
    }

    /// `reps` back-to-back calls of `f` and one synchronization: the per-call time of an op in a
    /// pipeline (dispatch, GPU time and encoding included, no per-call wait).
    fn per_op_us(device: &Device, reps: usize, mut f: impl FnMut()) -> f64 {
        for _ in 0..3 {
            f();
        }
        device.synchronize().unwrap();
        let mut best = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            for _ in 0..reps {
                f();
            }
            device.synchronize().unwrap();
            best = best.min(t0.elapsed().as_secs_f64() * 1e6 / reps as f64);
        }
        best
    }

    fn golden_mel(fx: &Fixtures, clip: &str, device: &Device) -> Tensor {
        load_file(&fx.voice.join("real_engine/mel.safetensors"), device)[&format!("{clip}.mel")]
            .clone()
    }

    /// Time of the whole tower on the 15 s clip (`zh_long_15s`, 1533 mel frames, 200 feature
    /// rows) for the three models, plus where the host and the device spend it.
    #[test]
    #[ignore = "benchmark"]
    fn bench_audio_tower_on_the_15s_clip() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let n = bench_iters(40);
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                let tower = tower(&pack, &device);
                let label = format!(
                    "tower {tag} on {} (T = {})",
                    device_name(&device),
                    mel.dim(1).unwrap()
                );
                let run = || {
                    let _ = tower.encode(&mel).unwrap();
                };
                summary(
                    &format!("{label}, encode + sync"),
                    time_synced(&device, 5, n, run),
                );
                summary(
                    &format!("{label}, encode (host enqueue only)"),
                    time_enqueue(&device, 5, n, run),
                );
                let FrontEnd { hidden, win_cnn } = tower.front_end(&mel).unwrap();
                summary(
                    &format!("{label}, front end (conv + conv_out) + sync"),
                    time_synced(&device, 5, n, || {
                        let _ = tower.front_end(&mel).unwrap();
                    }),
                );
                summary(
                    &format!("{label}, encoder + projector + sync"),
                    time_synced(&device, 5, n, || {
                        let _ = tower.encode_hidden(&hidden, win_cnn).unwrap();
                    }),
                );
            }
        }
    }

    /// Per-stage wall time with a synchronization after every stage (this inflates every stage
    /// by the cost of a wait, about 0.1 ms, so read it as an upper bound that shows the shares).
    #[test]
    #[ignore = "benchmark"]
    fn bench_audio_tower_stages_on_the_15s_clip() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let n = bench_iters(15);
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                let tower = tower(&pack, &device);
                let mut totals: Vec<(String, Vec<f64>)> = Vec::new();
                for run in 0..n + 3 {
                    let mut stages: Vec<(String, f64)> = Vec::new();
                    let mut t = Instant::now();
                    let mut lap = |name: &str| {
                        device.synchronize().unwrap();
                        let dt = t.elapsed().as_secs_f64() * 1e3;
                        match stages.iter_mut().find(|(k, _)| k == name) {
                            Some((_, v)) => *v += dt,
                            None => stages.push((name.to_string(), dt)),
                        }
                        t = Instant::now();
                    };
                    profile_pass(&tower, &mel, &mut lap);
                    if run >= 3 {
                        for (name, ms) in stages {
                            match totals.iter_mut().find(|(k, _)| *k == name) {
                                Some((_, v)) => v.push(ms),
                                None => totals.push((name, vec![ms])),
                            }
                        }
                    }
                }
                let mut sum = 0.0;
                eprintln!(
                    "stages of {tag} on {} (median of {n}, ms):",
                    device_name(&device)
                );
                for (name, mut v) in totals {
                    v.sort_by(f64::total_cmp);
                    let med = percentile(&v, 0.5);
                    sum += med;
                    eprintln!("  {name:<22} {med:>8.3}");
                }
                eprintln!("  {:<22} {sum:>8.3}", "total (with waits)");
            }
        }
    }

    /// The tower, stage by stage, calling `lap(name)` after each (same arithmetic as `encode`).
    fn profile_pass(tower: &AudioTower, mel: &Tensor, lap: &mut impl FnMut(&str)) {
        let (mut x, lens) = tower.chunk_mel(mel).unwrap();
        lap("chunk mel");
        for i in 0..CONV_STAGES {
            let pre = tower.conv[i].forward(&x).unwrap();
            lap(&format!("conv{} (+bias)", i + 1));
            x = gelu(&pre).unwrap();
            lap(&format!("gelu{}", i + 1));
        }
        let x = tower.project_frames(&x).unwrap();
        lap("conv_out + pos");
        let FrontEnd { hidden, win_cnn } = tower.valid_rows(&x, &lens).unwrap();
        lap("valid rows");
        let (mut h, mask) = tower.windows(&hidden, win_cnn).unwrap();
        lap("windows");
        let (b, s, d) = h.dims3().unwrap();
        let heads = tower.cfg.encoder_attention_heads;
        let head_dim = d / heads;
        let scale = (head_dim as f32).powf(-0.5);
        for layer in &tower.layers {
            let hn =
                layer_norm(&h, &layer.attn_ln_w, Some(&layer.attn_ln_b), LAYER_NORM_EPS).unwrap();
            lap("layer norm");
            let (q, k, v) = layer.qkv.heads(&hn, heads).unwrap();
            lap("q k v");
            let m = mask.as_ref().map_or(Mask::None, Mask::Additive);
            let a = sdpa(&q, &k, &v, scale, m).unwrap();
            lap("sdpa");
            let a = a.transpose(1, 2).unwrap().reshape((b, s, d)).unwrap();
            lap("attention copy");
            let o = layer.out.forward(&a).unwrap();
            lap("out_proj");
            let h1 = h.add(&o).unwrap();
            lap("residual add");
            let hn = layer_norm(
                &h1,
                &layer.final_ln_w,
                Some(&layer.final_ln_b),
                LAYER_NORM_EPS,
            )
            .unwrap();
            lap("layer norm");
            let f1 = layer.fc1.forward(&hn).unwrap();
            lap("fc1");
            let g = gelu(&f1).unwrap();
            lap("gelu");
            let f2 = layer.fc2.forward(&g).unwrap();
            lap("fc2");
            h = h1.add(&f2).unwrap();
            lap("residual add");
        }
        let _ = tower.head(&h).unwrap();
        lap("head");
    }

    /// Per-call cost of the ops of the tower at their real shapes (15 s clip: 16 chunks, 208
    /// window rows), each repeated back to back with one wait at the end.
    #[test]
    #[ignore = "benchmark"]
    fn bench_audio_tower_ops_on_the_15s_clip() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue;
                }
                let tower = tower(&pack, &device);
                let dt = tower.dtype();
                eprintln!(
                    "per-op cost of {tag} on {} (us per call, best of 5 x 5 back to back):",
                    device_name(&device)
                );
                let mut x = tower.chunk_mel(&mel).unwrap().0;
                let chunks = x.dim(0).unwrap();
                let mut c_in = 1;
                for i in 0..CONV_STAGES {
                    let inp = x.clone();
                    let weight_ohwi =
                        f16_tensor(&noise(480 * 9 * c_in, 3, 0.05), &[480, 3, 3, c_in], &device);
                    let bias_vec = f16_tensor(&noise(480, 6, 0.05), &[480], &device);
                    let kit_conv = chime_candle::conv::Conv2dNhwc::new(
                        &weight_ohwi,
                        Some(&bias_vec),
                        (2, 2),
                        (1, 1),
                    )
                    .unwrap();
                    let kit = per_op_us(&device, 5, || {
                        let _ = kit_conv.forward(&inp).unwrap();
                    });
                    let ours = per_op_us(&device, 5, || {
                        let _ = tower.conv[i].forward(&inp).unwrap();
                    });
                    let pre = tower.conv[i].forward(&inp).unwrap();
                    let act = per_op_us(&device, 5, || {
                        let _ = gelu(&pre).unwrap();
                    });
                    // candle's native NCHW convolution, random weights of the same shape
                    let (n, h, w, _) = inp.dims4().unwrap();
                    let (c_out, h_out, w_out) = (480, h.div_ceil(2), w.div_ceil(2));
                    let nchw = inp.permute((0, 3, 1, 2)).unwrap().contiguous().unwrap();
                    let weight = f16_tensor(
                        &noise(c_out * c_in * 9, 3, 0.05),
                        &[c_out, c_in, 3, 3],
                        &device,
                    )
                    .to_dtype(dt)
                    .unwrap();
                    let native = per_op_us(&device, 5, || {
                        let _ = nchw.conv2d(&weight, 1, 2, 1, 1).unwrap();
                    });
                    // the matrix product of an im2col convolution: [n*Ho*Wo, 9*Cin] x [9*Cin, Cout]
                    let lhs = f16_tensor(
                        &noise(n * h_out * w_out * 9 * c_in, 4, 0.5),
                        &[n * h_out * w_out, 9 * c_in],
                        &device,
                    )
                    .to_dtype(dt)
                    .unwrap();
                    let rhs = f16_tensor(
                        &noise(9 * c_in * c_out, 5, 0.05),
                        &[9 * c_in, c_out],
                        &device,
                    )
                    .to_dtype(dt)
                    .unwrap();
                    let gemm = per_op_us(&device, 5, || {
                        let _ = lhs.matmul(&rhs).unwrap();
                    });
                    let to_nhwc = per_op_us(&device, 5, || {
                        let _ = nchw.permute((0, 2, 3, 1)).unwrap().contiguous().unwrap();
                    });
                    eprintln!(
                        "  conv{} {:?}->{:?}: kit conv2d_nhwc {kit:>8.0} | gathered conv \
                         {ours:>8.0} | native NCHW conv2d {native:>8.0} | gemm only {gemm:>8.0} | \
                         NCHW->NHWC copy {to_nhwc:>7.0} | gelu {act:>7.0}",
                        i + 1,
                        inp.dims(),
                        pre.dims()
                    );
                    x = gelu(&pre).unwrap();
                    c_in = 480;
                }
                let proj_in = tower.chunk_mel(&mel).unwrap().1.len();
                let _ = (chunks, proj_in);
                // one encoder layer at 2 windows x 104 rows
                let d = tower.cfg.d_model;
                let layer = &tower.layers[0];
                let h = f16_tensor(&noise(2 * 104 * d, 6, 1.0), &[2, 104, d], &device)
                    .to_dtype(dt)
                    .unwrap();
                let report = |name: &str, us: f64| eprintln!("  {name:<46} {us:>9.1}");
                report(
                    "layer norm [2,104,d]",
                    per_op_us(&device, 20, || {
                        let _ = layer_norm(
                            &h,
                            &layer.attn_ln_w,
                            Some(&layer.attn_ln_b),
                            LAYER_NORM_EPS,
                        )
                        .unwrap();
                    }),
                );
                let [q_lin, k_lin, v_lin] = split_qkv(layer, d);
                for (name, lin) in [
                    ("q", &q_lin),
                    ("k", &k_lin),
                    ("v", &v_lin),
                    ("out", &layer.out.base),
                    ("fc1", &layer.fc1.base),
                    ("fc2", &layer.fc2.base),
                ] {
                    let k_in = lin.in_features();
                    let input =
                        f16_tensor(&noise(2 * 104 * k_in, 7, 1.0), &[2, 104, k_in], &device)
                            .to_dtype(dt)
                            .unwrap();
                    report(
                        &format!(
                            "{name} matmul [208,{k_in}] x [{k_in},{}] (quantized)",
                            lin.out_features()
                        ),
                        per_op_us(&device, 20, || {
                            let _ = lin.forward(&input).unwrap();
                        }),
                    );
                    let dense = lin.dense_weight(dt).unwrap();
                    let wt = dense.t().unwrap().contiguous().unwrap();
                    let flat = input.reshape((208, k_in)).unwrap();
                    report(
                        &format!("{name} dense f16 matmul, same shape"),
                        per_op_us(&device, 20, || {
                            let _ = flat.matmul(&wt).unwrap();
                        }),
                    );
                }
                let fused = Linear::concat_outputs(&[&q_lin, &k_lin, &v_lin]).unwrap();
                let input = f16_tensor(&noise(2 * 104 * d, 8, 1.0), &[2, 104, d], &device)
                    .to_dtype(dt)
                    .unwrap();
                report(
                    "fused qkv matmul [208,d] x [d,3d] (quantized)",
                    per_op_us(&device, 20, || {
                        let _ = fused.forward(&input).unwrap();
                    }),
                );
                let heads = tower.cfg.encoder_attention_heads;
                let split = |seed| {
                    f16_tensor(&noise(2 * 104 * d, seed, 1.0), &[2, 104, d], &device)
                        .to_dtype(dt)
                        .unwrap()
                        .reshape((2, 104, heads, d / heads))
                        .unwrap()
                        .transpose(1, 2)
                        .unwrap()
                };
                let (q, k, v) = (split(11), split(12), split(13));
                let mask = key_mask(2, 104, 13, dt, &device).unwrap();
                report(
                    "sdpa [2,H,104,64], key mask",
                    per_op_us(&device, 20, || {
                        let _ = sdpa(&q, &k, &v, 0.125, Mask::Additive(&mask)).unwrap();
                    }),
                );
                report(
                    "sdpa [2,H,104,64], no mask",
                    per_op_us(&device, 20, || {
                        let _ = sdpa(&q, &k, &v, 0.125, Mask::None).unwrap();
                    }),
                );
                let o = sdpa(&q, &k, &v, 0.125, Mask::None).unwrap();
                report(
                    "attention output copy [2,H,104,64] -> [2,104,d]",
                    per_op_us(&device, 20, || {
                        let _ = o.transpose(1, 2).unwrap().reshape((2, 104, d)).unwrap();
                    }),
                );
                let wide = f16_tensor(
                    &noise(208 * layer.fc1.base.out_features(), 9, 1.0),
                    &[208, layer.fc1.base.out_features()],
                    &device,
                )
                .to_dtype(dt)
                .unwrap();
                report(
                    "gelu [208, ffn]",
                    per_op_us(&device, 20, || {
                        let _ = gelu(&wide).unwrap();
                    }),
                );
                report(
                    "residual add [2,104,d]",
                    per_op_us(&device, 20, || {
                        let _ = h.add(&h).unwrap();
                    }),
                );
            }
        }
    }

    /// A steady loop of tower calls for `gpu-trace` (Metal System Trace): `CHIME_BENCH_PACK`
    /// selects the model (default `0.6b`), `CHIME_BENCH_LOOPS` the number of calls (default 60).
    #[test]
    #[ignore = "benchmark"]
    fn bench_audio_tower_loop_for_traces() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let want = std::env::var("CHIME_BENCH_PACK").unwrap_or_else(|_| "0.6b".into());
        let loops = bench_iters(60);
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                if tag != want {
                    continue;
                }
                let tower = tower(&pack, &device);
                for _ in 0..5 {
                    let _ = tower.encode(&mel).unwrap();
                }
                device.synchronize().unwrap();
                eprintln!("TRACE-WINDOW-START {tag} {}", device_name(&device));
                let t0 = Instant::now();
                for _ in 0..loops {
                    let _ = tower.encode(&mel).unwrap();
                    device.synchronize().unwrap();
                }
                eprintln!(
                    "TRACE-WINDOW-END {tag}: {:.3} ms per call over {loops}",
                    t0.elapsed().as_secs_f64() * 1e3 / loops as f64
                );
            }
        }
    }

    /// The parts of the parity-plane convolution at the real shapes of the 15 s clip: where its
    /// time goes (microseconds per call, back to back), next to the whole convolution of the
    /// tower and the kit's.
    #[test]
    #[ignore = "benchmark"]
    fn bench_convolution_parts() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            let (pack_tag, pack) = packs(fx).into_iter().next().unwrap();
            let tower = tower(&pack, &device);
            let dtype = tower.dtype();
            let mut x = tower.chunk_mel(&mel).unwrap().0;
            eprintln!(
                "convolution parts on {} ({pack_tag}), us per call:",
                device_name(&device)
            );
            for stage in 0..CONV_STAGES {
                let (n, height, width, c_in) = x.dims4().unwrap();
                let (out_h, out_w) = (conv_out_extent(height), conv_out_extent(width));
                let total = per_op_us(&device, 5, || {
                    let _ = tower.conv[stage].forward(&x).unwrap();
                });
                if c_in < PLANE_MIN_CHANNELS {
                    eprintln!(
                        "  conv{} [{n},{height},{width},{c_in}] gather strategy: forward \
                         {total:>8.0}",
                        stage + 1
                    );
                } else {
                    let (h2, w2) = (out_h + 1, out_w + 1);
                    let pad = per_op_us(&device, 5, || {
                        let _ = x
                            .pad_with_zeros(1, 1, 2 * h2 - height - 1)
                            .unwrap()
                            .pad_with_zeros(2, 1, 2 * w2 - width - 1)
                            .unwrap();
                    });
                    let padded = x
                        .pad_with_zeros(1, 1, 2 * h2 - height - 1)
                        .unwrap()
                        .pad_with_zeros(2, 1, 2 * w2 - width - 1)
                        .unwrap();
                    let pairs = padded.reshape((n * 2 * h2 * w2, 2, c_in)).unwrap();
                    let column = per_op_us(&device, 5, || {
                        let _ = pairs.narrow(1, 0, 1).unwrap().contiguous().unwrap();
                    });
                    let cols = pairs
                        .narrow(1, 0, 1)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                        .reshape((n * h2, 2, w2 * c_in))
                        .unwrap();
                    let row = per_op_us(&device, 5, || {
                        let _ = cols.narrow(1, 0, 1).unwrap().contiguous().unwrap();
                    });
                    let plane = cols
                        .narrow(1, 0, 1)
                        .unwrap()
                        .contiguous()
                        .unwrap()
                        .reshape((n * h2 * w2, c_in))
                        .unwrap();
                    let rows = n * h2 * w2 - (w2 + 1);
                    let c_out = 480;
                    let windows: Vec<Tensor> = (0..9)
                        .map(|t| {
                            plane
                                .narrow(0, (t / 3 / 2) * w2 + (t % 3) / 2, rows)
                                .unwrap()
                        })
                        .collect();
                    let patch = per_op_us(&device, 5, || {
                        let _ = Tensor::cat(&windows, 1).unwrap();
                    });
                    let patches = Tensor::cat(&windows, 1).unwrap();
                    let weight = f16_tensor(
                        &noise(c_out * 9 * c_in, 2, 0.05),
                        &[c_out, 9 * c_in],
                        &device,
                    )
                    .to_dtype(dtype)
                    .unwrap();
                    let weight_t = weight.t().unwrap();
                    let gemm = per_op_us(&device, 5, || {
                        let _ = patches.matmul(&weight_t).unwrap();
                    });
                    let term = patches.matmul(&weight_t).unwrap();
                    let epilogue = per_op_us(&device, 5, || {
                        let _ = term
                            .pad_with_zeros(0, 0, w2 + 1)
                            .unwrap()
                            .reshape((n * h2, w2 * c_out))
                            .unwrap()
                            .narrow(1, 0, out_w * c_out)
                            .unwrap()
                            .contiguous()
                            .unwrap()
                            .reshape((n, h2, out_w * c_out))
                            .unwrap()
                            .narrow(1, 0, out_h)
                            .unwrap()
                            .contiguous()
                            .unwrap();
                    });
                    eprintln!(
                        "  conv{} [{n},{height},{width},{c_in}] planes: pad {pad:>6.0} | column \
                         parity {column:>6.0} (x2) | row parity {row:>6.0} (x4) | 9 windows -> \
                         patches {patch:>6.0} | gemm {gemm:>6.0} | epilogue (pad + 2 block \
                         copies) {epilogue:>6.0} | forward {total:>8.0}",
                        stage + 1
                    );
                }
                x = gelu(&tower.conv[stage].forward(&x).unwrap()).unwrap();
            }
        }
    }

    /// Where the f16 pipeline's error comes from, layer by layer, on the one clip whose golden
    /// keeps every layer (`zh_short_1s`): the error of the GPU against the golden, of the CPU
    /// (`f32` activations, the nearest thing to the truth) against the golden, and of the GPU
    /// against the CPU, as relative rms of the residual stream.
    #[test]
    #[ignore = "diagnostic"]
    fn bench_layer_error_profile() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let devs = devices();
        let Some(gpu) = devs.iter().find(|d| !d.is_cpu()) else {
            return;
        };
        for (tag, pack) in packs(fx) {
            let asr = load_file(
                &fx.voice.join(format!("real_engine/asr_{tag}.safetensors")),
                &Device::Cpu,
            );
            let mel = load_file(&fx.voice.join("real_engine/mel.safetensors"), &Device::Cpu)
                ["zh_short_1s.mel"]
                .clone();
            let (cpu_tower, gpu_tower) = (tower(&pack, &Device::Cpu), tower(&pack, gpu));
            let mut states = Vec::new();
            for t in [&cpu_tower, &gpu_tower] {
                let mel = mel.to_device(t.device()).unwrap();
                let FrontEnd { hidden, win_cnn } = t.front_end(&mel).unwrap();
                let (mut h, mask) = t.windows(&hidden, win_cnn).unwrap();
                let mut layers = vec![host(&h)];
                for layer in &t.layers {
                    h = layer
                        .forward(&h, mask.as_ref(), t.cfg.encoder_attention_heads)
                        .unwrap()
                        .1;
                    layers.push(host(&h));
                }
                states.push(layers);
            }
            eprintln!("layer profile of {tag} (relative rms of the residual stream):");
            let rel = |a: &[f32], b: &[f32]| {
                let m = measure("x", a, b).unwrap();
                m.rms / m.ref_rms
            };
            for l in 0..states[0].len() {
                let golden = if l == 0 {
                    host(&asr["zh_short_1s.audio.hidden_in"])
                } else {
                    host(&asr[&format!("zh_short_1s.audio.l{}.h", l - 1)])
                };
                eprintln!(
                    "  layer {l:>2}: gpu vs golden {:.2e} | cpu vs golden {:.2e} | gpu vs cpu \
                     {:.2e}",
                    rel(&states[1][l], &golden),
                    rel(&states[0][l], &golden),
                    rel(&states[1][l], &states[0][l])
                );
            }
        }
    }

    /// The fused `q, k, v` projection against three separate products in one process, runs
    /// interleaved (the GPU is shared: only same-session pairs are comparable).
    #[test]
    #[ignore = "benchmark"]
    fn bench_qkv_fusion_against_separate_projections() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let n = bench_iters(40);
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue;
                }
                let fused = load_tower(&pack, &device);
                let mut split = load_tower(&pack, &device);
                let dim = split.cfg.d_model;
                for layer in &mut split.layers {
                    let QkvProjections::Fused { proj, bias } = &layer.qkv else {
                        continue;
                    };
                    let parts = std::array::from_fn(|i| {
                        let [q, k, v] = split_qkv_of(proj, dim);
                        let base = [q, k, v][i].clone();
                        AudioLinear {
                            base,
                            bias: bias.as_ref().map(|b| b.narrow(0, i * dim, dim).unwrap()),
                            loras: Vec::new(),
                            ones: Vec::new(),
                            fused: None,
                        }
                    });
                    layer.qkv = QkvProjections::Split(Box::new(parts));
                }
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for round in 0..n + 5 {
                    for (tower, sink) in [(&fused, &mut a), (&split, &mut b)] {
                        let t0 = Instant::now();
                        let _ = tower.encode(&mel).unwrap();
                        device.synchronize().unwrap();
                        if round >= 5 {
                            sink.push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                summary(
                    &format!("{tag} on {}: fused qkv", device_name(&device)),
                    a.clone(),
                );
                summary(
                    &format!("{tag} on {}: separate q, k, v", device_name(&device)),
                    b.clone(),
                );
                a.sort_by(f64::total_cmp);
                b.sort_by(f64::total_cmp);
                eprintln!(
                    "  {tag}: separate - fused = {:.3} ms at the minimum, {:.3} ms at the median",
                    b[0] - a[0],
                    percentile(&b, 0.5) - percentile(&a, 0.5)
                );
            }
        }
    }

    /// Which ops of an encoder layer an ablation run leaves out.
    #[derive(Clone, Copy, Default)]
    #[allow(clippy::struct_excessive_bools)]
    struct Skip {
        sdpa: bool,
        attn_copy: bool,
        norms: bool,
        bias: bool,
        gelu: bool,
        residual: bool,
        /// Add the biases as a materialized tile and a contiguous add instead of the broadcast.
        tiled_bias: bool,
    }

    /// One encoder layer with some ops left out (the values are meaningless, the GPU work of the
    /// rest is the real one). Needs a layer with fused `q, k, v` and no overlay.
    fn layer_ablated(
        layer: &EncoderLayer,
        x: &Tensor,
        mask: Option<&Tensor>,
        heads: usize,
        skip: Skip,
    ) -> Tensor {
        let (b, s, d) = x.dims3().unwrap();
        let scale = ((d / heads) as f32).powf(-0.5);
        let norm = |t: &Tensor, w: &Tensor, bias: &Tensor| {
            if skip.norms {
                t.clone()
            } else {
                layer_norm(t, w, Some(bias), LAYER_NORM_EPS).unwrap()
            }
        };
        let add_bias = |y: Tensor, bias: &Option<Tensor>| match bias {
            Some(bias) if skip.tiled_bias && !skip.bias => {
                let tile = bias.broadcast_as(y.shape()).unwrap().contiguous().unwrap();
                y.add(&tile).unwrap()
            }
            Some(bias) if !skip.bias => y.broadcast_add(bias).unwrap(),
            _ => y,
        };
        let hn = norm(x, &layer.attn_ln_w, &layer.attn_ln_b);
        let QkvProjections::Fused { proj, bias } = &layer.qkv else {
            panic!("the ablation needs a fused layer");
        };
        let y = add_bias(proj.forward(&hn).unwrap(), bias)
            .reshape((b, s, 3, heads, d / heads))
            .unwrap();
        let part = |i: usize| {
            y.narrow(2, i, 1)
                .unwrap()
                .squeeze(2)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
        };
        let (q, k, v) = (part(0), part(1), part(2));
        let attn = if skip.sdpa {
            q
        } else {
            sdpa(&q, &k, &v, scale, mask.map_or(Mask::None, Mask::Additive)).unwrap()
        };
        let attn = if skip.attn_copy {
            hn.clone()
        } else {
            attn.transpose(1, 2).unwrap().reshape((b, s, d)).unwrap()
        };
        let o = add_bias(layer.out.base.forward(&attn).unwrap(), &layer.out.bias);
        let h1 = if skip.residual { o } else { x.add(&o).unwrap() };
        let hn = norm(&h1, &layer.final_ln_w, &layer.final_ln_b);
        let f1 = add_bias(layer.fc1.base.forward(&hn).unwrap(), &layer.fc1.bias);
        let g = if skip.gelu { f1 } else { gelu(&f1).unwrap() };
        let f2 = add_bias(layer.fc2.base.forward(&g).unwrap(), &layer.fc2.bias);
        if skip.residual {
            f2
        } else {
            h1.add(&f2).unwrap()
        }
    }

    /// The marginal cost of each kind of op in the encoder pipeline: the 15 s clip's windows go
    /// through all layers with one kind of op left out, interleaved with the full encoder in one
    /// process, so that the deltas are same-session measurements (isolated per-op timings
    /// overestimate: small ops overlap on the GPU).
    #[test]
    #[ignore = "benchmark"]
    fn bench_encoder_ablations() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let n = bench_iters(30);
        let variants: [(&str, Skip); 11] = [
            ("full", Skip::default()),
            (
                "no sdpa",
                Skip {
                    sdpa: true,
                    ..Skip::default()
                },
            ),
            (
                "no attention output copy",
                Skip {
                    attn_copy: true,
                    ..Skip::default()
                },
            ),
            (
                "no sdpa, no copy",
                Skip {
                    sdpa: true,
                    attn_copy: true,
                    ..Skip::default()
                },
            ),
            (
                "no layer norms",
                Skip {
                    norms: true,
                    ..Skip::default()
                },
            ),
            (
                "no bias adds",
                Skip {
                    bias: true,
                    ..Skip::default()
                },
            ),
            (
                "no gelu",
                Skip {
                    gelu: true,
                    ..Skip::default()
                },
            ),
            (
                "no residual adds",
                Skip {
                    residual: true,
                    ..Skip::default()
                },
            ),
            (
                "no norms, bias, gelu, residual",
                Skip {
                    norms: true,
                    bias: true,
                    gelu: true,
                    residual: true,
                    ..Skip::default()
                },
            ),
            (
                "products only",
                Skip {
                    sdpa: true,
                    attn_copy: true,
                    norms: true,
                    bias: true,
                    gelu: true,
                    residual: true,
                    tiled_bias: false,
                },
            ),
            (
                "bias adds as tile + contiguous add",
                Skip {
                    tiled_bias: true,
                    ..Skip::default()
                },
            ),
        ];
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue;
                }
                let tower = tower(&pack, &device);
                let FrontEnd { hidden, win_cnn } = tower.front_end(&mel).unwrap();
                let (h0, mask) = tower.windows(&hidden, win_cnn).unwrap();
                let heads = tower.cfg.encoder_attention_heads;
                let mut times: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
                for round in 0..n + 3 {
                    for (i, (_, skip)) in variants.iter().enumerate() {
                        let t0 = Instant::now();
                        let mut h = h0.clone();
                        for layer in &tower.layers {
                            h = layer_ablated(layer, &h, mask.as_ref(), heads, *skip);
                        }
                        device.synchronize().unwrap();
                        if round >= 3 {
                            times[i].push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                for t in &mut times {
                    t.sort_by(f64::total_cmp);
                }
                let full = percentile(&times[0], 0.5);
                eprintln!(
                    "encoder ablations of {tag} on {} ({} layers, median of {n}, ms):",
                    device_name(&device),
                    tower.layers.len()
                );
                for ((name, _), t) in variants.iter().zip(&times) {
                    let med = percentile(t, 0.5);
                    eprintln!(
                        "  {name:<34} min {:>7.3} median {med:>7.3}  saves {:>6.3}",
                        t[0],
                        full - med
                    );
                }
            }
        }
    }

    /// The whole tower through the kit's convolution against the tower's own convolutions, runs
    /// interleaved in one process (the same-session before / after of `StridedConv`).
    #[test]
    #[ignore = "benchmark"]
    fn bench_kit_convolution_against_strided_conv() {
        let Some(fx) = fixtures() else {
            return;
        };
        let _serial = serial();
        let n = bench_iters(20);
        for device in bench_devices() {
            let mel = golden_mel(fx, "zh_long_15s", &device);
            for (tag, pack) in packs(fx) {
                if tag == "pro-lora" {
                    continue;
                }
                let ours = load_tower(&pack, &device);
                let mut kit = load_tower(&pack, &device);
                let mut raw = load_raw_tensors(&pack.join("model.safetensors"), &device).unwrap();
                for (i, slot) in kit.conv.iter_mut().enumerate() {
                    let weight = raw
                        .remove(&format!("audio_tower.conv2d{}.weight", i + 1))
                        .unwrap();
                    let bias = raw
                        .remove(&format!("audio_tower.conv2d{}.bias", i + 1))
                        .unwrap();
                    *slot = StridedConv::Kit(
                        chime_candle::conv::Conv2dNhwc::new(&weight, Some(&bias), (2, 2), (1, 1))
                            .unwrap(),
                    );
                }
                drop(raw);
                let (mut a, mut b) = (Vec::new(), Vec::new());
                for round in 0..n + 3 {
                    for (tower, sink) in [(&ours, &mut a), (&kit, &mut b)] {
                        let t0 = Instant::now();
                        let _ = tower.encode(&mel).unwrap();
                        device.synchronize().unwrap();
                        if round >= 3 {
                            sink.push(t0.elapsed().as_secs_f64() * 1e3);
                        }
                    }
                }
                summary(
                    &format!("{tag} on {}: tower with StridedConv", device_name(&device)),
                    a,
                );
                summary(
                    &format!(
                        "{tag} on {}: tower with the kit's conv2d_nhwc",
                        device_name(&device)
                    ),
                    b,
                );
            }
        }
    }

    /// Ways to add a row bias to `[rows, n]` activations: candle's broadcast add (a strided
    /// binary kernel) against a materialized tile (one block copy) and a contiguous add.
    #[test]
    #[ignore = "benchmark"]
    fn bench_bias_add_variants() {
        let _serial = serial();
        for device in bench_devices() {
            let dtype = activation_dtype(&device);
            eprintln!(
                "bias add variants on {} (us per call, back to back):",
                device_name(&device)
            );
            for (rows, n) in [
                (208usize, 896usize),
                (208, 2688),
                (208, 3584),
                (104, 896),
                (416, 896),
            ] {
                let y = f16_tensor(&noise(rows * n, 1, 1.0), &[rows, n], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let bias = f16_tensor(&noise(n, 2, 1.0), &[n], &device)
                    .to_dtype(dtype)
                    .unwrap();
                let broadcast = per_op_us(&device, 50, || {
                    let _ = y.broadcast_add(&bias).unwrap();
                });
                let tile = per_op_us(&device, 50, || {
                    let _ = bias.broadcast_as((rows, n)).unwrap().contiguous().unwrap();
                });
                let tiled = bias.broadcast_as((rows, n)).unwrap().contiguous().unwrap();
                let add = per_op_us(&device, 50, || {
                    let _ = y.add(&tiled).unwrap();
                });
                let both = per_op_us(&device, 50, || {
                    let _ = y
                        .add(&bias.broadcast_as((rows, n)).unwrap().contiguous().unwrap())
                        .unwrap();
                });
                eprintln!(
                    "  [{rows}, {n}]: broadcast_add {broadcast:>6.1} | tile copy {tile:>6.1} + \
                     contiguous add {add:>6.1} (together {both:>6.1})"
                );
            }
        }
    }
}
