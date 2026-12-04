//! Low-rank adapters on top of frozen (quantized) projections (the analogue of
//! `chime_mlx::{LoraOverlay, Linear::apply_loras}` and of the multi-LoRA stacking in
//! `mlx_backend.rs`).
//!
//! An adapter adds `scale * (x A^T) B^T` to a projection output, with `A` `[rank, in]` and `B`
//! `[out, rank]`. Two forms exist:
//!
//! * [`LoraOverlay`] + [`apply_loras`]: static overlays (voice engines mount an adapter once with
//!   its scale; the scale is a per-call argument here, 1.0 when it was folded into `B`).
//! * [`LoraStack`]: the **rank-concatenated multi-adapter form** of the neural engine. `K` mounted
//!   adapters become two small matmuls (`[in, R]` and `[R, out]`, `R = sum of ranks`) instead of
//!   `2K`, and the per-adapter scales (different on every call: the routing policy) are folded into
//!   the second matrix **once per distinct scale vector** and cached, so a scale change costs one
//!   multiplication per projection the first time and nothing afterwards, and a step with all
//!   scales zero costs nothing at all.
//!
//! The adapter matrices are cast to the activation dtype at load time (F16 in the Chime models);
//! the key spellings `lora_A` / `lora_B`, with and without a trailing `.weight`, are accepted.

use std::sync::Mutex;

use crate::{
    device::{DType, Result, Tensor, not_implemented},
    loader::RawTensors,
};

/// A scale below this magnitude counts as "adapter off" (same threshold as the MLX engine).
pub const SCALE_EPSILON: f32 = 1e-4;

/// One adapter's matrices for one projection, pre-transposed for `x @ a_t @ b_t`.
#[derive(Debug, Clone)]
pub struct LoraOverlay {
    /// `A^T`, `[in_features, rank]`, activation dtype.
    pub a_t: Tensor,
    /// `B^T`, `[rank, out_features]`, activation dtype.
    pub b_t: Tensor,
}

impl LoraOverlay {
    /// Builds an overlay from the stored matrices `a` `[rank, in]` and `b` `[out, rank]`:
    /// transposes them (once, at load) and casts them to `dtype`.
    ///
    /// # Errors
    ///
    /// Fails when the ranks of `a` and `b` disagree or on a device error.
    pub fn from_raw(a: &Tensor, b: &Tensor, dtype: DType) -> Result<Self> {
        let _ = (a, b, dtype);
        not_implemented("lora::LoraOverlay::from_raw")
    }

    /// Takes `{prefix}.lora_A[.weight]` and `{prefix}.lora_B[.weight]` out of `raw`: `None` when
    /// the projection has no adapter tensors, an error when only one of the two exists.
    ///
    /// # Errors
    ///
    /// Fails on a lone `A` or `B`, or as [`Self::from_raw`].
    pub fn take(raw: &mut RawTensors, prefix: &str, dtype: DType) -> Result<Option<Self>> {
        let _ = (raw, prefix, dtype);
        not_implemented("lora::LoraOverlay::take")
    }

    /// The rank `r` of the adapter.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.a_t.dims().get(1).copied().unwrap_or(0)
    }
}

/// Adds the contribution of static overlays: `out + sum_i scales[i] * (x @ a_t_i) @ b_t_i`
/// (`chime_mlx::Linear::apply_loras`, with the scale as an argument). A scale of 1.0 skips the
/// scaling dispatch; an overlay whose scale is below [`SCALE_EPSILON`] is skipped.
///
/// # Errors
///
/// Fails when `overlays` and `scales` differ in length or on a shape, dtype or device mismatch.
pub fn apply_loras(
    out: &Tensor,
    x: &Tensor,
    overlays: &[LoraOverlay],
    scales: &[f32],
) -> Result<Tensor> {
    let _ = (out, x, overlays, scales);
    not_implemented("lora::apply_loras")
}

/// The overlays of `K` adapters on one projection, rank-concatenated.
#[derive(Debug)]
pub struct LoraStack {
    /// `[(adapter index, rank)]` in column order of `a_cat_t`.
    slices: Vec<(usize, usize)>,
    a_cat_t: Tensor,
    b_cat_t: Tensor,
    /// `B_cat^T` with the scale folded in, by scale vector (bit patterns), most recent last.
    scaled: Mutex<Vec<(Vec<u32>, Tensor)>>,
}

impl LoraStack {
    /// Stacks overlays; each part is `(adapter index, overlay)`: the adapter index selects the
    /// entry of the scale slice later given to [`Self::apply`] (an adapter may lack this
    /// projection, so the indices need not be consecutive).
    ///
    /// # Errors
    ///
    /// Fails on an empty list, a rank of zero, or overlays with different input or output sizes.
    pub fn new(parts: &[(usize, &LoraOverlay)]) -> Result<Self> {
        let _ = parts;
        not_implemented("lora::LoraStack::new")
    }

    /// Total rank `R` of the stack.
    #[must_use]
    pub fn total_rank(&self) -> usize {
        self.slices.iter().map(|&(_, r)| r).sum()
    }

    /// `(adapter index, rank)` of every stacked adapter, in column order.
    #[must_use]
    pub fn slices(&self) -> &[(usize, usize)] {
        &self.slices
    }

    /// Whether any adapter of the stack has a scale above [`SCALE_EPSILON`] in `scales`
    /// (positional by adapter index, a missing entry counts as 0).
    #[must_use]
    pub fn is_active(&self, scales: &[f32]) -> bool {
        self.slices
            .iter()
            .any(|&(a, _)| scales.get(a).copied().unwrap_or(0.0).abs() > SCALE_EPSILON)
    }

    /// `out + ((x @ A_cat^T) @ (gate * B_cat^T))` where `gate` repeats each adapter's scale over
    /// its rank columns; returns `out` untouched (no dispatch) when no scale is active. `out` and
    /// `x` have the same leading dimensions; the result has the dtype of `out`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn apply(&self, out: &Tensor, x: &Tensor, scales: &[f32]) -> Result<Tensor> {
        let _ = (out, x, scales, &self.scaled, &self.a_cat_t, &self.b_cat_t);
        not_implemented("lora::LoraStack::apply")
    }
}

/// One adapter's overlays for the seven projections of one decoder layer.
#[derive(Debug, Clone, Default)]
pub struct LoraAdapterLayer {
    /// `self_attn.q_proj`.
    pub q: Option<LoraOverlay>,
    /// `self_attn.k_proj`.
    pub k: Option<LoraOverlay>,
    /// `self_attn.v_proj`.
    pub v: Option<LoraOverlay>,
    /// `self_attn.o_proj`.
    pub o: Option<LoraOverlay>,
    /// `mlp.gate_proj`.
    pub gate: Option<LoraOverlay>,
    /// `mlp.up_proj`.
    pub up: Option<LoraOverlay>,
    /// `mlp.down_proj`.
    pub down: Option<LoraOverlay>,
}

impl LoraAdapterLayer {
    /// Takes the overlays of layer `layer_prefix` (`model.layers.3`) out of an adapter file.
    ///
    /// # Errors
    ///
    /// As [`LoraOverlay::take`].
    pub fn load(raw: &mut RawTensors, layer_prefix: &str, dtype: DType) -> Result<Self> {
        let _ = (raw, layer_prefix, dtype);
        not_implemented("lora::LoraAdapterLayer::load")
    }

    /// Whether the adapter has no overlay in this layer.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.q.is_none()
            && self.k.is_none()
            && self.v.is_none()
            && self.o.is_none()
            && self.gate.is_none()
            && self.up.is_none()
            && self.down.is_none()
    }
}

/// The stacked multi-adapter overlays of one decoder layer (`MlxStackedLoraLayer`); what a
/// `Qwen3Block` applies.
#[derive(Debug, Default)]
pub struct BlockLoras {
    /// Stack on `q_proj`.
    pub q: Option<LoraStack>,
    /// Stack on `k_proj`.
    pub k: Option<LoraStack>,
    /// Stack on `v_proj`.
    pub v: Option<LoraStack>,
    /// Stack on `o_proj`.
    pub o: Option<LoraStack>,
    /// Stack on the gate half of the fused gate/up projection.
    pub gate: Option<LoraStack>,
    /// Stack on the up half of the fused gate/up projection.
    pub up: Option<LoraStack>,
    /// Stack on `down_proj`.
    pub down: Option<LoraStack>,
}

impl BlockLoras {
    /// Stacks the layer overlays of the mounted adapters; the position in `adapters` is the
    /// adapter index (mount order = the order of the scale slice).
    ///
    /// # Errors
    ///
    /// As [`LoraStack::new`].
    pub fn stack(adapters: &[&LoraAdapterLayer]) -> Result<Self> {
        let _ = adapters;
        not_implemented("lora::BlockLoras::stack")
    }

    /// Whether any projection of the layer has an active adapter under `scales`.
    #[must_use]
    pub fn is_active(&self, scales: &[f32]) -> bool {
        [
            &self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down,
        ]
        .into_iter()
        .flatten()
        .any(|s| s.is_active(scales))
    }
}
