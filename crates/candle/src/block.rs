//! The Qwen3 decoder layer shared by the neural, voice and rewrite engines (the analogue of the
//! private `forward_layer` of `mlx_backend.rs`, `voice/model.rs` and `rewrite/model.rs`).
//!
//! ```text
//! h -> rms_norm(input_ln) -> fused QKV (+bias, +LoRA per slice)
//!   -> per-head q/k RMS norm -> RoPE (per-row positions) -> [attend: KV append + attention]
//!   -> o_proj (+LoRA) -> residual -> rms_norm(post_ln) -> fused gate/up -> silu(gate) * up
//!   -> down_proj (+LoRA) -> residual
//! ```
//!
//! The block owns the weights and the arithmetic; it does **not** own the KV cache or the mask:
//! the caller passes an `attend` closure that receives the rotated `q` and the new `k`, `v` and
//! returns the attention output. The kit supplies the closures for every Chime use
//! (`kv::CachedStep::attend` for one sequence, `kv::RaggedStep::attend` for beams and candidates,
//! plain `attn::sdpa` for full-sequence passes), so one block serves prefill, incremental decode,
//! ragged beam steps, candidate scoring and bidirectional encoders alike.
//!
//! # Dispatches per layer
//!
//! Composed from candle kernels a decode step costs ~21 dispatches per layer (norm, fused QKV,
//! q/k copy + norm + `RoPE`, two KV appends, attention, output re-layout, `o_proj`, residual,
//! norm, fused gate/up, silu, mul, `down_proj`, residual). Every call site is a function of the kit
//! (`norm`, `rope`, `kv`, `attn`) so that the fused kernels of WS-O replace them one by one.

use crate::{
    device::{Device, Result, Tensor, not_implemented},
    loader::RawTensors,
    lora::BlockLoras,
    quant::QuantSpec,
    rope::{RopeTables, RowPositions},
};

/// Hyperparameters of one decoder layer.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlockConfig {
    /// Model dimension.
    pub hidden: usize,
    /// Number of query heads.
    pub n_heads: usize,
    /// Number of key/value heads (`n_heads` must be a multiple).
    pub n_kv_heads: usize,
    /// Head dimension (128 in all Chime models).
    pub head_dim: usize,
    /// Feed-forward width.
    pub intermediate: usize,
    /// RMS norm epsilon (1e-6).
    pub rms_eps: f32,
}

impl BlockConfig {
    /// Width of the query projection (`n_heads * head_dim`).
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.n_heads * self.head_dim
    }

    /// Width of the key (and of the value) projection (`n_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads * self.head_dim
    }

    /// The attention scale `1 / sqrt(head_dim)`.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn attn_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

/// What every layer of one model step shares: the `RoPE` tables, the per-row start positions and
/// the `LoRA` scales. Build it once per step.
#[derive(Debug, Clone, Copy)]
pub struct StepCtx<'a> {
    /// The cosine / sine tables.
    pub rope: &'a RopeTables,
    /// The start position of every batch row of the step.
    pub positions: &'a RowPositions,
    /// Scales of the mounted adapters, positional in mount order; empty means none active.
    pub lora_scales: &'a [f32],
}

/// One Qwen3 decoder layer with fused QKV and fused gate/up projections.
#[derive(Debug)]
pub struct Qwen3Block {
    cfg: BlockConfig,
    loras: BlockLoras,
}

impl Qwen3Block {
    /// Loads layer `prefix` (`model.layers.3`): `input_layernorm`, `post_attention_layernorm`,
    /// `self_attn.{q,k,v,o}_proj` (with optional `.bias`, fused into one QKV projection),
    /// `self_attn.{q,k}_norm` (optional), `mlp.{gate,up,down}_proj` (gate and up fused).
    /// `quant` applies to the projections (the norms are always dense). Consumed tensors are
    /// removed from `raw`.
    ///
    /// # Errors
    ///
    /// Fails when a required tensor is missing, when shapes disagree with `cfg`, or when a
    /// projection fails to load or fuse.
    pub fn load(
        raw: &mut RawTensors,
        prefix: &str,
        cfg: BlockConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        let _ = (raw, prefix, cfg, quant);
        not_implemented("block::Qwen3Block::load")
    }

    /// The layer hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &BlockConfig {
        &self.cfg
    }

    /// Mounts the stacked adapters of this layer (replacing the previous ones).
    pub fn set_loras(&mut self, loras: BlockLoras) {
        self.loras = loras;
    }

    /// Runs the layer on `x[batch, seq, hidden]`.
    ///
    /// `attend(q, k, v)` receives the rotated queries `[batch, n_heads, seq, head_dim]`
    /// (contiguous), the rotated new keys and the new values `[batch, n_kv_heads, seq, head_dim]`
    /// (strided views are possible) and returns the attention output
    /// `[batch, n_heads, seq, head_dim]`; it is where the KV cache is appended to and the mask is
    /// applied. Position `ctx.positions.starts()[b] + t` rotates token `t` of row `b`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch, when the positions do not match the batch, or
    /// with the error of `attend`.
    pub fn forward<A>(&self, x: &Tensor, ctx: &StepCtx<'_>, attend: A) -> Result<Tensor>
    where
        A: FnOnce(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    {
        let _ = (x, ctx, attend);
        not_implemented("block::Qwen3Block::forward")
    }

    /// Moves the layer to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let _ = device;
        not_implemented("block::Qwen3Block::to_device")
    }
}

/// `silu(gate) * up`, elementwise (the `SwiGLU` activation of the feed-forward).
///
/// # Errors
///
/// Fails on a shape or dtype mismatch.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    let _ = (gate, up);
    not_implemented("block::silu_mul")
}
