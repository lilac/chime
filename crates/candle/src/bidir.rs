//! Bidirectional encoder blocks (the analogue of the tensor half of `BidirEditTagger` in
//! `chime-voice` and of the Tier-2 `BidirListwiseJudge` in `chime-neural`): an **unmasked**
//! Qwen3 encoder stack and the small `f32` MLP heads that read it.
//!
//! ```text
//! embeddings [b, s, d]
//!   -> n x BidirBlock   (the kit's Qwen3Block: fused QKV, per-head q/k norm, RoPE from position 0,
//!                        attention with NO mask: every position sees every position, GQA inside
//!                        the kernel, no KV cache, no autoregression; fused gate/up SwiGLU)
//!   -> RMS norm         -> hidden [b, s, d]
//! hidden rows at a few positions -> f32 -> MlpHead / Linear heads -> logits
//! ```
//!
//! # Where the numerics come from
//!
//! Everything is composed from kit pieces ([`Qwen3Block`], [`attn::sdpa`] with [`Mask::None`],
//! [`RopeTables`], [`Linear`]); this module adds no kernel. The activation dtype is chosen by the
//! caller (the Pinyin judge runs in `F16`; the edit tagger, which the MLX engine runs in `BF16`,
//! computes in `F32` on candle, see `chime-voice`'s `candle::tagger`): the norms are converted to
//! it once at load, the quantized projections keep their stored scales (the kernels accept scales
//! and activations of different float types) and accumulate in `F32`. The heads always run in
//! `F32` ([`MlpHead`], [`linear_f32`]): the rows they read are widened first, like the reference
//! engine does.
//!
//! # Checkpoint layout
//!
//! [`BidirEncoder::load`] reads the Qwen3 names of every pack: `model.layers.{i}.input_layernorm`,
//! `self_attn.{q,k,v,o}_proj` (+ optional `.bias`), `self_attn.{q,k}_norm`,
//! `post_attention_layernorm`, `mlp.{gate,up,down}_proj` and `model.norm`. The embedding table and
//! the heads are the caller's: `Embedding::load` (`model.embed_tokens`), [`MlpHead::load`]
//! (`action_head`, `punct_head`, `utt_head`, `score_head`) and [`linear_f32`] (`ent_q`, `ent_k`).
//!
//! Note: sequences are processed one at a time (`batch == 1` is the fast path); a padded batch of
//! sequences of different lengths needs a key mask, which is not part of this module.

use crate::{
    attn::{self, Mask},
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{DType, Device, Error, Result, Tensor},
    loader::{RawTensors, layer_keys, take},
    norm::rms_norm,
    quant::{Linear, QuantSpec},
    rope::{RopeTables, RowPositions},
};

/// One unmasked bidirectional Qwen3 encoder layer: a [`Qwen3Block`] whose attention callback is
/// plain [`attn::sdpa`] with [`Mask::None`] (no KV cache, nothing is appended anywhere).
#[derive(Debug)]
pub struct BidirBlock {
    block: Qwen3Block,
}

impl BidirBlock {
    /// Loads layer `prefix` (`model.layers.3`) as [`Qwen3Block::load`] does (fused QKV and gate/up
    /// projections; the consumed tensors are removed from `raw`).
    ///
    /// # Errors
    ///
    /// Fails when a required tensor is missing, when shapes disagree with `cfg`, or when a
    /// projection fails to load.
    pub fn load(
        raw: &mut RawTensors,
        prefix: &str,
        cfg: BlockConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        Ok(Self {
            block: Qwen3Block::load(raw, prefix, cfg, quant)?,
        })
    }

    /// The layer hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &BlockConfig {
        self.block.config()
    }

    /// Runs the layer on `x[batch, seq, hidden]`: every position attends to every position of its
    /// own sequence. `ctx` carries the `RoPE` tables and the start position of every batch row
    /// (position `start + t` rotates token `t`).
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch or when the positions do not match the batch.
    pub fn forward(&self, x: &Tensor, ctx: &StepCtx<'_>) -> Result<Tensor> {
        let scale = self.block.config().attn_scale();
        self.block
            .forward(x, ctx, |q, k, v| attn::sdpa(q, k, v, scale, Mask::None))
    }

    /// Moves the layer to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            block: self.block.to_device(device)?,
        })
    }
}

/// Hyperparameters of a [`BidirEncoder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BidirConfig {
    /// The shape of every layer (and the RMS norm epsilon of the layers and of the final norm).
    pub block: BlockConfig,
    /// Number of layers (`model.layers.0` .. `model.layers.{layers - 1}`).
    pub layers: usize,
    /// `RoPE` base frequency (1e6 in every Chime model).
    pub rope_theta: f32,
    /// Longest sequence the encoder accepts: the `RoPE` tables cover the positions
    /// `0..max_positions` (a longer input is an error, not a clamp).
    pub max_positions: usize,
}

/// What [`BidirEncoder::forward_taps`] returns: the residual stream after every layer and the
/// final normalized hidden states (the intermediate values the golden tests compare).
#[derive(Debug)]
pub struct BidirTaps {
    /// `residuals[i]` is the residual stream `[batch, seq, hidden]` after layer `i`.
    pub residuals: Vec<Tensor>,
    /// `rms_norm(residuals.last(), model.norm)`, the output of [`BidirEncoder::forward`].
    pub hidden: Tensor,
}

/// An unmasked bidirectional Qwen3 encoder: `layers` x [`BidirBlock`] and the final RMS norm.
///
/// Built once per model; [`Self::forward`] is one multi-layer pass over a whole sequence with no
/// state, so it takes `&self` and may be called repeatedly.
#[derive(Debug)]
pub struct BidirEncoder {
    cfg: BidirConfig,
    dtype: DType,
    blocks: Vec<BidirBlock>,
    final_norm: Tensor,
    rope: RopeTables,
    /// Position 0 for a single sequence, uploaded once.
    start: RowPositions,
}

impl BidirEncoder {
    /// Loads `cfg.layers` layers (`model.layers.{i}`) and `model.norm.weight` out of `raw`,
    /// removing the consumed tensors. `quant` applies to the projections; `activation` is the
    /// dtype of the hidden states the encoder will be fed and returns (the norm weights are
    /// converted to it once). The `RoPE` tables are built on the device of the norm weight.
    ///
    /// # Errors
    ///
    /// Fails on an empty stack, a missing tensor, shapes that disagree with `cfg`, or a
    /// projection that cannot be loaded.
    pub fn load(
        raw: &mut RawTensors,
        cfg: BidirConfig,
        quant: Option<QuantSpec>,
        activation: DType,
    ) -> Result<Self> {
        if cfg.layers == 0 {
            return Err(Error::Msg("bidirectional encoder without layers".into()));
        }
        cast_norms(raw, cfg.layers, activation)?;
        // (no capacity from the count: it is a hostile file's to set, and the loop ends at the
        // first layer that the file lacks)
        let mut blocks = Vec::new();
        for i in 0..cfg.layers {
            blocks.push(BidirBlock::load(
                raw,
                &format!("model.layers.{i}"),
                cfg.block,
                quant,
            )?);
        }
        let final_norm = take(raw, "model.norm.weight")?;
        let final_norm = to_dtype(&final_norm, activation)?;
        if final_norm.dims() != [cfg.block.hidden] {
            return Err(Error::Msg(format!(
                "`model.norm.weight` has shape {:?}, expected [{}]",
                final_norm.shape(),
                cfg.block.hidden
            )));
        }
        let rope = RopeTables::new(
            cfg.block.head_dim,
            cfg.rope_theta,
            cfg.max_positions,
            final_norm.device(),
        )?;
        let start = rope.offset(0, 1)?;
        Ok(Self {
            cfg,
            dtype: activation,
            blocks,
            final_norm,
            rope,
            start,
        })
    }

    /// The hyperparameters the encoder was loaded with.
    #[must_use]
    pub const fn config(&self) -> &BidirConfig {
        &self.cfg
    }

    /// The dtype the encoder computes in (its input is converted to it when it differs).
    #[must_use]
    pub const fn dtype(&self) -> DType {
        self.dtype
    }

    /// The device of the weights.
    #[must_use]
    pub fn device(&self) -> &Device {
        self.final_norm.device()
    }

    /// Runs the whole stack over `h[batch, seq, hidden]` (token embeddings) and returns the
    /// final-normed hidden states `[batch, seq, hidden]` in the dtype of the encoder. One pass,
    /// no KV cache, `RoPE` positions `0..seq`, every position sees the whole sequence.
    ///
    /// # Errors
    ///
    /// Fails on an empty sequence, a sequence longer than `max_positions`, a hidden size that
    /// differs from the config, or a dtype or device mismatch.
    pub fn forward(&self, h: &Tensor) -> Result<Tensor> {
        self.run(h, None)
    }

    /// As [`Self::forward`], also returning the residual stream after every layer (the golden
    /// tests compare layers 0 and the last one). Keeps `layers` extra tensors alive: not for the
    /// hot path.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`].
    pub fn forward_taps(&self, h: &Tensor) -> Result<BidirTaps> {
        let mut residuals = Vec::with_capacity(self.blocks.len());
        let hidden = self.run(h, Some(&mut residuals))?;
        Ok(BidirTaps { residuals, hidden })
    }

    fn run(&self, h: &Tensor, mut taps: Option<&mut Vec<Tensor>>) -> Result<Tensor> {
        let (batch, seq, hidden) = h.dims3()?;
        if hidden != self.cfg.block.hidden {
            return Err(Error::Msg(format!(
                "bidirectional encoder: hidden size {hidden}, the model has {}",
                self.cfg.block.hidden
            )));
        }
        if seq == 0 || batch == 0 {
            return Err(Error::Msg("bidirectional encoder: empty input".into()));
        }
        if seq > self.cfg.max_positions {
            return Err(Error::Msg(format!(
                "bidirectional encoder: {seq} positions, the tables cover {}",
                self.cfg.max_positions
            )));
        }
        let own;
        let positions = if batch == 1 {
            &self.start
        } else {
            own = self.rope.offset(0, batch)?;
            &own
        };
        let ctx = StepCtx {
            rope: &self.rope,
            positions,
            lora_scales: &[],
        };
        let mut x = to_dtype(h, self.dtype)?;
        for block in &self.blocks {
            x = block.forward(&x, &ctx)?;
            if let Some(t) = taps.as_deref_mut() {
                t.push(x.clone());
            }
        }
        rms_norm(&x, &self.final_norm, self.cfg.block.rms_eps)
    }

    /// Moves the encoder to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let rope = self.rope.to_device(device)?;
        let start = rope.offset(0, 1)?;
        Ok(Self {
            cfg: self.cfg,
            dtype: self.dtype,
            blocks: self
                .blocks
                .iter()
                .map(|b| b.to_device(device))
                .collect::<Result<_>>()?,
            final_norm: self.final_norm.to_device(device)?,
            rope,
            start,
        })
    }
}

/// `t` in `dtype` (a clone when it already is).
fn to_dtype(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

/// Converts the norm weights of the first `layers` layers to `dtype` in place, so that no layer
/// converts them again on every call. The weights are the ones that the file HAS below `layers`
/// ([`layer_keys`]): the count is a hostile file's to set, and a walk up to it is not.
fn cast_norms(raw: &mut RawTensors, layers: usize, dtype: DType) -> Result<()> {
    let keys = layer_keys(
        raw,
        "model.layers",
        layers,
        &[
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ],
    );
    for key in keys {
        if let Some(t) = raw.get(&key)
            && t.dtype() != dtype
        {
            let converted = t.to_dtype(dtype)?;
            raw.insert(key, converted);
        }
    }
    Ok(())
}

/// Rows `positions` of `hidden[1, seq, dim]` (or `[seq, dim]`), widened to `F32`:
/// `[positions.len(), dim]`. The row numbers are checked on the host; the index tensor is built on
/// the device of `hidden`, so nothing waits for the GPU.
///
/// # Errors
///
/// Fails when `positions` is empty, a position is `>= seq`, or on a shape or device error.
pub fn gather_rows(hidden: &Tensor, positions: &[usize]) -> Result<Tensor> {
    let rows = match hidden.dims() {
        [1, _, _] => hidden.squeeze(0)?,
        [_, _] => hidden.clone(),
        other => {
            return Err(Error::Msg(format!(
                "gather_rows: expected [1, seq, dim] or [seq, dim], got {other:?}"
            )));
        }
    };
    let seq = rows.dim(0)?;
    if positions.is_empty() {
        return Err(Error::Msg("gather_rows: no positions".into()));
    }
    let mut ids = Vec::with_capacity(positions.len());
    for &p in positions {
        if p >= seq {
            return Err(Error::Msg(format!(
                "gather_rows: position {p} is outside the sequence of {seq}"
            )));
        }
        ids.push(u32::try_from(p).map_err(|_| Error::Msg(format!("gather_rows: position {p}")))?);
    }
    let index = Tensor::from_vec(ids, positions.len(), rows.device())?;
    to_dtype(&rows.contiguous()?.index_select(&index, 0)?, DType::F32)
}

/// Loads `{prefix}.weight` and the optional `{prefix}.bias` as a dense `F32` linear layer, whatever
/// dtype they are stored in (`BF16` in the Chime tagger pack): the heads of the bidirectional
/// models run in `F32`.
///
/// # Errors
///
/// Fails when the weight is missing, or when it is a packed quantized weight.
pub fn linear_f32(raw: &mut RawTensors, prefix: &str) -> Result<Linear> {
    for part in ["weight", "bias"] {
        let key = format!("{prefix}.{part}");
        if let Some(t) = raw.get(&key)
            && t.dtype() != DType::F32
            && t.dtype() != DType::U32
        {
            let converted = t.to_dtype(DType::F32)?;
            raw.insert(key, converted);
        }
    }
    Linear::load(raw, prefix, None)
}

/// A two-layer `F32` MLP head: `Linear(in -> width) + bias`, `SiLU`, `Linear(width -> out) +
/// bias` (`action_head`, `punct_head`, `utt_head` of the edit tagger, `score_head` of the
/// Tier-2 judge). Stored as `{prefix}.0.*` and `{prefix}.2.*`.
#[derive(Debug, Clone)]
pub struct MlpHead {
    first: Linear,
    second: Linear,
}

impl MlpHead {
    /// Loads `{prefix}.0.{weight,bias}` and `{prefix}.2.{weight,bias}` as `F32` linears.
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing, or when the two layers do not chain
    /// (`first.out_features != second.in_features`).
    pub fn load(raw: &mut RawTensors, prefix: &str) -> Result<Self> {
        let first = linear_f32(raw, &format!("{prefix}.0"))?;
        let second = linear_f32(raw, &format!("{prefix}.2"))?;
        if first.out_features() != second.in_features() {
            return Err(Error::Msg(format!(
                "`{prefix}`: the first layer has {} outputs, the second {} inputs",
                first.out_features(),
                second.in_features()
            )));
        }
        Ok(Self { first, second })
    }

    /// Number of inputs.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.first.in_features()
    }

    /// Number of outputs (the number of classes).
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.second.out_features()
    }

    /// `silu(x W0^T + b0) W2^T + b2` over the rows of `x[rows, in]`, in `F32` (an `x` of another
    /// float dtype is widened first).
    ///
    /// # Errors
    ///
    /// Fails when the last dimension of `x` is not `in_features`, or on a device mismatch.
    pub fn forward(&self, x: &Tensor) -> Result<Tensor> {
        let x = to_dtype(x, DType::F32)?;
        let hidden = self.first.forward(&x)?.silu()?;
        self.second.forward(&hidden)
    }

    /// Adds `shift[c]` to the bias of output class `c` (`b2 += shift`, in `F32`): how a logit
    /// prior is folded into a head at load time.
    ///
    /// # Errors
    ///
    /// Fails when `shift` is not one value per class or the head has no output bias.
    pub fn shift_output_bias(&mut self, shift: &[f32]) -> Result<()> {
        let (weight_t, bias) = match &self.second {
            Linear::Dense {
                weight_t,
                bias: Some(bias),
            } => (weight_t.clone(), bias.clone()),
            Linear::Dense { bias: None, .. } => {
                return Err(Error::Msg("shift_output_bias: the head has no bias".into()));
            }
            Linear::Affine { .. } => {
                return Err(Error::Msg(
                    "shift_output_bias: the head is quantized".into(),
                ));
            }
        };
        if shift.len() != self.second.out_features() {
            return Err(Error::Msg(format!(
                "shift_output_bias: {} values for {} classes",
                shift.len(),
                self.second.out_features()
            )));
        }
        let delta = Tensor::from_slice(shift, shift.len(), bias.device())?;
        let shifted = to_dtype(&bias, DType::F32)?.add(&delta)?;
        self.second = Linear::Dense {
            weight_t,
            bias: Some(shifted),
        };
        Ok(())
    }

    /// Moves the head to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            first: self.first.to_device(device)?,
            second: self.second.to_device(device)?,
        })
    }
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
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::type_complexity
)]
mod tests {
    use super::*;
    use crate::{
        device::{
            name,
            testing::{devices, diff, noise, tensor, to_f32},
        },
        embedding::Embedding,
    };

    const CFG: BlockConfig = BlockConfig {
        hidden: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        intermediate: 192,
        rms_eps: 1e-6,
    };
    const LAYERS: usize = 2;
    const THETA: f32 = 1e4;

    fn config() -> BidirConfig {
        BidirConfig {
            block: CFG,
            layers: LAYERS,
            rope_theta: THETA,
            max_positions: 32,
        }
    }

    /// The (host, f32) tensors of a tiny encoder with DENSE projections (so that an f64 reference
    /// can read the very weights the kernels use).
    struct Weights {
        by_name: Vec<(String, Vec<usize>, Vec<f32>)>,
    }

    impl Weights {
        fn new() -> Self {
            let mut by_name = Vec::new();
            let mut seed = 1u64;
            let mut mat = |name: String, n: usize, k: usize, scale: f32| {
                seed += 1;
                by_name.push((name, vec![n, k], noise(n * k, seed, scale)));
            };
            let c = &CFG;
            for l in 0..LAYERS {
                let p = format!("model.layers.{l}");
                mat(
                    format!("{p}.self_attn.q_proj.weight"),
                    c.q_dim(),
                    c.hidden,
                    0.2,
                );
                mat(
                    format!("{p}.self_attn.k_proj.weight"),
                    c.kv_dim(),
                    c.hidden,
                    0.2,
                );
                mat(
                    format!("{p}.self_attn.v_proj.weight"),
                    c.kv_dim(),
                    c.hidden,
                    0.2,
                );
                mat(
                    format!("{p}.self_attn.o_proj.weight"),
                    c.hidden,
                    c.q_dim(),
                    0.2,
                );
                mat(
                    format!("{p}.mlp.gate_proj.weight"),
                    c.intermediate,
                    c.hidden,
                    0.2,
                );
                mat(
                    format!("{p}.mlp.up_proj.weight"),
                    c.intermediate,
                    c.hidden,
                    0.2,
                );
                mat(
                    format!("{p}.mlp.down_proj.weight"),
                    c.hidden,
                    c.intermediate,
                    0.2,
                );
            }
            let mut norm = |name: String, n: usize| {
                seed += 1;
                let v: Vec<f32> = noise(n, seed, 0.3).iter().map(|x| x + 1.0).collect();
                by_name.push((name, vec![n], v));
            };
            for l in 0..LAYERS {
                let p = format!("model.layers.{l}");
                norm(format!("{p}.input_layernorm.weight"), c.hidden);
                norm(format!("{p}.post_attention_layernorm.weight"), c.hidden);
                norm(format!("{p}.self_attn.q_norm.weight"), c.head_dim);
                norm(format!("{p}.self_attn.k_norm.weight"), c.head_dim);
            }
            norm("model.norm.weight".into(), c.hidden);
            Self { by_name }
        }

        fn raw(&self, dtype: DType, device: &Device) -> RawTensors {
            self.by_name
                .iter()
                .map(|(n, shape, v)| (n.clone(), tensor(v, shape, dtype, device).unwrap()))
                .collect()
        }

        /// The weights as rounded to `dtype` (what the kernels actually see), widened to f64.
        fn get(&self, name: &str, dtype: DType) -> (Vec<usize>, Vec<f64>) {
            let (_, shape, v) = self.by_name.iter().find(|(n, ..)| n == name).unwrap();
            let t = tensor(v, shape, dtype, &Device::Cpu).unwrap();
            (
                shape.clone(),
                to_f32(&t).unwrap().iter().map(|&x| f64::from(x)).collect(),
            )
        }
    }

    /// What the child of `a_hostile_layer_count_is_an_error_at_once` is told: the layer count.
    const HOSTILE_LAYERS: &str = "CHIME_BIDIR_HOSTILE_LAYERS";

    /// The child: a load of the encoder of a file of `LAYERS` layers whose configuration says
    /// another count (nothing in the normal run of the test binary).
    #[test]
    fn child_loads_with_a_hostile_layer_count() {
        let Some(count) = crate::hostile::child_value(HOSTILE_LAYERS) else {
            return;
        };
        let layers: usize = count.parse().unwrap();
        let mut raw = Weights::new().raw(DType::F32, &Device::Cpu);
        let started = std::time::Instant::now();
        let err = BidirEncoder::load(
            &mut raw,
            BidirConfig { layers, ..config() },
            None,
            DType::F32,
        )
        .unwrap_err()
        .to_string();
        // the first layer that the file lacks, not a count that the file does not back
        assert!(err.contains(&format!("model.layers.{LAYERS}")), "{err}");
        eprintln!(
            "HOSTILE {layers} layers: `{err}` in {:?}",
            started.elapsed()
        );
    }

    /// The layer count of a configuration file is what a hostile pack says it is. A load of the
    /// encoder with 50 million, 10^9 or `usize::MAX` layers is the same error as one with the
    /// layer the file lacks, at once and with the memory of the file: the conversion of the norm
    /// weights walked the numbers up to the count (4 keys formatted and looked up per layer:
    /// minutes of a core for 10^9, before the first error of a load that was bound to fail at the
    /// first layer that the file lacks), and a vector reserved room for the count. The load runs in
    /// a child that is killed past 1 GiB or 20 s.
    #[test]
    fn a_hostile_layer_count_is_an_error_at_once() {
        for count in ["50000000", "1000000000", &usize::MAX.to_string()] {
            let run = crate::hostile::run_test(
                "bidir::tests::child_loads_with_a_hostile_layer_count",
                &[(HOSTILE_LAYERS, count)],
                crate::hostile::Limits {
                    rss_mib: 1024,
                    time: std::time::Duration::from_secs(20),
                },
            );
            assert!(run.passed(), "{count} layers: {run}");
        }
    }

    fn matmul_t(x: &[f64], rows: usize, k: usize, w: &[f64], n: usize) -> Vec<f64> {
        let mut y = vec![0f64; rows * n];
        for r in 0..rows {
            for j in 0..n {
                y[r * n + j] = (0..k).map(|i| x[r * k + i] * w[j * k + i]).sum();
            }
        }
        y
    }

    fn rms_rows(x: &[f64], n: usize, w: &[f64], eps: f64) -> Vec<f64> {
        x.chunks(n)
            .flat_map(|row| {
                let ms = row.iter().map(|v| v * v).sum::<f64>() / n as f64;
                let inv = 1.0 / (ms + eps).sqrt();
                row.iter().zip(w).map(move |(v, g)| v * inv * g)
            })
            .collect()
    }

    /// f64 reference of the whole encoder: `x[seq, hidden]` -> final-normed hidden, full
    /// (unmasked) attention, `RoPE` from position 0.
    fn reference(wts: &Weights, dtype: DType, x: &[f64], seq: usize) -> (Vec<Vec<f64>>, Vec<f64>) {
        let c = &CFG;
        let w = |n: &str| wts.get(n, dtype).1;
        let eps = f64::from(c.rms_eps);
        let mut h = x.to_vec();
        let mut residuals = Vec::new();
        for l in 0..LAYERS {
            let p = format!("model.layers.{l}");
            let hn = rms_rows(
                &h,
                c.hidden,
                &w(&format!("{p}.input_layernorm.weight")),
                eps,
            );
            let q = matmul_t(
                &hn,
                seq,
                c.hidden,
                &w(&format!("{p}.self_attn.q_proj.weight")),
                c.q_dim(),
            );
            let k = matmul_t(
                &hn,
                seq,
                c.hidden,
                &w(&format!("{p}.self_attn.k_proj.weight")),
                c.kv_dim(),
            );
            let v = matmul_t(
                &hn,
                seq,
                c.hidden,
                &w(&format!("{p}.self_attn.v_proj.weight")),
                c.kv_dim(),
            );
            // [seq, heads, d] -> per-head norm -> rope -> [heads, seq, d]
            let prep = |t: &[f64], heads: usize, norm: &str| -> Vec<f64> {
                let nw = w(&format!("{p}.self_attn.{norm}.weight"));
                let normed = rms_rows(t, c.head_dim, &nw, eps);
                let half = c.head_dim / 2;
                let mut out = vec![0f64; heads * seq * c.head_dim];
                for pos in 0..seq {
                    for hd in 0..heads {
                        let src = &normed[(pos * heads + hd) * c.head_dim..][..c.head_dim];
                        let dst = &mut out[(hd * seq + pos) * c.head_dim..][..c.head_dim];
                        for i in 0..half {
                            let f = f64::from(THETA).powf(-2.0 * i as f64 / c.head_dim as f64);
                            let (s, co) = (pos as f64 * f).sin_cos();
                            dst[i] = src[i] * co - src[i + half] * s;
                            dst[i + half] = src[i + half] * co + src[i] * s;
                        }
                    }
                }
                out
            };
            let qh = prep(&q, c.n_heads, "q_norm");
            let kh = prep(&k, c.n_kv_heads, "k_norm");
            // values [seq, kv_heads, d] -> [kv_heads, seq, d]
            let mut vh = vec![0f64; c.n_kv_heads * seq * c.head_dim];
            for pos in 0..seq {
                for hd in 0..c.n_kv_heads {
                    vh[(hd * seq + pos) * c.head_dim..][..c.head_dim].copy_from_slice(
                        &v[(pos * c.n_kv_heads + hd) * c.head_dim..][..c.head_dim],
                    );
                }
            }
            let g = c.n_heads / c.n_kv_heads;
            let scale = 1.0 / (c.head_dim as f64).sqrt();
            let mut attn = vec![0f64; seq * c.q_dim()];
            for hd in 0..c.n_heads {
                let kvh = hd / g;
                for i in 0..seq {
                    let qrow = &qh[(hd * seq + i) * c.head_dim..][..c.head_dim];
                    let scores: Vec<f64> = (0..seq)
                        .map(|j| {
                            let krow = &kh[(kvh * seq + j) * c.head_dim..][..c.head_dim];
                            scale * qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f64>()
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f64::MIN, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    for j in 0..seq {
                        let vrow = &vh[(kvh * seq + j) * c.head_dim..][..c.head_dim];
                        for d in 0..c.head_dim {
                            attn[i * c.q_dim() + hd * c.head_dim + d] += exps[j] / total * vrow[d];
                        }
                    }
                }
            }
            let o = matmul_t(
                &attn,
                seq,
                c.q_dim(),
                &w(&format!("{p}.self_attn.o_proj.weight")),
                c.hidden,
            );
            for (a, b) in h.iter_mut().zip(&o) {
                *a += b;
            }
            let hn = rms_rows(
                &h,
                c.hidden,
                &w(&format!("{p}.post_attention_layernorm.weight")),
                eps,
            );
            let gate = matmul_t(
                &hn,
                seq,
                c.hidden,
                &w(&format!("{p}.mlp.gate_proj.weight")),
                c.intermediate,
            );
            let up = matmul_t(
                &hn,
                seq,
                c.hidden,
                &w(&format!("{p}.mlp.up_proj.weight")),
                c.intermediate,
            );
            let act: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = matmul_t(
                &act,
                seq,
                c.intermediate,
                &w(&format!("{p}.mlp.down_proj.weight")),
                c.hidden,
            );
            for (a, b) in h.iter_mut().zip(&down) {
                *a += b;
            }
            residuals.push(h.clone());
        }
        let out = rms_rows(&h, c.hidden, &w("model.norm.weight"), eps);
        (residuals, out)
    }

    fn load(wts: &Weights, dtype: DType, device: &Device) -> BidirEncoder {
        let mut raw = wts.raw(dtype, device);
        let enc = BidirEncoder::load(&mut raw, config(), None, dtype).unwrap();
        assert!(raw.is_empty(), "every tensor is consumed: {:?}", raw.keys());
        enc
    }

    fn inputs(seq: usize, seed: u64, dtype: DType, device: &Device) -> (Tensor, Vec<f64>) {
        let x = tensor(
            &noise(seq * CFG.hidden, seed, 1.5),
            &[1, seq, CFG.hidden],
            dtype,
            device,
        )
        .unwrap();
        let host = to_f32(&x).unwrap().iter().map(|&v| f64::from(v)).collect();
        (x, host)
    }

    #[test]
    fn the_encoder_equals_the_f64_reference_on_every_device_and_dtype() {
        let wts = Weights::new();
        for device in devices() {
            // (dtype, allowed rms error relative to the output rms, allowed max error / peak)
            for (dtype, rel_rms, rel_max) in [
                (DType::F32, 2e-5, 1e-4),
                (DType::F16, 6e-3, 3e-2),
                (DType::BF16, 3e-2, 1.2e-1),
            ] {
                let enc = load(&wts, dtype, &device);
                for seq in [1usize, 2, 7, 19] {
                    let (x, host) = inputs(seq, 100 + seq as u64, dtype, &device);
                    let taps = enc.forward_taps(&x).unwrap();
                    assert_eq!(taps.residuals.len(), LAYERS);
                    assert_eq!(taps.hidden.dims(), [1, seq, CFG.hidden]);
                    assert_eq!(taps.hidden.dtype(), dtype);
                    let (res, want) = reference(&wts, dtype, &host, seq);
                    let got = to_f32(&taps.hidden).unwrap();
                    let want32: Vec<f32> = want.iter().map(|&v| v as f32).collect();
                    let (max, rms) = diff(&got, &want32);
                    let out_rms =
                        (want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64).sqrt();
                    let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
                    assert!(
                        f64::from(rms) < rel_rms * out_rms && f64::from(max) < rel_max * peak,
                        "{dtype:?} seq {seq} on {}: max {max} (peak {peak}) rms {rms} (output rms \
                         {out_rms})",
                        name(&device)
                    );
                    // the residual after the last layer is what the final norm normalizes
                    let last = to_f32(taps.residuals.last().unwrap()).unwrap();
                    let last_want: Vec<f32> = res[LAYERS - 1].iter().map(|&v| v as f32).collect();
                    let (rmax, _) = diff(&last, &last_want);
                    let rpeak = res[LAYERS - 1].iter().fold(0f64, |m, v| m.max(v.abs()));
                    assert!(
                        f64::from(rmax) < rel_max * rpeak,
                        "{dtype:?} seq {seq}: residual max {rmax} (peak {rpeak})"
                    );
                    // forward == forward_taps().hidden
                    assert_eq!(to_f32(&enc.forward(&x).unwrap()).unwrap(), got);
                }
            }
        }
    }

    #[test]
    fn every_position_sees_the_whole_sequence() {
        let wts = Weights::new();
        for device in devices() {
            let enc = load(&wts, DType::F32, &device);
            let (x, mut host) = inputs(6, 7, DType::F32, &device);
            let base = to_f32(&enc.forward(&x).unwrap()).unwrap();
            // change ONLY the last token: bidirectional attention moves the first position too
            for v in &mut host[5 * CFG.hidden..] {
                *v = -*v + 0.25;
            }
            let x2 = tensor(
                &host.iter().map(|&v| v as f32).collect::<Vec<_>>(),
                &[1, 6, CFG.hidden],
                DType::F32,
                &device,
            )
            .unwrap();
            let moved = to_f32(&enc.forward(&x2).unwrap()).unwrap();
            let (first_row_change, _) = diff(&base[..CFG.hidden], &moved[..CFG.hidden]);
            assert!(
                first_row_change > 1e-3,
                "position 0 must depend on the last token (changed by {first_row_change}) on {}",
                name(&device)
            );
            // The causal pass of the same layers differs, and layer 0 shows exactly how: its LAST
            // position sees the same keys in both modes, every earlier one does not.
            let (causal_layer0, causal_final) = {
                let mut raw = wts.raw(DType::F32, &device);
                let rope = RopeTables::new(CFG.head_dim, THETA, 32, &device).unwrap();
                let pos = rope.offset(0, 1).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                let mut h = x.clone();
                let mut layer0 = Vec::new();
                for l in 0..LAYERS {
                    let b = Qwen3Block::load(&mut raw, &format!("model.layers.{l}"), CFG, None)
                        .unwrap();
                    h = b
                        .forward(&h, &ctx, |q, k, v| {
                            attn::sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                        })
                        .unwrap();
                    if l == 0 {
                        layer0 = to_f32(&h).unwrap();
                    }
                }
                let w = take(&mut raw, "model.norm.weight").unwrap();
                (
                    layer0,
                    to_f32(&rms_norm(&h, &w, CFG.rms_eps).unwrap()).unwrap(),
                )
            };
            let layer0 = to_f32(&enc.forward_taps(&x).unwrap().residuals[0]).unwrap();
            let (last, _) = diff(&layer0[5 * CFG.hidden..], &causal_layer0[5 * CFG.hidden..]);
            assert!(
                last < 1e-4,
                "layer 0, last position differs between modes: {last}"
            );
            let (first, _) = diff(&layer0[..CFG.hidden], &causal_layer0[..CFG.hidden]);
            assert!(
                first > 1e-2,
                "layer 0, position 0 is causal in a bidirectional pass ({first})"
            );
            let (vs_causal, _) = diff(&base, &causal_final);
            assert!(
                vs_causal > 1e-2,
                "bidirectional equals causal ({vs_causal})"
            );
        }
    }

    #[test]
    fn a_batch_equals_its_rows_and_devices_agree() {
        let wts = Weights::new();
        let mut per_device: Vec<Vec<f32>> = Vec::new();
        for device in devices() {
            let enc = load(&wts, DType::F32, &device);
            let (x, _) = {
                let v = noise(3 * 5 * CFG.hidden, 55, 1.5);
                (
                    tensor(&v, &[3, 5, CFG.hidden], DType::F32, &device).unwrap(),
                    v,
                )
            };
            let batch = to_f32(&enc.forward(&x).unwrap()).unwrap();
            for b in 0..3 {
                let row = x.narrow(0, b, 1).unwrap();
                let solo = to_f32(&enc.forward(&row).unwrap()).unwrap();
                let (max, _) = diff(&batch[b * 5 * CFG.hidden..(b + 1) * 5 * CFG.hidden], &solo);
                assert!(
                    max < 1e-4,
                    "row {b} of the batch differs from its solo pass: {max}"
                );
            }
            per_device.push(batch);
        }
        if let [cpu, gpu] = &per_device[..] {
            let (max, rms) = diff(cpu, gpu);
            assert!(max < 2e-3 && rms < 2e-4, "cpu vs gpu: max {max} rms {rms}");
        }
    }

    #[test]
    fn the_public_types_are_send_and_sync() {
        fn check<T: Send + Sync>() {}
        check::<BidirBlock>();
        check::<BidirEncoder>();
        check::<BidirTaps>();
        check::<MlpHead>();
    }

    #[test]
    fn the_encoder_rejects_what_it_cannot_run() {
        let wts = Weights::new();
        let enc = load(&wts, DType::F32, &Device::Cpu);
        let long = Tensor::zeros((1, 33, CFG.hidden), DType::F32, &Device::Cpu).unwrap();
        let err = enc.forward(&long).unwrap_err().to_string();
        assert!(err.contains("33 positions"), "{err}");
        let narrow = Tensor::zeros((1, 3, CFG.hidden - 1), DType::F32, &Device::Cpu).unwrap();
        assert!(enc.forward(&narrow).is_err());
        let empty = Tensor::zeros((1, 0, CFG.hidden), DType::F32, &Device::Cpu).unwrap();
        assert!(enc.forward(&empty).is_err());
        // a missing tensor and an empty stack are load errors that name the culprit
        let mut raw = wts.raw(DType::F32, &Device::Cpu);
        raw.remove("model.layers.1.mlp.down_proj.weight");
        let err = BidirEncoder::load(&mut raw, config(), None, DType::F32)
            .unwrap_err()
            .to_string();
        assert!(err.contains("model.layers.1.mlp.down_proj"), "{err}");
        let mut raw = wts.raw(DType::F32, &Device::Cpu);
        let none = BidirConfig {
            layers: 0,
            ..config()
        };
        assert!(BidirEncoder::load(&mut raw, none, None, DType::F32).is_err());
    }

    #[test]
    fn the_encoder_moves_between_devices() {
        let wts = Weights::new();
        let devs = devices();
        let enc = load(&wts, DType::F32, &Device::Cpu);
        for device in &devs {
            let moved = enc.to_device(device).unwrap();
            let (x, _) = inputs(4, 9, DType::F32, device);
            let (x_cpu, _) = inputs(4, 9, DType::F32, &Device::Cpu);
            let (max, _) = diff(
                &to_f32(&moved.forward(&x).unwrap()).unwrap(),
                &to_f32(&enc.forward(&x_cpu).unwrap()).unwrap(),
            );
            assert!(max < 2e-3, "moved to {}: {max}", name(device));
        }
    }

    #[test]
    fn gather_rows_widens_and_checks_positions() {
        for device in devices() {
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let v: Vec<f32> = (0..5 * 4).map(|i| i as f32 * 0.5).collect();
                let h = tensor(&v, &[1, 5, 4], dtype, &device).unwrap();
                let rows = gather_rows(&h, &[4, 0, 2, 2]).unwrap();
                assert_eq!((rows.dims(), rows.dtype()), (&[4, 4][..], DType::F32));
                let host = to_f32(&rows).unwrap();
                assert_eq!(&host[..4], &v[16..20]);
                assert_eq!(&host[4..8], &v[0..4]);
                assert_eq!(&host[8..12], &v[8..12]);
                assert_eq!(&host[12..16], &v[8..12]);
                // [seq, dim] input works too
                let flat = h.reshape((5, 4)).unwrap();
                assert_eq!(
                    to_f32(&gather_rows(&flat, &[1]).unwrap()).unwrap(),
                    &v[4..8]
                );
                assert!(gather_rows(&h, &[5]).is_err());
                assert!(gather_rows(&h, &[]).is_err());
            }
        }
    }

    /// `silu(x W0^T + b0) W2^T + b2` in f64 on host data.
    fn mlp_reference(
        x: &[f32],
        rows: usize,
        (w0, b0, w2, b2): (&[f32], &[f32], &[f32], &[f32]),
        (inp, width, out): (usize, usize, usize),
    ) -> Vec<f32> {
        let to64 = |s: &[f32]| s.iter().map(|&v| f64::from(v)).collect::<Vec<_>>();
        let mut h = matmul_t(&to64(x), rows, inp, &to64(w0), width);
        for (i, v) in h.iter_mut().enumerate() {
            *v += f64::from(b0[i % width]);
            *v /= 1.0 + (-*v).exp();
        }
        let mut y = matmul_t(&h, rows, width, &to64(w2), out);
        for (i, v) in y.iter_mut().enumerate() {
            *v += f64::from(b2[i % out]);
        }
        y.iter().map(|&v| v as f32).collect()
    }

    #[test]
    fn mlp_head_is_an_f32_mlp_whatever_the_stored_dtype() {
        let (inp, width, out, rows) = (96usize, 40usize, 5usize, 7usize);
        let w0 = noise(width * inp, 1, 0.3);
        let b0 = noise(width, 2, 0.3);
        let w2 = noise(out * width, 3, 0.3);
        let b2 = noise(out, 4, 0.3);
        let x = noise(rows * inp, 5, 2.0);
        for device in devices() {
            for stored in [DType::F32, DType::BF16, DType::F16] {
                let mut raw = RawTensors::new();
                for (n, v, shape) in [
                    ("h.0.weight", &w0, vec![width, inp]),
                    ("h.0.bias", &b0, vec![width]),
                    ("h.2.weight", &w2, vec![out, width]),
                    ("h.2.bias", &b2, vec![out]),
                ] {
                    raw.insert(n.into(), tensor(v, &shape, stored, &device).unwrap());
                }
                let head = MlpHead::load(&mut raw, "h").unwrap();
                assert!(raw.is_empty());
                assert_eq!((head.in_features(), head.out_features()), (inp, out));
                // the reference sees the weights as stored (rounded to `stored`)
                let rounded = |v: &Vec<f32>, shape: &[usize]| {
                    to_f32(&tensor(v, shape, stored, &Device::Cpu).unwrap()).unwrap()
                };
                let (rw0, rb0, rw2, rb2) = (
                    rounded(&w0, &[width, inp]),
                    rounded(&b0, &[width]),
                    rounded(&w2, &[out, width]),
                    rounded(&b2, &[out]),
                );
                let want = mlp_reference(&x, rows, (&rw0, &rb0, &rw2, &rb2), (inp, width, out));
                let xt = tensor(&x, &[rows, inp], DType::F32, &device).unwrap();
                let y = head.forward(&xt).unwrap();
                assert_eq!((y.dims(), y.dtype()), (&[rows, out][..], DType::F32));
                let (max, _) = diff(&to_f32(&y).unwrap(), &want);
                assert!(max < 2e-5, "{stored:?} on {}: {max}", name(&device));
                // a half-precision input is widened, not rejected
                let xh = xt.to_dtype(DType::F16).unwrap();
                assert_eq!(head.forward(&xh).unwrap().dtype(), DType::F32);

                // the output bias shift is `b2 += shift` in f32
                let shift: Vec<f32> = (0..out).map(|c| -(0.5 + c as f32).ln()).collect();
                let mut shifted = head.clone();
                shifted.shift_output_bias(&shift).unwrap();
                let (y0, y1) = (
                    to_f32(&y).unwrap(),
                    to_f32(&shifted.forward(&xt).unwrap()).unwrap(),
                );
                for (i, (a, b)) in y0.iter().zip(&y1).enumerate() {
                    let d = b - a - shift[i % out];
                    assert!(d.abs() < 2e-5, "shift at {i}: {d}");
                }
                assert!(shifted.shift_output_bias(&shift[1..]).is_err());
            }
        }
    }

    #[test]
    fn mlp_head_rejects_mismatched_layers_and_quantized_weights() {
        let mut raw = RawTensors::new();
        let d = Device::Cpu;
        raw.insert(
            "h.0.weight".into(),
            tensor(&noise(8 * 4, 1, 1.0), &[8, 4], DType::F32, &d).unwrap(),
        );
        raw.insert(
            "h.0.bias".into(),
            tensor(&noise(8, 2, 1.0), &[8], DType::F32, &d).unwrap(),
        );
        raw.insert(
            "h.2.weight".into(),
            tensor(&noise(3 * 7, 3, 1.0), &[3, 7], DType::F32, &d).unwrap(),
        );
        raw.insert(
            "h.2.bias".into(),
            tensor(&noise(3, 4, 1.0), &[3], DType::F32, &d).unwrap(),
        );
        let err = MlpHead::load(&mut raw, "h").unwrap_err().to_string();
        assert!(
            err.contains("8 outputs") && err.contains("7 inputs"),
            "{err}"
        );
        let mut raw = RawTensors::new();
        raw.insert(
            "q.weight".into(),
            Tensor::zeros((4, 8), DType::U32, &d).unwrap(),
        );
        assert!(linear_f32(&mut raw, "q").is_err());
        assert!(linear_f32(&mut RawTensors::new(), "absent").is_err());
    }

    /// The Pinyin pack's backbone under bidirectional attention against the oracle's `mask_modes`
    /// group (layer 0, layer 11 and the final hidden of four sequences): a real 12-layer 4-bit
    /// model, F16 activations, judged with the calibrated `candle_tol` of both MLX builds on
    /// every device. Skips (prints SKIP, passes) without `CHIME_GOLDEN_DIR` and `CHIME_MODELS`;
    /// `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure.
    #[test]
    fn the_pinyin_backbone_reproduces_the_mask_modes_goldens() {
        use chime_golden::{Golden, judge};

        let require =
            std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0");
        let skip = |what: &str| {
            assert!(
                !require,
                "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
            );
            eprintln!("SKIP: {what}");
        };
        let Some(golden_root) = std::env::var_os("CHIME_GOLDEN_DIR") else {
            return skip("CHIME_GOLDEN_DIR");
        };
        let pack = std::env::var_os("CHIME_MODELS")
            .map(|m| std::path::Path::new(&m).join("base/neural"))
            .filter(|p| p.join("model.safetensors").is_file());
        let Some(pack) = pack else {
            return skip("CHIME_MODELS/base/neural");
        };
        let pinyin = BidirConfig {
            block: BlockConfig {
                hidden: 1024,
                n_heads: 16,
                n_kv_heads: 8,
                head_dim: 128,
                intermediate: 3072,
                rms_eps: 1e-6,
            },
            layers: 12,
            rope_theta: 1e6,
            max_positions: 1024,
        };
        for device in devices() {
            let mut raw =
                crate::loader::load_raw_tensors(&pack.join("model.safetensors"), &device).unwrap();
            let embed =
                Embedding::load(&mut raw, "model.embed_tokens", Some(QuantSpec::new(8, 64)))
                    .unwrap();
            let enc = BidirEncoder::load(&mut raw, pinyin, Some(QuantSpec::new(4, 64)), DType::F16)
                .unwrap();
            for build in [Some("alt_mlx_0.32.2"), None] {
                let golden = Golden::open(std::path::Path::new(&golden_root), build).unwrap();
                let group = golden.group("mask_modes").unwrap();
                let (mut judged, mut failures) = (0usize, Vec::new());
                let mut worst = (0f64, 0f64);
                for case in group.cases() {
                    let id = case["id"].as_str().unwrap();
                    let tokens: Vec<u32> = case["tokens"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|t| u32::try_from(t.as_u64().unwrap()).unwrap())
                        .collect();
                    let h = embed.lookup_batch(&tokens, 1, tokens.len()).unwrap();
                    let taps = enc.forward_taps(&h).unwrap();
                    for (tap, got) in [
                        ("bidir_h_layer0", &taps.residuals[0]),
                        ("bidir_h_layer11", &taps.residuals[11]),
                        ("bidir_h_final", &taps.hidden),
                    ] {
                        let key = format!("{id}.{tap}");
                        let want = group.tensor(&key).unwrap();
                        let tol = golden.tolerances().get("mask_modes", &key).unwrap();
                        let got = to_f32(got).unwrap();
                        let (max, rms) = diff(&got, &want.data);
                        worst.0 = worst.0.max(f64::from(max) / tol.max_abs);
                        worst.1 = worst.1.max(f64::from(rms) / tol.rms);
                        judged += 1;
                        if let Err(e) = judge(
                            &format!("mask_modes/{key} on {}", name(&device)),
                            &got,
                            &want.data,
                            tol,
                        ) {
                            failures.push(e);
                        }
                    }
                }
                eprintln!(
                    "mask_modes on {} vs {}: {judged} tensors, worst max_abs ratio {:.3}, worst \
                     rms ratio {:.3}",
                    name(&device),
                    build.unwrap_or("primary 0.32.5 NAX"),
                    worst.0,
                    worst.1
                );
                assert_eq!(judged, 12, "mask_modes has 4 sequences x 3 taps");
                assert!(failures.is_empty(), "{}", failures.join("\n"));
            }
        }
    }
}
