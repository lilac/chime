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
//! Composed from candle kernels a decode step of several rows costs 17 dispatches per layer
//! (norm, fused QKV, q/k copy, q/k norm, q/k scale, q/k rotation, two KV appends, attention,
//! `o_proj`, residual + norm, fused gate/up, silu, mul, `down_proj`, residual; 16 for a single
//! row, which needs no copy). With the fused ops of [`crate::ops`] (the default, see
//! [`FusionPolicy`]) the input norm runs inside the QKV product, the residual add inside `o_proj`
//! and `down_proj`, and the post-attention norm, the gate/up product and `silu(gate) * up` are one
//! kernel: 6 dispatches fewer per layer (the ones whose operands have no active adapter: the `LoRA`
//! paths keep the composed code). Through [`Qwen3Block::forward_layer`] with the layer handle of
//! the KV owner (`step.layer(l, scale)`) the seven attention dispatches become two
//! ([`crate::ops::qk_rope_append`] and [`crate::ops::ragged_sdpa`]) or, for the rows of a beam
//! step and for the decode step of a single sequence, one ([`crate::ops::fused_attention`]). Every
//! call site is a function of the kit (`norm`,
//! `rope`, `kv`, `attn`, [`silu_mul`], `ops`) so that further fused kernels replace the composed
//! code one by one.
//!
//! The decode step of a single sequence (one row; [`FusionPolicy::decode_with`]: the voice decoder
//! chooses per model) fuses the products of that row as well when its policy says so, which the
//! policy of the Pinyin engine never does (a beam step has one row only when one beam is alive, and
//! its numbers must not depend on that): the input norm inside the QKV product, the residual add
//! inside `o_proj` and `down_proj`, the post-attention norm, the gate/up product and
//! `silu(gate) * up` in one kernel, and the layer handle of the KV owner takes the whole attention
//! (q / k norm, rotation, cache write, attention) in ONE dispatch ([`LayerAttend::attend_decode`],
//! which the block asks for first when the policy says so; with
//! `CHIME_CANDLE_FUSED_DECODE_ATTN=0` the handle takes the two dispatches of `attend_raw`): **5
//! dispatches per layer** with everything fused (6 with the two-dispatch attention, 12 composed; 7
//! with the residual adds fused only where the accelerators are, `CHIME_CANDLE_ONE_ROW=nax`, on a
//! GPU without them; 9 with the gate/up product alone).

use std::collections::HashSet;

use crate::{
    attn::{LayerAttend, RawQkv},
    device::{DType, Device, Error, Result, Tensor, is_empty},
    loader::{LoadOptions, RawTensors, take, take_bound},
    lora::{BlockLoras, LoraStack},
    norm::{add_rms_norm, rms_norm, rms_norm_heads},
    ops::{
        FusionPolicy, linear_residual, linear_residual_decode, norm_product_is_safe,
        norm_product_is_safe_from, rms_norm_gate_up_swiglu, rms_norm_gate_up_swiglu_decode,
        rms_norm_linear, rms_norm_linear_decode,
    },
    profile,
    quant::{Linear, QuantSpec},
    rope::{RopeTables, RowPositions, rope_rows},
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

/// The widths a [`BlockConfig`] implies, all overflow checked.
#[derive(Debug, Clone, Copy)]
struct Widths {
    /// `q_dim`.
    q: usize,
    /// Output width of the fused QKV projection, `q + 2 * kv`.
    qkv: usize,
    /// Output width of the fused gate/up projection, `2 * intermediate`.
    gate_up: usize,
}

impl BlockConfig {
    /// Width of the query projection (`n_heads * head_dim`; saturates for a configuration whose
    /// product overflows, which [`Qwen3Block::load`] rejects).
    #[must_use]
    pub const fn q_dim(&self) -> usize {
        self.n_heads.saturating_mul(self.head_dim)
    }

    /// Width of the key (and of the value) projection (`n_kv_heads * head_dim`; saturates like
    /// [`Self::q_dim`]).
    #[must_use]
    pub const fn kv_dim(&self) -> usize {
        self.n_kv_heads.saturating_mul(self.head_dim)
    }

    /// The widths of the config, `None` when a dimension is zero, the query heads are not a
    /// multiple of the key/value heads, or a product overflows.
    fn widths(&self) -> Option<Widths> {
        let nonzero = [
            self.hidden,
            self.n_heads,
            self.n_kv_heads,
            self.head_dim,
            self.intermediate,
        ];
        if nonzero.contains(&0) || !self.n_heads.is_multiple_of(self.n_kv_heads) {
            return None;
        }
        let q = self.n_heads.checked_mul(self.head_dim)?;
        let kv = self.n_kv_heads.checked_mul(self.head_dim)?;
        Some(Widths {
            q,
            qkv: q.checked_add(kv.checked_mul(2)?)?,
            gate_up: self.intermediate.checked_mul(2)?,
        })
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
    input_norm: Tensor,
    /// Fused `[q | k | v]` projection, `hidden -> q_dim + 2 * kv_dim`.
    qkv: Linear,
    q_norm: Option<Tensor>,
    k_norm: Option<Tensor>,
    /// `[1; head_dim]` and the per-head weights of q then k, `[n_heads + n_kv_heads, 1, head_dim]`
    /// (present when the layer has both norms): the q and k norms run as ONE unweighted norm
    /// over all their heads followed by ONE broadcast product, and one rotation covers both.
    qk_norm: Option<(Tensor, Tensor)>,
    o_proj: Linear,
    post_norm: Tensor,
    /// Fused `[gate | up]` projection, `hidden -> 2 * intermediate`.
    gate_up: Linear,
    down: Linear,
    loras: BlockLoras,
    fusion: FusionPolicy,
    /// Which fused norm products the parameters of the layer allow (read once at load).
    norm_safety: NormSafety,
}

/// Whether the parameters of a layer allow the fused norm products of [`crate::ops`]: the decoded
/// weights times the norm weight must stay inside the range of `f16`
/// ([`crate::ops::norm_product_is_safe`]); a layer that does not runs the composed code for them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct NormSafety {
    /// The input norm with the QKV projection.
    qkv: bool,
    /// The post-attention norm with the gate/up projection.
    gate_up: bool,
}

/// What a load with `LoadOptions::with_bounds` knows about the parameters of a layer that the fused
/// norm products depend on (side entries of the loaded tensors, removed here): the largest
/// magnitude of the two norm weights, and of the scales and of the biases of the projections that
/// follow them (the fused or the separate ones). Without a load that knew, the fields are `None`
/// and the check reads the tensors back from the device (`ops::norm_product_is_safe`).
#[derive(Debug, Default)]
struct NormBounds {
    input_norm: Option<f32>,
    post_norm: Option<f32>,
    /// `(scales, biases)` of `q_proj`, `k_proj` and `v_proj` (or of `qkv_proj`).
    qkv: Option<(f32, f32)>,
    /// `(scales, biases)` of `gate_proj` and `up_proj` (or of `gate_up_proj`).
    gate_up: Option<(f32, f32)>,
}

impl NormBounds {
    /// Takes the side entries of the layer out of `raw`; `name` makes the name of a tensor of the
    /// layer.
    fn take(raw: &mut RawTensors, name: &dyn Fn(&str) -> String) -> Self {
        // the bound of the scales and of the biases of one projection (both or none; the entries
        // are removed whether or not the pair is complete)
        let mut projection = |proj: &str| {
            let scales = take_bound(raw, &name(&format!("{proj}.scales")));
            let biases = take_bound(raw, &name(&format!("{proj}.biases")));
            scales.zip(biases)
        };
        // the fused projection, or else the largest of the separate ones (all must be known)
        let mut group = |fused: &str, parts: &[&str]| {
            let fused = projection(fused);
            let parts: Vec<Option<(f32, f32)>> = parts.iter().map(|p| projection(p)).collect();
            fused.or_else(|| {
                let parts: Option<Vec<(f32, f32)>> = parts.into_iter().collect();
                parts.map(|v| {
                    v.into_iter().fold((0.0_f32, 0.0_f32), |(s, b), (ps, pb)| {
                        (s.max(ps), b.max(pb))
                    })
                })
            })
        };
        let qkv = group(
            "self_attn.qkv_proj",
            &["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
        );
        let gate_up = group("mlp.gate_up_proj", &["mlp.gate_proj", "mlp.up_proj"]);
        Self {
            input_norm: take_bound(raw, &name("input_layernorm.weight")),
            post_norm: take_bound(raw, &name("post_attention_layernorm.weight")),
            qkv,
            gate_up,
        }
    }

    /// Whether the fused norm product of `linear` after a norm with the largest weight `norm` is
    /// safe: from the bounds when the load computed them, else by `read_back`.
    fn safe(
        linear: &Linear,
        norm: Option<f32>,
        projection: Option<(f32, f32)>,
        read_back: impl FnOnce() -> Result<bool>,
    ) -> Result<bool> {
        match (linear.quantized(), norm, projection) {
            (Some(w), Some(norm), Some((scales, biases))) => Ok(norm_product_is_safe_from(
                f64::from(scales),
                f64::from(biases),
                w.bits(),
                f64::from(norm),
            )),
            _ => read_back(),
        }
    }
}

impl Qwen3Block {
    /// The options with which a load reads the layers `0` to `layers - 1` (named
    /// `{layer_prefix}.{index}`) of the files it reads: the `q`, `k` and `v` projections of a layer
    /// are read into the rows of one tensor `self_attn.qkv_proj`, `gate` and `up` into
    /// `mlp.gate_up_proj` (what [`Self::load`] makes by concatenation when it does not find them:
    /// the loaded tensors are bit for bit the same, without the copy and without the second set of
    /// buffers), and the bounds of the quantization parameters that [`Self::load`] needs come with
    /// the tensors (`LoadOptions::with_bounds`). A layer whose parts the file does not allow to
    /// fuse (see [`Linear::fusion`]) is loaded as it is.
    #[must_use]
    pub fn load_options(layer_prefix: &str, layers: usize) -> LoadOptions {
        Self::fusion_options(layer_prefix, layers).with_bounds()
    }

    /// [`Self::load_options`] without the bounds: for the layers that do not check the fused norm
    /// products (the rewrite engine's own layer).
    ///
    /// `layers` is the layer count of a configuration file, which a hostile pack can set to
    /// anything: the planner walks the layer indices that the FILE has under `layer_prefix` (below
    /// `layers`), not the numbers up to the count, so that a count of 10^9 costs what the file
    /// costs (a file that holds only some of the layers, one shard of a model split by layer, plans
    /// the layers it has).
    #[must_use]
    pub fn fusion_options(layer_prefix: &str, layers: usize) -> LoadOptions {
        let layer_prefix = layer_prefix.to_string();
        LoadOptions::new().fuse_planned(move |tensors| {
            let names: HashSet<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
            let under = format!("{layer_prefix}.");
            let mut present: Vec<usize> = names
                .iter()
                .filter_map(|name| name.strip_prefix(under.as_str())?.split('.').next())
                .filter_map(|index| index.parse::<usize>().ok())
                .filter(|&layer| layer < layers)
                .collect();
            present.sort_unstable();
            present.dedup();
            let mut groups = Vec::new();
            for layer in present {
                let prefix = format!("{layer_prefix}.{layer}");
                let part = |name: &str| format!("{prefix}.{name}");
                for (fused, parts) in [
                    (
                        "self_attn.qkv_proj",
                        vec!["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                    ),
                    ("mlp.gate_up_proj", vec!["mlp.gate_proj", "mlp.up_proj"]),
                ] {
                    let parts: Vec<String> = parts.into_iter().map(part).collect();
                    if let Some(group) = Linear::fusion(&names, &part(fused), &parts) {
                        groups.push(group);
                    }
                }
            }
            groups
        })
    }

    /// Loads layer `prefix` (`model.layers.3`): `input_layernorm`, `post_attention_layernorm`,
    /// `self_attn.{q,k,v,o}_proj` (with optional `.bias`, fused into one QKV projection),
    /// `self_attn.{q,k}_norm` (optional), `mlp.{gate,up,down}_proj` (gate and up fused).
    /// `quant` applies to the projections (the norms are always dense). Consumed tensors are
    /// removed from `raw`.
    ///
    /// # Errors
    ///
    /// Fails when `cfg` is degenerate (a zero dimension, query heads that are not a multiple of the
    /// key/value heads, widths that overflow: checked before any tensor is taken), when a required
    /// tensor is missing, when shapes disagree with `cfg`, or when a projection fails to load or
    /// fuse.
    pub fn load(
        raw: &mut RawTensors,
        prefix: &str,
        cfg: BlockConfig,
        quant: Option<QuantSpec>,
    ) -> Result<Self> {
        let widths = cfg
            .widths()
            .ok_or_else(|| Error::Msg(format!("`{prefix}`: invalid block config {cfg:?}")))?;
        let _span = profile::span("block");
        let name = |s: &str| format!("{prefix}.{s}");
        // what a load with `LoadOptions::with_bounds` knows about the parameters of the layer
        let norm_bounds = NormBounds::take(raw, &name);
        let input_norm = take(raw, &name("input_layernorm.weight"))?;
        // the fused projections come ready from a load that was asked for them
        // (`Self::load_options`), else they are made of the three and the two that are in `raw`
        let qkv =
            if let Some(qkv) = Linear::load_if_present(raw, &name("self_attn.qkv_proj"), quant)? {
                qkv
            } else {
                let q = Linear::load(raw, &name("self_attn.q_proj"), quant)?;
                let k = Linear::load(raw, &name("self_attn.k_proj"), quant)?;
                let v = Linear::load(raw, &name("self_attn.v_proj"), quant)?;
                let _fuse = profile::span("fuse");
                Linear::concat_outputs(&[&q, &k, &v])?
            };
        let q_norm = raw.remove(&name("self_attn.q_norm.weight"));
        let k_norm = raw.remove(&name("self_attn.k_norm.weight"));
        let o_proj = Linear::load(raw, &name("self_attn.o_proj"), quant)?;
        let post_norm = take(raw, &name("post_attention_layernorm.weight"))?;
        let gate_up = if let Some(gate_up) =
            Linear::load_if_present(raw, &name("mlp.gate_up_proj"), quant)?
        {
            gate_up
        } else {
            let gate = Linear::load(raw, &name("mlp.gate_proj"), quant)?;
            let up = Linear::load(raw, &name("mlp.up_proj"), quant)?;
            let _fuse = profile::span("fuse");
            Linear::concat_outputs(&[&gate, &up])?
        };
        let down = Linear::load(raw, &name("mlp.down_proj"), quant)?;
        let mut block = Self {
            cfg,
            input_norm,
            qkv,
            q_norm,
            k_norm,
            qk_norm: None,
            o_proj,
            post_norm,
            gate_up,
            down,
            loras: BlockLoras::default(),
            fusion: FusionPolicy::default(),
            norm_safety: NormSafety {
                qkv: false,
                gate_up: false,
            },
        };
        // The shapes are verified before anything is built from `cfg`: the fused norm below
        // broadcasts to `n_heads` rows, so a count that no weight backs must not reach it.
        block.check_shapes(prefix, widths)?;
        let safety = profile::span("norm_safety");
        block.norm_safety = NormSafety {
            qkv: NormBounds::safe(&block.qkv, norm_bounds.input_norm, norm_bounds.qkv, || {
                norm_product_is_safe(&block.input_norm, &block.qkv)
            })?,
            gate_up: NormBounds::safe(
                &block.gate_up,
                norm_bounds.post_norm,
                norm_bounds.gate_up,
                || norm_product_is_safe(&block.post_norm, &block.gate_up),
            )?,
        };
        drop(safety);
        let _qk = profile::span("qk_norm");
        block.qk_norm = match (&block.q_norm, &block.k_norm) {
            (Some(q_w), Some(k_w)) => Some(Self::fuse_qk_norm(&cfg, q_w, k_w)?),
            _ => None,
        };
        Ok(block)
    }

    /// The ones vector and the `[n_heads + n_kv_heads, 1, head_dim]` weight of the fused q/k norm.
    fn fuse_qk_norm(
        cfg: &BlockConfig,
        q_norm: &Tensor,
        k_norm: &Tensor,
    ) -> Result<(Tensor, Tensor)> {
        let d = cfg.head_dim;
        if q_norm.dims() != [d] || k_norm.dims() != [d] {
            return Err(Error::Msg(format!(
                "q_norm {:?} and k_norm {:?} must be [{d}]",
                q_norm.shape(),
                k_norm.shape()
            )));
        }
        let k_norm = k_norm.to_dtype(q_norm.dtype())?;
        let rows =
            |w: &Tensor, n: usize| w.reshape((1, 1, d))?.broadcast_as((n, 1, d))?.contiguous();
        let weight = Tensor::cat(
            &[rows(q_norm, cfg.n_heads)?, rows(&k_norm, cfg.n_kv_heads)?],
            0,
        )?;
        Ok((Tensor::ones(d, q_norm.dtype(), q_norm.device())?, weight))
    }

    /// Verifies that the loaded tensors have the shapes `cfg` promises (`w` are its widths).
    fn check_shapes(&self, prefix: &str, w: Widths) -> Result<()> {
        let c = &self.cfg;
        let expect = |what: &str, got: (usize, usize), want: (usize, usize)| {
            if got == want {
                Ok(())
            } else {
                Err(Error::Msg(format!(
                    "`{prefix}`: {what} is {} -> {}, the config says {} -> {}",
                    got.0, got.1, want.0, want.1
                )))
            }
        };
        let io = |l: &Linear| (l.in_features(), l.out_features());
        expect("qkv projection", io(&self.qkv), (c.hidden, w.qkv))?;
        expect("o_proj", io(&self.o_proj), (w.q, c.hidden))?;
        expect(
            "gate/up projection",
            io(&self.gate_up),
            (c.hidden, w.gate_up),
        )?;
        expect("down_proj", io(&self.down), (c.intermediate, c.hidden))?;
        for (what, t, n) in [
            ("input_layernorm", Some(&self.input_norm), c.hidden),
            ("post_attention_layernorm", Some(&self.post_norm), c.hidden),
            ("q_norm", self.q_norm.as_ref(), c.head_dim),
            ("k_norm", self.k_norm.as_ref(), c.head_dim),
        ] {
            if let Some(t) = t
                && t.dims() != [n]
            {
                return Err(Error::Msg(format!(
                    "`{prefix}`: {what} has shape {:?}, expected [{n}]",
                    t.shape()
                )));
            }
        }
        Ok(())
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

    /// Chooses the fused operations the layer runs (the default is [`FusionPolicy::default`]: all
    /// of them, or what `CHIME_CANDLE_FUSION` says).
    pub fn set_fusion(&mut self, fusion: FusionPolicy) {
        self.fusion = fusion;
    }

    /// The fused operations the layer was asked to run (see [`Self::effective_fusion`]).
    #[must_use]
    pub const fn fusion(&self) -> FusionPolicy {
        self.fusion
    }

    /// The fused operations the layer runs: [`Self::fusion`] without the fused norm products whose
    /// parameters are not safe in `f16` (the norm weight times the decoded weights of the
    /// projection beyond the range of a half: [`crate::ops::norm_product_is_safe`]; never the case
    /// for the shipped packs), which run the composed code.
    #[must_use]
    pub const fn effective_fusion(&self) -> FusionPolicy {
        FusionPolicy {
            norm_linear: self.fusion.norm_linear && self.norm_safety.qkv,
            gate_up: self.fusion.gate_up && self.norm_safety.gate_up,
            residual: self.fusion.residual,
            one_row: self.fusion.one_row,
        }
    }

    /// `linear_residual` or, when the policy fuses the residual products of one row, its decode
    /// variant.
    fn residual_product(&self, x: &Tensor, linear: &Linear, residual: &Tensor) -> Result<Tensor> {
        if self.fusion.one_row.residual {
            linear_residual_decode(x, linear, residual, self.fusion.one_row)
        } else {
            linear_residual(x, linear, residual)
        }
    }

    /// Runs the layer on `x[batch, seq, hidden]`.
    ///
    /// `attend(q, k, v)` receives the rotated queries `[batch, n_heads, seq, head_dim]`, the
    /// rotated new keys and the new values `[batch, n_kv_heads, seq, head_dim]` (all three may be
    /// strided views with a unit last stride: the attention kernels and `kv_append_rows` read
    /// strides) and returns the attention output
    /// `[batch, n_heads, seq, head_dim]`; it is where the KV cache is appended to and the mask is
    /// applied. Position `ctx.positions.starts()[b] + t` rotates token `t` of row `b`.
    ///
    /// An input of no token or no row has nothing to compute: it is returned as it is and
    /// `attend` is not called.
    ///
    /// This is [`Self::forward_layer`] with a closure, which never fuses the q / k norm, the
    /// rotation and the cache write; pass the layer handle of the KV owner
    /// (`step.layer(l, scale)`) to `forward_layer` for that.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch, when the positions do not match the batch, or
    /// with the error of `attend`.
    pub fn forward<A>(&self, x: &Tensor, ctx: &StepCtx<'_>, attend: A) -> Result<Tensor>
    where
        A: FnOnce(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    {
        self.forward_layer(x, ctx, attend)
    }

    /// [`Self::forward`] for any [`LayerAttend`]: a closure, or the layer handle of a KV owner
    /// ([`crate::kv::CachedStep::layer`], [`crate::kv::RaggedStep::layer`]), which can fuse the
    /// q / k norm, the rotation, the cache write and the attention into fewer dispatches. The
    /// result is the same up to rounding.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`].
    #[allow(clippy::many_single_char_names)] // q, k, v, x, o, c: the names of the architecture
    pub fn forward_layer<A: LayerAttend>(
        &self,
        x: &Tensor,
        ctx: &StepCtx<'_>,
        attend: A,
    ) -> Result<Tensor> {
        let (batch, seq, hidden) = x.dims3()?;
        let c = &self.cfg;
        let scales = ctx.lora_scales;
        if is_empty(x) {
            // No token: no dispatch (a zero-length dispatch panics on Metal), and the KV cache of
            // the caller has nothing to append.
            if hidden != c.hidden || ctx.positions.rows() != batch {
                return Err(Error::Msg(format!(
                    "block: input {:?} with {} start positions does not fit hidden size {}",
                    x.shape(),
                    ctx.positions.rows(),
                    c.hidden
                )));
            }
            return Ok(x.clone());
        }
        let active = |s: &Option<LoraStack>| s.as_ref().is_some_and(|s| s.is_active(scales));
        let adapters = active(&self.loras.q) || active(&self.loras.k) || active(&self.loras.v);

        let attn = self.attention(x, ctx, attend, adapters, (batch, seq))?;
        let flat = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, c.q_dim()))?;

        // o_proj and the residual connection; the post-attention norm follows (it runs inside the
        // gate/up product when that one is fused).
        let gate_up_fused =
            self.effective_fusion().gate_up && !active(&self.loras.gate) && !active(&self.loras.up);
        let mut post = None;
        let resid = if self.fusion.residual && !active(&self.loras.o) {
            self.residual_product(&flat, &self.o_proj, x)?
        } else {
            let mut o = self.o_proj.forward(&flat)?;
            if let Some(stack) = &self.loras.o {
                o = stack.apply(&o, &flat, scales)?;
            }
            if gate_up_fused {
                x.broadcast_add(&o)?
            } else {
                let (resid, normed) = add_rms_norm(x, &o, &self.post_norm, c.rms_eps)?;
                post = Some(normed);
                resid
            }
        };

        // Feed-forward: gate/up, silu(gate) * up, down_proj and the residual connection.
        let act = if gate_up_fused {
            if self.fusion.one_row.gate_up {
                rms_norm_gate_up_swiglu_decode(
                    &resid,
                    &self.post_norm,
                    c.rms_eps,
                    &self.gate_up,
                    c.intermediate,
                    self.fusion.one_row,
                )?
            } else {
                rms_norm_gate_up_swiglu(
                    &resid,
                    &self.post_norm,
                    c.rms_eps,
                    &self.gate_up,
                    c.intermediate,
                )?
            }
        } else {
            let post = match post {
                Some(p) => p,
                None => rms_norm(&resid, &self.post_norm, c.rms_eps)?,
            };
            let gu = self.gate_up.forward(&post)?;
            let mut gate = gu.narrow(2, 0, c.intermediate)?;
            let mut up = gu.narrow(2, c.intermediate, c.intermediate)?;
            if let Some(stack) = &self.loras.gate {
                gate = stack.apply(&gate, &post, scales)?;
            }
            if let Some(stack) = &self.loras.up {
                up = stack.apply(&up, &post, scales)?;
            }
            silu_mul(&gate, &up)?
        };
        if self.fusion.residual && !active(&self.loras.down) {
            return self.residual_product(&act, &self.down, &resid);
        }
        let mut down = self.down.forward(&act)?;
        if let Some(stack) = &self.loras.down {
            down = stack.apply(&down, &act, scales)?;
        }
        resid.add(&down)
    }

    /// The input norm, the fused QKV projection and the attention of a layer, `[b, heads, t,
    /// head_dim]`: with the layer handle of a KV owner the q / k norm, the rotation and the cache
    /// write are part of the attention. `adapters` says that an adapter of q, k or v is active (the
    /// norm then runs on its own, for the adapters read its output).
    #[allow(clippy::many_single_char_names)] // q, k, v, x, c: the names of the architecture
    fn attention<A: LayerAttend>(
        &self,
        x: &Tensor,
        ctx: &StepCtx<'_>,
        attend: A,
        adapters: bool,
        (batch, seq): (usize, usize),
    ) -> Result<Tensor> {
        let c = &self.cfg;
        let scales = ctx.lora_scales;
        // Input norm and the fused QKV projection, split into per-head views [b, t, heads, d]. The
        // adapters of q, k and v read the normalized hidden state: with one active the norm runs
        // on its own.
        let (qkv, normed) = if self.effective_fusion().norm_linear && !adapters {
            let qkv = if self.fusion.one_row.norm_linear {
                rms_norm_linear_decode(
                    x,
                    &self.input_norm,
                    c.rms_eps,
                    &self.qkv,
                    self.fusion.one_row,
                )?
            } else {
                rms_norm_linear(x, &self.input_norm, c.rms_eps, &self.qkv)?
            };
            (qkv, None)
        } else {
            let normed = rms_norm(x, &self.input_norm, c.rms_eps)?;
            (self.qkv.forward(&normed)?, Some(normed))
        };
        // The KV owner may take the raw projections and fuse everything up to the attention.
        let mut fused = None;
        let mut split = None;
        if attend.fuses() {
            let (q4, k4, v4) = self.split_qkv(&qkv, normed.as_ref(), scales, (batch, seq))?;
            let raw = RawQkv {
                q: &q4,
                k: &k4,
                v: &v4,
                q_norm: self.q_norm.as_ref(),
                k_norm: self.k_norm.as_ref(),
                eps: c.rms_eps,
                rope: ctx.rope,
                positions: ctx.positions,
            };
            // The decode step of a single sequence, when the policy of the engine asks for it
            // (`OneRowOps::attention`: the Pinyin engine never does), asks for the whole attention
            // in ONE dispatch first; the owner decides whether the step is one that it takes
            // (`LayerAttend::attend_decode`).
            if self.fusion.one_row.attention {
                fused = attend.attend_decode(&raw)?;
            }
            if fused.is_none() {
                fused = attend.attend_raw(&raw)?;
            }
            split = Some((q4, k4, v4));
        }
        let attn = match (fused, split) {
            (Some(attn), _) => attn,
            (None, split) => {
                let (q, k, v) = match (&self.qk_norm, split) {
                    (Some((ones, weight)), None) if !adapters => {
                        self.qk_fused(&qkv, (ones, weight), ctx, (batch, seq))?
                    }
                    (_, None) => self.qk_separate(&qkv, normed.as_ref(), ctx, (batch, seq))?,
                    (_, Some(views)) => self.qk_separate_split(views, ctx)?,
                };
                attend.attend(&q, &k, &v)?
            }
        };
        Ok(attn)
    }

    /// q, k and v of a layer without adapters on them: q and k together, `[b, t, heads, d]` ->
    /// `[b, heads, t, d]` in one copy (none for a single token of a single row), ONE unweighted
    /// norm over every head, ONE product with the per-head weights (the same two roundings as
    /// MLX's norm, which rounds before it scales), ONE rotation. q and k are views of the result.
    fn qk_fused(
        &self,
        qkv: &Tensor,
        (ones, weight): (&Tensor, &Tensor),
        ctx: &StepCtx<'_>,
        (batch, seq): (usize, usize),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        let all = qkv.reshape((batch, seq, c.n_heads + 2 * c.n_kv_heads, c.head_dim))?;
        let qk = all
            .narrow(2, 0, c.n_heads + c.n_kv_heads)?
            .transpose(1, 2)?
            .contiguous()?;
        let qk = rms_norm_heads(&qk, ones, c.rms_eps)?.broadcast_mul(weight)?;
        let qk = rope_rows(&qk, ctx.positions, ctx.rope)?;
        let v = all
            .narrow(2, c.n_heads + c.n_kv_heads, c.n_kv_heads)?
            .transpose(1, 2)?;
        Ok((
            qk.narrow(1, 0, c.n_heads)?,
            qk.narrow(1, c.n_heads, c.n_kv_heads)?,
            v,
        ))
    }

    /// q, k and v with their own norms and rotations: the path of layers with adapters on q, k or v
    /// (the adapter deltas are added to the slices first) and of layers without q/k norms.
    fn qk_separate(
        &self,
        qkv: &Tensor,
        normed: Option<&Tensor>,
        ctx: &StepCtx<'_>,
        (batch, seq): (usize, usize),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let views = self.split_qkv(qkv, normed, ctx.lora_scales, (batch, seq))?;
        self.qk_separate_split(views, ctx)
    }

    /// [`Self::qk_separate`] from the already split `[b, t, heads, d]` projections.
    fn qk_separate_split(
        &self,
        (q4, k4, v4): (Tensor, Tensor, Tensor),
        ctx: &StepCtx<'_>,
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        // [b, t, h, d] -> [b, h, t, d]: one copy (a no-op for a single token of a single row),
        // then the per-head norm and the rotation work on contiguous rows.
        let mut q = q4.transpose(1, 2)?.contiguous()?;
        let mut k = k4.transpose(1, 2)?.contiguous()?;
        if let Some(w) = &self.q_norm {
            q = rms_norm_heads(&q, w, c.rms_eps)?;
        }
        if let Some(w) = &self.k_norm {
            k = rms_norm_heads(&k, w, c.rms_eps)?;
        }
        Ok((
            rope_rows(&q, ctx.positions, ctx.rope)?,
            rope_rows(&k, ctx.positions, ctx.rope)?,
            v4.transpose(1, 2)?,
        ))
    }

    /// Splits the fused projection output into q, k, v of shape `[b, t, heads, head_dim]`, adding
    /// the adapters of the projections that have an active one (slices of the fused output, so
    /// the adapter input is the normalized hidden state of the layer).
    fn split_qkv(
        &self,
        qkv: &Tensor,
        normed: Option<&Tensor>,
        scales: &[f32],
        (batch, seq): (usize, usize),
    ) -> Result<(Tensor, Tensor, Tensor)> {
        let c = &self.cfg;
        let active = |s: &Option<LoraStack>| s.as_ref().is_some_and(|s| s.is_active(scales));
        if !(active(&self.loras.q) || active(&self.loras.k) || active(&self.loras.v)) {
            // Views of one [b, t, heads, d] tensor: no copy.
            let all = qkv.reshape((batch, seq, c.n_heads + 2 * c.n_kv_heads, c.head_dim))?;
            return Ok((
                all.narrow(2, 0, c.n_heads)?,
                all.narrow(2, c.n_heads, c.n_kv_heads)?,
                all.narrow(2, c.n_heads + c.n_kv_heads, c.n_kv_heads)?,
            ));
        }
        // An active adapter reads the normalized hidden state, which is then always there.
        let normed = normed.ok_or_else(|| {
            Error::Msg(
                "an adapter is active on q, k or v but the normalized state is missing".into(),
            )
        })?;
        let part =
            |start: usize, len: usize, heads: usize, stack: &Option<LoraStack>| -> Result<Tensor> {
                let view = qkv.narrow(2, start, len)?;
                let out = match stack {
                    Some(s) => s.apply(&view, normed, scales)?,
                    None => view,
                };
                out.reshape((batch, seq, heads, c.head_dim))
            };
        Ok((
            part(0, c.q_dim(), c.n_heads, &self.loras.q)?,
            part(c.q_dim(), c.kv_dim(), c.n_kv_heads, &self.loras.k)?,
            part(
                c.q_dim() + c.kv_dim(),
                c.kv_dim(),
                c.n_kv_heads,
                &self.loras.v,
            )?,
        ))
    }

    /// Moves the layer (adapters included) to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let opt = |t: &Option<Tensor>| t.as_ref().map(|t| t.to_device(device)).transpose();
        Ok(Self {
            cfg: self.cfg,
            input_norm: self.input_norm.to_device(device)?,
            qkv: self.qkv.to_device(device)?,
            q_norm: opt(&self.q_norm)?,
            k_norm: opt(&self.k_norm)?,
            qk_norm: self
                .qk_norm
                .as_ref()
                .map(|(o, w)| Ok::<_, Error>((o.to_device(device)?, w.to_device(device)?)))
                .transpose()?,
            o_proj: self.o_proj.to_device(device)?,
            post_norm: self.post_norm.to_device(device)?,
            gate_up: self.gate_up.to_device(device)?,
            down: self.down.to_device(device)?,
            loras: self.loras.to_device(device)?,
            fusion: self.fusion,
            norm_safety: self.norm_safety,
        })
    }
}

/// `silu(gate) * up`, elementwise (the `SwiGLU` activation of the feed-forward). On the CPU one
/// kernel of the fork does both operations (`candle_nn::ops::silu_mul`, the same roundings, `gate`
/// and `up` may be the two halves of the fused projection); elsewhere they run one after the
/// other.
///
/// `BF16` always runs the two generic operations: the kernel rounds the product to nearest,
/// candle's vector multiplication of `bf16` on the CPU truncates it, and the bf16 conformance
/// matrix of the edit tagger on the CPU (`tests::tagger::edit_tagger_tensors_match_the_real_engine
/// _on_cpu_and_metal`) was calibrated with the truncating one: with the kernel its tensor
/// `fr446_debug.utt` is 1.9 times off the tolerance (0.7 times with the generic operations), the
/// rest of the matrix stays within it either way.
///
/// # Errors
///
/// Fails on a shape or dtype mismatch.
pub fn silu_mul(gate: &Tensor, up: &Tensor) -> Result<Tensor> {
    if gate.dtype() == DType::BF16 {
        return gate.silu()?.mul(up);
    }
    candle_nn::ops::silu_mul(gate, up)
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
        attn::{Mask, sdpa},
        device::{
            DType,
            testing::{devices, diff, noise, tensor, to_f32},
        },
        kv::{KvArena, KvShape, RaggedStep},
        lora::{LoraAdapterLayer, LoraOverlay},
        ops::{
            OneRowOps, fused_rows,
            testing::{counted, encoders, private_gpu},
        },
        quant::AffineQTensor,
    };

    const CFG: BlockConfig = BlockConfig {
        hidden: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        intermediate: 192,
        rms_eps: 1e-6,
    };
    const THETA: f32 = 1e4;

    /// A layer whose every product has a K that is a multiple of 128 (the widths of the real
    /// models): the fused kernels of every GPU generation cover all seven projections, which `CFG`
    /// (an intermediate size of 192) does not for the second residual product.
    const COVERED: BlockConfig = BlockConfig {
        hidden: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        intermediate: 256,
        rms_eps: 1e-6,
    };

    fn quantized(raw: &mut RawTensors, name: &str, n: usize, k: usize, seed: u64, device: &Device) {
        let w = tensor(&noise(n * k, seed, 0.4), &[n, k], DType::F16, &Device::Cpu).unwrap();
        let q = AffineQTensor::quantize(&w, 4, 64).unwrap();
        raw.insert(
            format!("{name}.weight"),
            q.weight().to_device(device).unwrap(),
        );
        raw.insert(
            format!("{name}.scales"),
            q.scales().to_device(device).unwrap(),
        );
        raw.insert(
            format!("{name}.biases"),
            q.biases().to_device(device).unwrap(),
        );
    }

    fn vector(raw: &mut RawTensors, name: &str, n: usize, seed: u64, offset: f32, device: &Device) {
        let v: Vec<f32> = noise(n, seed, 0.3).iter().map(|x| x + offset).collect();
        raw.insert(
            name.to_string(),
            tensor(&v, &[n], DType::F16, device).unwrap(),
        );
    }

    /// The raw tensors of one layer of `CFG` (`bias` adds Qwen2.5-style q/k/v biases).
    fn layer_raw(prefix: &str, bias: bool, device: &Device) -> RawTensors {
        layer_raw_for(&CFG, prefix, bias, device)
    }

    /// The raw tensors of one layer of the configuration `c`.
    fn layer_raw_for(c: &BlockConfig, prefix: &str, bias: bool, device: &Device) -> RawTensors {
        let mut raw = RawTensors::new();
        vector(
            &mut raw,
            &format!("{prefix}.input_layernorm.weight"),
            c.hidden,
            1,
            1.0,
            device,
        );
        vector(
            &mut raw,
            &format!("{prefix}.post_attention_layernorm.weight"),
            c.hidden,
            2,
            1.0,
            device,
        );
        vector(
            &mut raw,
            &format!("{prefix}.self_attn.q_norm.weight"),
            c.head_dim,
            3,
            1.0,
            device,
        );
        vector(
            &mut raw,
            &format!("{prefix}.self_attn.k_norm.weight"),
            c.head_dim,
            4,
            1.0,
            device,
        );
        for (i, (name, n, k)) in [
            ("self_attn.q_proj", c.q_dim(), c.hidden),
            ("self_attn.k_proj", c.kv_dim(), c.hidden),
            ("self_attn.v_proj", c.kv_dim(), c.hidden),
            ("self_attn.o_proj", c.hidden, c.q_dim()),
            ("mlp.gate_proj", c.intermediate, c.hidden),
            ("mlp.up_proj", c.intermediate, c.hidden),
            ("mlp.down_proj", c.hidden, c.intermediate),
        ]
        .into_iter()
        .enumerate()
        {
            quantized(
                &mut raw,
                &format!("{prefix}.{name}"),
                n,
                k,
                10 + i as u64,
                device,
            );
            if bias && i < 3 {
                vector(
                    &mut raw,
                    &format!("{prefix}.{name}.bias"),
                    n,
                    30 + i as u64,
                    0.0,
                    device,
                );
            }
        }
        raw
    }

    /// Host copy of the layer weights, dequantized, for the f64 reference.
    struct Reference {
        w: Vec<(String, Vec<f64>, usize, usize)>, // name, [out, in] row-major, out, in
        vecs: Vec<(String, Vec<f64>)>,
    }

    impl Reference {
        fn from_raw(prefix: &str, raw: &RawTensors) -> Self {
            let mut w = Vec::new();
            for name in [
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ] {
                let key = |s: &str| format!("{prefix}.{name}.{s}");
                let q = AffineQTensor::new(
                    raw[&key("weight")].clone(),
                    raw[&key("scales")].clone(),
                    raw[&key("biases")].clone(),
                    4,
                    64,
                )
                .unwrap();
                let dense = to_f32(&q.dequantize(DType::F16).unwrap()).unwrap();
                let (n, k) = q.dims();
                w.push((
                    name.to_string(),
                    dense.iter().map(|&v| f64::from(v)).collect(),
                    n,
                    k,
                ));
            }
            let vecs = raw
                .iter()
                .filter(|(k, _)| {
                    k.ends_with("norm.weight")
                        || std::path::Path::new(k.as_str())
                            .extension()
                            .is_some_and(|e| e == "bias")
                })
                .map(|(k, t)| {
                    (
                        k.strip_prefix(&format!("{prefix}.")).unwrap().to_string(),
                        to_f32(t).unwrap().iter().map(|&v| f64::from(v)).collect(),
                    )
                })
                .collect();
            Self { w, vecs }
        }

        fn vec(&self, name: &str) -> Option<&Vec<f64>> {
            self.vecs.iter().find(|(n, _)| n == name).map(|(_, v)| v)
        }

        fn linear(&self, name: &str, x: &[f64], with_bias: bool) -> Vec<f64> {
            let (_, w, n, k) = self.w.iter().find(|(nm, ..)| nm == name).unwrap();
            let bias = if with_bias {
                self.vec(&format!("{name}.bias"))
            } else {
                None
            };
            (0..*n)
                .map(|o| {
                    (0..*k).map(|i| w[o * k + i] * x[i]).sum::<f64>() + bias.map_or(0.0, |b| b[o])
                })
                .collect()
        }

        fn rms(x: &[f64], w: &[f64]) -> Vec<f64> {
            let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
            let inv = 1.0 / (ms + f64::from(CFG.rms_eps)).sqrt();
            x.iter().zip(w).map(|(v, g)| v * inv * g).collect()
        }

        fn rope(x: &mut [f64], pos: usize) {
            let d = x.len();
            for i in 0..d / 2 {
                let a = pos as f64 * f64::from(THETA).powf(-2.0 * i as f64 / d as f64);
                let (s, c) = a.sin_cos();
                let (x1, x2) = (x[i], x[i + d / 2]);
                x[i] = x1 * c - x2 * s;
                x[i + d / 2] = x1 * s + x2 * c;
            }
        }

        /// Runs the layer on `xs` (`[t][hidden]`, positions `pos0 + t`) causally.
        /// `lora(name, input) -> delta` adds an adapter to the named projection when `Some`.
        fn forward(
            &self,
            xs: &[Vec<f64>],
            pos0: usize,
            bias: bool,
            lora: &dyn Fn(&str, &[f64]) -> Option<Vec<f64>>,
        ) -> Vec<Vec<f64>> {
            let c = &CFG;
            let add = |mut y: Vec<f64>, name: &str, inp: &[f64]| {
                if let Some(d) = lora(name, inp) {
                    for (a, b) in y.iter_mut().zip(d) {
                        *a += b;
                    }
                }
                y
            };
            let mut ks: Vec<Vec<Vec<f64>>> = Vec::new(); // [t][kv_head] -> head_dim
            let mut vs: Vec<Vec<Vec<f64>>> = Vec::new();
            let mut outs = Vec::new();
            for (t, x) in xs.iter().enumerate() {
                let normed = Self::rms(x, self.vec("input_layernorm.weight").unwrap());
                let q = add(
                    self.linear("self_attn.q_proj", &normed, bias),
                    "self_attn.q_proj",
                    &normed,
                );
                let k = add(
                    self.linear("self_attn.k_proj", &normed, bias),
                    "self_attn.k_proj",
                    &normed,
                );
                let v = add(
                    self.linear("self_attn.v_proj", &normed, bias),
                    "self_attn.v_proj",
                    &normed,
                );
                let heads =
                    |m: &[f64], n: usize, norm: Option<&str>, rotate: bool| -> Vec<Vec<f64>> {
                        (0..n)
                            .map(|h| {
                                let mut hv = m[h * c.head_dim..(h + 1) * c.head_dim].to_vec();
                                if let Some(nm) = norm {
                                    hv = Self::rms(&hv, self.vec(nm).unwrap());
                                }
                                if rotate {
                                    Self::rope(&mut hv, pos0 + t);
                                }
                                hv
                            })
                            .collect()
                    };
                let qh = heads(&q, c.n_heads, Some("self_attn.q_norm.weight"), true);
                ks.push(heads(
                    &k,
                    c.n_kv_heads,
                    Some("self_attn.k_norm.weight"),
                    true,
                ));
                vs.push(heads(&v, c.n_kv_heads, None, false));
                let g = c.n_heads / c.n_kv_heads;
                let mut attn = Vec::new();
                for h in 0..c.n_heads {
                    let scores: Vec<f64> = (0..=t)
                        .map(|j| {
                            qh[h]
                                .iter()
                                .zip(&ks[j][h / g])
                                .map(|(a, b)| a * b)
                                .sum::<f64>()
                                / (c.head_dim as f64).sqrt()
                        })
                        .collect();
                    let mx = scores.iter().copied().fold(f64::MIN, f64::max);
                    let e: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
                    let z: f64 = e.iter().sum();
                    for d in 0..c.head_dim {
                        attn.push((0..=t).map(|j| e[j] / z * vs[j][h / g][d]).sum::<f64>());
                    }
                }
                let o = add(
                    self.linear("self_attn.o_proj", &attn, false),
                    "self_attn.o_proj",
                    &attn,
                );
                let h1: Vec<f64> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
                let post = Self::rms(&h1, self.vec("post_attention_layernorm.weight").unwrap());
                let gate = add(
                    self.linear("mlp.gate_proj", &post, false),
                    "mlp.gate_proj",
                    &post,
                );
                let up = add(
                    self.linear("mlp.up_proj", &post, false),
                    "mlp.up_proj",
                    &post,
                );
                let act: Vec<f64> = gate
                    .iter()
                    .zip(&up)
                    .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                    .collect();
                let down = add(
                    self.linear("mlp.down_proj", &act, false),
                    "mlp.down_proj",
                    &act,
                );
                outs.push(h1.iter().zip(&down).map(|(a, b)| a + b).collect());
            }
            outs
        }
    }

    fn inputs(t: usize, seed: u64, device: &Device) -> (Tensor, Vec<Vec<f64>>) {
        let x = tensor(
            &noise(t * CFG.hidden, seed, 1.5),
            &[1, t, CFG.hidden],
            DType::F16,
            device,
        )
        .unwrap();
        let host = to_f32(&x).unwrap();
        let rows = host
            .chunks(CFG.hidden)
            .map(|r| r.iter().map(|&v| f64::from(v)).collect())
            .collect();
        (x, rows)
    }

    fn flatten(rows: &[Vec<f64>]) -> Vec<f32> {
        rows.iter().flatten().map(|&v| v as f32).collect()
    }

    fn no_lora(_: &str, _: &[f64]) -> Option<Vec<f64>> {
        None
    }

    /// The error of an F16 layer relative to the magnitude of its output (a residual stream of
    /// rms ~16 has F16 steps of 0.016 to 0.03): rms error below 0.6% of the output rms, largest
    /// error below 1.5% of the largest output.
    fn assert_close(what: &str, got: &[f32], want: &[f32]) {
        let (max, rms) = diff(got, want);
        let mag = (want.iter().map(|v| v * v).sum::<f32>() / want.len() as f32).sqrt();
        let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
        assert!(
            rms < 0.006 * mag && max < 0.015 * peak,
            "{what}: max {max} (peak {peak}) rms {rms} (output rms {mag})"
        );
    }

    #[test]
    fn full_sequence_forward_matches_the_reference() {
        for device in devices() {
            for bias in [false, true] {
                let mut raw = layer_raw("model.layers.3", bias, &device);
                let reference = Reference::from_raw("model.layers.3", &raw);
                let block =
                    Qwen3Block::load(&mut raw, "model.layers.3", CFG, Some(QuantSpec::new(4, 64)))
                        .unwrap();
                assert!(raw.is_empty(), "every tensor of the layer is consumed");
                let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
                for (t, start) in [(5usize, 0usize), (1, 7), (9, 3)] {
                    let (x, rows) = inputs(t, 40 + t as u64, &device);
                    let pos = rope.offset(start, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let y = block
                        .forward(&x, &ctx, |q, k, v| {
                            sdpa(
                                q,
                                k,
                                v,
                                CFG.attn_scale(),
                                if t > 1 { Mask::Causal } else { Mask::None },
                            )
                        })
                        .unwrap();
                    assert_eq!((y.dims(), y.dtype()), (&[1, t, CFG.hidden][..], DType::F16));
                    let want = flatten(&reference.forward(&rows, start, bias, &no_lora));
                    assert_close(
                        &format!(
                            "bias={bias} t={t} start={start} on {}",
                            crate::device::name(&device)
                        ),
                        &to_f32(&y).unwrap(),
                        &want,
                    );
                }
            }
        }
    }

    /// A layer that the loader fused and gave the bounds to is the layer that `Qwen3Block::load`
    /// builds by concatenation and by reading the parameters back: the same tensors, the same
    /// verdict of the norm check, the same output bit for bit, with every side entry consumed.
    #[test]
    fn a_fused_load_with_bounds_is_the_layer_of_the_concatenation() {
        use crate::loader::{load_raw_tensors, load_raw_tensors_with};
        let dir =
            std::env::temp_dir().join(format!("chime-candle-block-fused-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        for (case, bias, norm_value) in [
            ("plain", false, None),
            ("biased", true, None),
            // a norm weight so large that the fused norm products would overflow f16
            ("unsafe norm", false, Some(30_000.0_f32)),
        ] {
            let mut host = layer_raw("model.layers.0", bias, &Device::Cpu);
            if let Some(v) = norm_value {
                let big = vec![v; CFG.hidden];
                for name in ["input_layernorm", "post_attention_layernorm"] {
                    host.insert(
                        format!("model.layers.0.{name}.weight"),
                        tensor(&big, &[CFG.hidden], DType::F16, &Device::Cpu).unwrap(),
                    );
                }
            }
            let path = dir.join(format!("{}.safetensors", case.replace(' ', "-")));
            candle_core::safetensors::save(&host, &path).unwrap();
            for device in devices() {
                let spec = Some(QuantSpec::new(4, 64));
                let mut plain = load_raw_tensors(&path, &device).unwrap();
                let mut a = Qwen3Block::load(&mut plain, "model.layers.0", CFG, spec).unwrap();
                // every fusion asked for, whatever `CHIME_CANDLE_FUSION` says
                a.set_fusion(FusionPolicy::all());
                assert!(
                    plain.is_empty(),
                    "{case}: every tensor of the layer is consumed"
                );
                let options = Qwen3Block::load_options("model.layers", 1);
                let mut fused = load_raw_tensors_with(&path, &device, &options).unwrap();
                assert!(
                    fused.contains_key("model.layers.0.self_attn.qkv_proj.weight")
                        && fused.contains_key("model.layers.0.mlp.gate_up_proj.scales:max_abs"),
                    "{case}: the layer was fused and has its bounds: {:?}",
                    fused.keys().collect::<Vec<_>>()
                );
                assert!(!fused.contains_key("model.layers.0.self_attn.q_proj.weight"));
                let mut b = Qwen3Block::load(&mut fused, "model.layers.0", CFG, spec).unwrap();
                b.set_fusion(FusionPolicy::all());
                assert!(
                    fused.is_empty(),
                    "{case}: parts and side entries are consumed"
                );
                // the same verdict of the norm check: from the bounds and from the readback
                assert_eq!(a.effective_fusion(), b.effective_fusion(), "{case}");
                assert_eq!(
                    a.effective_fusion().norm_linear,
                    norm_value.is_none(),
                    "{case}"
                );
                // the fused projections are the same bytes
                for (x, y) in [(&a.qkv, &b.qkv), (&a.gate_up, &b.gate_up)] {
                    let (x, y) = (x.quantized().unwrap(), y.quantized().unwrap());
                    for (t, u) in [
                        (x.weight(), y.weight()),
                        (x.scales(), y.scales()),
                        (x.biases(), y.biases()),
                    ] {
                        assert_eq!(t.dims(), u.dims(), "{case}");
                        let (t, u) = (
                            t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap(),
                            u.to_device(&Device::Cpu).unwrap().flatten_all().unwrap(),
                        );
                        let bits = |t: &Tensor| -> Vec<u32> {
                            if t.dtype() == DType::U32 {
                                t.to_vec1::<u32>().unwrap()
                            } else {
                                to_f32(t).unwrap().iter().map(|v| v.to_bits()).collect()
                            }
                        };
                        assert_eq!(bits(&t), bits(&u), "{case}: the fused tensors differ");
                    }
                }
                assert_eq!(a.qkv.bias().is_some(), b.qkv.bias().is_some(), "{case}");
                // the same output, bit for bit
                let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
                for t in [1usize, 5, 9] {
                    let (x, _) = inputs(t, 90 + t as u64, &device);
                    let pos = rope.offset(2, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let run = |block: &Qwen3Block| {
                        to_f32(
                            &block
                                .forward(&x, &ctx, |q, k, v| {
                                    sdpa(
                                        q,
                                        k,
                                        v,
                                        CFG.attn_scale(),
                                        if t > 1 { Mask::Causal } else { Mask::None },
                                    )
                                })
                                .unwrap(),
                        )
                        .unwrap()
                    };
                    // (as bits: the output of the layer with the huge norm weight is NaN, in both)
                    let bits = |y: Vec<f32>| y.into_iter().map(f32::to_bits).collect::<Vec<_>>();
                    assert_eq!(
                        bits(run(&a)),
                        bits(run(&b)),
                        "{case} t={t} on {}",
                        crate::device::name(&device)
                    );
                }
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// What the bounds of a load spare, and what notices a block that stops using them: the results
    /// are the same bit for bit with and without (the test above), so the evidence is what the
    /// load leaves behind and what it asks of the device. `Qwen3Block::load` of a layer that the
    /// loader fused and gave the bounds to takes every side entry and reads NOTHING back for the
    /// check of the fused norm products (`ops::norm_readbacks`); the same file loaded without the
    /// bounds leaves no side entry to take and reads three tensors back for each of the two checks
    /// of the layer (the positive control: the count does see the read-backs). A block that took
    /// the entries and checked the products from the device anyway would pass every other test.
    #[test]
    fn a_load_with_bounds_takes_every_side_entry_and_reads_nothing_back() {
        use crate::{
            loader::{BOUND_SUFFIX, load_raw_tensors_with},
            ops::norm_readbacks,
        };
        let dir =
            std::env::temp_dir().join(format!("chime-candle-block-bounds-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("layer.safetensors");
        candle_core::safetensors::save(&layer_raw("model.layers.0", false, &Device::Cpu), &path)
            .unwrap();
        let spec = Some(QuantSpec::new(4, 64));
        for device in devices() {
            let on = crate::device::name(&device);
            // with the bounds: the two norm weights and the scales and biases of the two fused
            // projections have a side entry, all of them are taken, nothing is read back
            let options = Qwen3Block::load_options("model.layers", 1);
            let mut raw = load_raw_tensors_with(&path, &device, &options).unwrap();
            let entries = raw.keys().filter(|k| k.ends_with(BOUND_SUFFIX)).count();
            assert_eq!(
                entries,
                6,
                "{on}: the loader gave the bounds: {:?}",
                raw.keys()
            );
            let before = norm_readbacks();
            Qwen3Block::load(&mut raw, "model.layers.0", CFG, spec).unwrap();
            assert_eq!(
                norm_readbacks(),
                before,
                "{on}: a load with the bounds read tensors back for the norm check"
            );
            assert!(raw.is_empty(), "{on}: side entries left: {:?}", raw.keys());
            // the same file without the bounds: no side entry, and every check reads back
            let options = Qwen3Block::fusion_options("model.layers", 1);
            let mut raw = load_raw_tensors_with(&path, &device, &options).unwrap();
            assert_eq!(raw.keys().filter(|k| k.ends_with(BOUND_SUFFIX)).count(), 0);
            let before = norm_readbacks();
            Qwen3Block::load(&mut raw, "model.layers.0", CFG, spec).unwrap();
            assert_eq!(
                norm_readbacks() - before,
                6,
                "{on}: scales, biases and norm weight, for the QKV and for the gate/up check"
            );
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// Every combination of the fused ops gives the result of the composed block (the
    /// `FusionPolicy` is the only difference), within the tolerance of the reference comparison,
    /// with 1 to 18 rows (kernels on Metal for the sizes they cover).
    #[test]
    fn every_fusion_policy_matches_the_reference() {
        for device in devices() {
            let mut raw = layer_raw("model.layers.3", false, &device);
            let reference = Reference::from_raw("model.layers.3", &raw);
            let mut block =
                Qwen3Block::load(&mut raw, "model.layers.3", CFG, Some(QuantSpec::new(4, 64)))
                    .unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            for policy in [
                FusionPolicy::all(),
                FusionPolicy::none(),
                FusionPolicy {
                    norm_linear: true,
                    ..FusionPolicy::none()
                },
                FusionPolicy {
                    gate_up: true,
                    ..FusionPolicy::none()
                },
                FusionPolicy {
                    residual: true,
                    ..FusionPolicy::none()
                },
                // the products of one row too (the decode step of a single sequence)
                FusionPolicy::all().with_one_row(true),
                FusionPolicy {
                    norm_linear: true,
                    ..FusionPolicy::none().with_one_row(true)
                },
                FusionPolicy {
                    gate_up: true,
                    ..FusionPolicy::none().with_one_row(true)
                },
                FusionPolicy {
                    residual: true,
                    ..FusionPolicy::none().with_one_row(true)
                },
            ] {
                block.set_fusion(policy);
                assert_eq!(block.fusion(), policy);
                for t in [1usize, 5, 9, 18] {
                    let (x, rows) = inputs(t, 90 + t as u64, &device);
                    let pos = rope.offset(2, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let y = block
                        .forward(&x, &ctx, |q, k, v| {
                            sdpa(
                                q,
                                k,
                                v,
                                CFG.attn_scale(),
                                if t > 1 { Mask::Causal } else { Mask::None },
                            )
                        })
                        .unwrap();
                    let want = flatten(&reference.forward(&rows, 2, false, &no_lora));
                    assert_close(
                        &format!("{policy:?} t={t} on {}", crate::device::name(&device)),
                        &to_f32(&y).unwrap(),
                        &want,
                    );
                }
            }
        }
    }

    /// `rows` rows of activations of the layer `c` as `[1, rows, hidden]`.
    fn layer_input(c: &BlockConfig, rows: usize, device: &Device) -> Tensor {
        tensor(
            &noise(rows * c.hidden, 300 + rows as u64, 1.5),
            &[1, rows, c.hidden],
            DType::F16,
            device,
        )
        .unwrap()
    }

    /// One pass of `block` over `x` (a sequence of its rows) in the closure form, or through the
    /// layer handle of a KV arena, with the adapter scales `lora_scales`.
    fn layer_pass(
        block: &Qwen3Block,
        x: &Tensor,
        rope: &RopeTables,
        handle: bool,
        lora_scales: &[f32],
    ) -> Tensor {
        let c = block.config();
        let rows = x.dim(1).unwrap();
        let pos = rope.offset(0, 1).unwrap();
        let ctx = StepCtx {
            rope,
            positions: &pos,
            lora_scales,
        };
        if handle {
            let shape = KvShape {
                layers: 1,
                n_kv: c.n_kv_heads,
                head_dim: c.head_dim,
                dtype: DType::F16,
            };
            let mut arena = KvArena::new(shape, 4, x.device()).unwrap();
            let step = arena.begin(rows).unwrap();
            block
                .forward_layer(x, &ctx, step.layer(0, c.attn_scale()))
                .unwrap()
        } else {
            block
                .forward(x, &ctx, |q, k, v| {
                    sdpa(
                        q,
                        k,
                        v,
                        c.attn_scale(),
                        if rows > 1 { Mask::Causal } else { Mask::None },
                    )
                })
                .unwrap()
        }
    }

    /// The root of a beam step: a prompt of 5 tokens through `block` (one layer of KV) as a handle
    /// that the siblings of a step extend.
    fn beam_root(
        block: &Qwen3Block,
        rope: &RopeTables,
        device: &Device,
    ) -> crate::kv::BeamKvHandle {
        let c = block.config();
        let shape = KvShape {
            layers: 1,
            n_kv: c.n_kv_heads,
            head_dim: c.head_dim,
            dtype: DType::F16,
        };
        let mut arena = KvArena::new(shape, 16, device).unwrap();
        let prompt = layer_input(c, 5, device);
        let step = arena.begin(5).unwrap();
        let pos = rope.offset(0, 1).unwrap();
        let ctx = StepCtx {
            rope,
            positions: &pos,
            lora_scales: &[],
        };
        block
            .forward(&prompt, &ctx, |q, k, v| {
                step.attend(0, q, k, v, c.attn_scale())
            })
            .unwrap();
        arena.commit(step).unwrap();
        arena.to_beam_kv()
    }

    /// One beam step of `rows` siblings of `root` through `block`, `[rows, 1, hidden]` (the shape
    /// of the decode step of a beam search: `rows` sequences of one token each, the batch dimension
    /// carries the rows), in the closure form or through the layer handle of the ragged step.
    fn beam_pass(
        block: &Qwen3Block,
        root: &crate::kv::BeamKvHandle,
        rows: usize,
        rope: &RopeTables,
        device: &Device,
        handle: bool,
    ) -> Tensor {
        let c = block.config();
        let x = tensor(
            &noise(rows * c.hidden, 400 + rows as u64, 1.5),
            &[rows, 1, c.hidden],
            DType::F16,
            device,
        )
        .unwrap();
        let parents = vec![root; rows];
        let step = RaggedStep::beams(&parents).unwrap();
        let pos = rope.positions(step.positions()).unwrap();
        let ctx = StepCtx {
            rope,
            positions: &pos,
            lora_scales: &[],
        };
        if handle {
            block.forward_layer(&x, &ctx, step.layer(0, c.attn_scale()))
        } else {
            block.forward(&x, &ctx, |q, k, v| step.attend(0, q, k, v, c.attn_scale()))
        }
        .unwrap()
    }

    /// The fused ops are what a layer runs (the point of `FusionPolicy`): on a GPU each policy runs
    /// the kernels it asks for, for the rows that `FusedRows` fuses, in the closure form and
    /// through the layer handle of the KV owner, and none of them on the CPU or for one row. The
    /// composed layer gives the same output up to rounding, which is why no other test notices a
    /// hook that has stopped reaching its op (the merge of the three branches that edit this
    /// function is what this protects; `ops::fused_calls` is what it reads).
    #[test]
    fn the_layer_runs_the_fused_kernels_its_policy_asks_for() {
        let policies = [
            FusionPolicy::all(),
            FusionPolicy::none(),
            FusionPolicy {
                norm_linear: true,
                ..FusionPolicy::none()
            },
            FusionPolicy {
                gate_up: true,
                ..FusionPolicy::none()
            },
            FusionPolicy {
                residual: true,
                ..FusionPolicy::none()
            },
        ];
        for device in devices() {
            let mut raw = layer_raw_for(&COVERED, "l", false, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", COVERED, Some(QuantSpec::new(4, 64))).unwrap();
            // (the policy of the environment is not what is tested)
            block.set_fusion(FusionPolicy::all());
            assert_eq!(block.effective_fusion(), FusionPolicy::all());
            let rope = RopeTables::new(COVERED.head_dim, THETA, 64, &device).unwrap();
            let in_rows = fused_rows();
            for t in [1usize, 4, 8, 18] {
                let x = layer_input(&COVERED, t, &device);
                for policy in policies {
                    block.set_fusion(policy);
                    for handle in [false, true] {
                        if handle && policy != FusionPolicy::all() {
                            continue;
                        }
                        let run = counted(&device, || layer_pass(&block, &x, &rope, handle, &[]));
                        let on = device.is_metal();
                        // the kernels of the policy: the input norm with the QKV product, the post
                        // norm with the gate/up product, and the residual of o_proj and of
                        // down_proj
                        let want = (
                            usize::from(
                                on && policy.norm_linear && in_rows.norm_linear.contains(t),
                            ),
                            usize::from(on && policy.gate_up && in_rows.gate_up.contains(t)),
                        );
                        let residual = if policy.residual && in_rows.residual.contains(t) {
                            2
                        } else {
                            0
                        };
                        assert!(
                            (run.calls.norm_linear, run.calls.gate_up, run.calls.gelu)
                                == (want.0, want.1, 0)
                                && run.residual_is(residual),
                            "{} {policy:?} rows={t} handle={handle}: ran {:?}, expected \
                             norm_linear {} gate_up {} residual {residual}",
                            crate::device::name(&device),
                            run.calls,
                            want.0,
                            want.1
                        );
                    }
                }
            }
            // the decode step of a beam search: `[beams, 1, hidden]`, the rows in the batch
            // dimension (every pass above has the batch 1 and the rows in the sequence dimension:
            // a count of the rows that looked at one dimension only, or a fusion skipped for a
            // sequence of one, would pass them all)
            let root = beam_root(&block, &rope, &device);
            for beams in [4usize, 8, 12] {
                for policy in policies {
                    block.set_fusion(policy);
                    for handle in [false, true] {
                        if handle && policy != FusionPolicy::all() {
                            continue;
                        }
                        let run = counted(&device, || {
                            beam_pass(&block, &root, beams, &rope, &device, handle)
                        });
                        let on = device.is_metal();
                        let want = (
                            usize::from(
                                on && policy.norm_linear && in_rows.norm_linear.contains(beams),
                            ),
                            usize::from(on && policy.gate_up && in_rows.gate_up.contains(beams)),
                        );
                        let residual = if policy.residual && in_rows.residual.contains(beams) {
                            2
                        } else {
                            0
                        };
                        assert!(
                            (run.calls.norm_linear, run.calls.gate_up, run.calls.gelu)
                                == (want.0, want.1, 0)
                                && run.residual_is(residual),
                            "{} {policy:?} beams={beams} handle={handle}: ran {:?}, expected \
                             norm_linear {} gate_up {} residual {residual}",
                            crate::device::name(&device),
                            run.calls,
                            want.0,
                            want.1
                        );
                    }
                }
            }
        }
    }

    /// A mounted adapter keeps the fused op of its projection out, and only that one: q, k or v
    /// run the norm on its own (the adapter reads its output), gate or up the composed gate/up
    /// product, o and down the composed residual add; an adapter whose scale is zero is not active
    /// and every fusion runs.
    #[test]
    fn an_active_adapter_keeps_the_fused_op_of_its_projection_out() {
        let c = COVERED;
        let dims = |which: &str| match which {
            "q" => (c.hidden, c.q_dim()),
            "k" | "v" => (c.hidden, c.kv_dim()),
            "o" => (c.q_dim(), c.hidden),
            "gate" | "up" => (c.hidden, c.intermediate),
            _ => (c.intermediate, c.hidden),
        };
        for device in devices() {
            let mut raw = layer_raw_for(&c, "l", false, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", c, Some(QuantSpec::new(4, 64))).unwrap();
            block.set_fusion(FusionPolicy::all());
            let rope = RopeTables::new(c.head_dim, THETA, 64, &device).unwrap();
            let x = layer_input(&c, 8, &device);
            for which in ["q", "k", "v", "o", "gate", "up", "down"] {
                let (n_in, n_out) = dims(which);
                let a = tensor(&noise(4 * n_in, 7, 0.2), &[4, n_in], DType::F16, &device).unwrap();
                let b =
                    tensor(&noise(n_out * 4, 8, 0.2), &[n_out, 4], DType::F16, &device).unwrap();
                let overlay = LoraOverlay::from_raw(&a, &b, DType::F16).unwrap();
                let mut layer = LoraAdapterLayer::default();
                match which {
                    "q" => layer.q = Some(overlay),
                    "k" => layer.k = Some(overlay),
                    "v" => layer.v = Some(overlay),
                    "o" => layer.o = Some(overlay),
                    "gate" => layer.gate = Some(overlay),
                    "up" => layer.up = Some(overlay),
                    _ => layer.down = Some(overlay),
                }
                block.set_loras(BlockLoras::stack(&[&layer]).unwrap());
                for (scale, active) in [(0.5f32, true), (0.0, false)] {
                    let run = counted(&device, || layer_pass(&block, &x, &rope, false, &[scale]));
                    let on = usize::from(device.is_metal());
                    let want_norm = on * usize::from(!(active && matches!(which, "q" | "k" | "v")));
                    let want_gate_up =
                        on * usize::from(!(active && matches!(which, "gate" | "up")));
                    let residual = 2 - usize::from(active && matches!(which, "o" | "down"));
                    assert!(
                        (run.calls.norm_linear, run.calls.gate_up) == (want_norm, want_gate_up)
                            && run.residual_is(residual),
                        "{} adapter on {which} (scale {scale}): ran {:?}, expected norm_linear \
                         {want_norm} gate_up {want_gate_up} residual {residual}",
                        crate::device::name(&device),
                        run.calls
                    );
                }
            }
        }
    }

    /// The products of one row with an active adapter, one token at a time (the decode step of a
    /// single sequence: no shipped decoder mounts adapters on the layers that fuse the products of
    /// one row, the policy must still be right for one that does): with an adapter on each of the
    /// seven projections in turn, a decode step after a prefill answers what the composed layer
    /// answers, the update of the adapter being in the answer (it moves it, which the composed
    /// layers without and with it show), and the fused op of the projection that the adapter sits
    /// on stays out of the step while the others run (an adapter of scale zero is not active: every
    /// fusion runs).
    #[test]
    fn an_active_adapter_is_applied_by_a_layer_whose_products_of_one_row_are_fused() {
        let c = COVERED;
        let dims = |which: &str| match which {
            "q" => (c.hidden, c.q_dim()),
            "k" | "v" => (c.hidden, c.kv_dim()),
            "o" => (c.q_dim(), c.hidden),
            "gate" | "up" => (c.hidden, c.intermediate),
            _ => (c.intermediate, c.hidden),
        };
        for device in devices() {
            let on = device.is_metal();
            let mut raw = layer_raw_for(&c, "l", false, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", c, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(c.head_dim, THETA, 64, &device).unwrap();
            let x_all = layer_input(&c, 4, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: c.n_kv_heads,
                head_dim: c.head_dim,
                dtype: DType::F16,
            };
            // a prefill of three tokens, then the decode step of the fourth: its output and the
            // fused ops that it ran
            let decode_step = |block: &Qwen3Block, scales: &[f32]| {
                let mut arena = KvArena::new(shape, 16, &device).unwrap();
                for (from, to) in [(0usize, 3usize), (3, 4)] {
                    let x = x_all.narrow(1, from, to - from).unwrap();
                    let pos = rope.offset(from, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: scales,
                    };
                    let step = arena.begin(to - from).unwrap();
                    let before = crate::ops::fused_calls();
                    let y = block
                        .forward_layer(&x, &ctx, step.layer(0, c.attn_scale()))
                        .unwrap();
                    let calls = crate::ops::fused_calls().since(before);
                    arena.commit(step).unwrap();
                    if to == 4 {
                        return (to_f32(&y).unwrap(), calls);
                    }
                }
                unreachable!()
            };
            block.set_fusion(FusionPolicy::none());
            let (bare, _) = decode_step(&block, &[]);
            for which in ["q", "k", "v", "o", "gate", "up", "down"] {
                let (n_in, n_out) = dims(which);
                let a = tensor(&noise(4 * n_in, 7, 0.2), &[4, n_in], DType::F16, &device).unwrap();
                let b =
                    tensor(&noise(n_out * 4, 8, 0.2), &[n_out, 4], DType::F16, &device).unwrap();
                let overlay = LoraOverlay::from_raw(&a, &b, DType::F16).unwrap();
                let mut layer = LoraAdapterLayer::default();
                match which {
                    "q" => layer.q = Some(overlay),
                    "k" => layer.k = Some(overlay),
                    "v" => layer.v = Some(overlay),
                    "o" => layer.o = Some(overlay),
                    "gate" => layer.gate = Some(overlay),
                    "up" => layer.up = Some(overlay),
                    _ => layer.down = Some(overlay),
                }
                block.set_loras(BlockLoras::stack(&[&layer]).unwrap());
                for (scale, active) in [(0.5f32, true), (0.0, false)] {
                    block.set_fusion(FusionPolicy::none());
                    let (composed, _) = decode_step(&block, &[scale]);
                    let peak = composed.iter().fold(0f32, |m, v| m.max(v.abs()));
                    let (moved, _) = diff(&composed, &bare);
                    if active {
                        assert!(
                            moved > 0.002 * peak,
                            "{} adapter on {which}: the adapter does not move the decode step \
                             ({moved} of {peak}), the comparison below would say nothing",
                            crate::device::name(&device)
                        );
                    } else {
                        assert!(
                            moved < 1e-6 * peak.max(1.0),
                            "{} adapter on {which} of scale zero moved the step by {moved}",
                            crate::device::name(&device)
                        );
                    }
                    block.set_fusion(FusionPolicy::all().with_one_row(true));
                    let (fused, calls) = decode_step(&block, &[scale]);
                    let name = format!(
                        "{} one row, adapter on {which} (scale {scale})",
                        crate::device::name(&device)
                    );
                    assert_close(&name, &fused, &composed);
                    let want_norm =
                        usize::from(on && !(active && matches!(which, "q" | "k" | "v")));
                    let want_gate_up =
                        usize::from(on && !(active && matches!(which, "gate" | "up")));
                    let want_residual = if on {
                        2 - usize::from(active && matches!(which, "o" | "down"))
                    } else {
                        0
                    };
                    assert_eq!(
                        (calls.norm_linear, calls.gate_up, calls.residual),
                        (want_norm, want_gate_up, want_residual),
                        "{name}: ran {calls:?}"
                    );
                }
            }
        }
    }

    /// The fused norm products are guarded where the layer calls them and not only in the answer of
    /// `effective_fusion`: a layer whose input norm weight is beyond the bound of `f16` never sends
    /// its QKV product to the fused kernel (it runs the composed norm), and the same for the
    /// post-attention norm and the gate/up product, with every fusion asked for, and the products
    /// of the other norm are unaffected.
    #[test]
    fn a_norm_weight_beyond_the_bound_keeps_its_product_out_of_the_fused_kernel() {
        let c = COVERED;
        let with_large_channel = |norm: &str, device: &Device| {
            let mut raw = layer_raw_for(&c, "l", false, device);
            let mut v: Vec<f32> = noise(c.hidden, 5, 0.3).iter().map(|x| x + 1.0).collect();
            v[5] = 20000.0;
            raw.insert(
                format!("l.{norm}.weight"),
                tensor(&v, &[c.hidden], DType::F16, device).unwrap(),
            );
            let mut block =
                Qwen3Block::load(&mut raw, "l", c, Some(QuantSpec::new(4, 64))).unwrap();
            block.set_fusion(FusionPolicy::all());
            block
        };
        for device in devices() {
            let rope = RopeTables::new(c.head_dim, THETA, 64, &device).unwrap();
            let x = layer_input(&c, 8, &device);
            let on = usize::from(device.is_metal());
            for (norm, safe) in [
                (
                    "input_layernorm",
                    FusionPolicy {
                        norm_linear: false,
                        ..FusionPolicy::all()
                    },
                ),
                (
                    "post_attention_layernorm",
                    FusionPolicy {
                        gate_up: false,
                        ..FusionPolicy::all()
                    },
                ),
            ] {
                let block = with_large_channel(norm, &device);
                assert_eq!(block.fusion(), FusionPolicy::all(), "what was asked");
                assert_eq!(block.effective_fusion(), safe, "{norm}");
                let want_norm = on * usize::from(safe.norm_linear);
                let want_gate_up = on * usize::from(safe.gate_up);
                for handle in [false, true] {
                    let run = counted(&device, || layer_pass(&block, &x, &rope, handle, &[]));
                    assert!(
                        (run.calls.norm_linear, run.calls.gate_up) == (want_norm, want_gate_up)
                            && run.residual_is(2),
                        "{} large channel in {norm}, handle={handle}: ran {:?}, expected \
                         norm_linear {want_norm} gate_up {want_gate_up} residual 2",
                        crate::device::name(&device),
                        run.calls
                    );
                    // (a channel of 20000 in the input norm is something the composed layer
                    // survives: the normalized activation of the channel is of unit size; in the
                    // post-attention norm the output is not finite even though no fused kernel
                    // ran, the composed code itself leaves the range of `f16` there, which is why
                    // the bound exists)
                    if norm == "input_layernorm" {
                        assert!(to_f32(&run.out).unwrap().iter().all(|v| v.is_finite()));
                    }
                }
            }
        }
    }

    /// A residual stream with a massive activation (a value of 20000 in rows of values of unit
    /// size: what the real model's carries) and norm weights of about 4, through the whole layer
    /// with 4, 8 and 16 rows (the vector kernel of the accelerators, one tile) and with 17, 24 and
    /// 48 (its first pass, and the other kernels): `x * norm_weight` is beyond the range of `f16`
    /// (65504 for 20000 * 4 = 80000 would be 16 bits of it), the normalized value is not. Every
    /// fusion on is finite and as close to the f64 reference as the composed code.
    #[test]
    fn massive_activations_stay_finite_and_accurate_through_the_fused_block() {
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            vector(
                &mut raw,
                "l.input_layernorm.weight",
                CFG.hidden,
                11,
                4.0,
                &device,
            );
            vector(
                &mut raw,
                "l.post_attention_layernorm.weight",
                CFG.hidden,
                12,
                4.0,
                &device,
            );
            let reference = Reference::from_raw("l", &raw);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            // every fusion asked for, whatever `CHIME_CANDLE_FUSION` says
            block.set_fusion(FusionPolicy::all());
            assert_eq!(block.effective_fusion(), FusionPolicy::all());
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            for rows in [1usize, 4, 8, 16, 17, 24, 48] {
                let mut values = noise(rows * CFG.hidden, 70 + rows as u64, 1.5);
                for (r, row) in values.chunks_mut(CFG.hidden).enumerate() {
                    row[(17 + 31 * r) % CFG.hidden] = if r % 2 == 0 { 20000.0 } else { -20000.0 };
                }
                let x = tensor(&values, &[1, rows, CFG.hidden], DType::F16, &device).unwrap();
                // what the f16 tensor holds, as the rows of the reference
                let host = to_f32(&x).unwrap();
                let host_rows: Vec<Vec<f64>> = host
                    .chunks(CFG.hidden)
                    .map(|r| r.iter().map(|&v| f64::from(v)).collect())
                    .collect();
                let want = flatten(&reference.forward(&host_rows, 0, false, &no_lora));
                let pos = rope.offset(0, 1).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                let mut got = Vec::new();
                for policy in [FusionPolicy::all().with_one_row(true), FusionPolicy::none()] {
                    block.set_fusion(policy);
                    let y = block
                        .forward(&x, &ctx, |q, k, v| {
                            sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                        })
                        .unwrap();
                    let y = to_f32(&y).unwrap();
                    assert!(
                        y.iter().all(|v| v.is_finite()),
                        "{policy:?} rows={rows} on {}: infinite or NaN",
                        crate::device::name(&device)
                    );
                    assert_close(
                        &format!("{policy:?} rows={rows} on {}", crate::device::name(&device)),
                        &y,
                        &want,
                    );
                    got.push(y);
                }
                // the fused layer and the composed one agree with each other as well
                assert_close(
                    &format!("fused against composed, rows={rows}"),
                    &got[0],
                    &got[1],
                );
            }
        }
    }

    /// The fused norm products are used only where the parameters of the layer are inside the
    /// range of `f16`: a norm weight so large that the decoded weights times it can leave it runs
    /// the composed code and says so (`effective_fusion`), and the other fusions are unaffected.
    /// One channel of 20000 in the input norm is something the composed layer survives (the
    /// normalized activation of a channel is of unit size, `x * weight` stays below 65504 where
    /// it matters), so there the unsafe fused product, asked for, is the composed layer bit for
    /// bit.
    #[test]
    fn a_norm_weight_beyond_the_bound_of_f16_runs_the_composed_norm_products() {
        let one_large_channel = |raw: &mut RawTensors, name: &str, seed: u64, device: &Device| {
            let mut v: Vec<f32> = noise(CFG.hidden, seed, 0.3)
                .iter()
                .map(|x| x + 1.0)
                .collect();
            v[5] = 20000.0;
            raw.insert(
                name.to_string(),
                tensor(&v, &[CFG.hidden], DType::F16, device).unwrap(),
            );
        };
        for device in devices() {
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let run = |block: &Qwen3Block, x: &Tensor| {
                let pos = rope.offset(0, 1).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                to_f32(
                    &block
                        .forward(x, &ctx, |q, k, v| {
                            sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                        })
                        .unwrap(),
                )
                .unwrap()
            };
            let load = |raw: &mut RawTensors| {
                let mut block =
                    Qwen3Block::load(raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
                // every fusion asked for, whatever `CHIME_CANDLE_FUSION` says
                block.set_fusion(FusionPolicy::all());
                block
            };
            // parameters of the size of the shipped packs: every fusion on
            let mut raw = layer_raw("l", false, &device);
            assert_eq!(load(&mut raw).effective_fusion(), FusionPolicy::all());
            // the input norm: the QKV product is not fused, the others are
            let mut raw = layer_raw("l", false, &device);
            one_large_channel(&mut raw, "l.input_layernorm.weight", 1, &device);
            let mut block = load(&mut raw);
            assert_eq!(
                block.effective_fusion(),
                FusionPolicy {
                    norm_linear: false,
                    ..FusionPolicy::all()
                }
            );
            assert_eq!(block.fusion(), FusionPolicy::all(), "what was asked");
            // asked for, the unsafe product is the composed one, bit for bit: with 8 rows and, with
            // the products of one row fused as well, with the single row of a decode step
            for (rows, one_row) in [(8usize, false), (1, true), (1, false)] {
                let (x, _) = inputs(rows, 5, &device);
                block.set_fusion(
                    FusionPolicy {
                        norm_linear: true,
                        ..FusionPolicy::none()
                    }
                    .with_one_row(one_row),
                );
                assert!(
                    !block.effective_fusion().norm_linear,
                    "rows={rows} one_row={one_row}: the guard covers every row count"
                );
                let asked = run(&block, &x);
                block.set_fusion(FusionPolicy::none());
                let composed = run(&block, &x);
                assert!(composed.iter().all(|v| v.is_finite()));
                assert_eq!(
                    asked, composed,
                    "rows={rows} one_row={one_row}: the unsafe fused product runs the composed \
                     code"
                );
            }
            // the post-attention norm: the gate/up product is not fused
            let mut raw = layer_raw("l", false, &device);
            one_large_channel(&mut raw, "l.post_attention_layernorm.weight", 2, &device);
            assert_eq!(
                load(&mut raw).effective_fusion(),
                FusionPolicy {
                    gate_up: false,
                    ..FusionPolicy::all()
                }
            );
        }
    }

    #[test]
    fn rows_of_a_batch_use_their_own_positions() {
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let reference = Reference::from_raw("l", &raw);
            let block = Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let starts = [0usize, 5, 9];
            let x = tensor(
                &noise(3 * CFG.hidden, 77, 1.5),
                &[3, 1, CFG.hidden],
                DType::F16,
                &device,
            )
            .unwrap();
            let pos = rope.positions(&starts).unwrap();
            let ctx = StepCtx {
                rope: &rope,
                positions: &pos,
                lora_scales: &[],
            };
            let y = block
                .forward(&x, &ctx, |q, k, v| {
                    sdpa(q, k, v, CFG.attn_scale(), Mask::None)
                })
                .unwrap();
            let host = to_f32(&x).unwrap();
            let mut want = Vec::new();
            for (r, &s) in starts.iter().enumerate() {
                let row: Vec<f64> = host[r * CFG.hidden..(r + 1) * CFG.hidden]
                    .iter()
                    .map(|&v| f64::from(v))
                    .collect();
                want.extend(flatten(&reference.forward(&[row], s, false, &no_lora)));
            }
            assert_close("batch rows", &to_f32(&y).unwrap(), &want);
        }
    }

    #[test]
    fn cached_incremental_decode_equals_the_full_forward() {
        for device in devices() {
            let mut raw = layer_raw("l", true, &device);
            let reference = Reference::from_raw("l", &raw);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let (x_all, rows) = inputs(8, 5, &device);
            let want = flatten(&reference.forward(&rows, 0, true, &no_lora));
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            // the closure form (composed code) and the layer handle (fused q / k norm + rope +
            // cache write on Metal), with and without the fused products of one row (the chunks
            // of one token are the decode step)
            for (handle, one_row) in [(false, false), (true, false), (true, true)] {
                block.set_fusion(FusionPolicy::all().with_one_row(one_row));
                let mut arena = KvArena::new(shape, 4, &device).unwrap();
                let mut got = Vec::new();
                // prefill 5 tokens, extend by 1, then 2 (chunks of different lengths)
                for (from, to) in [(0usize, 5usize), (5, 6), (6, 8)] {
                    let x = x_all.narrow(1, from, to - from).unwrap();
                    let step = arena.begin(to - from).unwrap();
                    let pos = rope.offset(from, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let y = if handle {
                        block.forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                    } else {
                        block.forward(&x, &ctx, |q, k, v| {
                            step.attend(0, q, k, v, CFG.attn_scale())
                        })
                    }
                    .unwrap();
                    arena.commit(step).unwrap();
                    got.extend(to_f32(&y).unwrap());
                }
                assert_close(
                    &format!("cached decode (handle {handle}, one row {one_row})"),
                    &got,
                    &want,
                );
            }
        }
    }

    /// A decode step of one row is five dispatches per layer with every product of one row fused
    /// and the attention of the step in one dispatch (the input norm and the QKV product, the
    /// whole attention: q / k norm, rope, cache write and attention, `o_proj` and its residual,
    /// the post-attention norm with the gate/up product and `silu(gate) * up`, `down_proj` and its
    /// residual), six when the attention takes two (`CHIME_CANDLE_FUSED_DECODE_ATTN=0`), twelve
    /// without any of them and eleven with only the attention, on Metal; with the residual adds
    /// fused only where the accelerators are (`OneRowOps::residual_everywhere` off,
    /// `CHIME_CANDLE_ONE_ROW=nax`) they stay separate on a GPU without them (two more), and with
    /// only the gate/up product fused it is nine (measured).
    #[test]
    fn a_decode_step_of_one_row_is_five_dispatches_per_layer() {
        use crate::ops::fused_attention::{DecodeSwitch, scoped_decode_switch};
        if let Some(device) = private_gpu() {
            if !crate::ops::qk_rope_append::enabled() {
                return; // a run that turned the fused attention off has more dispatches
            }
            let mut raw = layer_raw("l", false, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let only_where_the_accelerators_are = OneRowOps {
                residual_everywhere: false,
                ..OneRowOps::ALL
            };
            let gate_up_only = OneRowOps {
                gate_up: true,
                ..OneRowOps::NONE
            };
            let attention_only = OneRowOps {
                attention: true,
                ..OneRowOps::NONE
            };
            // (what a step has: the counts that are right for it, fixed or the range that the
            // accelerators decide; the attention is one dispatch or the two of the front half and
            // the attention: forced here, the default follows the accelerators of the GPU and the
            // dtype, and is tested apart)
            for (one_row, switch, fixed) in [
                (OneRowOps::NONE, DecodeSwitch::On, Some(12u64)),
                (OneRowOps::ALL, DecodeSwitch::On, Some(5)),
                (OneRowOps::ALL, DecodeSwitch::Off, Some(6)),
                (attention_only, DecodeSwitch::On, Some(11)),
                (only_where_the_accelerators_are, DecodeSwitch::Off, None),
                (gate_up_only, DecodeSwitch::On, Some(9)),
            ] {
                let _scoped = scoped_decode_switch(switch);
                // The residual add is fused where the accelerators are. That is what the GPU says
                // now, and it can say something else a moment later in a process whose accelerator
                // kernels do not build (`CANDLE_METAL_NAX_FAIL_BUILD`: the first product of any
                // test thread that needs one turns them off), so the answer is asked before and
                // after the steps: six dispatches where it was fused all along, eight where it was
                // not, and anything between the two when it changed meanwhile.
                let allowed_before = crate::ops::residual_fusion_allowed(&device);
                block.set_fusion(FusionPolicy::all().with_one_row_ops(one_row));
                let mut arena = KvArena::new(shape, 16, &device).unwrap();
                let (x_all, _) = inputs(10, 8, &device);
                let mut counts = Vec::new();
                for t in 0..10usize {
                    let x = x_all.narrow(1, t, 1).unwrap();
                    let step = arena.begin(1).unwrap();
                    let pos = rope.offset(t, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let before = encoders(&device);
                    let y = block
                        .forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                        .unwrap();
                    counts.push(encoders(&device) - before);
                    arena.commit(step).unwrap();
                    drop(y);
                }
                let allowed_after = crate::ops::residual_fusion_allowed(&device);
                let (lowest, highest) = fixed.map_or(
                    (
                        if allowed_before || allowed_after {
                            6
                        } else {
                            8
                        },
                        if allowed_before && allowed_after {
                            6
                        } else {
                            8
                        },
                    ),
                    |n| (n, n),
                );
                // the first step may create pipelines (no dispatch), every step has the count
                assert!(
                    counts.iter().all(|c| (lowest..=highest).contains(c)),
                    "one row {one_row:?}, kernel {switch:?}: {counts:?}, want \
                     {lowest}..={highest} per layer (residual fusion allowed before: \
                     {allowed_before}, after: {allowed_after})"
                );
            }
        }
    }

    /// The policy of an engine that decodes one sequence (`one_row`) asks the layer handle for the
    /// attention of a decode token in one dispatch; the policy of the Pinyin engine, a prefill, a
    /// step of several tokens and the closure form never do. The count is the kernel's own
    /// (per thread), and the answers agree with the composed code.
    #[test]
    fn only_the_decode_policy_asks_for_the_one_dispatch_attention() {
        use crate::ops::{
            fused_attention::{self, DecodeSwitch, scoped_decode_switch},
            qk_rope_append,
        };
        // what is tested is who asks, not which GPUs take it by default
        let _on = scoped_decode_switch(DecodeSwitch::On);
        for device in devices() {
            let mut raw = layer_raw("l", true, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let (x_all, _) = inputs(8, 5, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let on_gpu = device.is_metal() && qk_rope_append::enabled();
            for one_row in [false, true] {
                block.set_fusion(FusionPolicy::all().with_one_row(one_row));
                // the handle, and the closure form that never fuses (the composed reference)
                let mut arenas = [
                    KvArena::new(shape, 16, &device).unwrap(),
                    KvArena::new(shape, 16, &device).unwrap(),
                ];
                // a prefill of 5 tokens, a decode token, a chunk of 2 (a verification pass)
                for (from, to) in [(0usize, 5usize), (5, 6), (6, 8)] {
                    let x = x_all.narrow(1, from, to - from).unwrap();
                    let pos = rope.offset(from, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let mut ys = Vec::new();
                    for (i, arena) in arenas.iter_mut().enumerate() {
                        let step = arena.begin(to - from).unwrap();
                        let before = fused_attention::decode_calls();
                        let y = if i == 0 {
                            block.forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                        } else {
                            block.forward(&x, &ctx, |q, k, v| {
                                step.attend(0, q, k, v, CFG.attn_scale())
                            })
                        }
                        .unwrap();
                        let ran = fused_attention::decode_calls() - before;
                        let want = usize::from(i == 0 && on_gpu && one_row && to - from == 1);
                        assert_eq!(
                            ran,
                            want,
                            "one row {one_row}, tokens {from}..{to}, {}: the kernel ran {ran} \
                             times",
                            ["handle", "closure"][i]
                        );
                        arena.commit(step).unwrap();
                        ys.push(to_f32(&y).unwrap());
                    }
                    assert_close(
                        &format!("one row {one_row}, tokens {from}..{to}"),
                        &ys[0],
                        &ys[1],
                    );
                }
            }
        }
    }

    /// What the default does: the GPUs with the neural accelerators take the one-dispatch attention
    /// of the decode step, the others keep the two dispatches (the parity gates decide: see
    /// `fused_attention::DecodeSwitch::Auto`).
    #[test]
    fn by_default_the_decode_step_takes_the_one_dispatch_attention_on_accelerator_gpus_only() {
        use crate::ops::{
            fused_attention::{self, DecodeSwitch, scoped_decode_switch},
            has_accelerators, qk_rope_append,
        };
        let _auto = scoped_decode_switch(DecodeSwitch::Auto);
        for device in devices() {
            let mut raw = layer_raw("l", true, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            block.set_fusion(FusionPolicy::all().with_one_row(true));
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let (x_all, _) = inputs(4, 5, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let mut arena = KvArena::new(shape, 16, &device).unwrap();
            let accelerators_before = has_accelerators(&device);
            let mut ran = 0;
            for (from, to) in [(0usize, 3usize), (3, 4)] {
                let x = x_all.narrow(1, from, to - from).unwrap();
                let pos = rope.offset(from, 1).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                let step = arena.begin(to - from).unwrap();
                let before = fused_attention::decode_calls();
                block
                    .forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                    .unwrap();
                ran += fused_attention::decode_calls() - before;
                arena.commit(step).unwrap();
            }
            // (a build of the accelerator kernels that fails turns them off in the middle of a
            // run: the answer may be either then)
            let allowed = |accelerators: bool| {
                usize::from(device.is_metal() && accelerators && qk_rope_append::enabled())
            };
            let (first, last) = (
                allowed(accelerators_before),
                allowed(has_accelerators(&device)),
            );
            assert!(
                ran == first || ran == last,
                "{}: {ran} kernels, expected {first} or {last}",
                crate::device::name(&device)
            );
        }
    }

    /// An engine whose policy leaves the attention out of the products of one row
    /// (`OneRowOps::attention` off: the table of an engine says so for a model whose step is too
    /// long for the saved dispatch to be worth the 3 % line) takes the two dispatches whatever the
    /// switch says, forced included (`CHIME_CANDLE_FUSED_DECODE_ATTN=1` lifts the conditions of the
    /// kernel, the GPU and the dtype, and does not make an engine ask: the policy names the
    /// engines); the policy that names it takes the one dispatch where the switch lets the step
    /// have it, and the policy of the Pinyin engine never asks. The answers agree with the
    /// composed code in every case.
    #[test]
    fn a_policy_without_the_attention_takes_the_two_dispatches_whatever_the_switch_says() {
        use crate::ops::{
            fused_attention::{self, DecodeSwitch, scoped_decode_switch},
            qk_rope_append,
        };
        let without_attention = OneRowOps {
            attention: false,
            ..OneRowOps::ALL
        };
        let attention_only = OneRowOps {
            attention: true,
            ..OneRowOps::NONE
        };
        for device in devices() {
            let mut raw = layer_raw("l", true, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let (x_all, _) = inputs(5, 5, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let on_gpu = device.is_metal() && qk_rope_append::enabled();
            let mut reference: Option<Vec<Vec<f32>>> = None;
            for (ops, switch, takes) in [
                (OneRowOps::ALL, DecodeSwitch::On, true),
                (attention_only, DecodeSwitch::On, true),
                (OneRowOps::ALL, DecodeSwitch::Off, false),
                (attention_only, DecodeSwitch::Off, false),
                // the policy that leaves the attention out: the two dispatches, forced or not
                (without_attention, DecodeSwitch::On, false),
                (without_attention, DecodeSwitch::Auto, false),
                // the policy of the Pinyin engine asks for nothing, forced or not
                (OneRowOps::NONE, DecodeSwitch::On, false),
                (OneRowOps::NONE, DecodeSwitch::Auto, false),
            ] {
                let _scoped = scoped_decode_switch(switch);
                block.set_fusion(FusionPolicy::all().with_one_row_ops(ops));
                assert_eq!(block.effective_fusion().one_row.attention, ops.attention);
                let mut arena = KvArena::new(shape, 16, &device).unwrap();
                let (mut ran, mut ys) = (0, Vec::new());
                // a prefill of 3 tokens, then two decode tokens
                for (from, to) in [(0usize, 3usize), (3, 4), (4, 5)] {
                    let x = x_all.narrow(1, from, to - from).unwrap();
                    let pos = rope.offset(from, 1).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let step = arena.begin(to - from).unwrap();
                    let before = fused_attention::decode_calls();
                    let y = block
                        .forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                        .unwrap();
                    ran += fused_attention::decode_calls() - before;
                    arena.commit(step).unwrap();
                    ys.push(to_f32(&y).unwrap());
                }
                let name = format!(
                    "{}: one row {ops:?}, switch {switch:?}",
                    crate::device::name(&device)
                );
                assert_eq!(ran, 2 * usize::from(takes && on_gpu), "{name}: kernels run");
                match &reference {
                    None => reference = Some(ys),
                    Some(first) => {
                        for (t, (a, b)) in first.iter().zip(&ys).enumerate() {
                            assert_close(&format!("{name}, chunk {t}"), a, b);
                        }
                    }
                }
            }
        }
    }

    /// Adapters on q, k and v (the block then splits the projections itself and the kernel gets the
    /// views of the sums): the decode attention takes the step all the same.
    #[test]
    fn a_decode_step_with_adapters_on_q_k_and_v_takes_the_one_dispatch_attention() {
        use crate::ops::{
            fused_attention::{self, DecodeSwitch, scoped_decode_switch},
            qk_rope_append,
        };
        let _on = scoped_decode_switch(DecodeSwitch::On);
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let mut layer = LoraAdapterLayer::default();
            for (name, n_out, seed) in [
                ("q", CFG.q_dim(), 610u64),
                ("k", CFG.kv_dim(), 620),
                ("v", CFG.kv_dim(), 630),
            ] {
                let a = tensor(
                    &noise(8 * CFG.hidden, seed, 0.2),
                    &[8, CFG.hidden],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let b = tensor(
                    &noise(n_out * 8, seed + 1, 0.2),
                    &[n_out, 8],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let overlay = LoraOverlay::from_raw(&a, &b, DType::F16).unwrap();
                match name {
                    "q" => layer.q = Some(overlay),
                    "k" => layer.k = Some(overlay),
                    _ => layer.v = Some(overlay),
                }
            }
            block.set_loras(BlockLoras::stack(&[&layer]).unwrap());
            block.set_fusion(FusionPolicy::all().with_one_row(true));
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let (x_all, _) = inputs(7, 6, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let on_gpu = device.is_metal() && qk_rope_append::enabled();
            let scales = [0.7f32];
            let mut arenas = [
                KvArena::new(shape, 16, &device).unwrap(),
                KvArena::new(shape, 16, &device).unwrap(),
            ];
            let mut ran_total = 0;
            for (from, to) in [(0usize, 4usize), (4, 5), (5, 6), (6, 7)] {
                let x = x_all.narrow(1, from, to - from).unwrap();
                let pos = rope.offset(from, 1).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &scales,
                };
                let mut ys = Vec::new();
                for (i, arena) in arenas.iter_mut().enumerate() {
                    let step = arena.begin(to - from).unwrap();
                    let before = fused_attention::decode_calls();
                    let y = if i == 0 {
                        block.forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                    } else {
                        block.forward(&x, &ctx, |q, k, v| {
                            step.attend(0, q, k, v, CFG.attn_scale())
                        })
                    }
                    .unwrap();
                    if i == 0 {
                        ran_total += fused_attention::decode_calls() - before;
                    }
                    arena.commit(step).unwrap();
                    ys.push(to_f32(&y).unwrap());
                }
                assert_close(&format!("adapters, tokens {from}..{to}"), &ys[0], &ys[1]);
            }
            assert_eq!(ran_total, if on_gpu { 3 } else { 0 });
        }
    }

    #[test]
    fn a_ragged_beam_step_through_the_block_equals_per_beam_forwards() {
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let reference = Reference::from_raw("l", &raw);
            let block = Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let mut arena = KvArena::new(shape, 32, &device).unwrap();
            // a prompt of 6 tokens
            let (x_prompt, prompt_rows) = inputs(6, 9, &device);
            let step = arena.begin(6).unwrap();
            let pos = rope.offset(0, 1).unwrap();
            let ctx = StepCtx {
                rope: &rope,
                positions: &pos,
                lora_scales: &[],
            };
            block
                .forward(&x_prompt, &ctx, |q, k, v| {
                    step.attend(0, q, k, v, CFG.attn_scale())
                })
                .unwrap();
            arena.commit(step).unwrap();
            let root = arena.to_beam_kv();
            // step 1: three siblings with different tokens; step 2: ragged (children and root)
            // Runs one step; returns the children and the full input sequence of every child.
            let run = |parents: &[&crate::kv::BeamKvHandle],
                       ctxs: &[Vec<Vec<f64>>],
                       seed: u64,
                       handle: bool|
             -> (Vec<crate::kv::BeamKvHandle>, Vec<Vec<Vec<f64>>>) {
                let rows = parents.len();
                let x = tensor(
                    &noise(rows * CFG.hidden, seed, 1.5),
                    &[rows, 1, CFG.hidden],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let step = RaggedStep::beams(parents).unwrap();
                let pos = rope.positions(step.positions()).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                let y = if handle {
                    block.forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                } else {
                    block.forward(&x, &ctx, |q, k, v| {
                        step.attend(0, q, k, v, CFG.attn_scale())
                    })
                }
                .unwrap();
                let (xh, yh) = (to_f32(&x).unwrap(), to_f32(&y).unwrap());
                let mut seqs = Vec::new();
                for r in 0..rows {
                    let mut seq = ctxs[r].clone();
                    seq.push(
                        xh[r * CFG.hidden..(r + 1) * CFG.hidden]
                            .iter()
                            .map(|&v| f64::from(v))
                            .collect(),
                    );
                    let want = flatten(&reference.forward(&seq, 0, false, &no_lora));
                    let last = &want[(seq.len() - 1) * CFG.hidden..];
                    assert_close(
                        &format!("beam row {r} of {rows}"),
                        &yh[r * CFG.hidden..(r + 1) * CFG.hidden],
                        last,
                    );
                    seqs.push(seq);
                }
                (step.finish(true).unwrap(), seqs)
            };
            // the closure form (composed code), then the layer handle (fused ops on Metal)
            for handle in [false, true] {
                let (kids, first) = run(
                    &[&root, &root, &root],
                    &[
                        prompt_rows.clone(),
                        prompt_rows.clone(),
                        prompt_rows.clone(),
                    ],
                    100,
                    handle,
                );
                let _ = run(
                    &[&kids[1], &root, &kids[0], &kids[1]],
                    &[
                        first[1].clone(),
                        prompt_rows.clone(),
                        first[0].clone(),
                        first[1].clone(),
                    ],
                    200,
                    handle,
                );
            }
        }
    }

    #[test]
    fn a_candidate_pass_through_the_layer_handle_equals_the_closure_form() {
        // Candidate rows extend each other (RowParent::Row): the fused one-dispatch attention must
        // not be used for them, the two-dispatch ops (or the composed code) give the same result.
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let block = Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            let mut arena = KvArena::new(shape, 32, &device).unwrap();
            let (x_prompt, _) = inputs(6, 9, &device);
            let step = arena.begin(6).unwrap();
            let pos = rope.offset(0, 1).unwrap();
            let ctx = StepCtx {
                rope: &rope,
                positions: &pos,
                lora_scales: &[],
            };
            block
                .forward_layer(&x_prompt, &ctx, step.layer(0, CFG.attn_scale()))
                .unwrap();
            arena.commit(step).unwrap();
            let root = arena.to_beam_kv();
            let outputs: Vec<Vec<f32>> = [false, true]
                .into_iter()
                .map(|handle| {
                    // two candidates of 3 and 2 tokens
                    let step = RaggedStep::candidates(&root, &[3, 2]).unwrap();
                    let rows = step.rows();
                    let x = tensor(
                        &noise(rows * CFG.hidden, 55, 1.5),
                        &[rows, 1, CFG.hidden],
                        DType::F16,
                        &device,
                    )
                    .unwrap();
                    let pos = rope.positions(step.positions()).unwrap();
                    let ctx = StepCtx {
                        rope: &rope,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let y = if handle {
                        block.forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                    } else {
                        block.forward(&x, &ctx, |q, k, v| {
                            step.attend(0, q, k, v, CFG.attn_scale())
                        })
                    }
                    .unwrap();
                    to_f32(&y).unwrap()
                })
                .collect();
            assert_close(
                &format!("candidate pass on {}", crate::device::name(&device)),
                &outputs[1],
                &outputs[0],
            );
        }
    }

    #[test]
    fn adapters_add_the_scaled_low_rank_updates() {
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let reference = Reference::from_raw("l", &raw);
            let mut block =
                Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            // two adapters of rank 8 on q, v, o and down (adapter 1 also on gate)
            let mut adapters = Vec::new();
            let mut host: Vec<(String, usize, Vec<f64>, Vec<f64>, usize)> = Vec::new(); // name, adapter, A, B, rank
            for a in 0..2usize {
                let mut layer = LoraAdapterLayer::default();
                for (name, n_in, n_out, slot) in [
                    ("self_attn.q_proj", CFG.hidden, CFG.q_dim(), 0),
                    ("self_attn.v_proj", CFG.hidden, CFG.kv_dim(), 1),
                    ("self_attn.o_proj", CFG.q_dim(), CFG.hidden, 2),
                    ("mlp.down_proj", CFG.intermediate, CFG.hidden, 3),
                    ("mlp.gate_proj", CFG.hidden, CFG.intermediate, 4),
                ] {
                    if slot == 4 && a == 0 {
                        continue;
                    }
                    let seed = 500 + (a * 10 + slot) as u64;
                    let am = tensor(&noise(8 * n_in, seed, 0.2), &[8, n_in], DType::F16, &device)
                        .unwrap();
                    let bm = tensor(
                        &noise(n_out * 8, seed + 1, 0.2),
                        &[n_out, 8],
                        DType::F16,
                        &device,
                    )
                    .unwrap();
                    host.push((
                        name.to_string(),
                        a,
                        to_f32(&am).unwrap().iter().map(|&v| f64::from(v)).collect(),
                        to_f32(&bm).unwrap().iter().map(|&v| f64::from(v)).collect(),
                        8,
                    ));
                    let ov = LoraOverlay::from_raw(&am, &bm, DType::F16).unwrap();
                    match slot {
                        0 => layer.q = Some(ov),
                        1 => layer.v = Some(ov),
                        2 => layer.o = Some(ov),
                        3 => layer.down = Some(ov),
                        _ => layer.gate = Some(ov),
                    }
                }
                adapters.push(layer);
            }
            block.set_loras(BlockLoras::stack(&adapters.iter().collect::<Vec<_>>()).unwrap());
            let scales = [0.45f32, 0.3];
            let lora = |name: &str, inp: &[f64]| -> Option<Vec<f64>> {
                let mut total: Option<Vec<f64>> = None;
                for (n, a, am, bm, r) in &host {
                    if n != name {
                        continue;
                    }
                    let n_in = inp.len();
                    let n_out = bm.len() / r;
                    let low: Vec<f64> = (0..*r)
                        .map(|j| (0..n_in).map(|i| am[j * n_in + i] * inp[i]).sum())
                        .collect();
                    let out: Vec<f64> = (0..n_out)
                        .map(|o| {
                            f64::from(scales[*a])
                                * (0..*r).map(|j| bm[o * r + j] * low[j]).sum::<f64>()
                        })
                        .collect();
                    total = Some(match total {
                        Some(t) => t.iter().zip(out).map(|(a, b)| a + b).collect(),
                        None => out,
                    });
                }
                total
            };
            let rope_pos = rope.offset(0, 1).unwrap();
            let (x, rows) = inputs(4, 3, &device);
            let shape = KvShape {
                layers: 1,
                n_kv: CFG.n_kv_heads,
                head_dim: CFG.head_dim,
                dtype: DType::F16,
            };
            for active in [&scales[..], &[0.0, 0.0][..]] {
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &rope_pos,
                    lora_scales: active,
                };
                let want = if active[0] == 0.0 {
                    flatten(&reference.forward(&rows, 0, false, &no_lora))
                } else {
                    flatten(&reference.forward(&rows, 0, false, &lora))
                };
                let y = block
                    .forward(&x, &ctx, |q, k, v| {
                        sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                    })
                    .unwrap();
                assert_close(&format!("scales {active:?}"), &to_f32(&y).unwrap(), &want);
                // the adapters on q and v reach the fused q / k norm + rope + cache write
                let mut arena = KvArena::new(shape, 8, &device).unwrap();
                let step = arena.begin(4).unwrap();
                let y = block
                    .forward_layer(&x, &ctx, step.layer(0, CFG.attn_scale()))
                    .unwrap();
                assert_close(
                    &format!("scales {active:?} through the layer handle"),
                    &to_f32(&y).unwrap(),
                    &want,
                );
            }
            // moving the block keeps the adapters
            let moved = block.to_device(&device).unwrap();
            let ctx = StepCtx {
                rope: &rope,
                positions: &rope_pos,
                lora_scales: &scales,
            };
            let a = block
                .forward(&x, &ctx, |q, k, v| {
                    sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                })
                .unwrap();
            let b = moved
                .forward(&x, &ctx, |q, k, v| {
                    sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                })
                .unwrap();
            assert_eq!(to_f32(&a).unwrap(), to_f32(&b).unwrap());
        }
    }

    #[test]
    fn wrong_shapes_are_rejected_at_load() {
        let device = Device::Cpu;
        let mut raw = layer_raw("l", false, &device);
        let wrong = BlockConfig { hidden: 64, ..CFG };
        let err = Qwen3Block::load(&mut raw, "l", wrong, Some(QuantSpec::new(4, 64)))
            .unwrap_err()
            .to_string();
        assert!(err.contains("qkv projection"), "{err}");
        let mut raw = layer_raw("l", false, &device);
        raw.remove("l.post_attention_layernorm.weight");
        assert!(Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).is_err());
    }

    /// A configuration that is degenerate or whose widths overflow is an error before any tensor
    /// is taken; one that is consistent but that no weight backs is an error before anything is
    /// built from it (the fused q/k norm used to be broadcast to `n_heads` rows first, which with
    /// `n_heads = 2^40` is a request of terabytes).
    #[test]
    fn a_hostile_config_is_an_error_and_not_an_overflow_or_an_allocation() {
        let with = |f: &dyn Fn(&mut BlockConfig)| {
            let mut c = CFG;
            f(&mut c);
            c
        };
        let degenerate = [
            with(&|c| c.hidden = 0),
            with(&|c| c.n_heads = 0),
            with(&|c| c.n_kv_heads = 0),
            with(&|c| c.head_dim = 0),
            with(&|c| c.intermediate = 0),
            with(&|c| c.n_kv_heads = 3),
            with(&|c| c.n_heads = usize::MAX),
            with(&|c| c.head_dim = usize::MAX),
            with(&|c| c.intermediate = usize::MAX),
            with(&|c| c.intermediate = usize::MAX / 2 + 1),
            with(&|c| {
                c.n_heads = usize::MAX / 2 + 1;
                c.n_kv_heads = 1;
            }),
            with(&|c| {
                c.n_heads = usize::MAX - 1;
                c.n_kv_heads = usize::MAX - 1;
                c.head_dim = 2;
            }),
        ];
        // consistent arithmetic that no weight backs
        let unbacked = [
            with(&|c| {
                c.n_heads = 1 << 40;
                c.n_kv_heads = 2;
            }),
            with(&|c| {
                c.n_heads = 4;
                c.n_kv_heads = 1 << 20;
            }),
            with(&|c| c.hidden = 1 << 40),
            with(&|c| c.intermediate = 1 << 40),
            with(&|c| c.head_dim = 1 << 20),
        ];
        for device in devices() {
            let quant = Some(QuantSpec::new(4, 64));
            for cfg in degenerate {
                let mut raw = layer_raw("l", false, &device);
                let before = raw.len();
                assert!(
                    Qwen3Block::load(&mut raw, "l", cfg, quant).is_err(),
                    "{cfg:?}"
                );
                assert_eq!(raw.len(), before, "{cfg:?} consumed tensors");
                // the widths of a degenerate config do not panic either
                let _ = (cfg.q_dim(), cfg.kv_dim());
            }
            for cfg in unbacked {
                let mut raw = layer_raw("l", false, &device);
                assert!(
                    Qwen3Block::load(&mut raw, "l", cfg, quant).is_err(),
                    "{cfg:?}"
                );
            }
            // and the real configuration still loads
            let mut raw = layer_raw("l", false, &device);
            assert!(Qwen3Block::load(&mut raw, "l", CFG, quant).is_ok());
        }
    }

    /// An input of no token or no row is returned as it is and `attend` is not called (every
    /// kernel of the layer would be a zero-length dispatch, which panics on Metal and poisons the
    /// device for the process); the layer still checks the shapes and still computes afterwards.
    #[test]
    fn an_input_of_no_token_or_no_row_is_returned_as_it_is() {
        for device in devices() {
            let mut raw = layer_raw("l", false, &device);
            let block = Qwen3Block::load(&mut raw, "l", CFG, Some(QuantSpec::new(4, 64))).unwrap();
            let rope = RopeTables::new(CFG.head_dim, THETA, 64, &device).unwrap();
            for dims in [
                [1usize, 0, CFG.hidden],
                [0, 1, CFG.hidden],
                [3, 0, CFG.hidden],
            ] {
                let pos = rope.offset(0, dims[0]).unwrap();
                let ctx = StepCtx {
                    rope: &rope,
                    positions: &pos,
                    lora_scales: &[],
                };
                let x = tensor(&[], &dims, DType::F16, &device).unwrap();
                let y = block
                    .forward(&x, &ctx, |_, _, _| panic!("attend must not be called"))
                    .unwrap();
                assert_eq!((y.dims(), y.dtype()), (&dims[..], DType::F16));
                // a width or a number of start positions that does not fit is still an error
                let narrow = tensor(&[], &[dims[0], dims[1], 7], DType::F16, &device).unwrap();
                assert!(
                    block
                        .forward(&narrow, &ctx, |q, _, _| Ok(q.clone()))
                        .is_err()
                );
                let lonely = rope.offset(0, dims[0] + 1).unwrap();
                let ctx = StepCtx {
                    positions: &lonely,
                    ..ctx
                };
                assert!(block.forward(&x, &ctx, |q, _, _| Ok(q.clone())).is_err());
            }
            // the device still computes
            let (x, _) = inputs(2, 5, &device);
            let pos = rope.offset(0, 1).unwrap();
            let ctx = StepCtx {
                rope: &rope,
                positions: &pos,
                lora_scales: &[],
            };
            let y = block
                .forward(&x, &ctx, |q, k, v| {
                    sdpa(q, k, v, CFG.attn_scale(), Mask::Causal)
                })
                .unwrap();
            assert_eq!(y.dims(), &[1, 2, CFG.hidden]);
        }
    }

    #[test]
    fn silu_mul_is_silu_of_gate_times_up() {
        for device in devices() {
            let g = tensor(&noise(64, 1, 4.0), &[2, 32], DType::F16, &device).unwrap();
            let u = tensor(&noise(64, 2, 2.0), &[2, 32], DType::F16, &device).unwrap();
            let want: Vec<f32> = to_f32(&g)
                .unwrap()
                .iter()
                .zip(to_f32(&u).unwrap())
                .map(|(&a, b)| (f64::from(a) / (1.0 + (-f64::from(a)).exp()) * f64::from(b)) as f32)
                .collect();
            let (max, _) = diff(&to_f32(&silu_mul(&g, &u).unwrap()).unwrap(), &want);
            assert!(max < 0.02, "{max}");
        }
    }

    /// `BF16` runs the two generic operations on every device (see the doc of `silu_mul`): the
    /// same bits as `silu` followed by `mul`.
    #[test]
    fn silu_mul_of_bf16_is_the_two_generic_operations() {
        for device in devices() {
            let g = tensor(&noise(96, 3, 4.0), &[3, 32], DType::BF16, &device).unwrap();
            let u = tensor(&noise(96, 4, 2.0), &[3, 32], DType::BF16, &device).unwrap();
            let want = g.silu().unwrap().mul(&u).unwrap();
            assert_eq!(
                to_f32(&silu_mul(&g, &u).unwrap()).unwrap(),
                to_f32(&want).unwrap()
            );
        }
    }
}
