//! One Qwen3 decoder layer of the rewrite engine (ownership: WS-R): [`RewriteLayer`].
//!
//! The arithmetic is the kit's `Qwen3Block` (fused QKV and gate/up projections, one fused q/k norm
//! and rotation, `SwiGLU`; the same kit functions at every step, so their fused kernels apply here
//! too). It differs in how the rewrite `LoRA` is applied, which is the point of this file.
//!
//! # Why not the kit's adapter stack
//!
//! `out += (x A^T) B^T` with a rank of 16 is two tiny products, and candle's Metal `matmul` runs
//! the first one badly. `x @ A^T` (`[1, 2048] x [2048, 16]`) is the `gemv_t` kernel on ONE thread
//! group of 64 threads that walks all of `K`: 26 us for `K` = 2048 and 68 us for 6144 in a Metal
//! System Trace of the decode step, against 4 us for the second product and 2 us for the add;
//! four of them per layer were half of the 284 us a layer cost. A prefill is no better (76 us
//! and 218 us for 118 rows: the tiled kernel keeps 4 thread groups busy over the same long `K`).
//! [`Adapter`] therefore projects to the rank
//!
//! * for one row as a matrix-vector product with the *rows* of `A` (`A @ x`, the vectorized `gemv`
//!   that spreads `K` over 256 threads): the chain "projection, second product, scale, add" of a
//!   `LoRA` measured 44 us with the plain product against 8.5 us (`K` = 2048; 40 against 9 us for
//!   6144);
//! * for a prefill as a batched split-`K` product (8 splits of `K`, summed): 90 us against 49 us
//!   for 118 rows at `K` = 2048, 207 against 116 us at 6144.
//!
//! `q` and `v` also share their input, so their adapters are one: the ranks are stacked (`A` is
//! `[32, in]`) and `B` is `[32, q + k + v]` with zeros where `k` is, so one projection, one
//! product and ONE add on the fused QKV output replace six kernels, and the fused q/k norm and
//! rotation still apply because the delta is added before the split. A decode step of the whole
//! decoder went from 7.1 to 3.7 ms (p10, quiet machine) and from 29 to 25 kernels per layer.
//!
//! The scale of the adapter is folded into `B` by the loader (`lm.rs`), so there is none here.

use chime_candle::{
    attn::{LayerAttend, RawQkv},
    block::{BlockConfig, StepCtx, silu_mul},
    device::{DType, Device, Error, Result, Tensor},
    loader::{RawTensors, take},
    lora::LoraOverlay,
    norm::{add_rms_norm, rms_norm, rms_norm_heads},
    profile,
    quant::{Linear, QuantSpec},
    rope::rope_rows,
};

/// Splits of the contraction axis of a prefill's projection to the rank (see [`Adapter`]), for
/// inputs at least [`MIN_SPLIT_K`] wide.
const SPLITS: usize = 8;
const MIN_SPLIT_K: usize = 1024;

/// One or more stacked low-rank adapters on the same input: `x -> (x A^T) B^T`.
#[derive(Debug)]
pub(super) struct Adapter {
    /// `A`, `[rank, in]`: the rows of the projection to the rank (decode).
    a: Tensor,
    /// `A^T`, `[in, rank]` (inputs that do not split).
    a_t: Tensor,
    /// `A^T` as `[splits, in / splits, rank]` (a view of `a_t`): the batched split-`K` product.
    a_split: Tensor,
    splits: usize,
    /// `B^T`, `[rank, out]`.
    b: Tensor,
    rank: usize,
    out: usize,
}

impl Adapter {
    /// The adapter `x -> sum_i (x A_i^T) B_i^T` over `parts = [(overlay, first output column)]`,
    /// `out` columns wide: the ranks stack and each `B_i` sits at its columns, zeros elsewhere.
    pub(super) fn new(
        parts: &[(&LoraOverlay, usize)],
        out: usize,
        device: &Device,
    ) -> Result<Self> {
        let Some((first, _)) = parts.first() else {
            return Err(Error::Msg("lora: an adapter needs a projection".into()));
        };
        let (n_in, dtype) = (first.in_features(), first.a_t.dtype());
        let mut a_ts = Vec::with_capacity(parts.len());
        let mut b_rows = Vec::with_capacity(parts.len());
        for (overlay, col) in parts {
            let width = overlay.out_features();
            if overlay.in_features() != n_in || col + width > out || overlay.rank() == 0 {
                return Err(Error::Msg(format!(
                    "lora: an adapter of {} -> {width} (rank {}) does not fit {n_in} -> {out} at \
                     column {col}",
                    overlay.in_features(),
                    overlay.rank()
                )));
            }
            let rank = overlay.rank();
            let mut pieces = Vec::with_capacity(3);
            if *col > 0 {
                pieces.push(Tensor::zeros((rank, *col), dtype, overlay.b_t.device())?);
            }
            pieces.push(overlay.b_t.clone());
            if col + width < out {
                pieces.push(Tensor::zeros(
                    (rank, out - col - width),
                    dtype,
                    overlay.b_t.device(),
                )?);
            }
            b_rows.push(Tensor::cat(&pieces.iter().collect::<Vec<_>>(), 1)?);
            a_ts.push(&overlay.a_t);
        }
        let a_t = Tensor::cat(&a_ts, 1)?.contiguous()?;
        let b = Tensor::cat(&b_rows.iter().collect::<Vec<_>>(), 0)?.contiguous()?;
        let rank = a_t.dim(1)?;
        let splits = if n_in >= MIN_SPLIT_K && n_in.is_multiple_of(SPLITS) {
            SPLITS
        } else {
            1
        };
        let adapter = Self {
            a: a_t.t()?.contiguous()?,
            a_split: a_t.reshape((splits, n_in / splits, rank))?,
            a_t,
            splits,
            b,
            rank,
            out,
        };
        adapter.to_device(device)
    }

    fn to_device(&self, device: &Device) -> Result<Self> {
        let a_t = self.a_t.to_device(device)?;
        Ok(Self {
            a: self.a.to_device(device)?,
            a_split: a_t.reshape((self.splits, a_t.dim(0)? / self.splits, self.rank))?,
            a_t,
            splits: self.splits,
            b: self.b.to_device(device)?,
            rank: self.rank,
            out: self.out,
        })
    }

    /// `x A^T`, `[rows, rank]`, for `x` `[1, rows, in]`.
    fn project(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq, n_in) = x.dims3()?;
        let rows = batch * seq;
        if rows == 1 {
            // `A @ x`: matrix-vector with the rows of `A`.
            self.a
                .matmul(&x.reshape((n_in, 1))?)?
                .reshape((1, self.rank))
        } else if self.splits > 1 {
            // `[splits, rows, in / splits] @ [splits, in / splits, rank]`, summed over the splits.
            x.reshape((rows, self.splits, n_in / self.splits))?
                .transpose(0, 1)?
                .contiguous()?
                .matmul(&self.a_split)?
                .sum(0)
        } else {
            x.reshape((rows, n_in))?.matmul(&self.a_t)
        }
    }

    /// `(x A^T) B^T`, `[1, rows, out]`, for `x` `[1, rows, in]`.
    pub(super) fn delta(&self, x: &Tensor) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;
        self.project(x)?
            .matmul(&self.b)?
            .reshape((batch, seq, self.out))
    }
}

/// The adapters of a layer: `q` and `v` merged on the fused QKV output, `o`, `down`.
#[derive(Debug, Default)]
pub(super) struct LayerLora {
    qkv: Option<Adapter>,
    o: Option<Adapter>,
    down: Option<Adapter>,
}

/// One Qwen3 decoder layer with an optional rewrite adapter (see the module docs).
#[derive(Debug)]
pub(super) struct RewriteLayer {
    cfg: BlockConfig,
    input_norm: Tensor,
    /// Fused `[q | k | v]` projection, `hidden -> q_dim + 2 * kv_dim`.
    qkv: Linear,
    /// `[1; head_dim]` and the per-head weights of q then k, `[n_heads + n_kv_heads, 1,
    /// head_dim]`: the q and k norms run as one unweighted norm over all their heads followed by
    /// one broadcast product, then one rotation covers both (the kit block's fused path).
    qk_norm: Option<(Tensor, Tensor)>,
    /// The `[head_dim]` weights of the q and k norms themselves (the layers that have both): what
    /// the one-dispatch attention of a decode step takes instead of the fused form above.
    norms: Option<(Tensor, Tensor)>,
    o_proj: Linear,
    post_norm: Tensor,
    /// Fused `[gate | up]` projection, `hidden -> 2 * intermediate`.
    gate_up: Linear,
    down: Linear,
    lora: LayerLora,
}

impl RewriteLayer {
    /// Loads layer `prefix` (`model.layers.3`) out of `raw`, converting the norm weights to
    /// `dtype` (the activation dtype). The adapters come with [`Self::load_lora`] and
    /// [`Self::set_lora`] (those of the layers are independent, the loader prepares them on
    /// several threads).
    ///
    /// # Errors
    ///
    /// Fails when a tensor is missing or when shapes disagree with `cfg`.
    pub(super) fn load(
        raw: &mut RawTensors,
        prefix: &str,
        cfg: BlockConfig,
        quant: Option<QuantSpec>,
        dtype: DType,
    ) -> Result<Self> {
        let name = |s: &str| format!("{prefix}.{s}");
        let norm = |raw: &mut RawTensors, key: &str| take(raw, key)?.to_dtype(dtype);
        let input_norm = norm(raw, &name("input_layernorm.weight"))?;
        // the fused projections come ready from a load that fused them
        // (`Qwen3Block::fusion_options`)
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
        let optional = |raw: &mut RawTensors, key: &str| {
            raw.remove(key).map(|w| w.to_dtype(dtype)).transpose()
        };
        let query_norm = optional(raw, &name("self_attn.q_norm.weight"))?;
        let key_norm = optional(raw, &name("self_attn.k_norm.weight"))?;
        let o_proj = Linear::load(raw, &name("self_attn.o_proj"), quant)?;
        let post_norm = norm(raw, &name("post_attention_layernorm.weight"))?;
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
        let qk_norm = match (&query_norm, &key_norm) {
            (Some(q_w), Some(k_w)) => Some(fuse_qk_norm(&cfg, q_w, k_w)?),
            _ => None,
        };
        // (a layer with one of the two norms applies none, here and in the decode attention)
        let norms = query_norm.clone().zip(key_norm.clone());
        let layer = Self {
            cfg,
            input_norm,
            qkv,
            qk_norm,
            norms,
            o_proj,
            post_norm,
            gate_up,
            down,
            lora: LayerLora::default(),
        };
        layer.check_shapes(prefix, query_norm.as_ref().zip(key_norm.as_ref()))?;
        Ok(layer)
    }

    /// Mounts the adapters of the layer.
    pub(super) fn set_lora(&mut self, lora: LayerLora) {
        self.lora = lora;
    }

    /// The adapters found for layer `prefix` in `raw` (`q_proj`, `v_proj`, `o_proj`, `down_proj`;
    /// kit `LoraOverlay` key spellings), prepared for `device`.
    ///
    /// # Errors
    ///
    /// Fails when an adapter does not fit its projection.
    pub(super) fn load_lora(
        raw: &mut RawTensors,
        prefix: &str,
        cfg: &BlockConfig,
        dtype: DType,
        device: &Device,
    ) -> Result<LayerLora> {
        let take = profile::span("lora.take");
        let mut overlay =
            |projection: &str| LoraOverlay::take(raw, &format!("{prefix}.{projection}"), dtype);
        let q = overlay("self_attn.q_proj")?;
        let v = overlay("self_attn.v_proj")?;
        let o = overlay("self_attn.o_proj")?;
        let down = overlay("mlp.down_proj")?;
        drop(take);
        let _adapters = profile::span("lora.adapters");
        let qkv_width = cfg.q_dim() + 2 * cfg.kv_dim();
        let mut qv = Vec::with_capacity(2);
        if let Some(q) = &q {
            qv.push((q, 0));
        }
        if let Some(v) = &v {
            qv.push((v, cfg.q_dim() + cfg.kv_dim()));
        }
        let single = |o: &Option<LoraOverlay>| {
            o.as_ref()
                .map(|o| Adapter::new(&[(o, 0)], o.out_features(), device))
                .transpose()
        };
        Ok(LayerLora {
            qkv: if qv.is_empty() {
                None
            } else {
                Some(Adapter::new(&qv, qkv_width, device)?)
            },
            o: single(&o)?,
            down: single(&down)?,
        })
    }

    /// Verifies that the loaded tensors have the shapes `cfg` promises.
    fn check_shapes(&self, prefix: &str, norms: Option<(&Tensor, &Tensor)>) -> Result<()> {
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
        expect(
            "qkv projection",
            io(&self.qkv),
            (c.hidden, c.q_dim() + 2 * c.kv_dim()),
        )?;
        expect("o_proj", io(&self.o_proj), (c.q_dim(), c.hidden))?;
        expect(
            "gate/up projection",
            io(&self.gate_up),
            (c.hidden, 2 * c.intermediate),
        )?;
        expect("down_proj", io(&self.down), (c.intermediate, c.hidden))?;
        let norm_dims = norms.into_iter().flat_map(|(q, k)| [q, k]);
        for (what, t, n) in [
            ("input_layernorm", &self.input_norm, c.hidden),
            ("post_attention_layernorm", &self.post_norm, c.hidden),
        ]
        .into_iter()
        .chain(norm_dims.map(|t| ("q_norm / k_norm", t, c.head_dim)))
        {
            if t.dims() != [n] {
                return Err(Error::Msg(format!(
                    "`{prefix}`: {what} has shape {:?}, expected [{n}]",
                    t.shape()
                )));
            }
        }
        if c.n_kv_heads == 0 || !c.n_heads.is_multiple_of(c.n_kv_heads) {
            return Err(Error::Msg(format!(
                "`{prefix}`: {} query heads is not a multiple of {} key/value heads",
                c.n_heads, c.n_kv_heads
            )));
        }
        Ok(())
    }

    /// Runs the layer on `x[1, seq, hidden]`; `attend(q, k, v)` appends the new keys and values to
    /// the cache and returns the attention output `[1, n_heads, seq, head_dim]` (the contract of
    /// `Qwen3Block::forward`).
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch, or with the error of `attend`.
    pub(super) fn forward<A>(&self, x: &Tensor, ctx: &StepCtx<'_>, attend: A) -> Result<Tensor>
    where
        A: FnOnce(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
    {
        self.forward_layer(x, ctx, attend)
    }

    /// [`Self::forward`] for any [`LayerAttend`]: a closure, or the layer handle of the KV owner
    /// (`CachedStep::layer`), which takes the decode step of one token in ONE dispatch (the q / k
    /// norm, the rotation, the cache write and the attention: the kit's `attend_decode`, whose
    /// predicate says which steps take it) where the closure form runs the seven dispatches of
    /// the composed attention. A step that the owner does not take (a prefill, another device, the
    /// switch `CHIME_CANDLE_FUSED_DECODE_ATTN=0`) runs the composed code and the owner's
    /// `attend`: the same as the closure form.
    ///
    /// # Errors
    ///
    /// As [`Self::forward`].
    pub(super) fn forward_layer<A: LayerAttend>(
        &self,
        x: &Tensor,
        ctx: &StepCtx<'_>,
        attend: A,
    ) -> Result<Tensor> {
        let (batch, seq, _) = x.dims3()?;
        let c = &self.cfg;
        let normed = rms_norm(x, &self.input_norm, c.rms_eps)?;

        // Fused QKV (+ the q/v adapter), split into per-head views [b, t, heads, d].
        let mut qkv = self.qkv.forward(&normed)?;
        if let Some(adapter) = &self.lora.qkv {
            qkv = qkv.add(&adapter.delta(&normed)?)?;
        }
        let all = qkv.reshape((batch, seq, c.n_heads + 2 * c.n_kv_heads, c.head_dim))?;
        let attn = if let Some(attn) = self.decode_attention(&attend, &all, ctx, (batch, seq))? {
            attn
        } else {
            let qk = all
                .narrow(2, 0, c.n_heads + c.n_kv_heads)?
                .transpose(1, 2)?
                .contiguous()?;
            let qk = match &self.qk_norm {
                Some((ones, weight)) => {
                    rms_norm_heads(&qk, ones, c.rms_eps)?.broadcast_mul(weight)?
                }
                None => qk,
            };
            let qk = rope_rows(&qk, ctx.positions, ctx.rope)?;
            let v = all
                .narrow(2, c.n_heads + c.n_kv_heads, c.n_kv_heads)?
                .transpose(1, 2)?;
            attend.attend(
                &qk.narrow(1, 0, c.n_heads)?,
                &qk.narrow(1, c.n_heads, c.n_kv_heads)?,
                &v,
            )?
        };

        let flat = attn
            .transpose(1, 2)?
            .contiguous()?
            .reshape((batch, seq, c.q_dim()))?;
        let mut o = self.o_proj.forward(&flat)?;
        if let Some(adapter) = &self.lora.o {
            o = o.add(&adapter.delta(&flat)?)?;
        }
        let (resid, post) = add_rms_norm(x, &o, &self.post_norm, c.rms_eps)?;
        let gu = self.gate_up.forward(&post)?;
        let act = silu_mul(
            &gu.narrow(2, 0, c.intermediate)?,
            &gu.narrow(2, c.intermediate, c.intermediate)?,
        )?;
        let mut down = self.down.forward(&act)?;
        if let Some(adapter) = &self.lora.down {
            down = down.add(&adapter.delta(&act)?)?;
        }
        resid.add(&down)
    }

    /// The whole attention of the decode step of one token in one dispatch, when the KV owner takes
    /// the step (`LayerAttend::attend_decode`): from the projections `all` `[1, 1, n_heads + 2 *
    /// n_kv_heads, head_dim]` (the adapter's delta already added), before the q / k norms and the
    /// rotation. `None` when it does not (the caller runs the composed code).
    fn decode_attention<A: LayerAttend>(
        &self,
        attend: &A,
        all: &Tensor,
        ctx: &StepCtx<'_>,
        (batch, seq): (usize, usize),
    ) -> Result<Option<Tensor>> {
        if batch != 1 || seq != 1 || !attend.fuses() {
            return Ok(None);
        }
        let c = &self.cfg;
        let (q_norm, k_norm) = match &self.norms {
            Some((q, k)) => (Some(q), Some(k)),
            None => (None, None),
        };
        attend.attend_decode(&RawQkv {
            q: &all.narrow(2, 0, c.n_heads)?,
            k: &all.narrow(2, c.n_heads, c.n_kv_heads)?,
            v: &all.narrow(2, c.n_heads + c.n_kv_heads, c.n_kv_heads)?,
            q_norm,
            k_norm,
            eps: c.rms_eps,
            rope: ctx.rope,
            positions: ctx.positions,
        })
    }
}

/// The ones vector and the `[n_heads + n_kv_heads, 1, head_dim]` weight of the fused q/k norm.
fn fuse_qk_norm(cfg: &BlockConfig, q_norm: &Tensor, k_norm: &Tensor) -> Result<(Tensor, Tensor)> {
    let d = cfg.head_dim;
    if q_norm.dims() != [d] || k_norm.dims() != [d] {
        return Err(Error::Msg(format!(
            "q_norm {:?} and k_norm {:?} must be [{d}]",
            q_norm.shape(),
            k_norm.shape()
        )));
    }
    let k_norm = k_norm.to_dtype(q_norm.dtype())?;
    let rows = |w: &Tensor, n: usize| w.reshape((1, 1, d))?.broadcast_as((n, 1, d))?.contiguous();
    let weight = Tensor::cat(
        &[rows(q_norm, cfg.n_heads)?, rows(&k_norm, cfg.n_kv_heads)?],
        0,
    )?;
    Ok((Tensor::ones(d, q_norm.dtype(), q_norm.device())?, weight))
}
