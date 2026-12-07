//! Generic native Apple Metal 3.1 Qwen3 engines (`clade:RFC-67`):
//! - [`MetalBidirQwen3`]: Unmasked bidirectional Qwen3 encoder backbone (`BidirEditTagger` 6L,
//!   `Tier-2 BidirListwiseJudge` 4L/6L/8L) with zero new attention kernels (`max_seq_stride = 0`).
//! - [`MetalCausalQwen3`]: Causal Qwen3 decoder (`Qwen3-1.7B/4B-Instruct` + Rank-16 `rewrite_lora`
//!   + `k=8` PLD speculative verification + `CausalTier2`), with O(1) linear KV prefix caching,
//!     chunked prefill, 2-stage GPU `argmax`, and idle `trim_memory()`.

use std::path::Path;

use half::f16;

use crate::{
    buffer::{BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    loader::{LoadedQwen3Weights, MetalModelConfig, QuantLinear, load_qwen3_weights},
    lora::{MetalLoraAdapter, MetalLoraPair, load_lora_adapter},
};

/// Chunk size for long causal prefills so the private `ScratchArena` stays compact (`~16 MiB`).
const PREFILL_CHUNK: usize = 64;
/// Number of threadgroups per row in Stage 1 of the two-stage GPU `argmax`.
const ARGMAX_BLOCKS: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct EmbedParams {
    m: u32,
    hidden: u32,
    g: u32,
    vocab_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NormParams {
    m: u32,
    d: u32,
    eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QuantParams {
    m: u32,
    n: u32,
    k: u32,
    g: u32,
    add_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct QkRopeParams {
    m: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    eps: f32,
    rope_theta: f32,
    has_qk_norm: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PagedAttnParams {
    m: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    max_seq_stride: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SwiGluParams {
    m: u32,
    inter: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LoraDownParams {
    m: u32,
    r: u32,
    k: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct LoraUpAddParams {
    m: u32,
    n: u32,
    r: u32,
    out_row_stride: u32,
    col_offset: u32,
    col_stride: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ArgmaxParams {
    m: u32,
    n: u32,
    num_blocks: u32,
}

#[derive(Debug)]
struct Qwen3Pipelines {
    embed_q4: Option<ComputePipeline>,
    embed_q8: Option<ComputePipeline>,
    rms_norm: ComputePipeline,
    qmv_4b: ComputePipeline,
    qmv_narrow_4b: ComputePipeline,
    qmv_gate_up_swiglu_4b: ComputePipeline,
    qmv_8b: Option<ComputePipeline>,
    /// Lazy-compiled zero-spill QMM for `M = 2..=8` (`index = M - 2`).
    qmm_4b: [Option<ComputePipeline>; 7],
    qmm_gate_up_4b: [Option<ComputePipeline>; 7],
    qmm_8b: [Option<ComputePipeline>; 7],
    /// Hardware `simdgroup_half8x8` tiled 4-bit QMM for `M >= 8`.
    qmm_tiled_4b: Option<ComputePipeline>,
    qk_rope_scatter: ComputePipeline,
    paged_attn: ComputePipeline,
    swiglu_interleaved: Option<ComputePipeline>,
    lora_down: Option<ComputePipeline>,
    lora_up_add: Option<ComputePipeline>,
    argmax_stage1: Option<ComputePipeline>,
    argmax_stage2: Option<ComputePipeline>,
}

impl Qwen3Pipelines {
    fn load(ctx: &MetalContext) -> Result<Self> {
        Ok(Self {
            embed_q4: None,
            embed_q8: None,
            rms_norm: ctx.pipeline("rms_norm_f16")?,
            qmv_4b: ctx.pipeline("qmv_affine_4b")?,
            qmv_narrow_4b: ctx.pipeline("qmv_narrow_4b")?,
            qmv_gate_up_swiglu_4b: ctx.pipeline("qmv_gate_up_swiglu_4b")?,
            qmv_8b: None,
            qmm_4b: std::array::from_fn(|_| None),
            qmm_gate_up_4b: std::array::from_fn(|_| None),
            qmm_8b: std::array::from_fn(|_| None),
            qmm_tiled_4b: None,
            qk_rope_scatter: ctx.pipeline("qk_norm_rope_scatter_kv")?,
            paged_attn: ctx.pipeline("paged_gqa_attn")?,
            swiglu_interleaved: None,
            lora_down: None,
            lora_up_add: None,
            argmax_stage1: None,
            argmax_stage2: None,
        })
    }

    fn ensure_embed(&mut self, ctx: &MetalContext, bits: u32) -> Result<&ComputePipeline> {
        match bits {
            4 => {
                if self.embed_q4.is_none() {
                    self.embed_q4 = Some(ctx.pipeline("embed_lookup_q4")?);
                }
                self.embed_q4.as_ref().ok_or_else(|| MetalError::Pipeline {
                    name: "embed_lookup_q4".to_owned(),
                    reason: "missing".to_owned(),
                })
            }
            8 => {
                if self.embed_q8.is_none() {
                    self.embed_q8 = Some(ctx.pipeline("embed_lookup_q8")?);
                }
                self.embed_q8.as_ref().ok_or_else(|| MetalError::Pipeline {
                    name: "embed_lookup_q8".to_owned(),
                    reason: "missing".to_owned(),
                })
            }
            other => Err(MetalError::InvalidArgs {
                kernel: "embed_lookup",
                reason: format!("unsupported embed bits {other}"),
            }),
        }
    }

    fn ensure_qmv_8b(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.qmv_8b.is_none() {
            self.qmv_8b = Some(ctx.pipeline("qmv_affine_8b")?);
        }
        Ok(())
    }

    fn ensure_qmm(&mut self, ctx: &MetalContext, bits: u32, rows: usize) -> Result<()> {
        if rows < 2 {
            if bits == 8 {
                self.ensure_qmv_8b(ctx)?;
            }
            return Ok(());
        }
        let (slot, m_val) = if rows <= 8 { (rows - 2, rows) } else { (6, 8) };
        match bits {
            4 => {
                if rows >= 8 {
                    if self.qmm_tiled_4b.is_none() {
                        self.qmm_tiled_4b = Some(ctx.pipeline("qmm_tiled_4b")?);
                    }
                    if self.swiglu_interleaved.is_none() {
                        self.swiglu_interleaved = Some(ctx.pipeline("swiglu_interleaved_f16")?);
                    }
                }
                if self.qmm_4b[slot].is_none() {
                    self.qmm_4b[slot] = Some(ctx.pipeline(&format!("qmm_m{m_val}_4b"))?);
                }
                if self.qmm_gate_up_4b[slot].is_none() {
                    self.qmm_gate_up_4b[slot] =
                        Some(ctx.pipeline(&format!("qmm_gate_up_m{m_val}_4b"))?);
                }
            }
            8 => {
                if self.qmm_8b[slot].is_none() {
                    self.qmm_8b[slot] = Some(ctx.pipeline(&format!("qmm_m{m_val}_8b"))?);
                }
            }
            other => {
                return Err(MetalError::InvalidArgs {
                    kernel: "qmm",
                    reason: format!("unsupported quant bits {other}"),
                });
            }
        }
        Ok(())
    }

    fn ensure_lora(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.swiglu_interleaved.is_none() {
            self.swiglu_interleaved = Some(ctx.pipeline("swiglu_interleaved_f16")?);
        }
        if self.lora_down.is_none() {
            self.lora_down = Some(ctx.pipeline("lora_down_f16")?);
        }
        if self.lora_up_add.is_none() {
            self.lora_up_add = Some(ctx.pipeline("lora_up_add_f16")?);
        }
        Ok(())
    }

    fn ensure_argmax(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.argmax_stage1.is_none() {
            self.argmax_stage1 = Some(ctx.pipeline("argmax_f16_stage1")?);
        }
        if self.argmax_stage2.is_none() {
            self.argmax_stage2 = Some(ctx.pipeline("argmax_f16_stage2")?);
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_matmul(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        wa: &MetalBuffer,
        proj: &QuantLinear,
        y: BufferView<'_>,
        m: usize,
        add_residual: bool,
        fused_gate_up: bool,
    ) -> Result<()> {
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let qp = QuantParams {
            m: m_u32,
            n: proj.out_dim,
            k: proj.in_dim,
            g: proj.group_size,
            add_residual: u32::from(add_residual),
        };
        let n_usize = proj.out_dim as usize;
        if m == 1 {
            let (pipe, nr) = if fused_gate_up {
                (&self.qmv_gate_up_swiglu_4b, 4usize)
            } else if proj.bits == 8 {
                let p = self.qmv_8b.as_ref().ok_or_else(|| MetalError::Pipeline {
                    name: "qmv_affine_8b".to_owned(),
                    reason: "not loaded".to_owned(),
                })?;
                (p, 4usize)
            } else if n_usize <= 1024 {
                (&self.qmv_narrow_4b, 2usize)
            } else {
                (&self.qmv_4b, 4usize)
            };
            let sgs = n_usize.div_ceil(nr);
            batch.set_pipeline(pipe)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, proj.w_q.view(wa)?)?;
            batch.set_buffer(2, proj.scales.view(wa)?)?;
            batch.set_buffer(3, proj.biases.view(wa)?)?;
            batch.set_buffer(4, y)?;
            batch.set_bytes(5, &qp)?;
            batch.dispatch_threads((32, sgs, 1), (32, 4.min(sgs.max(1)), 1))?;
            return Ok(());
        }

        if proj.bits == 4
            && !fused_gate_up
            && m >= 8
            && proj.in_dim.is_multiple_of(64)
            && let Some(ref tiled) = self.qmm_tiled_4b
        {
            batch.set_pipeline(tiled)?;
            batch.set_buffer(0, x)?;
            batch.set_buffer(1, proj.w_q.view(wa)?)?;
            batch.set_buffer(2, proj.scales.view(wa)?)?;
            batch.set_buffer(3, proj.biases.view(wa)?)?;
            batch.set_buffer(4, y)?;
            batch.set_bytes(5, &qp)?;
            batch.dispatch_threadgroups((n_usize.div_ceil(32), m.div_ceil(32), 1), (128, 1, 1))?;
            return Ok(());
        }

        let (slot, m_tile_size) = if m <= 8 { (m - 2, m) } else { (6, 8) };
        let pipe = if fused_gate_up {
            self.qmm_gate_up_4b[slot].as_ref()
        } else if proj.bits == 8 {
            self.qmm_8b[slot].as_ref()
        } else {
            self.qmm_4b[slot].as_ref()
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: format!("qmm_m{m_tile_size}_{}b", proj.bits),
            reason: "not loaded".to_owned(),
        })?;
        let sgs = n_usize.div_ceil(2);
        let m_tiles = m.div_ceil(m_tile_size);
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, proj.w_q.view(wa)?)?;
        batch.set_buffer(2, proj.scales.view(wa)?)?;
        batch.set_buffer(3, proj.biases.view(wa)?)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &qp)?;
        batch.dispatch_threads((32, sgs, m_tiles), (32, 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_pair(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        lora_arena: &MetalBuffer,
        pair: MetalLoraPair,
        low_buf: BufferView<'_>,
        y: BufferView<'_>,
        m: usize,
        scale: f32,
        out_row_stride: u32,
        col_offset: u32,
        col_stride: u32,
    ) -> Result<()> {
        let down_pipe = self
            .lora_down
            .as_ref()
            .ok_or_else(|| MetalError::Pipeline {
                name: "lora_down_f16".to_owned(),
                reason: "not loaded".to_owned(),
            })?;
        let up_pipe = self
            .lora_up_add
            .as_ref()
            .ok_or_else(|| MetalError::Pipeline {
                name: "lora_up_add_f16".to_owned(),
                reason: "not loaded".to_owned(),
            })?;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let dp = LoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale,
        };
        batch.set_pipeline(down_pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, pair.a_mat.view(lora_arena)?)?;
        batch.set_buffer(2, low_buf)?;
        batch.set_bytes(3, &dp)?;
        batch.dispatch_threadgroups((pair.rank as usize, m, 1), (32, 1, 1))?;

        let up = LoraUpAddParams {
            m: m_u32,
            n: pair.out_dim,
            r: pair.rank,
            out_row_stride,
            col_offset,
            col_stride,
        };
        batch.set_pipeline(up_pipe)?;
        batch.set_buffer(0, low_buf)?;
        batch.set_buffer(1, pair.b_mat.view(lora_arena)?)?;
        batch.set_buffer(2, y)?;
        batch.set_bytes(3, &up)?;
        let n_usize = pair.out_dim as usize;
        batch.dispatch_threads((n_usize, m, 1), (64.min(n_usize.max(1)), 1, 1))?;
        Ok(())
    }
}

/// Computes the byte budget for a `ScratchArena` supporting `max_rows` Transformer rows plus
/// optional `logits` / `LoRA` scratch.
const fn compute_scratch_bytes(
    cfg: &MetalModelConfig,
    max_rows: usize,
    max_logits_rows: usize,
    max_lora_rank: usize,
) -> usize {
    let head_dim = cfg.effective_head_dim();
    let q_dim = cfg.num_attention_heads * head_dim;
    let kv_dim = cfg.num_key_value_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let base =
        max_rows * (cfg.hidden_size * 2 + qkv_dim + q_dim * 2 + cfg.intermediate_size * 3) * 2;
    let lora = max_rows * max_lora_rank * 4 + 4096;
    let logits = max_logits_rows * cfg.vocab_size * 2 + max_logits_rows * ARGMAX_BLOCKS * 8;
    let total = base + lora + logits + 2 * 1024 * 1024;
    if total < 16 * 1024 * 1024 {
        16 * 1024 * 1024
    } else {
        total
    }
}

/// Native Metal 3.1 unmasked **Bidirectional Qwen3** backbone (`BidirEditTagger` 6L and
/// `BidirListwiseJudge` 4L/6L/8L).
///
/// Reuses `paged_gqa_attn` with `max_seq_stride = 0` and `seq_lens[m] = seq_len` so all tokens
/// attend globally across `[0..seq_len)` in ONE single `CommandBatch` with zero new kernels.
#[derive(Debug)]
pub struct MetalBidirQwen3 {
    ctx: MetalContext,
    pipes: Qwen3Pipelines,
    weights: LoadedQwen3Weights,
    max_seq_len: usize,
    kv_layer_bytes: usize,
    scratch_bytes: usize,
    arena: Option<ScratchArena>,
    kv_pool: Option<MetalBuffer>,
    token_ids_buf: MetalBuffer,
    rope_offsets_buf: MetalBuffer,
    write_slots_buf: MetalBuffer,
    slot_tables_buf: MetalBuffer,
    seq_lens_buf: MetalBuffer,
    hidden_out_buf: MetalBuffer,
}

impl MetalBidirQwen3 {
    /// Loads a quantized bidirectional Qwen3 model from `model_dir` (and optional explicit
    /// safetensors file such as `judge_fp16.safetensors`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if GPU initialization, weight loading, or buffer allocation fails.
    pub fn load(
        model_dir: &Path,
        explicit_st_file: Option<&Path>,
        max_seq_len: usize,
    ) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let mut pipes = Qwen3Pipelines::load(&ctx)?;
        let weights = load_qwen3_weights(&ctx, model_dir, explicit_st_file)?;
        let cfg = &weights.config;
        let head_dim = cfg.effective_head_dim();
        let max_seq = max_seq_len.max(16);

        let _ = pipes.ensure_embed(&ctx, weights.embed_tokens.bits)?;
        let linear_bits = weights.layers.first().map_or(4, |l| l.qkv_proj.bits);
        for pre_m in 2..=8 {
            pipes.ensure_qmm(&ctx, linear_bits, pre_m)?;
        }
        let kv_layer_bytes = max_seq * cfg.num_key_value_heads * head_dim * 2;
        let scratch_bytes = compute_scratch_bytes(cfg, max_seq, 0, 0);

        let token_ids_buf = ctx.alloc_buffer(max_seq * 4, StorageMode::Shared)?;
        let mut rope_offsets_buf = ctx.alloc_buffer(max_seq * 4, StorageMode::Shared)?;
        let mut write_slots_buf = ctx.alloc_buffer(max_seq * 4, StorageMode::Shared)?;
        let mut slot_tables_buf = ctx.alloc_buffer(max_seq * 4, StorageMode::Shared)?;
        let seq_lens_buf = ctx.alloc_buffer(max_seq * 4, StorageMode::Shared)?;
        let hidden_out_buf =
            ctx.alloc_buffer(max_seq * cfg.hidden_size * 2, StorageMode::Shared)?;

        // Static identity index tables `[0, 1, ..., max_seq - 1]` shared by every forward pass!
        let identity: Vec<u32> = (0..max_seq)
            .map(|i| u32::try_from(i).unwrap_or(0))
            .collect();
        rope_offsets_buf.write_slice(&identity)?;
        write_slots_buf.write_slice(&identity)?;
        slot_tables_buf.write_slice(&identity)?;

        Ok(Self {
            ctx,
            pipes,
            weights,
            max_seq_len: max_seq,
            kv_layer_bytes,
            scratch_bytes,
            arena: None,
            kv_pool: None,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            slot_tables_buf,
            seq_lens_buf,
            hidden_out_buf,
        })
    }

    /// Returns parsed model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &MetalModelConfig {
        &self.weights.config
    }

    /// Returns GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Releases Private KV pool & scratchpad back to macOS unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.arena = None;
        self.kv_pool = None;
    }

    fn ensure_working_memory(&mut self) -> Result<()> {
        if self.arena.is_none() {
            self.arena = Some(self.ctx.alloc_arena(self.scratch_bytes)?);
        }
        if self.kv_pool.is_none() {
            let total = self.weights.config.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, StorageMode::Private)?);
        }
        Ok(())
    }

    /// Runs ONE unmasked bidirectional Metal 3.1 forward pass + final `RMSNorm` over `token_ids`
    /// and returns row-major FP32 hidden states `[seq_len, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `token_ids` is empty, exceeds `max_seq_len`, or Metal fails.
    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    pub fn forward_hidden_f32(&mut self, token_ids: &[u32]) -> Result<Vec<f32>> {
        let s = token_ids.len();
        if s == 0 {
            return Ok(Vec::new());
        }
        if s > self.max_seq_len {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBidirQwen3::forward_hidden_f32",
                reason: format!("seq_len {s} exceeds max_seq_len {}", self.max_seq_len),
            });
        }

        self.ensure_working_memory()?;
        let linear_bits = self.weights.layers.first().map_or(4, |l| l.qkv_proj.bits);
        self.pipes.ensure_qmm(&self.ctx, linear_bits, s)?;
        let _ = self
            .pipes
            .ensure_embed(&self.ctx, self.weights.embed_tokens.bits)?;

        self.token_ids_buf.write_slice(token_ids)?;
        let s_u32 = u32::try_from(s).unwrap_or(1);
        let seq_lens = vec![s_u32; s];
        self.seq_lens_buf.write_slice(&seq_lens)?;

        let cfg = &self.weights.config;
        let head_dim = cfg.effective_head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;

        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(1024);
        let n_heads_u32 = u32::try_from(cfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(cfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(head_dim).unwrap_or(128);
        let vocab_u32 = u32::try_from(cfg.vocab_size).unwrap_or(51648);
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

        let (s_hidden, s_normed, s_qkv, s_q_rot, s_attn, s_mlp, s_gate_up_raw) = {
            let arena = self.arena.as_mut().ok_or_else(|| {
                MetalError::Execution("bidir scratch arena not initialized".to_owned())
            })?;
            arena.reset();
            (
                arena.alloc_slot(s * cfg.hidden_size * 2)?,
                arena.alloc_slot(s * cfg.hidden_size * 2)?,
                arena.alloc_slot(s * qkv_stride * 2)?,
                arena.alloc_slot(s * q_dim * 2)?,
                arena.alloc_slot(s * q_dim * 2)?,
                arena.alloc_slot(s * cfg.intermediate_size * 2)?,
                if s >= 8 {
                    Some(arena.alloc_slot(s * cfg.intermediate_size * 4)?)
                } else {
                    None
                },
            )
        };
        let arena = self.arena.as_ref().ok_or_else(|| {
            MetalError::Execution("bidir scratch arena not initialized".to_owned())
        })?;
        let v_hidden = arena.view_slot(s_hidden)?;
        let v_normed = arena.view_slot(s_normed)?;
        let v_qkv = arena.view_slot(s_qkv)?;
        let v_q_rot = arena.view_slot(s_q_rot)?;
        let v_attn = arena.view_slot(s_attn)?;
        let v_mlp = arena.view_slot(s_mlp)?;
        let v_gate_up_raw = s_gate_up_raw.map(|sl| arena.view_slot(sl)).transpose()?;
        let inter_u32 = u32::try_from(cfg.intermediate_size).unwrap_or(3072);

        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| MetalError::Execution("bidir kv pool not initialized".to_owned()))?;
        let wa = &self.weights.weight_arena;

        let mut batch = self.ctx.begin_batch()?;

        // 1. Token embedding lookup
        let emb_pipe = if self.weights.embed_tokens.bits == 4 {
            self.pipes.embed_q4.as_ref()
        } else {
            self.pipes.embed_q8.as_ref()
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: "embed_lookup".to_owned(),
            reason: "not loaded".to_owned(),
        })?;
        let emb_p = EmbedParams {
            m: s_u32,
            hidden: h_u32,
            g: self.weights.embed_tokens.group_size,
            vocab_size: vocab_u32,
        };
        batch.set_pipeline(emb_pipe)?;
        batch.set_buffer(0, self.token_ids_buf.view())?;
        batch.set_buffer(1, self.weights.embed_tokens.w_q.view(wa)?)?;
        batch.set_buffer(2, self.weights.embed_tokens.scales.view(wa)?)?;
        batch.set_buffer(3, self.weights.embed_tokens.biases.view(wa)?)?;
        batch.set_buffer(4, v_hidden)?;
        batch.set_bytes(5, &emb_p)?;
        batch.dispatch_threads((cfg.hidden_size, s, 1), (64.min(cfg.hidden_size), 1, 1))?;

        let norm_p = NormParams {
            m: s_u32,
            d: h_u32,
            eps: cfg.rms_norm_eps,
        };
        let attn_p = PagedAttnParams {
            m: s_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            // `0` makes every query row `m` share the single `[0, 1, ..., s-1]` slot list!
            max_seq_stride: 0,
            scale: attn_scale,
        };

        // 2. All bidirectional Transformer layers inside the same single CommandBatch
        for (l_idx, layer) in self.weights.layers.iter().enumerate() {
            let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
            let v_view =
                kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.input_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_normed,
                wa,
                &layer.qkv_proj,
                v_qkv,
                s,
                false,
                false,
            )?;

            let qk_p = QkRopeParams {
                m: s_u32,
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                eps: cfg.rms_norm_eps,
                rope_theta: cfg.rope_theta,
                has_qk_norm: u32::from(layer.has_qk_norm),
            };
            batch.set_pipeline(&self.pipes.qk_rope_scatter)?;
            batch.set_buffer(0, v_qkv)?;
            batch.set_buffer(1, layer.q_norm.view(wa)?)?;
            batch.set_buffer(2, layer.k_norm.view(wa)?)?;
            batch.set_buffer(3, self.rope_offsets_buf.view())?;
            batch.set_buffer(4, self.write_slots_buf.view())?;
            batch.set_buffer(5, v_q_rot)?;
            batch.set_buffer(6, k_view)?;
            batch.set_buffer(7, v_view)?;
            batch.set_bytes(8, &qk_p)?;
            batch.dispatch_threadgroups(
                (cfg.num_attention_heads + cfg.num_key_value_heads, s, 1),
                (head_dim / 2, 1, 1),
            )?;

            batch.set_pipeline(&self.pipes.paged_attn)?;
            batch.set_buffer(0, v_q_rot)?;
            batch.set_buffer(1, k_view)?;
            batch.set_buffer(2, v_view)?;
            batch.set_buffer(3, self.slot_tables_buf.view())?;
            batch.set_buffer(4, self.seq_lens_buf.view())?;
            batch.set_buffer(5, v_attn)?;
            batch.set_bytes(6, &attn_p)?;
            batch.dispatch_threadgroups((cfg.num_attention_heads, s, 1), (32, 1, 1))?;

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_attn,
                wa,
                &layer.o_proj,
                v_hidden,
                s,
                true,
                false,
            )?;

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.post_attn_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

            if let Some(raw_gu) = v_gate_up_raw
                && layer.gate_up_proj.bits == 4
                && layer.gate_up_proj.in_dim.is_multiple_of(64)
            {
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    raw_gu,
                    s,
                    false,
                    false,
                )?;
                let swi_pipe =
                    self.pipes
                        .swiglu_interleaved
                        .as_ref()
                        .ok_or_else(|| MetalError::Pipeline {
                            name: "swiglu_interleaved_f16".to_owned(),
                            reason: "not loaded".to_owned(),
                        })?;
                let sp = SwiGluParams {
                    m: s_u32,
                    inter: inter_u32,
                };
                batch.set_pipeline(swi_pipe)?;
                batch.set_buffer(0, raw_gu)?;
                batch.set_buffer(1, v_mlp)?;
                batch.set_bytes(2, &sp)?;
                batch.dispatch_threads(
                    (cfg.intermediate_size, s, 1),
                    (64.min(cfg.intermediate_size), 1, 1),
                )?;
            } else {
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    v_mlp,
                    s,
                    false,
                    true,
                )?;
            }

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_mlp,
                wa,
                &layer.down_proj,
                v_hidden,
                s,
                true,
                false,
            )?;
        }

        // 3. Final RMSNorm directly into shared `hidden_out_buf`
        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, v_hidden)?;
        batch.set_buffer(1, self.weights.final_norm.view(wa)?)?;
        batch.set_buffer(2, self.hidden_out_buf.view())?;
        batch.set_bytes(3, &norm_p)?;
        batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

        batch.commit_and_wait()?;

        let count = s * cfg.hidden_size;
        let out_f16: Vec<f16> = self.hidden_out_buf.read_vec(count)?;
        Ok(out_f16.into_iter().map(f16::to_f32).collect())
    }
}

/// Native Metal 3.1 **Causal Qwen3** engine with optional Rank-16 Multi-LoRA, O(1) linear KV
/// prefix caching, chunked prefill, 2-stage GPU `argmax`, and idle `trim_memory()`.
#[derive(Debug)]
pub struct MetalCausalQwen3 {
    ctx: MetalContext,
    pipes: Qwen3Pipelines,
    weights: LoadedQwen3Weights,
    max_kv_slots: usize,
    kv_layer_bytes: usize,
    scratch_bytes: usize,
    arena: Option<ScratchArena>,
    kv_pool: Option<MetalBuffer>,
    lora: Option<(MetalLoraAdapter, f32)>,
    token_ids_buf: MetalBuffer,
    rope_offsets_buf: MetalBuffer,
    write_slots_buf: MetalBuffer,
    slot_tables_buf: MetalBuffer,
    seq_lens_buf: MetalBuffer,
    last_logits_buf: MetalBuffer,
    argmax_out_buf: MetalBuffer,
    /// Cached linear KV prefix tokens occupying slots `0..cached_prefix.len()`.
    cached_prefix: Vec<u32>,
    /// Cached final-position logits immediately after `cached_prefix` (for `CausalTier2`).
    cached_prefix_last_logits: Vec<f32>,
}

impl MetalCausalQwen3 {
    /// Loads a quantized causal Qwen3 model directory (`config.json` + single or sharded
    /// safetensors) onto native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if GPU init, weight loading, or buffer allocation fails.
    pub fn load(model_dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let mut pipes = Qwen3Pipelines::load(&ctx)?;
        let weights = load_qwen3_weights(&ctx, model_dir, None)?;
        let cfg = &weights.config;
        let head_dim = cfg.effective_head_dim();
        let max_slots = max_kv_slots.max(64);

        let _ = pipes.ensure_embed(&ctx, weights.embed_tokens.bits)?;
        let linear_bits = weights.layers.first().map_or(4, |l| l.qkv_proj.bits);
        let lm_bits = weights.lm_head_weights().bits;
        for pre_m in 2..=8 {
            pipes.ensure_qmm(&ctx, linear_bits, pre_m)?;
            if lm_bits != linear_bits {
                pipes.ensure_qmm(&ctx, lm_bits, pre_m)?;
            }
        }
        pipes.ensure_argmax(&ctx)?;
        if lm_bits == 8 {
            pipes.ensure_qmv_8b(&ctx)?;
        }

        let kv_layer_bytes = max_slots * cfg.num_key_value_heads * head_dim * 2;
        // Support up to `PREFILL_CHUNK` rows for prefill, up to 16 rows for PLD/scoring logits,
        // and up to rank 64 LoRA.
        let scratch_bytes = compute_scratch_bytes(cfg, PREFILL_CHUNK, 16, 64);

        let token_ids_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let rope_offsets_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let write_slots_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let mut slot_tables_buf = ctx.alloc_buffer(max_slots * 4, StorageMode::Shared)?;
        let seq_lens_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let last_logits_buf = ctx.alloc_buffer(cfg.vocab_size * 2, StorageMode::Shared)?;
        let argmax_out_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;

        // Linear KV pool: physical slot `t` always maps to logical sequence position `t`.
        let identity: Vec<u32> = (0..max_slots)
            .map(|i| u32::try_from(i).unwrap_or(0))
            .collect();
        slot_tables_buf.write_slice(&identity)?;

        Ok(Self {
            ctx,
            pipes,
            weights,
            max_kv_slots: max_slots,
            kv_layer_bytes,
            scratch_bytes,
            arena: None,
            kv_pool: None,
            lora: None,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            slot_tables_buf,
            seq_lens_buf,
            last_logits_buf,
            argmax_out_buf,
            cached_prefix: Vec::new(),
            cached_prefix_last_logits: Vec::new(),
        })
    }

    /// Mounts a single active `LoRA` adapter (e.g., Rank-16 `rewrite_lora.safetensors`) with
    /// explicit scaling factor `scale` (e.g. `alpha / rank = 2.0`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if loading the `LoRA` safetensors fails or layer count mismatches.
    pub fn mount_lora(&mut self, id: &str, path: &Path, scale: f32) -> Result<()> {
        let adapter =
            load_lora_adapter(&self.ctx, id, path, self.weights.config.num_hidden_layers)?;
        self.pipes.ensure_lora(&self.ctx)?;
        self.lora = Some((adapter, scale));
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
        Ok(())
    }

    /// Returns parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &MetalModelConfig {
        &self.weights.config
    }

    /// Returns GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Maximum supported KV sequence length.
    #[must_use]
    pub const fn max_kv_slots(&self) -> usize {
        self.max_kv_slots
    }

    /// Releases Private KV pool & scratchpad back to macOS unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.arena = None;
        self.kv_pool = None;
        self.cached_prefix.clear();
        self.cached_prefix_last_logits.clear();
    }

    fn ensure_working_memory(&mut self) -> Result<()> {
        if self.arena.is_none() {
            self.arena = Some(self.ctx.alloc_arena(self.scratch_bytes)?);
        }
        if self.kv_pool.is_none() {
            let total = self.weights.config.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, StorageMode::Private)?);
        }
        Ok(())
    }

    /// Computes longest reusable KV prefix length against `prompt_ids` (O(1) zero-copy!).
    ///
    /// Always leaves at least 1 token uncached (`lcp < prompt_ids.len()`) so the caller obtains
    /// fresh last-position logits when forwarding `&prompt_ids[lcp..]`.
    #[must_use]
    pub fn checkout_prefix_lcp(&self, prompt_ids: &[u32], min_reusable: usize) -> usize {
        if self.kv_pool.is_none() || prompt_ids.len() <= 1 {
            return 0;
        }
        let common = self
            .cached_prefix
            .iter()
            .zip(prompt_ids.iter())
            .take_while(|(a, b)| a == b)
            .count()
            .min(prompt_ids.len().saturating_sub(1));
        if common >= min_reusable { common } else { 0 }
    }

    /// Records `prompt_ids[..keep_len]` as the active linear KV prefix (O(1) zero-copy!).
    pub fn save_prefix(&mut self, prompt_ids: &[u32], max_keep: usize) {
        let keep = prompt_ids
            .len()
            .min(max_keep)
            .min(self.max_kv_slots.saturating_sub(1));
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(&prompt_ids[..keep]);
        self.cached_prefix_last_logits.clear();
    }

    /// Ensures `prefix_ids` is cached in slots `0..prefix_ids.len()` and keeps the exact last-token
    /// FP32 logits (used by `CausalTier2`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `prefix_ids` exceeds capacity or Metal execution fails.
    pub fn ensure_prefix_with_logits(&mut self, prefix_ids: &[u32]) -> Result<&[f32]> {
        if prefix_ids.is_empty() {
            return Err(MetalError::InvalidArgs {
                kernel: "ensure_prefix_with_logits",
                reason: "empty prefix".to_owned(),
            });
        }
        if self.kv_pool.is_some()
            && self.cached_prefix == prefix_ids
            && self.cached_prefix_last_logits.len() == self.weights.config.vocab_size
        {
            return Ok(&self.cached_prefix_last_logits);
        }
        let lcp = self.checkout_prefix_lcp(prefix_ids, 1);
        let logits = self.forward_last_logits(&prefix_ids[lcp..], lcp)?;
        self.cached_prefix.clear();
        self.cached_prefix.extend_from_slice(prefix_ids);
        self.cached_prefix_last_logits = logits;
        Ok(&self.cached_prefix_last_logits)
    }

    /// Runs chunked causal forward over `tokens` starting at linear KV position `start_pos`,
    /// writing K/V into slots `start_pos..start_pos + tokens.len()`, and returns the FP32 logits
    /// (`[vocab_size]`) for the final token only.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `tokens` is empty, overflows `max_kv_slots`, or Metal fails.
    pub fn forward_last_logits(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<f32>> {
        if tokens.is_empty() {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalCausalQwen3::forward_last_logits",
                reason: "empty token slice".to_owned(),
            });
        }
        if start_pos + tokens.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalCausalQwen3::forward_last_logits",
                reason: format!(
                    "sequence end {} exceeds max_kv_slots {}",
                    start_pos + tokens.len(),
                    self.max_kv_slots
                ),
            });
        }

        let mut offset = 0usize;
        while offset < tokens.len() {
            let chunk_len = (tokens.len() - offset).min(PREFILL_CHUNK);
            let is_last = offset + chunk_len == tokens.len();
            self.run_causal_chunk(
                &tokens[offset..offset + chunk_len],
                start_pos + offset,
                if is_last {
                    ChunkOutput::LastLogits
                } else {
                    ChunkOutput::KvOnly
                },
            )?;
            offset += chunk_len;
        }

        let out_f16: Vec<f16> = self
            .last_logits_buf
            .read_vec(self.weights.config.vocab_size)?;
        Ok(out_f16.into_iter().map(f16::to_f32).collect())
    }

    /// Runs causal forward over `tokens` starting at `start_pos` and returns the GPU-computed
    /// greedy `argmax` next token ID for EVERY position in `tokens` (`tokens.len() * 4` bytes
    /// GPU->CPU transfer; ideal for `k=8` PLD speculative verification!).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `tokens` is empty, overflows `max_kv_slots`, or Metal fails.
    pub fn forward_argmax_seq(&mut self, tokens: &[u32], start_pos: usize) -> Result<Vec<u32>> {
        if tokens.is_empty() {
            return Ok(Vec::new());
        }
        if start_pos + tokens.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalCausalQwen3::forward_argmax_seq",
                reason: format!(
                    "sequence end {} exceeds max_kv_slots {}",
                    start_pos + tokens.len(),
                    self.max_kv_slots
                ),
            });
        }

        self.pipes.ensure_argmax(&self.ctx)?;
        let mut results = Vec::with_capacity(tokens.len());
        let mut offset = 0usize;
        while offset < tokens.len() {
            // Keep per-chunk logits matrix compact (`<= 16` rows).
            let chunk_len = (tokens.len() - offset).min(16);
            self.run_causal_chunk(
                &tokens[offset..offset + chunk_len],
                start_pos + offset,
                ChunkOutput::ArgmaxAll,
            )?;
            let ids: Vec<u32> = self.argmax_out_buf.read_vec(chunk_len)?;
            results.extend_from_slice(&ids);
            offset += chunk_len;
        }
        Ok(results)
    }

    /// Scores one candidate token sequence `suffix_ids` appended immediately after the currently
    /// cached prefix (`prefix_len`), computing exact total log-probability plus optional
    /// right-boundary `closure_weight * log_sum_exp(closure_token_ids)` for `CausalTier2`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if sequence overflows `max_kv_slots` or Metal fails.
    pub fn score_candidate_after_prefix(
        &mut self,
        prefix_len: usize,
        suffix_ids: &[u32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<f32> {
        if suffix_ids.is_empty() {
            return Ok(0.0);
        }
        let mut total_lp = log_prob_of_token(&self.cached_prefix_last_logits, suffix_ids[0]);
        if suffix_ids.len() == 1 && closure_weight <= 0.0 {
            return Ok(total_lp);
        }

        // Evaluate `suffix_ids[0..n-1]` (or all `n` tokens when closure bonus is needed) step by
        // step or in one small pass, reusing slots `prefix_len..prefix_len + n` without touching
        // the immutable prefix slots `0..prefix_len`.
        let eval_len = if closure_weight > 0.0 && !closure_token_ids.is_empty() {
            suffix_ids.len()
        } else {
            suffix_ids.len().saturating_sub(1)
        };
        for pos in 0..eval_len {
            let logits = self.forward_last_logits(&suffix_ids[pos..=pos], prefix_len + pos)?;
            if pos + 1 < suffix_ids.len() {
                total_lp += log_prob_of_token(&logits, suffix_ids[pos + 1]);
            } else if closure_weight > 0.0 && !closure_token_ids.is_empty() {
                total_lp += closure_weight * log_prob_of_set(&logits, closure_token_ids);
            }
        }
        Ok(total_lp)
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn run_causal_chunk(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        output_mode: ChunkOutput,
    ) -> Result<()> {
        let m = tokens.len();
        self.ensure_working_memory()?;

        let linear_bits = self.weights.layers.first().map_or(4, |l| l.qkv_proj.bits);
        let lm_bits = self.weights.lm_head_weights().bits;
        self.pipes.ensure_qmm(&self.ctx, linear_bits, m)?;
        match output_mode {
            ChunkOutput::KvOnly => {}
            ChunkOutput::LastLogits => {
                if lm_bits == 8 {
                    self.pipes.ensure_qmv_8b(&self.ctx)?;
                }
            }
            ChunkOutput::ArgmaxAll => {
                self.pipes.ensure_qmm(&self.ctx, lm_bits, m)?;
                self.pipes.ensure_argmax(&self.ctx)?;
            }
        }
        let _ = self
            .pipes
            .ensure_embed(&self.ctx, self.weights.embed_tokens.bits)?;

        self.token_ids_buf.write_slice(tokens)?;
        let mut offsets = Vec::with_capacity(m);
        let mut seq_lens = Vec::with_capacity(m);
        for i in 0..m {
            let pos = start_pos + i;
            offsets.push(u32::try_from(pos).unwrap_or(0));
            seq_lens.push(u32::try_from(pos + 1).unwrap_or(1));
        }
        self.rope_offsets_buf.write_slice(&offsets)?;
        self.write_slots_buf.write_slice(&offsets)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;

        let cfg = &self.weights.config;
        let head_dim = cfg.effective_head_dim();
        let q_dim = cfg.num_attention_heads * head_dim;
        let kv_dim = cfg.num_key_value_heads * head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;

        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(2048);
        let n_heads_u32 = u32::try_from(cfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(cfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(head_dim).unwrap_or(128);
        let vocab_u32 = u32::try_from(cfg.vocab_size).unwrap_or(151_936);
        let q_dim_u32 = u32::try_from(q_dim).unwrap_or(2048);
        let kv_dim_u32 = u32::try_from(kv_dim).unwrap_or(1024);
        let qkv_stride_u32 = u32::try_from(qkv_stride).unwrap_or(4096);
        let inter_u32 = u32::try_from(cfg.intermediate_size).unwrap_or(6144);
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

        let max_lora_rank: usize = self.lora.as_ref().map_or(0, |(adapter, _)| {
            adapter
                .layers
                .iter()
                .flat_map(|l| [l.q, l.k, l.v, l.o, l.gate, l.up, l.down])
                .flatten()
                .map(|p| p.rank as usize)
                .max()
                .unwrap_or(0)
        });
        let need_gate_up_raw = m >= 8
            || self.lora.as_ref().is_some_and(|(a, _)| {
                a.layers
                    .iter()
                    .any(crate::lora::MetalLoraLayer::has_gate_or_up)
            });

        let (
            s_hidden,
            s_normed,
            s_qkv,
            s_q_rot,
            s_attn,
            s_mlp,
            s_gate_up_raw,
            s_lora_low,
            s_all_logits,
            s_partial_vals,
            s_partial_idxs,
        ) = {
            let arena = self.arena.as_mut().ok_or_else(|| {
                MetalError::Execution("causal scratch arena not initialized".to_owned())
            })?;
            arena.reset();
            let sh = arena.alloc_slot(m * cfg.hidden_size * 2)?;
            let sn = arena.alloc_slot(m * cfg.hidden_size * 2)?;
            let sqkv = arena.alloc_slot(m * qkv_stride * 2)?;
            let sqr = arena.alloc_slot(m * q_dim * 2)?;
            let sat = arena.alloc_slot(m * q_dim * 2)?;
            let smlp = arena.alloc_slot(m * cfg.intermediate_size * 2)?;
            let sgu = if need_gate_up_raw {
                Some(arena.alloc_slot(m * cfg.intermediate_size * 4)?)
            } else {
                None
            };
            let slora = if max_lora_rank > 0 {
                Some(arena.alloc_slot(m * max_lora_rank * 4)?)
            } else {
                None
            };
            let (slg, spv, spi) = if output_mode == ChunkOutput::ArgmaxAll {
                (
                    Some(arena.alloc_slot(m * cfg.vocab_size * 2)?),
                    Some(arena.alloc_slot(m * ARGMAX_BLOCKS * 4)?),
                    Some(arena.alloc_slot(m * ARGMAX_BLOCKS * 4)?),
                )
            } else {
                (None, None, None)
            };
            (sh, sn, sqkv, sqr, sat, smlp, sgu, slora, slg, spv, spi)
        };
        let arena = self.arena.as_ref().ok_or_else(|| {
            MetalError::Execution("causal scratch arena not initialized".to_owned())
        })?;
        let v_hidden = arena.view_slot(s_hidden)?;
        let v_normed = arena.view_slot(s_normed)?;
        let v_qkv = arena.view_slot(s_qkv)?;
        let v_q_rot = arena.view_slot(s_q_rot)?;
        let v_attn = arena.view_slot(s_attn)?;
        let v_mlp = arena.view_slot(s_mlp)?;
        let v_gate_up_raw = s_gate_up_raw.map(|s| arena.view_slot(s)).transpose()?;
        let v_lora_low = s_lora_low.map(|s| arena.view_slot(s)).transpose()?;
        let v_all_logits = s_all_logits.map(|s| arena.view_slot(s)).transpose()?;
        let v_partial_vals = s_partial_vals.map(|s| arena.view_slot(s)).transpose()?;
        let v_partial_idxs = s_partial_idxs.map(|s| arena.view_slot(s)).transpose()?;

        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| MetalError::Execution("causal kv pool not initialized".to_owned()))?;
        let wa = &self.weights.weight_arena;

        let mut batch = self.ctx.begin_batch()?;

        // 1. Embedding lookup
        let emb_pipe = if self.weights.embed_tokens.bits == 4 {
            self.pipes.embed_q4.as_ref()
        } else {
            self.pipes.embed_q8.as_ref()
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: "embed_lookup".to_owned(),
            reason: "not loaded".to_owned(),
        })?;
        let emb_p = EmbedParams {
            m: m_u32,
            hidden: h_u32,
            g: self.weights.embed_tokens.group_size,
            vocab_size: vocab_u32,
        };
        batch.set_pipeline(emb_pipe)?;
        batch.set_buffer(0, self.token_ids_buf.view())?;
        batch.set_buffer(1, self.weights.embed_tokens.w_q.view(wa)?)?;
        batch.set_buffer(2, self.weights.embed_tokens.scales.view(wa)?)?;
        batch.set_buffer(3, self.weights.embed_tokens.biases.view(wa)?)?;
        batch.set_buffer(4, v_hidden)?;
        batch.set_bytes(5, &emb_p)?;
        batch.dispatch_threads((cfg.hidden_size, m, 1), (64.min(cfg.hidden_size), 1, 1))?;

        let norm_p = NormParams {
            m: m_u32,
            d: h_u32,
            eps: cfg.rms_norm_eps,
        };
        let attn_p = PagedAttnParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            // `0` shares the single static `[0, 1, ..., max_kv_slots - 1]` table across all rows!
            max_seq_stride: 0,
            scale: attn_scale,
        };

        // 2. All causal Transformer layers inside the same single CommandBatch
        for (l_idx, layer) in self.weights.layers.iter().enumerate() {
            let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
            let v_view =
                kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.input_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_normed,
                wa,
                &layer.qkv_proj,
                v_qkv,
                m,
                false,
                false,
            )?;

            if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v_lora_low) {
                let ll = &adapter.layers[l_idx];
                if let Some(pair) = ll.q {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        &adapter.arena,
                        pair,
                        low_buf,
                        v_qkv,
                        m,
                        *scale,
                        qkv_stride_u32,
                        0,
                        1,
                    )?;
                }
                if let Some(pair) = ll.k {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        &adapter.arena,
                        pair,
                        low_buf,
                        v_qkv,
                        m,
                        *scale,
                        qkv_stride_u32,
                        q_dim_u32,
                        1,
                    )?;
                }
                if let Some(pair) = ll.v {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        &adapter.arena,
                        pair,
                        low_buf,
                        v_qkv,
                        m,
                        *scale,
                        qkv_stride_u32,
                        q_dim_u32 + kv_dim_u32,
                        1,
                    )?;
                }
            }

            let qk_p = QkRopeParams {
                m: m_u32,
                n_heads: n_heads_u32,
                n_kv: n_kv_u32,
                head_dim: head_dim_u32,
                eps: cfg.rms_norm_eps,
                rope_theta: cfg.rope_theta,
                has_qk_norm: u32::from(layer.has_qk_norm),
            };
            batch.set_pipeline(&self.pipes.qk_rope_scatter)?;
            batch.set_buffer(0, v_qkv)?;
            batch.set_buffer(1, layer.q_norm.view(wa)?)?;
            batch.set_buffer(2, layer.k_norm.view(wa)?)?;
            batch.set_buffer(3, self.rope_offsets_buf.view())?;
            batch.set_buffer(4, self.write_slots_buf.view())?;
            batch.set_buffer(5, v_q_rot)?;
            batch.set_buffer(6, k_view)?;
            batch.set_buffer(7, v_view)?;
            batch.set_bytes(8, &qk_p)?;
            batch.dispatch_threadgroups(
                (cfg.num_attention_heads + cfg.num_key_value_heads, m, 1),
                (head_dim / 2, 1, 1),
            )?;

            batch.set_pipeline(&self.pipes.paged_attn)?;
            batch.set_buffer(0, v_q_rot)?;
            batch.set_buffer(1, k_view)?;
            batch.set_buffer(2, v_view)?;
            batch.set_buffer(3, self.slot_tables_buf.view())?;
            batch.set_buffer(4, self.seq_lens_buf.view())?;
            batch.set_buffer(5, v_attn)?;
            batch.set_bytes(6, &attn_p)?;
            batch.dispatch_threadgroups((cfg.num_attention_heads, m, 1), (32, 1, 1))?;

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_attn,
                wa,
                &layer.o_proj,
                v_hidden,
                m,
                true,
                false,
            )?;

            if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v_lora_low)
                && let Some(pair) = adapter.layers[l_idx].o
            {
                self.pipes.encode_lora_pair(
                    &mut batch,
                    v_attn,
                    &adapter.arena,
                    pair,
                    low_buf,
                    v_hidden,
                    m,
                    *scale,
                    h_u32,
                    0,
                    1,
                )?;
            }

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.post_attn_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            let has_gu_lora = self
                .lora
                .as_ref()
                .is_some_and(|(a, _)| a.layers[l_idx].has_gate_or_up());
            let use_tiled_gu = m >= 8
                && layer.gate_up_proj.bits == 4
                && layer.gate_up_proj.in_dim.is_multiple_of(64);
            if (has_gu_lora || use_tiled_gu)
                && let Some(raw_gu) = v_gate_up_raw
            {
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    raw_gu,
                    m,
                    false,
                    false,
                )?;
                if has_gu_lora
                    && let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v_lora_low)
                {
                    let ll = &adapter.layers[l_idx];
                    if let Some(pair) = ll.gate {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            raw_gu,
                            m,
                            *scale,
                            inter_u32 * 2,
                            0,
                            2,
                        )?;
                    }
                    if let Some(pair) = ll.up {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            raw_gu,
                            m,
                            *scale,
                            inter_u32 * 2,
                            1,
                            2,
                        )?;
                    }
                }
                let swi_pipe =
                    self.pipes
                        .swiglu_interleaved
                        .as_ref()
                        .ok_or_else(|| MetalError::Pipeline {
                            name: "swiglu_interleaved_f16".to_owned(),
                            reason: "not loaded".to_owned(),
                        })?;
                let sp = SwiGluParams {
                    m: m_u32,
                    inter: inter_u32,
                };
                batch.set_pipeline(swi_pipe)?;
                batch.set_buffer(0, raw_gu)?;
                batch.set_buffer(1, v_mlp)?;
                batch.set_bytes(2, &sp)?;
                batch.dispatch_threads(
                    (cfg.intermediate_size, m, 1),
                    (64.min(cfg.intermediate_size), 1, 1),
                )?;
            } else {
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    v_mlp,
                    m,
                    false,
                    true,
                )?;
            }

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_mlp,
                wa,
                &layer.down_proj,
                v_hidden,
                m,
                true,
                false,
            )?;

            if let (Some((adapter, scale)), Some(low_buf)) = (&self.lora, v_lora_low)
                && let Some(pair) = adapter.layers[l_idx].down
            {
                self.pipes.encode_lora_pair(
                    &mut batch,
                    v_mlp,
                    &adapter.arena,
                    pair,
                    low_buf,
                    v_hidden,
                    m,
                    *scale,
                    h_u32,
                    0,
                    1,
                )?;
            }
        }

        // 3. Optional final norm + LM head + GPU argmax
        match output_mode {
            ChunkOutput::KvOnly => {}
            ChunkOutput::LastLogits => {
                // Normalize only the final row `m - 1` and project `[1, hidden] -> [vocab_size]`.
                let last_row_off = (m - 1) * cfg.hidden_size * 2;
                let last_h = arena.view_slot((s_hidden.0 + last_row_off, cfg.hidden_size * 2))?;
                let last_norm_p = NormParams {
                    m: 1,
                    d: h_u32,
                    eps: cfg.rms_norm_eps,
                };
                batch.set_pipeline(&self.pipes.rms_norm)?;
                batch.set_buffer(0, last_h)?;
                batch.set_buffer(1, self.weights.final_norm.view(wa)?)?;
                batch.set_buffer(2, v_normed)?;
                batch.set_bytes(3, &last_norm_p)?;
                batch.dispatch_threadgroups((1, 1, 1), (32, 1, 1))?;

                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    self.weights.lm_head_weights(),
                    self.last_logits_buf.view(),
                    1,
                    false,
                    false,
                )?;
            }
            ChunkOutput::ArgmaxAll => {
                let (Some(logits_v), Some(pvals_v), Some(pidxs_v)) =
                    (v_all_logits, v_partial_vals, v_partial_idxs)
                else {
                    return Err(MetalError::Execution("argmax scratch missing".to_owned()));
                };
                batch.set_pipeline(&self.pipes.rms_norm)?;
                batch.set_buffer(0, v_hidden)?;
                batch.set_buffer(1, self.weights.final_norm.view(wa)?)?;
                batch.set_buffer(2, v_normed)?;
                batch.set_bytes(3, &norm_p)?;
                batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_normed,
                    wa,
                    self.weights.lm_head_weights(),
                    logits_v,
                    m,
                    false,
                    false,
                )?;

                let s1 = self
                    .pipes
                    .argmax_stage1
                    .as_ref()
                    .ok_or_else(|| MetalError::Pipeline {
                        name: "argmax_f16_stage1".to_owned(),
                        reason: "not loaded".to_owned(),
                    })?;
                let s2 = self
                    .pipes
                    .argmax_stage2
                    .as_ref()
                    .ok_or_else(|| MetalError::Pipeline {
                        name: "argmax_f16_stage2".to_owned(),
                        reason: "not loaded".to_owned(),
                    })?;
                let ap = ArgmaxParams {
                    m: m_u32,
                    n: vocab_u32,
                    num_blocks: u32::try_from(ARGMAX_BLOCKS).unwrap_or(256),
                };
                batch.set_pipeline(s1)?;
                batch.set_buffer(0, logits_v)?;
                batch.set_buffer(1, pvals_v)?;
                batch.set_buffer(2, pidxs_v)?;
                batch.set_bytes(3, &ap)?;
                batch.dispatch_threadgroups((ARGMAX_BLOCKS, m, 1), (256, 1, 1))?;

                batch.set_pipeline(s2)?;
                batch.set_buffer(0, pvals_v)?;
                batch.set_buffer(1, pidxs_v)?;
                batch.set_buffer(2, self.argmax_out_buf.view())?;
                batch.set_bytes(3, &ap)?;
                batch.dispatch_threadgroups((1, m, 1), (256, 1, 1))?;
            }
        }

        batch.commit_and_wait()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ChunkOutput {
    KvOnly,
    LastLogits,
    ArgmaxAll,
}

fn log_sum_exp(logits: &[f32]) -> f32 {
    let mut max_v = f32::NEG_INFINITY;
    for &v in logits {
        if v > max_v {
            max_v = v;
        }
    }
    if !max_v.is_finite() {
        return 0.0;
    }
    let sum: f64 = logits.iter().map(|&v| f64::from(v - max_v).exp()).sum();
    #[allow(clippy::cast_possible_truncation)]
    let lse = max_v + (sum.ln() as f32);
    lse
}

fn log_prob_of_token(logits: &[f32], token_id: u32) -> f32 {
    let idx = token_id as usize;
    let Some(&v) = logits.get(idx) else {
        return -30.0;
    };
    v - log_sum_exp(logits)
}

fn log_prob_of_set(logits: &[f32], token_ids: &[u32]) -> f32 {
    let lse_all = log_sum_exp(logits);
    let mut sub_max = f32::NEG_INFINITY;
    for &id in token_ids {
        if let Some(&v) = logits.get(id as usize)
            && v > sub_max
        {
            sub_max = v;
        }
    }
    if !sub_max.is_finite() {
        return -30.0;
    }
    let sum: f64 = token_ids
        .iter()
        .filter_map(|&id| logits.get(id as usize))
        .map(|&v| f64::from(v - sub_max).exp())
        .sum();
    #[allow(clippy::cast_possible_truncation)]
    let sub_lse = sub_max + (sum.ln() as f32);
    sub_lse - lse_all
}
