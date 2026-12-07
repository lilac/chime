//! Native Metal 3.1 Qwen3 BI-12L autoregressive beam search & candidate scorer backed by a
//! zero-copy Tree-Indexed Paged KV Pool and single-`CommandBatch` execution (`clade:RFC-66`).

use std::path::Path;

use half::f16;

use crate::{
    buffer::{BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    heads::{EAGLE_MAX_SEQ, MetalEagleHead},
    loader::{LoadedBi12lWeights, MetalModelConfig, QuantLinear, load_bi12l_weights},
    lora::{MetalLoraAdapter, MetalLoraPair, load_lora_adapter},
};

/// Maximum physical KV slots in the static paged KV pool (`1024 * 48 KiB = 48 MiB` for BI-12L).
const MAX_KV_SLOTS: usize = 1024;
/// Maximum logical sequence length per beam or prefill (`prefix + suffix <= 256`).
const MAX_SEQ_LEN: usize = 256;
/// Maximum rows in one batched forward pass (prefill / beam step / multi-candidate scoring).
const MAX_BATCH_ROWS: usize = 256;
/// Maximum candidate gather width per row (e.g. up to 512 allowed next tokens).
const MAX_GATHER_WIDTH: usize = 512;
/// Static `Private` scratch arena capacity (`12 MiB` covers `MAX_BATCH_ROWS = 256` + Multi-LoRA).
const SCRATCH_ARENA_BYTES: usize = 12 * 1024 * 1024;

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
struct SnlmGatherParams {
    m: u32,
    k: u32,
    hidden: u32,
    g: u32,
    per_row_ids: u32,
    vocab_size: u32,
    log_z: f32,
}

#[derive(Debug)]
struct Pipelines {
    embed_q8: ComputePipeline,
    rms_norm: ComputePipeline,
    qmv_4b: ComputePipeline,
    qmv_narrow_4b: ComputePipeline,
    qmv_gate_up_swiglu_4b: ComputePipeline,
    qmv_8b: ComputePipeline,
    /// Lazy-compiled zero-spill QMM for `M = 2..=8` (`index = M - 2`).
    qmm_4b: [Option<ComputePipeline>; 7],
    qmm_gate_up_4b: [Option<ComputePipeline>; 7],
    qmm_8b: [Option<ComputePipeline>; 7],
    qk_rope_scatter: ComputePipeline,
    paged_attn: ComputePipeline,
    snlm_gather_q8: ComputePipeline,
    /// Lazy-compiled Stage 2 kernels for Multi-LoRA and EAGLE/SmartPunct heads.
    swiglu_interleaved: Option<ComputePipeline>,
    lora_down: Option<ComputePipeline>,
    lora_up_add: Option<ComputePipeline>,
    copy_f16: Option<ComputePipeline>,
    concat_pair_f16: Option<ComputePipeline>,
}

impl Pipelines {
    fn load(ctx: &MetalContext) -> Result<Self> {
        Ok(Self {
            embed_q8: ctx.pipeline("embed_lookup_q8")?,
            rms_norm: ctx.pipeline("rms_norm_f16")?,
            qmv_4b: ctx.pipeline("qmv_affine_4b")?,
            qmv_narrow_4b: ctx.pipeline("qmv_narrow_4b")?,
            qmv_gate_up_swiglu_4b: ctx.pipeline("qmv_gate_up_swiglu_4b")?,
            qmv_8b: ctx.pipeline("qmv_affine_8b")?,
            qmm_4b: std::array::from_fn(|_| None),
            qmm_gate_up_4b: std::array::from_fn(|_| None),
            qmm_8b: std::array::from_fn(|_| None),
            qk_rope_scatter: ctx.pipeline("qk_norm_rope_scatter_kv")?,
            paged_attn: ctx.pipeline("paged_gqa_attn")?,
            snlm_gather_q8: ctx.pipeline("snlm_gather_q8")?,
            swiglu_interleaved: None,
            lora_down: None,
            lora_up_add: None,
            copy_f16: None,
            concat_pair_f16: None,
        })
    }

    fn ensure_lora_pipes(&mut self, ctx: &MetalContext) -> Result<()> {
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

    fn ensure_aux_pipes(&mut self, ctx: &MetalContext) -> Result<()> {
        if self.copy_f16.is_none() {
            self.copy_f16 = Some(ctx.pipeline("copy_f16")?);
        }
        if self.concat_pair_f16.is_none() {
            self.concat_pair_f16 = Some(ctx.pipeline("concat_pair_f16")?);
        }
        Ok(())
    }

    fn ensure_qmm_4b(&mut self, ctx: &MetalContext, rows: usize) -> Result<()> {
        if rows < 2 {
            return Ok(());
        }
        let (slot, m_val) = if rows <= 8 { (rows - 2, rows) } else { (6, 8) };
        if self.qmm_4b[slot].is_none() {
            self.qmm_4b[slot] = Some(ctx.pipeline(&format!("qmm_m{m_val}_4b"))?);
        }
        if self.qmm_gate_up_4b[slot].is_none() {
            self.qmm_gate_up_4b[slot] = Some(ctx.pipeline(&format!("qmm_gate_up_m{m_val}_4b"))?);
        }
        Ok(())
    }

    fn ensure_qmm_8b(&mut self, ctx: &MetalContext, rows: usize) -> Result<()> {
        if rows < 2 {
            return Ok(());
        }
        let (slot, m_val) = if rows <= 8 { (rows - 2, rows) } else { (6, 8) };
        if self.qmm_8b[slot].is_none() {
            self.qmm_8b[slot] = Some(ctx.pipeline(&format!("qmm_m{m_val}_8b"))?);
        }
        Ok(())
    }
}

/// Zero-copy logical KV handle for one beam hypothesis inside [`MetalBi12lModel`]'s paged KV pool.
///
/// Cloning a `MetalBeamKv` copies only a tiny `Vec<u32>` of physical slot indices — ZERO GPU
/// tensor copies, ZERO padding, ZERO concatenation!
#[derive(Debug, Clone)]
pub struct MetalBeamKv {
    /// Physical KV pool slot IDs for positions `0..seq_len`.
    pub slots: Vec<u32>,
    /// Number of shared immutable prefix positions at the start of `slots`.
    pub prefix_len: usize,
    /// Pool epoch stamp so stale handles across a beam pool reset are never dereferenced.
    pub pool_epoch: u64,
}

impl MetalBeamKv {
    /// Total cached sequence positions (`prefix_len + suffix_len`).
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.slots.len()
    }

    /// Number of per-beam suffix tokens beyond the shared prefix.
    #[must_use]
    pub const fn suffix_len(&self) -> usize {
        self.slots.len().saturating_sub(self.prefix_len)
    }
}

/// Native Metal 3.1 Qwen3 BI-12L inference engine with static scratchpad arena and tree-indexed
/// paged KV pool.
#[derive(Debug)]
pub struct MetalBi12lModel {
    ctx: MetalContext,
    pipes: Pipelines,
    weights: LoadedBi12lWeights,
    /// On-demand `Private` scratchpad arena (`12 MiB` when active; dropped to `None` on idle
    /// trim).
    arena: Option<ScratchArena>,
    /// On-demand unified `Private` KV pool (`48 MiB` when active; dropped to `None` on idle trim).
    kv_pool: Option<MetalBuffer>,
    /// Byte size of one layer's K (or V) slab inside `kv_pool`.
    kv_layer_bytes: usize,
    /// Reusable shared staging buffers (zero per-step allocation).
    token_ids_buf: MetalBuffer,
    rope_offsets_buf: MetalBuffer,
    write_slots_buf: MetalBuffer,
    slot_tables_buf: MetalBuffer,
    seq_lens_buf: MetalBuffer,
    gather_ids_buf: MetalBuffer,
    gather_out_buf: MetalBuffer,
    full_logits_buf: MetalBuffer,
    /// Shared staging buffer for FP16 hidden/embedding exchange (`[MAX_BATCH_ROWS, hidden_size]`).
    hidden_io_buf: MetalBuffer,
    /// Mounted hot-swappable Multi-LoRA adapters.
    loras: Vec<MetalLoraAdapter>,
    /// Currently cached prefix token IDs occupying physical slots `0..cached_prefix.len()`.
    cached_prefix: Vec<u32>,
    /// `LoRA` scales active when `cached_prefix` was prefilled.
    cached_lora_scales: Vec<f32>,
    /// Exact `log_softmax` over `vocab_size` after `cached_prefix`.
    next_token_log_probs: Vec<f32>,
    /// Next free physical slot for beam search nodes (`>= cached_prefix.len()`).
    next_beam_slot: usize,
    /// Monotonic epoch incremented whenever `reset_beam_pool` reclaims beam slots.
    pool_epoch: u64,
}

impl MetalBi12lModel {
    /// Loads a BI-12L model directory (`config.json` + `model.safetensors`) onto native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if GPU initialization, pipeline creation, weight loading, or buffer
    /// allocation fails.
    pub fn load_dir(model_dir: &Path) -> Result<Self> {
        let ctx = MetalContext::new()?;
        let pipes = Pipelines::load(&ctx)?;
        let weights = load_bi12l_weights(&ctx, model_dir)?;
        let cfg = &weights.config;

        let kv_layer_bytes = MAX_KV_SLOTS * cfg.num_key_value_heads * cfg.head_dim * 2;

        let token_ids_buf = ctx.alloc_buffer(MAX_BATCH_ROWS * 4, StorageMode::Shared)?;
        let rope_offsets_buf = ctx.alloc_buffer(MAX_BATCH_ROWS * 4, StorageMode::Shared)?;
        let write_slots_buf = ctx.alloc_buffer(MAX_BATCH_ROWS * 4, StorageMode::Shared)?;
        let slot_tables_buf =
            ctx.alloc_buffer(MAX_BATCH_ROWS * MAX_SEQ_LEN * 4, StorageMode::Shared)?;
        let seq_lens_buf = ctx.alloc_buffer(MAX_BATCH_ROWS * 4, StorageMode::Shared)?;
        let gather_ids_buf =
            ctx.alloc_buffer(MAX_BATCH_ROWS * MAX_GATHER_WIDTH * 4, StorageMode::Shared)?;
        let gather_out_buf =
            ctx.alloc_buffer(MAX_BATCH_ROWS * MAX_GATHER_WIDTH * 4, StorageMode::Shared)?;
        let full_logits_buf = ctx.alloc_buffer(cfg.vocab_size * 2, StorageMode::Shared)?;
        let hidden_io_buf =
            ctx.alloc_buffer(MAX_BATCH_ROWS * cfg.hidden_size * 2, StorageMode::Shared)?;

        Ok(Self {
            ctx,
            pipes,
            weights,
            arena: None,
            kv_pool: None,
            kv_layer_bytes,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            slot_tables_buf,
            seq_lens_buf,
            gather_ids_buf,
            gather_out_buf,
            full_logits_buf,
            hidden_io_buf,
            loras: Vec::new(),
            cached_prefix: Vec::new(),
            cached_lora_scales: Vec::new(),
            next_token_log_probs: Vec::new(),
            next_beam_slot: 0,
            pool_epoch: 1,
        })
    }

    /// Mounts a `.safetensors` Multi-LoRA sidecar adapter onto native Metal 3.1 unified memory.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if the adapter cannot be parsed or layer depth does not match.
    pub fn mount_lora_safetensors(&mut self, id: &str, path: &Path) -> Result<()> {
        let adapter =
            load_lora_adapter(&self.ctx, id, path, self.weights.config.num_hidden_layers)?;
        self.loras.retain(|existing| existing.id != id);
        self.loras.push(adapter);
        self.cached_prefix.clear();
        self.cached_lora_scales.clear();
        self.next_token_log_probs.clear();
        self.reset_beam_pool();
        Ok(())
    }

    /// Number of mounted Multi-LoRA adapters.
    #[must_use]
    pub const fn lora_count(&self) -> usize {
        self.loras.len()
    }

    /// Loads an optional EAGLE 1L/2L ghost-Tab draft head sharing this model's Metal context.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `eagle_ghost.safetensors` is missing or malformed.
    pub fn load_eagle_head(&self, model_dir: &Path) -> Result<MetalEagleHead> {
        MetalEagleHead::load_dir(&self.ctx, model_dir, &self.weights.config)
    }

    /// Returns the parsed model configuration.
    #[must_use]
    pub const fn config(&self) -> &MetalModelConfig {
        &self.weights.config
    }

    /// Returns the active Apple GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Returns total loaded weight bytes on GPU.
    #[must_use]
    pub const fn weight_bytes(&self) -> usize {
        self.weights.weight_bytes
    }

    /// Returns the cached next-token log-probabilities after the active prefix.
    #[must_use]
    pub fn next_token_log_probs(&self) -> &[f32] {
        &self.next_token_log_probs
    }

    /// Reclaims all non-prefix beam KV slots in O(1) before starting a fresh decode.
    pub const fn reset_beam_pool(&mut self) {
        self.next_beam_slot = self.cached_prefix.len();
        self.pool_epoch = self.pool_epoch.wrapping_add(1);
        if self.pool_epoch == 0 {
            self.pool_epoch = 1;
        }
    }

    /// Releases the `60 MiB` GPU-private working set (`kv_pool` + `ScratchArena`) back to macOS
    /// unified memory while idle and invalidates cached KV prefix state so the next keystroke
    /// reallocates cleanly on demand (`< 0.1 ms`).
    pub fn trim_memory(&mut self) {
        self.arena = None;
        self.kv_pool = None;
        self.cached_prefix.clear();
        self.cached_lora_scales.clear();
        self.next_token_log_probs.clear();
        self.reset_beam_pool();
    }

    fn ensure_working_memory(&mut self) -> Result<()> {
        if self.arena.is_none() {
            self.arena = Some(self.ctx.alloc_arena(SCRATCH_ARENA_BYTES)?);
        }
        if self.kv_pool.is_none() {
            let total = self.weights.config.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, StorageMode::Private)?);
        }
        Ok(())
    }

    fn arena_ref(&self) -> Result<&ScratchArena> {
        self.arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("scratch arena not initialized".to_owned()))
    }

    fn arena_mut(&mut self) -> Result<&mut ScratchArena> {
        self.arena
            .as_mut()
            .ok_or_else(|| MetalError::Execution("scratch arena not initialized".to_owned()))
    }

    fn kv_pool_ref(&self) -> Result<&MetalBuffer> {
        self.kv_pool
            .as_ref()
            .ok_or_else(|| MetalError::Execution("kv pool not initialized".to_owned()))
    }

    /// Number of remaining free physical beam slots in the paged KV pool.
    #[must_use]
    pub const fn free_beam_slots(&self) -> usize {
        MAX_KV_SLOTS.saturating_sub(self.next_beam_slot)
    }

    /// Returns a zero-copy root [`MetalBeamKv`] pointing at the currently cached prefix slots.
    ///
    /// Uses `pool_epoch == 0` to mark an immutable prefix-only handle so left-boundary token
    /// healing (`base_prefix` of length `L - 1`) stays valid even after extending to `prefix_ids`
    /// of length `L`.
    #[must_use]
    pub fn root_beam_kv(&self) -> MetalBeamKv {
        let plen = self.cached_prefix.len();
        let slots = (0..plen).map(|i| u32::try_from(i).unwrap_or(0)).collect();
        MetalBeamKv {
            slots,
            prefix_len: plen,
            pool_epoch: 0,
        }
    }

    /// Ensures `prefix_ids` is prefilled in physical KV slots `0..prefix_ids.len()` with no active
    /// `LoRA` scales and updates `next_token_log_probs` over `vocab_size`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if prefix length exceeds limits or Metal execution fails.
    pub fn ensure_prefix_cached(&mut self, prefix_ids: &[u32]) -> Result<()> {
        self.ensure_prefix_cached_with_scales(prefix_ids, &[])
    }

    /// Ensures `prefix_ids` is prefilled with the specified per-adapter `lora_scales` and updates
    /// `next_token_log_probs` over `vocab_size`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if prefix length exceeds limits or Metal execution fails.
    pub fn ensure_prefix_cached_with_scales(
        &mut self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<()> {
        if prefix_ids.is_empty() {
            return Ok(());
        }
        if prefix_ids.len() > MAX_SEQ_LEN / 2 {
            return Err(MetalError::InvalidArgs {
                kernel: "ensure_prefix_cached",
                reason: format!("prefix len {} exceeds limit", prefix_ids.len()),
            });
        }
        let scales_match = self.cached_lora_scales.len() == lora_scales.len()
            && self
                .cached_lora_scales
                .iter()
                .zip(lora_scales.iter())
                .all(|(a, b)| (a - b).abs() < 1e-4);
        if !scales_match {
            self.cached_prefix.clear();
            self.next_token_log_probs.clear();
        }
        let common = self
            .cached_prefix
            .iter()
            .zip(prefix_ids.iter())
            .take_while(|(a, b)| a == b)
            .count();

        if common == prefix_ids.len()
            && common == self.cached_prefix.len()
            && !self.next_token_log_probs.is_empty()
        {
            return Ok(());
        }

        let keep = if common == prefix_ids.len() {
            common.saturating_sub(1)
        } else {
            common
        };
        self.cached_prefix.truncate(keep);
        let delta = &prefix_ids[keep..];
        let m = delta.len();

        // Build causal slot tables for `delta`: row `i` sits at position `keep + i`, writes to
        // physical slot `keep + i`, and attends over slots `0..=(keep + i)`.
        let mut rope_offsets = Vec::with_capacity(m);
        let mut write_slots = Vec::with_capacity(m);
        let mut seq_lens = Vec::with_capacity(m);
        let max_seq_stride = keep + m;
        let mut slot_tables = vec![0u32; m * max_seq_stride];

        for i in 0..m {
            let pos = keep + i;
            let pos_u32 = u32::try_from(pos).unwrap_or(0);
            rope_offsets.push(pos_u32);
            write_slots.push(pos_u32);
            seq_lens.push(pos_u32 + 1);
            let row_base = i * max_seq_stride;
            for t in 0..=pos {
                slot_tables[row_base + t] = u32::try_from(t).unwrap_or(0);
            }
        }

        self.token_ids_buf.write_slice(delta)?;
        self.rope_offsets_buf.write_slice(&rope_offsets)?;
        self.write_slots_buf.write_slice(&write_slots)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;
        self.slot_tables_buf.write_slice(&slot_tables)?;

        self.encode_transformer_and_project_last(m, max_seq_stride, lora_scales)?;

        // Compute exact FP32 `log_softmax` over `vocab_size` from the final prefix logits.
        let raw_f16: Vec<f16> = self
            .full_logits_buf
            .read_vec(self.weights.config.vocab_size)?;
        let mut logits_f32 = Vec::with_capacity(raw_f16.len());
        let mut max_v = f32::NEG_INFINITY;
        for &h in &raw_f16 {
            let v = h.to_f32();
            if v > max_v {
                max_v = v;
            }
            logits_f32.push(v);
        }
        let sum_exp: f64 = logits_f32.iter().map(|&v| f64::from(v - max_v).exp()).sum();
        #[allow(clippy::cast_possible_truncation)]
        let log_z = max_v + (sum_exp.max(1e-30).ln() as f32);
        for v in &mut logits_f32 {
            *v -= log_z;
        }

        self.cached_prefix.extend_from_slice(delta);
        self.cached_lora_scales = lora_scales.to_vec();
        self.next_token_log_probs = logits_f32;
        self.reset_beam_pool();
        Ok(())
    }

    /// Advances `parents.len()` heterogeneous beams by one token each inside ONE Metal
    /// `CommandBatch` and returns `(gathered_log_probs [B * allowed.len()], child_kvs)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] on pool exhaustion, shape overflow, or GPU execution error.
    pub fn step_beams_gather_lps(
        &mut self,
        parents: &[&MetalBeamKv],
        next_tokens: &[u32],
        allowed_next_ids: &[u32],
        need_child_kvs: bool,
    ) -> Result<(Vec<f32>, Vec<MetalBeamKv>)> {
        self.step_beams_gather_lps_with_scales(
            parents,
            next_tokens,
            allowed_next_ids,
            &[],
            need_child_kvs,
        )
    }

    /// Advances `parents.len()` heterogeneous beams by one token each with active `lora_scales`
    /// inside ONE Metal `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] on pool exhaustion, shape overflow, or GPU execution error.
    pub fn step_beams_gather_lps_with_scales(
        &mut self,
        parents: &[&MetalBeamKv],
        next_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
        need_child_kvs: bool,
    ) -> Result<(Vec<f32>, Vec<MetalBeamKv>)> {
        let b = parents.len();
        let k = allowed_next_ids.len();
        if b == 0 || k == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if b != next_tokens.len() || b > MAX_BATCH_ROWS || k > MAX_GATHER_WIDTH {
            return Err(MetalError::InvalidArgs {
                kernel: "step_beams_gather_lps",
                reason: format!(
                    "invalid batch={b}, next_tokens={}, gather_k={k}",
                    next_tokens.len()
                ),
            });
        }

        // Reserve physical slots for new K/V vectors (permanent in beam pool when `need_child_kvs`,
        // or scratch tail slots when scoring closure tokens only).
        let scratch_base = MAX_KV_SLOTS - b;
        if need_child_kvs && self.next_beam_slot + b > scratch_base {
            return Err(MetalError::InvalidArgs {
                kernel: "step_beams_gather_lps",
                reason: format!(
                    "paged KV pool full ({} + {b} > {scratch_base})",
                    self.next_beam_slot
                ),
            });
        }

        let max_seq_stride = parents.iter().map(|p| p.slots.len() + 1).max().unwrap_or(1);
        if max_seq_stride > MAX_SEQ_LEN {
            return Err(MetalError::InvalidArgs {
                kernel: "step_beams_gather_lps",
                reason: format!("beam seq_len {max_seq_stride} exceeds {MAX_SEQ_LEN}"),
            });
        }

        let mut rope_offsets = Vec::with_capacity(b);
        let mut write_slots = Vec::with_capacity(b);
        let mut seq_lens = Vec::with_capacity(b);
        let mut slot_tables = vec![0u32; b * max_seq_stride];
        let mut child_kvs = Vec::with_capacity(if need_child_kvs { b } else { 0 });

        for (i, parent) in parents.iter().enumerate() {
            if parent.pool_epoch == 0 {
                if parent.slots.len() > self.cached_prefix.len() {
                    return Err(MetalError::InvalidArgs {
                        kernel: "step_beams_gather_lps",
                        reason: "prefix MetalBeamKv exceeds active cached_prefix".to_owned(),
                    });
                }
            } else if parent.pool_epoch != self.pool_epoch {
                return Err(MetalError::InvalidArgs {
                    kernel: "step_beams_gather_lps",
                    reason: "stale MetalBeamKv from previous pool epoch".to_owned(),
                });
            }
            let slot_usize = if need_child_kvs {
                let s = self.next_beam_slot;
                self.next_beam_slot += 1;
                s
            } else {
                scratch_base + i
            };
            let slot_u32 = u32::try_from(slot_usize).unwrap_or(0);
            let old_len = parent.slots.len();
            rope_offsets.push(u32::try_from(old_len).unwrap_or(0));
            write_slots.push(slot_u32);
            seq_lens.push(u32::try_from(old_len + 1).unwrap_or(1));

            let row_base = i * max_seq_stride;
            slot_tables[row_base..row_base + old_len].copy_from_slice(&parent.slots);
            slot_tables[row_base + old_len] = slot_u32;

            if need_child_kvs {
                let mut child_slots = Vec::with_capacity(old_len + 1);
                child_slots.extend_from_slice(&parent.slots);
                child_slots.push(slot_u32);
                child_kvs.push(MetalBeamKv {
                    slots: child_slots,
                    prefix_len: parent.prefix_len,
                    pool_epoch: self.pool_epoch,
                });
            }
        }

        self.token_ids_buf.write_slice(next_tokens)?;
        self.rope_offsets_buf.write_slice(&rope_offsets)?;
        self.write_slots_buf.write_slice(&write_slots)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;
        self.slot_tables_buf.write_slice(&slot_tables)?;
        self.gather_ids_buf.write_slice(allowed_next_ids)?;

        self.encode_transformer_and_snlm_gather(b, max_seq_stride, k, false, lora_scales)?;
        let out_lps: Vec<f32> = self.gather_out_buf.read_vec(b * k)?;
        Ok((out_lps, child_kvs))
    }

    /// Scores full tokenized candidates conditioned on the already-cached prefix in ONE batched
    /// GPU `CommandBatch`, matching `MlxTransformer::score_candidates_with_closure`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if batch limits are exceeded or GPU execution fails.
    pub fn score_candidates_with_closure(
        &mut self,
        cands: &[Vec<u32>],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>> {
        self.score_candidates_with_closure_and_scales(cands, &[], closure_token_ids, closure_weight)
    }

    /// Scores full tokenized candidates conditioned on the already-cached prefix with active
    /// `lora_scales` in ONE batched GPU `CommandBatch`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if batch limits are exceeded or GPU execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn score_candidates_with_closure_and_scales(
        &mut self,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>> {
        if cands.is_empty() || self.next_token_log_probs.is_empty() {
            return Ok(vec![0.0; cands.len()]);
        }
        let use_closure = !closure_token_ids.is_empty() && closure_weight > 0.0;
        let gather_width = 1 + if use_closure {
            closure_token_ids.len()
        } else {
            0
        };
        let mut results = vec![0.0_f32; cands.len()];

        // Flatten only the active token positions across all candidates (zero padding waste!).
        let plen = self.cached_prefix.len();
        let mut flat_tokens: Vec<u32> = Vec::new();
        let mut rope_offsets: Vec<u32> = Vec::new();
        let mut write_slots: Vec<u32> = Vec::new();
        let mut seq_lens: Vec<u32> = Vec::new();
        let mut per_row_gather: Vec<u32> = Vec::new();
        let mut cand_row_ranges: Vec<(usize, usize, usize)> = Vec::new(); // (cand_idx, start_row, active_steps)

        let mut max_seq_stride = plen + 1;
        for (c_idx, cand_ids) in cands.iter().enumerate() {
            if cand_ids.is_empty() {
                continue;
            }
            let first_idx = (cand_ids[0] as usize).min(self.next_token_log_probs.len() - 1);
            results[c_idx] = self.next_token_log_probs[first_idx];
            let active_steps = if use_closure {
                cand_ids.len()
            } else {
                cand_ids.len().saturating_sub(1)
            };
            if active_steps == 0 {
                continue;
            }
            if flat_tokens.len() + active_steps > MAX_BATCH_ROWS {
                break;
            }
            max_seq_stride = max_seq_stride.max(plen + active_steps);
            let start_row = flat_tokens.len();
            cand_row_ranges.push((c_idx, start_row, active_steps));
            for s in 0..active_steps {
                flat_tokens.push(cand_ids[s]);
                rope_offsets.push(u32::try_from(plen + s).unwrap_or(0));
                seq_lens.push(u32::try_from(plen + s + 1).unwrap_or(1));
                let next_tok = if s + 1 < cand_ids.len() {
                    cand_ids[s + 1]
                } else {
                    0
                };
                per_row_gather.push(next_tok);
                if use_closure {
                    per_row_gather.extend_from_slice(closure_token_ids);
                }
            }
        }

        let m = flat_tokens.len();
        if m == 0 {
            return Ok(results);
        }

        // Use top end of KV pool as scratch slots (preserving `0..self.next_beam_slot`!).
        let scratch_base = MAX_KV_SLOTS.saturating_sub(m);
        if scratch_base < self.cached_prefix.len() {
            return Err(MetalError::InvalidArgs {
                kernel: "score_candidates_with_closure",
                reason: "insufficient scratch KV slots for candidate batch".to_owned(),
            });
        }
        let mut slot_tables = vec![0u32; m * max_seq_stride];
        for &(_c_idx, start_row, active_steps) in &cand_row_ranges {
            for s in 0..active_steps {
                let row = start_row + s;
                let wslot = u32::try_from(scratch_base + row).unwrap_or(0);
                write_slots.push(wslot);
                let base = row * max_seq_stride;
                for t in 0..plen {
                    slot_tables[base + t] = u32::try_from(t).unwrap_or(0);
                }
                for prev_s in 0..=s {
                    slot_tables[base + plen + prev_s] =
                        u32::try_from(scratch_base + start_row + prev_s).unwrap_or(0);
                }
            }
        }

        self.token_ids_buf.write_slice(&flat_tokens)?;
        self.rope_offsets_buf.write_slice(&rope_offsets)?;
        self.write_slots_buf.write_slice(&write_slots)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;
        self.slot_tables_buf.write_slice(&slot_tables)?;
        self.gather_ids_buf.write_slice(&per_row_gather)?;

        self.encode_transformer_and_snlm_gather(
            m,
            max_seq_stride,
            gather_width,
            true,
            lora_scales,
        )?;
        let out_lps: Vec<f32> = self.gather_out_buf.read_vec(m * gather_width)?;

        for &(c_idx, start_row, active_steps) in &cand_row_ranges {
            let cand_len = cands[c_idx].len();
            for s in 0..cand_len.saturating_sub(1) {
                let row = start_row + s;
                results[c_idx] += out_lps[row * gather_width];
            }
            if use_closure && active_steps >= 1 {
                let last_row = start_row + active_steps - 1;
                let p_base = last_row * gather_width + 1;
                let p_slice = &out_lps[p_base..p_base + closure_token_ids.len()];
                let max_lp = p_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                if max_lp.is_finite() {
                    let sum_exp: f32 = p_slice.iter().map(|&x| (x - max_lp).exp()).sum();
                    let closure_lp = (max_lp + sum_exp.max(1e-12).ln()).clamp(-9.5, 0.0);
                    results[c_idx] += closure_weight * closure_lp;
                }
            }
        }

        Ok(results)
    }

    /// Looks up 8-bit group-quantized token embeddings `[token_ids.len(), hidden_size]` as FP16
    /// (used by [`crate::MetalLoraRouterHead`]).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] on shape overflow or Metal dispatch failure.
    pub fn embed_tokens_f16(&mut self, token_ids: &[u32]) -> Result<Vec<f16>> {
        let m = token_ids.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_BATCH_ROWS {
            return Err(MetalError::InvalidArgs {
                kernel: "embed_tokens_f16",
                reason: format!("batch {m} exceeds {MAX_BATCH_ROWS}"),
            });
        }
        self.token_ids_buf.write_slice(token_ids)?;
        let cfg = &self.weights.config;
        let wa = &self.weights.weight_arena;
        let emb_p = EmbedParams {
            m: u32::try_from(m).unwrap_or(0),
            hidden: u32::try_from(cfg.hidden_size).unwrap_or(0),
            g: self.weights.embed_tokens.group_size,
            vocab_size: u32::try_from(cfg.vocab_size).unwrap_or(0),
        };
        let mut batch = self.ctx.begin_batch()?;
        batch.set_pipeline(&self.pipes.embed_q8)?;
        batch.set_buffer(0, self.token_ids_buf.view())?;
        batch.set_buffer(1, self.weights.embed_tokens.w_q.view(wa)?)?;
        batch.set_buffer(2, self.weights.embed_tokens.scales.view(wa)?)?;
        batch.set_buffer(3, self.weights.embed_tokens.biases.view(wa)?)?;
        batch.set_buffer(4, self.hidden_io_buf.view())?;
        batch.set_bytes(5, &emb_p)?;
        batch.dispatch_threads((cfg.hidden_size, m, 1), (64.min(cfg.hidden_size), 1, 1))?;
        batch.commit_and_wait()?;
        self.hidden_io_buf.read_vec(m * cfg.hidden_size)
    }

    /// Runs a standalone causal forward pass over `token_ids` using scratch tail KV slots
    /// (preserving the active Route A prefix cache) and returns all final `RMSNorm` hidden states
    /// `[token_ids.len(), hidden_size]` as FP16 (feeds `SmartPunctHead` + `MetalEagleHead`).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if sequence length exceeds limits or Metal execution fails.
    pub fn forward_hidden_sequence(&mut self, token_ids: &[u32]) -> Result<Vec<f16>> {
        let m = token_ids.len();
        if m == 0 {
            return Ok(Vec::new());
        }
        if m > MAX_BATCH_ROWS || m > MAX_SEQ_LEN {
            return Err(MetalError::InvalidArgs {
                kernel: "forward_hidden_sequence",
                reason: format!("seq len {m} exceeds limit"),
            });
        }
        let scratch_base = MAX_KV_SLOTS.saturating_sub(m);
        let mut rope_offsets = Vec::with_capacity(m);
        let mut write_slots = Vec::with_capacity(m);
        let mut seq_lens = Vec::with_capacity(m);
        let mut slot_tables = vec![0u32; m * m];
        for i in 0..m {
            rope_offsets.push(u32::try_from(i).unwrap_or(0));
            write_slots.push(u32::try_from(scratch_base + i).unwrap_or(0));
            seq_lens.push(u32::try_from(i + 1).unwrap_or(1));
            for t in 0..=i {
                slot_tables[i * m + t] = u32::try_from(scratch_base + t).unwrap_or(0);
            }
        }
        self.token_ids_buf.write_slice(token_ids)?;
        self.rope_offsets_buf.write_slice(&rope_offsets)?;
        self.write_slots_buf.write_slice(&write_slots)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;
        self.slot_tables_buf.write_slice(&slot_tables)?;

        self.pipes.ensure_qmm_4b(&self.ctx, m)?;
        self.pipes.ensure_aux_pipes(&self.ctx)?;
        self.ensure_working_memory()?;
        self.arena_mut()?.reset();
        let slots = self.reserve_scratch_slots(m, false)?;
        let mut batch = self.ctx.begin_batch()?;
        self.encode_backbone(&mut batch, m, m, &slots, &[])?;

        let copy_pipe =
            self.pipes.copy_f16.as_ref().ok_or_else(|| {
                MetalError::Execution("copy_f16 pipeline not initialized".to_owned())
            })?;
        let count = m * self.weights.config.hidden_size;
        let count_u32 = u32::try_from(count).unwrap_or(0);
        batch.set_pipeline(copy_pipe)?;
        batch.set_buffer(0, self.arena_ref()?.view_slot(slots.normed)?)?;
        batch.set_buffer(1, self.hidden_io_buf.view())?;
        batch.set_bytes(2, &count_u32)?;
        batch.dispatch_threads((count, 1, 1), (128.min(count), 1, 1))?;
        batch.commit_and_wait()?;
        self.hidden_io_buf.read_vec(count)
    }

    /// Projects a single normalized hidden vector `h_f16 [hidden_size]` through the tied 8-bit
    /// `embed_tokens` LM head and returns `(argmax_token_id, softmax_probability)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if vector length mismatches or GPU execution fails.
    #[allow(clippy::cast_possible_truncation)]
    pub fn lm_head_top1_from_hidden(&mut self, h_f16: &[f16]) -> Result<(u32, f32)> {
        let cfg = &self.weights.config;
        if h_f16.len() != cfg.hidden_size {
            return Err(MetalError::InvalidArgs {
                kernel: "lm_head_top1_from_hidden",
                reason: format!("expected {} dims, got {}", cfg.hidden_size, h_f16.len()),
            });
        }
        self.hidden_io_buf.write_slice(h_f16)?;
        let mut batch = self.ctx.begin_batch()?;
        let in_view = self.hidden_io_buf.slice(0, cfg.hidden_size * 2)?;
        self.encode_quant_matmul(
            &mut batch,
            in_view,
            &self.weights.weight_arena,
            &self.weights.embed_tokens,
            self.full_logits_buf.view(),
            1,
            false,
            false,
        )?;
        batch.commit_and_wait()?;

        let raw_f16: Vec<f16> = self.full_logits_buf.read_vec(cfg.vocab_size)?;
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &h) in raw_f16.iter().enumerate() {
            let v = h.to_f32();
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let sum_exp: f64 = raw_f16
            .iter()
            .map(|&h| f64::from(h.to_f32() - best_v).exp())
            .sum();
        let prob = if sum_exp > 0.0 && sum_exp.is_finite() {
            (1.0 / sum_exp) as f32
        } else {
            0.0
        };
        Ok((u32::try_from(best_i).unwrap_or(0), prob))
    }

    /// Advances a native Metal 3.1 [`MetalEagleHead`] by `tok_ids.len()` steps starting at
    /// `kv_offset`, fusing `h_step [m, D]` + `embed(tok_ids) [m, D]` in ONE `CommandBatch` and
    /// returning the final-position `out_norm` hidden state `[D]`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] on shape/capacity overflow or Metal execution error.
    #[allow(clippy::too_many_lines)]
    pub fn step_eagle_draft(
        &mut self,
        eagle: &MetalEagleHead,
        h_step: &[f16],
        tok_ids: &[u32],
        kv_offset: usize,
    ) -> Result<Vec<f16>> {
        let m = tok_ids.len();
        let d = eagle.hidden_size;
        if m == 0 || h_step.len() != m * d || kv_offset + m > EAGLE_MAX_SEQ {
            return Err(MetalError::InvalidArgs {
                kernel: "step_eagle_draft",
                reason: format!(
                    "invalid eagle step m={m}, h_len={}, kv_offset={kv_offset}",
                    h_step.len()
                ),
            });
        }

        let max_seq_stride = kv_offset + m;
        let mut rope_offsets = Vec::with_capacity(m);
        let mut write_slots = Vec::with_capacity(m);
        let mut seq_lens = Vec::with_capacity(m);
        let mut slot_tables = vec![0u32; m * max_seq_stride];
        for i in 0..m {
            let pos = kv_offset + i;
            let pos_u32 = u32::try_from(pos).unwrap_or(0);
            rope_offsets.push(pos_u32);
            write_slots.push(pos_u32);
            seq_lens.push(pos_u32 + 1);
            for t in 0..=pos {
                slot_tables[i * max_seq_stride + t] = u32::try_from(t).unwrap_or(0);
            }
        }
        self.token_ids_buf.write_slice(tok_ids)?;
        self.hidden_io_buf.write_slice(h_step)?;
        self.rope_offsets_buf.write_slice(&rope_offsets)?;
        self.write_slots_buf.write_slice(&write_slots)?;
        self.seq_lens_buf.write_slice(&seq_lens)?;
        self.slot_tables_buf.write_slice(&slot_tables)?;

        self.pipes.ensure_qmm_4b(&self.ctx, m)?;
        self.pipes.ensure_aux_pipes(&self.ctx)?;
        self.ensure_working_memory()?;
        let q_dim = eagle.num_attention_heads * eagle.head_dim;
        let kv_dim = eagle.num_key_value_heads * eagle.head_dim;
        let (s_tok_emb, s_fused, s_hidden, s_normed, s_qkv, s_q_rot, s_attn, s_gate_up) = {
            let arena = self.arena_mut()?;
            arena.reset();
            (
                arena.alloc_slot(m * d * 2)?,
                arena.alloc_slot(m * d * 2 * 2)?,
                arena.alloc_slot(m * d * 2)?,
                arena.alloc_slot(m * d * 2)?,
                arena.alloc_slot(m * (q_dim + 2 * kv_dim) * 2)?,
                arena.alloc_slot(m * q_dim * 2)?,
                arena.alloc_slot(m * q_dim * 2)?,
                arena.alloc_slot(m * eagle.inter_size * 2)?,
            )
        };

        let arena = self.arena_ref()?;
        let v_tok_emb = arena.view_slot(s_tok_emb)?;
        let v_fused = arena.view_slot(s_fused)?;
        let v_hidden = arena.view_slot(s_hidden)?;
        let v_normed = arena.view_slot(s_normed)?;
        let v_qkv = arena.view_slot(s_qkv)?;
        let v_q_rot = arena.view_slot(s_q_rot)?;
        let v_attn = arena.view_slot(s_attn)?;
        let v_gate_up = arena.view_slot(s_gate_up)?;

        let m_u32 = u32::try_from(m).unwrap_or(0);
        let d_u32 = u32::try_from(d).unwrap_or(0);
        let n_heads_u32 = u32::try_from(eagle.num_attention_heads).unwrap_or(0);
        let n_kv_u32 = u32::try_from(eagle.num_key_value_heads).unwrap_or(0);
        let head_dim_u32 = u32::try_from(eagle.head_dim).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0_f32 / (eagle.head_dim as f32).sqrt();

        let wa_base = &self.weights.weight_arena;
        let wa_e = &eagle.weight_arena;
        let mut batch = self.ctx.begin_batch()?;

        // 1. Lookup shifted token embeddings from backbone's tied 8-bit `embed_tokens`
        let emb_p = EmbedParams {
            m: m_u32,
            hidden: d_u32,
            g: self.weights.embed_tokens.group_size,
            vocab_size: u32::try_from(self.weights.config.vocab_size).unwrap_or(0),
        };
        batch.set_pipeline(&self.pipes.embed_q8)?;
        batch.set_buffer(0, self.token_ids_buf.view())?;
        batch.set_buffer(1, self.weights.embed_tokens.w_q.view(wa_base)?)?;
        batch.set_buffer(2, self.weights.embed_tokens.scales.view(wa_base)?)?;
        batch.set_buffer(3, self.weights.embed_tokens.biases.view(wa_base)?)?;
        batch.set_buffer(4, v_tok_emb)?;
        batch.set_bytes(5, &emb_p)?;
        batch.dispatch_threads((d, m, 1), (64.min(d), 1, 1))?;

        // 2. Concatenate `[h_step, tok_emb]` -> `[m, 2*D]` and project through `eagle.fc`
        let concat_pipe = self.pipes.concat_pair_f16.as_ref().ok_or_else(|| {
            MetalError::Execution("concat_pair_f16 pipeline not initialized".to_owned())
        })?;
        let concat_p = SwiGluParams {
            m: m_u32,
            inter: d_u32,
        };
        batch.set_pipeline(concat_pipe)?;
        batch.set_buffer(0, self.hidden_io_buf.view())?;
        batch.set_buffer(1, v_tok_emb)?;
        batch.set_buffer(2, v_fused)?;
        batch.set_bytes(3, &concat_p)?;
        batch.dispatch_threads((d, m, 1), (64.min(d), 1, 1))?;

        self.encode_quant_matmul(
            &mut batch, v_fused, wa_e, &eagle.fc, v_hidden, m, false, false,
        )?;

        // 3. EAGLE Qwen3 layers (1L or 2L)
        let norm_p = NormParams {
            m: m_u32,
            d: d_u32,
            eps: eagle.rms_norm_eps,
        };
        let qk_p = QkRopeParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            eps: eagle.rms_norm_eps,
            rope_theta: eagle.rope_theta,
            has_qk_norm: 1,
        };
        let attn_p = PagedAttnParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            max_seq_stride: u32::try_from(max_seq_stride).unwrap_or(1),
            scale: attn_scale,
        };

        for (l_idx, layer) in eagle.layers.iter().enumerate() {
            let k_view = eagle
                .kv_pool
                .slice(l_idx * 2 * eagle.kv_layer_bytes, eagle.kv_layer_bytes)?;
            let v_view = eagle
                .kv_pool
                .slice((l_idx * 2 + 1) * eagle.kv_layer_bytes, eagle.kv_layer_bytes)?;

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.input_norm.view(wa_e)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            self.encode_quant_matmul(
                &mut batch,
                v_normed,
                wa_e,
                &layer.qkv_proj,
                v_qkv,
                m,
                false,
                false,
            )?;

            batch.set_pipeline(&self.pipes.qk_rope_scatter)?;
            batch.set_buffer(0, v_qkv)?;
            batch.set_buffer(1, layer.q_norm.view(wa_e)?)?;
            batch.set_buffer(2, layer.k_norm.view(wa_e)?)?;
            batch.set_buffer(3, self.rope_offsets_buf.view())?;
            batch.set_buffer(4, self.write_slots_buf.view())?;
            batch.set_buffer(5, v_q_rot)?;
            batch.set_buffer(6, k_view)?;
            batch.set_buffer(7, v_view)?;
            batch.set_bytes(8, &qk_p)?;
            batch.dispatch_threadgroups(
                (eagle.num_attention_heads + eagle.num_key_value_heads, m, 1),
                (eagle.head_dim / 2, 1, 1),
            )?;

            batch.set_pipeline(&self.pipes.paged_attn)?;
            batch.set_buffer(0, v_q_rot)?;
            batch.set_buffer(1, k_view)?;
            batch.set_buffer(2, v_view)?;
            batch.set_buffer(3, self.slot_tables_buf.view())?;
            batch.set_buffer(4, self.seq_lens_buf.view())?;
            batch.set_buffer(5, v_attn)?;
            batch.set_bytes(6, &attn_p)?;
            batch.dispatch_threadgroups((eagle.num_attention_heads, m, 1), (32, 1, 1))?;

            self.encode_quant_matmul(
                &mut batch,
                v_attn,
                wa_e,
                &layer.o_proj,
                v_hidden,
                m,
                true,
                false,
            )?;

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.post_attn_norm.view(wa_e)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            self.encode_quant_matmul(
                &mut batch,
                v_normed,
                wa_e,
                &layer.gate_up_proj,
                v_gate_up,
                m,
                false,
                true,
            )?;
            self.encode_quant_matmul(
                &mut batch,
                v_gate_up,
                wa_e,
                &layer.down_proj,
                v_hidden,
                m,
                true,
                false,
            )?;
        }

        // 4. Final `eagle.out_norm` on the last row -> copy to `hidden_io_buf[0..D]`
        let last_off = (m - 1) * d * 2;
        let last_hidden = self
            .arena_ref()?
            .view_slot((s_hidden.0 + last_off, d * 2))?;
        let last_norm_p = NormParams {
            m: 1,
            d: d_u32,
            eps: eagle.rms_norm_eps,
        };
        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, last_hidden)?;
        batch.set_buffer(1, eagle.out_norm.view(wa_e)?)?;
        batch.set_buffer(2, self.hidden_io_buf.view())?;
        batch.set_bytes(3, &last_norm_p)?;
        batch.dispatch_threadgroups((1, 1, 1), (32, 1, 1))?;

        batch.commit_and_wait()?;
        self.hidden_io_buf.read_vec(d)
    }

    fn has_active_lora(&self, lora_scales: &[f32]) -> bool {
        !self.loras.is_empty()
            && self
                .loras
                .iter()
                .enumerate()
                .any(|(i, _)| lora_scales.get(i).copied().unwrap_or(0.0).abs() > 1e-4)
    }

    /// Runs the full 12-layer Qwen3 backbone + final `RMSNorm` + full-vocab LM-head projection on
    /// the last row (`m - 1`) in ONE `CommandBatch`.
    fn encode_transformer_and_project_last(
        &mut self,
        m: usize,
        max_seq_stride: usize,
        lora_scales: &[f32],
    ) -> Result<()> {
        let cfg = self.weights.config.clone();
        let active_lora = self.has_active_lora(lora_scales);
        self.pipes.ensure_qmm_4b(&self.ctx, m)?;
        self.pipes.ensure_qmm_8b(&self.ctx, 1)?;
        if active_lora {
            self.pipes.ensure_lora_pipes(&self.ctx)?;
        }
        self.ensure_working_memory()?;
        self.arena_mut()?.reset();
        let slots = self.reserve_scratch_slots(m, active_lora)?;
        let mut batch = self.ctx.begin_batch()?;

        self.encode_backbone(&mut batch, m, max_seq_stride, &slots, lora_scales)?;

        // Project ONLY the final row (`m - 1`) of `normed` through tied 8-bit `embed_tokens`!
        let last_row_off = (m - 1) * cfg.hidden_size * 2;
        let last_norm = self
            .arena_ref()?
            .view_slot((slots.normed.0 + last_row_off, cfg.hidden_size * 2))?;
        self.encode_quant_matmul(
            &mut batch,
            last_norm,
            &self.weights.weight_arena,
            &self.weights.embed_tokens,
            self.full_logits_buf.view(),
            1,
            false,
            false,
        )?;

        batch.commit_and_wait()
    }

    /// Runs the full 12-layer Qwen3 backbone + final `RMSNorm` + SNLM sparse 8-bit gather for all
    /// `m` rows in ONE `CommandBatch`.
    fn encode_transformer_and_snlm_gather(
        &mut self,
        m: usize,
        max_seq_stride: usize,
        gather_k: usize,
        per_row_ids: bool,
        lora_scales: &[f32],
    ) -> Result<()> {
        let cfg = self.weights.config.clone();
        let log_z = cfg.snlm_log_z.ok_or_else(|| {
            MetalError::Weights("native Metal POC requires SNLM model with `snlm_log_z`".to_owned())
        })?;
        let active_lora = self.has_active_lora(lora_scales);
        self.pipes.ensure_qmm_4b(&self.ctx, m)?;
        if active_lora {
            self.pipes.ensure_lora_pipes(&self.ctx)?;
        }
        self.ensure_working_memory()?;
        self.arena_mut()?.reset();
        let slots = self.reserve_scratch_slots(m, active_lora)?;
        let mut batch = self.ctx.begin_batch()?;

        self.encode_backbone(&mut batch, m, max_seq_stride, &slots, lora_scales)?;

        let params = SnlmGatherParams {
            m: u32::try_from(m).unwrap_or(0),
            k: u32::try_from(gather_k).unwrap_or(0),
            hidden: u32::try_from(cfg.hidden_size).unwrap_or(0),
            g: self.weights.embed_tokens.group_size,
            per_row_ids: u32::from(per_row_ids),
            vocab_size: u32::try_from(cfg.vocab_size).unwrap_or(0),
            log_z,
        };
        let wa = &self.weights.weight_arena;
        batch.set_pipeline(&self.pipes.snlm_gather_q8)?;
        batch.set_buffer(0, self.arena_ref()?.view_slot(slots.normed)?)?;
        batch.set_buffer(1, self.gather_ids_buf.view())?;
        batch.set_buffer(2, self.weights.embed_tokens.w_q.view(wa)?)?;
        batch.set_buffer(3, self.weights.embed_tokens.scales.view(wa)?)?;
        batch.set_buffer(4, self.weights.embed_tokens.biases.view(wa)?)?;
        batch.set_buffer(5, self.gather_out_buf.view())?;
        batch.set_bytes(6, &params)?;
        batch.dispatch_threadgroups((gather_k, m, 1), (32, 1, 1))?;

        batch.commit_and_wait()
    }

    fn reserve_scratch_slots(&mut self, m: usize, need_lora: bool) -> Result<ScratchSlots> {
        let h = self.weights.config.hidden_size;
        let inter = self.weights.config.intermediate_size;
        let q_dim = self.weights.config.num_attention_heads * self.weights.config.head_dim;
        let kv_dim = self.weights.config.num_key_value_heads * self.weights.config.head_dim;
        let arena = self.arena_mut()?;
        let gate_up_raw = if need_lora {
            Some(arena.alloc_slot(m * inter * 2 * 2)?)
        } else {
            None
        };
        let lora_low = if need_lora {
            // Up to rank 64 per adapter (`m * 64 * 4 B <= 64 KiB` for m = 256).
            Some(arena.alloc_slot(m * 64 * 4)?)
        } else {
            None
        };
        Ok(ScratchSlots {
            hidden: arena.alloc_slot(m * h * 2)?,
            normed: arena.alloc_slot(m * h * 2)?,
            qkv: arena.alloc_slot(m * (q_dim + 2 * kv_dim) * 2)?,
            q_rot: arena.alloc_slot(m * q_dim * 2)?,
            attn_out: arena.alloc_slot(m * q_dim * 2)?,
            gate_up: arena.alloc_slot(m * inter * 2)?,
            gate_up_raw,
            lora_low,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_pair(
        &self,
        batch: &mut CommandBatch,
        input: BufferView<'_>,
        lora_arena: &MetalBuffer,
        pair: MetalLoraPair,
        lora_low: BufferView<'_>,
        output: BufferView<'_>,
        m: usize,
        scale: f32,
        out_row_stride: u32,
        col_offset: u32,
        col_stride: u32,
    ) -> Result<()> {
        let down_pipe = self.pipes.lora_down.as_ref().ok_or_else(|| {
            MetalError::Execution("lora_down pipeline not initialized".to_owned())
        })?;
        let up_pipe = self.pipes.lora_up_add.as_ref().ok_or_else(|| {
            MetalError::Execution("lora_up_add pipeline not initialized".to_owned())
        })?;
        let m_u32 = u32::try_from(m).unwrap_or(0);
        let down_p = LoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale,
        };
        batch.set_pipeline(down_pipe)?;
        batch.set_buffer(0, input)?;
        batch.set_buffer(1, pair.a_mat.view(lora_arena)?)?;
        batch.set_buffer(2, lora_low)?;
        batch.set_bytes(3, &down_p)?;
        batch.dispatch_threadgroups((pair.rank as usize, m, 1), (32, 1, 1))?;

        let up_p = LoraUpAddParams {
            m: m_u32,
            n: pair.out_dim,
            r: pair.rank,
            out_row_stride,
            col_offset,
            col_stride,
        };
        batch.set_pipeline(up_pipe)?;
        batch.set_buffer(0, lora_low)?;
        batch.set_buffer(1, pair.b_mat.view(lora_arena)?)?;
        batch.set_buffer(2, output)?;
        batch.set_bytes(3, &up_p)?;
        let n_usize = pair.out_dim as usize;
        batch.dispatch_threads((n_usize, m, 1), (64.min(n_usize), 1, 1))
    }

    #[allow(clippy::too_many_lines)]
    fn encode_backbone(
        &self,
        batch: &mut CommandBatch,
        m: usize,
        max_seq_stride: usize,
        slots: &ScratchSlots,
        lora_scales: &[f32],
    ) -> Result<()> {
        let cfg = &self.weights.config;
        let m_u32 = u32::try_from(m).unwrap_or(0);
        let h_u32 = u32::try_from(cfg.hidden_size).unwrap_or(0);
        let n_heads_u32 = u32::try_from(cfg.num_attention_heads).unwrap_or(0);
        let n_kv_u32 = u32::try_from(cfg.num_key_value_heads).unwrap_or(0);
        let head_dim_u32 = u32::try_from(cfg.head_dim).unwrap_or(0);
        let q_dim_u32 = n_heads_u32 * head_dim_u32;
        let kv_dim_u32 = n_kv_u32 * head_dim_u32;
        let qkv_stride_u32 = q_dim_u32 + 2 * kv_dim_u32;
        let inter_u32 = u32::try_from(cfg.intermediate_size).unwrap_or(0);
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0_f32 / (cfg.head_dim as f32).sqrt();

        let arena = self.arena_ref()?;
        let kv_pool = self.kv_pool_ref()?;
        let v_hidden = arena.view_slot(slots.hidden)?;
        let v_normed = arena.view_slot(slots.normed)?;
        let v_qkv = arena.view_slot(slots.qkv)?;
        let v_q_rot = arena.view_slot(slots.q_rot)?;
        let v_attn = arena.view_slot(slots.attn_out)?;
        let v_gate_up = arena.view_slot(slots.gate_up)?;
        let v_gate_up_raw = slots.gate_up_raw.map(|s| arena.view_slot(s)).transpose()?;
        let v_lora_low = slots.lora_low.map(|s| arena.view_slot(s)).transpose()?;

        let active_loras: Vec<(usize, f32)> = self
            .loras
            .iter()
            .enumerate()
            .filter_map(|(i, _)| {
                let s = lora_scales.get(i).copied().unwrap_or(0.0);
                (s.abs() > 1e-4).then_some((i, s))
            })
            .collect();

        let wa = &self.weights.weight_arena;

        // 1. Embedding lookup (`embed_tokens` 8-bit group-64) -> `hidden`
        let emb_p = EmbedParams {
            m: m_u32,
            hidden: h_u32,
            g: self.weights.embed_tokens.group_size,
            vocab_size: u32::try_from(cfg.vocab_size).unwrap_or(0),
        };
        batch.set_pipeline(&self.pipes.embed_q8)?;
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
        let qk_p = QkRopeParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            eps: cfg.rms_norm_eps,
            rope_theta: cfg.rope_theta,
            has_qk_norm: 1,
        };
        let attn_p = PagedAttnParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            max_seq_stride: u32::try_from(max_seq_stride).unwrap_or(1),
            scale: attn_scale,
        };

        // 2. All 12 Transformer layers inside the same single encoder (7 dispatches/layer)!
        for (l_idx, layer) in self.weights.layers.iter().enumerate() {
            let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
            let v_view =
                kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;

            // 2a. Zero-barrier 1-SG Input RMSNorm -> `normed`
            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.input_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            // 2b. Fused QKV projection -> `qkv` (+ optional Multi-LoRA deltas)
            self.encode_quant_matmul(batch, v_normed, wa, &layer.qkv_proj, v_qkv, m, false, false)?;
            if let Some(low_buf) = v_lora_low {
                for &(a_idx, scale) in &active_loras {
                    let adapter = &self.loras[a_idx];
                    let ll = &adapter.layers[l_idx];
                    if let Some(pair) = ll.q {
                        self.encode_lora_pair(
                            batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            v_qkv,
                            m,
                            scale,
                            qkv_stride_u32,
                            0,
                            1,
                        )?;
                    }
                    if let Some(pair) = ll.k {
                        self.encode_lora_pair(
                            batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            v_qkv,
                            m,
                            scale,
                            qkv_stride_u32,
                            q_dim_u32,
                            1,
                        )?;
                    }
                    if let Some(pair) = ll.v {
                        self.encode_lora_pair(
                            batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            v_qkv,
                            m,
                            scale,
                            qkv_stride_u32,
                            q_dim_u32 + kv_dim_u32,
                            1,
                        )?;
                    }
                }
            }

            // 2c. Fused QK-Norm + Neox RoPE + in-place KV pool scatter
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
                (cfg.head_dim / 2, 1, 1),
            )?;

            // 2d. Zero-copy Tree-Indexed Paged GQA Attention -> `attn_out`
            batch.set_pipeline(&self.pipes.paged_attn)?;
            batch.set_buffer(0, v_q_rot)?;
            batch.set_buffer(1, k_view)?;
            batch.set_buffer(2, v_view)?;
            batch.set_buffer(3, self.slot_tables_buf.view())?;
            batch.set_buffer(4, self.seq_lens_buf.view())?;
            batch.set_buffer(5, v_attn)?;
            batch.set_bytes(6, &attn_p)?;
            batch.dispatch_threadgroups((cfg.num_attention_heads, m, 1), (32, 1, 1))?;

            // 2e. Output projection fused directly with residual add (`hidden += o_proj(attn)`)!
            self.encode_quant_matmul(batch, v_attn, wa, &layer.o_proj, v_hidden, m, true, false)?;
            if let Some(low_buf) = v_lora_low {
                for &(a_idx, scale) in &active_loras {
                    let adapter = &self.loras[a_idx];
                    if let Some(pair) = adapter.layers[l_idx].o {
                        self.encode_lora_pair(
                            batch,
                            v_attn,
                            &adapter.arena,
                            pair,
                            low_buf,
                            v_hidden,
                            m,
                            scale,
                            h_u32,
                            0,
                            1,
                        )?;
                    }
                }
            }

            // 2f. Zero-barrier 1-SG Post-attention RMSNorm -> `normed`
            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.post_attn_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            // 2g. Output-fused Gate+Up+SwiGLU (zero-LoRA fast path) or unfused Gate/Up + LoRA +
            // interleaved SwiGLU (active-LoRA path), followed by Down+Residual (+ optional LoRA).
            let layer_has_gate_up_lora = active_loras
                .iter()
                .any(|&(a_idx, _)| self.loras[a_idx].layers[l_idx].has_gate_or_up());
            if layer_has_gate_up_lora
                && let (Some(raw_buf), Some(low_buf)) = (v_gate_up_raw, v_lora_low)
            {
                self.encode_quant_matmul(
                    batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    raw_buf,
                    m,
                    false,
                    false,
                )?;
                for &(a_idx, scale) in &active_loras {
                    let adapter = &self.loras[a_idx];
                    let ll = &adapter.layers[l_idx];
                    if let Some(pair) = ll.gate {
                        self.encode_lora_pair(
                            batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            raw_buf,
                            m,
                            scale,
                            inter_u32 * 2,
                            0,
                            2,
                        )?;
                    }
                    if let Some(pair) = ll.up {
                        self.encode_lora_pair(
                            batch,
                            v_normed,
                            &adapter.arena,
                            pair,
                            low_buf,
                            raw_buf,
                            m,
                            scale,
                            inter_u32 * 2,
                            1,
                            2,
                        )?;
                    }
                }
                let swi_pipe = self.pipes.swiglu_interleaved.as_ref().ok_or_else(|| {
                    MetalError::Execution("swiglu_interleaved pipeline not initialized".to_owned())
                })?;
                let swi_p = SwiGluParams {
                    m: m_u32,
                    inter: inter_u32,
                };
                batch.set_pipeline(swi_pipe)?;
                batch.set_buffer(0, raw_buf)?;
                batch.set_buffer(1, v_gate_up)?;
                batch.set_bytes(2, &swi_p)?;
                batch.dispatch_threads((cfg.intermediate_size, m, 1), (64, 1, 1))?;
            } else {
                self.encode_quant_matmul(
                    batch,
                    v_normed,
                    wa,
                    &layer.gate_up_proj,
                    v_gate_up,
                    m,
                    false,
                    true,
                )?;
            }

            self.encode_quant_matmul(
                batch,
                v_gate_up,
                wa,
                &layer.down_proj,
                v_hidden,
                m,
                true,
                false,
            )?;
            if let Some(low_buf) = v_lora_low {
                for &(a_idx, scale) in &active_loras {
                    let adapter = &self.loras[a_idx];
                    if let Some(pair) = adapter.layers[l_idx].down {
                        self.encode_lora_pair(
                            batch,
                            v_gate_up,
                            &adapter.arena,
                            pair,
                            low_buf,
                            v_hidden,
                            m,
                            scale,
                            h_u32,
                            0,
                            1,
                        )?;
                    }
                }
            }
        }

        // 3. Final RMSNorm -> `normed`
        batch.set_pipeline(&self.pipes.rms_norm)?;
        batch.set_buffer(0, v_hidden)?;
        batch.set_buffer(1, self.weights.final_norm.view(wa)?)?;
        batch.set_buffer(2, v_normed)?;
        batch.set_bytes(3, &norm_p)?;
        batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_quant_matmul(
        &self,
        batch: &mut CommandBatch,
        input: BufferView<'_>,
        weight_arena: &MetalBuffer,
        weight: &QuantLinear,
        output: BufferView<'_>,
        rows: usize,
        add_residual: bool,
        fused_swiglu: bool,
    ) -> Result<()> {
        let params = QuantParams {
            m: u32::try_from(rows).unwrap_or(0),
            n: weight.out_dim,
            k: weight.in_dim,
            g: weight.group_size,
            add_residual: u32::from(add_residual),
        };
        let wa = weight_arena;
        let out_n = weight.out_dim as usize;
        if rows == 1 {
            let (pipe, nr) = match (weight.bits, fused_swiglu) {
                (4, true) => (&self.pipes.qmv_gate_up_swiglu_4b, 4usize),
                (4, false) if out_n <= 1024 => (&self.pipes.qmv_narrow_4b, 2usize),
                (4, false) => (&self.pipes.qmv_4b, 4usize),
                (8, false) => (&self.pipes.qmv_8b, 4usize),
                (other, _) => {
                    return Err(MetalError::InvalidArgs {
                        kernel: "encode_quant_matmul",
                        reason: format!("unsupported bits={other}, fused_swiglu={fused_swiglu}"),
                    });
                }
            };
            let n_sgs = out_n.div_ceil(nr);
            batch.set_pipeline(pipe)?;
            batch.set_buffer(0, input)?;
            batch.set_buffer(1, weight.w_q.view(wa)?)?;
            batch.set_buffer(2, weight.scales.view(wa)?)?;
            batch.set_buffer(3, weight.biases.view(wa)?)?;
            batch.set_buffer(4, output)?;
            batch.set_bytes(5, &params)?;
            batch.dispatch_threads((32, n_sgs, 1), (32, 4.min(n_sgs), 1))?;
        } else {
            // Exact compile-time specialized kernel for `rows in 2..=8`; tile in blocks of 8 for
            // larger `rows > 8` (`M_FIXED = 8`). All QMM kernels use `NR = 2` for full occupancy.
            let (slot, m_tile_size) = if rows <= 8 { (rows - 2, rows) } else { (6, 8) };
            let nr = 2usize;
            let pipe = match (weight.bits, fused_swiglu) {
                (4, true) => self.pipes.qmm_gate_up_4b[slot].as_ref(),
                (4, false) => self.pipes.qmm_4b[slot].as_ref(),
                (8, false) => self.pipes.qmm_8b[slot].as_ref(),
                (other, _) => {
                    return Err(MetalError::InvalidArgs {
                        kernel: "encode_quant_matmul",
                        reason: format!("unsupported bits={other}, fused_swiglu={fused_swiglu}"),
                    });
                }
            }
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "encode_quant_matmul",
                reason: format!("QMM pipeline slot={slot} was not prepared"),
            })?;
            let n_sgs = out_n.div_ceil(nr);
            let m_tiles = rows.div_ceil(m_tile_size);
            batch.set_pipeline(pipe)?;
            batch.set_buffer(0, input)?;
            batch.set_buffer(1, weight.w_q.view(wa)?)?;
            batch.set_buffer(2, weight.scales.view(wa)?)?;
            batch.set_buffer(3, weight.biases.view(wa)?)?;
            batch.set_buffer(4, output)?;
            batch.set_bytes(5, &params)?;
            batch.dispatch_threads((32, n_sgs, m_tiles), (32, 4.min(n_sgs), 1))?;
        }
        Ok(())
    }
}

struct ScratchSlots {
    hidden: (usize, usize),
    normed: (usize, usize),
    qkv: (usize, usize),
    q_rot: (usize, usize),
    attn_out: (usize, usize),
    gate_up: (usize, usize),
    gate_up_raw: Option<(usize, usize)>,
    lora_low: Option<(usize, usize)>,
}
