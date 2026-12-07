//! Zero-MLX native Apple Metal 3.1 `Qwen3-ASR` engine (`clade:RFC-67` Stage 3B).
//!
//! Runs the complete `Qwen3-ASR` stack (`AuT` 3-layer Conv2d + 24-layer Windowed Transformer
//! `AudioTower` + 28-layer Qwen3 Text Decoder + Dual-Path Audio/Decoder `LoRA` + Sparse GPU
//! `HotwordBiasTrie` + Fused GPU `argmax + logsumexp`) on portable AOT Metal 3.1 (`M1–M5`),
//! with two-level incremental audio caching:
//! - **L1 (1.0 s chunk CNN cache)**: caches completed 100-frame `conv2d1/2/3 + conv_out + pos_emb`
//!   chunks (`[13, d_model]`) so streaming previews never re-run the 3-layer CNN over completed
//!   seconds.
//! - **L2 (8.0 s window `AudioTower` cache)**: caches completed 800-frame (`104`-token) 24-layer
//!   Audio Transformer windows (`[104, output_dim]`), plus O(1) decoder KV prefix reuse over
//!   unchanged `[prefix_ids, window_feats]`.

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
};

use half::{bf16, f16};
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::{
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, ScratchArena, StorageMode},
    context::{CommandBatch, ComputePipeline, MetalContext},
    error::{MetalError, Result},
    loader::{
        ArenaBuilder, MetalQwen3Layer, QuantLinear, WeightSpan, plan_f16_norm,
        plan_interleaved_gate_up, plan_quant_linear,
    },
};

const PREFILL_CHUNK: usize = 384;
const CNN_CHUNK_BATCH: usize = 4;
const ARGMAX_BLOCKS: usize = 256;
const MAX_SPARSE_BIASES: usize = 4096;

/// Quantization section inside `voice_config.json`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct AsrQuantConfig {
    /// Affine quantization group size (typically `64`).
    pub group_size: u32,
    /// Bit width for `audio_tower` quantized linears (`4` or `8`).
    pub audio_bits: u32,
    /// Bit width for tied `embed_tokens` / `lm_head` (`4`, `6`, or `8`).
    pub embed_bits: u32,
    /// Bit width for Qwen3 decoder linears (`3`, `4`, or `8`).
    pub decoder_bits: u32,
}

/// `AuT` audio encoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrAudioConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Encoder hidden dim (`896` or `1024`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention heads (`14` or `16`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate size (`3584` or `4096`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder layers (`18` or `24`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Half-window (`50`, giving `chunk_size = 100` frames = 1.0 s).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = 8.0 s).
    pub n_window_infer: usize,
    /// Output projection dimension matching decoder hidden size (`1024` or `2048`).
    pub output_dim: usize,
}

/// Text decoder section inside `voice_config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct AsrTextConfig {
    /// Vocabulary size (`51648` or `151936`).
    pub vocab_size: usize,
    /// Hidden size (`1024` or `2048`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size (`3072` or `6144`).
    pub intermediate_size: usize,
    /// Number of decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Number of KV heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema consumed by [`MetalQwen3Asr`].
#[derive(Debug, Clone, Deserialize)]
pub struct AsrVoiceConfig {
    /// Quantization configuration.
    pub quantization: AsrQuantConfig,
    /// Audio encoder hyperparameters.
    pub audio: AsrAudioConfig,
    /// Text decoder hyperparameters.
    pub text: AsrTextConfig,
}

#[derive(Debug, Clone, Deserialize, Default)]
struct LoraMetaJson {
    scale: Option<f32>,
    alpha: Option<f32>,
    rank: Option<usize>,
    quant_parity: Option<String>,
    vocab_size: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
struct AsrLoraPair {
    a_mat: WeightSpan,
    b_mat: WeightSpan,
    rank: u32,
    in_dim: u32,
    out_dim: u32,
    scale: f32,
}

#[derive(Debug, Clone, Copy)]
struct DenseLinear {
    weight: WeightSpan,
    bias: WeightSpan,
    out_dim: u32,
    in_dim: u32,
}

#[derive(Debug)]
struct AudioLayerWeights {
    attn_ln_w: WeightSpan,
    attn_ln_b: WeightSpan,
    qkv_proj: QuantLinear,
    qkv_bias: WeightSpan,
    out_proj: QuantLinear,
    out_bias: WeightSpan,
    final_ln_w: WeightSpan,
    final_ln_b: WeightSpan,
    fc1: QuantLinear,
    fc1_bias: WeightSpan,
    fc2: QuantLinear,
    fc2_bias: WeightSpan,
    q_loras: Vec<AsrLoraPair>,
    k_loras: Vec<AsrLoraPair>,
    v_loras: Vec<AsrLoraPair>,
    out_loras: Vec<AsrLoraPair>,
}

#[derive(Debug, Default)]
struct DecoderLoraSlot {
    q: Vec<AsrLoraPair>,
    k: Vec<AsrLoraPair>,
    v: Vec<AsrLoraPair>,
    o: Vec<AsrLoraPair>,
    gate: Vec<AsrLoraPair>,
    up: Vec<AsrLoraPair>,
    down: Vec<AsrLoraPair>,
}

impl DecoderLoraSlot {
    fn has_gate_or_up(&self) -> bool {
        !self.gate.is_empty() || !self.up.is_empty()
    }
}

/// Two-level incremental audio feature cache (L1 1.0 s CNN chunks + L2 8.0 s `AudioTower` windows).
#[derive(Debug, Default)]
pub struct MetalAsrAudioCache {
    mel_max: f32,
    cnn_chunks: usize,
    cnn_feats: Vec<f16>,
    full_windows: usize,
    window_feats: Vec<f16>,
}

impl MetalAsrAudioCache {
    /// Creates an empty incremental audio cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            mel_max: 0.0,
            cnn_chunks: 0,
            cnn_feats: Vec::new(),
            full_windows: 0,
            window_feats: Vec::new(),
        }
    }

    /// Clears all cached L1 CNN chunks and L2 `AudioTower` windows.
    pub fn reset(&mut self) {
        self.mel_max = 0.0;
        self.cnn_chunks = 0;
        self.cnn_feats.clear();
        self.full_windows = 0;
        self.window_feats.clear();
    }
}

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
struct CausalAttnParams {
    m: u32,
    start_pos: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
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

#[repr(C)]
#[derive(Clone, Copy)]
struct Im2ColParams {
    b: u32,
    h_in: u32,
    w_in: u32,
    c_in: u32,
    h_out: u32,
    w_out: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct DenseGemmParams {
    m: u32,
    n: u32,
    k: u32,
    has_bias: u32,
    apply_gelu: u32,
    add_residual: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ConvReorderParams {
    b: u32,
    f: u32,
    t: u32,
    c: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct PosEmbChunkParams {
    b: u32,
    t: u32,
    d: u32,
    last_valid_t: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct BiasActParams {
    m: u32,
    n: u32,
    mode: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WindowedMhaParams {
    seq_len: u32,
    n_heads: u32,
    head_dim: u32,
    win_size: u32,
    scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct SparseBiasEntry {
    row: u32,
    col: u32,
    bias: f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct SparseBiasParams {
    count: u32,
    vocab_size: u32,
}

#[derive(Debug)]
struct AsrPipelines {
    embed_q4: Option<ComputePipeline>,
    embed_q6: Option<ComputePipeline>,
    embed_q8: Option<ComputePipeline>,
    rms_norm: ComputePipeline,
    layer_norm: ComputePipeline,
    im2col: ComputePipeline,
    gemm_f16: ComputePipeline,
    conv_reorder: ComputePipeline,
    add_pos_emb: ComputePipeline,
    add_bias_act: ComputePipeline,
    windowed_mha: ComputePipeline,
    qk_rope_scatter: ComputePipeline,
    causal_gqa_attn: ComputePipeline,
    copy_f16: ComputePipeline,
    swiglu_interleaved: ComputePipeline,
    lora_down: ComputePipeline,
    lora_up_add: ComputePipeline,
    apply_sparse_biases: ComputePipeline,
    argmax_s1: ComputePipeline,
    argmax_s2: ComputePipeline,
    argmax_lse_s1: ComputePipeline,
    argmax_lse_s2: ComputePipeline,
    qmv: HashMap<u32, ComputePipeline>,
    qmv_gate_up: HashMap<u32, ComputePipeline>,
    qmm_fixed: HashMap<(u32, usize), ComputePipeline>,
    qmm_gate_up: HashMap<(u32, usize), ComputePipeline>,
    qmm_tiled: HashMap<u32, ComputePipeline>,
}

impl AsrPipelines {
    fn load(ctx: &MetalContext, q: AsrQuantConfig) -> Result<Self> {
        let mut p = Self {
            embed_q4: None,
            embed_q6: None,
            embed_q8: None,
            rms_norm: ctx.pipeline("rms_norm_f16")?,
            layer_norm: ctx.pipeline("layer_norm_f16")?,
            im2col: ctx.pipeline("im2col_3x3_s2_p1_f16")?,
            gemm_f16: ctx.pipeline("gemm_f16_tiled")?,
            conv_reorder: ctx.pipeline("conv_reorder_f16")?,
            add_pos_emb: ctx.pipeline("add_pos_emb_chunks_f16")?,
            add_bias_act: ctx.pipeline("add_bias_act_f16")?,
            windowed_mha: ctx.pipeline("windowed_mha_f16")?,
            qk_rope_scatter: ctx.pipeline("qk_norm_rope_scatter_kv")?,
            causal_gqa_attn: ctx.pipeline("causal_gqa_attn_f16")?,
            copy_f16: ctx.pipeline("copy_f16")?,
            swiglu_interleaved: ctx.pipeline("swiglu_interleaved_f16")?,
            lora_down: ctx.pipeline("lora_down_f16")?,
            lora_up_add: ctx.pipeline("lora_up_add_f16")?,
            apply_sparse_biases: ctx.pipeline("apply_sparse_biases_f16")?,
            argmax_s1: ctx.pipeline("argmax_f16_stage1")?,
            argmax_s2: ctx.pipeline("argmax_f16_stage2")?,
            argmax_lse_s1: ctx.pipeline("argmax_lse_f16_stage1")?,
            argmax_lse_s2: ctx.pipeline("argmax_lse_f16_stage2")?,
            qmv: HashMap::new(),
            qmv_gate_up: HashMap::new(),
            qmm_fixed: HashMap::new(),
            qmm_gate_up: HashMap::new(),
            qmm_tiled: HashMap::new(),
        };
        match q.embed_bits {
            4 => p.embed_q4 = Some(ctx.pipeline("embed_lookup_q4")?),
            6 => p.embed_q6 = Some(ctx.pipeline("embed_lookup_q6")?),
            8 => p.embed_q8 = Some(ctx.pipeline("embed_lookup_q8")?),
            other => {
                return Err(MetalError::Weights(format!(
                    "unsupported ASR embed_bits={other} (expected 4, 6, or 8)"
                )));
            }
        }
        // Pre-compile all active quantization pipelines at load time (zero first-utterance JIT!)
        for bits in [q.audio_bits, q.embed_bits, q.decoder_bits] {
            if !matches!(bits, 3 | 4 | 6 | 8) {
                return Err(MetalError::Weights(format!(
                    "unsupported ASR quant bits={bits} (expected 3, 4, 6, or 8)"
                )));
            }
            if let std::collections::hash_map::Entry::Vacant(e) = p.qmv.entry(bits) {
                e.insert(ctx.pipeline(&format!("qmv_affine_{bits}b"))?);
            }
            if let std::collections::hash_map::Entry::Vacant(e) = p.qmm_tiled.entry(bits) {
                e.insert(ctx.pipeline(&format!("qmm_tiled_{bits}b"))?);
            }
            if matches!(bits, 3 | 4)
                && let std::collections::hash_map::Entry::Vacant(e) = p.qmv_gate_up.entry(bits)
            {
                e.insert(ctx.pipeline(&format!("qmv_gate_up_swiglu_{bits}b"))?);
            }
            for m in 2..=8 {
                if let std::collections::hash_map::Entry::Vacant(e) = p.qmm_fixed.entry((bits, m)) {
                    e.insert(ctx.pipeline(&format!("qmm_m{m}_{bits}b"))?);
                }
                if matches!(bits, 3 | 4)
                    && let std::collections::hash_map::Entry::Vacant(e) =
                        p.qmm_gate_up.entry((bits, m))
                {
                    e.insert(ctx.pipeline(&format!("qmm_gate_up_m{m}_{bits}b"))?);
                }
            }
        }
        Ok(p)
    }

    fn embed_pipe(&self, bits: u32) -> Result<&ComputePipeline> {
        match bits {
            4 => self.embed_q4.as_ref(),
            6 => self.embed_q6.as_ref(),
            8 => self.embed_q8.as_ref(),
            _ => None,
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: format!("embed_lookup_q{bits}"),
            reason: "not loaded".to_owned(),
        })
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
            let pipe = if fused_gate_up {
                self.qmv_gate_up.get(&proj.bits)
            } else {
                self.qmv.get(&proj.bits)
            }
            .ok_or_else(|| MetalError::Pipeline {
                name: format!("qmv_{}b", proj.bits),
                reason: "not loaded".to_owned(),
            })?;
            let sgs = n_usize.div_ceil(4);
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

        if !fused_gate_up
            && m > 8
            && proj.in_dim.is_multiple_of(64)
            && let Some(tiled) = self.qmm_tiled.get(&proj.bits)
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

        let m_tile = m.min(8);
        let pipe = if fused_gate_up {
            self.qmm_gate_up.get(&(proj.bits, m_tile))
        } else {
            self.qmm_fixed.get(&(proj.bits, m_tile))
        }
        .ok_or_else(|| MetalError::Pipeline {
            name: format!("qmm_m{m_tile}_{}b", proj.bits),
            reason: "not loaded".to_owned(),
        })?;
        let sgs = n_usize.div_ceil(2);
        let m_tiles = m.div_ceil(m_tile);
        batch.set_pipeline(pipe)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, proj.w_q.view(wa)?)?;
        batch.set_buffer(2, proj.scales.view(wa)?)?;
        batch.set_buffer(3, proj.biases.view(wa)?)?;
        batch.set_buffer(4, y)?;
        batch.set_bytes(5, &qp)?;
        batch.dispatch_threads((32, sgs, m_tiles), (32, 4.min(sgs.max(1)), 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_lora_pair(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        lora_arena: &MetalBuffer,
        pair: AsrLoraPair,
        low_buf: BufferView<'_>,
        y: BufferView<'_>,
        m: usize,
        out_row_stride: u32,
        col_offset: u32,
        col_stride: u32,
    ) -> Result<()> {
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let dp = LoraDownParams {
            m: m_u32,
            r: pair.rank,
            k: pair.in_dim,
            scale: pair.scale,
        };
        batch.set_pipeline(&self.lora_down)?;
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
        batch.set_pipeline(&self.lora_up_add)?;
        batch.set_buffer(0, low_buf)?;
        batch.set_buffer(1, pair.b_mat.view(lora_arena)?)?;
        batch.set_buffer(2, y)?;
        batch.set_bytes(3, &up)?;
        let n_usize = pair.out_dim as usize;
        batch.dispatch_threads((n_usize, m, 1), (64.min(n_usize.max(1)), 1, 1))?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn encode_dense_gemm(
        &self,
        batch: &mut CommandBatch,
        x: BufferView<'_>,
        wa: &MetalBuffer,
        lin: DenseLinear,
        y: BufferView<'_>,
        m: usize,
        apply_gelu: bool,
        add_residual: bool,
    ) -> Result<()> {
        let gp = DenseGemmParams {
            m: u32::try_from(m).unwrap_or(1),
            n: lin.out_dim,
            k: lin.in_dim,
            has_bias: 1,
            apply_gelu: u32::from(apply_gelu),
            add_residual: u32::from(add_residual),
        };
        batch.set_pipeline(&self.gemm_f16)?;
        batch.set_buffer(0, x)?;
        batch.set_buffer(1, lin.weight.view(wa)?)?;
        batch.set_buffer(2, lin.bias.view(wa)?)?;
        batch.set_buffer(3, y)?;
        batch.set_bytes(4, &gp)?;
        batch.dispatch_threadgroups(
            ((lin.out_dim as usize).div_ceil(32), m.div_ceil(32), 1),
            (128, 1, 1),
        )?;
        Ok(())
    }
}

struct OwnedBytesBuilder {
    chunks: Vec<(usize, Vec<u8>)>,
    cursor: usize,
}

impl OwnedBytesBuilder {
    const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cursor: 0,
        }
    }

    fn push(&mut self, bytes: Vec<u8>) -> WeightSpan {
        let offset = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let len = bytes.len();
        self.chunks.push((offset, bytes));
        self.cursor = offset + len.max(16);
        WeightSpan { offset, len }
    }

    fn build(self, ctx: &MetalContext) -> Result<MetalBuffer> {
        let mut buf = ctx.alloc_buffer(self.cursor.max(16), StorageMode::Shared)?;
        for (offset, bytes) in self.chunks {
            buf.write_bytes(offset, &bytes)?;
        }
        Ok(buf)
    }
}

fn parse_lora_key(key: &str) -> Option<(String, bool)> {
    let mut k = key;
    for strip in ["base_model.model.", "thinker."] {
        if let Some(rest) = k.strip_prefix(strip) {
            k = rest;
        }
    }
    for (suffix, is_b) in [
        (".lora_A.weight", false),
        (".lora_B.weight", true),
        (".lora_a.weight", false),
        (".lora_b.weight", true),
        (".lora_A", false),
        (".lora_B", true),
        (".lora_a", false),
        (".lora_b", true),
    ] {
        if let Some(prefix) = k.strip_suffix(suffix) {
            return Some((prefix.to_owned(), is_b));
        }
    }
    None
}

fn tensor_f16_bytes(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<u8>)> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    let shape = view.shape().to_vec();
    let data = view.data();
    let bytes = match view.dtype() {
        Dtype::F16 => data.to_vec(),
        Dtype::BF16 => {
            let mut out = vec![0u8; data.len()];
            for (dst, &src) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<2>().0)
            {
                let v = bf16::from_le_bytes(src).to_f32();
                *dst = f16::from_f32(v).to_le_bytes();
            }
            out
        }
        Dtype::F32 => {
            let mut out = vec![0u8; data.len() / 2];
            for (dst, &src) in out
                .as_chunks_mut::<2>()
                .0
                .iter_mut()
                .zip(data.as_chunks::<4>().0)
            {
                let v = f32::from_le_bytes(src);
                *dst = f16::from_f32(v).to_le_bytes();
            }
            out
        }
        other => {
            return Err(MetalError::Weights(format!(
                "LoRA tensor `{name}` unsupported dtype {other:?}"
            )));
        }
    };
    Ok((shape, bytes))
}

type LoadedAsrLoras = (
    Option<MetalBuffer>,
    HashMap<String, Vec<AsrLoraPair>>,
    Vec<String>,
    usize,
);

#[allow(clippy::too_many_lines)]
fn load_asr_loras(
    ctx: &MetalContext,
    dir: &Path,
    base_quant_parity: &str,
    base_vocab_size: usize,
) -> Result<LoadedAsrLoras> {
    let mut adapter_files: Vec<PathBuf> = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    if adapter_files.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }

    let mut builder = OwnedBytesBuilder::new();
    let mut lora_pairs: HashMap<String, Vec<AsrLoraPair>> = HashMap::new();
    let mut names: Vec<String> = Vec::new();
    let mut max_rank = 0usize;

    for path in adapter_files {
        let cfg_path = path.with_extension("json");
        let fallback_cfg = dir.join("lora_config.json");
        let meta: LoraMetaJson = if cfg_path.is_file() {
            fs::read_to_string(&cfg_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else if fallback_cfg.is_file() {
            fs::read_to_string(&fallback_cfg)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            LoraMetaJson::default()
        };
        if let Some(ref qp) = meta.quant_parity
            && !qp.trim().is_empty()
            && !qp.trim().eq_ignore_ascii_case(base_quant_parity)
        {
            continue;
        }
        if let Some(ev) = meta.vocab_size
            && ev != base_vocab_size
        {
            continue;
        }

        let file = fs::File::open(&path)?;
        // SAFETY: Read-only immutable LoRA `.safetensors` file on local disk.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| MetalError::Weights(format!("invalid LoRA {}: {e}", path.display())))?;

        let mut pair_keys: HashMap<String, (Option<String>, Option<String>)> = HashMap::new();
        for name in st.names() {
            if let Some((prefix, is_b)) = parse_lora_key(name) {
                let entry = pair_keys.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some((*name).to_owned());
                } else {
                    entry.0 = Some((*name).to_owned());
                }
            }
        }
        let mut attached = false;
        let mut prefixes: Vec<String> = pair_keys.keys().cloned().collect();
        prefixes.sort();
        for prefix in prefixes {
            let Some((Some(ak), Some(bk))) = pair_keys.remove(&prefix) else {
                continue;
            };
            let (a_shape, a_bytes) = tensor_f16_bytes(&st, &ak)?;
            let (b_shape, b_bytes) = tensor_f16_bytes(&st, &bk)?;
            if a_shape.len() != 2 || b_shape.len() != 2 || a_shape[0] != b_shape[1] {
                continue;
            }
            let r_usize = a_shape[0];
            if r_usize == 0 {
                continue;
            }
            max_rank = max_rank.max(r_usize);
            #[allow(clippy::cast_precision_loss)]
            let scale = meta.scale.unwrap_or_else(|| match (meta.alpha, meta.rank) {
                (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                (Some(alpha), None) => alpha / (r_usize as f32),
                _ => 1.0,
            });
            let a_mat = builder.push(a_bytes);
            let b_mat = builder.push(b_bytes);
            lora_pairs.entry(prefix).or_default().push(AsrLoraPair {
                a_mat,
                b_mat,
                rank: u32::try_from(r_usize).unwrap_or(1),
                in_dim: u32::try_from(a_shape[1]).unwrap_or(1),
                out_dim: u32::try_from(b_shape[0]).unwrap_or(1),
                scale,
            });
            attached = true;
        }
        if attached {
            let stem = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_owned();
            names.push(stem);
        }
    }

    if names.is_empty() {
        return Ok((None, HashMap::new(), Vec::new(), 0));
    }
    let arena = builder.build(ctx)?;
    Ok((Some(arena), lora_pairs, names, max_rank))
}

fn plan_dense_linear<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    prefix: &str,
) -> Result<DenseLinear> {
    let w_name = format!("{prefix}.weight");
    let b_name = format!("{prefix}.bias");
    let w_view = st
        .tensor(&w_name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{w_name}`")))?;
    let w_shape = w_view.shape();
    let out_dim = u32::try_from(w_shape[0])
        .map_err(|_| MetalError::Weights(format!("out_dim overflow on `{w_name}`")))?;
    let in_dim_usize: usize = w_shape[1..].iter().product();
    let in_dim = u32::try_from(in_dim_usize)
        .map_err(|_| MetalError::Weights(format!("in_dim overflow on `{w_name}`")))?;
    let weight = plan_f16_norm(builder, st, &w_name)?;
    let bias = plan_f16_norm(builder, st, &b_name)?;
    Ok(DenseLinear {
        weight,
        bias,
        out_dim,
        in_dim,
    })
}

fn plan_concat_f16<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    names: &[String],
) -> Result<WeightSpan> {
    let mut slices = Vec::with_capacity(names.len());
    for name in names {
        let view = st
            .tensor(name)
            .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
        if view.dtype() != Dtype::F16 {
            return Err(MetalError::Weights(format!(
                "expected F16 bias `{name}`, got {:?}",
                view.dtype()
            )));
        }
        slices.push(view.data());
    }
    Ok(builder.push_slices_borrowed(slices))
}

/// Computes `AuT` CNN output frame count matching `crates/voice/src/model.rs::feat_out_len`.
#[must_use]
pub const fn asr_feat_out_len(input_len: usize) -> usize {
    let leave = input_len % 100;
    let extra = if leave == 0 {
        0
    } else {
        let f1 = (leave - 1) / 2 + 1;
        let f2 = (f1 - 1) / 2 + 1;
        (f2 - 1) / 2 + 1
    };
    extra + (input_len / 100) * 13
}

fn build_sinusoidal_pos_emb_f16(length: usize, channels: usize) -> Vec<f16> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let inv: Vec<f64> = (0..half)
        .map(|i| {
            #[allow(clippy::cast_precision_loss)]
            (-log_inc * (i as f64)).exp()
        })
        .collect();
    let mut out = vec![f16::ZERO; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let ang = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[row + i] = f16::from_f32(ang.sin() as f32);
                out[row + half + i] = f16::from_f32(ang.cos() as f32);
            }
        }
    }
    out
}

/// Complete zero-MLX native Metal 3.1 `Qwen3-ASR` inference engine.
#[derive(Debug)]
pub struct MetalQwen3Asr {
    ctx: MetalContext,
    pipes: AsrPipelines,
    cfg: AsrVoiceConfig,
    weight_arena: MetalBuffer,
    lora_arena: Option<MetalBuffer>,
    active_lora_names: Vec<String>,
    max_lora_rank: usize,
    // AudioTower weights
    conv: [DenseLinear; 3],
    conv_out: QuantLinear,
    pos_emb_buf: MetalBuffer,
    audio_layers: Vec<AudioLayerWeights>,
    ln_post_w: WeightSpan,
    ln_post_b: WeightSpan,
    proj1: DenseLinear,
    proj2: DenseLinear,
    // Text Decoder weights
    embed_tokens: QuantLinear,
    decoder_layers: Vec<MetalQwen3Layer>,
    decoder_loras: Vec<DecoderLoraSlot>,
    final_norm: WeightSpan,
    // Working memory (lazy allocated, released on `trim_memory`)
    max_kv_slots: usize,
    kv_layer_bytes: usize,
    audio_scratch_bytes: usize,
    decoder_scratch_bytes: usize,
    audio_arena: Option<ScratchArena>,
    decoder_arena: Option<ScratchArena>,
    kv_pool: Option<MetalBuffer>,
    // Shared IO staging buffers
    mel_in_buf: MetalBuffer,
    cnn_out_buf: MetalBuffer,
    audio_io_buf: MetalBuffer,
    embed_in_buf: MetalBuffer,
    token_ids_buf: MetalBuffer,
    rope_offsets_buf: MetalBuffer,
    write_slots_buf: MetalBuffer,
    sparse_bias_buf: MetalBuffer,
    argmax_ids_buf: MetalBuffer,
    argmax_lps_buf: MetalBuffer,
    // Exact causal Decoder KV prefix cache (reuses `[prefix_ids, cached_audio_windows]` across
    // streaming ticks & final flush with 100% byte-for-byte bit-exactness)
    kv_prefix_ids: Vec<u32>,
    kv_cached_audio_feats: Vec<f16>,
}

impl MetalQwen3Asr {
    /// Loads a quantized `Qwen3-ASR` voice pack (`voice_config.json`, `model.safetensors`, and
    /// optional compatible `lora.safetensors` / `adapters/*.safetensors`) onto native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if files are missing, quantization is unsupported, or GPU init fails.
    #[allow(clippy::too_many_lines)]
    pub fn load_from_dir(dir: &Path, max_kv_slots: usize) -> Result<Self> {
        let cfg_raw = fs::read_to_string(dir.join("voice_config.json"))?;
        let cfg: AsrVoiceConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| MetalError::Weights(format!("invalid voice_config.json: {e}")))?;

        let ctx = MetalContext::new()?;
        let pipes = AsrPipelines::load(&ctx, cfg.quantization)?;

        let q = cfg.quantization;
        let base_quant_parity = format!(
            "a{}e{}d{}-g{}",
            q.audio_bits, q.embed_bits, q.decoder_bits, q.group_size
        );
        let (lora_arena, mut lora_map, active_lora_names, max_lora_rank) =
            load_asr_loras(&ctx, dir, &base_quant_parity, cfg.text.vocab_size)?;

        let st_path = dir.join("model.safetensors");
        let st_file = fs::File::open(&st_path)?;
        // SAFETY: Read-only immutable ASR model file on local disk.
        #[allow(unsafe_code)]
        let st_mmap = unsafe { Mmap::map(&st_file)? };
        let st = SafeTensors::deserialize(&st_mmap)
            .map_err(|e| MetalError::Weights(format!("invalid {}: {e}", st_path.display())))?;

        let mut builder = ArenaBuilder::new();
        let conv = [
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d1")?,
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d2")?,
            plan_dense_linear(&mut builder, &st, "audio_tower.conv2d3")?,
        ];
        let conv_out = plan_quant_linear(
            &mut builder,
            &st,
            &["audio_tower.conv_out".to_owned()],
            q.audio_bits,
            q.group_size,
        )?;

        let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
        for i in 0..cfg.audio.encoder_layers {
            let p = format!("audio_tower.layers.{i}");
            let attn_ln_w = plan_f16_norm(
                &mut builder,
                &st,
                &format!("{p}.self_attn_layer_norm.weight"),
            )?;
            let attn_ln_b =
                plan_f16_norm(&mut builder, &st, &format!("{p}.self_attn_layer_norm.bias"))?;
            let qp = format!("{p}.self_attn.q_proj");
            let kp = format!("{p}.self_attn.k_proj");
            let vp = format!("{p}.self_attn.v_proj");
            let op = format!("{p}.self_attn.out_proj");
            let qkv_proj = plan_quant_linear(
                &mut builder,
                &st,
                &[qp.clone(), kp.clone(), vp.clone()],
                q.audio_bits,
                q.group_size,
            )?;
            let qkv_bias = plan_concat_f16(
                &mut builder,
                &st,
                &[
                    format!("{qp}.bias"),
                    format!("{kp}.bias"),
                    format!("{vp}.bias"),
                ],
            )?;
            let out_proj = plan_quant_linear(
                &mut builder,
                &st,
                std::slice::from_ref(&op),
                q.audio_bits,
                q.group_size,
            )?;
            let out_bias = plan_f16_norm(&mut builder, &st, &format!("{op}.bias"))?;
            let final_ln_w =
                plan_f16_norm(&mut builder, &st, &format!("{p}.final_layer_norm.weight"))?;
            let final_ln_b =
                plan_f16_norm(&mut builder, &st, &format!("{p}.final_layer_norm.bias"))?;
            let fc1 = plan_quant_linear(
                &mut builder,
                &st,
                &[format!("{p}.fc1")],
                q.audio_bits,
                q.group_size,
            )?;
            let fc1_bias = plan_f16_norm(&mut builder, &st, &format!("{p}.fc1.bias"))?;
            let fc2 = plan_quant_linear(
                &mut builder,
                &st,
                &[format!("{p}.fc2")],
                q.audio_bits,
                q.group_size,
            )?;
            let fc2_bias = plan_f16_norm(&mut builder, &st, &format!("{p}.fc2.bias"))?;
            audio_layers.push(AudioLayerWeights {
                attn_ln_w,
                attn_ln_b,
                qkv_proj,
                qkv_bias,
                out_proj,
                out_bias,
                final_ln_w,
                final_ln_b,
                fc1,
                fc1_bias,
                fc2,
                fc2_bias,
                q_loras: lora_map.remove(&qp).unwrap_or_default(),
                k_loras: lora_map.remove(&kp).unwrap_or_default(),
                v_loras: lora_map.remove(&vp).unwrap_or_default(),
                out_loras: lora_map.remove(&op).unwrap_or_default(),
            });
        }

        let ln_post_w = plan_f16_norm(&mut builder, &st, "audio_tower.ln_post.weight")?;
        let ln_post_b = plan_f16_norm(&mut builder, &st, "audio_tower.ln_post.bias")?;
        let proj1 = plan_dense_linear(&mut builder, &st, "audio_tower.proj1")?;
        let proj2 = plan_dense_linear(&mut builder, &st, "audio_tower.proj2")?;

        let embed_tokens = plan_quant_linear(
            &mut builder,
            &st,
            &["model.embed_tokens".to_owned()],
            q.embed_bits,
            q.group_size,
        )?;

        let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        let mut decoder_loras = Vec::with_capacity(cfg.text.num_hidden_layers);
        for i in 0..cfg.text.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let input_norm =
                plan_f16_norm(&mut builder, &st, &format!("{p}.input_layernorm.weight"))?;
            let qp = format!("{p}.self_attn.q_proj");
            let kp = format!("{p}.self_attn.k_proj");
            let vp = format!("{p}.self_attn.v_proj");
            let op = format!("{p}.self_attn.o_proj");
            let gp = format!("{p}.mlp.gate_proj");
            let up = format!("{p}.mlp.up_proj");
            let dp = format!("{p}.mlp.down_proj");
            let qkv_proj = plan_quant_linear(
                &mut builder,
                &st,
                &[qp.clone(), kp.clone(), vp.clone()],
                q.decoder_bits,
                q.group_size,
            )?;
            let q_norm = plan_f16_norm(&mut builder, &st, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = plan_f16_norm(&mut builder, &st, &format!("{p}.self_attn.k_norm.weight"))?;
            let o_proj = plan_quant_linear(
                &mut builder,
                &st,
                std::slice::from_ref(&op),
                q.decoder_bits,
                q.group_size,
            )?;
            let post_attn_norm = plan_f16_norm(
                &mut builder,
                &st,
                &format!("{p}.post_attention_layernorm.weight"),
            )?;
            let gate_up_proj = plan_interleaved_gate_up(
                &mut builder,
                &st,
                &gp,
                &up,
                q.decoder_bits,
                q.group_size,
            )?;
            let down_proj = plan_quant_linear(
                &mut builder,
                &st,
                std::slice::from_ref(&dp),
                q.decoder_bits,
                q.group_size,
            )?;
            decoder_layers.push(MetalQwen3Layer {
                input_norm,
                qkv_proj,
                q_norm,
                k_norm,
                has_qk_norm: true,
                o_proj,
                post_attn_norm,
                gate_up_proj,
                down_proj,
            });
            decoder_loras.push(DecoderLoraSlot {
                q: lora_map.remove(&qp).unwrap_or_default(),
                k: lora_map.remove(&kp).unwrap_or_default(),
                v: lora_map.remove(&vp).unwrap_or_default(),
                o: lora_map.remove(&op).unwrap_or_default(),
                gate: lora_map.remove(&gp).unwrap_or_default(),
                up: lora_map.remove(&up).unwrap_or_default(),
                down: lora_map.remove(&dp).unwrap_or_default(),
            });
        }
        let final_norm = plan_f16_norm(&mut builder, &st, "model.norm.weight")?;
        let (weight_arena, _) = builder.build(&ctx)?;

        let pos_emb_f16 =
            build_sinusoidal_pos_emb_f16(cfg.audio.max_source_positions, cfg.audio.d_model);
        let mut pos_emb_buf = ctx.alloc_buffer(pos_emb_f16.len() * 2, StorageMode::Shared)?;
        pos_emb_buf.write_slice(&pos_emb_f16)?;

        let max_slots = max_kv_slots.max(256);
        let kv_layer_bytes = max_slots * cfg.text.num_key_value_heads * cfg.text.head_dim * 2;

        // Audio scratch covers both 4-chunk CNN batch (~42 MiB) and up to 4x 104-frame audio
        // windows
        let audio_scratch_bytes = 52 * 1024 * 1024;
        // Decoder scratch covers PREFILL_CHUNK=64 plus up to 16-row verify logits
        let q_dim = cfg.text.num_attention_heads * cfg.text.head_dim;
        let kv_dim = cfg.text.num_key_value_heads * cfg.text.head_dim;
        let qkv_dim = q_dim + 2 * kv_dim;
        let dec_base = PREFILL_CHUNK
            * (cfg.text.hidden_size * 2 + qkv_dim + q_dim * 2 + cfg.text.intermediate_size * 3)
            * 2;
        let dec_logits = 16 * cfg.text.vocab_size * 2 + 16 * ARGMAX_BLOCKS * 12;
        let dec_lora = PREFILL_CHUNK * max_lora_rank.max(32) * 4 + 4096;
        let decoder_scratch_bytes =
            (dec_base + dec_logits + dec_lora + 4 * 1024 * 1024).max(24 * 1024 * 1024);

        let chunk_size = cfg.audio.n_window * 2;
        let mel_in_buf = ctx.alloc_buffer(
            CNN_CHUNK_BATCH * cfg.audio.num_mel_bins * chunk_size * 2,
            StorageMode::Shared,
        )?;
        let cnn_out_buf = ctx.alloc_buffer(
            CNN_CHUNK_BATCH * asr_feat_out_len(chunk_size) * cfg.audio.d_model * 2,
            StorageMode::Shared,
        )?;
        // Up to 512 frames (~40 s) encoded per AudioTower transformer batch
        let max_audio_frames = cfg.audio.max_source_positions.max(512);
        let audio_io_buf = ctx.alloc_buffer(
            max_audio_frames * cfg.audio.output_dim.max(cfg.audio.d_model) * 2,
            StorageMode::Shared,
        )?;
        let embed_in_buf = ctx.alloc_buffer(
            PREFILL_CHUNK * cfg.text.hidden_size * 2,
            StorageMode::Shared,
        )?;
        let token_ids_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let rope_offsets_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let write_slots_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let sparse_bias_buf = ctx.alloc_buffer(
            MAX_SPARSE_BIASES * std::mem::size_of::<SparseBiasEntry>(),
            StorageMode::Shared,
        )?;
        let argmax_ids_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;
        let argmax_lps_buf = ctx.alloc_buffer(PREFILL_CHUNK * 4, StorageMode::Shared)?;

        Ok(Self {
            ctx,
            pipes,
            cfg,
            weight_arena,
            lora_arena,
            active_lora_names,
            max_lora_rank,
            conv,
            conv_out,
            pos_emb_buf,
            audio_layers,
            ln_post_w,
            ln_post_b,
            proj1,
            proj2,
            embed_tokens,
            decoder_layers,
            decoder_loras,
            final_norm,
            max_kv_slots: max_slots,
            kv_layer_bytes,
            audio_scratch_bytes,
            decoder_scratch_bytes,
            audio_arena: None,
            decoder_arena: None,
            kv_pool: None,
            mel_in_buf,
            cnn_out_buf,
            audio_io_buf,
            embed_in_buf,
            token_ids_buf,
            rope_offsets_buf,
            write_slots_buf,
            sparse_bias_buf,
            argmax_ids_buf,
            argmax_lps_buf,
            kv_prefix_ids: Vec::new(),
            kv_cached_audio_feats: Vec::new(),
        })
    }

    /// Returns names of attached external `LoRA` adapters.
    #[must_use]
    pub fn active_lora_names(&self) -> &[String] {
        &self.active_lora_names
    }

    /// Returns active GPU device name.
    #[must_use]
    pub fn device_name(&self) -> &str {
        self.ctx.device_name()
    }

    /// Releases Private KV pool & scratchpad arenas back to macOS unified memory while idle.
    pub fn trim_memory(&mut self) {
        self.audio_arena = None;
        self.decoder_arena = None;
        self.kv_pool = None;
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
    }

    fn ensure_audio_arena(&mut self) -> Result<()> {
        if self.audio_arena.is_none() {
            self.audio_arena = Some(self.ctx.alloc_arena(self.audio_scratch_bytes)?);
        }
        Ok(())
    }

    fn ensure_decoder_memory(&mut self) -> Result<()> {
        if self.decoder_arena.is_none() {
            self.decoder_arena = Some(self.ctx.alloc_arena(self.decoder_scratch_bytes)?);
        }
        if self.kv_pool.is_none() {
            let total = self.cfg.text.num_hidden_layers * 2 * self.kv_layer_bytes;
            self.kv_pool = Some(self.ctx.alloc_buffer(total, StorageMode::Private)?);
        }
        Ok(())
    }

    /// Encodes `[128, feat_len]` row-major `f32` log-mel into `[seq_len, output_dim]` FP16 audio
    /// features using L1 (1.0 s CNN chunk) + L2 (8.0 s `AudioTower` window) incremental caching.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `feat_len == 0` or Metal execution fails.
    #[allow(clippy::too_many_lines)]
    pub fn encode_audio_f32(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        mel_max: f32,
        mut cache: Option<&mut MetalAsrAudioCache>,
    ) -> Result<(Vec<f16>, usize)> {
        if feat_len == 0 {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::encode_audio_f32",
                reason: "empty mel spectrogram".to_owned(),
            });
        }
        let chunk_size = self.cfg.audio.n_window * 2; // 100
        let win_mel = self.cfg.audio.n_window_infer; // 800
        let chunks_per_win = (win_mel / chunk_size).max(1); // 8
        let chunk_cnn = asr_feat_out_len(chunk_size); // 13
        let win_cnn = chunk_cnn * chunks_per_win; // 104
        let d_model = self.cfg.audio.d_model;
        let out_dim = self.cfg.audio.output_dim;

        let num_chunks = feat_len.div_ceil(chunk_size);
        let full_chunks = feat_len.saturating_sub(2) / chunk_size;
        let full_windows = feat_len.saturating_sub(2) / win_mel;

        // Validate L1/L2 caches against loudness drift & timeline shrink
        if let Some(c) = cache.as_deref_mut()
            && (c.full_windows > full_windows
                || c.cnn_chunks > full_chunks
                || ((c.cnn_chunks > 0 || c.full_windows > 0) && (mel_max - c.mel_max).abs() > 0.05))
        {
            c.reset();
        }

        let reused_windows = cache.as_deref().map_or(0, |c| c.full_windows);
        let reused_cnn_chunks = cache
            .as_deref()
            .map_or(0, |c| c.cnn_chunks.max(reused_windows * chunks_per_win));

        // 1. Run 3-layer Conv2d + conv_out + pos_emb ONLY for uncached chunks
        //    `[reused_cnn_chunks..num_chunks)`
        let tail_start_chunk = reused_windows * chunks_per_win;
        let mut tail_cnn_feats: Vec<f16> = Vec::new();
        if let Some(c) = cache.as_deref()
            && reused_cnn_chunks > tail_start_chunk
        {
            let keep_from = tail_start_chunk * chunk_cnn * d_model;
            let keep_to = reused_cnn_chunks * chunk_cnn * d_model;
            if keep_to <= c.cnn_feats.len() {
                tail_cnn_feats.extend_from_slice(&c.cnn_feats[keep_from..keep_to]);
            }
        }

        let compute_from_chunk = if tail_cnn_feats.is_empty() {
            tail_start_chunk
        } else {
            reused_cnn_chunks
        };
        let mut newly_computed_full_cnn: Vec<f16> = Vec::new();
        let mut newly_computed_full_count = 0usize;

        let max_chunk_len = if num_chunks > 1 { chunk_size } else { feat_len };
        let mut c_idx = compute_from_chunk;
        while c_idx < num_chunks {
            let batch_end = (c_idx + CNN_CHUNK_BATCH).min(num_chunks);
            let b = batch_end - c_idx;
            let last_clen = ((batch_end * chunk_size).min(feat_len)) - (batch_end - 1) * chunk_size;
            let last_valid_t = asr_feat_out_len(last_clen);
            let batch_feats = self.run_cnn_chunk_batch(
                mel_128_by_t,
                feat_len,
                c_idx,
                b,
                chunk_size,
                max_chunk_len,
                last_valid_t,
            )?;
            tail_cnn_feats.extend_from_slice(&batch_feats);

            // Track newly completed full 100-frame chunks for L1 cache
            for local_i in 0..b {
                let global_c = c_idx + local_i;
                if global_c < full_chunks {
                    let off = local_i * chunk_cnn * d_model;
                    let end = off + chunk_cnn * d_model;
                    if end <= batch_feats.len() {
                        newly_computed_full_cnn.extend_from_slice(&batch_feats[off..end]);
                        newly_computed_full_count += 1;
                    }
                }
            }
            c_idx = batch_end;
        }

        // Update L1 CNN cache if we advanced
        if let Some(c) = cache.as_deref_mut()
            && newly_computed_full_count > 0
        {
            if compute_from_chunk == 0 {
                c.cnn_feats = newly_computed_full_cnn;
                c.cnn_chunks = newly_computed_full_count;
            } else if compute_from_chunk == c.cnn_chunks {
                c.cnn_feats.extend_from_slice(&newly_computed_full_cnn);
                c.cnn_chunks += newly_computed_full_count;
            }
            c.mel_max = mel_max;
        }

        // 2. Run 24-layer AudioTower Transformer ONLY on uncached windows `[reused_windows..)`
        let tail_seq_len = tail_cnn_feats.len() / d_model;
        let tail_out = if tail_seq_len > 0 {
            self.run_audio_transformer_windows(&tail_cnn_feats, tail_seq_len, win_cnn)?
        } else {
            Vec::new()
        };

        // Stitch L2 cached windows + newly encoded tail windows
        let mut full_out = Vec::with_capacity((reused_windows * win_cnn + tail_seq_len) * out_dim);
        if let Some(c) = cache.as_deref()
            && reused_windows > 0
        {
            full_out.extend_from_slice(&c.window_feats);
        }
        full_out.extend_from_slice(&tail_out);
        let total_seq = full_out.len() / out_dim;

        // Update L2 window cache if new full 8.0 s windows completed
        if let Some(c) = cache
            && full_windows > c.full_windows
        {
            let keep_elems = full_windows * win_cnn * out_dim;
            if keep_elems <= full_out.len() {
                c.window_feats.clear();
                c.window_feats.extend_from_slice(&full_out[..keep_elems]);
                c.full_windows = full_windows;
                c.mel_max = mel_max;
            }
        }

        Ok((full_out, total_seq))
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_cnn_chunk_batch(
        &mut self,
        mel_128_by_t: &[f32],
        feat_len: usize,
        start_chunk: usize,
        b: usize,
        chunk_size: usize,
        w_in: usize,
        last_valid_t: usize,
    ) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let n_mels = self.cfg.audio.num_mel_bins;
        let c_hid = self.cfg.audio.downsample_hidden_size;
        let d_model = self.cfg.audio.d_model;

        // Pack `[b, 128, w_in, 1]` FP16 into shared staging buffer
        let mut host_mel = vec![f16::ZERO; b * n_mels * w_in];
        for bi in 0..b {
            let t0 = (start_chunk + bi) * chunk_size;
            let t1 = (t0 + chunk_size).min(feat_len);
            let clen = t1 - t0;
            for f in 0..n_mels {
                let src_row = &mel_128_by_t[f * feat_len + t0..f * feat_len + t0 + clen];
                let dst_off = (bi * n_mels + f) * w_in;
                for (t, &v) in src_row.iter().enumerate() {
                    host_mel[dst_off + t] = f16::from_f32(v);
                }
            }
        }
        self.mel_in_buf.write_slice(&host_mel)?;

        let h1 = (n_mels - 1) / 2 + 1; // 64
        let w1 = (w_in - 1) / 2 + 1;
        let h2 = (h1 - 1) / 2 + 1; // 32
        let w2 = (w1 - 1) / 2 + 1;
        let h3 = (h2 - 1) / 2 + 1; // 16
        let w3 = (w2 - 1) / 2 + 1;

        let total_valid = if b > 1 {
            (b - 1) * w3 + last_valid_t
        } else {
            last_valid_t
        };

        let (s_col1, s_c1, s_col2, s_c2, s_col3, s_c3, s_reord, s_proj) = {
            let arena = self
                .audio_arena
                .as_mut()
                .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
            arena.reset();
            (
                arena.alloc_slot(b * h1 * w1 * 9 * 2)?,
                arena.alloc_slot(b * h1 * w1 * c_hid * 2)?,
                arena.alloc_slot(b * h2 * w2 * 9 * c_hid * 2)?,
                arena.alloc_slot(b * h2 * w2 * c_hid * 2)?,
                arena.alloc_slot(b * h3 * w3 * 9 * c_hid * 2)?,
                arena.alloc_slot(b * h3 * w3 * c_hid * 2)?,
                arena.alloc_slot(b * w3 * (c_hid * h3) * 2)?,
                arena.alloc_slot(b * w3 * d_model * 2)?,
            )
        };
        let arena = self
            .audio_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
        let v_col1 = arena.view_slot(s_col1)?;
        let v_c1 = arena.view_slot(s_c1)?;
        let v_col2 = arena.view_slot(s_col2)?;
        let v_c2 = arena.view_slot(s_c2)?;
        let v_col3 = arena.view_slot(s_col3)?;
        let v_c3 = arena.view_slot(s_c3)?;
        let v_reord = arena.view_slot(s_reord)?;
        let v_proj = arena.view_slot(s_proj)?;

        let wa = &self.weight_arena;
        let mut batch = self.ctx.begin_batch()?;

        // Conv2d1: [b, 128, w_in, 1] -> [b, 64, w1, 480] + bias + GELU
        let p1 = Im2ColParams {
            b: u32::try_from(b).unwrap_or(1),
            h_in: u32::try_from(n_mels).unwrap_or(128),
            w_in: u32::try_from(w_in).unwrap_or(100),
            c_in: 1,
            h_out: u32::try_from(h1).unwrap_or(64),
            w_out: u32::try_from(w1).unwrap_or(50),
        };
        batch.set_pipeline(&self.pipes.im2col)?;
        batch.set_buffer(0, self.mel_in_buf.view())?;
        batch.set_buffer(1, v_col1)?;
        batch.set_bytes(2, &p1)?;
        batch.dispatch_threads((9, b * h1 * w1, 1), (9, 8.min(b * h1 * w1), 1))?;
        self.pipes.encode_dense_gemm(
            &mut batch,
            v_col1,
            wa,
            self.conv[0],
            v_c1,
            b * h1 * w1,
            true,
            false,
        )?;

        // Conv2d2: [b, 64, w1, 480] -> [b, 32, w2, 480] + bias + GELU
        let p2 = Im2ColParams {
            b: u32::try_from(b).unwrap_or(1),
            h_in: u32::try_from(h1).unwrap_or(64),
            w_in: u32::try_from(w1).unwrap_or(50),
            c_in: u32::try_from(c_hid).unwrap_or(480),
            h_out: u32::try_from(h2).unwrap_or(32),
            w_out: u32::try_from(w2).unwrap_or(25),
        };
        batch.set_pipeline(&self.pipes.im2col)?;
        batch.set_buffer(0, v_c1)?;
        batch.set_buffer(1, v_col2)?;
        batch.set_bytes(2, &p2)?;
        batch.dispatch_threads((9 * c_hid, b * h2 * w2, 1), (64, 1, 1))?;
        self.pipes.encode_dense_gemm(
            &mut batch,
            v_col2,
            wa,
            self.conv[1],
            v_c2,
            b * h2 * w2,
            true,
            false,
        )?;

        // Conv2d3: [b, 32, w2, 480] -> [b, 16, w3, 480] + bias + GELU
        let p3 = Im2ColParams {
            b: u32::try_from(b).unwrap_or(1),
            h_in: u32::try_from(h2).unwrap_or(32),
            w_in: u32::try_from(w2).unwrap_or(25),
            c_in: u32::try_from(c_hid).unwrap_or(480),
            h_out: u32::try_from(h3).unwrap_or(16),
            w_out: u32::try_from(w3).unwrap_or(13),
        };
        batch.set_pipeline(&self.pipes.im2col)?;
        batch.set_buffer(0, v_c2)?;
        batch.set_buffer(1, v_col3)?;
        batch.set_bytes(2, &p3)?;
        batch.dispatch_threads((9 * c_hid, b * h3 * w3, 1), (64, 1, 1))?;
        self.pipes.encode_dense_gemm(
            &mut batch,
            v_col3,
            wa,
            self.conv[2],
            v_c3,
            b * h3 * w3,
            true,
            false,
        )?;

        // Reorder [b, 16, w3, 480] -> [b * w3, 7680]
        let rp = ConvReorderParams {
            b: u32::try_from(b).unwrap_or(1),
            f: u32::try_from(h3).unwrap_or(16),
            t: u32::try_from(w3).unwrap_or(13),
            c: u32::try_from(c_hid).unwrap_or(480),
        };
        batch.set_pipeline(&self.pipes.conv_reorder)?;
        batch.set_buffer(0, v_c3)?;
        batch.set_buffer(1, v_reord)?;
        batch.set_bytes(2, &rp)?;
        batch.dispatch_threads((c_hid * h3, b * w3, 1), (64, 1, 1))?;

        // conv_out: [b * w3, 7680] -> [b * w3, d_model]
        self.pipes.encode_quant_matmul(
            &mut batch,
            v_reord,
            wa,
            &self.conv_out,
            v_proj,
            b * w3,
            false,
            false,
        )?;

        // Add sinusoidal pos_emb and write compacted valid frames into `cnn_out_buf`
        let pep = PosEmbChunkParams {
            b: u32::try_from(b).unwrap_or(1),
            t: u32::try_from(w3).unwrap_or(13),
            d: u32::try_from(d_model).unwrap_or(1024),
            last_valid_t: u32::try_from(last_valid_t).unwrap_or(1),
        };
        batch.set_pipeline(&self.pipes.add_pos_emb)?;
        batch.set_buffer(0, v_proj)?;
        batch.set_buffer(1, self.pos_emb_buf.view())?;
        batch.set_buffer(2, self.cnn_out_buf.view())?;
        batch.set_bytes(3, &pep)?;
        batch.dispatch_threads((d_model, total_valid, 1), (64.min(d_model), 1, 1))?;

        batch.commit_and_wait()?;
        self.cnn_out_buf.read_vec(total_valid * d_model)
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn run_audio_transformer_windows(
        &mut self,
        cnn_feats: &[f16],
        seq_len: usize,
        win_cnn: usize,
    ) -> Result<Vec<f16>> {
        self.ensure_audio_arena()?;
        let d_model = self.cfg.audio.d_model;
        let ffn_dim = self.cfg.audio.encoder_ffn_dim;
        let n_heads = self.cfg.audio.encoder_attention_heads;
        let head_dim = d_model / n_heads;
        let out_dim = self.cfg.audio.output_dim;

        // Process at most 4 windows (`4 * 104 = 416` frames = 32 s) per GPU pass to stay well
        // inside the 52 MiB audio scratchpad while keeping all weights read once.
        let max_batch_frames = win_cnn * 4;
        let mut all_out = Vec::with_capacity(seq_len * out_dim);
        let mut frame_off = 0usize;

        while frame_off < seq_len {
            let s = (seq_len - frame_off).min(max_batch_frames);
            let slice = &cnn_feats[frame_off * d_model..(frame_off + s) * d_model];
            self.audio_io_buf.write_slice(slice)?;

            let s_u32 = u32::try_from(s).unwrap_or(1);
            let d_u32 = u32::try_from(d_model).unwrap_or(1024);
            let ffn_u32 = u32::try_from(ffn_dim).unwrap_or(4096);
            let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

            let (s_h, s_norm, s_qkv, s_attn, s_tmp, s_ff1, s_p1, s_lora) = {
                let arena = self.audio_arena.as_mut().ok_or_else(|| {
                    MetalError::Execution("audio scratch arena missing".to_owned())
                })?;
                arena.reset();
                (
                    arena.alloc_slot(s * d_model * 2)?,
                    arena.alloc_slot(s * d_model * 2)?,
                    arena.alloc_slot(s * d_model * 3 * 2)?,
                    arena.alloc_slot(s * d_model * 2)?,
                    arena.alloc_slot(s * d_model * 2)?,
                    arena.alloc_slot(s * ffn_dim * 2)?,
                    arena.alloc_slot(s * d_model * 2)?,
                    if self.max_lora_rank > 0 {
                        Some(arena.alloc_slot(s * self.max_lora_rank * 4)?)
                    } else {
                        None
                    },
                )
            };
            let arena = self
                .audio_arena
                .as_ref()
                .ok_or_else(|| MetalError::Execution("audio scratch arena missing".to_owned()))?;
            let v_h = arena.view_slot(s_h)?;
            let v_norm = arena.view_slot(s_norm)?;
            let v_qkv = arena.view_slot(s_qkv)?;
            let v_attn = arena.view_slot(s_attn)?;
            let v_tmp = arena.view_slot(s_tmp)?;
            let v_ff1 = arena.view_slot(s_ff1)?;
            let v_p1 = arena.view_slot(s_p1)?;
            let v_lora = s_lora.map(|sl| arena.view_slot(sl)).transpose()?;

            let wa = &self.weight_arena;
            let mut batch = self.ctx.begin_batch()?;

            // Copy initial CNN features from shared staging buffer into private `v_h`
            let copy_pipe = self.ctx.pipeline("copy_f16")?;
            let copy_n = u32::try_from(s * d_model).unwrap_or(1);
            batch.set_pipeline(&copy_pipe)?;
            batch.set_buffer(0, self.audio_io_buf.view())?;
            batch.set_buffer(1, v_h)?;
            batch.set_bytes(2, &copy_n)?;
            batch.dispatch_threads((s * d_model, 1, 1), (256.min(s * d_model), 1, 1))?;

            let ln_p = NormParams {
                m: s_u32,
                d: d_u32,
                eps: 1e-5,
            };
            let mha_p = WindowedMhaParams {
                seq_len: s_u32,
                n_heads: u32::try_from(n_heads).unwrap_or(16),
                head_dim: u32::try_from(head_dim).unwrap_or(64),
                win_size: u32::try_from(win_cnn).unwrap_or(104),
                scale: attn_scale,
            };
            let bias_qkv_p = BiasActParams {
                m: s_u32,
                n: d_u32 * 3,
                mode: 0,
            };
            let bias_res_p = BiasActParams {
                m: s_u32,
                n: d_u32,
                mode: 2,
            };
            let bias_gelu_p = BiasActParams {
                m: s_u32,
                n: ffn_u32,
                mode: 1,
            };

            for layer in &self.audio_layers {
                // 1. Pre-attn LayerNorm
                batch.set_pipeline(&self.pipes.layer_norm)?;
                batch.set_buffer(0, v_h)?;
                batch.set_buffer(1, layer.attn_ln_w.view(wa)?)?;
                batch.set_buffer(2, layer.attn_ln_b.view(wa)?)?;
                batch.set_buffer(3, v_norm)?;
                batch.set_bytes(4, &ln_p)?;
                batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

                // 2. Fused QKV + bias + optional Audio LoRA
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_norm,
                    wa,
                    &layer.qkv_proj,
                    v_qkv,
                    s,
                    false,
                    false,
                )?;
                batch.set_pipeline(&self.pipes.add_bias_act)?;
                batch.set_buffer(0, v_qkv)?;
                batch.set_buffer(1, layer.qkv_bias.view(wa)?)?;
                batch.set_buffer(2, v_qkv)?;
                batch.set_bytes(3, &bias_qkv_p)?;
                batch.dispatch_threads((d_model * 3, s, 1), (64, 1, 1))?;

                if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora) {
                    for &pair in &layer.q_loras {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_norm,
                            la,
                            pair,
                            low,
                            v_qkv,
                            s,
                            d_u32 * 3,
                            0,
                            1,
                        )?;
                    }
                    for &pair in &layer.k_loras {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_norm,
                            la,
                            pair,
                            low,
                            v_qkv,
                            s,
                            d_u32 * 3,
                            d_u32,
                            1,
                        )?;
                    }
                    for &pair in &layer.v_loras {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_norm,
                            la,
                            pair,
                            low,
                            v_qkv,
                            s,
                            d_u32 * 3,
                            d_u32 * 2,
                            1,
                        )?;
                    }
                }

                // 3. Block-diagonal Windowed MHA
                batch.set_pipeline(&self.pipes.windowed_mha)?;
                batch.set_buffer(0, v_qkv)?;
                batch.set_buffer(1, v_attn)?;
                batch.set_bytes(2, &mha_p)?;
                batch.dispatch_threadgroups((n_heads, s, 1), (32, 1, 1))?;

                // 4. out_proj + optional LoRA + bias + residual
                self.pipes.encode_quant_matmul(
                    &mut batch,
                    v_attn,
                    wa,
                    &layer.out_proj,
                    v_tmp,
                    s,
                    false,
                    false,
                )?;
                if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora) {
                    for &pair in &layer.out_loras {
                        self.pipes.encode_lora_pair(
                            &mut batch, v_attn, la, pair, low, v_tmp, s, d_u32, 0, 1,
                        )?;
                    }
                }
                batch.set_pipeline(&self.pipes.add_bias_act)?;
                batch.set_buffer(0, v_h)?;
                batch.set_buffer(1, layer.out_bias.view(wa)?)?;
                batch.set_buffer(2, v_tmp)?;
                batch.set_bytes(3, &bias_res_p)?;
                batch.dispatch_threads((d_model, s, 1), (64.min(d_model), 1, 1))?;

                // 5. FFN LayerNorm -> fc1 + bias + GELU -> fc2 + bias + residual
                batch.set_pipeline(&self.pipes.layer_norm)?;
                batch.set_buffer(0, v_h)?;
                batch.set_buffer(1, layer.final_ln_w.view(wa)?)?;
                batch.set_buffer(2, layer.final_ln_b.view(wa)?)?;
                batch.set_buffer(3, v_norm)?;
                batch.set_bytes(4, &ln_p)?;
                batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

                self.pipes.encode_quant_matmul(
                    &mut batch, v_norm, wa, &layer.fc1, v_ff1, s, false, false,
                )?;
                batch.set_pipeline(&self.pipes.add_bias_act)?;
                batch.set_buffer(0, v_ff1)?;
                batch.set_buffer(1, layer.fc1_bias.view(wa)?)?;
                batch.set_buffer(2, v_ff1)?;
                batch.set_bytes(3, &bias_gelu_p)?;
                batch.dispatch_threads((ffn_dim, s, 1), (64, 1, 1))?;

                self.pipes.encode_quant_matmul(
                    &mut batch, v_ff1, wa, &layer.fc2, v_tmp, s, false, false,
                )?;
                batch.set_pipeline(&self.pipes.add_bias_act)?;
                batch.set_buffer(0, v_h)?;
                batch.set_buffer(1, layer.fc2_bias.view(wa)?)?;
                batch.set_buffer(2, v_tmp)?;
                batch.set_bytes(3, &bias_res_p)?;
                batch.dispatch_threads((d_model, s, 1), (64.min(d_model), 1, 1))?;
            }

            // 6. ln_post -> proj1 (GELU) -> proj2 -> shared `audio_io_buf`
            batch.set_pipeline(&self.pipes.layer_norm)?;
            batch.set_buffer(0, v_h)?;
            batch.set_buffer(1, self.ln_post_w.view(wa)?)?;
            batch.set_buffer(2, self.ln_post_b.view(wa)?)?;
            batch.set_buffer(3, v_norm)?;
            batch.set_bytes(4, &ln_p)?;
            batch.dispatch_threadgroups((s, 1, 1), (32, 1, 1))?;

            self.pipes
                .encode_dense_gemm(&mut batch, v_norm, wa, self.proj1, v_p1, s, true, false)?;
            self.pipes.encode_dense_gemm(
                &mut batch,
                v_p1,
                wa,
                self.proj2,
                self.audio_io_buf.view(),
                s,
                false,
                false,
            )?;

            batch.commit_and_wait()?;
            let chunk_out: Vec<f16> = self.audio_io_buf.read_vec(s * out_dim)?;
            all_out.extend_from_slice(&chunk_out);
            frame_off += s;
        }
        Ok(all_out)
    }

    /// Prefills `[prefix_ids, audio_feats, suffix_ids, forced_prefix_ids]` into the 28-layer
    /// Qwen3 decoder using single-pass contiguous GPU embedding assembly (`PREFILL_CHUNK = 384`)
    /// plus exact causal KV prefix reuse over unchanged `[prefix_ids, cached_audio_windows]`,
    /// returning `(first_token_id, chosen_logprob, new_kv_offset)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if total sequence length exceeds `max_kv_slots` or Metal fails.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub fn prefill_prompt_and_audio(
        &mut self,
        prefix_ids: &[u32],
        audio_feats: &[f16],
        audio_len: usize,
        suffix_ids: &[u32],
        forced_prefix_ids: &[u32],
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32, usize)> {
        let total = prefix_ids.len() + audio_len + suffix_ids.len() + forced_prefix_ids.len();
        if total == 0 || total > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::prefill_prompt_and_audio",
                reason: format!(
                    "total prefill len {total} invalid (max={})",
                    self.max_kv_slots
                ),
            });
        }
        let h = self.cfg.text.hidden_size;

        // Exact causal KV prefix reuse: byte-identical `[prefix_ids, leading audio frames]`
        // already resident in `kv_pool` require zero recomputation.
        let mut reuse_prefix = 0usize;
        let mut reuse_audio = 0usize;
        if self.kv_pool.is_some()
            && !self.kv_prefix_ids.is_empty()
            && prefix_ids == self.kv_prefix_ids.as_slice()
        {
            reuse_prefix = prefix_ids.len();
            let cached_frames = self.kv_cached_audio_feats.len() / h;
            let max_audio_check = audio_len.min(cached_frames);
            // Step by 13 frames (1.0 s chunk) for fast exact match, then fine frames
            let mut matched = 0usize;
            while matched + 13 <= max_audio_check {
                let s = matched * h;
                let e = (matched + 13) * h;
                if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                    matched += 13;
                } else {
                    break;
                }
            }
            while matched < max_audio_check {
                let s = matched * h;
                let e = (matched + 1) * h;
                if audio_feats[s..e] == self.kv_cached_audio_feats[s..e] {
                    matched += 1;
                } else {
                    break;
                }
            }
            reuse_audio = matched;
            // Always leave at least 1 row to emit logits for token 0.
            let max_reuse = total.saturating_sub(1);
            if reuse_prefix + reuse_audio > max_reuse {
                if reuse_prefix > max_reuse {
                    reuse_prefix = max_reuse;
                    reuse_audio = 0;
                } else {
                    reuse_audio = max_reuse - reuse_prefix;
                }
            }
        }

        let rem_prefix = &prefix_ids[reuse_prefix..];
        let rem_audio_len = audio_len - reuse_audio;
        let rem_audio = &audio_feats[reuse_audio * h..audio_len * h];
        let mut tail_ids = Vec::with_capacity(suffix_ids.len() + forced_prefix_ids.len());
        tail_ids.extend_from_slice(suffix_ids);
        tail_ids.extend_from_slice(forced_prefix_ids);

        let start_pos = reuse_prefix + reuse_audio;
        let rem_total = rem_prefix.len() + rem_audio_len + tail_ids.len();

        let (id, lp) = if rem_total <= PREFILL_CHUNK {
            // Fast path (>99% of all dictations <= 28s): ONE single 28-layer CommandBatch!
            let entries: Vec<SparseBiasEntry> = biases
                .iter()
                .take(MAX_SPARSE_BIASES)
                .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                .collect();
            let out_mode = DecoderOutput::Last {
                biases: &entries,
                with_lse: collect_logprobs,
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Mixed {
                    prefix: rem_prefix,
                    audio: rem_audio,
                    audio_len: rem_audio_len,
                    tail: &tail_ids,
                },
                start_pos,
                out_mode,
            )?;
            (
                ids.first().copied().unwrap_or(0),
                lps.first().copied().unwrap_or(0.0),
            )
        } else {
            // Long >28s fallback: chunked prefill
            let mut pos = start_pos;
            let mut last = (0u32, 0.0f32);
            if !rem_prefix.is_empty() {
                let is_end = pos + rem_prefix.len() == total;
                last = self.run_decoder_tokens_chunked(
                    rem_prefix,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_prefix.len();
            }
            if rem_audio_len > 0 {
                let is_end = pos + rem_audio_len == total;
                last = self.run_decoder_embeds_chunked(
                    rem_audio,
                    rem_audio_len,
                    pos,
                    is_end,
                    biases,
                    collect_logprobs,
                )?;
                pos += rem_audio_len;
            }
            if !tail_ids.is_empty() {
                last = self.run_decoder_tokens_chunked(
                    &tail_ids,
                    pos,
                    true,
                    biases,
                    collect_logprobs,
                )?;
            }
            last
        };

        // Record exact KV prefix written for next streaming tick / final flush / recovery.
        self.kv_prefix_ids.clear();
        self.kv_prefix_ids.extend_from_slice(prefix_ids);
        self.kv_cached_audio_feats.clear();
        self.kv_cached_audio_feats
            .extend_from_slice(&audio_feats[..audio_len * h]);

        Ok((id, lp, total))
    }

    /// Prefills text-only prompt IDs (e.g. `deliver_text`) starting at KV position `0`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `prompt_ids` is empty, overflows `max_kv_slots`, or Metal fails.
    pub fn prefill_text_only(&mut self, prompt_ids: &[u32]) -> Result<(u32, f32, usize)> {
        if prompt_ids.is_empty() || prompt_ids.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::prefill_text_only",
                reason: format!("prompt len {} invalid", prompt_ids.len()),
            });
        }
        // Invalidate audio KV prefix cache because text-only prompt overwrites KV from pos 0.
        self.kv_prefix_ids.clear();
        self.kv_cached_audio_feats.clear();
        let (id, lp) = self.run_decoder_tokens_chunked(prompt_ids, 0, true, &[], false)?;
        Ok((id, lp, prompt_ids.len()))
    }

    /// Runs a single autoregressive decoder step at `pos` with optional sparse hotword biases,
    /// returning `(next_token_id, chosen_logprob)`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if `pos >= max_kv_slots` or Metal fails.
    pub fn decode_step_with_biases(
        &mut self,
        token_id: u32,
        pos: usize,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        if pos >= self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::decode_step_with_biases",
                reason: format!("pos {pos} >= max_kv_slots {}", self.max_kv_slots),
            });
        }
        let entries: Vec<SparseBiasEntry> = biases
            .iter()
            .take(MAX_SPARSE_BIASES)
            .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
            .collect();
        let (ids, lps) = self.run_decoder_chunk(
            DecoderInput::Tokens(&[token_id]),
            pos,
            DecoderOutput::All {
                biases: &entries,
                with_lse: collect_logprobs,
            },
        )?;
        Ok((
            ids.first().copied().unwrap_or(0),
            lps.first().copied().unwrap_or(0.0),
        ))
    }

    /// Runs parallel speculative verification over `tokens` (`<= 16` tokens) starting at
    /// `start_pos`, applying per-position sparse hotword biases directly on GPU and returning
    /// `(predicted_ids, chosen_logprobs)` (`tokens.len() * 8` bytes GPU->CPU transfer!).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if sequence overflows `max_kv_slots` or Metal fails.
    pub fn verify_batch_with_biases(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        step_biases: Option<&[Vec<(u32, f32)>]>,
        collect_logprobs: bool,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        if tokens.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        if start_pos + tokens.len() > self.max_kv_slots {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalQwen3Asr::verify_batch_with_biases",
                reason: format!(
                    "verify end {} exceeds max_kv_slots {}",
                    start_pos + tokens.len(),
                    self.max_kv_slots
                ),
            });
        }
        let mut all_ids = Vec::with_capacity(tokens.len());
        let mut all_lps = Vec::with_capacity(tokens.len());
        let mut off = 0usize;
        while off < tokens.len() {
            let chunk_len = (tokens.len() - off).min(16);
            let mut entries = Vec::new();
            if let Some(sb) = step_biases {
                for local_r in 0..chunk_len {
                    if let Some(row_b) = sb.get(off + local_r) {
                        let r_u32 = u32::try_from(local_r).unwrap_or(0);
                        for &(col, bias) in row_b {
                            if entries.len() < MAX_SPARSE_BIASES {
                                entries.push(SparseBiasEntry {
                                    row: r_u32,
                                    col,
                                    bias,
                                });
                            }
                        }
                    }
                }
            }
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + chunk_len]),
                start_pos + off,
                DecoderOutput::All {
                    biases: &entries,
                    with_lse: collect_logprobs,
                },
            )?;
            all_ids.extend_from_slice(&ids);
            all_lps.extend_from_slice(&lps);
            off += chunk_len;
        }
        Ok((all_ids, all_lps))
    }

    fn run_decoder_tokens_chunked(
        &mut self,
        tokens: &[u32],
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < tokens.len() {
            let len = (tokens.len() - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == tokens.len());
            let entries: Vec<SparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Tokens(&tokens[off..off + len]),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    #[allow(clippy::too_many_arguments)]
    fn run_decoder_embeds_chunked(
        &mut self,
        embeds: &[f16],
        seq_len: usize,
        start_pos: usize,
        emit_last: bool,
        biases: &[(u32, f32)],
        collect_logprobs: bool,
    ) -> Result<(u32, f32)> {
        let h = self.cfg.text.hidden_size;
        let mut off = 0usize;
        let mut last = (0u32, 0.0f32);
        while off < seq_len {
            let len = (seq_len - off).min(PREFILL_CHUNK);
            let is_final_chunk = emit_last && (off + len == seq_len);
            let entries: Vec<SparseBiasEntry> = if is_final_chunk {
                biases
                    .iter()
                    .take(MAX_SPARSE_BIASES)
                    .map(|&(col, bias)| SparseBiasEntry { row: 0, col, bias })
                    .collect()
            } else {
                Vec::new()
            };
            let out_mode = if is_final_chunk {
                DecoderOutput::Last {
                    biases: &entries,
                    with_lse: collect_logprobs,
                }
            } else {
                DecoderOutput::KvOnly
            };
            let (ids, lps) = self.run_decoder_chunk(
                DecoderInput::Embeds(&embeds[off * h..(off + len) * h], len),
                start_pos + off,
                out_mode,
            )?;
            if is_final_chunk {
                last = (
                    ids.first().copied().unwrap_or(0),
                    lps.first().copied().unwrap_or(0.0),
                );
            }
            off += len;
        }
        Ok(last)
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn run_decoder_chunk(
        &mut self,
        input: DecoderInput<'_>,
        start_pos: usize,
        output_mode: DecoderOutput<'_>,
    ) -> Result<(Vec<u32>, Vec<f32>)> {
        self.ensure_decoder_memory()?;
        let m = match input {
            DecoderInput::Tokens(t) => t.len(),
            DecoderInput::Embeds(_, len) => len,
            DecoderInput::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => prefix.len() + audio_len + tail.len(),
        };
        match input {
            DecoderInput::Tokens(t) => self.token_ids_buf.write_slice(t)?,
            DecoderInput::Embeds(e, _) => self.embed_in_buf.write_slice(e)?,
            DecoderInput::Mixed {
                prefix,
                audio,
                audio_len,
                tail,
            } => {
                if !prefix.is_empty() || !tail.is_empty() {
                    let mut all_toks = Vec::with_capacity(prefix.len() + tail.len());
                    all_toks.extend_from_slice(prefix);
                    all_toks.extend_from_slice(tail);
                    self.token_ids_buf.write_slice(&all_toks)?;
                }
                if audio_len > 0 {
                    self.embed_in_buf.write_slice(audio)?;
                }
            }
        }

        let mut offsets = Vec::with_capacity(m);
        for i in 0..m {
            let p = start_pos + i;
            offsets.push(u32::try_from(p).unwrap_or(0));
        }
        self.rope_offsets_buf.write_slice(&offsets)?;
        self.write_slots_buf.write_slice(&offsets)?;

        let (bias_entries, with_lse) = match output_mode {
            DecoderOutput::KvOnly => (&[][..], false),
            DecoderOutput::Last { biases, with_lse } | DecoderOutput::All { biases, with_lse } => {
                (biases, with_lse)
            }
        };
        if !bias_entries.is_empty() {
            self.sparse_bias_buf.write_slice(bias_entries)?;
        }

        let tcfg = &self.cfg.text;
        let q_dim = tcfg.num_attention_heads * tcfg.head_dim;
        let kv_dim = tcfg.num_key_value_heads * tcfg.head_dim;
        let qkv_stride = q_dim + 2 * kv_dim;
        let m_u32 = u32::try_from(m).unwrap_or(1);
        let h_u32 = u32::try_from(tcfg.hidden_size).unwrap_or(2048);
        let n_heads_u32 = u32::try_from(tcfg.num_attention_heads).unwrap_or(16);
        let n_kv_u32 = u32::try_from(tcfg.num_key_value_heads).unwrap_or(8);
        let head_dim_u32 = u32::try_from(tcfg.head_dim).unwrap_or(128);
        let vocab_u32 = u32::try_from(tcfg.vocab_size).unwrap_or(151_936);
        let q_dim_u32 = u32::try_from(q_dim).unwrap_or(2048);
        let kv_dim_u32 = u32::try_from(kv_dim).unwrap_or(1024);
        let qkv_stride_u32 = u32::try_from(qkv_stride).unwrap_or(4096);
        let inter_u32 = u32::try_from(tcfg.intermediate_size).unwrap_or(6144);
        let attn_scale = 1.0_f32 / (tcfg.head_dim as f32).sqrt();

        let need_gu_raw = m > 8
            || self
                .decoder_loras
                .iter()
                .any(DecoderLoraSlot::has_gate_or_up)
            || !matches!(self.cfg.quantization.decoder_bits, 3 | 4);
        let logits_rows = match output_mode {
            DecoderOutput::KvOnly => 0,
            DecoderOutput::Last { .. } => 1,
            DecoderOutput::All { .. } => m,
        };

        let (
            s_hidden,
            s_normed,
            s_qkv,
            s_q_rot,
            s_attn,
            s_mlp,
            s_gu_raw,
            s_lora_low,
            s_logits,
            s_pvals,
            s_pidxs,
            s_psums,
        ) = {
            let arena = self
                .decoder_arena
                .as_mut()
                .ok_or_else(|| MetalError::Execution("decoder scratch arena missing".to_owned()))?;
            arena.reset();
            (
                arena.alloc_slot(m * tcfg.hidden_size * 2)?,
                arena.alloc_slot(m * tcfg.hidden_size * 2)?,
                arena.alloc_slot(m * qkv_stride * 2)?,
                arena.alloc_slot(m * q_dim * 2)?,
                arena.alloc_slot(m * q_dim * 2)?,
                arena.alloc_slot(m * tcfg.intermediate_size * 2)?,
                if need_gu_raw {
                    Some(arena.alloc_slot(m * tcfg.intermediate_size * 4)?)
                } else {
                    None
                },
                if self.max_lora_rank > 0 {
                    Some(arena.alloc_slot(m * self.max_lora_rank * 4)?)
                } else {
                    None
                },
                if logits_rows > 0 {
                    Some(arena.alloc_slot(logits_rows * tcfg.vocab_size * 2)?)
                } else {
                    None
                },
                if logits_rows > 0 {
                    Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
                } else {
                    None
                },
                if logits_rows > 0 {
                    Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
                } else {
                    None
                },
                if logits_rows > 0 && with_lse {
                    Some(arena.alloc_slot(logits_rows * ARGMAX_BLOCKS * 4)?)
                } else {
                    None
                },
            )
        };
        let arena = self
            .decoder_arena
            .as_ref()
            .ok_or_else(|| MetalError::Execution("decoder scratch arena missing".to_owned()))?;
        let v_hidden = arena.view_slot(s_hidden)?;
        let v_normed = arena.view_slot(s_normed)?;
        let v_qkv = arena.view_slot(s_qkv)?;
        let v_q_rot = arena.view_slot(s_q_rot)?;
        let v_attn = arena.view_slot(s_attn)?;
        let v_mlp = arena.view_slot(s_mlp)?;
        let v_gu_raw = s_gu_raw.map(|s| arena.view_slot(s)).transpose()?;
        let v_lora_low = s_lora_low.map(|s| arena.view_slot(s)).transpose()?;
        let v_logits = s_logits.map(|s| arena.view_slot(s)).transpose()?;
        let v_pvals = s_pvals.map(|s| arena.view_slot(s)).transpose()?;
        let v_pidxs = s_pidxs.map(|s| arena.view_slot(s)).transpose()?;
        let v_psums = s_psums.map(|s| arena.view_slot(s)).transpose()?;

        let kv_pool = self
            .kv_pool
            .as_ref()
            .ok_or_else(|| MetalError::Execution("decoder kv pool missing".to_owned()))?;
        let wa = &self.weight_arena;

        let mut batch = self.ctx.begin_batch()?;

        // 1. Assemble initial `[m, hidden]` FP16 hidden states directly on GPU
        match input {
            DecoderInput::Tokens(_) => {
                let emb_pipe = self.pipes.embed_pipe(self.embed_tokens.bits)?;
                let emb_p = EmbedParams {
                    m: m_u32,
                    hidden: h_u32,
                    g: self.embed_tokens.group_size,
                    vocab_size: vocab_u32,
                };
                batch.set_pipeline(emb_pipe)?;
                batch.set_buffer(0, self.token_ids_buf.view())?;
                batch.set_buffer(1, self.embed_tokens.w_q.view(wa)?)?;
                batch.set_buffer(2, self.embed_tokens.scales.view(wa)?)?;
                batch.set_buffer(3, self.embed_tokens.biases.view(wa)?)?;
                batch.set_buffer(4, v_hidden)?;
                batch.set_bytes(5, &emb_p)?;
                batch
                    .dispatch_threads((tcfg.hidden_size, m, 1), (64.min(tcfg.hidden_size), 1, 1))?;
            }
            DecoderInput::Embeds(_, _) => {
                let count = u32::try_from(m * tcfg.hidden_size).unwrap_or(1);
                batch.set_pipeline(&self.pipes.copy_f16)?;
                batch.set_buffer(0, self.embed_in_buf.view())?;
                batch.set_buffer(1, v_hidden)?;
                batch.set_bytes(2, &count)?;
                batch.dispatch_threads(
                    (m * tcfg.hidden_size, 1, 1),
                    (256.min(m * tcfg.hidden_size), 1, 1),
                )?;
            }
            DecoderInput::Mixed {
                prefix,
                audio_len,
                tail,
                ..
            } => {
                let emb_pipe = self.pipes.embed_pipe(self.embed_tokens.bits)?;
                let row_bytes = tcfg.hidden_size * 2;
                let mut row_off = 0usize;
                if !prefix.is_empty() {
                    let p_len = prefix.len();
                    let dst =
                        arena.view_slot((s_hidden.0 + row_off * row_bytes, p_len * row_bytes))?;
                    let emb_p = EmbedParams {
                        m: u32::try_from(p_len).unwrap_or(1),
                        hidden: h_u32,
                        g: self.embed_tokens.group_size,
                        vocab_size: vocab_u32,
                    };
                    batch.set_pipeline(emb_pipe)?;
                    batch.set_buffer(0, self.token_ids_buf.slice(0, p_len * 4)?)?;
                    batch.set_buffer(1, self.embed_tokens.w_q.view(wa)?)?;
                    batch.set_buffer(2, self.embed_tokens.scales.view(wa)?)?;
                    batch.set_buffer(3, self.embed_tokens.biases.view(wa)?)?;
                    batch.set_buffer(4, dst)?;
                    batch.set_bytes(5, &emb_p)?;
                    batch.dispatch_threads(
                        (tcfg.hidden_size, p_len, 1),
                        (64.min(tcfg.hidden_size), 1, 1),
                    )?;
                    row_off += p_len;
                }
                if audio_len > 0 {
                    let dst = arena
                        .view_slot((s_hidden.0 + row_off * row_bytes, audio_len * row_bytes))?;
                    let count = u32::try_from(audio_len * tcfg.hidden_size).unwrap_or(1);
                    batch.set_pipeline(&self.pipes.copy_f16)?;
                    batch.set_buffer(0, self.embed_in_buf.view())?;
                    batch.set_buffer(1, dst)?;
                    batch.set_bytes(2, &count)?;
                    batch.dispatch_threads(
                        (audio_len * tcfg.hidden_size, 1, 1),
                        (256.min(audio_len * tcfg.hidden_size), 1, 1),
                    )?;
                    row_off += audio_len;
                }
                if !tail.is_empty() {
                    let t_len = tail.len();
                    let dst =
                        arena.view_slot((s_hidden.0 + row_off * row_bytes, t_len * row_bytes))?;
                    let emb_p = EmbedParams {
                        m: u32::try_from(t_len).unwrap_or(1),
                        hidden: h_u32,
                        g: self.embed_tokens.group_size,
                        vocab_size: vocab_u32,
                    };
                    batch.set_pipeline(emb_pipe)?;
                    batch.set_buffer(0, self.token_ids_buf.slice(prefix.len() * 4, t_len * 4)?)?;
                    batch.set_buffer(1, self.embed_tokens.w_q.view(wa)?)?;
                    batch.set_buffer(2, self.embed_tokens.scales.view(wa)?)?;
                    batch.set_buffer(3, self.embed_tokens.biases.view(wa)?)?;
                    batch.set_buffer(4, dst)?;
                    batch.set_bytes(5, &emb_p)?;
                    batch.dispatch_threads(
                        (tcfg.hidden_size, t_len, 1),
                        (64.min(tcfg.hidden_size), 1, 1),
                    )?;
                }
            }
        }

        let norm_p = NormParams {
            m: m_u32,
            d: h_u32,
            eps: tcfg.rms_norm_eps,
        };
        let qk_p = QkRopeParams {
            m: m_u32,
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            eps: tcfg.rms_norm_eps,
            rope_theta: tcfg.rope_theta,
            has_qk_norm: 1,
        };
        let attn_p = CausalAttnParams {
            m: m_u32,
            start_pos: u32::try_from(start_pos).unwrap_or(0),
            n_heads: n_heads_u32,
            n_kv: n_kv_u32,
            head_dim: head_dim_u32,
            scale: attn_scale,
        };

        // 2. All 28 causal Qwen3 decoder layers in ONE CommandBatch
        for (l_idx, layer) in self.decoder_layers.iter().enumerate() {
            let k_view = kv_pool.slice(l_idx * 2 * self.kv_layer_bytes, self.kv_layer_bytes)?;
            let v_view =
                kv_pool.slice((l_idx * 2 + 1) * self.kv_layer_bytes, self.kv_layer_bytes)?;
            let dl = &self.decoder_loras[l_idx];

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
            if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora_low) {
                for &pair in &dl.q {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        la,
                        pair,
                        low,
                        v_qkv,
                        m,
                        qkv_stride_u32,
                        0,
                        1,
                    )?;
                }
                for &pair in &dl.k {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        la,
                        pair,
                        low,
                        v_qkv,
                        m,
                        qkv_stride_u32,
                        q_dim_u32,
                        1,
                    )?;
                }
                for &pair in &dl.v {
                    self.pipes.encode_lora_pair(
                        &mut batch,
                        v_normed,
                        la,
                        pair,
                        low,
                        v_qkv,
                        m,
                        qkv_stride_u32,
                        q_dim_u32 + kv_dim_u32,
                        1,
                    )?;
                }
            }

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
                (tcfg.num_attention_heads + tcfg.num_key_value_heads, m, 1),
                (tcfg.head_dim / 2, 1, 1),
            )?;

            batch.set_pipeline(&self.pipes.causal_gqa_attn)?;
            batch.set_buffer(0, v_q_rot)?;
            batch.set_buffer(1, k_view)?;
            batch.set_buffer(2, v_view)?;
            batch.set_buffer(3, v_attn)?;
            batch.set_bytes(4, &attn_p)?;
            batch.dispatch_threadgroups((tcfg.num_attention_heads, m, 1), (128, 1, 1))?;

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
            if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora_low) {
                for &pair in &dl.o {
                    self.pipes.encode_lora_pair(
                        &mut batch, v_attn, la, pair, low, v_hidden, m, h_u32, 0, 1,
                    )?;
                }
            }

            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, v_hidden)?;
            batch.set_buffer(1, layer.post_attn_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &norm_p)?;
            batch.dispatch_threadgroups((m, 1, 1), (32, 1, 1))?;

            if need_gu_raw && let Some(raw_gu) = v_gu_raw {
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
                if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora_low) {
                    for &pair in &dl.gate {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_normed,
                            la,
                            pair,
                            low,
                            raw_gu,
                            m,
                            inter_u32 * 2,
                            0,
                            2,
                        )?;
                    }
                    for &pair in &dl.up {
                        self.pipes.encode_lora_pair(
                            &mut batch,
                            v_normed,
                            la,
                            pair,
                            low,
                            raw_gu,
                            m,
                            inter_u32 * 2,
                            1,
                            2,
                        )?;
                    }
                }
                let sp = SwiGluParams {
                    m: m_u32,
                    inter: inter_u32,
                };
                batch.set_pipeline(&self.pipes.swiglu_interleaved)?;
                batch.set_buffer(0, raw_gu)?;
                batch.set_buffer(1, v_mlp)?;
                batch.set_bytes(2, &sp)?;
                batch.dispatch_threads(
                    (tcfg.intermediate_size, m, 1),
                    (64.min(tcfg.intermediate_size), 1, 1),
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
            if let (Some(la), Some(low)) = (self.lora_arena.as_ref(), v_lora_low) {
                for &pair in &dl.down {
                    self.pipes.encode_lora_pair(
                        &mut batch, v_mlp, la, pair, low, v_hidden, m, h_u32, 0, 1,
                    )?;
                }
            }
        }

        // 3. Optional final norm + tied LM head + sparse hotword bias + fused GPU argmax(+LSE)
        if logits_rows > 0 {
            let (Some(lg_v), Some(part_vals), Some(part_idxs)) = (v_logits, v_pvals, v_pidxs)
            else {
                return Err(MetalError::Execution("argmax scratch missing".to_owned()));
            };
            let lr_u32 = u32::try_from(logits_rows).unwrap_or(1);
            let norm_in = if logits_rows == 1 && m > 1 {
                let off = (m - 1) * tcfg.hidden_size * 2;
                arena.view_slot((s_hidden.0 + off, tcfg.hidden_size * 2))?
            } else {
                v_hidden
            };
            let fn_p = NormParams {
                m: lr_u32,
                d: h_u32,
                eps: tcfg.rms_norm_eps,
            };
            batch.set_pipeline(&self.pipes.rms_norm)?;
            batch.set_buffer(0, norm_in)?;
            batch.set_buffer(1, self.final_norm.view(wa)?)?;
            batch.set_buffer(2, v_normed)?;
            batch.set_bytes(3, &fn_p)?;
            batch.dispatch_threadgroups((logits_rows, 1, 1), (32, 1, 1))?;

            self.pipes.encode_quant_matmul(
                &mut batch,
                v_normed,
                wa,
                &self.embed_tokens,
                lg_v,
                logits_rows,
                false,
                false,
            )?;

            if !bias_entries.is_empty() {
                let sp = SparseBiasParams {
                    count: u32::try_from(bias_entries.len()).unwrap_or(0),
                    vocab_size: vocab_u32,
                };
                batch.set_pipeline(&self.pipes.apply_sparse_biases)?;
                batch.set_buffer(0, lg_v)?;
                batch.set_buffer(1, self.sparse_bias_buf.view())?;
                batch.set_bytes(2, &sp)?;
                batch.dispatch_threads(
                    (bias_entries.len(), 1, 1),
                    (64.min(bias_entries.len().max(1)), 1, 1),
                )?;
            }

            let ap = ArgmaxParams {
                m: lr_u32,
                n: vocab_u32,
                num_blocks: u32::try_from(ARGMAX_BLOCKS).unwrap_or(256),
            };
            if with_lse {
                let Some(part_sums) = v_psums else {
                    return Err(MetalError::Execution(
                        "argmax_lse partial_sums missing".to_owned(),
                    ));
                };
                batch.set_pipeline(&self.pipes.argmax_lse_s1)?;
                batch.set_buffer(0, lg_v)?;
                batch.set_buffer(1, part_vals)?;
                batch.set_buffer(2, part_idxs)?;
                batch.set_buffer(3, part_sums)?;
                batch.set_bytes(4, &ap)?;
                batch.dispatch_threadgroups((ARGMAX_BLOCKS, logits_rows, 1), (256, 1, 1))?;

                batch.set_pipeline(&self.pipes.argmax_lse_s2)?;
                batch.set_buffer(0, part_vals)?;
                batch.set_buffer(1, part_idxs)?;
                batch.set_buffer(2, part_sums)?;
                batch.set_buffer(3, self.argmax_ids_buf.view())?;
                batch.set_buffer(4, self.argmax_lps_buf.view())?;
                batch.set_bytes(5, &ap)?;
                batch.dispatch_threadgroups((1, logits_rows, 1), (256, 1, 1))?;
            } else {
                batch.set_pipeline(&self.pipes.argmax_s1)?;
                batch.set_buffer(0, lg_v)?;
                batch.set_buffer(1, part_vals)?;
                batch.set_buffer(2, part_idxs)?;
                batch.set_bytes(3, &ap)?;
                batch.dispatch_threadgroups((ARGMAX_BLOCKS, logits_rows, 1), (256, 1, 1))?;

                batch.set_pipeline(&self.pipes.argmax_s2)?;
                batch.set_buffer(0, part_vals)?;
                batch.set_buffer(1, part_idxs)?;
                batch.set_buffer(2, self.argmax_ids_buf.view())?;
                batch.set_bytes(3, &ap)?;
                batch.dispatch_threadgroups((1, logits_rows, 1), (256, 1, 1))?;
            }
        }

        batch.commit_and_wait()?;
        if logits_rows == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        let ids: Vec<u32> = self.argmax_ids_buf.read_vec(logits_rows)?;
        let lps: Vec<f32> = if with_lse {
            self.argmax_lps_buf.read_vec(logits_rows)?
        } else {
            vec![0.0_f32; logits_rows]
        };
        Ok((ids, lps))
    }
}

#[derive(Clone, Copy)]
enum DecoderInput<'a> {
    Tokens(&'a [u32]),
    Embeds(&'a [f16], usize),
    Mixed {
        prefix: &'a [u32],
        audio: &'a [f16],
        audio_len: usize,
        tail: &'a [u32],
    },
}

#[derive(Clone, Copy)]
enum DecoderOutput<'a> {
    KvOnly,
    Last {
        biases: &'a [SparseBiasEntry],
        with_lse: bool,
    },
    All {
        biases: &'a [SparseBiasEntry],
        with_lse: bool,
    },
}
