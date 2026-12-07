//! Zero-MLX single-buffer safetensors loader for Chime Qwen3 BI-12L (`clade:RFC-66`).
//!
//! Packs ALL 304 model tensors (including row-fused `qkv_proj` and `gate_up_proj`) into ONE single
//! 256-byte-aligned `MetalBuffer` (`weight_arena`), eliminating per-command-buffer `IOAccelerator`
//! wire/unwire churn across ~192 separate buffers while remaining 100% macOS 14.0+ compatible!

use std::{fs, path::Path};

use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::{
    buffer::{ARENA_ALIGN, BufferView, MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
};

/// Quantization section inside `config.json`.
#[derive(Debug, Clone, Copy, Deserialize)]
pub struct MetalQuantConfig {
    /// Linear layer weight bit width (`4` or `8`).
    #[serde(default = "default_bits")]
    pub bits: u32,
    /// Affine quantization group size (`64` or `128`).
    #[serde(default = "default_group_size")]
    pub group_size: u32,
    /// Optional separate bit width for `embed_tokens` (typically `8`).
    #[serde(default)]
    pub embed_bits: Option<u32>,
}

const fn default_bits() -> u32 {
    4
}
const fn default_group_size() -> u32 {
    64
}

impl Default for MetalQuantConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 64,
            embed_bits: Some(8),
        }
    }
}

/// Model architecture hyperparameters parsed from `config.json`.
#[derive(Debug, Clone, Deserialize)]
pub struct MetalModelConfig {
    /// Vocabulary size (`36864` for BI-12L).
    pub vocab_size: usize,
    /// Hidden dimension (`1024` for BI-12L).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072` for BI-12L).
    pub intermediate_size: usize,
    /// Number of Transformer layers (`12` for BI-12L).
    pub num_hidden_layers: usize,
    /// Number of query attention heads (`16` for BI-12L).
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (`8` for BI-12L).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128` for BI-12L).
    #[serde(default = "default_head_dim")]
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    #[serde(default = "default_eps")]
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Self-Normalizing LM Head log partition constant (`Some(12.521881)` for BI-12L SNLM).
    #[serde(default)]
    pub snlm_log_z: Option<f32>,
    /// Quantization metadata.
    #[serde(default)]
    pub quantization: MetalQuantConfig,
}

const fn default_head_dim() -> usize {
    128
}
const fn default_eps() -> f32 {
    1e-6
}
const fn default_rope_theta() -> f32 {
    1_000_000.0
}

/// Byte span `(offset, len)` inside [`LoadedBi12lWeights::weight_arena`].
#[derive(Debug, Clone, Copy)]
pub struct WeightSpan {
    /// 256-byte aligned byte offset in `weight_arena`.
    pub offset: usize,
    /// Tensor byte length.
    pub len: usize,
}

impl WeightSpan {
    /// Borrows this span from `arena` as a [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if out of bounds.
    #[inline]
    pub fn view(self, arena: &MetalBuffer) -> Result<BufferView<'_>> {
        arena.slice(self.offset, self.len)
    }
}

/// Affine group-quantized linear projection stored inside the unified weight arena.
#[derive(Debug, Clone, Copy)]
pub struct QuantLinear {
    /// Packed quantized weight bytes (`[out_dim, in_dim * bits / 8]`).
    pub w_q: WeightSpan,
    /// Per-group FP16 scales (`[out_dim, in_dim / group_size]`).
    pub scales: WeightSpan,
    /// Per-group FP16 biases (`[out_dim, in_dim / group_size]`).
    pub biases: WeightSpan,
    /// Output dimension `N`.
    pub out_dim: u32,
    /// Input dimension `K`.
    pub in_dim: u32,
    /// Quantization bits (`4` or `8`).
    pub bits: u32,
    /// Quantization group size (`64` or `128`).
    pub group_size: u32,
}

/// One fused Qwen3 Transformer decoder layer addressed into the unified weight arena.
#[derive(Debug, Clone, Copy)]
pub struct MetalQwen3Layer {
    /// Pre-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub input_norm: WeightSpan,
    /// Fused `[q_proj; k_proj; v_proj]` 4-bit projection `[q_dim + 2*kv_dim, hidden_size]`.
    pub qkv_proj: QuantLinear,
    /// Per-head FP16 Q `RMSNorm` weights `[head_dim]`.
    pub q_norm: WeightSpan,
    /// Per-head FP16 K `RMSNorm` weights `[head_dim]`.
    pub k_norm: WeightSpan,
    /// Attention output 4-bit projection `[hidden_size, q_dim]`.
    pub o_proj: QuantLinear,
    /// Post-attention FP16 `RMSNorm` weights `[hidden_size]`.
    pub post_attn_norm: WeightSpan,
    /// Fused `[gate_proj; up_proj]` 4-bit projection `[2*intermediate_size, hidden_size]`.
    pub gate_up_proj: QuantLinear,
    /// MLP down 4-bit projection `[hidden_size, intermediate_size]`.
    pub down_proj: QuantLinear,
}

/// Full loaded BI-12L weight bundle packed into ONE single Metal GPU buffer.
#[derive(Debug)]
pub struct LoadedBi12lWeights {
    /// Parsed model configuration.
    pub config: MetalModelConfig,
    /// Single unified GPU buffer holding all weights (1 `MTLBuffer` instead of 192!).
    pub weight_arena: MetalBuffer,
    /// Tied 8-bit group-quantized token embeddings / LM head `[vocab_size, hidden_size]`.
    pub embed_tokens: QuantLinear,
    /// Transformer layers (`0..num_hidden_layers`).
    pub layers: Vec<MetalQwen3Layer>,
    /// Final FP16 `RMSNorm` weights `[hidden_size]`.
    pub final_norm: WeightSpan,
    /// Total GPU weight bytes loaded.
    pub weight_bytes: usize,
}

pub(crate) struct ArenaBuilder<'a> {
    chunks: Vec<(usize, Vec<&'a [u8]>)>,
    cursor: usize,
}

impl<'a> ArenaBuilder<'a> {
    pub(crate) const fn new() -> Self {
        Self {
            chunks: Vec::new(),
            cursor: 0,
        }
    }

    pub(crate) fn push_slices(&mut self, slices: Vec<&'a [u8]>) -> WeightSpan {
        let offset = (self.cursor + (ARENA_ALIGN - 1)) & !(ARENA_ALIGN - 1);
        let len: usize = slices.iter().map(|s| s.len()).sum();
        self.chunks.push((offset, slices));
        self.cursor = offset + len.max(16);
        WeightSpan { offset, len }
    }

    pub(crate) fn build(self, ctx: &MetalContext) -> Result<(MetalBuffer, usize)> {
        let mut buf = ctx.alloc_buffer(self.cursor, StorageMode::Shared)?;
        for (offset, slices) in self.chunks {
            let mut pos = offset;
            for s in slices {
                buf.write_bytes(pos, s)?;
                pos += s.len();
            }
        }
        Ok((buf, self.cursor))
    }
}

fn require_tensor<'a>(
    st: &'a SafeTensors<'a>,
    name: &str,
    expected_dtype: Dtype,
) -> Result<(Vec<usize>, &'a [u8])> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    if view.dtype() != expected_dtype {
        return Err(MetalError::Weights(format!(
            "tensor `{name}` expected dtype {expected_dtype:?}, got {:?}",
            view.dtype()
        )));
    }
    Ok((view.shape().to_vec(), view.data()))
}

pub(crate) fn plan_quant_linear<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    prefixes: &[String],
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let mut w_slices = Vec::with_capacity(prefixes.len());
    let mut s_slices = Vec::with_capacity(prefixes.len());
    let mut b_slices = Vec::with_capacity(prefixes.len());
    let mut total_out = 0usize;
    let mut common_in_groups: Option<usize> = None;

    for prefix in prefixes {
        let (w_shape, w_bytes) = require_tensor(st, &format!("{prefix}.weight"), Dtype::U32)?;
        let (s_shape, s_bytes) = require_tensor(st, &format!("{prefix}.scales"), Dtype::F16)?;
        let (_b_shape, b_bytes) = require_tensor(st, &format!("{prefix}.biases"), Dtype::F16)?;
        if w_shape.len() != 2 || s_shape.len() != 2 {
            return Err(MetalError::Weights(format!(
                "expected 2D quantized tensors for `{prefix}`"
            )));
        }
        if let Some(prev) = common_in_groups {
            if prev != s_shape[1] {
                return Err(MetalError::Weights(format!(
                    "mismatched input dims while fusing `{prefix}`"
                )));
            }
        } else {
            common_in_groups = Some(s_shape[1]);
        }
        total_out += w_shape[0];
        w_slices.push(w_bytes);
        s_slices.push(s_bytes);
        b_slices.push(b_bytes);
    }

    let out_dim =
        u32::try_from(total_out).map_err(|_| MetalError::Weights("out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(common_in_groups.unwrap_or(0))
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("in_dim overflow".to_owned()))?;

    let w_q = builder.push_slices(w_slices);
    let scales = builder.push_slices(s_slices);
    let biases = builder.push_slices(b_slices);
    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn plan_interleaved_gate_up<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    gate_prefix: &str,
    up_prefix: &str,
    bits: u32,
    group_size: u32,
) -> Result<QuantLinear> {
    let (gate_w_shape, gate_w_bytes) =
        require_tensor(st, &format!("{gate_prefix}.weight"), Dtype::U32)?;
    let (gate_scale_shape, gate_scale_bytes) =
        require_tensor(st, &format!("{gate_prefix}.scales"), Dtype::F16)?;
    let (_, gate_bias_bytes) = require_tensor(st, &format!("{gate_prefix}.biases"), Dtype::F16)?;
    let (up_w_shape, up_w_bytes) = require_tensor(st, &format!("{up_prefix}.weight"), Dtype::U32)?;
    let (up_scale_shape, up_scale_bytes) =
        require_tensor(st, &format!("{up_prefix}.scales"), Dtype::F16)?;
    let (_, up_bias_bytes) = require_tensor(st, &format!("{up_prefix}.biases"), Dtype::F16)?;

    if gate_w_shape != up_w_shape
        || gate_scale_shape != up_scale_shape
        || gate_w_shape.len() != 2
        || gate_scale_shape.len() != 2
    {
        return Err(MetalError::Weights(format!(
            "mismatched gate/up shapes for `{gate_prefix}` and `{up_prefix}`"
        )));
    }
    let inter = gate_w_shape[0];
    let w_row_bytes = gate_w_bytes.len() / inter;
    let s_row_bytes = gate_scale_bytes.len() / inter;
    let b_row_bytes = gate_bias_bytes.len() / inter;

    let mut w_slices = Vec::with_capacity(inter * 2);
    let mut s_slices = Vec::with_capacity(inter * 2);
    let mut b_slices = Vec::with_capacity(inter * 2);
    for r in 0..inter {
        w_slices.push(&gate_w_bytes[r * w_row_bytes..(r + 1) * w_row_bytes]);
        w_slices.push(&up_w_bytes[r * w_row_bytes..(r + 1) * w_row_bytes]);
        s_slices.push(&gate_scale_bytes[r * s_row_bytes..(r + 1) * s_row_bytes]);
        s_slices.push(&up_scale_bytes[r * s_row_bytes..(r + 1) * s_row_bytes]);
        b_slices.push(&gate_bias_bytes[r * b_row_bytes..(r + 1) * b_row_bytes]);
        b_slices.push(&up_bias_bytes[r * b_row_bytes..(r + 1) * b_row_bytes]);
    }

    let out_dim = u32::try_from(inter * 2)
        .map_err(|_| MetalError::Weights("gate_up out_dim overflow".to_owned()))?;
    let in_dim = u32::try_from(gate_scale_shape[1])
        .ok()
        .and_then(|g| g.checked_mul(group_size))
        .ok_or_else(|| MetalError::Weights("gate_up in_dim overflow".to_owned()))?;

    let w_q = builder.push_slices(w_slices);
    let scales = builder.push_slices(s_slices);
    let biases = builder.push_slices(b_slices);
    Ok(QuantLinear {
        w_q,
        scales,
        biases,
        out_dim,
        in_dim,
        bits,
        group_size,
    })
}

pub(crate) fn plan_f16_norm<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    name: &str,
) -> Result<WeightSpan> {
    let (_shape, bytes) = require_tensor(st, name, Dtype::F16)?;
    Ok(builder.push_slices(vec![bytes]))
}

/// Loads `config.json` and `model.safetensors` from `model_dir` into ONE unified Metal GPU buffer.
///
/// # Errors
///
/// Returns [`MetalError`] if files are missing, shapes/dtypes mismatch, or Metal allocation fails.
pub fn load_bi12l_weights(ctx: &MetalContext, model_dir: &Path) -> Result<LoadedBi12lWeights> {
    let cfg_bytes = fs::read(model_dir.join("config.json"))?;
    let config: MetalModelConfig = serde_json::from_slice(&cfg_bytes)
        .map_err(|e| MetalError::Weights(format!("invalid config.json: {e}")))?;

    let st_file = fs::File::open(model_dir.join("model.safetensors"))?;
    // SAFETY: `model.safetensors` is an immutable read-only model bundle file on local disk.
    #[allow(unsafe_code)]
    let st_bytes = unsafe { Mmap::map(&st_file)? };
    let st = SafeTensors::deserialize(&st_bytes)
        .map_err(|e| MetalError::Weights(format!("invalid model.safetensors: {e}")))?;

    let g = config.quantization.group_size;
    let linear_bits = config.quantization.bits;
    let embed_bits = config.quantization.embed_bits.unwrap_or(linear_bits);

    let mut builder = ArenaBuilder::new();
    let embed_tokens = plan_quant_linear(
        &mut builder,
        &st,
        &["model.embed_tokens".to_owned()],
        embed_bits,
        g,
    )?;

    let mut layers = Vec::with_capacity(config.num_hidden_layers);
    for idx in 0..config.num_hidden_layers {
        let p = format!("model.layers.{idx}");
        let input_norm = plan_f16_norm(&mut builder, &st, &format!("{p}.input_layernorm.weight"))?;
        let qkv_proj = plan_quant_linear(
            &mut builder,
            &st,
            &[
                format!("{p}.self_attn.q_proj"),
                format!("{p}.self_attn.k_proj"),
                format!("{p}.self_attn.v_proj"),
            ],
            linear_bits,
            g,
        )?;
        let q_norm = plan_f16_norm(&mut builder, &st, &format!("{p}.self_attn.q_norm.weight"))?;
        let k_norm = plan_f16_norm(&mut builder, &st, &format!("{p}.self_attn.k_norm.weight"))?;
        let o_proj = plan_quant_linear(
            &mut builder,
            &st,
            &[format!("{p}.self_attn.o_proj")],
            linear_bits,
            g,
        )?;
        let post_attn_norm = plan_f16_norm(
            &mut builder,
            &st,
            &format!("{p}.post_attention_layernorm.weight"),
        )?;
        let gate_up_proj = plan_interleaved_gate_up(
            &mut builder,
            &st,
            &format!("{p}.mlp.gate_proj"),
            &format!("{p}.mlp.up_proj"),
            linear_bits,
            g,
        )?;
        let down_proj = plan_quant_linear(
            &mut builder,
            &st,
            &[format!("{p}.mlp.down_proj")],
            linear_bits,
            g,
        )?;
        layers.push(MetalQwen3Layer {
            input_norm,
            qkv_proj,
            q_norm,
            k_norm,
            o_proj,
            post_attn_norm,
            gate_up_proj,
            down_proj,
        });
    }

    let final_norm = plan_f16_norm(&mut builder, &st, "model.norm.weight")?;
    let (weight_arena, weight_bytes) = builder.build(ctx)?;

    Ok(LoadedBi12lWeights {
        config,
        weight_arena,
        embed_tokens,
        layers,
        final_norm,
        weight_bytes,
    })
}
