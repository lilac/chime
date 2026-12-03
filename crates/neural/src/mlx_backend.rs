//! Apple Silicon Metal GPU Qwen3 / Qwen2.5 Causal Transformer Reranker powered by `mlx-rs`
//! (`0.34`), supporting native **4-bit MLX affine quantized** (`quantized_matmul` +
//! `dequantize`, ~64 MB), `FP16`/`F32` `SafeTensors` weights, and **Multi-LoRA Sidecar**
//! hot-mounted low-rank adapters (`y = Base(x) + sum_k s_k * (x @ A_k^T) @ B_k^T`).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
};

use chime_mlx::{
    EagleBackboneShape, EagleDraftHead, Embedding as MlxEmbedding, Linear as MlxLinear,
    QuantConfig, eval_batch, mlx_dim, take_tensor, transpose_2d,
};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::{
        ScaledDotProductAttentionMask, rms_norm, rope, rope_dynamic, scaled_dot_product_attention,
    },
    nn::{log_softmax, silu},
    ops::{
        broadcast_to, concatenate,
        indexing::{TryIndexOp, argmax_axis},
        logsumexp_axis, max_axis, zeros,
    },
    transforms::eval,
};
use serde::{Deserialize, Serialize};

use crate::{ModelConfig, NeuralError, QuantizationConfig};

/// Self-attention masking mode for [`MlxTransformer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionMask {
    /// Standard autoregressive causal mask (`step_len > 1`).
    Causal,
    /// Full bidirectional unmasked self-attention (used by `BidirListwiseJudge` cross-encoders).
    Bidirectional,
}

/// Dynamic context and host-application routing policy for a mounted `LoRA` adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoraRouting {
    /// Always active at `base_scale` across every app and context (personal habit packs).
    #[default]
    Always,
    /// Full `base_scale` in terminals, IDEs, and bilingual code-switching; gentle `0.25x` in prose.
    Developer,
    /// Full `base_scale` when classical poetry/prose cues or multi-char verses appear; `0.30x`
    /// otherwise.
    Classical,
}

impl LoraRouting {
    /// Computes the raw pre-simplex `LoRA` multiplier given the active host app, left context, and
    /// candidate pool.
    #[must_use]
    pub fn effective_scale(
        self,
        base_scale: f32,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
    ) -> f32 {
        let max_cand_chars = candidate_texts
            .iter()
            .map(|c| c.chars().count())
            .max()
            .unwrap_or(0);
        match self {
            Self::Always => {
                // Keep personal written-essay style gentle on 1-2 char spoken words so colloquial
                // disambiguation (`究竟有多大`) stays faithful to spoken priors!
                if max_cand_chars <= 2 && left_context.chars().count() <= 6 {
                    base_scale * 0.45
                } else {
                    base_scale
                }
            }
            Self::Developer => {
                let has_code_cue = left_context.bytes().any(|b| b.is_ascii_alphabetic())
                    || candidate_texts
                        .iter()
                        .any(|c| c.bytes().any(|b| b.is_ascii_alphabetic()));
                if has_code_cue {
                    base_scale
                } else if is_developer_bundle(app_bundle_id) {
                    base_scale * 0.25
                } else {
                    0.0
                }
            }
            Self::Classical => {
                // Smoothly gate classical Chinese adapter by archaic cues and 5/7-char poetic
                // cadence, while keeping `0.0` in everyday modern Mandarin!
                base_scale * classical_context_strength(left_context, candidate_texts)
            }
        }
    }
}

fn is_developer_bundle(bundle_id: &str) -> bool {
    let lower = bundle_id.to_ascii_lowercase();
    [
        "vscode",
        "zed",
        "ghostty",
        "iterm",
        "terminal",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "xcode",
        "jetbrains",
        "cursor",
        "sublime",
        "neovide",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

fn classical_context_strength(left_context: &str, candidate_texts: &[String]) -> f32 {
    const HARD_CLASSICAL_CUES: &[char] = &[
        '之', '乎', '者', '也', '矣', '焉', '哉', '兮', '夫', '盖', '岂', '莫', '勿', '君', '吾',
        '汝', '尔', '樽', '阙', '霭', '婵', '娟', '潇', '湘', '沧', '浪', '阑', '珊', '琵', '琶',
        '霓', '裳', '戍', '烽', '燧', '渚', '猿', '槛', '帘',
    ];
    const MODERN_COLLOQUIAL_STOP: &[char] = &[
        '的', '了', '吗', '呢', '吧', '啊', '哦', '哈', '呀', '嘛', '咱', '啥', '挺', '特', '什',
        '么', '怎', '这', '那', '哪',
    ];

    if left_context
        .chars()
        .any(|c| HARD_CLASSICAL_CUES.contains(&c))
    {
        return 1.0;
    }
    if candidate_texts.iter().any(|c| {
        c.chars().count() >= 5
            && (c.contains('，') || c.chars().any(|ch| HARD_CLASSICAL_CUES.contains(&ch)))
    }) {
        return 1.0;
    }

    // Detect symmetric 5+5 or 7+7 regulated verse couplet cadence (e.g. `沧海月明珠有泪，` +
    // `蓝田日暖玉生烟`, `空山新雨后，` + `天气晚来秋`) even without archaic function particles!
    let trimmed = left_context.trim();
    if let Some(stripped) = trimmed.strip_suffix(['，', '。', '？', '！', '；']) {
        let last_clause = stripped
            .rsplit(['，', '。', '？', '！', '；', '\n'])
            .next()
            .unwrap_or(stripped);
        let cjk_len = last_clause
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fa5}').contains(c))
            .count();
        let all_cjk = cjk_len == last_clause.chars().count();
        let has_colloquial = last_clause
            .chars()
            .any(|c| MODERN_COLLOQUIAL_STOP.contains(&c));
        let has_matching_couplet_cand = candidate_texts
            .iter()
            .any(|cand| cand.chars().count() == cjk_len);
        if all_cjk && (cjk_len == 5 || cjk_len == 7) && !has_colloquial && has_matching_couplet_cand
        {
            return 0.75;
        }
    }
    0.0
}

/// Specification for mounting a `.safetensors` `LoRA` adapter onto `MlxTransformer`.
#[derive(Debug, Clone)]
pub struct LoraMountSpec {
    /// Unique cartridge / adapter identifier (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Path to `lora.safetensors` (`FP16`/`F32` low-rank `lora_A` & `lora_B` tensors).
    pub path: PathBuf,
    /// Base `LoRA` scaling factor (`alpha / rank`, typically `1.0`..`2.0`).
    pub scale: f32,
    /// Dynamic app/context routing policy.
    pub routing: LoraRouting,
}

#[derive(Debug, Clone)]
struct MlxLoraPair {
    /// Pre-transposed `A^T` with shape `[in_features, rank]` cast to model activation dtype.
    a_t: Array,
    /// Pre-transposed `B^T` with shape `[rank, out_features]` cast to model activation dtype.
    b_t: Array,
    /// Low-rank dimension `r`.
    rank: usize,
}

/// Rank-concatenated fused `Multi-LoRA` projection (`A_cat^T: [d_in, sum_k r_k]`,
/// `B_cat^T: [sum_k r_k, d_out]`), reducing $K$ sequential adapter passes to 2 Metal GEMMs!
#[derive(Debug, Clone)]
struct MlxStackedLoraProj {
    a_cat_t: Array,
    b_cat_t: Array,
    slices: Vec<(usize, usize)>,
    total_rank: usize,
}

#[derive(Debug, Clone, Default)]
struct MlxStackedLoraLayer {
    q: Option<MlxStackedLoraProj>,
    k: Option<MlxStackedLoraProj>,
    v: Option<MlxStackedLoraProj>,
    o: Option<MlxStackedLoraProj>,
    gate: Option<MlxStackedLoraProj>,
    up: Option<MlxStackedLoraProj>,
    down: Option<MlxStackedLoraProj>,
}

#[derive(Debug, Clone, Default)]
struct MlxLoraLayer {
    q: Option<MlxLoraPair>,
    k: Option<MlxLoraPair>,
    v: Option<MlxLoraPair>,
    o: Option<MlxLoraPair>,
    gate: Option<MlxLoraPair>,
    up: Option<MlxLoraPair>,
    down: Option<MlxLoraPair>,
}

/// Hot-mounted low-rank adapter residing alongside the frozen 4-bit base model in Unified Memory.
#[derive(Debug, Clone)]
pub struct MlxLoraAdapter {
    /// Unique adapter ID.
    pub id: String,
    /// Base `alpha / rank` scale.
    pub base_scale: f32,
    /// Dynamic routing mode.
    pub routing: LoraRouting,
    layers: Vec<MlxLoraLayer>,
}

fn to_mlx_qcfg(qcfg: Option<QuantizationConfig>) -> Option<QuantConfig> {
    qcfg.map(|qc| QuantConfig {
        group_size: qc.group_size,
        bits: qc.bits,
    })
}

fn apply_stacked_lora(
    mut out: Array,
    x: &Array,
    stacked: Option<&MlxStackedLoraProj>,
    lora_scales: &[f32],
) -> Result<Array, NeuralError> {
    let Some(st) = stacked else {
        return Ok(out);
    };
    if !lora_scales.iter().any(|s| s.abs() > 1e-4) {
        return Ok(out);
    }
    let mut any_active = false;
    let mut gate_vec = Vec::with_capacity(st.total_rank);
    for &(adapter_idx, r) in &st.slices {
        let s = lora_scales.get(adapter_idx).copied().unwrap_or(0.0);
        if s.abs() > 1e-4 {
            any_active = true;
        }
        gate_vec.extend(std::iter::repeat_n(s, r));
    }
    if !any_active {
        return Ok(out);
    }

    let target_dtype = out.dtype();
    let compute_dtype = st.a_cat_t.dtype();
    let x_cast = if x.dtype() == compute_dtype {
        x.clone()
    } else {
        x.as_dtype(compute_dtype).map_err(mlx_err)?
    };
    let total_r_i32 = i32::try_from(st.total_rank).unwrap_or(0);
    let gate_arr = Array::from_slice(&gate_vec, &[1, 1, total_r_i32])
        .as_dtype(compute_dtype)
        .map_err(mlx_err)?;
    let low = x_cast.matmul(&st.a_cat_t).map_err(mlx_err)?;
    let gated_low = low.multiply(&gate_arr).map_err(mlx_err)?;
    let delta = gated_low.matmul(&st.b_cat_t).map_err(mlx_err)?;
    let delta_cast = if delta.dtype() == target_dtype {
        delta
    } else {
        delta.as_dtype(target_dtype).map_err(mlx_err)?
    };
    out = out.add(&delta_cast).map_err(mlx_err)?;
    Ok(out)
}

fn forward_with_stacked_lora(
    lin: &MlxLinear,
    x: &Array,
    stacked: Option<&MlxStackedLoraProj>,
    lora_scales: &[f32],
) -> Result<Array, NeuralError> {
    let out = lin.forward(x)?;
    apply_stacked_lora(out, x, stacked, lora_scales)
}

#[derive(Debug, Clone)]
struct MlxLayer {
    input_norm: Array,
    /// Fused `[q_out + kv_out + kv_out, d_model]` projection (eliminates 2 Metal GEMMs/layer).
    qkv_proj: MlxLinear,
    q_bias: Option<Array>,
    q_norm: Option<Array>,
    k_bias: Option<Array>,
    k_norm: Option<Array>,
    v_bias: Option<Array>,
    o_proj: MlxLinear,
    post_attn_norm: Array,
    /// Fused `[2 * intermediate_size, d_model]` projection (eliminates 1 Metal GEMM/layer).
    gate_up_proj: MlxLinear,
    down_proj: MlxLinear,
}

/// On-GPU persistent Key-Value cache and precomputed next-token log-probabilities.
#[derive(Debug, Clone)]
pub struct MlxPrefixCache {
    cached_tokens: Vec<i32>,
    lora_sig: Vec<i32>,
    keys: Vec<Array>,
    values: Vec<Array>,
    /// Cached `log P(token | cached_tokens)` (`[vocab_size]`) at the end of the prefix!
    next_token_log_probs: Vec<f32>,
}

impl MlxPrefixCache {
    /// Creates an empty GPU prefix cache.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            cached_tokens: Vec::new(),
            lora_sig: Vec::new(),
            keys: Vec::new(),
            values: Vec::new(),
            next_token_log_probs: Vec::new(),
        }
    }
}

impl Default for MlxPrefixCache {
    fn default() -> Self {
        Self::new()
    }
}

/// Owned per-beam KV-Cache state (`[1, n_kv, seq_len, head_dim]` per layer) used by Route A
/// syllable-synchronous autoregressive neural beam search.
#[derive(Debug, Clone)]
pub struct MlxBeamKv {
    /// Per-layer cached keys (`[1, n_kv, seq_len, head_dim]`).
    pub keys: Vec<Array>,
    /// Per-layer cached values (`[1, n_kv, seq_len, head_dim]`).
    pub vals: Vec<Array>,
    /// Number of cached sequence positions in `keys` / `vals`.
    pub seq_len: usize,
}

impl MlxPrefixCache {
    /// Creates a zero-copy `MlxBeamKv` root handle sharing the prefilled prefix KV tensors.
    #[must_use]
    pub fn to_beam_kv(&self) -> MlxBeamKv {
        MlxBeamKv {
            keys: self.keys.clone(),
            vals: self.values.clone(),
            seq_len: self.cached_tokens.len(),
        }
    }

    /// Returns the cached log-probability distribution over the next token after the prefix.
    #[must_use]
    pub fn next_token_log_probs(&self) -> &[f32] {
        &self.next_token_log_probs
    }
}

/// Metal-accelerated Qwen3 / Qwen2.5 Causal Transformer weights + Multi-LoRA sidecar in Apple
/// Silicon Unified Memory.
#[derive(Debug, Clone)]
pub struct MlxTransformer {
    config: ModelConfig,
    embed_tokens: MlxEmbedding,
    layers: Vec<MlxLayer>,
    final_norm: Array,
    lm_head: MlxLinear,
    loras: Vec<MlxLoraAdapter>,
    stacked_loras: Vec<MlxStackedLoraLayer>,
}

impl MlxTransformer {
    /// Loads a model directory containing either a single `model.safetensors` or sharded
    /// safetensors referenced by `model.safetensors.index.json` onto Apple Silicon Metal unified
    /// memory.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if loading or tensor validation fails.
    pub fn load_safetensors_dir(cfg: &ModelConfig, model_dir: &Path) -> Result<Self, NeuralError> {
        let single = model_dir.join("model.safetensors");
        if single.is_file() {
            return Self::load_safetensors_file(cfg, &single);
        }
        let idx_path = model_dir.join("model.safetensors.index.json");
        let idx_bytes = std::fs::read(&idx_path)?;
        let idx_val: serde_json::Value = serde_json::from_slice(&idx_bytes)?;
        let Some(wmap) = idx_val.get("weight_map").and_then(|v| v.as_object()) else {
            return Err(NeuralError::Safetensors(format!(
                "missing weight_map in {}",
                idx_path.display()
            )));
        };
        let mut shards: Vec<String> = wmap
            .values()
            .filter_map(|v| v.as_str().map(String::from))
            .collect();
        shards.sort();
        shards.dedup();
        let mut raw = HashMap::new();
        for shard in shards {
            let shard_path = model_dir.join(&shard);
            let loaded = Array::load_safetensors(&shard_path).map_err(|e| {
                NeuralError::Safetensors(format!(
                    "MLX load_safetensors {} failed: {e}",
                    shard_path.display()
                ))
            })?;
            raw.extend(loaded);
        }
        Self::from_raw_tensors(cfg, &mut raw)
    }

    /// Loads `model.safetensors` (either native 4-bit MLX quantized or `FP16`/`F32`) directly onto
    /// Apple Silicon Metal unified memory via `mlx-rs`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if loading or tensor validation fails.
    pub fn load_safetensors_file(cfg: &ModelConfig, st_path: &Path) -> Result<Self, NeuralError> {
        let mut raw = Array::load_safetensors(st_path)
            .map_err(|e| NeuralError::Safetensors(format!("MLX load_safetensors failed: {e}")))?;
        Self::from_raw_tensors(cfg, &mut raw)
    }

    pub(crate) fn from_raw_tensors(
        cfg: &ModelConfig,
        raw: &mut HashMap<String, Array>,
    ) -> Result<Self, NeuralError> {
        let qcfg = to_mlx_qcfg(cfg.quantization);
        let embed_qcfg = cfg.quantization.map(|qc| QuantConfig {
            group_size: qc.embed_group_size.unwrap_or(qc.group_size),
            bits: qc.embed_bits.unwrap_or(qc.bits),
        });
        let embed_tokens = MlxEmbedding::load(raw, "model.embed_tokens", embed_qcfg)?;
        let final_norm = take_tensor(raw, "model.norm.weight")?;
        let lm_head = if raw.contains_key("lm_head.weight") {
            MlxLinear::load(raw, "lm_head", embed_qcfg)?
        } else {
            embed_tokens.to_tied_linear()
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{idx}");
            let input_norm = take_tensor(raw, &format!("{p}.input_layernorm.weight"))?;
            let q_proj = MlxLinear::load(raw, &format!("{p}.self_attn.q_proj"), qcfg)?;
            let q_bias = raw.remove(&format!("{p}.self_attn.q_proj.bias"));
            let q_norm = raw.remove(&format!("{p}.self_attn.q_norm.weight"));
            let k_proj = MlxLinear::load(raw, &format!("{p}.self_attn.k_proj"), qcfg)?;
            let k_bias = raw.remove(&format!("{p}.self_attn.k_proj.bias"));
            let k_norm = raw.remove(&format!("{p}.self_attn.k_norm.weight"));
            let v_proj = MlxLinear::load(raw, &format!("{p}.self_attn.v_proj"), qcfg)?;
            let v_bias = raw.remove(&format!("{p}.self_attn.v_proj.bias"));
            let qkv_proj = MlxLinear::concat_outputs_lazy(&[&q_proj, &k_proj, &v_proj])?;
            let o_proj = MlxLinear::load(raw, &format!("{p}.self_attn.o_proj"), qcfg)?;
            let post_attn_norm = take_tensor(raw, &format!("{p}.post_attention_layernorm.weight"))?;
            let gate_proj = MlxLinear::load(raw, &format!("{p}.mlp.gate_proj"), qcfg)?;
            let up_proj = MlxLinear::load(raw, &format!("{p}.mlp.up_proj"), qcfg)?;
            let gate_up_proj = MlxLinear::concat_outputs_lazy(&[&gate_proj, &up_proj])?;
            let down_proj = MlxLinear::load(raw, &format!("{p}.mlp.down_proj"), qcfg)?;

            layers.push(MlxLayer {
                input_norm,
                qkv_proj,
                q_bias,
                q_norm,
                k_bias,
                k_norm,
                v_bias,
                o_proj,
                post_attn_norm,
                gate_up_proj,
                down_proj,
            });
        }

        // Single batched Metal eval across all fused QKV + GateUp layers (72 barriers -> 1!).
        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 6 + 1);
        for layer in &layers {
            layer.qkv_proj.collect_arrays(&mut to_eval);
            layer.gate_up_proj.collect_arrays(&mut to_eval);
        }
        to_eval.push(&final_norm);
        eval_batch(&to_eval)?;

        Ok(Self {
            config: cfg.clone(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            loras: Vec::new(),
            stacked_loras: Vec::new(),
        })
    }

    /// Hot-mounts a `lora.safetensors` low-rank adapter (`model.layers.{i}.{proj}.{lora_A,lora_B}`)
    /// alongside the shared frozen base model in Unified Memory!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if loading or transposing any `LoRA` matrix fails.
    pub fn mount_lora_safetensors(&mut self, spec: &LoraMountSpec) -> Result<(), NeuralError> {
        let mut raw = Array::load_safetensors(&spec.path).map_err(|e| {
            NeuralError::Safetensors(format!(
                "MLX load LoRA safetensors {} failed: {e}",
                spec.path.display()
            ))
        })?;

        let act_dtype = self.final_norm.dtype();
        let mut lora_layers = Vec::with_capacity(self.config.num_hidden_layers);
        let mut to_eval: Vec<Array> = Vec::new();
        let mut loaded_any = false;
        let mut matched_layers = 0usize;

        for idx in 0..self.config.num_hidden_layers {
            let p = format!("model.layers.{idx}");
            let mut layer_loaded = false;
            let mut take_pair = |proj: &str| -> Result<Option<MlxLoraPair>, NeuralError> {
                let ka1 = format!("{p}.{proj}.lora_A");
                let kb1 = format!("{p}.{proj}.lora_B");
                let ka2 = format!("{p}.{proj}.lora_A.weight");
                let kb2 = format!("{p}.{proj}.lora_B.weight");
                let a_opt = raw.remove(&ka1).or_else(|| raw.remove(&ka2));
                let b_opt = raw.remove(&kb1).or_else(|| raw.remove(&kb2));
                if let (Some(a), Some(b)) = (a_opt, b_opt) {
                    let rank =
                        usize::try_from(a.shape().first().copied().unwrap_or(0)).unwrap_or(0);
                    let a_t = transpose_2d(&a)?.as_dtype(act_dtype).map_err(mlx_err)?;
                    let b_t = transpose_2d(&b)?.as_dtype(act_dtype).map_err(mlx_err)?;
                    to_eval.push(a_t.clone());
                    to_eval.push(b_t.clone());
                    loaded_any = true;
                    layer_loaded = true;
                    Ok(Some(MlxLoraPair { a_t, b_t, rank }))
                } else {
                    Ok(None)
                }
            };

            lora_layers.push(MlxLoraLayer {
                q: take_pair("self_attn.q_proj")?,
                k: take_pair("self_attn.k_proj")?,
                v: take_pair("self_attn.v_proj")?,
                o: take_pair("self_attn.o_proj")?,
                gate: take_pair("mlp.gate_proj")?,
                up: take_pair("mlp.up_proj")?,
                down: take_pair("mlp.down_proj")?,
            });
            if layer_loaded {
                matched_layers += 1;
            }
        }

        if !loaded_any {
            return Err(NeuralError::Safetensors(format!(
                "no valid model.layers.* lora_A/lora_B tensors found in {}",
                spec.path.display()
            )));
        }

        let has_extra_layers = raw.keys().any(|k| k.starts_with("model.layers."));
        if self.config.num_hidden_layers >= 4
            && (matched_layers != self.config.num_hidden_layers || has_extra_layers)
        {
            return Err(NeuralError::Safetensors(format!(
                "incompatible LoRA layer depth in {} (matched {matched_layers}/{} base layers, \
                 extra_layers={has_extra_layers}); skipping LoRA until pack is updated",
                spec.path.display(),
                self.config.num_hidden_layers
            )));
        }

        eval(&to_eval).map_err(mlx_err)?;

        self.loras.retain(|existing| existing.id != spec.id);
        self.loras.push(MlxLoraAdapter {
            id: spec.id.clone(),
            base_scale: spec.scale,
            routing: spec.routing,
            layers: lora_layers,
        });
        self.rebuild_stacked_loras()?;
        Ok(())
    }

    fn rebuild_stacked_loras(&mut self) -> Result<(), NeuralError> {
        let mut stacked_layers = Vec::with_capacity(self.config.num_hidden_layers);
        let mut to_eval: Vec<Array> = Vec::new();

        for l_idx in 0..self.config.num_hidden_layers {
            let mut build_proj = |getter: fn(&MlxLoraLayer) -> Option<&MlxLoraPair>| -> Result<Option<MlxStackedLoraProj>, NeuralError> {
                let mut a_parts: Vec<&Array> = Vec::new();
                let mut b_parts: Vec<&Array> = Vec::new();
                let mut slices: Vec<(usize, usize)> = Vec::new();
                let mut total_rank = 0usize;
                for (a_idx, adapter) in self.loras.iter().enumerate() {
                    if let Some(ll) = adapter.layers.get(l_idx)
                        && let Some(pair) = getter(ll)
                        && pair.rank > 0
                    {
                        a_parts.push(&pair.a_t);
                        b_parts.push(&pair.b_t);
                        slices.push((a_idx, pair.rank));
                        total_rank += pair.rank;
                    }
                }
                if a_parts.is_empty() {
                    return Ok(None);
                }
                let a_cat_t = if a_parts.len() == 1 {
                    a_parts[0].clone()
                } else {
                    concatenate(&a_parts, 1).map_err(mlx_err)?
                };
                let b_cat_t = if b_parts.len() == 1 {
                    b_parts[0].clone()
                } else {
                    concatenate(&b_parts, 0).map_err(mlx_err)?
                };
                to_eval.push(a_cat_t.clone());
                to_eval.push(b_cat_t.clone());
                Ok(Some(MlxStackedLoraProj {
                    a_cat_t,
                    b_cat_t,
                    slices,
                    total_rank,
                }))
            };

            stacked_layers.push(MlxStackedLoraLayer {
                q: build_proj(|ll| ll.q.as_ref())?,
                k: build_proj(|ll| ll.k.as_ref())?,
                v: build_proj(|ll| ll.v.as_ref())?,
                o: build_proj(|ll| ll.o.as_ref())?,
                gate: build_proj(|ll| ll.gate.as_ref())?,
                up: build_proj(|ll| ll.up.as_ref())?,
                down: build_proj(|ll| ll.down.as_ref())?,
            });
        }

        if !to_eval.is_empty() {
            eval(&to_eval).map_err(mlx_err)?;
        }
        self.stacked_loras = stacked_layers;
        Ok(())
    }

    /// Number of active `Multi-LoRA` adapters mounted on this transformer.
    #[must_use]
    pub fn lora_count(&self) -> usize {
        self.loras.len()
    }

    /// Computes Simplex-bounded (`sum_k gamma_k <= 0.90`) dynamic per-adapter effective scales for
    /// `(app_bundle_id, left_context, cands)`, preventing multi-adapter register drift!
    #[must_use]
    pub fn compute_lora_scales(
        &self,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
    ) -> Vec<f32> {
        let mut raw: Vec<f32> = self
            .loras
            .iter()
            .map(|a| {
                a.routing
                    .effective_scale(a.base_scale, app_bundle_id, left_context, candidate_texts)
                    .clamp(0.0, 0.80)
            })
            .collect();
        let total: f32 = raw.iter().copied().sum();
        if total > 0.90 {
            let norm_factor = 0.90 / total;
            for s in &mut raw {
                *s *= norm_factor;
            }
        }
        raw
    }

    /// Returns model hyperparameters.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.config
    }

    /// Incrementally prefills `prefix_ids` on Metal GPU, reusing cached KV states when both tokens
    /// and `Multi-LoRA` routing weights match!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails.
    pub fn ensure_prefix_cached(
        &self,
        prefix_ids: &[u32],
        cache: &mut MlxPrefixCache,
    ) -> Result<(), NeuralError> {
        let default_scales: Vec<f32> = self.loras.iter().map(|a| a.base_scale).collect();
        self.ensure_prefix_cached_with_scales(prefix_ids, &default_scales, cache)
    }

    /// Incrementally prefills `prefix_ids` under explicit `lora_scales`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails.
    #[allow(clippy::cast_possible_truncation)]
    pub fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut MlxPrefixCache,
    ) -> Result<(), NeuralError> {
        let target_i32: Vec<i32> = prefix_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        if target_i32.is_empty() {
            #[cfg(feature = "oracle-hooks")]
            oracle::record_prefix(0, None, 0, true, 0);
            return Ok(());
        }

        let sig: Vec<i32> = lora_scales
            .iter()
            .map(|&s| (s * 1000.0).round() as i32)
            .collect();
        let same_lora_sig = cache.lora_sig == sig;

        let common = if same_lora_sig {
            cache
                .cached_tokens
                .iter()
                .zip(target_i32.iter())
                .take_while(|(a, b)| a == b)
                .count()
        } else {
            0
        };

        if same_lora_sig
            && common == target_i32.len()
            && common == cache.cached_tokens.len()
            && !cache.next_token_log_probs.is_empty()
        {
            #[cfg(feature = "oracle-hooks")]
            oracle::record_prefix(target_i32.len(), None, common, true, 0);
            return Ok(());
        }

        let keep = if common == target_i32.len() {
            common.saturating_sub(1)
        } else if common > 0 && cache.keys.len() == self.config.num_hidden_layers {
            common
        } else {
            0
        };

        if keep == 0 {
            cache.keys.clear();
            cache.values.clear();
            cache.cached_tokens.clear();
        } else {
            let keep_i32 = i32::try_from(keep).unwrap_or(0);
            for l in 0..self.config.num_hidden_layers {
                cache.keys[l] = cache.keys[l]
                    .try_index((.., .., ..keep_i32, ..))
                    .map_err(mlx_err)?;
                cache.values[l] = cache.values[l]
                    .try_index((.., .., ..keep_i32, ..))
                    .map_err(mlx_err)?;
            }
            cache.cached_tokens.truncate(keep);
        }

        let delta = &target_i32[keep..];
        let (last_logits, new_keys, new_vals) =
            self.forward_step(delta, keep, &cache.keys, &cache.values, lora_scales)?;
        let lp_arr = log_softmax(
            &last_logits.as_dtype(MlxDtype::Float32).map_err(mlx_err)?,
            -1,
        )
        .map_err(mlx_err)?;

        #[cfg(not(feature = "oracle-timing"))]
        eval(
            std::iter::once(&lp_arr)
                .chain(new_keys.iter())
                .chain(new_vals.iter()),
        )
        .map_err(mlx_err)?;
        #[cfg(feature = "oracle-timing")]
        oracle_timing::timed_eval(
            std::iter::once(&lp_arr)
                .chain(new_keys.iter())
                .chain(new_vals.iter()),
        )
        .map_err(mlx_err)?;

        cache.keys = new_keys;
        cache.values = new_vals;
        cache.lora_sig = sig;
        cache.cached_tokens.extend_from_slice(delta);
        cache.next_token_log_probs = lp_arr.as_slice::<f32>().to_vec();
        #[cfg(feature = "oracle-hooks")]
        oracle::record_prefix(target_i32.len(), Some(keep), common, false, delta.len());
        Ok(())
    }

    /// Scores a batch of tokenized candidates conditioned on an already-prefilled `MlxPrefixCache`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails during continuation pass.
    pub fn score_candidates_batch(
        &self,
        cache: &MlxPrefixCache,
        cands: &[Vec<u32>],
        include_first_token: bool,
    ) -> Result<Vec<f32>, NeuralError> {
        let default_scales: Vec<f32> = self.loras.iter().map(|a| a.base_scale).collect();
        let joint = self.score_candidates_joint_lps_with_scales(cache, cands, &default_scales)?;
        Ok(joint
            .into_iter()
            .zip(cands.iter())
            .map(|(lp, ids)| {
                if ids.is_empty() || (!include_first_token && ids.len() <= 1) {
                    return 0.0;
                }
                let eff_len = if include_first_token {
                    ids.len()
                } else {
                    ids.len().saturating_sub(1).max(1)
                };
                #[allow(clippy::cast_precision_loss)]
                let norm = (eff_len as f32).powf(0.75);
                lp / norm
            })
            .collect())
    }

    /// Computes exact unnormalized joint log-likelihoods (`sum_t log P(tok_t | prefix, tok_<t)`)
    /// using each mounted `LoRA`'s default `base_scale`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails during continuation pass.
    pub fn score_candidates_joint_lps(
        &self,
        cache: &MlxPrefixCache,
        cands: &[Vec<u32>],
    ) -> Result<Vec<f32>, NeuralError> {
        let default_scales: Vec<f32> = self.loras.iter().map(|a| a.base_scale).collect();
        self.score_candidates_joint_lps_with_scales(cache, cands, &default_scales)
    }

    /// Computes exact unnormalized joint log-likelihoods under explicit `lora_scales` using a
    /// **single batched `[B_cand, L_max]` Metal forward pass** over shared broadcast `past_kv` and
    /// on-GPU `take_along_axis` target log-probability gathering!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails during continuation pass.
    pub fn score_candidates_joint_lps_with_scales(
        &self,
        cache: &MlxPrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        self.score_candidates_with_closure(cache, cands, lora_scales, &[], 0.0)
    }

    /// Computes exact unnormalized joint log-likelihoods plus right-boundary utterance-closure
    /// log-probability $\beta_{\text{close}} \log \sum_{p \in \mathcal{P}} P(p \mid \text{ctx}, c)$
    /// in a **single batched `[B_cand, L_max]` Metal forward pass** with zero extra GPU launches!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails during continuation pass.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_lines
    )]
    pub fn score_candidates_with_closure(
        &self,
        cache: &MlxPrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        if cands.is_empty() || cache.next_token_log_probs.is_empty() {
            return Ok(vec![0.0; cands.len()]);
        }

        let use_closure = !closure_token_ids.is_empty() && closure_weight > 0.0;
        let mut results = vec![0.0_f32; cands.len()];
        let mut active_rows: Vec<usize> = Vec::with_capacity(cands.len());
        let mut step_len = 0usize;

        for (c_idx, cand_ids) in cands.iter().enumerate() {
            if cand_ids.is_empty() {
                continue;
            }
            let first_idx = (cand_ids[0] as usize).min(cache.next_token_log_probs.len() - 1);
            results[c_idx] = cache.next_token_log_probs[first_idx];
            if use_closure {
                active_rows.push(c_idx);
                step_len = step_len.max(cand_ids.len());
            } else if cand_ids.len() > 1 {
                active_rows.push(c_idx);
                step_len = step_len.max(cand_ids.len() - 1);
            }
        }

        if active_rows.is_empty() || step_len == 0 {
            return Ok(results);
        }

        let vocab_max = i32::try_from(self.config.vocab_size.saturating_sub(1)).unwrap_or(0);
        let gather_width = 1 + if use_closure {
            closure_token_ids.len()
        } else {
            0
        };
        let closure_i32: Vec<i32> = if use_closure {
            closure_token_ids
                .iter()
                .map(|&id| i32::try_from(id).unwrap_or(0).clamp(0, vocab_max))
                .collect()
        } else {
            Vec::new()
        };

        let batch_size = active_rows.len();
        let mut input_flat = vec![0_i32; batch_size * step_len];
        let mut gather_flat = vec![0_i32; batch_size * step_len * gather_width];

        for (row_idx, &c_idx) in active_rows.iter().enumerate() {
            let cand_ids = &cands[c_idx];
            let active_steps = if use_closure {
                cand_ids.len()
            } else {
                cand_ids.len() - 1
            };
            let row_base = row_idx * step_len;
            for s in 0..active_steps {
                input_flat[row_base + s] =
                    i32::try_from(cand_ids[s]).unwrap_or(0).clamp(0, vocab_max);
                let g_base = (row_base + s) * gather_width;
                if s + 1 < cand_ids.len() {
                    gather_flat[g_base] = i32::try_from(cand_ids[s + 1])
                        .unwrap_or(0)
                        .clamp(0, vocab_max);
                }
                for (k, &pid) in closure_i32.iter().enumerate() {
                    gather_flat[g_base + 1 + k] = pid;
                }
            }
        }

        let gathered = self.forward_batched_gather_lps(
            &input_flat,
            &gather_flat,
            batch_size as i32,
            step_len as i32,
            gather_width as i32,
            cache.cached_tokens.len(),
            &cache.keys,
            &cache.values,
            lora_scales,
        )?;
        #[cfg(feature = "oracle-hooks")]
        oracle::log_score_call(cands.len(), batch_size, step_len, use_closure);
        #[cfg(not(feature = "oracle-timing"))]
        eval([&gathered]).map_err(mlx_err)?;
        #[cfg(feature = "oracle-timing")]
        oracle_timing::timed_eval([&gathered]).map_err(mlx_err)?;

        let slice = gathered.as_slice::<f32>();
        for (row_idx, &c_idx) in active_rows.iter().enumerate() {
            let m = cands[c_idx].len();
            let row_base = row_idx * step_len;
            for s in 0..m.saturating_sub(1) {
                let g_base = (row_base + s) * gather_width;
                if let Some(&val) = slice.get(g_base) {
                    results[c_idx] += val;
                }
            }
            if use_closure && m >= 1 {
                let p_base = (row_base + m - 1) * gather_width + 1;
                let p_end = p_base + closure_i32.len();
                if let Some(p_slice) = slice.get(p_base..p_end)
                    && !p_slice.is_empty()
                {
                    let max_lp = p_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if max_lp.is_finite() {
                        let sum_exp: f32 = p_slice.iter().map(|&x| (x - max_lp).exp()).sum();
                        let closure_lp = (max_lp + sum_exp.max(1e-12).ln()).clamp(-9.5, 0.0);
                        results[c_idx] += closure_weight * closure_lp;
                    }
                }
            }
        }

        Ok(results)
    }

    /// Scores `cand_ids` conditioned on an already-prefilled `MlxPrefixCache`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if an MLX Metal kernel fails during continuation pass.
    pub fn score_candidate(
        &self,
        cache: &MlxPrefixCache,
        cand_ids: &[u32],
    ) -> Result<f32, NeuralError> {
        let scores =
            self.score_candidates_batch(cache, std::slice::from_ref(&cand_ids.to_vec()), true)?;
        Ok(scores.first().copied().unwrap_or(0.0))
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_arguments,
        clippy::too_many_lines
    )]
    fn forward_layer(
        &self,
        l_idx: usize,
        layer: &MlxLayer,
        hidden: &Array,
        batch_size: i32,
        step_len: i32,
        offset_i32: i32,
        past_kv: Option<(&Array, &Array)>,
        lora_scales: &[f32],
        attn_mask: AttentionMask,
    ) -> Result<(Array, Array, Array), NeuralError> {
        let n_heads = self.config.num_attention_heads as i32;
        let n_kv = self.config.num_key_value_heads as i32;
        let head_dim = self.config.effective_head_dim() as i32;
        let q_out_dim = n_heads * head_dim;
        let kv_out_dim = n_kv * head_dim;
        let inter_dim = self.config.intermediate_size as i32;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();

        let normed =
            rms_norm(hidden, Some(&layer.input_norm), self.config.rms_norm_eps).map_err(mlx_err)?;

        let st_layer = self.stacked_loras.get(l_idx);

        // Single fused QKV quantized_matmul instead of 3 separate Metal GEMMs!
        let qkv = layer.qkv_proj.forward(&normed)?;
        let q_end = q_out_dim;
        let k_end = q_end + kv_out_dim;
        let v_end = k_end + kv_out_dim;
        let mut q_lin = apply_stacked_lora(
            qkv.try_index((.., .., ..q_end)).map_err(mlx_err)?,
            &normed,
            st_layer.and_then(|sl| sl.q.as_ref()),
            lora_scales,
        )?;
        if let Some(b) = &layer.q_bias {
            q_lin = q_lin.add(b).map_err(mlx_err)?;
        }

        let mut k_lin = apply_stacked_lora(
            qkv.try_index((.., .., q_end..k_end)).map_err(mlx_err)?,
            &normed,
            st_layer.and_then(|sl| sl.k.as_ref()),
            lora_scales,
        )?;
        if let Some(b) = &layer.k_bias {
            k_lin = k_lin.add(b).map_err(mlx_err)?;
        }

        let mut v_lin = apply_stacked_lora(
            qkv.try_index((.., .., k_end..v_end)).map_err(mlx_err)?,
            &normed,
            st_layer.and_then(|sl| sl.v.as_ref()),
            lora_scales,
        )?;
        if let Some(b) = &layer.v_bias {
            v_lin = v_lin.add(b).map_err(mlx_err)?;
        }

        let mut q_reshaped = q_lin
            .reshape(&[batch_size, step_len, n_heads, head_dim])
            .map_err(mlx_err)?;
        if let Some(qn) = &layer.q_norm {
            q_reshaped =
                rms_norm(&q_reshaped, Some(qn), self.config.rms_norm_eps).map_err(mlx_err)?;
        }
        let q_heads = q_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;

        let mut k_reshaped = k_lin
            .reshape(&[batch_size, step_len, n_kv, head_dim])
            .map_err(mlx_err)?;
        if let Some(kn) = &layer.k_norm {
            k_reshaped =
                rms_norm(&k_reshaped, Some(kn), self.config.rms_norm_eps).map_err(mlx_err)?;
        }
        let k_heads = k_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;

        let v_heads = v_lin
            .reshape(&[batch_size, step_len, n_kv, head_dim])
            .map_err(mlx_err)?
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(mlx_err)?;

        let q_rope = rope(
            &q_heads,
            head_dim,
            false,
            self.config.rope_theta,
            1.0,
            offset_i32,
            None,
        )
        .map_err(mlx_err)?;
        let k_rope = rope(
            &k_heads,
            head_dim,
            false,
            self.config.rope_theta,
            1.0,
            offset_i32,
            None,
        )
        .map_err(mlx_err)?;

        let (k_full, v_full) = if let Some((pk, pv)) = past_kv {
            if batch_size > 1 && pk.shape().first().copied().unwrap_or(1) == 1 {
                let past_len = pk.shape().get(2).copied().unwrap_or(0);
                let past_keys_batch =
                    broadcast_to(pk, &[batch_size, n_kv, past_len, head_dim]).map_err(mlx_err)?;
                let past_vals_batch =
                    broadcast_to(pv, &[batch_size, n_kv, past_len, head_dim]).map_err(mlx_err)?;
                (
                    concatenate(&[&past_keys_batch, &k_rope], 2).map_err(mlx_err)?,
                    concatenate(&[&past_vals_batch, &v_heads], 2).map_err(mlx_err)?,
                )
            } else {
                (
                    concatenate(&[pk, &k_rope], 2).map_err(mlx_err)?,
                    concatenate(&[pv, &v_heads], 2).map_err(mlx_err)?,
                )
            }
        } else {
            (k_rope, v_heads)
        };

        let mask = match attn_mask {
            AttentionMask::Causal if step_len > 1 => Some(ScaledDotProductAttentionMask::Causal),
            AttentionMask::Causal | AttentionMask::Bidirectional => None,
        };
        let attn = scaled_dot_product_attention(&q_rope, &k_full, &v_full, scale, mask, None)
            .map_err(mlx_err)?;
        let attn_flat = attn
            .transpose_axes(&[0, 2, 1, 3])
            .map_err(mlx_err)?
            .reshape(&[batch_size, step_len, q_out_dim])
            .map_err(mlx_err)?;
        let attn_proj = forward_with_stacked_lora(
            &layer.o_proj,
            &attn_flat,
            st_layer.and_then(|sl| sl.o.as_ref()),
            lora_scales,
        )?;
        let after_attn = hidden.add(&attn_proj).map_err(mlx_err)?;

        let post = rms_norm(
            &after_attn,
            Some(&layer.post_attn_norm),
            self.config.rms_norm_eps,
        )
        .map_err(mlx_err)?;
        // Single fused Gate+Up quantized_matmul instead of 2 separate Metal GEMMs!
        let gu = layer.gate_up_proj.forward(&post)?;
        let gate_raw = apply_stacked_lora(
            gu.try_index((.., .., ..inter_dim)).map_err(mlx_err)?,
            &post,
            st_layer.and_then(|sl| sl.gate.as_ref()),
            lora_scales,
        )?;
        let gate = silu(&gate_raw).map_err(mlx_err)?;
        let up = apply_stacked_lora(
            gu.try_index((.., .., inter_dim..(inter_dim * 2)))
                .map_err(mlx_err)?,
            &post,
            st_layer.and_then(|sl| sl.up.as_ref()),
            lora_scales,
        )?;
        let gated = gate.multiply(&up).map_err(mlx_err)?;
        let down = forward_with_stacked_lora(
            &layer.down_proj,
            &gated,
            st_layer.and_then(|sl| sl.down.as_ref()),
            lora_scales,
        )?;
        let next_hidden = after_attn.add(&down).map_err(mlx_err)?;

        Ok((next_hidden, k_full, v_full))
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn forward_step(
        &self,
        step_tokens: &[i32],
        pos_offset: usize,
        past_keys: &[Array],
        past_vals: &[Array],
        lora_scales: &[f32],
    ) -> Result<(Array, Vec<Array>, Vec<Array>), NeuralError> {
        let step_len = step_tokens.len() as i32;
        let offset_i32 = pos_offset as i32;
        let d = self.config.hidden_size as i32;
        let mut hidden = self
            .embed_tokens
            .lookup_batch(step_tokens, 1, step_len, d)?;

        let mut next_keys = Vec::with_capacity(self.config.num_hidden_layers);
        let mut next_vals = Vec::with_capacity(self.config.num_hidden_layers);

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let past_kv = past_keys.get(l_idx).zip(past_vals.get(l_idx));
            let (h, k_full, v_full) = self.forward_layer(
                l_idx,
                layer,
                &hidden,
                1,
                step_len,
                offset_i32,
                past_kv,
                lora_scales,
                AttentionMask::Causal,
            )?;
            hidden = h;
            next_keys.push(k_full);
            next_vals.push(v_full);
        }

        let last_tok_h = hidden
            .try_index((.., (step_len - 1)..step_len, ..))
            .map_err(mlx_err)?;
        let out_norm = rms_norm(
            &last_tok_h,
            Some(&self.final_norm),
            self.config.rms_norm_eps,
        )
        .map_err(mlx_err)?;
        let last_logits = self
            .lm_head
            .forward(&out_norm)?
            .reshape(&[self.config.vocab_size as i32])
            .map_err(mlx_err)?;

        Ok((last_logits, next_keys, next_vals))
    }

    /// Advances a batch of `B` active beams (supporting **heterogeneous** `seq_len` across beams!)
    /// by 1 token each in **ONE single `[B, 1]` Metal GPU forward pass** via `rope_dynamic` and
    /// masked right-padded KV-Cache, returning:
    /// 1. Exact next-token log-probabilities gathered ONLY for `allowed_next_ids` (`[B * M]`),
    /// 2. Compact unpadded per-beam `MlxBeamKv` states (`seq_len = parent.seq_len + 1`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if any MLX Metal kernel fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_lines
    )]
    pub fn step_beams_gather_lps(
        &self,
        beam_parents: &[&MlxBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<MlxBeamKv>), NeuralError> {
        self.step_beams_gather_lps_inner(
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
            true,
        )
    }

    /// Evaluates next-token log-probabilities for `allowed_next_ids` WITHOUT constructing or
    /// materializing child KV tensors (used by final right-boundary closure scoring to skip 100%
    /// of dead child-KV concatenations and GPU copies).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if any MLX Metal kernel fails.
    pub fn step_beams_gather_lps_no_kv(
        &self,
        beam_parents: &[&MlxBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        let (lps, _) = self.step_beams_gather_lps_inner(
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
            false,
        )?;
        Ok(lps)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_lines
    )]
    fn step_beams_gather_lps_inner(
        &self,
        beam_parents: &[&MlxBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
        need_child_kvs: bool,
    ) -> Result<(Vec<f32>, Vec<MlxBeamKv>), NeuralError> {
        let b_usize = beam_parents.len();
        if b_usize == 0 || b_usize != step_tokens.len() || allowed_next_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        let batch_size = b_usize as i32;
        let mut min_len = usize::MAX;
        let mut max_len = 0usize;
        for p in beam_parents {
            min_len = min_len.min(p.seq_len);
            max_len = max_len.max(p.seq_len);
        }
        let is_hetero = min_len < max_len;
        let all_same_parent =
            b_usize > 1 && beam_parents.windows(2).all(|w| std::ptr::eq(w[0], w[1]));
        #[cfg(feature = "oracle-hooks")]
        oracle::log_beam_call(
            b_usize,
            allowed_next_ids.len(),
            min_len,
            max_len,
            is_hetero,
            all_same_parent,
            need_child_kvs,
        );
        let vocab_max = i32::try_from(self.config.vocab_size.saturating_sub(1)).unwrap_or(0);
        let d = self.config.hidden_size as i32;
        let n_heads = self.config.num_attention_heads as i32;
        let n_kv = self.config.num_key_value_heads as i32;
        let head_dim = self.config.effective_head_dim() as i32;
        let q_out_dim = n_heads * head_dim;
        let kv_out_dim = n_kv * head_dim;
        let inter_dim = self.config.intermediate_size as i32;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0_f32 / (head_dim as f32).sqrt();

        let input_flat: Vec<i32> = step_tokens
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0).clamp(0, vocab_max))
            .collect();
        let mut hidden = self
            .embed_tokens
            .lookup_batch(&input_flat, batch_size, 1, d)?;
        let act_dtype = hidden.dtype();

        // Build per-row RoPE offset array and `[B, 1, 1, max_len + 1]` attention mask when beams
        // have heterogeneous past lengths!
        let (offsets_arr, attn_mask_arr) = if is_hetero {
            let offs: Vec<i32> = beam_parents.iter().map(|p| p.seq_len as i32).collect();
            let off_arr = Array::from_slice(&offs, &[batch_size]);
            let total_k = max_len + 1;
            let mut mask_vals = vec![0.0_f32; b_usize * total_k];
            for (b, p) in beam_parents.iter().enumerate() {
                let row = b * total_k;
                for j in p.seq_len..max_len {
                    mask_vals[row + j] = -1e9_f32;
                }
            }
            let m_arr = Array::from_slice(&mask_vals, &[batch_size, 1, 1, total_k as i32])
                .as_dtype(act_dtype)
                .map_err(mlx_err)?;
            (Some(off_arr), Some(m_arr))
        } else {
            (None, None)
        };

        let num_layers = self.config.num_hidden_layers;
        let mut stacked_keys_out = Vec::with_capacity(if need_child_kvs && !is_hetero {
            num_layers
        } else {
            0
        });
        let mut stacked_vals_out = Vec::with_capacity(if need_child_kvs && !is_hetero {
            num_layers
        } else {
            0
        });
        let mut new_keys_step = Vec::with_capacity(if need_child_kvs && is_hetero {
            num_layers
        } else {
            0
        });
        let mut new_vals_step = Vec::with_capacity(if need_child_kvs && is_hetero {
            num_layers
        } else {
            0
        });
        // Share zero-pad tensors per distinct `pad` length across all layers instead of allocating
        // `num_layers * B` redundant zero arrays!
        let mut pad_zeros_cache: HashMap<usize, Array> = HashMap::new();
        if is_hetero && max_len > 0 && !beam_parents[0].keys.is_empty() {
            let kv_dtype = beam_parents[0].keys[0].dtype();
            for p in beam_parents {
                let pad = max_len - p.seq_len;
                if pad > 0 && !pad_zeros_cache.contains_key(&pad) {
                    let z = zeros::<f32>(&[1, n_kv, pad as i32, head_dim])
                        .map_err(mlx_err)?
                        .as_dtype(kv_dtype)
                        .map_err(mlx_err)?;
                    pad_zeros_cache.insert(pad, z);
                }
            }
        }

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let past_kv_pair: Option<(Array, Array)> = if max_len > 0 {
                if b_usize == 1 || all_same_parent {
                    // Zero-copy shared-parent fast path: `forward_layer` broadcasts `[1, n_kv,
                    // seq_len, head_dim]` across `batch_size` without concatenating `B` copies!
                    Some((
                        beam_parents[0].keys[l_idx].clone(),
                        beam_parents[0].vals[l_idx].clone(),
                    ))
                } else if !is_hetero {
                    let ks: Vec<&Array> = beam_parents.iter().map(|p| &p.keys[l_idx]).collect();
                    let vs: Vec<&Array> = beam_parents.iter().map(|p| &p.vals[l_idx]).collect();
                    Some((
                        concatenate(&ks, 0).map_err(mlx_err)?,
                        concatenate(&vs, 0).map_err(mlx_err)?,
                    ))
                } else {
                    let mut padded_keys: Vec<Array> = Vec::with_capacity(b_usize);
                    let mut padded_vals: Vec<Array> = Vec::with_capacity(b_usize);
                    for p in beam_parents {
                        let pad = max_len - p.seq_len;
                        if pad == 0 {
                            padded_keys.push(p.keys[l_idx].clone());
                            padded_vals.push(p.vals[l_idx].clone());
                        } else if let Some(z) = pad_zeros_cache.get(&pad) {
                            padded_keys
                                .push(concatenate(&[&p.keys[l_idx], z], 2).map_err(mlx_err)?);
                            padded_vals
                                .push(concatenate(&[&p.vals[l_idx], z], 2).map_err(mlx_err)?);
                        }
                    }
                    let k_refs: Vec<&Array> = padded_keys.iter().collect();
                    let v_refs: Vec<&Array> = padded_vals.iter().collect();
                    Some((
                        concatenate(&k_refs, 0).map_err(mlx_err)?,
                        concatenate(&v_refs, 0).map_err(mlx_err)?,
                    ))
                }
            } else {
                None
            };

            if let Some(off) = offsets_arr.as_ref() {
                // Heterogeneous single-step layer using fused QKV + GateUp, `rope_dynamic` &
                // padded attention mask!
                let normed = rms_norm(&hidden, Some(&layer.input_norm), self.config.rms_norm_eps)
                    .map_err(mlx_err)?;
                let st_layer = self.stacked_loras.get(l_idx);

                let qkv = layer.qkv_proj.forward(&normed)?;
                let q_end = q_out_dim;
                let k_end = q_end + kv_out_dim;
                let v_end = k_end + kv_out_dim;
                let mut q_lin = apply_stacked_lora(
                    qkv.try_index((.., .., ..q_end)).map_err(mlx_err)?,
                    &normed,
                    st_layer.and_then(|sl| sl.q.as_ref()),
                    lora_scales,
                )?;
                if let Some(b) = &layer.q_bias {
                    q_lin = q_lin.add(b).map_err(mlx_err)?;
                }
                let mut k_lin = apply_stacked_lora(
                    qkv.try_index((.., .., q_end..k_end)).map_err(mlx_err)?,
                    &normed,
                    st_layer.and_then(|sl| sl.k.as_ref()),
                    lora_scales,
                )?;
                if let Some(b) = &layer.k_bias {
                    k_lin = k_lin.add(b).map_err(mlx_err)?;
                }
                let mut v_lin = apply_stacked_lora(
                    qkv.try_index((.., .., k_end..v_end)).map_err(mlx_err)?,
                    &normed,
                    st_layer.and_then(|sl| sl.v.as_ref()),
                    lora_scales,
                )?;
                if let Some(b) = &layer.v_bias {
                    v_lin = v_lin.add(b).map_err(mlx_err)?;
                }

                let mut q_reshaped = q_lin
                    .reshape(&[batch_size, 1, n_heads, head_dim])
                    .map_err(mlx_err)?;
                if let Some(qn) = &layer.q_norm {
                    q_reshaped = rms_norm(&q_reshaped, Some(qn), self.config.rms_norm_eps)
                        .map_err(mlx_err)?;
                }
                let q_heads = q_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;

                let mut k_reshaped = k_lin
                    .reshape(&[batch_size, 1, n_kv, head_dim])
                    .map_err(mlx_err)?;
                if let Some(kn) = &layer.k_norm {
                    k_reshaped = rms_norm(&k_reshaped, Some(kn), self.config.rms_norm_eps)
                        .map_err(mlx_err)?;
                }
                let k_heads = k_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;
                let v_heads = v_lin
                    .reshape(&[batch_size, 1, n_kv, head_dim])
                    .map_err(mlx_err)?
                    .transpose_axes(&[0, 2, 1, 3])
                    .map_err(mlx_err)?;

                let q_rope = rope_dynamic(
                    &q_heads,
                    head_dim,
                    false,
                    self.config.rope_theta,
                    1.0,
                    off,
                    None,
                )
                .map_err(mlx_err)?;
                let k_rope = rope_dynamic(
                    &k_heads,
                    head_dim,
                    false,
                    self.config.rope_theta,
                    1.0,
                    off,
                    None,
                )
                .map_err(mlx_err)?;

                let (k_full, v_full) = if let Some((pk, pv)) = &past_kv_pair {
                    (
                        concatenate(&[pk, &k_rope], 2).map_err(mlx_err)?,
                        concatenate(&[pv, &v_heads], 2).map_err(mlx_err)?,
                    )
                } else {
                    (k_rope.clone(), v_heads.clone())
                };

                let mask = attn_mask_arr
                    .as_ref()
                    .map(ScaledDotProductAttentionMask::Array);
                let attn =
                    scaled_dot_product_attention(&q_rope, &k_full, &v_full, attn_scale, mask, None)
                        .map_err(mlx_err)?;
                let attn_flat = attn
                    .transpose_axes(&[0, 2, 1, 3])
                    .map_err(mlx_err)?
                    .reshape(&[batch_size, 1, q_out_dim])
                    .map_err(mlx_err)?;
                let attn_proj = forward_with_stacked_lora(
                    &layer.o_proj,
                    &attn_flat,
                    st_layer.and_then(|sl| sl.o.as_ref()),
                    lora_scales,
                )?;
                let after_attn = hidden.add(&attn_proj).map_err(mlx_err)?;
                let post = rms_norm(
                    &after_attn,
                    Some(&layer.post_attn_norm),
                    self.config.rms_norm_eps,
                )
                .map_err(mlx_err)?;
                let gu = layer.gate_up_proj.forward(&post)?;
                let gate_raw = apply_stacked_lora(
                    gu.try_index((.., .., ..inter_dim)).map_err(mlx_err)?,
                    &post,
                    st_layer.and_then(|sl| sl.gate.as_ref()),
                    lora_scales,
                )?;
                let gate = silu(&gate_raw).map_err(mlx_err)?;
                let up = apply_stacked_lora(
                    gu.try_index((.., .., inter_dim..(inter_dim * 2)))
                        .map_err(mlx_err)?,
                    &post,
                    st_layer.and_then(|sl| sl.up.as_ref()),
                    lora_scales,
                )?;
                let gated = gate.multiply(&up).map_err(mlx_err)?;
                let down = forward_with_stacked_lora(
                    &layer.down_proj,
                    &gated,
                    st_layer.and_then(|sl| sl.down.as_ref()),
                    lora_scales,
                )?;
                hidden = after_attn.add(&down).map_err(mlx_err)?;
                if need_child_kvs {
                    new_keys_step.push(k_rope);
                    new_vals_step.push(v_heads);
                }
            } else {
                let past_ref = past_kv_pair.as_ref().map(|(k, v)| (k, v));
                let (h, k_full, v_full) = self.forward_layer(
                    l_idx,
                    layer,
                    &hidden,
                    batch_size,
                    1,
                    max_len as i32,
                    past_ref,
                    lora_scales,
                    AttentionMask::Causal,
                )?;
                hidden = h;
                if need_child_kvs {
                    stacked_keys_out.push(k_full);
                    stacked_vals_out.push(v_full);
                }
            }
        }

        let out_norm =
            rms_norm(&hidden, Some(&self.final_norm), self.config.rms_norm_eps).map_err(mlx_err)?;
        #[cfg(feature = "oracle-hooks")]
        oracle::capture_beam_step(&out_norm, is_hetero, all_same_parent, b_usize);
        let m_usize = allowed_next_ids.len();
        let m_i32 = m_usize as i32;
        let allowed_row: Vec<i32> = allowed_next_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0).clamp(0, vocab_max))
            .collect();

        let gathered = if let Some(snlm_log_z) = self.config.snlm_log_z {
            // Self-Normalizing LM Head fast path: gather & dequantize ONLY the `M` allowed
            // candidate rows (`M << vocab_size`, typically 8..64) from `embed_tokens` instead of
            // projecting across the entire 36K vocabulary + computing `logsumexp`!
            let sub_w = self
                .embed_tokens
                .lookup_batch(&allowed_row, 1, m_i32, d)?
                .reshape(&[m_i32, d])
                .map_err(mlx_err)?;
            let out_2d = out_norm.reshape(&[batch_size, d]).map_err(mlx_err)?;
            let sub_w_t = sub_w.transpose().map_err(mlx_err)?;
            let sub_logits = out_2d
                .matmul(&sub_w_t)
                .map_err(mlx_err)?
                .as_dtype(MlxDtype::Float32)
                .map_err(mlx_err)?;
            let c_arr = Array::from_f32(snlm_log_z);
            sub_logits
                .subtract(&c_arr)
                .map_err(mlx_err)?
                .reshape(&[batch_size * m_i32])
                .map_err(mlx_err)?
        } else {
            let logits = self
                .lm_head
                .forward(&out_norm)?
                .reshape(&[batch_size, self.config.vocab_size as i32])
                .map_err(mlx_err)?
                .as_dtype(MlxDtype::Float32)
                .map_err(mlx_err)?;
            let allowed_1d = Array::from_slice(&allowed_row, &[1, m_i32]);
            let allowed_2d = broadcast_to(&allowed_1d, &[batch_size, m_i32]).map_err(mlx_err)?;
            // Compute exact `log_softmax(logits)[allowed_ids] = logits[allowed_ids] -
            // logsumexp(logits)` without allocating a full `[B, vocab_size]` float32 subtracted
            // buffer!
            let lse = logsumexp_axis(&logits, -1, true).map_err(mlx_err)?;
            logits
                .take_along_axis(&allowed_2d, -1)
                .map_err(mlx_err)?
                .subtract(&lse)
                .map_err(mlx_err)?
                .reshape(&[batch_size * m_i32])
                .map_err(mlx_err)?
        };

        if !need_child_kvs {
            #[cfg(not(feature = "oracle-timing"))]
            eval([&gathered]).map_err(mlx_err)?;
            #[cfg(feature = "oracle-timing")]
            oracle_timing::timed_eval([&gathered]).map_err(mlx_err)?;
            return Ok((gathered.as_slice::<f32>().to_vec(), Vec::new()));
        }

        // Build compact unpadded per-beam child KV tensors BEFORE `eval()` so every child cache
        // is materialized in ONE single GPU sync barrier — completely severing cross-step lazy DAG
        // chains that otherwise compound across 15-25 syllables!
        let mut child_kvs = Vec::with_capacity(b_usize);
        if b_usize == 1 && !is_hetero {
            child_kvs.push(MlxBeamKv {
                keys: stacked_keys_out,
                vals: stacked_vals_out,
                seq_len: beam_parents[0].seq_len + 1,
            });
        } else {
            for (b, parent) in beam_parents.iter().enumerate() {
                let b_i32 = b as i32;
                let plen = parent.seq_len;
                let mut ks = Vec::with_capacity(num_layers);
                let mut vs = Vec::with_capacity(num_layers);
                for l_idx in 0..num_layers {
                    if is_hetero {
                        let k_new = new_keys_step[l_idx]
                            .try_index((b_i32..(b_i32 + 1), .., .., ..))
                            .map_err(mlx_err)?;
                        let v_new = new_vals_step[l_idx]
                            .try_index((b_i32..(b_i32 + 1), .., .., ..))
                            .map_err(mlx_err)?;
                        if plen == 0 {
                            ks.push(k_new);
                            vs.push(v_new);
                        } else {
                            ks.push(
                                concatenate(&[&parent.keys[l_idx], &k_new], 2).map_err(mlx_err)?,
                            );
                            vs.push(
                                concatenate(&[&parent.vals[l_idx], &v_new], 2).map_err(mlx_err)?,
                            );
                        }
                    } else {
                        ks.push(
                            stacked_keys_out[l_idx]
                                .try_index((b_i32..(b_i32 + 1), .., .., ..))
                                .map_err(mlx_err)?,
                        );
                        vs.push(
                            stacked_vals_out[l_idx]
                                .try_index((b_i32..(b_i32 + 1), .., .., ..))
                                .map_err(mlx_err)?,
                        );
                    }
                }
                child_kvs.push(MlxBeamKv {
                    keys: ks,
                    vals: vs,
                    seq_len: plen + 1,
                });
            }
        }

        let mut to_eval: Vec<&Array> = Vec::with_capacity(1 + b_usize * num_layers * 2);
        to_eval.push(&gathered);
        for kv in &child_kvs {
            for k in &kv.keys {
                to_eval.push(k);
            }
            for v in &kv.vals {
                to_eval.push(v);
            }
        }
        #[cfg(not(feature = "oracle-timing"))]
        eval(to_eval).map_err(mlx_err)?;
        #[cfg(feature = "oracle-timing")]
        oracle_timing::timed_eval(to_eval).map_err(mlx_err)?;

        let gathered_vec = gathered.as_slice::<f32>().to_vec();
        Ok((gathered_vec, child_kvs))
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_possible_wrap,
        clippy::too_many_arguments
    )]
    fn forward_batched_gather_lps(
        &self,
        input_flat: &[i32],
        gather_flat: &[i32],
        batch_size: i32,
        step_len: i32,
        gather_width: i32,
        pos_offset: usize,
        past_keys: &[Array],
        past_vals: &[Array],
        lora_scales: &[f32],
    ) -> Result<Array, NeuralError> {
        let offset_i32 = pos_offset as i32;
        let d = self.config.hidden_size as i32;
        let mut hidden = self
            .embed_tokens
            .lookup_batch(input_flat, batch_size, step_len, d)?;

        for (l_idx, layer) in self.layers.iter().enumerate() {
            let past_kv = past_keys.get(l_idx).zip(past_vals.get(l_idx));
            let (h, _, _) = self.forward_layer(
                l_idx,
                layer,
                &hidden,
                batch_size,
                step_len,
                offset_i32,
                past_kv,
                lora_scales,
                AttentionMask::Causal,
            )?;
            hidden = h;
        }

        let out_norm =
            rms_norm(&hidden, Some(&self.final_norm), self.config.rms_norm_eps).map_err(mlx_err)?;
        let logits = self
            .lm_head
            .forward(&out_norm)?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        // Avoid allocating a `[B, L, vocab_size]` float32 buffer (36.5 MB on Qwen3-4B 152K vocab!)
        // by subtracting `[B, L, 1]` `logsumexp` after gathering only the `gather_width` targets.
        let lse = logsumexp_axis(&logits, -1, true).map_err(mlx_err)?;
        let gather_arr = Array::from_slice(gather_flat, &[batch_size, step_len, gather_width]);
        logits
            .take_along_axis(&gather_arr, -1)
            .map_err(mlx_err)?
            .subtract(&lse)
            .map_err(mlx_err)?
            .reshape(&[batch_size * step_len * gather_width])
            .map_err(mlx_err)
    }

    /// Runs the base causal Transformer forward over `tokens` (`[1, L]`) and returns the final
    /// RMS-normalized hidden states `[1, L, hidden_size]` on Metal GPU (shared by both
    /// `SmartPunctHead` and `EagleGhostHead`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    pub fn forward_hidden_sequence(&self, tokens: &[u32]) -> Result<Array, NeuralError> {
        self.forward_hidden_sequence_with_mask(tokens, AttentionMask::Causal)
    }

    /// Runs the Transformer forward over `tokens` (`[1, L]`) under either [`AttentionMask::Causal`]
    /// or [`AttentionMask::Bidirectional`] (used by `BidirListwiseJudge` cross-encoders) and
    /// returns the final RMS-normalized hidden states `[1, L, hidden_size]`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn forward_hidden_sequence_with_mask(
        &self,
        tokens: &[u32],
        attn_mask: AttentionMask,
    ) -> Result<Array, NeuralError> {
        let len = tokens.len();
        if len == 0 {
            return Err(NeuralError::Safetensors(
                "forward_hidden_sequence requires non-empty tokens".to_string(),
            ));
        }
        let vocab_max = (self.config.vocab_size as i32).saturating_sub(1);
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(0).clamp(0, vocab_max))
            .collect();
        let d = self.config.hidden_size as i32;
        let mut hidden = self.embed_tokens.lookup_batch(&ids, 1, len as i32, d)?;
        for (l_idx, layer) in self.layers.iter().enumerate() {
            let (h, _, _) = self.forward_layer(
                l_idx,
                layer,
                &hidden,
                1,
                len as i32,
                0,
                None,
                &[],
                attn_mask,
            )?;
            hidden = h;
        }
        rms_norm(&hidden, Some(&self.final_norm), self.config.rms_norm_eps).map_err(mlx_err)
    }

    /// Embeds a 1-D token sequence `[1, L]` into `[1, L, hidden_size]` via the base embedding
    /// table (used by `EagleGhostHead`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if lookup fails.
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    pub fn embed_sequence(&self, tokens: &[u32]) -> Result<Array, NeuralError> {
        let vocab_max = (self.config.vocab_size as i32).saturating_sub(1);
        let ids: Vec<i32> = tokens
            .iter()
            .map(|&t| i32::try_from(t).unwrap_or(0).clamp(0, vocab_max))
            .collect();
        Ok(self.embed_tokens.lookup_batch(
            &ids,
            1,
            tokens.len() as i32,
            self.config.hidden_size as i32,
        )?)
    }

    /// Projects a single hidden state `[1, 1, hidden_size]` through the tied `lm_head`, masks
    /// special tokens (`0`, `1`), and returns `(top1_token_id, top1_softmax_prob)`.
    ///
    /// Computes `argmax`, `max`, and `logsumexp` on Metal GPU so only 8 bytes transfer back to CPU
    /// instead of the full 147 KB vocabulary logits!
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    pub fn lm_head_top1(&self, h_last: &Array) -> Result<(u32, f32), NeuralError> {
        let vocab_i32 = mlx_dim("vocab_size", self.config.vocab_size)?;
        if vocab_i32 <= 2 {
            return Ok((0, 0.0));
        }
        let logits = self
            .lm_head
            .forward(h_last)?
            .reshape(&[vocab_i32])
            .map_err(mlx_err)?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        let valid = logits.try_index(2..).map_err(mlx_err)?;
        let best_rel = argmax_axis(&valid, 0, false).map_err(mlx_err)?;
        let best_val = max_axis(&valid, 0, false).map_err(mlx_err)?;
        let lse = logsumexp_axis(&valid, 0, false).map_err(mlx_err)?;
        let prob_arr = best_val
            .subtract(&lse)
            .map_err(mlx_err)?
            .exp()
            .map_err(mlx_err)?;
        eval([&best_rel, &prob_arr]).map_err(mlx_err)?;
        let best_idx = best_rel.item_cast::<u32>().saturating_add(2);
        let prob = prob_arr.item_cast::<f32>();
        Ok((best_idx, if prob.is_finite() { prob } else { 0.0 }))
    }
}

/// Seven output classes predicted by [`SmartPunctHead`] matching `train_smart_punct_head.py`.
pub const SMART_PUNCT_LABELS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];

/// Zero-latency (`~1.06 MB` FP16, `< 0.2 ms`) 2-layer MLP head on top of the Tier-1 backbone's
/// final hidden state predicting post-commit punctuation (`，。？！、；` or `NONE`) and optional
/// v0.24 bilingual ASCII code-switch probability (`codeswitch_head`).
#[derive(Debug, Clone)]
pub struct SmartPunctHead {
    fc1_w_t: Array,
    fc1_b: Array,
    fc2_w_t: Array,
    fc2_b: Array,
    cs_w_t: Option<Array>,
    cs_b: Option<Array>,
}

impl SmartPunctHead {
    /// Loads `smart_punct_head_fp16.safetensors` or `smart_punct_v2_fp16.safetensors` onto Metal
    /// unified memory.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if loading or tensor shapes fail.
    pub fn load_safetensors(path: &Path) -> Result<Self, NeuralError> {
        let mut raw = Array::load_safetensors(path).map_err(|e| {
            NeuralError::Safetensors(format!(
                "MLX load_safetensors {} failed: {e}",
                path.display()
            ))
        })?;
        let fc1_w_t = transpose_2d(&take_tensor(&mut raw, "punct_head.fc1.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        let fc1_b = take_tensor(&mut raw, "punct_head.fc1.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        let fc2_w_t = transpose_2d(&take_tensor(&mut raw, "punct_head.fc2.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        let fc2_b = take_tensor(&mut raw, "punct_head.fc2.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(mlx_err)?;
        let (cs_w_t, cs_b) = if let (Some(cw), Some(cb)) = (
            raw.remove("codeswitch_head.weight"),
            raw.remove("codeswitch_head.bias"),
        ) {
            (
                Some(
                    transpose_2d(&cw)?
                        .as_dtype(MlxDtype::Float32)
                        .map_err(mlx_err)?,
                ),
                Some(cb.as_dtype(MlxDtype::Float32).map_err(mlx_err)?),
            )
        } else {
            (None, None)
        };
        let mut to_eval: Vec<&Array> = vec![&fc1_w_t, &fc1_b, &fc2_w_t, &fc2_b];
        if let (Some(cw), Some(cb)) = (cs_w_t.as_ref(), cs_b.as_ref()) {
            to_eval.push(cw);
            to_eval.push(cb);
        }
        eval_batch(&to_eval)?;
        Ok(Self {
            fc1_w_t,
            fc1_b,
            fc2_w_t,
            fc2_b,
            cs_w_t,
            cs_b,
        })
    }

    /// Predicts `(class_idx, softmax_prob)` from the backbone's final hidden state `[1, 1, D]`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    pub fn predict(&self, h_last: &Array) -> Result<(usize, f32), NeuralError> {
        let (idx, prob, _) = self.predict_with_codeswitch(h_last)?;
        Ok((idx, prob))
    }

    /// Predicts `(punct_class_idx, punct_prob, optional_ascii_codeswitch_prob)` in one fused MLP
    /// forward pass when `SmartPunct v2` weights include `codeswitch_head`.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    #[allow(clippy::cast_possible_truncation)]
    pub fn predict_with_codeswitch(
        &self,
        h_last: &Array,
    ) -> Result<(usize, f32, Option<f32>), NeuralError> {
        let hf = h_last.as_dtype(MlxDtype::Float32).map_err(mlx_err)?;
        let h1 = silu(
            &hf.matmul(&self.fc1_w_t)
                .map_err(mlx_err)?
                .add(&self.fc1_b)
                .map_err(mlx_err)?,
        )
        .map_err(mlx_err)?;
        let logits = h1
            .matmul(&self.fc2_w_t)
            .map_err(mlx_err)?
            .add(&self.fc2_b)
            .map_err(mlx_err)?
            .reshape(&[7])
            .map_err(mlx_err)?;
        let cs_logits = if let (Some(cw), Some(cb)) = (self.cs_w_t.as_ref(), self.cs_b.as_ref()) {
            Some(
                h1.matmul(cw)
                    .map_err(mlx_err)?
                    .add(cb)
                    .map_err(mlx_err)?
                    .reshape(&[2])
                    .map_err(mlx_err)?,
            )
        } else {
            None
        };
        if let Some(csl) = cs_logits.as_ref() {
            eval([&logits, csl]).map_err(mlx_err)?;
        } else {
            eval([&logits]).map_err(mlx_err)?;
        }
        let vals = logits.as_slice::<f32>();
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in vals.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let sum_exp: f64 = vals.iter().map(|&v| f64::from((v - best_v).exp())).sum();
        let prob = if sum_exp > 0.0 {
            (1.0 / sum_exp) as f32
        } else {
            0.0
        };
        let cs_prob = cs_logits.map(|csl| {
            let cs_v = csl.as_slice::<f32>();
            let diff = f64::from(cs_v[1] - cs_v[0]);
            (1.0 / (1.0 + (-diff).exp())) as f32
        });
        Ok((best_i, prob, cs_prob))
    }
}

/// 1-layer or 2-layer (`v0.24 EAGLE-3 2L`) recurrent neural ghost-Tab draft head powered by
/// [`chime_mlx::EagleDraftHead`], supporting both 4-bit MLX quantized and FP16 bundles.
#[derive(Debug, Clone)]
pub struct EagleGhostHead {
    head: EagleDraftHead,
}

impl EagleGhostHead {
    /// Loads `eagle_ghost.safetensors` or `eagle_draft_fp16.safetensors` (+ optional
    /// `eagle_config.json`) from `model_dir`, auto-detecting 1L vs v0.24 2L architectures.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading or weight fusion fails.
    pub fn load_dir(model_dir: &Path, base_cfg: &ModelConfig) -> Result<Self, NeuralError> {
        let candidates = [
            model_dir.join("eagle_ghost.safetensors"),
            model_dir.join("eagle_draft_fp16.safetensors"),
            model_dir.join("eagle_draft.safetensors"),
        ];
        let st_path = candidates
            .into_iter()
            .find(|p| p.is_file())
            .unwrap_or_else(|| model_dir.join("eagle_ghost.safetensors"));
        let cfg_path = model_dir.join("eagle_config.json");
        let backbone = EagleBackboneShape {
            num_attention_heads: base_cfg.num_attention_heads,
            num_key_value_heads: base_cfg.num_key_value_heads,
            head_dim: base_cfg.effective_head_dim(),
            rms_norm_eps: base_cfg.rms_norm_eps,
            rope_theta: base_cfg.rope_theta,
        };
        let head = EagleDraftHead::load(
            &st_path,
            cfg_path.is_file().then_some(cfg_path.as_path()),
            backbone,
        )?;
        Ok(Self { head })
    }

    /// Returns the number of transformer layers in this Ghost-Tab head (`1` or `2`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.head.num_layers()
    }

    /// Drafts a high-confidence, anti-repetition `2..=10` char Chinese continuation phrase off
    /// `h_seq` (`[1, L, D]`) using incremental per-layer [`chime_mlx::EagleKvState`] (`O(L)`
    /// prefill
    /// + `O(1)` token steps), returning `None` whenever confidence or fluency is below threshold.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError::Safetensors`] if Metal execution fails.
    pub fn draft_phrase(
        &self,
        backbone: &MlxTransformer,
        prompt_ids: &[u32],
        h_seq: &Array,
        vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError> {
        const MIN_FIRST_PROB: f32 = 0.12;
        const MIN_STEP_PROB: f32 = 0.20;
        const MIN_AVG_PROB: f32 = 0.18;
        const MAX_EXTRA_STEPS: usize = 3;
        const MAX_CHARS: usize = 10;

        let seq_len = h_seq.shape()[1];
        if seq_len < 2 || prompt_ids.len() < 2 {
            return Ok(None);
        }
        let h_last = h_seq
            .try_index((.., (seq_len - 1)..seq_len, ..))
            .map_err(mlx_err)?;
        let (first_tid, p0) = backbone.lm_head_top1(&h_last)?;
        if p0 < MIN_FIRST_PROB {
            return Ok(None);
        }
        let Some(first_piece) = vocab_tokens.get(first_tid as usize) else {
            return Ok(None);
        };
        if !is_clean_ghost_piece(first_piece) {
            return Ok(None);
        }

        let mut drafted_ids = vec![first_tid];
        let mut out = first_piece.clone();
        let mut prob_sum = p0;

        let mut kv = self.head.new_kv_state();
        let mut init_toks: Vec<u32> = Vec::with_capacity(prompt_ids.len());
        init_toks.extend_from_slice(&prompt_ids[1..]);
        init_toks.push(first_tid);
        let mut pending_h = h_seq.clone();
        let mut pending_emb = backbone.embed_sequence(&init_toks)?;

        for _ in 0..MAX_EXTRA_STEPS {
            if out.chars().count() >= MAX_CHARS {
                break;
            }
            let h_new = self.head.step_draft(&pending_h, &pending_emb, &mut kv)?;
            let (nxt_tid, p_step) = backbone.lm_head_top1(&h_new)?;
            if p_step < MIN_STEP_PROB || drafted_ids.contains(&nxt_tid) {
                break;
            }
            let Some(piece) = vocab_tokens.get(nxt_tid as usize) else {
                break;
            };
            if !is_clean_ghost_piece(piece) {
                break;
            }
            if out.chars().count() + piece.chars().count() > MAX_CHARS {
                break;
            }
            out.push_str(piece);
            drafted_ids.push(nxt_tid);
            prob_sum += p_step;
            pending_h = h_new;
            pending_emb = backbone.embed_sequence(&[nxt_tid])?;
        }

        let avg_prob = prob_sum / f32::from(u16::try_from(drafted_ids.len()).unwrap_or(1));
        let n_chars = out.chars().count();
        if n_chars >= 2 && avg_prob >= MIN_AVG_PROB {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
}

fn is_clean_ghost_piece(piece: &str) -> bool {
    if piece.is_empty() || piece.chars().any(char::is_control) {
        return false;
    }
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject punctuation-bearing tokens so `SmartPunctHead` owns punctuation cleanly and EAGLE
    // never suggests stray commas or sentence breaks!
    !trimmed.chars().any(|c| {
        matches!(
            c,
            '，' | '。'
                | '？'
                | '！'
                | '、'
                | '；'
                | '：'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '（'
                | '）'
                | '《'
                | '》'
                | ','
                | '.'
                | '?'
                | '!'
                | ';'
                | ':'
                | '"'
                | '\''
                | '('
                | ')'
        )
    })
}

fn mlx_err(e: impl std::fmt::Display) -> NeuralError {
    NeuralError::Safetensors(e.to_string())
}

// =====================================================================================================
// ORACLE-TREE ONLY (cargo features `oracle-hooks` / `oracle-timing`; never part of the Chime repo).
// Everything below is append-only: no product function above is changed except by one-line
// `#[cfg]`-gated captures that are compiled out when the features are off. See
// /Users/USER/chime-port/oracle/rust-dump/neural/README.md.
// =====================================================================================================

/// Split CPU-encode / GPU-wait timing of the product's `eval()` sync points (`oracle-timing`).
#[cfg(feature = "oracle-timing")]
pub mod oracle_timing {
    use std::{cell::Cell, time::Instant};

    use mlx_rs::{
        Array,
        error::Exception,
        transforms::{async_eval, eval},
    };

    /// Stamps of the last timed sync point on this thread.
    #[derive(Debug, Clone, Copy)]
    pub struct SplitStamps {
        /// Graph fully built (lazy), about to submit.
        pub pre_eval: Instant,
        /// `async_eval` returned: graph traversed, kernels encoded, command buffer(s) committed.
        pub submitted: Instant,
        /// `eval` returned: GPU finished.
        pub done: Instant,
    }

    thread_local! {
        static LAST: Cell<Option<SplitStamps>> = const { Cell::new(None) };
        static ENABLED: Cell<bool> = const { Cell::new(true) };
    }

    /// With `false`, the sync points run the product's plain `eval` (no stamps): lets one process
    /// time the product path and the split path back to back.
    pub fn set_enabled(on: bool) {
        ENABLED.with(|c| c.set(on));
    }

    /// Takes (and clears) the stamps recorded by the last timed sync point of this thread.
    #[must_use]
    pub fn take() -> Option<SplitStamps> {
        LAST.with(Cell::take)
    }

    pub(super) fn timed_eval<'a, I>(arrays: I) -> Result<(), Exception>
    where
        I: IntoIterator<Item = &'a Array>,
    {
        let items: Vec<&Array> = arrays.into_iter().collect();
        if !ENABLED.with(Cell::get) {
            LAST.with(|c| c.set(None));
            return eval(items.iter().copied());
        }
        let pre_eval = Instant::now();
        async_eval(items.iter().copied())?;
        let submitted = Instant::now();
        eval(items.iter().copied())?;
        let done = Instant::now();
        LAST.with(|c| {
            c.set(Some(SplitStamps {
                pre_eval,
                submitted,
                done,
            }));
        });
        Ok(())
    }
}

/// Cross-validation hooks (`oracle-hooks`): accessors, per-layer collection, captures and call
/// logging.
#[cfg(feature = "oracle-hooks")]
#[allow(clippy::all, clippy::pedantic, missing_docs)]
pub mod oracle {
    use std::{
        cell::RefCell,
        io::Write,
        sync::{Mutex, OnceLock},
    };

    use chime_mlx::{EagleDraftHead, Embedding as MlxEmbedding, Linear as MlxLinear};
    use mlx_rs::{
        Array, Dtype as MlxDtype,
        fast::rms_norm,
        nn::{log_softmax, silu},
        transforms::eval,
    };

    use super::{
        AttentionMask, EagleGhostHead, MlxPrefixCache, MlxTransformer, SmartPunctHead,
        apply_stacked_lora, mlx_err,
    };
    use crate::NeuralError;

    // ---------------------------------------------------------------- captures (thread-local
    // sinks)
    /// What `step_beams_gather_lps_inner` computed right before the head.
    #[derive(Debug, Clone)]
    pub struct BeamStepCapture {
        /// `[B, 1, D]` final-normed hidden of the B beams (f16).
        pub out_norm: Array,
        /// `hetero` | `same_parent` | `single` | `concat` (the branch the product took).
        pub path: &'static str,
    }

    /// Reuse decision of one `ensure_prefix_cached_with_scales` call.
    #[derive(Debug, Clone, Copy, PartialEq, Eq)]
    pub struct PrefixStats {
        /// Target length (0 for an empty target).
        pub target_len: usize,
        /// Tokens kept from the cache (`None` for an early return: exact hit / empty target).
        pub keep: Option<usize>,
        /// Longest common prefix with the cached tokens (0 when the LoRA signature differs).
        pub common: usize,
        /// Early return (exact hit or empty target).
        pub hit: bool,
        /// Tokens run through the model.
        pub delta_len: usize,
    }

    thread_local! {
        static BEAM: RefCell<Option<BeamStepCapture>> = const { RefCell::new(None) };
        static PREFIX: RefCell<Option<PrefixStats>> = const { RefCell::new(None) };
    }

    pub(super) fn capture_beam_step(
        out_norm: &Array,
        is_hetero: bool,
        same_parent: bool,
        b: usize,
    ) {
        let path = if is_hetero {
            "hetero"
        } else if b > 1 && same_parent {
            "same_parent"
        } else if b == 1 {
            "single"
        } else {
            "concat"
        };
        BEAM.with(|c| {
            *c.borrow_mut() = Some(BeamStepCapture {
                out_norm: out_norm.clone(),
                path,
            });
        });
    }

    /// Takes the capture of the last `step_beams_gather_lps*` call on this thread.
    #[must_use]
    pub fn take_beam_step_capture() -> Option<BeamStepCapture> {
        BEAM.with(|c| c.borrow_mut().take())
    }

    pub(super) fn record_prefix(
        target_len: usize,
        keep: Option<usize>,
        common: usize,
        hit: bool,
        delta_len: usize,
    ) {
        let st = PrefixStats {
            target_len,
            keep,
            common,
            hit,
            delta_len,
        };
        PREFIX.with(|c| *c.borrow_mut() = Some(st));
        log_line(&format!(
            "prefix target={target_len} keep={} common={common} hit={hit} delta={delta_len}",
            keep.map_or(-1_i64, |k| i64::try_from(k).unwrap_or(-1)),
        ));
    }

    /// Takes the reuse decision of the last `ensure_prefix_cached_with_scales` call on this thread.
    #[must_use]
    pub fn take_prefix_stats() -> Option<PrefixStats> {
        PREFIX.with(|c| c.borrow_mut().take())
    }

    // ---------------------------------------------------------------- optional call log
    // (ORACLE_STEP_LOG)
    static LOG: OnceLock<Option<Mutex<std::fs::File>>> = OnceLock::new();

    fn log_line(line: &str) {
        let f = LOG.get_or_init(|| {
            std::env::var_os("ORACLE_STEP_LOG").and_then(|p| {
                std::fs::OpenOptions::new()
                    .create(true)
                    .append(true)
                    .open(p)
                    .ok()
                    .map(Mutex::new)
            })
        });
        if let Some(m) = f
            && let Ok(mut file) = m.lock()
        {
            let _ = writeln!(file, "{line}");
        }
    }

    pub(super) fn log_beam_call(
        b: usize,
        m: usize,
        min_len: usize,
        max_len: usize,
        hetero: bool,
        same_parent: bool,
        need_kv: bool,
    ) {
        log_line(&format!(
            "step b={b} m={m} min_len={min_len} max_len={max_len} hetero={hetero} \
             same_parent={same_parent} need_kv={need_kv}"
        ));
    }

    pub(super) fn log_score_call(n_cands: usize, active: usize, step_len: usize, closure: bool) {
        log_line(&format!(
            "score cands={n_cands} active={active} step_len={step_len} closure={closure}"
        ));
    }

    // ---------------------------------------------------------------- views of private state
    /// Borrowed view of one decoder layer's tensors.
    #[derive(Debug, Clone, Copy)]
    pub struct LayerRefs<'a> {
        pub input_norm: &'a Array,
        pub q_norm: Option<&'a Array>,
        pub k_norm: Option<&'a Array>,
        pub qkv_proj: &'a MlxLinear,
        pub o_proj: &'a MlxLinear,
        pub post_attn_norm: &'a Array,
        pub gate_up_proj: &'a MlxLinear,
        pub down_proj: &'a MlxLinear,
    }

    /// Everything `forward_hidden_sequence_with_mask` computes plus the per-layer residuals and
    /// K/V.
    #[derive(Debug, Clone)]
    pub struct ForwardCollect {
        /// `[1, L, D]` embedding rows (dequantized, f16).
        pub embed: Array,
        /// Residual stream after every decoder layer (before the final norm), `[1, L, D]` each.
        pub residuals: Vec<Array>,
        /// Per-layer post-RoPE keys `[1, n_kv, L, head_dim]`.
        pub keys: Vec<Array>,
        /// Per-layer values `[1, n_kv, L, head_dim]`.
        pub vals: Vec<Array>,
        /// Final-normed hidden `[1, L, D]`.
        pub h_final: Array,
    }

    impl MlxPrefixCache {
        /// Cached token ids.
        #[must_use]
        pub fn oracle_cached_tokens(&self) -> &[i32] {
            &self.cached_tokens
        }
        /// LoRA signature (`round(1000 * scale)` per adapter slot).
        #[must_use]
        pub fn oracle_lora_sig(&self) -> &[i32] {
            &self.lora_sig
        }
        /// Per-layer cached keys.
        #[must_use]
        pub fn oracle_keys(&self) -> &[Array] {
            &self.keys
        }
        /// Per-layer cached values.
        #[must_use]
        pub fn oracle_values(&self) -> &[Array] {
            &self.values
        }
    }

    impl EagleGhostHead {
        /// The underlying shared EAGLE draft head.
        #[must_use]
        pub fn oracle_head(&self) -> &EagleDraftHead {
            &self.head
        }
    }

    /// The product's private `is_clean_ghost_piece` (EAGLE phrase gate).
    #[must_use]
    pub fn is_clean_ghost_piece(piece: &str) -> bool {
        super::is_clean_ghost_piece(piece)
    }

    impl crate::SafetensorsReranker {
        /// The product's private `build_route_a_prefix_ids` (legacy / not pinyin-conditioned branch
        /// included).
        #[must_use]
        pub fn oracle_prefix_ids(
            &self,
            left_context: &str,
            raw_input: &str,
            scheme: chime_phonetics::ShuangpinScheme,
        ) -> Vec<u32> {
            self.build_route_a_prefix_ids(left_context, raw_input, scheme)
        }

        /// The product's `CompactVocab::encode` of the loaded vocabulary.
        #[must_use]
        pub fn oracle_encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
            self.vocab.encode(text, prepend_bos)
        }

        /// The product's closure token ids (`。，？！`) and weight.
        #[must_use]
        pub fn oracle_closure(&self) -> (Vec<u32>, f32) {
            (self.closure_token_ids.clone(), self.closure_weight)
        }
    }

    impl SmartPunctHead {
        /// Same graph as `predict_with_codeswitch` (f32 MLP); returns the raw `[7]` logits and the
        /// optional `[2]` code-switch logits instead of the argmax/probability.
        ///
        /// # Errors
        ///
        /// Returns [`NeuralError`] if Metal execution fails.
        pub fn oracle_logits(
            &self,
            h_last: &Array,
        ) -> Result<(Vec<f32>, Option<Vec<f32>>), NeuralError> {
            let hf = h_last.as_dtype(MlxDtype::Float32).map_err(mlx_err)?;
            let h1 = silu(
                &hf.matmul(&self.fc1_w_t)
                    .map_err(mlx_err)?
                    .add(&self.fc1_b)
                    .map_err(mlx_err)?,
            )
            .map_err(mlx_err)?;
            let logits = h1
                .matmul(&self.fc2_w_t)
                .map_err(mlx_err)?
                .add(&self.fc2_b)
                .map_err(mlx_err)?
                .reshape(&[7])
                .map_err(mlx_err)?;
            let cs_logits = if let (Some(cw), Some(cb)) = (self.cs_w_t.as_ref(), self.cs_b.as_ref())
            {
                Some(
                    h1.matmul(cw)
                        .map_err(mlx_err)?
                        .add(cb)
                        .map_err(mlx_err)?
                        .reshape(&[2])
                        .map_err(mlx_err)?,
                )
            } else {
                None
            };
            if let Some(csl) = cs_logits.as_ref() {
                eval([&logits, csl]).map_err(mlx_err)?;
            } else {
                eval([&logits]).map_err(mlx_err)?;
            }
            Ok((
                logits.as_slice::<f32>().to_vec(),
                cs_logits.map(|c| c.as_slice::<f32>().to_vec()),
            ))
        }
    }

    impl MlxTransformer {
        /// Quantized token embedding (also the tied `lm_head` source).
        #[must_use]
        pub fn oracle_embed_tokens(&self) -> &MlxEmbedding {
            &self.embed_tokens
        }
        /// The (tied) `lm_head` projection.
        #[must_use]
        pub fn oracle_lm_head(&self) -> &MlxLinear {
            &self.lm_head
        }
        /// `model.norm.weight`.
        #[must_use]
        pub fn oracle_final_norm(&self) -> &Array {
            &self.final_norm
        }
        /// Tensors of decoder layer `l`.
        #[must_use]
        pub fn oracle_layer(&self, l: usize) -> LayerRefs<'_> {
            let ly = &self.layers[l];
            LayerRefs {
                input_norm: &ly.input_norm,
                q_norm: ly.q_norm.as_ref(),
                k_norm: ly.k_norm.as_ref(),
                qkv_proj: &ly.qkv_proj,
                o_proj: &ly.o_proj,
                post_attn_norm: &ly.post_attn_norm,
                gate_up_proj: &ly.gate_up_proj,
                down_proj: &ly.down_proj,
            }
        }
        /// Ids of the mounted adapters in mount order.
        #[must_use]
        pub fn oracle_adapter_ids(&self) -> Vec<String> {
            self.loras.iter().map(|a| a.id.clone()).collect()
        }
        /// `base_scale` of the mounted adapters in mount order (what `ensure_prefix_cached`
        /// passes).
        #[must_use]
        pub fn oracle_default_scales(&self) -> Vec<f32> {
            self.loras.iter().map(|a| a.base_scale).collect()
        }

        fn oracle_stacked(&self, layer: usize, proj: &str) -> Option<&super::MlxStackedLoraProj> {
            let sl = self.stacked_loras.get(layer)?;
            match proj {
                "q" => sl.q.as_ref(),
                "k" => sl.k.as_ref(),
                "v" => sl.v.as_ref(),
                "o" => sl.o.as_ref(),
                "gate" => sl.gate.as_ref(),
                "up" => sl.up.as_ref(),
                "down" => sl.down.as_ref(),
                _ => None,
            }
        }

        /// `(adapter_index, rank)` slices of the stacked LoRA projection (`q|k|v|o|gate|up|down`).
        #[must_use]
        pub fn oracle_lora_slices(&self, layer: usize, proj: &str) -> Option<Vec<(usize, usize)>> {
            self.oracle_stacked(layer, proj).map(|s| s.slices.clone())
        }

        /// The product's `apply_stacked_lora(out, x, stacked[layer][proj], scales)`.
        ///
        /// # Errors
        ///
        /// Returns [`NeuralError`] if an MLX op fails.
        pub fn oracle_apply_stacked_lora(
            &self,
            layer: usize,
            proj: &str,
            out: Array,
            x: &Array,
            lora_scales: &[f32],
        ) -> Result<Array, NeuralError> {
            apply_stacked_lora(out, x, self.oracle_stacked(layer, proj), lora_scales)
        }

        /// `forward_hidden_sequence_with_mask` (same loop, same `forward_layer`) that additionally
        /// keeps the embedding, the residual after every layer and the per-layer K/V, and takes
        /// explicit LoRA scales (the product always passes `&[]` there).
        ///
        /// # Errors
        ///
        /// Returns [`NeuralError::Safetensors`] if `tokens` is empty or an MLX op fails.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        pub fn oracle_forward_collect(
            &self,
            tokens: &[u32],
            attn_mask: AttentionMask,
            lora_scales: &[f32],
        ) -> Result<ForwardCollect, NeuralError> {
            let len = tokens.len();
            if len == 0 {
                return Err(NeuralError::Safetensors(
                    "oracle_forward_collect requires non-empty tokens".to_string(),
                ));
            }
            let vocab_max = (self.config.vocab_size as i32).saturating_sub(1);
            let ids: Vec<i32> = tokens
                .iter()
                .map(|&t| i32::try_from(t).unwrap_or(0).clamp(0, vocab_max))
                .collect();
            let d = self.config.hidden_size as i32;
            let mut hidden = self.embed_tokens.lookup_batch(&ids, 1, len as i32, d)?;
            let embed = hidden.clone();
            let mut residuals = Vec::with_capacity(self.layers.len());
            let mut keys = Vec::with_capacity(self.layers.len());
            let mut vals = Vec::with_capacity(self.layers.len());
            for (l_idx, layer) in self.layers.iter().enumerate() {
                let (h, k, v) = self.forward_layer(
                    l_idx,
                    layer,
                    &hidden,
                    1,
                    len as i32,
                    0,
                    None,
                    lora_scales,
                    attn_mask,
                )?;
                residuals.push(h.clone());
                keys.push(k);
                vals.push(v);
                hidden = h;
            }
            let h_final = rms_norm(&hidden, Some(&self.final_norm), self.config.rms_norm_eps)
                .map_err(mlx_err)?;
            Ok(ForwardCollect {
                embed,
                residuals,
                keys,
                vals,
                h_final,
            })
        }

        /// Full B=1 causal forward over `tokens`, `lm_head` on EVERY position, `log_softmax` over
        /// the whole vocabulary: `[L, V]` f32 (the product's `forward_batched_gather_lps` without
        /// the gather).
        ///
        /// # Errors
        ///
        /// Returns [`NeuralError`] if an MLX op fails.
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        pub fn oracle_all_position_logprobs(
            &self,
            tokens: &[u32],
            lora_scales: &[f32],
        ) -> Result<Array, NeuralError> {
            let fc = self.oracle_forward_collect(tokens, AttentionMask::Causal, lora_scales)?;
            let logits = self
                .lm_head
                .forward(&fc.h_final)?
                .as_dtype(MlxDtype::Float32)
                .map_err(mlx_err)?;
            log_softmax(&logits, -1)
                .map_err(mlx_err)?
                .reshape(&[tokens.len() as i32, self.config.vocab_size as i32])
                .map_err(mlx_err)
        }
    }
}
