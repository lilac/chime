//! Pure-Rust Apple Silicon Metal (`mlx-rs`) Qwen3 Instruct causal generator for offline
//! selected-text voice rewriting.
//!
//! Supports Qwen3 QK-Norm (`q_norm`, `k_norm`), Grouped-Query Attention (GQA), `RoPE`, `SwiGLU`
//! MLP, tied or untied `lm_head`, dense FP16/BF16/F32 and 4-bit/8-bit affine MLX quantization,
//! single or sharded `.safetensors` (`model.safetensors.index.json`), `tokenizer.json` or
//! `vocab.json` + `merges.txt`, streaming token callbacks with immediate cancellation, and the
//! 4-gram repetition loop circuit breaker.

use std::{
    cell::RefCell,
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    time::Instant,
};

use chime_metal::MetalCausalQwen3;
use chime_mlx::{
    ByteLevelBpe, ChunkedKvCache, Embedding, Linear, LoraOverlay, QuantConfig, Qwen3AttnConfig,
    Qwen3Layer, configure_metallib, eval_batch, mlx_dim, take_tensor, transpose_2d,
};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::rms_norm,
    ops::indexing::{TryIndexOp, argmax_axis},
    transforms::eval,
};
use serde::{Deserialize, Serialize};

use crate::{
    RewriteError,
    prompt::{
        FollowUpTurn, build_qwen3_chatml_prompt, compute_max_tokens, has_repetition_loop,
        strip_conversational_wrapper,
    },
};

/// Default Qwen3 `<|endoftext|>` special token ID.
pub const DEFAULT_ENDOFTEXT_ID: u32 = 151_643;
/// Default Qwen3 `<|im_start|>` special token ID.
pub const DEFAULT_IM_START_ID: u32 = 151_644;
/// Default Qwen3 `<|im_end|>` special token ID.
pub const DEFAULT_IM_END_ID: u32 = 151_645;
/// Default Qwen3 `<think>` special token ID.
pub const DEFAULT_THINK_START_ID: u32 = 151_667;
/// Default Qwen3 `</think>` special token ID.
pub const DEFAULT_THINK_END_ID: u32 = 151_668;

/// Deserializes either a single integer or an array of integers for `eos_token_id` in
/// `config.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EosTokenIds {
    /// Single EOS token ID.
    Single(u32),
    /// Multiple EOS token IDs (e.g. `[151645, 151643]`).
    Multiple(Vec<u32>),
}

impl EosTokenIds {
    /// Returns all configured EOS token IDs.
    #[must_use]
    pub fn into_vec(self) -> Vec<u32> {
        match self {
            Self::Single(id) => vec![id],
            Self::Multiple(ids) => ids,
        }
    }
}

/// Optional quantization parameters parsed from `config.json` (`quantization` or
/// `quantization_config`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct RewriteQuantConfig {
    /// Quantization group size (typically `64` or `32`).
    pub group_size: i32,
    /// Quantization bit-width (`3`, `4`, `6`, or `8`).
    pub bits: i32,
    /// Optional bit-width override for `embed_tokens` / `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_bits: Option<i32>,
    /// Optional group-size override for `embed_tokens` / `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_group_size: Option<i32>,
}

/// Qwen3 Instruct model hyperparameters loaded from `config.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Qwen3Config {
    /// Hidden dimension (`d_model`, e.g. `2048` for Qwen3-1.7B, `2560` for Qwen3-4B).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension.
    pub intermediate_size: usize,
    /// Number of decoder transformer layers.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value attention heads (GQA).
    pub num_key_value_heads: usize,
    /// Explicit per-head dimension (`128` on Qwen3-1.7B / Qwen3-4B).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Vocabulary size (`151936` on Qwen3 Instruct).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon (defaults to `1e-6`).
    #[serde(default = "default_rms_norm_eps")]
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency (defaults to `1_000_000.0`).
    #[serde(default = "default_rope_theta")]
    pub rope_theta: f32,
    /// Whether `lm_head` shares weights with `embed_tokens`.
    #[serde(default)]
    pub tie_word_embeddings: bool,
    /// Optional EOS token ID(s) declared in `config.json`.
    #[serde(default)]
    pub eos_token_id: Option<EosTokenIds>,
    /// Native `mlx-lm` affine quantization configuration.
    #[serde(default)]
    pub quantization: Option<RewriteQuantConfig>,
    /// Alternate `HuggingFace` / MLX quantization configuration field name.
    #[serde(default)]
    pub quantization_config: Option<RewriteQuantConfig>,
}

const fn default_rms_norm_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

impl Qwen3Config {
    /// Returns the effective per-head dimension (`head_dim` if set and non-zero, otherwise
    /// `hidden_size / num_attention_heads`).
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        match self.head_dim {
            Some(hd) if hd > 0 => hd,
            _ if self.num_attention_heads > 0 => self.hidden_size / self.num_attention_heads,
            _ => 0,
        }
    }

    /// Returns the active quantization configuration (`quantization` taking precedence over
    /// `quantization_config`).
    #[must_use]
    pub const fn effective_quant(&self) -> Option<RewriteQuantConfig> {
        match self.quantization {
            Some(q) => Some(q),
            None => self.quantization_config,
        }
    }
}

/// Decoding and sampling parameters for [`Qwen3RewriteModel`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingConfig {
    /// Softmax sampling temperature (`0.0` = deterministic greedy argmax, default `0.2`).
    pub temperature: f32,
    /// Nucleus (`top-p`) cumulative probability mass threshold (default `0.9`).
    pub top_p: f32,
    /// Deterministic PRNG seed for reproducible non-greedy sampling.
    pub seed: u64,
    /// Optional hard token budget override; when `None`, uses [`compute_max_tokens`].
    pub max_tokens: Option<usize>,
}

impl Default for SamplingConfig {
    fn default() -> Self {
        Self {
            temperature: 0.2,
            top_p: 0.9,
            seed: 0x517c_c1b7_2722_0a95,
            max_tokens: None,
        }
    }
}

impl SamplingConfig {
    /// Deterministic greedy decoding configuration (`temperature = 0.0`).
    #[must_use]
    pub const fn greedy() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            seed: 0,
            max_tokens: None,
        }
    }
}

/// Telemetry and text output produced by a completed rewrite generation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewriteGenerationResult {
    /// Raw decoded model text before conversational-wrapper stripping.
    pub raw_text: String,
    /// Cleaned rewritten text ready for preview and replacement.
    pub final_text: String,
    /// Total number of generated tokens (excluding stop token).
    pub tokens_generated: usize,
    /// Time to first emitted token in milliseconds.
    pub ttft_ms: u64,
    /// End-to-end generation time in milliseconds.
    pub total_ms: u64,
    /// `true` if generation was terminated early by the 4-gram repetition loop guard.
    pub stopped_by_repetition_guard: bool,
}

/// Pure-Rust Qwen3 Instruct tokenizer backed by [`chime_mlx::ByteLevelBpe`], loading either
/// `vocab.json` + `merges.txt` or `tokenizer.json`.
#[derive(Debug, Clone)]
pub struct RewriteTokenizer {
    bpe: ByteLevelBpe,
    special_tokens: Vec<(String, u32)>,
    special_ids: HashMap<u32, String>,
    eos_ids: HashSet<u32>,
}

impl RewriteTokenizer {
    /// Loads tokenizer tables from `model_dir`, supporting `vocab.json` + `merges.txt` (with
    /// optional `tokenizer_config.json`) as well as single-file `HuggingFace` `tokenizer.json`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError::InvalidPack`] or [`RewriteError::Parse`] if tokenizer assets are
    /// missing or malformed.
    pub fn load_dir(model_dir: &Path, cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        let mut special_map: HashMap<String, u32> = HashMap::new();
        let vocab_path = model_dir.join("vocab.json");
        let merges_path = model_dir.join("merges.txt");
        let tokenizer_json_path = model_dir.join("tokenizer.json");

        let bpe = if vocab_path.is_file() && merges_path.is_file() {
            ByteLevelBpe::from_dir(model_dir)?
        } else if tokenizer_json_path.is_file() {
            load_bpe_from_tokenizer_json(&tokenizer_json_path, &mut special_map)?
        } else {
            return Err(RewriteError::InvalidPack(format!(
                "missing tokenizer files in {} (expected vocab.json+merges.txt or tokenizer.json)",
                model_dir.display()
            )));
        };

        // Also ingest added_tokens from tokenizer.json if both vocab.json and tokenizer.json exist.
        if vocab_path.is_file() && merges_path.is_file() && tokenizer_json_path.is_file() {
            let _ = ingest_added_tokens_from_tokenizer_json(&tokenizer_json_path, &mut special_map);
        }

        // Ingest `added_tokens_decoder` from `tokenizer_config.json` when present.
        let tok_cfg_path = model_dir.join("tokenizer_config.json");
        if tok_cfg_path.is_file()
            && let Ok(raw) = fs::read_to_string(&tok_cfg_path)
            && let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw)
            && let Some(added) = val
                .get("added_tokens_decoder")
                .and_then(serde_json::Value::as_object)
        {
            for (id_str, entry) in added {
                if let (Ok(id), Some(content)) = (
                    id_str.parse::<u32>(),
                    entry.get("content").and_then(serde_json::Value::as_str),
                ) {
                    special_map.insert(content.to_owned(), id);
                }
            }
        }

        // Honor any special tokens embedded directly inside vocab.json.
        for tok in [
            "<|endoftext|>",
            "<|im_start|>",
            "<|im_end|>",
            "<think>",
            "</think>",
        ] {
            if let Some(id) = bpe.raw_token_id(tok) {
                special_map.insert(tok.to_owned(), id);
            }
        }

        // Populate Qwen3 defaults when vocab is full-sized (>= 151_669) and entries were absent.
        if cfg.vocab_size > DEFAULT_THINK_END_ID as usize {
            for &(tok, default_id) in &[
                ("<|endoftext|>", DEFAULT_ENDOFTEXT_ID),
                ("<|im_start|>", DEFAULT_IM_START_ID),
                ("<|im_end|>", DEFAULT_IM_END_ID),
                ("<think>", DEFAULT_THINK_START_ID),
                ("</think>", DEFAULT_THINK_END_ID),
            ] {
                special_map.entry(tok.to_owned()).or_insert(default_id);
            }
        }

        let mut special_ids: HashMap<u32, String> = HashMap::with_capacity(special_map.len());
        let mut special_tokens: Vec<(String, u32)> = Vec::with_capacity(special_map.len());
        for (tok, id) in special_map {
            if (id as usize) < cfg.vocab_size {
                special_ids.insert(id, tok.clone());
                special_tokens.push((tok, id));
            }
        }
        // Sort longest-first so `<|im_start|>` matches deterministically before any shorter prefix.
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut eos_ids = HashSet::new();
        if let Some(eos) = cfg.eos_token_id.clone() {
            for id in eos.into_vec() {
                if (id as usize) < cfg.vocab_size {
                    eos_ids.insert(id);
                }
            }
        }
        for (tok, id) in &special_tokens {
            if tok == "<|im_end|>" || tok == "<|endoftext|>" {
                eos_ids.insert(*id);
            }
        }
        if eos_ids.is_empty() && cfg.vocab_size > DEFAULT_IM_END_ID as usize {
            eos_ids.insert(DEFAULT_IM_END_ID);
            eos_ids.insert(DEFAULT_ENDOFTEXT_ID);
        }

        Ok(Self {
            bpe,
            special_tokens,
            special_ids,
            eos_ids,
        })
    }

    /// Encodes a `ChatML` prompt string into `i32` token IDs, matching special tokens atomically
    /// and encoding regular text spans with Qwen3 byte-level BPE.
    #[must_use]
    pub fn encode_chatml(&self, prompt: &str) -> Vec<i32> {
        let mut ids = Vec::with_capacity(prompt.len() / 2 + 16);
        let mut cursor = 0usize;
        let bytes_len = prompt.len();

        while cursor < bytes_len {
            let mut next_match: Option<(usize, usize, u32)> = None;
            let rest = &prompt[cursor..];
            for (tok, id) in &self.special_tokens {
                if let Some(rel) = rest.find(tok.as_str()) {
                    let abs = cursor + rel;
                    let is_better = match next_match {
                        None => true,
                        Some((best_abs, best_len, _)) => {
                            abs < best_abs || (abs == best_abs && tok.len() > best_len)
                        }
                    };
                    if is_better {
                        next_match = Some((abs, tok.len(), *id));
                    }
                }
            }

            if let Some((match_pos, match_len, special_id)) = next_match {
                if match_pos > cursor {
                    ids.extend(self.bpe.encode_i32(&prompt[cursor..match_pos]));
                }
                if let Ok(sid) = i32::try_from(special_id) {
                    ids.push(sid);
                }
                cursor = match_pos + match_len;
            } else {
                ids.extend(self.bpe.encode_i32(&prompt[cursor..]));
                break;
            }
        }
        ids
    }

    /// Returns `true` if `token_id` is an EOS/stop token (`<|im_end|>`, `<|endoftext|>`, etc.).
    #[must_use]
    pub fn is_eos(&self, token_id: u32) -> bool {
        self.eos_ids.contains(&token_id)
    }

    /// Appends raw decoded bytes for a non-special token ID into `buf`.
    pub fn append_token_bytes(&self, token_id: u32, buf: &mut Vec<u8>) {
        if self.special_ids.contains_key(&token_id) {
            return;
        }
        buf.extend_from_slice(self.bpe.decode_id_bytes(token_id));
    }

    /// Decodes a sequence of generated token IDs into UTF-8 text, omitting special tokens.
    #[must_use]
    pub fn decode_tokens(&self, tokens: &[u32]) -> String {
        let mut bytes = Vec::with_capacity(tokens.len() * 3);
        for &tok in tokens {
            self.append_token_bytes(tok, &mut bytes);
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn load_bpe_from_tokenizer_json(
    path: &Path,
    special_map: &mut HashMap<String, u32>,
) -> Result<ByteLevelBpe, RewriteError> {
    let raw = fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    let model = root
        .get("model")
        .ok_or_else(|| RewriteError::Parse("tokenizer.json missing `model` object".into()))?;
    let vocab_obj = model
        .get("vocab")
        .and_then(serde_json::Value::as_object)
        .ok_or_else(|| RewriteError::Parse("tokenizer.json missing `model.vocab`".into()))?;

    let mut token_to_id = HashMap::with_capacity(vocab_obj.len());
    for (tok, id_val) in vocab_obj {
        if let Some(id_u64) = id_val.as_u64()
            && let Ok(id_u32) = u32::try_from(id_u64)
        {
            token_to_id.insert(tok.clone(), id_u32);
        }
    }

    let mut merges_raw = String::new();
    if let Some(merges_arr) = model.get("merges").and_then(serde_json::Value::as_array) {
        merges_raw.reserve(merges_arr.len() * 12);
        for item in merges_arr {
            if let Some(line) = item.as_str() {
                merges_raw.push_str(line);
                merges_raw.push('\n');
            } else if let Some(pair) = item.as_array()
                && pair.len() == 2
                && let (Some(a), Some(b)) = (pair[0].as_str(), pair[1].as_str())
            {
                merges_raw.push_str(a);
                merges_raw.push(' ');
                merges_raw.push_str(b);
                merges_raw.push('\n');
            }
        }
    }

    extract_added_tokens(&root, special_map);
    Ok(ByteLevelBpe::from_parts(token_to_id, &merges_raw))
}

fn ingest_added_tokens_from_tokenizer_json(
    path: &Path,
    special_map: &mut HashMap<String, u32>,
) -> Result<(), RewriteError> {
    let raw = fs::read_to_string(path)?;
    let root: serde_json::Value = serde_json::from_str(&raw)?;
    extract_added_tokens(&root, special_map);
    Ok(())
}

fn extract_added_tokens(root: &serde_json::Value, special_map: &mut HashMap<String, u32>) {
    if let Some(added) = root
        .get("added_tokens")
        .and_then(serde_json::Value::as_array)
    {
        for entry in added {
            if let (Some(content), Some(id_u64)) = (
                entry.get("content").and_then(serde_json::Value::as_str),
                entry.get("id").and_then(serde_json::Value::as_u64),
            ) && let Ok(id_u32) = u32::try_from(id_u64)
            {
                special_map.insert(content.to_owned(), id_u32);
            }
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct LoraCapabilities(u8);

impl LoraCapabilities {
    const SELF_REPAIR_GATE: u8 = 1 << 0;
    const UNIFIED_POLISH: u8 = 1 << 1;
    const HISTORY_CONTEXT: u8 = 1 << 2;
    const KEEP_EARLY_EXIT: u8 = 1 << 3;

    const fn from_config(cfg: &RewriteLoraConfig) -> Self {
        let mut bits = 0u8;
        if cfg.supports_self_repair_gate {
            bits |= Self::SELF_REPAIR_GATE;
        }
        if cfg.supports_unified_polish {
            bits |= Self::UNIFIED_POLISH;
        }
        if cfg.supports_history_context {
            bits |= Self::HISTORY_CONTEXT;
        }
        if cfg.supports_keep_early_exit {
            bits |= Self::KEEP_EARLY_EXIT;
        }
        Self(bits)
    }

    const fn has(self, flag: u8) -> bool {
        (self.0 & flag) != 0
    }
}

#[derive(Debug, Deserialize)]
#[allow(clippy::struct_excessive_bools)]
struct RewriteLoraConfig {
    #[serde(default)]
    rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    scale: Option<f32>,
    #[serde(default)]
    supports_self_repair_gate: bool,
    #[serde(default)]
    supports_unified_polish: bool,
    #[serde(default)]
    supports_history_context: bool,
    #[serde(default)]
    supports_keep_early_exit: bool,
    #[serde(default)]
    keep_early_exit_margin: Option<f32>,
}

const DEFAULT_KEEP_EARLY_EXIT_MARGIN: f32 = 6.0;
const CANCEL_OVERRIDE_MARGIN: f32 = 1.5;

struct RawLoraBundle {
    tensors: HashMap<String, Array>,
    scale: f32,
    capabilities: LoraCapabilities,
    keep_early_exit_margin: f32,
}

fn load_rewrite_lora_meta(
    model_dir: &Path,
) -> Result<Option<(std::path::PathBuf, f32, LoraCapabilities, f32)>, RewriteError> {
    let st_path = model_dir.join("rewrite_lora.safetensors");
    if !st_path.is_file() {
        return Ok(None);
    }
    let cfg_path = model_dir.join("rewrite_lora_config.json");
    let (scale, capabilities, keep_early_exit_margin) = if cfg_path.is_file() {
        let bytes = fs::read(&cfg_path).map_err(|e| {
            RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let cfg: RewriteLoraConfig = serde_json::from_slice(&bytes)?;
        let sc = cfg.scale.unwrap_or_else(|| match (cfg.alpha, cfg.rank) {
            (Some(a), Some(r)) if r > 0.0 => a / r,
            _ => 1.0,
        });
        let margin = cfg
            .keep_early_exit_margin
            .filter(|m| m.is_finite() && *m >= 0.0)
            .unwrap_or(DEFAULT_KEEP_EARLY_EXIT_MARGIN);
        (sc, LoraCapabilities::from_config(&cfg), margin)
    } else {
        (
            1.0,
            LoraCapabilities::default(),
            DEFAULT_KEEP_EARLY_EXIT_MARGIN,
        )
    };
    Ok(Some((st_path, scale, capabilities, keep_early_exit_margin)))
}

fn load_optional_rewrite_lora(model_dir: &Path) -> Result<Option<RawLoraBundle>, RewriteError> {
    let Some((st_path, scale, capabilities, keep_early_exit_margin)) =
        load_rewrite_lora_meta(model_dir)?
    else {
        return Ok(None);
    };
    let tensors = Array::load_safetensors(&st_path)
        .map_err(|e| RewriteError::Mlx(format!("failed to load {}: {e}", st_path.display())))?;
    Ok(Some(RawLoraBundle {
        tensors,
        scale,
        capabilities,
        keep_early_exit_margin,
    }))
}

fn take_optional_lora(
    lora_raw: &mut Option<RawLoraBundle>,
    prefix: &str,
) -> Result<Vec<LoraOverlay>, RewriteError> {
    let Some(bundle) = lora_raw.as_mut() else {
        return Ok(Vec::new());
    };
    let Some(a) = bundle
        .tensors
        .remove(&format!("{prefix}.lora_A.weight"))
        .or_else(|| bundle.tensors.remove(&format!("{prefix}.lora_A")))
    else {
        return Ok(Vec::new());
    };
    let Some(b) = bundle
        .tensors
        .remove(&format!("{prefix}.lora_B.weight"))
        .or_else(|| bundle.tensors.remove(&format!("{prefix}.lora_B")))
    else {
        return Ok(Vec::new());
    };
    let a_t = transpose_2d(&a.as_dtype(MlxDtype::Float16).map_err(mlx_err)?)?;
    let b_t = transpose_2d(&b.as_dtype(MlxDtype::Float16).map_err(mlx_err)?)?;
    let b_t_scaled = if (bundle.scale - 1.0).abs() < 1e-6 {
        b_t
    } else {
        let sc = Array::from_f32(bundle.scale)
            .as_dtype(MlxDtype::Float16)
            .map_err(mlx_err)?;
        b_t.multiply(&sc).map_err(mlx_err)?
    };
    Ok(vec![LoraOverlay { a_t, b_t_scaled }])
}

fn load_qwen3_layer(
    raw: &mut HashMap<String, Array>,
    lora_raw: &mut Option<RawLoraBundle>,
    idx: usize,
    qcfg: Option<QuantConfig>,
) -> Result<Qwen3Layer, RewriteError> {
    let p = format!("model.layers.{idx}");
    let input_norm = take_tensor(raw, &format!("{p}.input_layernorm.weight"))?;
    let q_proj = Linear::load(raw, &format!("{p}.self_attn.q_proj"), qcfg)?;
    let q_bias = raw.remove(&format!("{p}.self_attn.q_proj.bias"));
    let q_norm = raw.remove(&format!("{p}.self_attn.q_norm.weight"));
    let k_proj = Linear::load(raw, &format!("{p}.self_attn.k_proj"), qcfg)?;
    let k_bias = raw.remove(&format!("{p}.self_attn.k_proj.bias"));
    let k_norm = raw.remove(&format!("{p}.self_attn.k_norm.weight"));
    let v_proj = Linear::load(raw, &format!("{p}.self_attn.v_proj"), qcfg)?;
    let v_bias = raw.remove(&format!("{p}.self_attn.v_proj.bias"));
    let qkv_proj = Linear::concat_outputs_lazy(&[&q_proj, &k_proj, &v_proj])?;
    let o_proj = Linear::load(raw, &format!("{p}.self_attn.o_proj"), qcfg)?;
    let post_attn_norm = take_tensor(raw, &format!("{p}.post_attention_layernorm.weight"))?;
    let gate_proj = Linear::load(raw, &format!("{p}.mlp.gate_proj"), qcfg)?;
    let up_proj = Linear::load(raw, &format!("{p}.mlp.up_proj"), qcfg)?;
    let gate_up_proj = Linear::concat_outputs_lazy(&[&gate_proj, &up_proj])?;
    let down_proj = Linear::load(raw, &format!("{p}.mlp.down_proj"), qcfg)?;
    let q_lora = take_optional_lora(lora_raw, &format!("{p}.self_attn.q_proj"))?;
    let v_lora = take_optional_lora(lora_raw, &format!("{p}.self_attn.v_proj"))?;
    let o_lora = take_optional_lora(lora_raw, &format!("{p}.self_attn.o_proj"))?;
    let down_lora = take_optional_lora(lora_raw, &format!("{p}.mlp.down_proj"))?;
    Ok(Qwen3Layer {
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
        q_lora,
        v_lora,
        o_lora,
        down_lora,
    })
}

/// Decision emitted by [`Qwen3RewriteModel::run_voice_self_repair_gate`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum VoiceRepairDecision {
    /// No spoken self-correction detected (`KEEP` early-exit on token 0).
    Keep,
    /// Intra-utterance self-correction applied to the current utterance (`EDIT:<repaired>`).
    Edit(String),
    /// Cross-sentence self-correction amending the immediately preceding committed utterance
    /// (`REPLACE:<repaired_prev>`).
    ReplacePrev(String),
    /// Speaker asked to abort/discard the entire utterance (`CANCEL` early-exit on token 0).
    Cancel,
}

/// Runs the DES-372 1-token prefill-gated voice self-repair pass on `draft` (and optional
/// `prev_commit` for unified cross-sentence correction).
///
/// Returns `(decision, ttft_ms, total_ms)`.
fn validate_repaired_span(reference: &str, candidate: &str) -> Option<String> {
    let cleaned = crate::prompt::strip_conversational_wrapper(reference, candidate.trim());
    let trimmed = cleaned.trim();
    let ref_chars = reference.trim().chars().count();
    let out_chars = trimmed.chars().count();
    if trimmed.is_empty()
        || ref_chars == 0
        || out_chars * 5 < ref_chars
        || out_chars * 100 > ref_chars * 145 + 24
    {
        return None;
    }
    Some(trimmed.to_string())
}

/// Cached prompt KV prefix retained across requests so identical system/instruction headers
/// are never re-prefilled.
#[derive(Debug)]
struct PromptPrefixCache {
    tokens: Vec<i32>,
    caches: Vec<ChunkedKvCache>,
}

const MIN_REUSABLE_PREFIX_TOKENS: usize = 24;
/// Hard ceiling for GPU Prompt KV Prefix Cache (`1536` tokens ~= `172 MB` worst-case on
/// Qwen3-1.7B FP16; typical 1,024-token `[HISTORY]` window ~= `112 MB`).
const MAX_CACHED_PREFIX_TOKENS: usize = 1536;
/// Linear KV pool capacity for the native Metal 3.1 rewrite backend (`2048` tokens covers the
/// `1536`-token cached prefix plus up to `512` suffix + generated tokens).
const NATIVE_METAL_MAX_KV_SLOTS: usize = 2048;

#[derive(Debug)]
struct MlxRewriteInner {
    embed_tokens: Embedding,
    layers: Vec<Qwen3Layer>,
    final_norm: Array,
    lm_head: Linear,
    prefix_cache: RefCell<Option<PromptPrefixCache>>,
}

#[derive(Debug)]
enum RewriteBackend {
    NativeMetal(Box<RefCell<MetalCausalQwen3>>),
    Mlx(Box<MlxRewriteInner>),
}

enum RewriteKvState {
    NativeMetal { pos: usize },
    Mlx(Vec<ChunkedKvCache>),
}

impl RewriteKvState {
    fn offset(&self) -> usize {
        match self {
            Self::NativeMetal { pos } => *pos,
            Self::Mlx(caches) => caches
                .first()
                .and_then(|c| usize::try_from(c.offset()).ok())
                .unwrap_or(0),
        }
    }

    fn truncate(&mut self, keep_len: usize) {
        match self {
            Self::NativeMetal { pos } => {
                *pos = (*pos).min(keep_len);
            }
            Self::Mlx(caches) => {
                if let Ok(keep_i32) = i32::try_from(keep_len) {
                    for c in caches.iter_mut() {
                        c.truncate(keep_i32);
                    }
                }
            }
        }
    }
}

enum LogitsHandle {
    HostF32(Vec<f32>),
    Mlx(Array),
}

impl LogitsHandle {
    fn argmax(&self) -> Result<u32, RewriteError> {
        match self {
            Self::HostF32(vals) => {
                let mut best_i = 0usize;
                let mut best_v = f32::NEG_INFINITY;
                for (i, &v) in vals.iter().enumerate() {
                    if v > best_v {
                        best_v = v;
                        best_i = i;
                    }
                }
                u32::try_from(best_i).map_err(|_| RewriteError::Mlx("argmax overflow".into()))
            }
            Self::Mlx(arr) => {
                let tok_arr = argmax_axis(arr, -1, false)
                    .and_then(|a| a.reshape(&[]))
                    .and_then(|a| a.as_dtype(MlxDtype::Uint32))
                    .map_err(mlx_err)?;
                eval([&tok_arr]).map_err(mlx_err)?;
                tok_arr
                    .as_slice::<u32>()
                    .first()
                    .copied()
                    .ok_or_else(|| RewriteError::Mlx("empty argmax output".into()))
            }
        }
    }

    fn sample(&self, sampling: &SamplingConfig, rng_state: &mut u64) -> Result<u32, RewriteError> {
        if sampling.temperature <= 1e-5 {
            return self.argmax();
        }
        match self {
            Self::HostF32(vals) => sample_from_f32_slice(vals, sampling, rng_state),
            Self::Mlx(arr) => {
                let logits_f32 = if arr.dtype() == MlxDtype::Float32 {
                    arr.clone()
                } else {
                    arr.as_dtype(MlxDtype::Float32).map_err(mlx_err)?
                };
                eval([&logits_f32]).map_err(mlx_err)?;
                sample_from_f32_slice(logits_f32.as_slice::<f32>(), sampling, rng_state)
            }
        }
    }

    fn logits_at_ids(&self, token_ids: &[i32]) -> Result<Vec<f32>, RewriteError> {
        match self {
            Self::HostF32(vals) => Ok(token_ids
                .iter()
                .map(|&tid| {
                    usize::try_from(tid)
                        .ok()
                        .and_then(|i| vals.get(i).copied())
                        .unwrap_or(f32::NEG_INFINITY)
                })
                .collect()),
            Self::Mlx(arr) => {
                let f32_arr = arr.as_dtype(MlxDtype::Float32).map_err(mlx_err)?;
                eval([&f32_arr]).map_err(mlx_err)?;
                let slice = f32_arr.as_slice::<f32>();
                Ok(token_ids
                    .iter()
                    .map(|&tid| {
                        usize::try_from(tid)
                            .ok()
                            .and_then(|i| slice.get(i).copied())
                            .unwrap_or(f32::NEG_INFINITY)
                    })
                    .collect())
            }
        }
    }
}

fn prefer_native_metal_rewrite(cfg: &Qwen3Config) -> bool {
    if std::env::var("CHIME_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("mlx")) {
        return false;
    }
    let Some(qc) = cfg.effective_quant() else {
        return false;
    };
    let eb = qc.embed_bits.unwrap_or(qc.bits);
    matches!(qc.bits, 4 | 8) && matches!(eb, 4 | 8) && matches!(cfg.effective_head_dim(), 64 | 128)
}

fn i32_slice_to_u32(tokens: &[i32]) -> Vec<u32> {
    tokens
        .iter()
        .map(|&t| u32::try_from(t).unwrap_or(0))
        .collect()
}

/// Pure-Rust Apple Silicon Metal Qwen3 Instruct model for local streaming text rewriting.
#[derive(Debug)]
pub struct Qwen3RewriteModel {
    config: Qwen3Config,
    tokenizer: RewriteTokenizer,
    backend: RewriteBackend,
    capabilities: LoraCapabilities,
    keep_early_exit_margin: f32,
}

impl Qwen3RewriteModel {
    /// Loads a Qwen3 Instruct model directory (`config.json`, `tokenizer.json` or
    /// `vocab.json` + `merges.txt`, and `model.safetensors` or sharded
    /// `model.safetensors.index.json`) onto Apple Silicon Metal unified memory.
    ///
    /// Defaults to native Metal 3.1 (zero MLX) for quantized 4-bit/8-bit checkpoints unless
    /// `CHIME_BACKEND=mlx` is explicitly set.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if configuration, tokenizer, or safetensors loading fails.
    pub fn load(model_dir: &Path) -> Result<Self, RewriteError> {
        let cfg_path = model_dir.join("config.json");
        let cfg_bytes = fs::read(&cfg_path).map_err(|e| {
            RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let config: Qwen3Config = serde_json::from_slice(&cfg_bytes)?;
        let use_metal = prefer_native_metal_rewrite(&config);
        Self::load_inner(model_dir, config, use_metal)
    }

    #[allow(clippy::too_many_lines)]
    fn load_inner(
        model_dir: &Path,
        config: Qwen3Config,
        use_metal: bool,
    ) -> Result<Self, RewriteError> {
        if config.num_attention_heads == 0
            || config.num_key_value_heads == 0
            || config.num_hidden_layers == 0
            || config.vocab_size == 0
            || config.effective_head_dim() == 0
        {
            return Err(RewriteError::InvalidPack(
                "invalid Qwen3Config dimensions (zero layer/head/vocab count)".into(),
            ));
        }

        let tokenizer = RewriteTokenizer::load_dir(model_dir, &config)?;

        if use_metal {
            let lora_meta = load_rewrite_lora_meta(model_dir)?;
            let capabilities = lora_meta
                .as_ref()
                .map_or_else(LoraCapabilities::default, |m| m.2);
            let keep_early_exit_margin = lora_meta
                .as_ref()
                .map_or(DEFAULT_KEEP_EARLY_EXIT_MARGIN, |m| m.3);

            let mut metal = MetalCausalQwen3::load(model_dir, NATIVE_METAL_MAX_KV_SLOTS)
                .map_err(|e| RewriteError::Mlx(format!("native metal rewrite load failed: {e}")))?;
            if let Some((st_path, scale, _, _)) = lora_meta {
                metal
                    .mount_lora("rewrite_lora", &st_path, scale)
                    .map_err(|e| {
                        RewriteError::Mlx(format!("native metal rewrite lora load failed: {e}"))
                    })?;
            }
            return Ok(Self {
                config,
                tokenizer,
                backend: RewriteBackend::NativeMetal(Box::new(RefCell::new(metal))),
                capabilities,
                keep_early_exit_margin,
            });
        }

        configure_metallib(model_dir);
        let _ = mlx_rs::memory::set_cache_limit(128 * 1024 * 1024);

        let mut raw = load_safetensors_dir(model_dir)?;
        let mut lora_raw = load_optional_rewrite_lora(model_dir)?;
        let capabilities = lora_raw
            .as_ref()
            .map_or_else(LoraCapabilities::default, |b| b.capabilities);
        let keep_early_exit_margin = lora_raw
            .as_ref()
            .map_or(DEFAULT_KEEP_EARLY_EXIT_MARGIN, |b| b.keep_early_exit_margin);

        let qcfg = config.effective_quant().map(|qc| QuantConfig {
            group_size: qc.group_size,
            bits: qc.bits,
        });
        let embed_qcfg = config.effective_quant().map(|qc| QuantConfig {
            group_size: qc.embed_group_size.unwrap_or(qc.group_size),
            bits: qc.embed_bits.unwrap_or(qc.bits),
        });

        let embed_tokens = Embedding::load(&mut raw, "model.embed_tokens", embed_qcfg)?;
        let final_norm = take_tensor(&mut raw, "model.norm.weight")?;
        let lm_head = if raw.contains_key("lm_head.weight") {
            Linear::load(&mut raw, "lm_head", embed_qcfg)?
        } else {
            embed_tokens.to_tied_linear()
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers);
        for idx in 0..config.num_hidden_layers {
            layers.push(load_qwen3_layer(&mut raw, &mut lora_raw, idx, qcfg)?);
        }

        // Single batched Metal eval across all fused projections and optional LoRA overlays.
        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 14 + 1);
        for layer in &layers {
            layer.collect_eval_arrays(&mut to_eval);
        }
        to_eval.push(&final_norm);
        eval_batch(&to_eval)?;

        Ok(Self {
            config,
            tokenizer,
            backend: RewriteBackend::Mlx(Box::new(MlxRewriteInner {
                embed_tokens,
                layers,
                final_norm,
                lm_head,
                prefix_cache: RefCell::new(None),
            })),
            capabilities,
            keep_early_exit_margin,
        })
    }

    /// Returns `true` when running on the zero-MLX native Metal 3.1 backend.
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        matches!(self.backend, RewriteBackend::NativeMetal(_))
    }

    /// Releases transient GPU KV pool & scratchpad memory back to macOS unified memory while idle.
    pub fn trim_memory(&self) {
        match &self.backend {
            RewriteBackend::NativeMetal(metal) => {
                metal.borrow_mut().trim_memory();
            }
            RewriteBackend::Mlx(mlx) => {
                *mlx.prefix_cache.borrow_mut() = None;
                let _ = mlx_rs::memory::clear_cache();
            }
        }
    }

    /// Returns the loaded model's configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.config
    }

    /// Returns `true` when the loaded `rewrite_lora` supports the DES-372 1-token `KEEP` / `EDIT:`
    /// spoken self-repair gate.
    #[must_use]
    pub const fn supports_self_repair_gate(&self) -> bool {
        self.capabilities.has(LoraCapabilities::SELF_REPAIR_GATE)
    }

    /// Returns `true` when the loaded `rewrite_lora` (`v12+`) supports the Stage 2B Unified
    /// Speculative Voice Polish contract (`POLISH:` / `REPLACE:` / `CANCEL`).
    #[must_use]
    pub const fn supports_unified_polish(&self) -> bool {
        self.capabilities.has(LoraCapabilities::UNIFIED_POLISH)
    }

    /// Returns `true` when the loaded `rewrite_lora` (`v13+`) supports read-only `[HISTORY]`
    /// session discourse context for topic/terminology disambiguation.
    #[must_use]
    pub const fn supports_history_context(&self) -> bool {
        self.capabilities.has(LoraCapabilities::HISTORY_CONTEXT)
    }

    /// Returns `true` when the loaded `rewrite_lora` (`v13+`) supports 1-token `KEEP` early-exit
    /// so already-clean utterances return in ~25 ms without regenerating the whole sentence.
    #[must_use]
    pub const fn supports_keep_early_exit(&self) -> bool {
        self.capabilities.has(LoraCapabilities::KEEP_EARLY_EXIT)
    }

    fn effective_voice_polish_instruction(&self) -> &'static str {
        if self.supports_history_context() || self.supports_keep_early_exit() {
            crate::prompt::VOICE_UNIFIED_POLISH_V13_INSTRUCTION
        } else {
            crate::prompt::VOICE_UNIFIED_POLISH_INSTRUCTION
        }
    }

    /// Pre-warms the Metal shaders and shared KV Prefix Cache for the active voice polish
    /// instruction right after worker startup so the very first voice utterance skips ~200 ms of
    /// cold prefill.
    pub fn warmup_voice_polish_prefix(&self) {
        if !self.supports_unified_polish() {
            return;
        }
        let instruction = self.effective_voice_polish_instruction();
        let probe = build_qwen3_chatml_prompt("", instruction, &[]);
        let prefix_only = probe
            .split_once("<|im_end|>\n<|im_start|>assistant")
            .map_or(probe.as_str(), |(p, _)| p);
        let prompt_ids = self.tokenizer.encode_chatml(prefix_only);
        if prompt_ids.is_empty() {
            return;
        }
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);
        if lcp < prompt_ids.len() && self.forward_tokens(&prompt_ids[lcp..], &mut caches).is_ok() {
            self.save_prefix_cache(&prompt_ids, caches);
        }
    }

    /// Runs Stage 2B Unified Speculative `Qwen3-1.7B` Voice Polish (`POLISH:<cleaned>` /
    /// `REPLACE:<cleaned_prev>` / `CANCEL`) accelerated by bit-exact `k=8` prompt-lookup
    /// speculative verification against `draft` (or `prev_commit` when replacing).
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if MLX Metal generation fails.
    pub fn run_voice_unified_polish_speculative(
        &self,
        draft: &str,
        ctx_terms: &[String],
        prev_commit: Option<&str>,
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        self.run_voice_unified_polish_speculative_with_history(draft, ctx_terms, prev_commit, None)
    }

    /// Evaluates Token-0 logits for calibrated `KEEP` early-exit (`v13+`).
    ///
    /// Returns `Ok(Some(decision))` to halt immediately on Token 0 (`Keep` or `Cancel`), or
    /// `Ok(None)` paired with the possibly-overridden `first_tok` to proceed into speculative
    /// `POLISH:` decoding when `logit(KEEP) - logit(POLISH) < keep_early_exit_margin`.
    fn calibrate_token0_early_exit(
        &self,
        first_logits: &LogitsHandle,
        first_tok: i32,
    ) -> (Option<VoiceRepairDecision>, i32) {
        if !self.supports_keep_early_exit() {
            return (None, first_tok);
        }
        let keep_id = self.tokenizer.encode_chatml("KEEP").first().copied();
        if keep_id != Some(first_tok) {
            return (None, first_tok);
        }
        let polish_id = self.tokenizer.encode_chatml("POLISH").first().copied();
        let cancel_id = self.tokenizer.encode_chatml("CANCEL").first().copied();
        if let (Some(kid), Some(pid), Some(cid)) = (keep_id, polish_id, cancel_id)
            && let Ok(vals) = first_logits.logits_at_ids(&[kid, pid, cid])
            && vals.len() == 3
        {
            let lk = vals[0];
            let lp = vals[1];
            let lc = vals[2];
            if lc >= lk - CANCEL_OVERRIDE_MARGIN && lc > lp + 3.0 {
                return (Some(VoiceRepairDecision::Cancel), first_tok);
            }
            if lk - lp < self.keep_early_exit_margin {
                return (None, pid);
            }
        }
        (Some(VoiceRepairDecision::Keep), first_tok)
    }

    /// Runs Stage 2B Unified Speculative Voice Polish with optional read-only `[HISTORY]` session
    /// context (placed first for append-only block-sliding GPU KV prefix caching) and 1-token
    /// `KEEP` early-exit when supported by the loaded `rewrite_lora` (`v13+`).
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if MLX Metal generation fails.
    pub fn run_voice_unified_polish_speculative_with_history(
        &self,
        draft: &str,
        ctx_terms: &[String],
        prev_commit: Option<&str>,
        history: Option<&str>,
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        let instruction = self.effective_voice_polish_instruction();
        let effective_history = self.supports_history_context().then_some(history).flatten();
        let payload = crate::prompt::format_voice_unified_polish_input_with_history(
            draft,
            ctx_terms,
            prev_commit,
            effective_history,
        );
        let prompt = build_qwen3_chatml_prompt(&payload, instruction, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((VoiceRepairDecision::Keep, 0, 0));
        }

        let start = Instant::now();
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);
        let first_logits = self.forward_tokens(&prompt_ids[lcp..], &mut caches)?;
        let first_tok_u32 = first_logits.argmax()?;
        let first_tok = i32::try_from(first_tok_u32)
            .map_err(|_| RewriteError::Mlx("argmax token id exceeded i32".into()))?;
        let ttft_ms = elapsed_ms_u64(start);

        let (early_decision, first_tok) =
            self.calibrate_token0_early_exit(&first_logits, first_tok);
        if let Some(dec) = early_decision {
            self.save_prefix_cache(&prompt_ids, caches);
            return Ok((dec, ttft_ms, ttft_ms));
        }

        let source_text = prev_commit
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map_or_else(|| draft.to_owned(), |p| format!("{draft}\n{p}"));
        let source_tokens = self.tokenizer.encode_chatml(&source_text);
        let max_tokens = 240usize;
        let generated = match self.decode_greedy_speculative(
            first_tok,
            &source_tokens,
            max_tokens,
            &mut caches,
        ) {
            Ok(g) => g,
            Err(e) => {
                self.save_prefix_cache(&prompt_ids, caches);
                return Err(e);
            }
        };
        self.save_prefix_cache(&prompt_ids, caches);
        let total_ms = elapsed_ms_u64(start);
        let raw_text = self.tokenizer.decode_tokens(&generated);
        let raw_trimmed = raw_text.trim();
        if raw_trimmed == "CANCEL" {
            return Ok((VoiceRepairDecision::Cancel, ttft_ms, total_ms));
        }
        if let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty())
            && let Some(rest) = raw_trimmed.strip_prefix("REPLACE:")
        {
            if let Some(valid) = validate_repaired_span(prev, rest)
                && valid != prev
            {
                return Ok((VoiceRepairDecision::ReplacePrev(valid), ttft_ms, total_ms));
            }
            return Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms));
        }
        let body_opt = raw_trimmed
            .strip_prefix("POLISH:")
            .or_else(|| raw_trimmed.strip_prefix("POLISH："));
        if let Some(rest) = body_opt
            && let Some(valid) = validate_repaired_span(draft, rest)
            && valid != draft.trim()
        {
            return Ok((VoiceRepairDecision::Edit(valid), ttft_ms, total_ms));
        }
        Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms))
    }

    /// Runs the DES-372 1-token prefill-gated voice self-repair pass on `draft` (and optional
    /// `prev_commit` for unified cross-sentence correction).
    ///
    /// - Emits `KEEP` on token 0 for normal dictation and halts decoding immediately
    ///   ([`VoiceRepairDecision::Keep`]), preserving `BidirEditTagger v3`'s exact verified output.
    /// - Emits `EDIT:<repaired>` seamlessly from the same prefilled KV cache for intra-utterance
    ///   self-corrections ([`VoiceRepairDecision::Edit`]).
    /// - Emits `REPLACE:<repaired_prev>` when `prev_commit` is provided and `draft` corrects it
    ///   ([`VoiceRepairDecision::ReplacePrev`]).
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if MLX Metal generation fails.
    #[allow(clippy::too_many_lines)]
    pub fn run_voice_self_repair_gate(
        &self,
        draft: &str,
        prev_commit: Option<&str>,
        _rag_hits: &[String],
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        // Keep the system prompt byte-identical to `VOICE_SELF_REPAIR_INSTRUCTION` so:
        // 1. `Rewrite-LoRA` stays strictly in-distribution (flight-recorder #760 proved appending
        //    untrained `Preferred domain spellings:` lines corrupted English time repair), and
        // 2. The system-prompt KV prefix cache stays 100% warm across consecutive utterances.
        // Entity spelling grounding runs deterministically in `PhoneticMemoryIndex` /
        // `PackDictRag`.
        let instruction = crate::prompt::VOICE_SELF_REPAIR_INSTRUCTION;
        let payload = crate::prompt::format_voice_self_repair_input(draft, prev_commit);
        let prompt = build_qwen3_chatml_prompt(&payload, instruction, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((VoiceRepairDecision::Keep, 0, 0));
        }

        let keep_ids = self.tokenizer.encode_chatml("KEEP");
        let edit_ids = self.tokenizer.encode_chatml("EDIT");
        let replace_ids = self.tokenizer.encode_chatml("REPLACE");
        let cancel_ids = self.tokenizer.encode_chatml("CANCEL");
        let distinct_first_toks = !keep_ids.is_empty()
            && !edit_ids.is_empty()
            && !replace_ids.is_empty()
            && !cancel_ids.is_empty()
            && keep_ids[0] != edit_ids[0]
            && keep_ids[0] != replace_ids[0]
            && keep_ids[0] != cancel_ids[0]
            && edit_ids[0] != replace_ids[0]
            && edit_ids[0] != cancel_ids[0]
            && replace_ids[0] != cancel_ids[0];
        if !distinct_first_toks {
            return self.run_voice_self_repair_gate_stream_fallback(draft, prev_commit, &prompt);
        }
        let tok_keep = keep_ids[0];
        let tok_edit = edit_ids[0];
        let tok_replace = replace_ids[0];
        let tok_cancel = cancel_ids[0];

        // Constrained 4-class token-0 argmax over `{KEEP, EDIT, REPLACE, CANCEL}` (0.0 = exact
        // unbiased Bayes argmax; eliminates stray Q4 whitespace/punctuation token-0 flips).
        let edit_margin_bias: f32 = std::env::var("CHIME_REPAIR_GATE_LOGIT_BIAS")
            .ok()
            .and_then(|s| s.parse::<f32>().ok())
            .unwrap_or(0.0);

        let start = Instant::now();
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);
        let first_logits = self.forward_tokens(&prompt_ids[lcp..], &mut caches)?;
        let vals = first_logits.logits_at_ids(&[tok_keep, tok_edit, tok_replace, tok_cancel])?;
        let ttft_ms = elapsed_ms_u64(start);
        let lg_keep = vals[0];
        let lg_edit = vals[1];
        let lg_replace = vals[2];
        let lg_cancel = vals[3];

        let has_prev = prev_commit.is_some_and(|p| !p.trim().is_empty());
        let best_non_cancel = if has_prev {
            lg_keep.max(lg_edit).max(lg_replace)
        } else {
            lg_keep.max(lg_edit)
        };
        if lg_cancel > best_non_cancel {
            self.save_prefix_cache(&prompt_ids, caches);
            let total_ms = elapsed_ms_u64(start);
            return Ok((VoiceRepairDecision::Cancel, ttft_ms, total_ms));
        }
        let chosen_prefix = if has_prev && lg_replace >= lg_keep && lg_replace >= lg_edit {
            Some((tok_replace, true))
        } else if lg_edit - lg_keep >= edit_margin_bias {
            Some((tok_edit, false))
        } else {
            None
        };

        let Some((first_tok, is_replace)) = chosen_prefix else {
            self.save_prefix_cache(&prompt_ids, caches);
            let total_ms = elapsed_ms_u64(start);
            return Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms));
        };

        // Continue decoding seamlessly from the exact same prefilled KV cache starting at
        // `first_tok`, using bit-exact Prompt-Lookup Speculative Verification seeded by the
        // tokenized source (`prev_commit` for `REPLACE:`, `draft` for `EDIT:`) so 85-95% unchanged
        // spans verify 8 tokens per Metal forward pass (~3x-5x faster than token-by-token decode).
        let source_text = if is_replace {
            prev_commit.unwrap_or(draft)
        } else {
            draft
        };
        let source_tokens = self.tokenizer.encode_chatml(source_text);
        let max_tokens = 220usize;
        let generated = match self.decode_greedy_speculative(
            first_tok,
            &source_tokens,
            max_tokens,
            &mut caches,
        ) {
            Ok(g) => g,
            Err(e) => {
                self.save_prefix_cache(&prompt_ids, caches);
                return Err(e);
            }
        };
        self.save_prefix_cache(&prompt_ids, caches);
        let total_ms = elapsed_ms_u64(start);
        let raw_text = self.tokenizer.decode_tokens(&generated);
        let raw_trimmed = raw_text.trim();
        if is_replace
            && let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty())
            && let Some(rest) = raw_trimmed.strip_prefix("REPLACE:")
        {
            if let Some(valid) = validate_repaired_span(prev, rest)
                && valid != prev
            {
                return Ok((VoiceRepairDecision::ReplacePrev(valid), ttft_ms, total_ms));
            }
            return Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms));
        }
        if let Some(rest) = raw_trimmed.strip_prefix("EDIT:")
            && let Some(valid) = validate_repaired_span(draft, rest)
            && valid != draft.trim()
        {
            return Ok((VoiceRepairDecision::Edit(valid), ttft_ms, total_ms));
        }
        Ok((VoiceRepairDecision::Keep, ttft_ms, total_ms))
    }

    /// Runs the 1-token Selection Intent Gate (`COMMAND` vs `INSERT`) using the shared
    /// system-prompt KV prefix cache (`~25-35 ms` on Apple Silicon Metal 4-bit).
    ///
    /// # Errors
    /// Returns [`RewriteError`] if MLX Metal forward execution fails.
    pub fn run_selection_intent_gate(
        &self,
        selected_text: &str,
        spoken_utterance: &str,
    ) -> Result<(crate::intent::SelectionIntent, u64), RewriteError> {
        let trimmed_utt = spoken_utterance.trim();
        if selected_text.trim().is_empty() || trimmed_utt.is_empty() {
            return Ok((crate::intent::SelectionIntent::DirectReplace, 0));
        }
        let payload = crate::prompt::format_selection_intent_input(selected_text, trimmed_utt);
        let prompt =
            build_qwen3_chatml_prompt(&payload, crate::prompt::SELECTION_INTENT_INSTRUCTION, &[]);
        let prompt_ids = self.tokenizer.encode_chatml(&prompt);
        if prompt_ids.is_empty() {
            return Ok((crate::intent::SelectionIntent::DirectReplace, 0));
        }

        let cmd_ids = self.tokenizer.encode_chatml("COMMAND");
        let ins_ids = self.tokenizer.encode_chatml("INSERT");
        if cmd_ids.is_empty() || ins_ids.is_empty() || cmd_ids[0] == ins_ids[0] {
            return Ok((
                crate::intent::classify_selection_intent(selected_text, trimmed_utt, false),
                0,
            ));
        }
        let tok_cmd = cmd_ids[0];
        let tok_ins = ins_ids[0];

        let start = Instant::now();
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);
        let first_logits = self.forward_tokens(&prompt_ids[lcp..], &mut caches)?;
        let vals = first_logits.logits_at_ids(&[tok_cmd, tok_ins])?;
        self.save_prefix_cache(&prompt_ids, caches);
        let latency_ms = elapsed_ms_u64(start);

        let lg_cmd = vals[0];
        let lg_ins = vals[1];

        let decision = if lg_cmd > lg_ins {
            crate::intent::SelectionIntent::Rewrite {
                normalized_instruction: trimmed_utt.to_string(),
            }
        } else {
            crate::intent::SelectionIntent::DirectReplace
        };
        Ok((decision, latency_ms))
    }

    fn run_voice_self_repair_gate_stream_fallback(
        &self,
        draft: &str,
        prev_commit: Option<&str>,
        prompt: &str,
    ) -> Result<(VoiceRepairDecision, u64, u64), RewriteError> {
        let mut sampling = SamplingConfig::greedy();
        sampling.max_tokens = Some(220);
        let mut acc = String::with_capacity(64);
        let t0 = Instant::now();
        let res = match self.generate_prompt_stream(prompt, draft, &sampling, |delta| {
            acc.push_str(delta);
            !acc.trim_start().starts_with("KEEP")
        }) {
            Ok(r) => r,
            Err(RewriteError::Cancelled) if acc.trim_start().starts_with("KEEP") => {
                let elapsed_ms = u64::try_from(t0.elapsed().as_millis()).unwrap_or(u64::MAX);
                return Ok((VoiceRepairDecision::Keep, elapsed_ms, elapsed_ms));
            }
            Err(e) => return Err(e),
        };
        let raw_trimmed = res.raw_text.trim();
        if let Some(prev) = prev_commit.map(str::trim).filter(|p| !p.is_empty())
            && let Some(rest) = raw_trimmed.strip_prefix("REPLACE:")
            && let Some(valid) = validate_repaired_span(prev, rest)
            && valid != prev
        {
            return Ok((
                VoiceRepairDecision::ReplacePrev(valid),
                res.ttft_ms,
                res.total_ms,
            ));
        }
        if let Some(rest) = raw_trimmed.strip_prefix("EDIT:")
            && let Some(valid) = validate_repaired_span(draft, rest)
            && valid != draft.trim()
        {
            return Ok((VoiceRepairDecision::Edit(valid), res.ttft_ms, res.total_ms));
        }
        Ok((VoiceRepairDecision::Keep, res.ttft_ms, res.total_ms))
    }

    fn checkout_prefix_cache(&self, prompt_ids: &[i32]) -> (usize, RewriteKvState) {
        match &self.backend {
            RewriteBackend::NativeMetal(metal) => {
                let ids_u32 = i32_slice_to_u32(prompt_ids);
                let lcp = metal
                    .borrow()
                    .checkout_prefix_lcp(&ids_u32, MIN_REUSABLE_PREFIX_TOKENS);
                (lcp, RewriteKvState::NativeMetal { pos: lcp })
            }
            RewriteBackend::Mlx(mlx) => {
                let prev_cached = mlx.prefix_cache.borrow_mut().take();
                match prev_cached {
                    Some(mut prev) if prev.caches.len() == self.config.num_hidden_layers => {
                        let common = prev
                            .tokens
                            .iter()
                            .zip(prompt_ids.iter())
                            .take_while(|(a, b)| a == b)
                            .count()
                            .min(prompt_ids.len().saturating_sub(1));
                        if common >= MIN_REUSABLE_PREFIX_TOKENS
                            && let Ok(common_i32) = i32::try_from(common)
                        {
                            for c in &mut prev.caches {
                                c.truncate(common_i32);
                            }
                            return (common, RewriteKvState::Mlx(prev.caches));
                        }
                    }
                    _ => {}
                }
                (
                    0,
                    RewriteKvState::Mlx(
                        (0..self.config.num_hidden_layers)
                            .map(|_| ChunkedKvCache::new())
                            .collect(),
                    ),
                )
            }
        }
    }

    fn save_prefix_cache(&self, prompt_ids: &[i32], state: RewriteKvState) {
        match (&self.backend, state) {
            (RewriteBackend::NativeMetal(metal), RewriteKvState::NativeMetal { .. }) => {
                let ids_u32 = i32_slice_to_u32(prompt_ids);
                metal
                    .borrow_mut()
                    .save_prefix(&ids_u32, MAX_CACHED_PREFIX_TOKENS);
            }
            (RewriteBackend::Mlx(mlx), RewriteKvState::Mlx(mut caches)) => {
                let prompt_keep_len = prompt_ids.len().min(MAX_CACHED_PREFIX_TOKENS);
                if let Ok(keep_i32) = i32::try_from(prompt_keep_len) {
                    for c in &mut caches {
                        c.truncate(keep_i32);
                    }
                    *mlx.prefix_cache.borrow_mut() = Some(PromptPrefixCache {
                        tokens: prompt_ids[..prompt_keep_len].to_vec(),
                        caches,
                    });
                }
            }
            _ => {}
        }
    }

    /// Returns a reference to the loaded tokenizer.
    #[must_use]
    pub const fn tokenizer(&self) -> &RewriteTokenizer {
        &self.tokenizer
    }

    /// Runs streaming Qwen3 Instruct rewriting for `(selected_text, instruction,
    /// follow_up_history)`.
    ///
    /// Invokes `on_delta(text_chunk)` as valid UTF-8 deltas become available. Returning `false`
    /// from `on_delta` cancels generation immediately and returns [`RewriteError::Cancelled`].
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError::Cancelled`] if cancelled by `on_delta`, or [`RewriteError::Mlx`] on
    /// Metal execution failures.
    pub fn generate_stream<F>(
        &self,
        selected_text: &str,
        instruction: &str,
        follow_up_history: &[FollowUpTurn],
        sampling: &SamplingConfig,
        on_delta: F,
    ) -> Result<RewriteGenerationResult, RewriteError>
    where
        F: FnMut(&str) -> bool,
    {
        let prompt = build_qwen3_chatml_prompt(selected_text, instruction, follow_up_history);
        self.generate_prompt_stream(&prompt, selected_text, sampling, on_delta)
    }

    /// Runs streaming generation over a pre-built `ChatML` prompt string.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError::Cancelled`] if `on_delta` returns `false`, or [`RewriteError::Mlx`]
    /// if Metal inference fails.
    #[allow(clippy::too_many_lines)]
    pub fn generate_prompt_stream<F>(
        &self,
        prompt: &str,
        original_text: &str,
        sampling: &SamplingConfig,
        mut on_delta: F,
    ) -> Result<RewriteGenerationResult, RewriteError>
    where
        F: FnMut(&str) -> bool,
    {
        let start = Instant::now();
        let prompt_ids = self.tokenizer.encode_chatml(prompt);
        if prompt_ids.is_empty() {
            return Err(RewriteError::Parse("encoded prompt is empty".into()));
        }

        let max_tokens = sampling
            .max_tokens
            .unwrap_or_else(|| compute_max_tokens(prompt_ids.len()));

        // Reuse the longest matching prompt KV prefix (e.g. `~115` tokens of system prompt +
        // `VOICE_SELF_REPAIR_INSTRUCTION`) so only the ~20-token utterance suffix is prefilled.
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);

        // Prefill only the non-cached suffix in one causal Metal forward pass.
        let is_greedy = sampling.temperature <= 1e-5;
        let mut pending_greedy_tok: Option<u32> = None;
        let mut logits: Option<LogitsHandle> = if is_greedy && self.is_native_metal() {
            let first_logits = self.forward_tokens(&prompt_ids[lcp..], &mut caches)?;
            pending_greedy_tok = Some(first_logits.argmax()?);
            None
        } else {
            Some(self.forward_tokens(&prompt_ids[lcp..], &mut caches)?)
        };

        let mut rng_state = if sampling.seed == 0 {
            0x9e37_79b9_7f4a_7c15
        } else {
            sampling.seed
        };

        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(256));
        let mut decoded_bytes: Vec<u8> = Vec::with_capacity(max_tokens.min(256) * 3);
        let mut emitted_valid_utf8_len = 0usize;
        let mut ttft_ms: Option<u64> = None;
        let mut stopped_by_repetition_guard = false;

        for step in 0..max_tokens {
            let next_tok = if let Some(tok) = pending_greedy_tok.take() {
                tok
            } else if let Some(ref lg) = logits {
                match lg.sample(sampling, &mut rng_state) {
                    Ok(t) => t,
                    Err(e) => {
                        self.save_prefix_cache(&prompt_ids, caches);
                        return Err(e);
                    }
                }
            } else {
                break;
            };
            if self.tokenizer.is_eos(next_tok) {
                break;
            }

            if ttft_ms.is_none() {
                ttft_ms = Some(elapsed_ms_u64(start));
            }
            generated.push(next_tok);

            if has_repetition_loop(&generated) {
                stopped_by_repetition_guard = true;
                // Trim the trailing repeated 4-gram pair so the loop artifact doesn't stay.
                let trimmed_len = generated.len().saturating_sub(8);
                generated.truncate(trimmed_len);
                break;
            }

            self.tokenizer
                .append_token_bytes(next_tok, &mut decoded_bytes);
            let valid_len = utf8_valid_prefix_len(&decoded_bytes);
            if valid_len > emitted_valid_utf8_len {
                if let Ok(chunk) =
                    std::str::from_utf8(&decoded_bytes[emitted_valid_utf8_len..valid_len])
                {
                    emitted_valid_utf8_len = valid_len;
                    if !on_delta(chunk) {
                        self.save_prefix_cache(&prompt_ids, caches);
                        return Err(RewriteError::Cancelled);
                    }
                }
            } else if !on_delta("") {
                // Allow caller cancellation check even on partial multi-byte UTF-8 tokens.
                self.save_prefix_cache(&prompt_ids, caches);
                return Err(RewriteError::Cancelled);
            }

            if step + 1 < max_tokens {
                let next_i32 = i32::try_from(next_tok).unwrap_or(0);
                if is_greedy && self.is_native_metal() {
                    match self.forward_tokens_argmax_seq(&[next_i32], &mut caches) {
                        Ok(ids) => {
                            pending_greedy_tok = ids.first().and_then(|&id| u32::try_from(id).ok());
                        }
                        Err(e) => {
                            self.save_prefix_cache(&prompt_ids, caches);
                            return Err(e);
                        }
                    }
                } else {
                    logits = match self.forward_tokens(&[next_i32], &mut caches) {
                        Ok(l) => Some(l),
                        Err(e) => {
                            self.save_prefix_cache(&prompt_ids, caches);
                            return Err(e);
                        }
                    };
                }
            }
        }

        self.save_prefix_cache(&prompt_ids, caches);

        let raw_text = self.tokenizer.decode_tokens(&generated);
        let final_text = strip_conversational_wrapper(original_text, &raw_text);
        let total_ms = elapsed_ms_u64(start);

        Ok(RewriteGenerationResult {
            raw_text,
            final_text,
            tokens_generated: generated.len(),
            ttft_ms: ttft_ms.unwrap_or(total_ms),
            total_ms,
            stopped_by_repetition_guard,
        })
    }

    /// Runs bit-exact greedy speculative decoding from `first_tok` using `source_tokens` (e.g.
    /// the Pass-1 ASR draft) as a zero-overhead prompt-lookup drafter (`k = 8` tokens per batched
    /// Metal forward pass). Guarantees bit-identical greedy output to standard autoregressive
    /// decoding while cutting full-sentence `Qwen3-1.7B` voice polish latency by 3x-5x.
    fn decode_greedy_speculative(
        &self,
        first_tok: i32,
        source_tokens: &[i32],
        max_tokens: usize,
        caches: &mut RewriteKvState,
    ) -> Result<Vec<u32>, RewriteError> {
        const SPEC_K: usize = 8;
        let mut generated: Vec<u32> = Vec::with_capacity(max_tokens.min(128));
        if let Ok(tok_u32) = u32::try_from(first_tok) {
            generated.push(tok_u32);
        }
        let mut current_tok = first_tok;
        let mut cursor = 0usize;

        while generated.len() < max_tokens {
            let remaining = max_tokens - generated.len();
            let draft_slice = lookup_rewrite_draft_slice(
                source_tokens,
                &generated,
                &mut cursor,
                SPEC_K.min(remaining.saturating_sub(1)),
            );
            let base_offset = caches.offset();

            let mut batch: Vec<i32> = Vec::with_capacity(1 + draft_slice.len());
            batch.push(current_tok);
            batch.extend_from_slice(draft_slice);

            let preds = self.forward_tokens_argmax_seq(&batch, caches)?;
            if preds.len() != batch.len() {
                return Err(RewriteError::Mlx(
                    "speculative argmax length mismatch".into(),
                ));
            }

            let mut accepted = 0usize;
            let mut next_current: Option<i32> = None;
            let mut hit_eos_or_loop = false;

            for (j, &draft_tok) in draft_slice.iter().enumerate() {
                let pred = preds[j];
                let Ok(pred_u32) = u32::try_from(pred) else {
                    hit_eos_or_loop = true;
                    break;
                };
                if self.tokenizer.is_eos(pred_u32) {
                    hit_eos_or_loop = true;
                    break;
                }
                generated.push(pred_u32);
                if has_repetition_loop(&generated) {
                    let trimmed_len = generated.len().saturating_sub(8);
                    generated.truncate(trimmed_len);
                    hit_eos_or_loop = true;
                    break;
                }
                if generated.len() >= max_tokens {
                    hit_eos_or_loop = true;
                    break;
                }
                if pred == draft_tok {
                    accepted += 1;
                } else {
                    // Mismatch at `j`: keep KV up through `[current_tok, d_0..d_{j-1}]`.
                    let keep_len = base_offset + 1 + j;
                    caches.truncate(keep_len);
                    next_current = Some(pred);
                    break;
                }
            }

            if hit_eos_or_loop {
                break;
            }

            if let Some(nc) = next_current {
                cursor = cursor.saturating_add(accepted);
                current_tok = nc;
                continue;
            }

            // All `draft_slice.len()` draft tokens verified! Accept bonus token `preds[last]`.
            cursor = cursor.saturating_add(accepted);
            let bonus = preds[draft_slice.len()];
            let Ok(bonus_u32) = u32::try_from(bonus) else {
                break;
            };
            if self.tokenizer.is_eos(bonus_u32) {
                break;
            }
            generated.push(bonus_u32);
            if has_repetition_loop(&generated) {
                let trimmed_len = generated.len().saturating_sub(8);
                generated.truncate(trimmed_len);
                break;
            }
            current_tok = bonus;
        }

        Ok(generated)
    }

    /// Runs a full prompt-lookup speculative greedy rewrite on `(prompt, source_text)` for
    /// unified voice polishing and offline latency/bit-exactness benchmarking.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if MLX Metal inference fails.
    pub fn generate_prompt_speculative_greedy(
        &self,
        prompt: &str,
        source_text: &str,
        max_tokens: usize,
    ) -> Result<RewriteGenerationResult, RewriteError> {
        let start = Instant::now();
        let prompt_ids = self.tokenizer.encode_chatml(prompt);
        if prompt_ids.is_empty() {
            return Err(RewriteError::Parse("encoded prompt is empty".into()));
        }
        let source_tokens = self.tokenizer.encode_chatml(source_text);
        let (lcp, mut caches) = self.checkout_prefix_cache(&prompt_ids);
        let first_logits = self.forward_tokens(&prompt_ids[lcp..], &mut caches)?;
        let first_tok_u32 = first_logits.argmax()?;
        let first_tok = i32::try_from(first_tok_u32).unwrap_or(0);
        let ttft_ms = elapsed_ms_u64(start);

        let Ok(first_u32) = u32::try_from(first_tok) else {
            self.save_prefix_cache(&prompt_ids, caches);
            return Ok(RewriteGenerationResult {
                raw_text: String::new(),
                final_text: String::new(),
                tokens_generated: 0,
                ttft_ms,
                total_ms: elapsed_ms_u64(start),
                stopped_by_repetition_guard: false,
            });
        };
        if self.tokenizer.is_eos(first_u32) {
            self.save_prefix_cache(&prompt_ids, caches);
            return Ok(RewriteGenerationResult {
                raw_text: String::new(),
                final_text: String::new(),
                tokens_generated: 0,
                ttft_ms,
                total_ms: elapsed_ms_u64(start),
                stopped_by_repetition_guard: false,
            });
        }

        let generated = self.decode_greedy_speculative(
            first_tok,
            &source_tokens,
            max_tokens.max(1),
            &mut caches,
        )?;
        self.save_prefix_cache(&prompt_ids, caches);
        let raw_text = self.tokenizer.decode_tokens(&generated);
        let final_text = strip_conversational_wrapper(source_text, &raw_text);
        let total_ms = elapsed_ms_u64(start);
        Ok(RewriteGenerationResult {
            raw_text,
            final_text,
            tokens_generated: generated.len(),
            ttft_ms,
            total_ms,
            stopped_by_repetition_guard: false,
        })
    }

    fn forward_hidden_mlx(
        &self,
        mlx: &MlxRewriteInner,
        tokens: &[i32],
        caches: &mut [ChunkedKvCache],
    ) -> Result<(Array, i32), RewriteError> {
        let step_len = mlx_dim("step_len", tokens.len())?;
        let d_model = mlx_dim("hidden_size", self.config.hidden_size)?;
        let n_heads = mlx_dim("num_attention_heads", self.config.num_attention_heads)?;
        let n_kv = mlx_dim("num_key_value_heads", self.config.num_key_value_heads)?;
        let head_dim = mlx_dim("head_dim", self.config.effective_head_dim())?;
        let inter_dim = mlx_dim("intermediate_size", self.config.intermediate_size)?;

        let attn_cfg = Qwen3AttnConfig {
            n_heads,
            n_kv_heads: n_kv,
            head_dim,
            inter_size: inter_dim,
            eps: self.config.rms_norm_eps,
            rope_theta: self.config.rope_theta,
        };

        let mut hidden = mlx
            .embed_tokens
            .lookup_batch(tokens, 1, step_len, d_model)?;

        for (layer, cache) in mlx.layers.iter().zip(caches.iter_mut()) {
            let offset = cache.offset();
            hidden = layer.forward_causal_cached(&hidden, &attn_cfg, offset, cache)?;
        }

        Ok((hidden, step_len))
    }

    fn forward_tokens(
        &self,
        tokens: &[i32],
        state: &mut RewriteKvState,
    ) -> Result<LogitsHandle, RewriteError> {
        match (&self.backend, state) {
            (RewriteBackend::NativeMetal(metal), RewriteKvState::NativeMetal { pos }) => {
                let ids_u32 = i32_slice_to_u32(tokens);
                let logits = metal
                    .borrow_mut()
                    .forward_last_logits(&ids_u32, *pos)
                    .map_err(|e| {
                        RewriteError::Mlx(format!("native metal forward_last_logits failed: {e}"))
                    })?;
                *pos += tokens.len();
                Ok(LogitsHandle::HostF32(logits))
            }
            (RewriteBackend::Mlx(mlx), RewriteKvState::Mlx(caches)) => {
                let vocab_size = mlx_dim("vocab_size", self.config.vocab_size)?;
                let (hidden, step_len) = self.forward_hidden_mlx(mlx, tokens, caches)?;
                let last_h = hidden
                    .try_index((.., (step_len - 1)..step_len, ..))
                    .map_err(mlx_err)?;
                let out_norm = rms_norm(&last_h, Some(&mlx.final_norm), self.config.rms_norm_eps)
                    .map_err(mlx_err)?;
                let logits = mlx
                    .lm_head
                    .forward(&out_norm)?
                    .reshape(&[vocab_size])
                    .map_err(mlx_err)?;
                Ok(LogitsHandle::Mlx(logits))
            }
            _ => Err(RewriteError::Mlx("mismatched rewrite backend state".into())),
        }
    }

    /// Evaluates `tokens` in one causal Metal forward pass and returns the greedy `argmax` next
    /// token ID for every position (`step_len * 4` bytes GPU->CPU transfer).
    fn forward_tokens_argmax_seq(
        &self,
        tokens: &[i32],
        state: &mut RewriteKvState,
    ) -> Result<Vec<i32>, RewriteError> {
        match (&self.backend, state) {
            (RewriteBackend::NativeMetal(metal), RewriteKvState::NativeMetal { pos }) => {
                let ids_u32 = i32_slice_to_u32(tokens);
                let ids = metal
                    .borrow_mut()
                    .forward_argmax_seq(&ids_u32, *pos)
                    .map_err(|e| {
                        RewriteError::Mlx(format!("native metal forward_argmax_seq failed: {e}"))
                    })?;
                *pos += tokens.len();
                Ok(ids
                    .into_iter()
                    .map(|t| i32::try_from(t).unwrap_or(0))
                    .collect())
            }
            (RewriteBackend::Mlx(mlx), RewriteKvState::Mlx(caches)) => {
                let (hidden, step_len) = self.forward_hidden_mlx(mlx, tokens, caches)?;
                let out_norm = rms_norm(&hidden, Some(&mlx.final_norm), self.config.rms_norm_eps)
                    .map_err(mlx_err)?;
                let logits = mlx.lm_head.forward(&out_norm)?;
                let ids = argmax_axis(&logits, -1, None)
                    .map_err(mlx_err)?
                    .reshape(&[step_len])
                    .map_err(mlx_err)?;
                eval([&ids]).map_err(mlx_err)?;
                Ok(ids
                    .as_slice::<u32>()
                    .iter()
                    .map(|&t| i32::try_from(t).unwrap_or(0))
                    .collect())
            }
            _ => Err(RewriteError::Mlx("mismatched rewrite backend state".into())),
        }
    }
}

/// Prompt-lookup drafter for voice polishing & self-repair: finds the best matching anchor for
/// the tail of `generated` inside `source_tokens` near `*cursor` (preferring 2-gram match, then
/// 1-gram match, then cursor fallback when `generated` ends on a prefix like `EDIT:`) and returns
/// up to `max_k` upcoming source tokens to verify in one batched forward pass.
fn lookup_rewrite_draft_slice<'a>(
    source_tokens: &'a [i32],
    generated: &[u32],
    cursor: &mut usize,
    max_k: usize,
) -> &'a [i32] {
    if source_tokens.is_empty() || max_k == 0 {
        return &[];
    }
    let last_i32 = generated.last().and_then(|&t| i32::try_from(t).ok());
    let prev_i32 = (generated.len() >= 2)
        .then(|| generated[generated.len() - 2])
        .and_then(|t| i32::try_from(t).ok());

    let search_lo = cursor.saturating_sub(4);
    let search_hi = (*cursor + 20).min(source_tokens.len());

    // 1. Prefer exact 2-gram anchor near cursor (`[prev, last]` -> propose `source[i+2..]`).
    if let (Some(p), Some(l)) = (prev_i32, last_i32) {
        for i in search_lo..search_hi.saturating_sub(1) {
            if source_tokens[i] == p && source_tokens[i + 1] == l {
                let start = i + 2;
                *cursor = start;
                let end = (start + max_k).min(source_tokens.len());
                return &source_tokens[start..end];
            }
        }
    }
    // 2. Fallback to 1-gram anchor near cursor (`[last]` -> propose `source[i+1..]`).
    if let Some(l) = last_i32 {
        for (idx, &tok) in source_tokens[search_lo..search_hi].iter().enumerate() {
            if tok == l {
                let start = search_lo + idx + 1;
                *cursor = start;
                let end = (start + max_k).min(source_tokens.len());
                return &source_tokens[start..end];
            }
        }
    }
    // 3. Initial prefix transition (e.g. immediately after `EDIT:` or `REPLACE:`): speculate from
    //    the start of `source_tokens` if cursor is still at 0.
    if *cursor == 0 && generated.len() <= 3 {
        let end = max_k.min(source_tokens.len());
        return &source_tokens[..end];
    }
    &[]
}

fn load_safetensors_dir(model_dir: &Path) -> Result<HashMap<String, Array>, RewriteError> {
    let single = model_dir.join("model.safetensors");
    if single.is_file() {
        return Array::load_safetensors(&single).map_err(|e| {
            RewriteError::InvalidPack(format!(
                "MLX load_safetensors {} failed: {e}",
                single.display()
            ))
        });
    }

    let idx_path = model_dir.join("model.safetensors.index.json");
    if !idx_path.is_file() {
        return Err(RewriteError::InvalidPack(format!(
            "missing model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }

    let idx_bytes = fs::read(&idx_path)?;
    let idx_val: serde_json::Value = serde_json::from_slice(&idx_bytes)?;
    let Some(wmap) = idx_val
        .get("weight_map")
        .and_then(serde_json::Value::as_object)
    else {
        return Err(RewriteError::InvalidPack(format!(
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
    if shards.is_empty() {
        return Err(RewriteError::InvalidPack(format!(
            "weight_map is empty in {}",
            idx_path.display()
        )));
    }

    let mut raw = HashMap::new();
    for shard in shards {
        let shard_path = model_dir.join(&shard);
        let loaded = Array::load_safetensors(&shard_path).map_err(|e| {
            RewriteError::InvalidPack(format!(
                "MLX load_safetensors {} failed: {e}",
                shard_path.display()
            ))
        })?;
        raw.extend(loaded);
    }
    Ok(raw)
}

fn sample_from_f32_slice(
    vals: &[f32],
    sampling: &SamplingConfig,
    rng_state: &mut u64,
) -> Result<u32, RewriteError> {
    if vals.is_empty() {
        return Err(RewriteError::Mlx("empty logits slice".into()));
    }

    let inv_t = 1.0_f32 / sampling.temperature.max(1e-4);
    let mut max_scaled = f32::NEG_INFINITY;
    for &v in vals {
        let s = v * inv_t;
        if s.is_finite() && s > max_scaled {
            max_scaled = s;
        }
    }
    if !max_scaled.is_finite() {
        return Ok(0);
    }

    // Collect candidates with non-negligible probability mass for fast nucleus top-p filtering.
    let mut probs: Vec<(u32, f32)> = Vec::with_capacity(256);
    let mut sum_exp = 0.0_f64;
    for (idx, &v) in vals.iter().enumerate() {
        let shifted = v * inv_t - max_scaled;
        if shifted > -20.0
            && let Ok(id) = u32::try_from(idx)
        {
            let e = shifted.exp();
            sum_exp += f64::from(e);
            probs.push((id, e));
        }
    }
    if probs.is_empty() || sum_exp <= 0.0 {
        return Ok(0);
    }

    probs.sort_by(|a, b| b.1.total_cmp(&a.1));
    let top_p = f64::from(sampling.top_p.clamp(0.01, 1.0));
    let mut kept_sum = 0.0_f64;
    let mut keep_count = 0usize;
    for &(_, weight) in &probs {
        kept_sum += f64::from(weight);
        keep_count += 1;
        if kept_sum / sum_exp >= top_p {
            break;
        }
    }
    probs.truncate(keep_count.max(1));

    let u = next_uniform_f64(rng_state) * kept_sum;
    let mut acc = 0.0_f64;
    for &(id, weight) in &probs {
        acc += f64::from(weight);
        if acc >= u {
            return Ok(id);
        }
    }
    Ok(probs.first().map_or(0, |&(id, _)| id))
}

fn next_uniform_f64(state: &mut u64) -> f64 {
    let mut x = *state;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *state = x;
    let mixed = x.wrapping_mul(0x2545_f491_4f6c_dd1d);
    // Use top 53 bits for exact uniform [0, 1) f64 without precision warnings.
    #[allow(clippy::cast_precision_loss)]
    let denom = (1u64 << 53) as f64;
    #[allow(clippy::cast_precision_loss)]
    let numer = (mixed >> 11) as f64;
    numer / denom
}

fn utf8_valid_prefix_len(bytes: &[u8]) -> usize {
    match std::str::from_utf8(bytes) {
        Ok(_) => bytes.len(),
        Err(e) => {
            if e.error_len().is_none() {
                // Incomplete multi-byte UTF-8 sequence at the tail: hold until next token arrives.
                e.valid_up_to()
            } else {
                // Invalid byte sequence (rare): advance past valid prefix.
                e.valid_up_to()
            }
        }
    }
}

fn elapsed_ms_u64(start: Instant) -> u64 {
    u64::try_from(start.elapsed().as_millis()).unwrap_or(u64::MAX)
}

fn mlx_err(err: impl std::fmt::Display) -> RewriteError {
    RewriteError::Mlx(err.to_string())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use chime_mlx::build_gpt2_byte_encoder;
    use safetensors::{Dtype, tensor::TensorView};
    use tempfile::tempdir;

    use super::*;

    fn insert_f32(
        map: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
        key: &str,
        shape: Vec<usize>,
        values: &[f32],
    ) {
        let mut bytes = Vec::with_capacity(values.len() * 4);
        for &v in values {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        map.insert(key.to_owned(), (shape, bytes));
    }

    fn write_tiny_tokenizer_files(dir: &Path, use_tokenizer_json: bool) -> (u32, u32) {
        let enc = build_gpt2_byte_encoder();
        let mut vocab: HashMap<String, u32> = HashMap::new();
        for (i, &ch) in enc.iter().enumerate() {
            vocab.insert(ch.to_string(), u32::try_from(i).unwrap_or(0));
        }
        let im_start_id = 256u32;
        let im_end_id = 257u32;
        let endoftext_id = 258u32;
        let think_start_id = 259u32;
        let think_end_id = 260u32;
        vocab.insert("<|im_start|>".into(), im_start_id);
        vocab.insert("<|im_end|>".into(), im_end_id);
        vocab.insert("<|endoftext|>".into(), endoftext_id);
        vocab.insert("<think>".into(), think_start_id);
        vocab.insert("</think>".into(), think_end_id);

        if use_tokenizer_json {
            let tok_json = serde_json::json!({
                "model": {
                    "type": "BPE",
                    "vocab": vocab,
                    "merges": []
                },
                "added_tokens": [
                    { "id": im_start_id, "content": "<|im_start|>", "special": true },
                    { "id": im_end_id, "content": "<|im_end|>", "special": true },
                    { "id": endoftext_id, "content": "<|endoftext|>", "special": true },
                    { "id": think_start_id, "content": "<think>", "special": true },
                    { "id": think_end_id, "content": "</think>", "special": true }
                ]
            });
            assert!(
                fs::write(
                    dir.join("tokenizer.json"),
                    serde_json::to_string(&tok_json).unwrap_or_default()
                )
                .is_ok()
            );
        } else {
            assert!(
                fs::write(
                    dir.join("vocab.json"),
                    serde_json::to_string(&vocab).unwrap_or_default()
                )
                .is_ok()
            );
            assert!(fs::write(dir.join("merges.txt"), "#version: 0.2\n").is_ok());
        }
        (im_end_id, endoftext_id)
    }

    fn insert_tiny_layer_weights(
        tensors: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
        cfg: &Qwen3Config,
        layer_idx: usize,
    ) {
        let d_model = cfg.hidden_size;
        let ff_dim = cfg.intermediate_size;
        let n_heads = cfg.num_attention_heads;
        let n_kv = cfg.num_key_value_heads;
        let head_dim = cfg.effective_head_dim();

        let norm_ones = vec![1.0f32; d_model];
        let head_ones = vec![1.0f32; head_dim];
        let q_zeros = vec![0.0f32; (n_heads * head_dim) * d_model];
        let kv_zeros = vec![0.0f32; (n_kv * head_dim) * d_model];
        let proj_zeros = vec![0.0f32; d_model * d_model];
        let mlp_zeros = vec![0.0f32; ff_dim * d_model];

        let p = format!("model.layers.{layer_idx}");
        insert_f32(
            tensors,
            &format!("{p}.input_layernorm.weight"),
            vec![d_model],
            &norm_ones,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.q_proj.weight"),
            vec![n_heads * head_dim, d_model],
            &q_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.q_norm.weight"),
            vec![head_dim],
            &head_ones,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.k_proj.weight"),
            vec![n_kv * head_dim, d_model],
            &kv_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.k_norm.weight"),
            vec![head_dim],
            &head_ones,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.v_proj.weight"),
            vec![n_kv * head_dim, d_model],
            &kv_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.self_attn.o_proj.weight"),
            vec![d_model, n_heads * head_dim],
            &proj_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.post_attention_layernorm.weight"),
            vec![d_model],
            &norm_ones,
        );
        insert_f32(
            tensors,
            &format!("{p}.mlp.gate_proj.weight"),
            vec![ff_dim, d_model],
            &mlp_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.mlp.up_proj.weight"),
            vec![ff_dim, d_model],
            &mlp_zeros,
        );
        insert_f32(
            tensors,
            &format!("{p}.mlp.down_proj.weight"),
            vec![d_model, ff_dim],
            &mlp_zeros,
        );
    }

    fn build_tiny_weights(
        cfg: &Qwen3Config,
        im_end_id: u32,
    ) -> HashMap<String, (Vec<usize>, Vec<u8>)> {
        let vocab_size = cfg.vocab_size;
        let d_model = cfg.hidden_size;

        let tok_o = usize::from(b'O');
        let tok_k = usize::from(b'K');
        let tok_excl = usize::from(b'!');
        let mut embed = vec![0.0f32; vocab_size * d_model];
        for id in 0..vocab_size {
            embed[id * d_model + (id % d_model)] = 1.0;
        }
        let nl = usize::from(b'\n');
        for row in [nl, tok_o, tok_k, tok_excl] {
            for c in 0..d_model {
                embed[row * d_model + c] = 0.0;
            }
        }
        embed[nl * d_model] = 1.0;
        embed[tok_o * d_model + 1] = 1.0;
        embed[tok_k * d_model + 2] = 1.0;
        embed[tok_excl * d_model + 3] = 1.0;

        let mut lm_head = vec![0.0f32; vocab_size * d_model];
        lm_head[tok_o * d_model] = 8.0;
        lm_head[tok_k * d_model + 1] = 8.0;
        lm_head[tok_excl * d_model + 2] = 8.0;
        lm_head[(im_end_id as usize) * d_model + 3] = 8.0;

        let norm_ones = vec![1.0f32; d_model];
        let mut tensors: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        insert_f32(
            &mut tensors,
            "model.embed_tokens.weight",
            vec![vocab_size, d_model],
            &embed,
        );
        insert_f32(&mut tensors, "model.norm.weight", vec![d_model], &norm_ones);
        insert_f32(
            &mut tensors,
            "lm_head.weight",
            vec![vocab_size, d_model],
            &lm_head,
        );
        for l in 0..cfg.num_hidden_layers {
            insert_tiny_layer_weights(&mut tensors, cfg, l);
        }
        tensors
    }

    fn write_tiny_qwen3_model(dir: &Path, sharded: bool, use_tokenizer_json: bool) {
        let (im_end_id, endoftext_id) = write_tiny_tokenizer_files(dir, use_tokenizer_json);
        let cfg = Qwen3Config {
            hidden_size: 16,
            intermediate_size: 32,
            num_hidden_layers: 2,
            num_attention_heads: 2,
            num_key_value_heads: 1,
            head_dim: Some(8),
            vocab_size: 264,
            rms_norm_eps: 1e-6,
            rope_theta: 1_000_000.0,
            tie_word_embeddings: false,
            eos_token_id: Some(EosTokenIds::Multiple(vec![im_end_id, endoftext_id])),
            quantization: None,
            quantization_config: None,
        };
        let cfg_json = serde_json::to_string_pretty(&cfg).unwrap_or_default();
        assert!(fs::write(dir.join("config.json"), cfg_json).is_ok());

        let tensors = build_tiny_weights(&cfg, im_end_id);
        if sharded {
            let mut shard0 = HashMap::new();
            let mut shard1 = HashMap::new();
            let mut weight_map = serde_json::Map::new();
            for (k, v) in tensors {
                if k.starts_with("model.layers.1") || k == "lm_head.weight" {
                    weight_map.insert(
                        k.clone(),
                        serde_json::Value::String("model-00002-of-00002.safetensors".into()),
                    );
                    shard1.insert(k, v);
                } else {
                    weight_map.insert(
                        k.clone(),
                        serde_json::Value::String("model-00001-of-00002.safetensors".into()),
                    );
                    shard0.insert(k, v);
                }
            }
            serialize_safetensors(&dir.join("model-00001-of-00002.safetensors"), &shard0);
            serialize_safetensors(&dir.join("model-00002-of-00002.safetensors"), &shard1);
            let index = serde_json::json!({ "weight_map": weight_map });
            assert!(
                fs::write(
                    dir.join("model.safetensors.index.json"),
                    serde_json::to_string_pretty(&index).unwrap_or_default()
                )
                .is_ok()
            );
        } else {
            serialize_safetensors(&dir.join("model.safetensors"), &tensors);
        }
    }

    fn serialize_safetensors(path: &Path, tensors: &HashMap<String, (Vec<usize>, Vec<u8>)>) {
        let views: Vec<(&str, TensorView<'_>)> = tensors
            .iter()
            .filter_map(|(k, (shape, data))| {
                TensorView::new(Dtype::F32, shape.clone(), data)
                    .ok()
                    .map(|tv| (k.as_str(), tv))
            })
            .collect();
        let bytes = safetensors::serialize(views, None).unwrap_or_default();
        assert_ne!(bytes, [] as [u8; 0]);
        assert!(fs::write(path, bytes).is_ok());
    }

    #[test]
    fn synthetic_tiny_qwen3_streams_and_cancels_on_metal() {
        let Ok(tmp) = tempdir() else {
            return;
        };
        write_tiny_qwen3_model(tmp.path(), false, false);

        let model = Qwen3RewriteModel::load(tmp.path());
        assert!(model.is_ok(), "load failed: {:?}", model.err());
        let Ok(model) = model else {
            return;
        };

        // 1. Streaming greedy decode produces exact deterministic output `OK!`.
        let mut streamed = String::new();
        let mut delta_calls = 0usize;
        let res = model.generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig::greedy(),
            |chunk| {
                streamed.push_str(chunk);
                delta_calls += 1;
                true
            },
        );
        assert!(res.is_ok(), "generate_stream failed: {:?}", res.err());
        let Ok(res) = res else {
            return;
        };
        assert_eq!(streamed, "OK!");
        assert_eq!(res.final_text, "OK!");
        assert_eq!(res.tokens_generated, 3);
        assert_eq!(delta_calls, 3);
        assert!(!res.stopped_by_repetition_guard);

        // 2. Immediate cancellation when streaming callback returns `false`.
        let mut cancel_seen = String::new();
        let cancelled = model.generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig::greedy(),
            |chunk| {
                cancel_seen.push_str(chunk);
                false
            },
        );
        assert!(matches!(cancelled, Err(RewriteError::Cancelled)));
        assert_eq!(cancel_seen, "O");

        // 3. Low-temperature top-p sampling also succeeds cleanly.
        let sampled = model.generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig {
                temperature: 0.2,
                top_p: 0.9,
                seed: 7,
                max_tokens: Some(8),
            },
            |_| true,
        );
        assert!(
            sampled.is_ok(),
            "sampled decode failed: {:?}",
            sampled.err()
        );
    }

    #[test]
    fn sharded_safetensors_and_tokenizer_json_load_end_to_end() {
        let Ok(tmp) = tempdir() else {
            return;
        };
        write_tiny_qwen3_model(tmp.path(), true, true);

        let model = Qwen3RewriteModel::load(tmp.path());
        assert!(model.is_ok(), "sharded load failed: {:?}", model.err());
        let Ok(model) = model else {
            return;
        };

        let res =
            model.generate_stream("hello", "rewrite", &[], &SamplingConfig::greedy(), |_| true);
        assert!(res.is_ok(), "sharded generate failed: {:?}", res.err());
        if let Ok(r) = res {
            assert_eq!(r.final_text, "OK!");
        }
    }

    #[test]
    fn speculative_prompt_lookup_and_bit_exact_tiny_model() {
        let src = vec![10, 20, 30, 40, 50, 60];
        let mut cursor = 0usize;
        // Initial prefix transition (`EDIT:` -> proposes start of `src`)
        assert_eq!(
            lookup_rewrite_draft_slice(&src, &[99, 100], &mut cursor, 4),
            &[10, 20, 30, 40]
        );
        // 2-gram match `[20, 30]` advances cursor past `30`
        assert_eq!(
            lookup_rewrite_draft_slice(&src, &[99, 20, 30], &mut cursor, 4),
            &[40, 50, 60]
        );
        assert_eq!(cursor, 3);

        let Ok(tmp) = tempdir() else {
            return;
        };
        write_tiny_qwen3_model(tmp.path(), false, false);
        let Ok(model) = Qwen3RewriteModel::load(tmp.path()) else {
            return;
        };
        let prompt = build_qwen3_chatml_prompt("rough draft", "polish this", &[]);
        let ar =
            model.generate_prompt_stream(&prompt, "rough draft", &SamplingConfig::greedy(), |_| {
                true
            });
        let spec = model.generate_prompt_speculative_greedy(&prompt, "rough draft", 32);
        assert!(ar.is_ok() && spec.is_ok());
        if let (Ok(a), Ok(s)) = (ar, spec) {
            assert_eq!(
                a.raw_text, s.raw_text,
                "speculative greedy output must be 100% bit-identical to autoregressive greedy"
            );
        }
    }

    #[test]
    #[ignore = "requires local installed Qwen3-1.7B-Instruct 4-bit weights for live Apple Silicon \
                Metal benchmark"]
    #[allow(clippy::cast_precision_loss)]
    fn benchmark_speculative_vs_autoregressive_live_qwen3_17b() {
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(home)
            .join("Library/Application Support/Chime/rewrite-models/qwen3-1.7b-instruct-4bit-g64");
        if !dir.join("config.json").is_file() {
            return;
        }
        let Ok(model) = Qwen3RewriteModel::load(&dir) else {
            return;
        };
        let polish_inst = "Clean up this speech transcript into natural written text: remove \
                           hesitation fillers (呃/嗯) and stutters (like 测测试集 -> 测试集), fix \
                           obvious spoken self-corrections, preserve ALL factual clauses and \
                           meaning verbatim, and apply clean punctuation. Output ONLY the cleaned \
                           text.";
        let cases: &[(&str, &str)] = &[
            (
                "ID871_stutter",
                "你也可以尝试着通过这些数据，思考如何生成足够大的测测试集，\
                 然后来进一步的去训练和优化输入法。你可以好好想一想，就接下来还有哪些突破点。",
            ),
            (
                "ID864_filler_rfc",
                "你可以把几种做法的 trade-off 都写到 RFC 里面，然后呃，最终就用最便宜的，也就 S3 \
                 的这个方案吧。",
            ),
            (
                "ID855_bilingual",
                "呃，我觉得值得做 Open Library。你可以看一下，是不是可以用现在的 Helix。",
            ),
            (
                "ID788_self_repair",
                "呃，我们明天下午四点开一个小会，讨论一下这个问题吧。呃，不对，五点。",
            ),
            (
                "ID803_keep_both_options",
                "呃，YouTube这边，你能把之前上传的都转到新的账号下面吗？还是说你只能重新上传？",
            ),
        ];

        // Warm up prefix cache & Metal verify shapes once before timing steady-state latency.
        for (_, draft) in cases {
            let warm_p = build_qwen3_chatml_prompt(draft, polish_inst, &[]);
            let _ = model.generate_prompt_speculative_greedy(&warm_p, draft, 160);
        }

        let mut total_ar_ms = 0u64;
        let mut total_spec_ms = 0u64;
        for (name, draft) in cases {
            let prompt = build_qwen3_chatml_prompt(draft, polish_inst, &[]);
            let mut sampling = SamplingConfig::greedy();
            sampling.max_tokens = Some(160);
            let Ok(ar) = model.generate_prompt_stream(&prompt, draft, &sampling, |_| true) else {
                continue;
            };
            let Ok(spec) = model.generate_prompt_speculative_greedy(&prompt, draft, 160) else {
                continue;
            };
            total_ar_ms += ar.total_ms;
            total_spec_ms += spec.total_ms;
            eprintln!(
                "[{name}] toks={} | AR={}ms (ttft={}ms) | SPEC={}ms (ttft={}ms) | speedup={:.2}x \
                 | exact={}\n  OUT: {}",
                spec.tokens_generated,
                ar.total_ms,
                ar.ttft_ms,
                spec.total_ms,
                spec.ttft_ms,
                ar.total_ms as f64 / spec.total_ms.max(1) as f64,
                ar.raw_text == spec.raw_text,
                spec.final_text
            );
            assert_eq!(ar.raw_text, spec.raw_text, "bit-exact mismatch on {name}");
        }
        eprintln!(
            "=== TOTAL ({} cases): AR={}ms vs SPEC={}ms | overall speedup={:.2}x ===",
            cases.len(),
            total_ar_ms,
            total_spec_ms,
            total_ar_ms as f64 / total_spec_ms.max(1) as f64
        );
    }

    #[test]
    #[ignore = "requires local installed Qwen3-1.7B-Instruct 4-bit + rewrite_lora weights"]
    #[allow(clippy::cast_precision_loss)]
    fn rewrite_native_metal_vs_mlx_parity_and_speed() {
        let home = std::env::var("HOME").unwrap_or_default();
        let dir = std::path::PathBuf::from(home)
            .join("Library/Application Support/Chime/rewrite-models/qwen3-1.7b-instruct-4bit-g64");
        let cfg_bytes = fs::read(dir.join("config.json")).expect("read rewrite config.json");
        let cfg_m: Qwen3Config = serde_json::from_slice(&cfg_bytes).expect("parse cfg");
        let cfg_x: Qwen3Config = serde_json::from_slice(&cfg_bytes).expect("parse cfg");

        let t_load_m = Instant::now();
        let metal = Qwen3RewriteModel::load_inner(&dir, cfg_m, true).expect("load native metal");
        let load_m_ms = t_load_m.elapsed().as_millis();
        assert!(metal.is_native_metal());

        let t_load_x = Instant::now();
        let mlx = Qwen3RewriteModel::load_inner(&dir, cfg_x, false).expect("load mlx");
        let load_x_ms = t_load_x.elapsed().as_millis();
        assert!(!mlx.is_native_metal());

        metal.warmup_voice_polish_prefix();
        mlx.warmup_voice_polish_prefix();

        let cases: &[(&str, &[&str], Option<&str>)] = &[
            (
                "你也可以尝试着通过这些数据，思考如何生成足够大的测测试集，\
                 然后来进一步的去训练和优化输入法。",
                &[],
                None,
            ),
            (
                "呃，我们明天下午四点开一个小会，讨论一下这个问题吧。呃，不对，五点。",
                &[],
                None,
            ),
            (
                "你可以把几种做法的 trade-off 都写到 RFC 里面，然后呃，最终就用最便宜的，也就 S3 \
                 的这个方案吧。",
                &["RFC", "S3"],
                None,
            ),
            ("今天天气不错，我们去公园散步吧。", &[], None),
            ("算了。", &[], None),
        ];

        let mut metal_ms = 0u64;
        let mut mlx_ms = 0u64;
        for (draft, terms, prev) in cases {
            let terms_v: Vec<String> = terms.iter().map(|s| (*s).to_string()).collect();
            let (dm, tm_ttft, tm_tot) = metal
                .run_voice_unified_polish_speculative(draft, &terms_v, *prev)
                .expect("metal polish");
            let (dx, tx_ttft, tx_tot) = mlx
                .run_voice_unified_polish_speculative(draft, &terms_v, *prev)
                .expect("mlx polish");
            metal_ms += tm_tot;
            mlx_ms += tx_tot;
            eprintln!(
                "[polish] draft=`{draft}`\n  metal ({tm_ttft}/{tm_tot}ms): {dm:?}\n  mlx   \
                 ({tx_ttft}/{tx_tot}ms): {dx:?}"
            );
            assert_eq!(dm, dx, "rewrite parity mismatch on `{draft}`");
        }

        // Also check AR vs SPEC bit-exactness on native Metal 3.1 directly!
        let prompt = build_qwen3_chatml_prompt(
            "呃，我们明天下午四点开一个小会，讨论一下这个问题吧。呃，不对，五点。",
            metal.effective_voice_polish_instruction(),
            &[],
        );
        let ar = metal
            .generate_prompt_stream(&prompt, "", &SamplingConfig::greedy(), |_| true)
            .expect("metal AR");
        let spec = metal
            .generate_prompt_speculative_greedy(
                &prompt,
                "呃，我们明天下午四点开一个小会，讨论一下这个问题吧。呃，不对，五点。",
                160,
            )
            .expect("metal SPEC");
        assert_eq!(
            ar.raw_text, spec.raw_text,
            "native metal AR vs SPEC must be 100% bit-identical"
        );
        eprintln!(
            "=== REWRITE PARITY PASS ({}/{} exact) | load Metal={}ms vs MLX={}ms | steady total \
             Metal={}ms vs MLX={}ms | AR={}ms vs SPEC={}ms ===",
            cases.len(),
            cases.len(),
            load_m_ms,
            load_x_ms,
            metal_ms,
            mlx_ms,
            ar.total_ms,
            spec.total_ms,
        );
    }
}
