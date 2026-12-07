//! Backend-generic Qwen3 Instruct streaming generator for offline selected-text voice rewriting.
//!
//! Supports Qwen3 QK-Norm (`q_norm`, `k_norm`), Grouped-Query Attention (GQA), `RoPE`, `SwiGLU`
//! MLP, tied or untied `lm_head`, dense FP16/BF16/F32 and 4-bit/8-bit affine MLX quantization,
//! single or sharded `.safetensors` (`model.safetensors.index.json`), `tokenizer.json` or
//! `vocab.json` + `merges.txt`, streaming token callbacks with immediate cancellation, and the
//! 4-gram repetition loop circuit breaker.
//!
//! The decoder forward pass is a backend concern ([`ChatLm`]); everything else here (tokenizer,
//! prompt assembly, the generation loop, nucleus sampling) is compiled once.

use std::{
    collections::{HashMap, HashSet},
    fs,
    path::Path,
    time::Instant,
};

use chime_nn::ByteLevelBpe;
use serde::{Deserialize, Serialize};

use crate::{
    RewriteError,
    backend::{ChatLm, RewriteBackend},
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

/// Pure-Rust Qwen3 Instruct tokenizer backed by [`chime_nn::ByteLevelBpe`], loading either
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

/// Adds the `{content, id}` entries of the `added_tokens` of a `tokenizer.json` to `special_map`.
///
/// Only that field is parsed. For the `tokenizer.json` of the packs, and for any document that has
/// the key once and numbers that fit an `f64`, the entries are the ones that
/// [`extract_added_tokens`] finds in the `serde_json::Value` of the whole file (the test
/// `added_tokens_are_read_without_a_value_of_the_whole_file`). The two differ for a document with
/// the key twice (the value keeps the last one, this read fails) and for one with a number outside
/// the range of an `f64` (the value fails, this read skips it); the `tokenizers` library writes
/// neither, and `load_dir` ignores the error.
fn ingest_added_tokens_from_tokenizer_json(
    path: &Path,
    special_map: &mut HashMap<String, u32>,
) -> Result<(), RewriteError> {
    /// The one field of `tokenizer.json` that is read here. The rest of the file (the vocabulary
    /// and the merges: 11 MB for Qwen3) is skipped without building a value for it, which takes
    /// 9 ms where the `serde_json::Value` of the whole file took 60 ms.
    #[derive(Deserialize)]
    struct AddedTokensOnly {
        #[serde(default)]
        added_tokens: Option<serde_json::Value>,
    }
    let raw = fs::read_to_string(path)?;
    let root: AddedTokensOnly = serde_json::from_str(&raw)?;
    if let Some(added) = root.added_tokens {
        extract_added_token_entries(&added, special_map);
    }
    Ok(())
}

fn extract_added_tokens(root: &serde_json::Value, special_map: &mut HashMap<String, u32>) {
    if let Some(added) = root.get("added_tokens") {
        extract_added_token_entries(added, special_map);
    }
}

/// The `{content, id}` entries of the `added_tokens` value of a `tokenizer.json` (anything else is
/// skipped: a value that is not an array, an entry without a string `content` or a `u32` `id`).
fn extract_added_token_entries(added: &serde_json::Value, special_map: &mut HashMap<String, u32>) {
    if let Some(added) = added.as_array() {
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

/// Backend-generic Qwen3 Instruct model for local streaming text rewriting.
#[derive(Debug)]
pub struct Qwen3RewriteModel<B: RewriteBackend> {
    config: Qwen3Config,
    tokenizer: RewriteTokenizer,
    lm: B::Lm,
}

impl<B: RewriteBackend> Qwen3RewriteModel<B> {
    /// Loads a Qwen3 Instruct model directory (`config.json`, `tokenizer.json` or
    /// `vocab.json` + `merges.txt`, and `model.safetensors` or sharded
    /// `model.safetensors.index.json`) onto the backend device.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError`] if configuration, tokenizer, or safetensors loading fails.
    pub fn load(model_dir: &Path) -> Result<Self, RewriteError> {
        B::configure(model_dir);
        B::set_cache_limit(128 * 1024 * 1024);

        let cfg_path = model_dir.join("config.json");
        let cfg_bytes = fs::read(&cfg_path).map_err(|e| {
            RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
        })?;
        let config: Qwen3Config = serde_json::from_slice(&cfg_bytes)?;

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

        // The tokenizer and the weights do not depend on each other: the tokenizer (60 to 120 ms
        // for Qwen3's 150k tokens) is built on a thread of its own while the backend loads the
        // model, which a backend that reads its weights eagerly takes as long over. An error of
        // the tokenizer is the one that is reported when both fail, as when it was built first.
        let (tokenizer, lm) = std::thread::scope(|scope| {
            let tokenizer = scope.spawn(|| RewriteTokenizer::load_dir(model_dir, &config));
            let lm = B::Lm::load(model_dir, &config);
            (tokenizer.join(), lm)
        });
        let tokenizer = match tokenizer {
            Ok(tokenizer) => tokenizer?,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        let lm = lm?;
        Ok(Self {
            config,
            tokenizer,
            lm,
        })
    }

    /// Returns the loaded model's configuration.
    #[must_use]
    pub const fn config(&self) -> &Qwen3Config {
        &self.config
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

        let mut kv = self.lm.new_kv();

        // Prefill the full prompt in one causal Metal forward pass.
        let mut logits = self.lm.forward_tokens(&prompt_ids, &mut kv)?;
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
            let next_tok = self.lm.sample_next(&logits, sampling, &mut rng_state)?;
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
                        return Err(RewriteError::Cancelled);
                    }
                }
            } else if !on_delta("") {
                // Allow caller cancellation check even on partial multi-byte UTF-8 tokens.
                return Err(RewriteError::Cancelled);
            }

            if step + 1 < max_tokens {
                let next_i32 = i32::try_from(next_tok).unwrap_or(0);
                logits = self.lm.forward_tokens(&[next_i32], &mut kv)?;
            }
        }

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
}

/// Host-side temperature + nucleus (`top_p`) sampler over `f32` logits (the non-greedy branch of
/// the former `sample_next_token`, moved verbatim so every backend samples identically).
///
/// Never panics: degenerate logits (all non-finite) return token `0`.
pub fn sample_from_host_logits(
    vals: &[f32],
    sampling: &SamplingConfig,
    rng_state: &mut u64,
) -> u32 {
    let inv_t = 1.0_f32 / sampling.temperature.max(1e-4);
    let mut max_scaled = f32::NEG_INFINITY;
    for &v in vals {
        let s = v * inv_t;
        if s.is_finite() && s > max_scaled {
            max_scaled = s;
        }
    }
    if !max_scaled.is_finite() {
        return 0;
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
        return 0;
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
            return id;
        }
    }
    probs.first().map_or(0, |&(id, _)| id)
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

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use chime_nn::build_gpt2_byte_encoder;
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

    fn synthetic_tiny_qwen3_streams_and_cancels<B: RewriteBackend>() {
        let Ok(tmp) = tempdir() else {
            return;
        };
        write_tiny_qwen3_model(tmp.path(), false, false);

        let model = Qwen3RewriteModel::<B>::load(tmp.path());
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

    /// The added tokens that the typed read of `tokenizer.json` finds are the ones that the value
    /// of the whole file gave, entry by entry (an entry that has no string `content` or no `u32`
    /// `id` is skipped, a value that is not an array gives nothing).
    #[test]
    #[allow(clippy::unwrap_used)]
    fn added_tokens_are_read_without_a_value_of_the_whole_file() {
        let cases = [
            r#"{"added_tokens":[{"id":151643,"content":"<|endoftext|>"},{"id":151644,"content":"<|im_start|>"},
                {"id":-1,"content":"negative"},{"id":2.5,"content":"float"},{"content":"no id"},{"id":7},
                {"id":4294967296,"content":"too big"},{"id":8,"content":5},{"id":4294967295,"content":"last"},"text",null],
                "model":{"vocab":{"a":0,"b":1},"merges":[["a","b"]],"unk":null},"normalizer":{"x":[1,2,{"y":"z"}]}}"#,
            r#"{"model":{"vocab":{}}}"#,
            r#"{"added_tokens":null}"#,
            r#"{"added_tokens":{"id":1,"content":"object"}}"#,
            r#"{"added_tokens":"string"}"#,
            r#"{"added_tokens":[]}"#,
            r#"{"added_tokens":[{"id":1,"content":"a"},{"id":2,"content":"a"}],"added_tokens_decoder":{}}"#,
        ];
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("tokenizer.json");
        for text in cases {
            fs::write(&path, text).unwrap();
            let mut typed = HashMap::new();
            ingest_added_tokens_from_tokenizer_json(&path, &mut typed).unwrap();
            let mut value = HashMap::new();
            extract_added_tokens(&serde_json::from_str(text).unwrap(), &mut value);
            assert_eq!(typed, value, "{text}");
        }
        // what is not JSON is an error, as before (`load_dir` ignores the result)
        fs::write(&path, r#"{"added_tokens":[{"id":1,"content":"a"}"#).unwrap();
        assert!(ingest_added_tokens_from_tokenizer_json(&path, &mut HashMap::new()).is_err());
    }

    /// The two documents on which the typed read of `added_tokens` and the value of the whole file
    /// do not agree (see `ingest_added_tokens_from_tokenizer_json`), pinned down: neither is
    /// written by a tokenizer, and an error of the typed read is ignored by `load_dir`.
    #[test]
    #[allow(clippy::unwrap_used)]
    fn added_tokens_are_read_differently_only_from_documents_no_tokenizer_writes() {
        let tmp = tempdir().unwrap();
        let path = tmp.path().join("tokenizer.json");
        let both = |text: &str| {
            fs::write(&path, text).unwrap();
            let mut typed = HashMap::new();
            let typed_ok = ingest_added_tokens_from_tokenizer_json(&path, &mut typed).is_ok();
            let mut value = HashMap::new();
            let value_ok = serde_json::from_str::<serde_json::Value>(text)
                .map(|root| extract_added_tokens(&root, &mut value))
                .is_ok();
            (typed_ok, typed, value_ok, value)
        };
        // the key twice: the value keeps the last one, the typed read fails and adds nothing
        let (typed_ok, typed, value_ok, value) = both(
            r#"{"added_tokens":[{"id":1,"content":"a"}],"added_tokens":[{"id":2,"content":"b"}]}"#,
        );
        assert!(!typed_ok && typed.is_empty());
        assert!(value_ok && value == HashMap::from([("b".to_owned(), 2)]));
        // a number that is not an `f64` outside `added_tokens`: the value fails, the typed read
        // skips it
        let (typed_ok, typed, value_ok, value) =
            both(r#"{"model":{"x":1e999},"added_tokens":[{"id":1,"content":"a"}]}"#);
        assert!(typed_ok && typed == HashMap::from([("a".to_owned(), 1)]));
        assert!(!value_ok && value.is_empty());
    }

    fn sharded_safetensors_and_tokenizer_json_load_end_to_end<B: RewriteBackend>() {
        let Ok(tmp) = tempdir() else {
            return;
        };
        write_tiny_qwen3_model(tmp.path(), true, true);

        let model = Qwen3RewriteModel::<B>::load(tmp.path());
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

    /// The directory of a model that `load` gets as far as the tokenizer and the decoder with: a
    /// valid `config.json`, and the files of a tiny tokenizer only when asked for.
    fn model_dir(with_tokenizer: bool) -> tempfile::TempDir {
        let tmp = tempdir().unwrap_or_else(|_| std::process::abort());
        assert!(
            fs::write(
                tmp.path().join("config.json"),
                r#"{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":2,
                "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8,"vocab_size":264}"#,
            )
            .is_ok()
        );
        if with_tokenizer {
            write_tiny_tokenizer_files(tmp.path(), false);
        }
        tmp
    }

    /// The tokenizer is built beside the decoder, and when both fail the error of the tokenizer is
    /// the one that comes back, as when the tokenizer was built first.
    #[test]
    fn load_reports_the_error_of_the_tokenizer_when_the_tokenizer_and_the_decoder_both_fail() {
        let tmp = model_dir(false);
        let err = Qwen3RewriteModel::<crate::testing::MockBackend>::load(tmp.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(
            matches!(&err, RewriteError::InvalidPack(m) if m.contains("missing tokenizer files")),
            "{err:?}"
        );
    }

    /// With a tokenizer that loads, the error of the decoder is the one that comes back.
    #[test]
    fn load_reports_the_error_of_the_decoder_when_only_the_decoder_fails() {
        let tmp = model_dir(true);
        let err = Qwen3RewriteModel::<crate::testing::MockBackend>::load(tmp.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(
            matches!(&err, RewriteError::InvalidPack(m) if m == "mock lm cannot load"),
            "{err:?}"
        );
    }

    /// Instantiates each generic backend test once per compiled-in engine. The candle arm is
    /// added by the PR that lands `CandleChatLm` (the skeleton cannot pass these tests, and
    /// `--all-features` must stay green until then):
    ///
    /// ```text
    /// #[cfg(feature = "candle")]
    /// mod on_candle { $( #[test] fn $name() { super::$name::<chime_candle::CandleBackend>(); } )+ }
    /// ```
    macro_rules! backend_tests {
        ($($name:ident),+ $(,)?) => {
            #[cfg(chime_mlx)]
            mod on_mlx {
                $( #[test] fn $name() { super::$name::<chime_mlx::MlxBackend>(); } )+
            }
        };
    }

    backend_tests!(
        synthetic_tiny_qwen3_streams_and_cancels,
        sharded_safetensors_and_tokenizer_json_load_end_to_end,
    );
}
