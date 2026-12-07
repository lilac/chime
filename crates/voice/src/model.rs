//! Pure-Rust Apple Silicon Metal GPU inference for `Qwen3-ASR-0.6B` powered by `mlx-rs 0.34`.
//!
//! Supports arbitrary per-component MLX affine quantization (`4`/`8`/`16`-bit, `group_size=64`)
//! matching the packs produced by `tools/quantize_qwen3_asr.py`.

use std::{
    collections::HashMap,
    fs,
    path::Path,
    sync::{
        Mutex,
        atomic::{AtomicU64, Ordering},
    },
};

use chime_metal::{MetalAsrAudioCache, MetalQwen3Asr};
use chime_mlx::{
    ChunkedKvCache as KvCache, EagleBackboneShape, EagleDraftHead, EagleKvState, Embedding, Linear,
    LoraOverlay, QuantConfig, configure_metallib, eval_batch, take_tensor,
};
use mlx_rs::{
    Array, Dtype,
    fast::{
        ScaledDotProductAttentionMask, layer_norm, rms_norm, rope, scaled_dot_product_attention,
    },
    nn::{gelu, silu},
    ops::{
        concatenate, conv2d,
        indexing::{TryIndexOp, argmax_axis},
        logsumexp_axis, max_axis, pad, stack,
    },
    transforms::{async_eval, eval},
};
use serde::{Deserialize, Serialize};

use crate::{
    VoiceError,
    hotword_trie::{HotwordBiasTrie, HotwordTrieConfig},
    mel::{WhisperMelExtractor, has_speech_energy},
    tokenizer::{ASR_TEXT_TAG, Qwen3Tokenizer, parse_asr_output},
};

/// Per-utterance Pass-1 acoustic decoding confidence summary computed from exact chosen-token
/// log-probabilities (`max(logits) - logsumexp(logits)`) over content tokens after `<asr_text>`
/// (`clade:RFC-64` M3.1).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct TranscriptConfidence {
    /// Chosen-token log-probabilities (`<= 0.0`, closer to `0.0` = higher confidence) for every
    /// content token after `<asr_text>`.
    pub token_logprobs: Vec<f32>,
    /// Arithmetic mean of `token_logprobs` (`0.0` if empty).
    pub mean_logprob: f32,
    /// Minimum (worst-token) log-probability (`0.0` if empty).
    pub min_logprob: f32,
    /// Number of content tokens measured.
    pub token_count: usize,
}

impl TranscriptConfidence {
    /// Builds summary statistics from a vector of content-token log-probabilities.
    #[must_use]
    pub fn from_logprobs(token_logprobs: Vec<f32>) -> Self {
        let token_count = token_logprobs.len();
        if token_count == 0 {
            return Self::default();
        }
        let mut sum = 0.0_f64;
        let mut min_lp = f32::INFINITY;
        for &lp in &token_logprobs {
            sum += f64::from(lp);
            if lp < min_lp {
                min_lp = lp;
            }
        }
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        let mean_logprob = (sum / (token_count as f64)) as f32;
        Self {
            token_logprobs,
            mean_logprob,
            min_logprob: if min_lp.is_finite() { min_lp } else { 0.0 },
            token_count,
        }
    }
}

/// Lock-free generation-token cancellation handle allowing `HostMsg::Flush` / `Cancel` from the
/// stdin reader thread to immediately abort an in-flight non-final streaming preview decode
/// without blocking key-up finalization.
#[derive(Debug, Clone, Copy)]
pub struct PreviewCancel<'a> {
    generation: &'a AtomicU64,
    expected: u64,
}

impl<'a> PreviewCancel<'a> {
    /// Captures the current control generation; any subsequent increment marks this preview stale.
    #[must_use]
    pub const fn new(generation: &'a AtomicU64, expected: u64) -> Self {
        Self {
            generation,
            expected,
        }
    }

    /// Returns `true` once a newer control frame (`Flush`, `Cancel`, `Shutdown`, or `Eof`) arrived.
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.generation.load(Ordering::Acquire) != self.expected
    }
}

/// Quantization specification stored in `voice_config.json`.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceQuantConfig {
    /// Quantization mode (`"affine"`).
    pub mode: String,
    /// Group size for MLX affine quantization (default `64`).
    pub group_size: i32,
    /// Bit-width for `audio_tower` linear weights (`4`, `8`, or `16`).
    pub audio_bits: i32,
    /// Bit-width for tied `embed_tokens` / `lm_head` (`4`, `8`, or `16`).
    pub embed_bits: i32,
    /// Bit-width for Qwen3 decoder linear weights (`4`, `8`, or `16`).
    pub decoder_bits: i32,
}

/// `AuT` audio encoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AudioTowerConfig {
    /// Mel bins (`128`).
    pub num_mel_bins: usize,
    /// Transformer hidden dim (`896`).
    pub d_model: usize,
    /// Conv2d hidden channels (`480`).
    pub downsample_hidden_size: usize,
    /// Multi-head attention heads (`14`).
    pub encoder_attention_heads: usize,
    /// FFN intermediate size (`3584`).
    pub encoder_ffn_dim: usize,
    /// Number of encoder layers (`18`).
    pub encoder_layers: usize,
    /// Maximum positional embedding length (`1500`).
    pub max_source_positions: usize,
    /// Base chunk half-window (`50`, giving `chunk_size = 100` frames = 1 s).
    pub n_window: usize,
    /// Inference block-attention window (`800` frames = 8 s).
    pub n_window_infer: usize,
    /// Output projection dimension matching text decoder hidden size (`1024`).
    pub output_dim: usize,
}

/// Qwen3 text decoder hyperparameters.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDecoderConfig {
    /// Vocabulary size (`151936`).
    pub vocab_size: usize,
    /// Hidden dimension (`1024`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`3072`).
    pub intermediate_size: usize,
    /// Number of transformer decoder layers (`28`).
    pub num_hidden_layers: usize,
    /// Query attention heads (`16`).
    pub num_attention_heads: usize,
    /// Key/value attention heads (`8`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (`128`).
    pub head_dim: usize,
    /// `RMSNorm` epsilon (`1e-6`).
    pub rms_norm_eps: f32,
    /// `RoPE` base theta (`1_000_000.0`).
    pub rope_theta: f32,
}

/// Top-level `voice_config.json` schema.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceModelConfig {
    /// Pack format identifier (`"chime-qwen3-asr-mlx-v1"`).
    pub format: String,
    /// Whether this voice pack was trained with native `mode: written` end-to-end spoken->written
    /// conditioning (Wave 2+). Defaults to `false` for legacy packs.
    #[serde(default)]
    pub supports_written_style: bool,
    /// Whether this voice pack was trained with two-pass `mode: deliver` pure-text global
    /// written polish & MECE 3-action (`[APPEND]`/`[REWRITE]`/`[NOOP]`) delivery (Wave 5+).
    #[serde(default)]
    pub supports_deliver_mode: bool,
    /// Quantization config.
    pub quantization: VoiceQuantConfig,
    /// Stop token IDs (`[151645, 151643]`).
    pub eos_token_ids: Vec<i32>,
    /// Audio encoder config.
    pub audio: AudioTowerConfig,
    /// Text decoder config.
    pub text: TextDecoderConfig,
}

/// Optional companion JSON metadata for an external MLX `LoRA` adapter (`lora_config.json` or
/// `<adapter_stem>.json`), e.g. `{"alpha": 16.0, "rank": 8}` or `{"scale": 1.0}`.
#[derive(Debug, Clone, Deserialize, Default)]
struct LoraAdapterConfig {
    scale: Option<f32>,
    alpha: Option<f32>,
    rank: Option<usize>,
    /// Expected base-pack quantization signature (e.g. `"a4e6d3-g64"`). When present, the adapter
    /// is skipped on any base pack whose quantization parity differs so a `LoRA` trained for one
    /// checkpoint (`Pro S2.2 3-bit`) can never corrupt another (`Stock 1.7B 4-bit 151K`).
    quant_parity: Option<String>,
    /// Optional expected vocabulary size of the target base pack.
    vocab_size: Option<usize>,
}

/// Linear projection backed by shared [`chime_mlx::Linear`] plus optional bias and static FP16
/// `LoRA` overlays.
#[derive(Debug)]
struct LinearWeight {
    inner: Linear,
    bias: Option<Array>,
    loras: Vec<LoraOverlay>,
}

impl LinearWeight {
    fn load(
        raw: &mut HashMap<String, Array>,
        lora_map: &mut HashMap<String, Vec<LoraOverlay>>,
        prefix: &str,
        group_size: i32,
        quant_bits: i32,
    ) -> Result<Self, VoiceError> {
        let qcfg = Some(QuantConfig {
            group_size,
            bits: quant_bits,
        });
        let inner = Linear::load(raw, prefix, qcfg)?;
        let bias = raw.remove(&format!("{prefix}.bias"));
        let loras = lora_map.remove(prefix).unwrap_or_default();
        Ok(Self { inner, bias, loras })
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        Ok(self
            .inner
            .forward_with_bias_and_loras(x, self.bias.as_ref(), &self.loras)?)
    }
}

/// Normalizes PEFT / MLX `LoRA` tensor keys into `(layer_prefix, is_b)` pairs, accepting both
/// `HuggingFace` PEFT (`base_model.model.thinker.<p>.lora_A.weight`) and compact MLX
/// (`<p>.lora_a` / `<p>.lora_b`) conventions.
fn parse_lora_tensor_key(key: &str) -> Option<(String, bool)> {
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
            return Some((prefix.to_string(), is_b));
        }
    }
    None
}

type LoraOverlayMap = HashMap<String, Vec<LoraOverlay>>;

/// Loads all optional external `LoRA` overlays for a voice pack (`dir/lora.safetensors` plus any
/// sorted `dir/adapters/*.safetensors`, e.g. accent packs, domain packs, and personal on-device
/// MLX `LoRA`) without modifying the base quantized `model.safetensors`.
#[allow(clippy::too_many_lines)]
fn load_lora_overlays(
    dir: &Path,
    base_quant_parity: &str,
    base_vocab_size: usize,
) -> Result<(LoraOverlayMap, Vec<String>), VoiceError> {
    let mut adapter_files: Vec<std::path::PathBuf> = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    if adapter_files.is_empty() {
        return Ok((HashMap::new(), Vec::new()));
    }

    let mut overlays: HashMap<String, Vec<LoraOverlay>> = HashMap::new();
    let mut loaded_names: Vec<String> = Vec::new();
    for path in adapter_files {
        let cfg_path = path.with_extension("json");
        let fallback_cfg = dir.join("lora_config.json");
        let cfg: LoraAdapterConfig = if cfg_path.is_file() {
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
            LoraAdapterConfig::default()
        };
        if let Some(ref expected_qp) = cfg.quant_parity
            && !expected_qp.trim().is_empty()
            && !expected_qp.trim().eq_ignore_ascii_case(base_quant_parity)
        {
            continue;
        }
        if let Some(expected_vocab) = cfg.vocab_size
            && expected_vocab != base_vocab_size
        {
            continue;
        }

        let tensors = Array::load_safetensors(&path)
            .map_err(|e| VoiceError::Mlx(format!("failed loading LoRA {}: {e}", path.display())))?;
        let mut pairs: HashMap<String, (Option<Array>, Option<Array>)> = HashMap::new();
        for (k, v) in tensors {
            if let Some((prefix, is_b)) = parse_lora_tensor_key(&k) {
                let entry = pairs.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some(v);
                } else {
                    entry.0 = Some(v);
                }
            }
        }
        let mut adapter_attached = false;
        for (prefix, (a_opt, b_opt)) in pairs {
            if let (Some(a), Some(b)) = (a_opt, b_opt) {
                let rank = a.shape().first().copied().unwrap_or(1).max(1);
                #[allow(clippy::cast_precision_loss)]
                let scale = cfg.scale.unwrap_or_else(|| match (cfg.alpha, cfg.rank) {
                    (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                    (Some(alpha), None) => alpha / (rank as f32),
                    _ => 1.0,
                });
                let a_t = a
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora A cast failed: {e}")))?
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora A transpose failed: {e}")))?;
                let b_f16 = b
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora B cast failed: {e}")))?;
                let b_scaled = if (scale - 1.0).abs() > 1e-6 {
                    let s_arr = Array::from_f32(scale)
                        .as_dtype(Dtype::Float16)
                        .map_err(|e| VoiceError::Mlx(format!("lora scale cast failed: {e}")))?;
                    b_f16
                        .multiply(&s_arr)
                        .map_err(|e| VoiceError::Mlx(format!("lora B scale failed: {e}")))?
                } else {
                    b_f16
                };
                let b_t_scaled = b_scaled
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora B transpose failed: {e}")))?;
                overlays
                    .entry(prefix)
                    .or_default()
                    .push(LoraOverlay { a_t, b_t_scaled });
                adapter_attached = true;
            }
        }
        if adapter_attached {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_string();
            loaded_names.push(name);
        }
    }
    // Single batched Metal eval across all loaded LoRA overlays (eliminates ~200 serial barriers!).
    let mut lora_arrays: Vec<&Array> = Vec::new();
    for list in overlays.values() {
        for ov in list {
            lora_arrays.push(&ov.a_t);
            lora_arrays.push(&ov.b_t_scaled);
        }
    }
    eval_batch(&lora_arrays)?;
    Ok((overlays, loaded_names))
}

/// Reads the human-readable voice model version stamp (`manifest.json`'s `model_version` or
/// `pack_id@sha8`) and appends any attached external `LoRA` adapter names.
fn resolve_model_version(dir: &Path, lora_names: &[String]) -> String {
    let manifest_path = dir.join("manifest.json");
    let mut base = fs::read_to_string(&manifest_path)
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map_or_else(
            || {
                dir.file_name()
                    .and_then(|n| n.to_str())
                    .unwrap_or("unknown")
                    .to_string()
            },
            |v| {
                if let Some(mv) = v.get("model_version").and_then(|x| x.as_str())
                    && !mv.trim().is_empty()
                {
                    return mv.trim().to_string();
                }
                let pid = v
                    .get("pack_id")
                    .and_then(|x| x.as_str())
                    .unwrap_or("qwen3-asr");
                let sha8 = v
                    .get("files")
                    .and_then(|x| x.as_array())
                    .and_then(|arr| {
                        arr.iter().find(|item| {
                            item.get("name").and_then(|n| n.as_str()) == Some("model.safetensors")
                        })
                    })
                    .and_then(|item| item.get("sha256").and_then(|s| s.as_str()))
                    .map_or("unknown", |s| &s[..s.len().min(8)]);
                format!("{pid}@{sha8}")
            },
        );
    if !lora_names.is_empty() {
        base.push_str("+lora:");
        base.push_str(&lora_names.join(","));
    }
    base
}

#[derive(Debug)]
struct AudioLayer {
    attn_ln_w: Array,
    attn_ln_b: Array,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    out_proj: LinearWeight,
    final_ln_w: Array,
    final_ln_b: Array,
    fc1: LinearWeight,
    fc2: LinearWeight,
}

#[derive(Debug)]
struct DecoderLayer {
    input_ln: Array,
    /// Fused `[q_dim + kv_dim + kv_dim, hidden]` base projection (saves 2 Metal GEMMs/layer).
    qkv_proj: Linear,
    q_loras: Vec<LoraOverlay>,
    k_loras: Vec<LoraOverlay>,
    v_loras: Vec<LoraOverlay>,
    o_proj: LinearWeight,
    q_norm: Array,
    k_norm: Array,
    post_ln: Array,
    /// Fused `[2 * intermediate_size, hidden]` `SwiGLU` projection (saves 1 Metal GEMM/layer).
    gate_up_proj: Linear,
    gate_loras: Vec<LoraOverlay>,
    up_loras: Vec<LoraOverlay>,
    down_proj: LinearWeight,
}

/// Cross-preview incremental streaming cache for a single active utterance.
///
/// Reuses:
/// 1. Finalized 8.0-second `AuT` audio encoder windows (`[n_full * 104, 1024]`) so long dictations
///    never re-encode completed acoustic blocks (auto-invalidated if utterance peak loudness shifts
///    by more than `0.25` log10 units).
/// 2. `LocalAgreement-2` stable decoded prefix token IDs so subsequent streaming previews and final
///    flush prefill agreed tokens in one parallel Metal pass instead of re-decoding them serially
///    one token at a time.
#[derive(Debug, Default)]
pub struct StreamCache {
    cached_full_windows: usize,
    cached_mel_max: f32,
    cached_window_feats: Option<Array>,
    metal_audio_cache: MetalAsrAudioCache,
    last_system_prompt: String,
    prev_out_ids: Vec<i32>,
    stable_prefix_ids: Vec<i32>,
    last_confidence: Option<TranscriptConfidence>,
}

impl StreamCache {
    /// Returns the most recent final-pass Pass-1 token-level confidence summary (`clade:RFC-64`
    /// M3.1).
    #[must_use]
    pub const fn last_confidence(&self) -> Option<&TranscriptConfidence> {
        self.last_confidence.as_ref()
    }

    /// Resets all cached acoustic features and agreed decoder prefix tokens (e.g. after rolling
    /// the active 16-second PCM window).
    pub fn reset(&mut self) {
        self.cached_full_windows = 0;
        self.cached_mel_max = 0.0;
        self.cached_window_feats = None;
        self.metal_audio_cache.reset();
        self.last_system_prompt.clear();
        self.prev_out_ids.clear();
        self.stable_prefix_ids.clear();
        self.last_confidence = None;
    }

    /// Invalidates cached acoustic windows and forced prefix tokens when the PCM timeline changes
    /// (e.g. extreme dead-silence compression), while retaining `prev_out_ids` as a zero-loss
    /// speculative verification draft for final flush.
    pub fn reset_audio_keep_draft(&mut self) {
        self.cached_full_windows = 0;
        self.cached_mel_max = 0.0;
        self.cached_window_feats = None;
        self.metal_audio_cache.reset();
        self.stable_prefix_ids.clear();
    }
}

#[derive(Debug)]
struct MlxAsrInner {
    conv_w: [Array; 3],
    conv_b: [Array; 3],
    conv_out: LinearWeight,
    pos_emb: Array, // [max_source_positions, d_model] f16
    audio_layers: Vec<AudioLayer>,
    ln_post_w: Array,
    ln_post_b: Array,
    proj1: LinearWeight,
    proj2: LinearWeight,
    embed: Embedding,
    decoder_layers: Vec<DecoderLayer>,
    final_norm: Array,
    eagle: Option<EagleDraftHead>,
}

#[derive(Debug)]
enum AsrBackend {
    NativeMetal(Box<Mutex<MetalQwen3Asr>>),
    Mlx(Box<MlxAsrInner>),
}

/// Default max KV length for native Metal 3.1 `Qwen3-ASR` (`~16s` audio `208` tok + prompt +
/// decoded output, generous safety margin for up to `30s` rolling windows).
const METAL_ASR_MAX_KV_SLOTS: usize = 2048;

fn should_use_native_metal_asr(cfg: &VoiceModelConfig, dir: &Path) -> bool {
    if std::env::var("CHIME_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("mlx")) {
        return false;
    }
    let q = &cfg.quantization;
    if q.group_size != 64
        || !matches!(q.audio_bits, 4 | 8)
        || !matches!(q.embed_bits, 4 | 6 | 8)
        || !matches!(q.decoder_bits, 3 | 4 | 8)
    {
        return false;
    }
    // Keep legacy MLX fallback if an optional EAGLE draft head is explicitly mounted.
    let has_eagle = [
        dir.join("eagle_draft_q4.safetensors"),
        dir.join("eagle_draft_fp16.safetensors"),
        dir.join("eagle_draft.safetensors"),
    ]
    .iter()
    .any(|p| p.is_file());
    !has_eagle
}

fn ids_to_u32(ids: &[i32]) -> Vec<u32> {
    ids.iter()
        .map(|&id| u32::try_from(id).unwrap_or(0))
        .collect()
}

/// Complete on-device Apple Silicon `Qwen3-ASR` engine (pure-Rust Mel + `AuT` Encoder + Qwen3
/// Decoder + Tokenizer), running natively on AOT Metal 3.1 (`clade:RFC-67` Stage 3B) by default
/// with `CHIME_BACKEND=mlx` fallback.
#[derive(Debug)]
pub struct Qwen3AsrEngine {
    cfg: VoiceModelConfig,
    mel: WhisperMelExtractor,
    tokenizer: Qwen3Tokenizer,
    backend: AsrBackend,
    active_lora_count: usize,
    model_version: String,
    /// `(language_id, zh_id, none_id, asr_tag_id)` whitelist for normalizing Pass 1 Token 1
    /// (`language <Lang>`). For Chime's Chinese+English IME, the only valid language tokens are
    /// `Chinese` (verified bit-exact on pure English + ZH/EN code-switching) and `None` (silence
    /// detection). Rewriting ANY other language token (`English`, `Arabic`, `Korean`, `Japanese`,
    /// `Russian`, etc.) to `Chinese` structurally eliminates cross-language hallucinations
    /// (`#1257`).
    asr_lang_whitelist: Option<(i32, i32, i32, i32)>,
}

impl Qwen3AsrEngine {
    /// Loads a quantized Chime `Qwen3-ASR` voice pack directory into Metal GPU memory.
    ///
    /// Uses the zero-MLX native Metal 3.1 runtime (`chime-metal`) by default unless
    /// `CHIME_BACKEND=mlx` is explicitly set.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if required files are missing, corrupted, or fail to load on Metal.
    #[allow(clippy::too_many_lines)]
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let cfg_path = dir.join("voice_config.json");
        let cfg_raw = fs::read_to_string(&cfg_path).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot read {}: {e}", cfg_path.display()))
        })?;
        let cfg: VoiceModelConfig = serde_json::from_str(&cfg_raw)
            .map_err(|e| VoiceError::Parse(format!("invalid voice_config.json: {e}")))?;

        let st_path = dir.join("model.safetensors");
        if !st_path.is_file() {
            return Err(VoiceError::InvalidPack(format!(
                "missing {}",
                st_path.display()
            )));
        }

        let mel = WhisperMelExtractor::new()?;
        let tokenizer = Qwen3Tokenizer::from_dir(dir)?;
        let asr_tag_id = tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let asr_lang_whitelist = match (
            tokenizer.encode_plain("language").as_slice(),
            tokenizer.encode_plain(" Chinese").as_slice(),
            tokenizer.encode_plain(" None").as_slice(),
        ) {
            ([lang_id], [zh_id], [none_id]) => Some((*lang_id, *zh_id, *none_id, asr_tag_id)),
            _ => None,
        };

        if should_use_native_metal_asr(&cfg, dir) {
            let metal_asr = MetalQwen3Asr::load_from_dir(dir, METAL_ASR_MAX_KV_SLOTS)?;
            let lora_names = metal_asr.active_lora_names().to_vec();
            let active_lora_count = lora_names.len();
            let model_version = resolve_model_version(dir, &lora_names);
            return Ok(Self {
                cfg,
                mel,
                tokenizer,
                backend: AsrBackend::NativeMetal(Box::new(Mutex::new(metal_asr))),
                active_lora_count,
                model_version,
                asr_lang_whitelist,
            });
        }

        configure_metallib(dir);
        let _ = mlx_rs::memory::set_cache_limit(128 * 1024 * 1024);

        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| VoiceError::Mlx(format!("MLX load_safetensors failed: {e}")))?;
        let gs = cfg.quantization.group_size;
        let abits = cfg.quantization.audio_bits;
        let ebits = cfg.quantization.embed_bits;
        let dbits = cfg.quantization.decoder_bits;
        let base_quant_parity = format!("a{abits}e{ebits}d{dbits}-g{gs}");
        let (mut lora_map, lora_names) =
            load_lora_overlays(dir, &base_quant_parity, cfg.text.vocab_size)?;
        let active_lora_count = lora_names.len();
        let model_version = resolve_model_version(dir, &lora_names);

        let conv_w = [
            take_tensor(&mut raw, "audio_tower.conv2d1.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.weight")?,
        ];
        let conv_b = [
            take_tensor(&mut raw, "audio_tower.conv2d1.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.bias")?,
        ];
        let conv_out =
            LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.conv_out", gs, abits)?;

        let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
        for i in 0..cfg.audio.encoder_layers {
            let p = format!("audio_tower.layers.{i}");
            audio_layers.push(AudioLayer {
                attn_ln_w: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.weight"))?,
                attn_ln_b: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.bias"))?,
                q_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.q_proj"),
                    gs,
                    abits,
                )?,
                k_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.k_proj"),
                    gs,
                    abits,
                )?,
                v_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.v_proj"),
                    gs,
                    abits,
                )?,
                out_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.out_proj"),
                    gs,
                    abits,
                )?,
                final_ln_w: take_tensor(&mut raw, &format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: take_tensor(&mut raw, &format!("{p}.final_layer_norm.bias"))?,
                fc1: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc1"), gs, abits)?,
                fc2: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc2"), gs, abits)?,
            });
        }

        let ln_post_w = take_tensor(&mut raw, "audio_tower.ln_post.weight")?;
        let ln_post_b = take_tensor(&mut raw, "audio_tower.ln_post.bias")?;
        let proj1 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj1", gs, 16)?;
        let proj2 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj2", gs, 16)?;

        let embed = Embedding::load(
            &mut raw,
            "model.embed_tokens",
            Some(QuantConfig {
                group_size: gs,
                bits: ebits,
            }),
        )?;

        let dec_qcfg = Some(QuantConfig {
            group_size: gs,
            bits: dbits,
        });
        let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        for i in 0..cfg.text.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let q_p = format!("{p}.self_attn.q_proj");
            let k_p = format!("{p}.self_attn.k_proj");
            let v_p = format!("{p}.self_attn.v_proj");
            let gate_p = format!("{p}.mlp.gate_proj");
            let up_p = format!("{p}.mlp.up_proj");
            let q_lin = Linear::load(&mut raw, &q_p, dec_qcfg)?;
            let k_lin = Linear::load(&mut raw, &k_p, dec_qcfg)?;
            let v_lin = Linear::load(&mut raw, &v_p, dec_qcfg)?;
            let qkv_proj = Linear::concat_outputs_lazy(&[&q_lin, &k_lin, &v_lin])?;
            let gate_lin = Linear::load(&mut raw, &gate_p, dec_qcfg)?;
            let up_lin = Linear::load(&mut raw, &up_p, dec_qcfg)?;
            let gate_up_proj = Linear::concat_outputs_lazy(&[&gate_lin, &up_lin])?;
            decoder_layers.push(DecoderLayer {
                input_ln: take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?,
                qkv_proj,
                q_loras: lora_map.remove(&q_p).unwrap_or_default(),
                k_loras: lora_map.remove(&k_p).unwrap_or_default(),
                v_loras: lora_map.remove(&v_p).unwrap_or_default(),
                o_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.o_proj"),
                    gs,
                    dbits,
                )?,
                q_norm: take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?,
                post_ln: take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?,
                gate_up_proj,
                gate_loras: lora_map.remove(&gate_p).unwrap_or_default(),
                up_loras: lora_map.remove(&up_p).unwrap_or_default(),
                down_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.mlp.down_proj"),
                    gs,
                    dbits,
                )?,
            });
        }
        // Single batched Metal eval materializes all fused QKV + GateUp tensors across 28 layers!
        let mut fused_arrays: Vec<&Array> = Vec::with_capacity(decoder_layers.len() * 6);
        for layer in &decoder_layers {
            layer.qkv_proj.collect_arrays(&mut fused_arrays);
            layer.gate_up_proj.collect_arrays(&mut fused_arrays);
        }
        eval_batch(&fused_arrays)?;
        let final_norm = take_tensor(&mut raw, "model.norm.weight")?;

        let pos_emb = build_sinusoidal_pos_emb(cfg.audio.max_source_positions, cfg.audio.d_model)?;

        let eagle = load_optional_eagle_draft(dir, &cfg)?;

        Ok(Self {
            cfg,
            mel,
            tokenizer,
            backend: AsrBackend::Mlx(Box::new(MlxAsrInner {
                conv_w,
                conv_b,
                conv_out,
                pos_emb,
                audio_layers,
                ln_post_w,
                ln_post_b,
                proj1,
                proj2,
                embed,
                decoder_layers,
                final_norm,
                eagle,
            })),
            active_lora_count,
            model_version,
            asr_lang_whitelist,
        })
    }

    fn mlx(&self) -> Result<&MlxAsrInner, VoiceError> {
        match &self.backend {
            AsrBackend::Mlx(inner) => Ok(inner),
            AsrBackend::NativeMetal(_) => Err(VoiceError::Mlx(
                "internal error: MLX backend method called on NativeMetal ASR engine".into(),
            )),
        }
    }

    /// Returns `true` when running on the zero-MLX native Metal 3.1 runtime (`chime-metal`).
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        matches!(self.backend, AsrBackend::NativeMetal(_))
    }

    /// Releases transient GPU scratch buffers & KV pool between idle periods.
    pub fn trim_memory(&self) {
        match &self.backend {
            AsrBackend::NativeMetal(m) => {
                if let Ok(mut guard) = m.lock() {
                    guard.trim_memory();
                }
            }
            AsrBackend::Mlx(_) => {
                let _ = mlx_rs::memory::clear_cache();
            }
        }
    }

    /// Returns `true` when an optional 1L/2L `EAGLE-3` speculative draft head is mounted.
    #[must_use]
    pub const fn has_eagle_drafter(&self) -> bool {
        match &self.backend {
            AsrBackend::NativeMetal(_) => false,
            AsrBackend::Mlx(inner) => inner.eagle.is_some(),
        }
    }

    /// Returns the loaded voice pack version stamp (e.g. `wave9-a8e8d4@fb1977f5`, plus any active
    /// external `LoRA` adapters) for flight-recorder provenance logging.
    #[must_use]
    pub fn model_version(&self) -> &str {
        &self.model_version
    }

    /// Returns the number of external pluggable MLX `LoRA` adapters (`lora.safetensors` and
    /// `adapters/*.safetensors`) currently attached on top of the immutable quantized base pack.
    #[must_use]
    pub const fn active_lora_count(&self) -> usize {
        self.active_lora_count
    }

    /// Returns `true` when this voice pack natively supports end-to-end `mode: written`
    /// spoken-to-written prose conditioning via `system_prompt`.
    #[must_use]
    pub const fn supports_written_style(&self) -> bool {
        self.cfg.supports_written_style
    }

    /// Returns `true` when this voice pack natively supports two-pass `mode: deliver` pure-text
    /// global delivery (`[APPEND]`/`[REWRITE]`/`[NOOP]`) on the resident 28-layer Qwen3 decoder.
    #[must_use]
    pub const fn supports_deliver_mode(&self) -> bool {
        self.cfg.supports_deliver_mode
    }

    /// Runs a tiny 1-token forward pass to pre-compile Metal GPU pipelines right after loading
    /// while the user is speaking their first syllable, eliminating first-utterance cold jitter.
    pub fn warmup(&self) {
        let silence = vec![0.0_f32; 3200]; // 0.2s
        match &self.backend {
            AsrBackend::NativeMetal(m) => {
                let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(&silence);
                if feat_len > 0
                    && let Ok(mut guard) = m.lock()
                    && let Ok((feats, seq_len)) =
                        guard.encode_audio_f32(&mel_f32, feat_len, mel_max, None)
                {
                    let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts("");
                    let p_u32 = ids_to_u32(&prefix_ids);
                    let s_u32 = ids_to_u32(&suffix_ids);
                    let _ = guard.prefill_prompt_and_audio(
                        &p_u32,
                        &feats,
                        seq_len,
                        &s_u32,
                        &[],
                        &[],
                        false,
                    );
                }
            }
            AsrBackend::Mlx(_) => {
                if let Ok(mel) = self.mel.extract(&silence)
                    && let Ok(feats) = self.encode_audio(&mel)
                {
                    let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts("");
                    let _ = self.decode_greedy(&prefix_ids, &feats, &suffix_ids, 2);
                }
            }
        }
        if self.supports_deliver_mode() {
            // Pre-compile the fixed `L = 8` (`qmv` warp-aligned) Prompt-Lookup Speculative
            // Verification Metal kernel so the very first Pass 2 `deliver_text` and Pass 1 final
            // flush have zero JIT stall.
            let _ = self.deliver_text("mode: deliver", "测试一下语音输入速度。", 20);
        }
    }

    /// Transcribes `16 kHz` mono `f32` PCM into UTF-8 text (with native punctuation and ITN).
    ///
    /// Optional `system_prompt` injects personal entities / domain terms / recent context for
    /// biasing without altering model weights.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            return Ok(String::new());
        }
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);
        let (mut out_ids, mut hit_loop) = match &self.backend {
            AsrBackend::NativeMetal(m) => {
                let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(pcm_16k);
                let mut guard = m
                    .lock()
                    .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
                let (audio_feats, audio_len) =
                    guard.encode_audio_f32(&mel_f32, feat_len, mel_max, None)?;
                let (mut ids, _lps, mut lp_hit, _) = self.decode_metal_with_prefix_inner(
                    &mut guard,
                    &prefix_ids,
                    &audio_feats,
                    audio_len,
                    &suffix_ids,
                    &[],
                    &[],
                    max_tokens,
                    None,
                    false,
                    None,
                )?;
                let raw_check = self.tokenizer.decode_raw(&ids);
                let (_, text_check) = parse_asr_output(&raw_check);
                if !system_prompt.is_empty()
                    && (is_suspicious_asr_output(&ids, lp_hit, asr_tag_id, pcm_16k.len())
                        || is_pass1_prompt_echo(&text_check, system_prompt))
                {
                    let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
                    let (retry_ids, _, retry_loop, _) = self.decode_metal_with_prefix_inner(
                        &mut guard,
                        &empty_prefix,
                        &audio_feats,
                        audio_len,
                        &empty_suffix,
                        &[],
                        &[],
                        max_tokens,
                        None,
                        false,
                        None,
                    )?;
                    ids = retry_ids;
                    lp_hit = retry_loop;
                }
                (ids, lp_hit)
            }
            AsrBackend::Mlx(_) => {
                let mel = self.mel.extract(pcm_16k)?;
                let audio_feats = self.encode_audio(&mel)?;
                let (mut ids, mut lp_hit) =
                    self.decode_greedy(&prefix_ids, &audio_feats, &suffix_ids, max_tokens)?;
                let raw_check = self.tokenizer.decode_raw(&ids);
                let (_, text_check) = parse_asr_output(&raw_check);
                if !system_prompt.is_empty()
                    && (is_suspicious_asr_output(&ids, lp_hit, asr_tag_id, pcm_16k.len())
                        || is_pass1_prompt_echo(&text_check, system_prompt))
                {
                    let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
                    let (retry_ids, retry_loop) =
                        self.decode_greedy(&empty_prefix, &audio_feats, &empty_suffix, max_tokens)?;
                    ids = retry_ids;
                    lp_hit = retry_loop;
                }
                (ids, lp_hit)
            }
        };
        let _ = (&mut out_ids, &mut hit_loop);
        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(text)
    }

    /// Runs Pass 2 (`mode: deliver`) pure text-to-text global delivery directly on the resident
    /// 28-layer Qwen3 decoder (skipping `audio_tower`, zero extra memory).
    ///
    /// Uses zero-weight *Prompt-Lookup Speculative Decoding* over the tokenized `(prev, draft)`
    /// source span: every forward pass verifies up to `K = 6` contiguous copied draft tokens in
    /// one Metal memory-bandwidth read with O(1) `KvCache` rewind, yielding 100% bit-exact greedy
    /// equivalence at `2x-3.5x` lower latency.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn deliver_text(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, true)
    }

    /// Standard autoregressive greedy Pass 2 delivery (reference baseline for bit-exactness and
    /// speedup verification against [`Self::deliver_text`]).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn deliver_text_greedy(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
    ) -> Result<String, VoiceError> {
        self.deliver_text_inner(system_prompt, user_text, max_tokens, false)
    }

    fn deliver_text_inner(
        &self,
        system_prompt: &str,
        user_text: &str,
        max_tokens: usize,
        speculative: bool,
    ) -> Result<String, VoiceError> {
        if user_text.trim().is_empty() {
            return Ok(String::new());
        }
        let prompt_ids = self
            .tokenizer
            .build_chat_prompt_ids(system_prompt, user_text);
        let (out_ids, _hit_loop) = match &self.backend {
            AsrBackend::NativeMetal(m) => {
                let mut guard = m
                    .lock()
                    .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
                let p_u32 = ids_to_u32(&prompt_ids);
                if speculative {
                    let draft_ids = self.tokenizer.encode_plain(user_text);
                    let prev_ids = system_prompt
                        .lines()
                        .find_map(|ln| ln.strip_prefix("prev:"))
                        .map_or_default(|p| self.tokenizer.encode_plain(p.trim()));
                    self.decode_metal_speculative_text(
                        &mut guard, &p_u32, &prev_ids, &draft_ids, max_tokens,
                    )?
                } else {
                    self.decode_metal_greedy_text(&mut guard, &p_u32, max_tokens)?
                }
            }
            AsrBackend::Mlx(mlx) => {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let p_arr = Array::from_slice(&prompt_ids, &[prompt_ids.len() as i32]);
                let p_emb = mlx.embed.lookup_ids(&p_arr)?;
                let cs = p_emb.shape();
                let x = p_emb
                    .reshape(&[1, cs[0], cs[1]])
                    .map_err(|e| VoiceError::Mlx(format!("deliver prompt reshape failed: {e}")))?;
                if speculative {
                    let draft_ids = self.tokenizer.encode_plain(user_text);
                    let prev_ids = system_prompt
                        .lines()
                        .find_map(|ln| ln.strip_prefix("prev:"))
                        .map_or_default(|p| self.tokenizer.encode_plain(p.trim()));
                    self.decode_speculative_from_embeds(&x, &prev_ids, &draft_ids, max_tokens)?
                } else {
                    self.decode_greedy_from_embeds(&x, &[], max_tokens)?
                }
            }
        };
        Ok(self.tokenizer.decode_raw(&out_ids).trim().to_string())
    }

    /// Incremental streaming transcription backed by [`StreamCache`]:
    /// - Reuses cached 8.0-second completed `AuT` audio windows when peak loudness is stable.
    /// - Prefills `LocalAgreement-2` stable prefix tokens in ONE parallel Metal pass instead of
    ///   re-decoding them serially, reducing long-utterance preview and final-flush latency by
    ///   `3x-5x` while preserving full context on the trailing window.
    /// - Automatically detects multi-token repetition loops or implausible token/sec prompt-echo
    ///   hallucinations, purging any poisoned `stable_prefix_ids` and retrying cleanly.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe_streaming(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
    ) -> Result<String, VoiceError> {
        Ok(self
            .transcribe_streaming_cancellable(
                pcm_16k,
                system_prompt,
                max_tokens,
                cache,
                is_final,
                None,
            )?
            .unwrap_or_default())
    }

    /// Returns the loaded `Qwen3Tokenizer` (used for preflight token-budget estimation and hotword
    /// prefix trie construction).
    #[must_use]
    pub const fn tokenizer(&self) -> &Qwen3Tokenizer {
        &self.tokenizer
    }

    /// Cancellable variant of [`Self::transcribe_streaming`]: returns `Ok(None)` immediately when
    /// `cancel` fires (e.g. key-up `HostMsg::Flush` arriving mid-preview), leaving `cache`
    /// uncorrupted so finalization starts with zero stale-preview wait.
    ///
    /// On `is_final == true`, also runs mathematically bit-exact speculative prefix verification
    /// over `cache.prev_out_ids[forced_len..]` in parallel Metal batches (`L = 16` / `L = 32`),
    /// eliminating serial re-decoding of the trailing preview window with zero accuracy loss.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    pub fn transcribe_streaming_cancellable(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        self.transcribe_streaming_with_hotwords(
            pcm_16k,
            system_prompt,
            &[],
            max_tokens,
            cache,
            is_final,
            cancel,
        )
    }

    /// Final-pass hotword-trie-biased & confidence-retaining variant of
    /// [`Self::transcribe_streaming_cancellable`] (`clade:RFC-64` M3.1 & M3.2).
    ///
    /// - Builds a decoding-time [`HotwordBiasTrie`] over `hotword_terms` ONLY when `is_final ==
    ///   true` (never on live previews), applying bounded additive logit boosts without touching
    ///   the system prompt.
    /// - Retains exact per-token chosen log-probabilities in `cache.last_confidence()`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if inference fails.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    pub fn transcribe_streaming_with_hotwords(
        &self,
        pcm_16k: &[f32],
        system_prompt: &str,
        hotword_terms: &[String],
        max_tokens: usize,
        cache: &mut StreamCache,
        is_final: bool,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Option<String>, VoiceError> {
        if !has_speech_energy(pcm_16k) {
            cache.last_confidence = None;
            return Ok(Some(String::new()));
        }
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        if cache.last_system_prompt != system_prompt {
            cache.reset();
            system_prompt.clone_into(&mut cache.last_system_prompt);
        }

        if let AsrBackend::NativeMetal(m) = &self.backend {
            let (mel_f32, feat_len, mel_max) = self.mel.extract_f32_with_max(pcm_16k);
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(None);
            }
            let mut guard = m
                .lock()
                .map_err(|_| VoiceError::Mlx("native Metal ASR mutex poisoned".into()))?;
            let (audio_feats, audio_len) = guard.encode_audio_f32(
                &mel_f32,
                feat_len,
                mel_max,
                Some(&mut cache.metal_audio_cache),
            )?;
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(None);
            }
            let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
            let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);

            let trie_owned = if is_final && !hotword_terms.is_empty() {
                let t = HotwordBiasTrie::build(
                    hotword_terms,
                    &self.tokenizer,
                    HotwordTrieConfig::default(),
                );
                (!t.is_empty()).then_some(t)
            } else {
                None
            };
            let hotword_trie = trie_owned.as_ref();

            let forced_len = if is_final {
                0
            } else {
                cache.stable_prefix_ids.len()
            };
            let had_forced_prefix = forced_len > 0;
            let forced_prefix = &cache.stable_prefix_ids[..forced_len];
            let decode_budget = max_tokens.saturating_sub(forced_prefix.len()).max(24);
            let verify_draft: &[i32] = if is_final && !cache.prev_out_ids.is_empty() {
                &cache.prev_out_ids
            } else if !is_final && cache.prev_out_ids.len() > forced_len + 1 {
                let tail_end = cache.prev_out_ids.len().saturating_sub(1);
                &cache.prev_out_ids[forced_len..tail_end]
            } else {
                &[]
            };

            let (mut out_ids, mut out_lps, mut hit_loop, cancelled) = self
                .decode_metal_with_prefix_inner(
                    &mut guard,
                    &prefix_ids,
                    &audio_feats,
                    audio_len,
                    &suffix_ids,
                    forced_prefix,
                    verify_draft,
                    decode_budget,
                    cancel,
                    is_final,
                    hotword_trie,
                )?;
            if cancelled {
                return Ok(None);
            }
            let is_echo = |ids: &[i32]| -> bool {
                if system_prompt.is_empty() {
                    return false;
                }
                let raw = self.tokenizer.decode_raw(ids);
                let (_, txt) = parse_asr_output(&raw);
                is_pass1_prompt_echo(&txt, system_prompt)
            };
            let mut suspicious =
                is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                    || is_echo(&out_ids);

            if suspicious && had_forced_prefix {
                cache.stable_prefix_ids.clear();
                cache.prev_out_ids.clear();
                let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_metal_with_prefix_inner(
                    &mut guard,
                    &prefix_ids,
                    &audio_feats,
                    audio_len,
                    &suffix_ids,
                    &[],
                    &[],
                    max_tokens,
                    cancel,
                    is_final,
                    hotword_trie,
                )?;
                if r_cancelled {
                    return Ok(None);
                }
                out_ids = r_ids;
                out_lps = r_lps;
                hit_loop = r_loop;
                suspicious =
                    is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                        || is_echo(&out_ids);
            }

            if suspicious && (!system_prompt.is_empty() || hotword_trie.is_some()) {
                cache.stable_prefix_ids.clear();
                cache.prev_out_ids.clear();
                let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
                let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_metal_with_prefix_inner(
                    &mut guard,
                    &empty_prefix,
                    &audio_feats,
                    audio_len,
                    &empty_suffix,
                    &[],
                    &[],
                    max_tokens,
                    cancel,
                    is_final,
                    None,
                )?;
                if r_cancelled {
                    return Ok(None);
                }
                out_ids = r_ids;
                out_lps = r_lps;
                hit_loop = r_loop;
                suspicious =
                    is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
            }

            if is_final {
                let content_start = out_ids
                    .iter()
                    .position(|&id| id == asr_tag_id)
                    .map_or(0, |pos| pos + 1);
                let content_lps = if content_start < out_lps.len() {
                    out_lps[content_start..].to_vec()
                } else {
                    Vec::new()
                };
                cache.last_confidence = Some(TranscriptConfidence::from_logprobs(content_lps));
            }

            if !is_final {
                if suspicious {
                    cache.stable_prefix_ids.clear();
                    cache.prev_out_ids.clear();
                } else {
                    const MIN_STABLE_LOCK_SAMPLES: usize = 16_000;
                    if pcm_16k.len() >= MIN_STABLE_LOCK_SAMPLES {
                        let lcp = longest_common_prefix(&cache.prev_out_ids, &out_ids);
                        if let Some(tag_pos) =
                            out_ids[..lcp].iter().position(|&id| id == asr_tag_id)
                        {
                            const TAIL_SAFETY_MARGIN: usize = 6;
                            let candidate_stable = lcp.saturating_sub(TAIL_SAFETY_MARGIN);
                            if candidate_stable > cache.stable_prefix_ids.len()
                                && candidate_stable > tag_pos + 1
                            {
                                cache.stable_prefix_ids = out_ids[..candidate_stable].to_vec();
                            }
                        }
                    }
                    cache.prev_out_ids.clone_from(&out_ids);
                }
            }

            let raw = self.tokenizer.decode_raw(&out_ids);
            let (_lang, text) = parse_asr_output(&raw);
            return Ok(Some(text));
        }

        let (mel, mel_max) = self.mel.extract_with_max(pcm_16k)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let audio_feats = self.encode_audio_cached(&mel, mel_max, cache)?;
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(None);
        }
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let (prefix_ids, suffix_ids) = self.tokenizer.build_asr_prompt_parts(system_prompt);

        let trie_owned = if is_final && !hotword_terms.is_empty() {
            let t = HotwordBiasTrie::build(
                hotword_terms,
                &self.tokenizer,
                HotwordTrieConfig::default(),
            );
            (!t.is_empty()).then_some(t)
        } else {
            None
        };
        let hotword_trie = trie_owned.as_ref();

        // On live preview (`is_final == false`), LocalAgreement-2 `stable_prefix_ids` accelerates
        // responsiveness. On final flush (`is_final == true`), NEVER teacher-force unverified
        // mid-speech preview tokens (`forced_len = 0`) — instead pass the entire `prev_out_ids`
        // through lossless parallel `PreviewVerifyDrafter` (`verify_draft`). This runs in the same
        // single parallel Metal verification pass on the happy path (~60 ms) while mathematically
        // guaranteeing 100% bit-exactness with cold full-audio decoding whenever a mid-speech
        // pause hallucinated or misheard a boundary syllable (#470, #473).
        let forced_len = if is_final {
            0
        } else {
            cache.stable_prefix_ids.len()
        };
        let had_forced_prefix = forced_len > 0;
        let forced_prefix = &cache.stable_prefix_ids[..forced_len];
        let decode_budget = max_tokens.saturating_sub(forced_prefix.len()).max(24);
        // On final flush, speculatively verify the entire latest streaming preview in parallel
        // Metal batches instead of blindly forcing `stable_prefix_ids` — guaranteed 100% bit-exact
        // with full-audio cold greedy decoding.
        // On live preview (`is_final == false`), speculatively verify the un-locked tail
        // (`forced_len..prev_len-1`) in ONE parallel pass instead of decoding those 5–6 tokens
        // 1-by-1 on every preview tick (~40% faster 1.7B live streaming with bit-exact output).
        let verify_draft: &[i32] = if is_final && !cache.prev_out_ids.is_empty() {
            &cache.prev_out_ids
        } else if !is_final && cache.prev_out_ids.len() > forced_len + 1 {
            let tail_end = cache.prev_out_ids.len().saturating_sub(1);
            &cache.prev_out_ids[forced_len..tail_end]
        } else {
            &[]
        };

        let (mut out_ids, mut out_lps, mut hit_loop, cancelled) = self
            .decode_greedy_with_prefix_inner(
                &prefix_ids,
                &audio_feats,
                &suffix_ids,
                forced_prefix,
                verify_draft,
                decode_budget,
                cancel,
                is_final,
                hotword_trie,
            )?;
        if cancelled {
            return Ok(None);
        }
        let is_echo = |ids: &[i32]| -> bool {
            if system_prompt.is_empty() {
                return false;
            }
            let raw = self.tokenizer.decode_raw(ids);
            let (_, txt) = parse_asr_output(&raw);
            is_pass1_prompt_echo(&txt, system_prompt)
        };
        let mut suspicious =
            is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                || is_echo(&out_ids);

        // Recovery 1: if a repetition loop or abnormal token/sec hallucination occurs with a
        // cached prefix, purge `stable_prefix_ids` and re-decode cleanly from scratch.
        if suspicious && had_forced_prefix {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_greedy_with_prefix_inner(
                &prefix_ids,
                &audio_feats,
                &suffix_ids,
                &[],
                &[],
                max_tokens,
                cancel,
                is_final,
                hotword_trie,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            out_lps = r_lps;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len())
                || is_echo(&out_ids);
        }

        // Recovery 2: if prompt-echo / loop still persists (e.g. quiet onset with bias prompt),
        // retry with an empty system prompt and no hotword bias so the decoder attends purely to
        // acoustics.
        if suspicious && (!system_prompt.is_empty() || hotword_trie.is_some()) {
            cache.stable_prefix_ids.clear();
            cache.prev_out_ids.clear();
            let (empty_prefix, empty_suffix) = self.tokenizer.build_asr_prompt_parts("");
            let (r_ids, r_lps, r_loop, r_cancelled) = self.decode_greedy_with_prefix_inner(
                &empty_prefix,
                &audio_feats,
                &empty_suffix,
                &[],
                &[],
                max_tokens,
                cancel,
                is_final,
                None,
            )?;
            if r_cancelled {
                return Ok(None);
            }
            out_ids = r_ids;
            out_lps = r_lps;
            hit_loop = r_loop;
            suspicious = is_suspicious_asr_output(&out_ids, hit_loop, asr_tag_id, pcm_16k.len());
        }

        if is_final {
            let content_start = out_ids
                .iter()
                .position(|&id| id == asr_tag_id)
                .map_or(0, |pos| pos + 1);
            let content_lps = if content_start < out_lps.len() {
                out_lps[content_start..].to_vec()
            } else {
                Vec::new()
            };
            cache.last_confidence = Some(TranscriptConfidence::from_logprobs(content_lps));
        }

        // Never freeze `LocalAgreement-2` prefix tokens during the first 1.0 s of audio onset or
        // whenever output is flagged as suspicious/looping.
        if !is_final {
            if suspicious {
                cache.stable_prefix_ids.clear();
                cache.prev_out_ids.clear();
            } else {
                const MIN_STABLE_LOCK_SAMPLES: usize = 16_000;
                if pcm_16k.len() >= MIN_STABLE_LOCK_SAMPLES {
                    let lcp = longest_common_prefix(&cache.prev_out_ids, &out_ids);
                    if let Some(tag_pos) = out_ids[..lcp].iter().position(|&id| id == asr_tag_id) {
                        const TAIL_SAFETY_MARGIN: usize = 6;
                        let candidate_stable = lcp.saturating_sub(TAIL_SAFETY_MARGIN);
                        if candidate_stable > cache.stable_prefix_ids.len()
                            && candidate_stable > tag_pos + 1
                        {
                            cache.stable_prefix_ids = out_ids[..candidate_stable].to_vec();
                        }
                    }
                }
                cache.prev_out_ids.clone_from(&out_ids);
            }
        }

        let raw = self.tokenizer.decode_raw(&out_ids);
        let (_lang, text) = parse_asr_output(&raw);
        Ok(Some(text))
    }

    fn encode_audio_cached(
        &self,
        mel: &Array,
        mel_max: f32,
        cache: &mut StreamCache,
    ) -> Result<Array, VoiceError> {
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        let win_mel = self.cfg.audio.n_window_infer;
        let chunk_size = self.cfg.audio.n_window * 2;
        let win_cnn = feat_out_len(chunk_size) * (win_mel / chunk_size).max(1);
        let completed_windows = feat_len.saturating_sub(2) / win_mel;

        if completed_windows == 0 {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
            return self.encode_audio(mel);
        }

        if cache.cached_full_windows > completed_windows
            || (cache.cached_full_windows > 0 && (mel_max - cache.cached_mel_max).abs() > 0.05)
        {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
        }

        if cache.cached_full_windows > 0
            && let Some(cached_feats) = cache.cached_window_feats.as_ref()
        {
            let start_mel = cache.cached_full_windows * win_mel;
            if start_mel < feat_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let tail_mel = mel
                    .try_index((.., (start_mel as i32)..))
                    .map_err(|e| VoiceError::Mlx(format!("tail mel slice failed: {e}")))?;
                let tail_feats = self.encode_audio(&tail_mel)?;
                let full_feats = concatenate(&[cached_feats, &tail_feats], 0).map_err(|e| {
                    VoiceError::Mlx(format!("concat cached audio feats failed: {e}"))
                })?;
                if completed_windows > cache.cached_full_windows {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let keep_rows = (completed_windows * win_cnn) as i32;
                    let prefix = full_feats
                        .try_index((..keep_rows, ..))
                        .map_err(|e| VoiceError::Mlx(format!("slice cached prefix failed: {e}")))?;
                    eval([&prefix])
                        .map_err(|e| VoiceError::Mlx(format!("eval cached prefix failed: {e}")))?;
                    cache.cached_window_feats = Some(prefix);
                    cache.cached_full_windows = completed_windows;
                    cache.cached_mel_max = mel_max;
                }
                return Ok(full_feats);
            }
            return Ok(cached_feats.clone());
        }

        let full_feats = self.encode_audio(mel)?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let keep_rows = (completed_windows * win_cnn) as i32;
        if full_feats.shape()[0] >= keep_rows {
            let prefix = full_feats
                .try_index((..keep_rows, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice initial cached prefix failed: {e}")))?;
            eval([&prefix])
                .map_err(|e| VoiceError::Mlx(format!("eval initial cached prefix failed: {e}")))?;
            cache.cached_window_feats = Some(prefix);
            cache.cached_full_windows = completed_windows;
            cache.cached_mel_max = mel_max;
        }
        Ok(full_feats)
    }

    fn run_audio_encoder_block(
        &self,
        input: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, VoiceError> {
        let shape = input.shape();
        let (batch_i32, seq_i32, d_model_i32) = (shape[0], shape[1], shape[2]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads_i32 = self.cfg.audio.encoder_attention_heads as i32;
        let head_dim_i32 = d_model_i32 / n_heads_i32;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = (head_dim_i32 as f32).powf(-0.5);

        let mlx = self.mlx()?;
        let mut h = input.clone();
        for layer in &mlx.audio_layers {
            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.attn_ln_w), Some(&layer.attn_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio attn layernorm failed: {e}")))?;
            let q = layer
                .q_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio q reshape failed: {e}")))?;
            let k = layer
                .k_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio k reshape failed: {e}")))?;
            let v = layer
                .v_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio v reshape failed: {e}")))?;

            let attn = scaled_dot_product_attention(
                &q,
                &k,
                &v,
                attn_scale,
                mask.map(ScaledDotProductAttentionMask::Array),
                None,
            )
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .and_then(|a| a.reshape(&[batch_i32, seq_i32, d_model_i32]))
            .map_err(|e| VoiceError::Mlx(format!("audio sdpa failed: {e}")))?;
            let attn_out = layer.out_proj.forward(&attn)?;
            h = res
                .add(&attn_out)
                .map_err(|e| VoiceError::Mlx(format!("audio attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.final_ln_w), Some(&layer.final_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn layernorm failed: {e}")))?;
            let ff1 = gelu(layer.fc1.forward(&hn)?)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn gelu failed: {e}")))?;
            let ff2 = layer.fc2.forward(&ff1)?;
            h = res
                .add(&ff2)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn residual failed: {e}")))?;
        }

        let h2d = h
            .reshape(&[batch_i32 * seq_i32, d_model_i32])
            .map_err(|e| VoiceError::Mlx(format!("audio unbatch failed: {e}")))?;
        let post = layer_norm(&h2d, Some(&mlx.ln_post_w), Some(&mlx.ln_post_b), 1e-5)
            .map_err(|e| VoiceError::Mlx(format!("audio ln_post failed: {e}")))?;
        let p1 = gelu(mlx.proj1.forward(&post)?)
            .map_err(|e| VoiceError::Mlx(format!("audio proj1 gelu failed: {e}")))?;
        mlx.proj2.forward(&p1)
    }

    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn encode_audio(&self, mel: &Array) -> Result<Array, VoiceError> {
        // mel shape: [128, T]
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        if feat_len == 0 {
            return Err(VoiceError::Mlx("empty mel spectrogram".into()));
        }
        let chunk_size = self.cfg.audio.n_window * 2; // 100
        let num_chunks = feat_len.div_ceil(chunk_size);
        let max_chunk_len = if num_chunks > 1 { chunk_size } else { feat_len };

        let mut chunk_lens = Vec::with_capacity(num_chunks);
        let mut padded_chunks = Vec::with_capacity(num_chunks);
        for j in 0..num_chunks {
            let start = j * chunk_size;
            let end = (start + chunk_size).min(feat_len);
            let clen = end - start;
            chunk_lens.push(clen);
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mut slice = mel
                .try_index((.., (start as i32)..(end as i32)))
                .map_err(|e| VoiceError::Mlx(format!("mel chunk slice failed: {e}")))?;
            if clen < max_chunk_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let pad_right = (max_chunk_len - clen) as i32;
                let widths: &[(i32, i32)] = &[(0, 0), (0, pad_right)];
                slice = pad(&slice, widths, None, None)
                    .map_err(|e| VoiceError::Mlx(format!("mel chunk pad failed: {e}")))?;
            }
            padded_chunks.push(slice);
        }

        let chunk_refs: Vec<&Array> = padded_chunks.iter().collect();
        let stacked = stack(&chunk_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("stack mel chunks failed: {e}")))?;
        let s = stacked.shape();
        let mut x = stacked
            .reshape(&[s[0], s[1], s[2], 1])
            .and_then(|a| a.as_dtype(Dtype::Float16))
            .map_err(|e| VoiceError::Mlx(format!("mel reshape/cast failed: {e}")))?;

        let mlx = self.mlx()?;
        for ci in 0..3 {
            x = conv2d(&x, &mlx.conv_w[ci], Some((2, 2)), Some((1, 1)), None, None)
                .and_then(|a| a.add(&mlx.conv_b[ci]))
                .and_then(|a| gelu(&a))
                .map_err(|e| VoiceError::Mlx(format!("audio conv2d{} failed: {e}", ci + 1)))?;
        }

        let xs = x.shape();
        let (b, f, t, c) = (xs[0], xs[1], xs[2], xs[3]);
        x = x
            .transpose_axes(&[0, 2, 3, 1])
            .and_then(|a| a.reshape(&[b, t, c * f]))
            .map_err(|e| VoiceError::Mlx(format!("audio conv reshape failed: {e}")))?;
        x = mlx.conv_out.forward(&x)?;

        let pe_slice = mlx
            .pos_emb
            .try_index((..t, ..))
            .and_then(|a| a.reshape(&[1, t, a.shape()[1]]))
            .map_err(|e| VoiceError::Mlx(format!("pos_emb slice failed: {e}")))?;
        x = x
            .add(&pe_slice)
            .map_err(|e| VoiceError::Mlx(format!("pos_emb add failed: {e}")))?;

        let valid_lens: Vec<usize> = chunk_lens.iter().map(|&cl| feat_out_len(cl)).collect();
        let mut hidden_parts = Vec::with_capacity(valid_lens.len());
        for (idx, &vlen) in valid_lens.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let part = x
                .try_index((idx as i32, ..(vlen as i32), ..))
                .map_err(|e| VoiceError::Mlx(format!("slice valid cnn frames failed: {e}")))?;
            hidden_parts.push(part);
        }
        let part_refs: Vec<&Array> = hidden_parts.iter().collect();
        let hidden = concatenate(&part_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("concat valid cnn frames failed: {e}")))?;

        let seq_len = usize::try_from(hidden.shape()[0]).unwrap_or(0);
        let max_len_cnn = valid_lens.iter().copied().max().unwrap_or(1);
        let win_cnn = max_len_cnn * (self.cfg.audio.n_window_infer / chunk_size).max(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let d_model_i32 = self.cfg.audio.d_model as i32;

        // Every AuT attention window (`win_cnn` = 104 frames = 8.0 s) is strictly block-diagonal
        // with zero cross-window interaction. Batching ALL windows into a single `[n_win, win_cnn,
        // d_model]` pass reads the 18-layer weights from unified RAM once instead of twice, with a
        // tiny `[n_win, 1, 1, win_cnn]` key mask only when the final window is padded.
        if seq_len <= win_cnn {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let batched = hidden
                .reshape(&[1, seq_len as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio single-window reshape failed: {e}")))?;
            return self.run_audio_encoder_block(&batched, None);
        }

        let n_win = seq_len.div_ceil(win_cnn);
        let padded_len = n_win * win_cnn;
        let pad_frames = padded_len - seq_len;

        let (batched, key_mask) = if pad_frames == 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = hidden
                .reshape(&[n_win as i32, win_cnn as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio windows reshape failed: {e}")))?;
            (b, None)
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let widths: &[(i32, i32)] = &[(0, pad_frames as i32), (0, 0)];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = pad(&hidden, widths, None, None)
                .and_then(|a| a.reshape(&[n_win as i32, win_cnn as i32, d_model_i32]))
                .map_err(|e| VoiceError::Mlx(format!("audio windows pad failed: {e}")))?;

            let mut mask_data = vec![0.0_f32; n_win * win_cnn];
            let valid_tail = win_cnn - pad_frames;
            let tail_off = (n_win - 1) * win_cnn;
            for c in valid_tail..win_cnn {
                mask_data[tail_off + c] = -1e4;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mask_arr = Array::from_slice(&mask_data, &[n_win as i32, 1, 1, win_cnn as i32])
                .as_dtype(Dtype::Float16)
                .map_err(|e| VoiceError::Mlx(format!("audio key mask cast failed: {e}")))?;
            (b, Some(mask_arr))
        };

        let out = self.run_audio_encoder_block(&batched, key_mask.as_ref())?;
        if pad_frames == 0 {
            return Ok(out);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        out.try_index((..(seq_len as i32), ..))
            .map_err(|e| VoiceError::Mlx(format!("audio trim padded frames failed: {e}")))
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (ids, _lps, hit_loop, _) = self.decode_greedy_with_prefix_inner(
            prefix_ids,
            audio_feats,
            suffix_ids,
            &[],
            &[],
            max_tokens,
            None,
            false,
            None,
        )?;
        Ok((ids, hit_loop))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_greedy_with_prefix_inner(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
        collect_logprobs: bool,
        hotword_trie: Option<&HotwordBiasTrie>,
    ) -> Result<(Vec<i32>, Vec<f32>, bool, bool), VoiceError> {
        let mlx = self.mlx()?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p_arr = Array::from_slice(prefix_ids, &[prefix_ids.len() as i32]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let s_arr = Array::from_slice(suffix_ids, &[suffix_ids.len() as i32]);

        let p_emb = mlx.embed.lookup_ids(&p_arr)?;
        let s_emb = mlx.embed.lookup_ids(&s_arr)?;
        let af = audio_feats
            .as_dtype(p_emb.dtype())
            .map_err(|e| VoiceError::Mlx(format!("audio_feats cast failed: {e}")))?;
        let combined = if forced_prefix.is_empty() {
            concatenate(&[&p_emb, &af, &s_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat prompt embeds failed: {e}")))?
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let f_arr = Array::from_slice(forced_prefix, &[forced_prefix.len() as i32]);
            let f_emb = mlx.embed.lookup_ids(&f_arr)?;
            concatenate(&[&p_emb, &af, &s_emb, &f_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat forced prompt embeds failed: {e}")))?
        };
        let cs = combined.shape();
        let x = combined
            .reshape(&[1, cs[0], cs[1]])
            .map_err(|e| VoiceError::Mlx(format!("prompt batch reshape failed: {e}")))?;
        self.decode_greedy_from_embeds_inner(
            &x,
            forced_prefix,
            verify_draft,
            max_tokens,
            cancel,
            collect_logprobs,
            hotword_trie,
        )
    }

    fn decode_greedy_from_embeds(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (ids, _lps, hit_loop, _) = self.decode_greedy_from_embeds_inner(
            x,
            forced_prefix,
            &[],
            max_tokens,
            None,
            false,
            None,
        )?;
        Ok((ids, hit_loop))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_greedy_from_embeds_inner(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
        collect_logprobs: bool,
        hotword_trie: Option<&HotwordBiasTrie>,
    ) -> Result<(Vec<i32>, Vec<f32>, bool, bool), VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok((Vec::new(), Vec::new(), false, true));
        }
        let mlx = self.mlx()?;
        let n_layers = mlx.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut out_lps: Vec<f32> = if collect_logprobs {
            vec![0.0_f32; forced_prefix.len()]
        } else {
            Vec::new()
        };
        let mut hit_repetition_loop = false;

        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut trie_state = hotword_trie.map(HotwordBiasTrie::new_state);
        if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
            && let Some(pos) = out_ids.iter().position(|&id| id == asr_tag_id)
        {
            for &id in &out_ids[pos + 1..] {
                trie.advance(st, id);
            }
        }

        // Prefill (including any agreed stable prefix tokens) and obtain token 0 (+ optional
        // logprob).
        let use_eagle = verify_draft.is_empty() && mlx.eagle.is_some() && hotword_trie.is_none();
        let (mut cur_tok, mut cur_lp, prefill_normed_h) = if use_eagle {
            let (tok, normed_h) = self.decoder_prefill_with_hidden(x, &mut caches, &mut offset)?;
            (tok, 0.0_f32, Some(normed_h))
        } else if collect_logprobs {
            let (tok, lp_arr) = self.decoder_step_with_stats(x, &mut caches, &mut offset, &[])?;
            eval([&tok, &lp_arr])
                .map_err(|e| VoiceError::Mlx(format!("prefill stats eval failed: {e}")))?;
            let lp = lp_arr.item_cast::<f32>();
            (tok, lp, None)
        } else {
            (
                self.decoder_step(x, &mut caches, &mut offset)?,
                0.0_f32,
                None,
            )
        };

        // 1. Zero-loss speculative verification via unified `SpeculativeDrafter` trait.
        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut drafter = PreviewVerifyDrafter::new(verify_draft);
            let next_tok = cur_tok.item_cast::<i32>();
            let outcome = self.run_speculative_verify_loop(
                &mut drafter,
                next_tok,
                cur_lp,
                &mut out_ids,
                if collect_logprobs {
                    Some(&mut out_lps)
                } else {
                    None
                },
                total_cap,
                &mut caches,
                &mut offset,
                cancel,
                hotword_trie,
                trie_state.as_mut(),
            )?;
            hit_repetition_loop |= outcome.hit_repetition_loop;
            if outcome.cancelled {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            if outcome.stopped
                || out_ids.len() >= total_cap
                || self.cfg.eos_token_ids.contains(&outcome.next_tok)
            {
                return Ok((out_ids, out_lps, hit_repetition_loop, false));
            }
            cur_tok = Array::from_int(outcome.next_tok);
            cur_lp = outcome.next_lp;
        } else if let (Some(eagle), Some(normed_prefill)) = (mlx.eagle.as_ref(), prefill_normed_h)
            && out_ids.len() < total_cap
        {
            let next_tok = cur_tok.item_cast::<i32>();
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok((out_ids, out_lps, false, false));
            }
            let mut drafter = EagleVoiceDrafter::new(self, eagle, normed_prefill, x, next_tok)?;
            let outcome = self.run_speculative_verify_loop(
                &mut drafter,
                next_tok,
                cur_lp,
                &mut out_ids,
                if collect_logprobs {
                    Some(&mut out_lps)
                } else {
                    None
                },
                total_cap,
                &mut caches,
                &mut offset,
                cancel,
                None,
                None,
            )?;
            return Ok((
                out_ids,
                out_lps,
                outcome.hit_repetition_loop,
                outcome.cancelled,
            ));
        } else if !collect_logprobs {
            async_eval([&cur_tok])
                .map_err(|e| VoiceError::Mlx(format!("prefill async_eval failed: {e}")))?;
        }

        // 2. Remaining tail tokens: when `collect_logprobs` or `hotword_trie` is active (final
        //    decode only), record exact token log-probabilities and apply bounded hotword trie
        //    biases after `<asr_text>`. Otherwise run the double-buffered async pipeline.
        let remaining_steps = total_cap.saturating_sub(out_ids.len());
        if collect_logprobs || hotword_trie.is_some() {
            let mut tid = cur_tok.item_cast::<i32>();
            let mut lp = cur_lp;
            let mut past_asr_tag = out_ids.contains(&asr_tag_id);
            for step in 0..remaining_steps {
                if cancel.is_some_and(PreviewCancel::is_cancelled) {
                    return Ok((Vec::new(), Vec::new(), false, true));
                }
                if out_ids.len() == 1 && self.asr_lang_whitelist.is_some() {
                    tid = normalize_asr_lang_token(
                        self.asr_lang_whitelist,
                        &self.cfg.eos_token_ids,
                        &out_ids,
                        tid,
                    );
                }
                if self.cfg.eos_token_ids.contains(&tid) {
                    break;
                }
                out_ids.push(tid);
                if collect_logprobs {
                    out_lps.push(lp);
                }
                if tid == asr_tag_id {
                    past_asr_tag = true;
                } else if past_asr_tag
                    && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
                {
                    trie.advance(st, tid);
                }
                if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                    out_ids.truncate(trimmed_len);
                    if collect_logprobs {
                        out_lps.truncate(trimmed_len);
                    }
                    hit_repetition_loop = true;
                    break;
                }
                if step + 1 >= remaining_steps {
                    break;
                }
                let biases = if past_asr_tag
                    && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_ref())
                {
                    trie.next_biases(st)
                } else {
                    Vec::new()
                };
                let id_arr = Array::from_slice(&[tid], &[1]);
                let emb = mlx.embed.lookup_ids(&id_arr)?;
                let step_in = emb
                    .reshape(&[1, 1, emb.shape()[1]])
                    .map_err(|e| VoiceError::Mlx(format!("decode embed reshape failed: {e}")))?;
                let (nt, nlp) =
                    self.decoder_step_with_stats(&step_in, &mut caches, &mut offset, &biases)?;
                eval([&nt, &nlp])
                    .map_err(|e| VoiceError::Mlx(format!("decode step stats eval failed: {e}")))?;
                tid = nt.item_cast::<i32>();
                lp = nlp.item_cast::<f32>();
            }
            return Ok((out_ids, out_lps, hit_repetition_loop, false));
        }

        for step in 0..remaining_steps {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            // Intercept Token 1 (`language <Lang>`) BEFORE enqueuing Token 2 so ANY non-Chinese,
            // non-None language (`English`, `Arabic`, `Korean`, `Japanese`, etc.) is normalized to
            // bilingual `language Chinese` with zero KV-cache rewind while preserving `language
            // None`.
            if out_ids.len() == 1 && self.asr_lang_whitelist.is_some() {
                let raw_tid = cur_tok.item_cast::<i32>();
                let norm_tid = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    &out_ids,
                    raw_tid,
                );
                if norm_tid != raw_tid {
                    cur_tok = Array::from_int(norm_tid);
                }
            }
            let next_tok = if step + 1 < remaining_steps {
                let id_arr = cur_tok
                    .reshape(&[1])
                    .map_err(|e| VoiceError::Mlx(format!("tok reshape failed: {e}")))?;
                let emb = mlx.embed.lookup_ids(&id_arr)?;
                let step_in = emb
                    .reshape(&[1, 1, emb.shape()[1]])
                    .map_err(|e| VoiceError::Mlx(format!("decode embed reshape failed: {e}")))?;
                let nt = self.decoder_step(&step_in, &mut caches, &mut offset)?;
                async_eval([&nt])
                    .map_err(|e| VoiceError::Mlx(format!("decode async_eval failed: {e}")))?;
                Some(nt)
            } else {
                None
            };

            let tid = cur_tok.item_cast::<i32>();
            if self.cfg.eos_token_ids.contains(&tid) {
                break;
            }
            out_ids.push(tid);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_repetition_loop = true;
                break;
            }

            let Some(nt) = next_tok else {
                break;
            };
            cur_tok = nt;
        }
        Ok((out_ids, out_lps, hit_repetition_loop, false))
    }

    /// Zero-weight Cursor-Guided Prompt-Lookup Speculative Decoding (`PLD`) for Pass 2
    /// `mode: deliver`, powered by the unified [`SpeculativeDrafter`] verification loop.
    fn decode_speculative_from_embeds(
        &self,
        x: &Array,
        prev_ids: &[i32],
        draft_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let mlx = self.mlx()?;
        let n_layers = mlx.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        let first_tok = self.decoder_step(x, &mut caches, &mut offset)?;
        let next_tok = first_tok.item_cast::<i32>();
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let append_tag = self.tokenizer.encode_plain("[APPEND]");
        let rewrite_tag = self.tokenizer.encode_plain("[REWRITE]");
        let mut drafter = PromptLookupDrafter::new(prev_ids, draft_ids, append_tag, rewrite_tag);
        let outcome = self.run_speculative_verify_loop(
            &mut drafter,
            next_tok,
            0.0,
            &mut out_ids,
            None,
            max_tokens,
            &mut caches,
            &mut offset,
            None,
            None,
            None,
        )?;
        Ok((out_ids, outcome.hit_repetition_loop))
    }

    /// Evaluates one packed verification batch `[anchor, spec_draft...]` through the 28-layer
    /// decoder and returns `(greedy_preds, token_logprobs, optional_normed_hidden)`.
    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn eval_verify_batch(
        &self,
        anchor_tok: i32,
        spec_draft: &[i32],
        need_hidden: bool,
        need_logprobs: bool,
        step_biases: Option<&[Vec<(i32, f32)>]>,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Vec<i32>, Vec<f32>, Option<Array>), VoiceError> {
        let mlx = self.mlx()?;
        let step_ids = pack_spec_verify_ids(anchor_tok, spec_draft);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let id_arr = Array::from_slice(&step_ids, &[step_ids.len() as i32]);
        let emb = mlx.embed.lookup_ids(&id_arr)?;
        let es = emb.shape();
        let step_in = emb
            .reshape(&[1, es[0], es[1]])
            .map_err(|e| VoiceError::Mlx(format!("spec embed reshape failed: {e}")))?;

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let valid_len = (spec_draft.len() + 1) as i32;
        if need_logprobs || step_biases.is_some() {
            let (p, lps, h) = self.decoder_verify_tokens_with_stats(
                &step_in,
                valid_len,
                step_biases,
                caches,
                offset,
            )?;
            if need_hidden {
                eval([&p, &lps, &h])
                    .map_err(|e| VoiceError::Mlx(format!("spec verify stats eval failed: {e}")))?;
                Ok((
                    p.as_slice::<i32>().to_vec(),
                    lps.as_slice::<f32>().to_vec(),
                    Some(h),
                ))
            } else {
                eval([&p, &lps])
                    .map_err(|e| VoiceError::Mlx(format!("spec verify stats eval failed: {e}")))?;
                Ok((
                    p.as_slice::<i32>().to_vec(),
                    lps.as_slice::<f32>().to_vec(),
                    None,
                ))
            }
        } else if need_hidden {
            let (p, h) =
                self.decoder_verify_tokens_with_hidden(&step_in, valid_len, caches, offset)?;
            eval([&p, &h]).map_err(|e| VoiceError::Mlx(format!("spec verify eval failed: {e}")))?;
            Ok((p.as_slice::<i32>().to_vec(), Vec::new(), Some(h)))
        } else {
            let p = self.decoder_verify_tokens(&step_in, valid_len, caches, offset)?;
            eval([&p]).map_err(|e| VoiceError::Mlx(format!("spec verify eval failed: {e}")))?;
            Ok((p.as_slice::<i32>().to_vec(), Vec::new(), None))
        }
    }

    /// Unified lossless speculative verification loop shared by [`PreviewVerifyDrafter`],
    /// [`PromptLookupDrafter`], and [`EagleVoiceDrafter`].
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_speculative_verify_loop<D: SpeculativeDrafter>(
        &self,
        drafter: &mut D,
        mut next_tok: i32,
        mut next_lp: f32,
        out_ids: &mut Vec<i32>,
        mut out_lps: Option<&mut Vec<f32>>,
        total_cap: usize,
        caches: &mut [KvCache],
        offset: &mut i32,
        cancel: Option<PreviewCancel<'_>>,
        hotword_trie: Option<&HotwordBiasTrie>,
        mut trie_state: Option<&mut crate::hotword_trie::HotwordTrieState>,
    ) -> Result<SpecVerifyOutcome, VoiceError> {
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut past_asr_tag = out_ids.contains(&asr_tag_id);
        while out_ids.len() < total_cap {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(SpecVerifyOutcome::cancelled(next_tok, next_lp, false));
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }
            if !drafter.can_accept_anchor(next_tok) {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            let room_after = total_cap.saturating_sub(out_ids.len() + 1);
            let spec_draft = drafter.propose(out_ids, next_tok, room_after.min(MAX_SPEC_DRAFT))?;
            if spec_draft.is_empty() && drafter.stop_when_empty() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            out_ids.push(next_tok);
            if let Some(lps) = out_lps.as_deref_mut() {
                lps.push(next_lp);
            }
            if next_tok == asr_tag_id {
                past_asr_tag = true;
            } else if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
            {
                trie.advance(st, next_tok);
            }
            if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                out_ids.truncate(trimmed_len);
                if let Some(lps) = out_lps.as_deref_mut() {
                    lps.truncate(trimmed_len);
                }
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
            }
            if out_ids.len() >= total_cap {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }

            // Precompute per-position hotword trie logit biases along `[anchor, spec_draft...]`
            // so speculative parallel verification matches biased greedy decoding identically!
            let step_biases_owned: Option<Vec<Vec<(i32, f32)>>> =
                if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref()) {
                    let mut sim = st.clone();
                    let mut sim_past_tag = past_asr_tag;
                    let mut per_pos = Vec::with_capacity(spec_draft.len() + 1);
                    per_pos.push(if sim_past_tag {
                        trie.next_biases(&sim)
                    } else {
                        Vec::new()
                    });
                    for &draft_tok in &spec_draft {
                        if draft_tok == asr_tag_id {
                            sim_past_tag = true;
                        } else if sim_past_tag {
                            trie.advance(&mut sim, draft_tok);
                        }
                        per_pos.push(if sim_past_tag {
                            trie.next_biases(&sim)
                        } else {
                            Vec::new()
                        });
                    }
                    Some(per_pos)
                } else {
                    None
                };

            let base_offset = *offset;
            let (preds, lps_batch, hidden_opt) = self.eval_verify_batch(
                next_tok,
                &spec_draft,
                drafter.needs_hidden(),
                out_lps.is_some(),
                step_biases_owned.as_deref(),
                caches,
                offset,
            )?;

            let mut matched_all = true;
            let mut accepted = 0usize;
            for (j, &expected_tok) in spec_draft.iter().enumerate() {
                let cand = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    preds[j],
                );
                let cand_lp = lps_batch.get(j).copied().unwrap_or(0.0);
                if self.cfg.eos_token_ids.contains(&cand) {
                    return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                }
                if cand == expected_tok {
                    out_ids.push(cand);
                    if let Some(lps) = out_lps.as_deref_mut() {
                        lps.push(cand_lp);
                    }
                    if cand == asr_tag_id {
                        past_asr_tag = true;
                    } else if past_asr_tag
                        && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
                    {
                        trie.advance(st, cand);
                    }
                    accepted += 1;
                    if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                        out_ids.truncate(trimmed_len);
                        if let Some(lps) = out_lps.as_deref_mut() {
                            lps.truncate(trimmed_len);
                        }
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
                    }
                    if out_ids.len() >= total_cap {
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                    }
                } else {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let valid_offset = base_offset + (j as i32) + 1;
                    rewind_kv_caches(caches, offset, valid_offset);
                    next_tok = cand;
                    next_lp = cand_lp;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let valid_offset = base_offset + (spec_draft.len() as i32) + 1;
                rewind_kv_caches(caches, offset, valid_offset);
                next_tok = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    preds[spec_draft.len()],
                );
                next_lp = lps_batch.get(spec_draft.len()).copied().unwrap_or(0.0);
            }

            drafter.on_verify_result(
                out_ids,
                &spec_draft,
                accepted,
                matched_all,
                next_tok,
                hidden_opt.as_ref(),
            )?;

            if !matched_all && drafter.stop_on_mismatch() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }
        }

        Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false))
    }

    #[allow(clippy::too_many_lines)]
    fn decoder_forward_hidden(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let shape = inp.shape();
        let (b, l) = (shape[0], shape[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads = self.cfg.text.num_attention_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_kv = self.cfg.text.num_key_value_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let head_dim = self.cfg.text.head_dim as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let inter = self.cfg.text.intermediate_size as i32;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let eps = self.cfg.text.rms_norm_eps;
        let theta = self.cfg.text.rope_theta;
        #[allow(clippy::cast_precision_loss)]
        let scale = (head_dim as f32).powf(-0.5);

        let mlx = self.mlx()?;
        let mut h = inp.clone();
        for (li, layer) in mlx.decoder_layers.iter().enumerate() {
            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.input_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder input rms_norm failed: {e}")))?;

            // Single fused QKV quantized/dense GEMM (saves 2 Metal dispatches per layer!).
            let qkv = layer.qkv_proj.forward(&hn)?;
            let mut q_flat = qkv
                .try_index((.., .., ..q_dim))
                .map_err(|e| VoiceError::Mlx(format!("decoder q slice failed: {e}")))?;
            let mut k_flat = qkv
                .try_index((.., .., q_dim..(q_dim + kv_dim)))
                .map_err(|e| VoiceError::Mlx(format!("decoder k slice failed: {e}")))?;
            let mut v_flat = qkv
                .try_index((.., .., (q_dim + kv_dim)..))
                .map_err(|e| VoiceError::Mlx(format!("decoder v slice failed: {e}")))?;
            if !layer.q_loras.is_empty() {
                q_flat = Linear::apply_loras(q_flat, &hn, &layer.q_loras)?;
            }
            if !layer.k_loras.is_empty() {
                k_flat = Linear::apply_loras(k_flat, &hn, &layer.k_loras)?;
            }
            if !layer.v_loras.is_empty() {
                v_flat = Linear::apply_loras(v_flat, &hn, &layer.v_loras)?;
            }

            let q_raw = q_flat
                .reshape(&[b, l, n_heads, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder q reshape failed: {e}")))?;
            let k_raw = k_flat
                .reshape(&[b, l, n_kv, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder k reshape failed: {e}")))?;
            let v_new = v_flat
                .reshape(&[b, l, n_kv, head_dim])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder v reshape failed: {e}")))?;

            let q_normed = rms_norm(&q_raw, Some(&layer.q_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder q_norm failed: {e}")))?;
            let k_normed = rms_norm(&k_raw, Some(&layer.k_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder k_norm failed: {e}")))?;

            let q_rope = rope(&q_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder q rope failed: {e}")))?;
            let k_rope = rope(&k_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder k rope failed: {e}")))?;

            let (k_full, v_full) = caches[li].update_and_fetch(&k_rope, &v_new)?;

            let step_mask = if l > 1 {
                Some(ScaledDotProductAttentionMask::Causal)
            } else {
                None
            };
            let attn =
                scaled_dot_product_attention(&q_rope, &k_full, &v_full, scale, step_mask, None)
                    .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                    .and_then(|a| a.reshape(&[b, l, q_dim]))
                    .map_err(|e| VoiceError::Mlx(format!("decoder sdpa failed: {e}")))?;

            let o_out = layer.o_proj.forward(&attn)?;
            h = res
                .add(&o_out)
                .map_err(|e| VoiceError::Mlx(format!("decoder attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.post_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder post rms_norm failed: {e}")))?;
            // Single fused Gate+Up GEMM (saves 1 Metal dispatch per layer!).
            let gate_up = layer.gate_up_proj.forward(&hn)?;
            let mut gate_raw = gate_up
                .try_index((.., .., ..inter))
                .map_err(|e| VoiceError::Mlx(format!("decoder gate slice failed: {e}")))?;
            let mut up_raw = gate_up
                .try_index((.., .., inter..))
                .map_err(|e| VoiceError::Mlx(format!("decoder up slice failed: {e}")))?;
            if !layer.gate_loras.is_empty() {
                gate_raw = Linear::apply_loras(gate_raw, &hn, &layer.gate_loras)?;
            }
            if !layer.up_loras.is_empty() {
                up_raw = Linear::apply_loras(up_raw, &hn, &layer.up_loras)?;
            }
            let gate =
                silu(gate_raw).map_err(|e| VoiceError::Mlx(format!("decoder silu failed: {e}")))?;
            let gated = gate
                .multiply(&up_raw)
                .map_err(|e| VoiceError::Mlx(format!("decoder swiglu mul failed: {e}")))?;
            let down = layer.down_proj.forward(&gated)?;
            h = res
                .add(&down)
                .map_err(|e| VoiceError::Mlx(format!("decoder mlp residual failed: {e}")))?;
        }

        *offset += l;
        Ok(h)
    }

    fn decoder_step(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let mlx = self.mlx()?;
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let last_h = h
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice last hidden failed: {e}")))?;
        let normed = rms_norm(&last_h, Some(&mlx.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder final norm failed: {e}")))?;
        self.project_argmax_scalar(&normed)
    }

    fn decoder_prefill_with_hidden(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Array, Array), VoiceError> {
        let mlx = self.mlx()?;
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let normed_all = rms_norm(&h, Some(&mlx.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder prefill norm failed: {e}")))?;
        let last_normed = normed_all
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice prefill last norm failed: {e}")))?;
        let tok = self.project_argmax_scalar(&last_normed)?;
        eval([&tok, &normed_all])
            .map_err(|e| VoiceError::Mlx(format!("prefill hidden eval failed: {e}")))?;
        Ok((tok, normed_all))
    }

    fn decoder_step_with_stats(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
        biases: &[(i32, f32)],
    ) -> Result<(Array, Array), VoiceError> {
        let mlx = self.mlx()?;
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let last_h = h
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice last hidden failed: {e}")))?;
        let normed = rms_norm(&last_h, Some(&mlx.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder final norm failed: {e}")))?;
        self.project_argmax_with_logprob(&normed, biases)
    }

    fn apply_step_biases_to_logits(
        logits: &Array,
        step_biases: &[Vec<(i32, f32)>],
    ) -> Result<Array, VoiceError> {
        if step_biases.iter().all(Vec::is_empty) {
            return Ok(logits.clone());
        }
        let shape = logits.shape();
        let seq_len = usize::try_from(shape[1]).unwrap_or(0);
        let vocab = usize::try_from(shape[2]).unwrap_or(0);
        if seq_len == 0 || vocab == 0 {
            return Ok(logits.clone());
        }
        let mut bias_buf = vec![0.0_f32; seq_len * vocab];
        for (pos, entries) in step_biases.iter().take(seq_len).enumerate() {
            let row = pos * vocab;
            for &(tid, b) in entries {
                if let Ok(u) = usize::try_from(tid)
                    && u < vocab
                {
                    bias_buf[row + u] = b;
                }
            }
        }
        let bias_arr = Array::from_slice(&bias_buf, &[1, shape[1], shape[2]])
            .as_dtype(logits.dtype())
            .map_err(|e| VoiceError::Mlx(format!("hotword bias cast failed: {e}")))?;
        logits
            .add(&bias_arr)
            .map_err(|e| VoiceError::Mlx(format!("hotword bias add failed: {e}")))
    }

    fn project_argmax_with_logprob(
        &self,
        normed_last: &Array,
        biases: &[(i32, f32)],
    ) -> Result<(Array, Array), VoiceError> {
        let mlx = self.mlx()?;
        let raw_logits = mlx.embed.project_logits(normed_last)?;
        let logits = if biases.is_empty() {
            raw_logits
        } else {
            Self::apply_step_biases_to_logits(&raw_logits, &[biases.to_vec()])?
        };
        let tok = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("argmax failed: {e}")))?;
        let logits_f32 = logits
            .as_dtype(Dtype::Float32)
            .map_err(|e| VoiceError::Mlx(format!("logits f32 cast failed: {e}")))?;
        let best_val = max_axis(&logits_f32, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("logits max failed: {e}")))?;
        let lse = logsumexp_axis(&logits_f32, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("logits lse failed: {e}")))?;
        let lp = best_val
            .subtract(&lse)
            .and_then(|a| a.reshape(&[]))
            .map_err(|e| VoiceError::Mlx(format!("logprob subtract failed: {e}")))?;
        Ok((tok, lp))
    }

    fn decoder_verify_tokens_with_stats(
        &self,
        inp: &Array,
        valid_len: i32,
        step_biases: Option<&[Vec<(i32, f32)>]>,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Array, Array, Array), VoiceError> {
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let active_h = if valid_len < h.shape()[1] {
            h.try_index((.., ..valid_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice verify hidden failed: {e}")))?
        } else {
            h
        };
        let mlx = self.mlx()?;
        let normed = rms_norm(&active_h, Some(&mlx.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder verify norm failed: {e}")))?;
        let raw_logits = mlx.embed.project_logits(&normed)?;
        let logits = match step_biases {
            Some(bs) => Self::apply_step_biases_to_logits(&raw_logits, bs)?,
            None => raw_logits,
        };
        let preds = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[valid_len]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("verify argmax failed: {e}")))?;
        let logits_f32 = logits
            .as_dtype(Dtype::Float32)
            .map_err(|e| VoiceError::Mlx(format!("verify logits f32 failed: {e}")))?;
        let best_val = max_axis(&logits_f32, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("verify max failed: {e}")))?;
        let lse = logsumexp_axis(&logits_f32, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("verify lse failed: {e}")))?;
        let lps = best_val
            .subtract(&lse)
            .and_then(|a| a.reshape(&[valid_len]))
            .map_err(|e| VoiceError::Mlx(format!("verify logprob failed: {e}")))?;
        Ok((preds, lps, normed))
    }

    fn project_argmax_scalar(&self, normed_last: &Array) -> Result<Array, VoiceError> {
        let mlx = self.mlx()?;
        let logits = mlx.embed.project_logits(normed_last)?;
        argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("argmax failed: {e}")))
    }

    fn decoder_verify_tokens(
        &self,
        inp: &Array,
        valid_len: i32,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let (preds, _) = self.decoder_verify_tokens_with_hidden(inp, valid_len, caches, offset)?;
        Ok(preds)
    }

    fn decoder_verify_tokens_with_hidden(
        &self,
        inp: &Array,
        valid_len: i32,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Array, Array), VoiceError> {
        let mlx = self.mlx()?;
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let active_h = if valid_len < h.shape()[1] {
            h.try_index((.., ..valid_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice verify hidden failed: {e}")))?
        } else {
            h
        };
        let normed = rms_norm(&active_h, Some(&mlx.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder verify norm failed: {e}")))?;
        let logits = mlx.embed.project_logits(&normed)?;
        let preds = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[valid_len]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("verify argmax failed: {e}")))?;
        Ok((preds, normed))
    }

    /// Native Metal 3.1 decoder path mirroring [`Self::decode_greedy_with_prefix_inner`]:
    /// supports forced prefix, lossless parallel `PreviewVerifyDrafter`, sparse GPU
    /// `HotwordBiasTrie`, fused GPU `argmax + logsumexp`, `asr_lang_whitelist`, repetition-loop
    /// detection, and lock-free `PreviewCancel`.
    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_metal_with_prefix_inner(
        &self,
        metal: &mut MetalQwen3Asr,
        prefix_ids: &[i32],
        audio_feats: &[chime_metal::f16],
        audio_len: usize,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
        collect_logprobs: bool,
        hotword_trie: Option<&HotwordBiasTrie>,
    ) -> Result<(Vec<i32>, Vec<f32>, bool, bool), VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok((Vec::new(), Vec::new(), false, true));
        }

        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut out_lps: Vec<f32> = if collect_logprobs {
            vec![0.0_f32; forced_prefix.len()]
        } else {
            Vec::new()
        };
        let mut hit_repetition_loop = false;

        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut trie_state = hotword_trie.map(HotwordBiasTrie::new_state);
        if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
            && let Some(pos) = out_ids.iter().position(|&id| id == asr_tag_id)
        {
            for &id in &out_ids[pos + 1..] {
                trie.advance(st, id);
            }
        }

        let p_u32 = ids_to_u32(prefix_ids);
        let s_u32 = ids_to_u32(suffix_ids);
        let f_u32 = ids_to_u32(forced_prefix);
        let (first_u32, mut cur_lp, mut kv_pos) = metal.prefill_prompt_and_audio(
            &p_u32,
            audio_feats,
            audio_len,
            &s_u32,
            &f_u32,
            &[],
            collect_logprobs,
        )?;
        let mut cur_tok = i32::try_from(first_u32).unwrap_or(0);

        // 1. Lossless parallel speculative verification over `verify_draft`
        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut drafter = PreviewVerifyDrafter::new(verify_draft);
            let outcome = self.run_metal_speculative_verify_loop(
                metal,
                &mut drafter,
                cur_tok,
                cur_lp,
                &mut out_ids,
                if collect_logprobs {
                    Some(&mut out_lps)
                } else {
                    None
                },
                total_cap,
                &mut kv_pos,
                cancel,
                hotword_trie,
                trie_state.as_mut(),
            )?;
            hit_repetition_loop |= outcome.hit_repetition_loop;
            if outcome.cancelled {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            if outcome.stopped
                || out_ids.len() >= total_cap
                || self.cfg.eos_token_ids.contains(&outcome.next_tok)
            {
                return Ok((out_ids, out_lps, hit_repetition_loop, false));
            }
            cur_tok = outcome.next_tok;
            cur_lp = outcome.next_lp;
        }

        // 2. Remaining tail tokens (fused GPU sparse hotword bias + argmax + logprob)
        let remaining_steps = total_cap.saturating_sub(out_ids.len());
        let mut past_asr_tag = out_ids.contains(&asr_tag_id);
        for step in 0..remaining_steps {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok((Vec::new(), Vec::new(), false, true));
            }
            if out_ids.len() == 1 && self.asr_lang_whitelist.is_some() {
                cur_tok = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    &out_ids,
                    cur_tok,
                );
            }
            if self.cfg.eos_token_ids.contains(&cur_tok) {
                break;
            }
            out_ids.push(cur_tok);
            if collect_logprobs {
                out_lps.push(cur_lp);
            }
            if cur_tok == asr_tag_id {
                past_asr_tag = true;
            } else if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_mut())
            {
                trie.advance(st, cur_tok);
            }
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                if collect_logprobs {
                    out_lps.truncate(trimmed_len);
                }
                hit_repetition_loop = true;
                break;
            }
            if step + 1 >= remaining_steps {
                break;
            }
            let biases_u32: Vec<(u32, f32)> = if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_ref())
            {
                trie.next_biases(st)
                    .into_iter()
                    .filter_map(|(id, b)| u32::try_from(id).ok().map(|u| (u, b)))
                    .collect()
            } else {
                Vec::new()
            };
            let tid_u32 = u32::try_from(cur_tok).unwrap_or(0);
            let (next_u32, next_lp) =
                metal.decode_step_with_biases(tid_u32, kv_pos, &biases_u32, collect_logprobs)?;
            kv_pos += 1;
            cur_tok = i32::try_from(next_u32).unwrap_or(0);
            cur_lp = next_lp;
        }
        Ok((out_ids, out_lps, hit_repetition_loop, false))
    }

    fn decode_metal_greedy_text(
        &self,
        metal: &mut MetalQwen3Asr,
        prompt_ids: &[u32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (first_u32, _lp, mut kv_pos) = metal.prefill_text_only(prompt_ids)?;
        let mut cur_tok = i32::try_from(first_u32).unwrap_or(0);
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let mut hit_loop = false;
        for step in 0..max_tokens {
            if self.cfg.eos_token_ids.contains(&cur_tok) {
                break;
            }
            out_ids.push(cur_tok);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_loop = true;
                break;
            }
            if step + 1 >= max_tokens {
                break;
            }
            let tid_u32 = u32::try_from(cur_tok).unwrap_or(0);
            let (next_u32, _) = metal.decode_step_with_biases(tid_u32, kv_pos, &[], false)?;
            kv_pos += 1;
            cur_tok = i32::try_from(next_u32).unwrap_or(0);
        }
        Ok((out_ids, hit_loop))
    }

    fn decode_metal_speculative_text(
        &self,
        metal: &mut MetalQwen3Asr,
        prompt_ids: &[u32],
        prev_ids: &[i32],
        draft_ids: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (first_u32, _lp, mut kv_pos) = metal.prefill_text_only(prompt_ids)?;
        let next_tok = i32::try_from(first_u32).unwrap_or(0);
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let append_tag = self.tokenizer.encode_plain("[APPEND]");
        let rewrite_tag = self.tokenizer.encode_plain("[REWRITE]");
        let mut drafter = PromptLookupDrafter::new(prev_ids, draft_ids, append_tag, rewrite_tag);
        let outcome = self.run_metal_speculative_verify_loop(
            metal,
            &mut drafter,
            next_tok,
            0.0,
            &mut out_ids,
            None,
            max_tokens,
            &mut kv_pos,
            None,
            None,
            None,
        )?;
        Ok((out_ids, outcome.hit_repetition_loop))
    }

    /// Native Metal 3.1 speculative verification loop with O(1) `kv_pos` rewind, sparse GPU
    /// hotword biases, and fused GPU `argmax + logsumexp`.
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn run_metal_speculative_verify_loop<D: SpeculativeDrafter>(
        &self,
        metal: &mut MetalQwen3Asr,
        drafter: &mut D,
        mut next_tok: i32,
        mut next_lp: f32,
        out_ids: &mut Vec<i32>,
        mut out_lps: Option<&mut Vec<f32>>,
        total_cap: usize,
        kv_pos: &mut usize,
        cancel: Option<PreviewCancel<'_>>,
        hotword_trie: Option<&HotwordBiasTrie>,
        mut trie_state: Option<&mut crate::hotword_trie::HotwordTrieState>,
    ) -> Result<SpecVerifyOutcome, VoiceError> {
        let asr_tag_id = self.tokenizer.special_id(ASR_TEXT_TAG).unwrap_or(151_704);
        let mut past_asr_tag = out_ids.contains(&asr_tag_id);
        while out_ids.len() < total_cap {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(SpecVerifyOutcome::cancelled(next_tok, next_lp, false));
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }
            if !drafter.can_accept_anchor(next_tok) {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            let room_after = total_cap.saturating_sub(out_ids.len() + 1);
            let spec_draft = drafter.propose(out_ids, next_tok, room_after.min(MAX_SPEC_DRAFT))?;
            if spec_draft.is_empty() && drafter.stop_when_empty() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }

            out_ids.push(next_tok);
            if let Some(lps) = out_lps.as_deref_mut() {
                lps.push(next_lp);
            }
            if next_tok == asr_tag_id {
                past_asr_tag = true;
            } else if past_asr_tag
                && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
            {
                trie.advance(st, next_tok);
            }
            if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                out_ids.truncate(trimmed_len);
                if let Some(lps) = out_lps.as_deref_mut() {
                    lps.truncate(trimmed_len);
                }
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
            }
            if out_ids.len() >= total_cap {
                return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
            }

            let step_biases_owned: Option<Vec<Vec<(u32, f32)>>> =
                if let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref()) {
                    let mut sim = st.clone();
                    let mut sim_past_tag = past_asr_tag;
                    let mut per_pos = Vec::with_capacity(spec_draft.len() + 1);
                    let map_b = |v: Vec<(i32, f32)>| -> Vec<(u32, f32)> {
                        v.into_iter()
                            .filter_map(|(id, b)| u32::try_from(id).ok().map(|u| (u, b)))
                            .collect()
                    };
                    per_pos.push(if sim_past_tag {
                        map_b(trie.next_biases(&sim))
                    } else {
                        Vec::new()
                    });
                    for &draft_tok in &spec_draft {
                        if draft_tok == asr_tag_id {
                            sim_past_tag = true;
                        } else if sim_past_tag {
                            trie.advance(&mut sim, draft_tok);
                        }
                        per_pos.push(if sim_past_tag {
                            map_b(trie.next_biases(&sim))
                        } else {
                            Vec::new()
                        });
                    }
                    Some(per_pos)
                } else {
                    None
                };

            let mut verify_tokens = Vec::with_capacity(spec_draft.len() + 1);
            verify_tokens.push(u32::try_from(next_tok).unwrap_or(0));
            for &dt in &spec_draft {
                verify_tokens.push(u32::try_from(dt).unwrap_or(0));
            }

            let base_pos = *kv_pos;
            let (preds_u32, lps_batch) = metal.verify_batch_with_biases(
                &verify_tokens,
                base_pos,
                step_biases_owned.as_deref(),
                out_lps.is_some(),
            )?;

            let mut matched_all = true;
            let mut accepted = 0usize;
            for (j, &expected_tok) in spec_draft.iter().enumerate() {
                let raw_pred = i32::try_from(preds_u32[j]).unwrap_or(0);
                let cand = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    raw_pred,
                );
                let cand_lp = lps_batch.get(j).copied().unwrap_or(0.0);
                if self.cfg.eos_token_ids.contains(&cand) {
                    return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                }
                if cand == expected_tok {
                    out_ids.push(cand);
                    if let Some(lps) = out_lps.as_deref_mut() {
                        lps.push(cand_lp);
                    }
                    if cand == asr_tag_id {
                        past_asr_tag = true;
                    } else if past_asr_tag
                        && let (Some(trie), Some(st)) = (hotword_trie, trie_state.as_deref_mut())
                    {
                        trie.advance(st, cand);
                    }
                    accepted += 1;
                    if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                        out_ids.truncate(trimmed_len);
                        if let Some(lps) = out_lps.as_deref_mut() {
                            lps.truncate(trimmed_len);
                        }
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, true));
                    }
                    if out_ids.len() >= total_cap {
                        return Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false));
                    }
                } else {
                    *kv_pos = base_pos + j + 1;
                    next_tok = cand;
                    next_lp = cand_lp;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                *kv_pos = base_pos + spec_draft.len() + 1;
                let last_raw = i32::try_from(preds_u32[spec_draft.len()]).unwrap_or(0);
                next_tok = normalize_asr_lang_token(
                    self.asr_lang_whitelist,
                    &self.cfg.eos_token_ids,
                    out_ids,
                    last_raw,
                );
                next_lp = lps_batch.get(spec_draft.len()).copied().unwrap_or(0.0);
            }

            drafter.on_verify_result(
                out_ids,
                &spec_draft,
                accepted,
                matched_all,
                next_tok,
                None,
            )?;

            if !matched_all && drafter.stop_on_mismatch() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, next_lp, false));
            }
        }

        Ok(SpecVerifyOutcome::stopped(next_tok, next_lp, false))
    }
}

/// Optional auto-loader for a 1L/2L `EAGLE-3` speculative draft head in `dir`.
fn load_optional_eagle_draft(
    dir: &Path,
    cfg: &VoiceModelConfig,
) -> Result<Option<EagleDraftHead>, VoiceError> {
    let candidates = [
        dir.join("eagle_draft_q4.safetensors"),
        dir.join("eagle_draft_fp16.safetensors"),
        dir.join("eagle_draft.safetensors"),
    ];
    let Some(st_path) = candidates.into_iter().find(|p| p.is_file()) else {
        return Ok(None);
    };
    let cfg_path = dir.join("eagle_config.json");
    let backbone = EagleBackboneShape {
        num_attention_heads: cfg.text.num_attention_heads,
        num_key_value_heads: cfg.text.num_key_value_heads,
        head_dim: cfg.text.head_dim,
        rms_norm_eps: cfg.text.rms_norm_eps,
        rope_theta: cfg.text.rope_theta,
    };
    let head = EagleDraftHead::load(
        &st_path,
        cfg_path.is_file().then_some(cfg_path.as_path()),
        backbone,
    )?;
    Ok(Some(head))
}

fn rewind_kv_caches(caches: &mut [KvCache], offset: &mut i32, valid_offset: i32) {
    if *offset != valid_offset {
        *offset = valid_offset;
        for c in caches {
            c.truncate(valid_offset);
        }
    }
}

struct SpecVerifyOutcome {
    next_tok: i32,
    next_lp: f32,
    hit_repetition_loop: bool,
    stopped: bool,
    cancelled: bool,
}

impl SpecVerifyOutcome {
    const fn stopped(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: true,
            cancelled: false,
        }
    }

    const fn handoff(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: false,
            cancelled: false,
        }
    }

    const fn cancelled(next_tok: i32, next_lp: f32, hit_repetition_loop: bool) -> Self {
        Self {
            next_tok,
            next_lp,
            hit_repetition_loop,
            stopped: true,
            cancelled: true,
        }
    }
}

/// Unified draft strategy for lossless speculative verification on Apple Silicon MLX.
trait SpeculativeDrafter {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        true
    }

    fn stop_when_empty(&self) -> bool {
        false
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn needs_hidden(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError>;

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        next_tok: i32,
        verified_hidden: Option<&Array>,
    ) -> Result<(), VoiceError>;
}

/// Verifies the latest streaming preview continuation in parallel warp-aligned (`L = 8`) Metal
/// batches on final flush, resyncing forward across local 1-token insertions/substitutions so a
/// single mid-sentence diff in a 100-char utterance never falls back to cold token-by-token decode.
struct PreviewVerifyDrafter<'a> {
    verify_draft: &'a [i32],
    vpos: usize,
    miss_streak: usize,
}

impl<'a> PreviewVerifyDrafter<'a> {
    const MAX_RESYNC_LOOKAHEAD: usize = 12;
    const MAX_MISS_STREAK: usize = 6;

    const fn new(verify_draft: &'a [i32]) -> Self {
        Self {
            verify_draft,
            vpos: 0,
            miss_streak: 0,
        }
    }

    /// Finds the earliest forward position `p >= vpos` (within `MAX_RESYNC_LOOKAHEAD`) matching
    /// `next_tok`, preferring a 2-token `(prev_tok, next_tok)` alignment when available.
    fn find_resync_pos(&self, out_ids: &[i32], next_tok: i32) -> Option<usize> {
        let len = self.verify_draft.len();
        if self.vpos >= len {
            return None;
        }
        if self.verify_draft[self.vpos] == next_tok {
            return Some(self.vpos);
        }
        let end = (self.vpos + Self::MAX_RESYNC_LOOKAHEAD).min(len);
        if let Some(&prev_tok) = out_ids.last() {
            for p in self.vpos.max(1)..end {
                if self.verify_draft[p] == next_tok && self.verify_draft[p - 1] == prev_tok {
                    return Some(p);
                }
            }
        }
        (self.vpos..end).find(|&p| self.verify_draft[p] == next_tok)
    }
}

impl SpeculativeDrafter for PreviewVerifyDrafter<'_> {
    fn can_accept_anchor(&self, _next_tok: i32) -> bool {
        self.vpos < self.verify_draft.len() && self.miss_streak < Self::MAX_MISS_STREAK
    }

    fn stop_when_empty(&self) -> bool {
        self.vpos >= self.verify_draft.len() || self.miss_streak >= Self::MAX_MISS_STREAK
    }

    fn stop_on_mismatch(&self) -> bool {
        false
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let Some(anchor_pos) = self.find_resync_pos(out_ids, next_tok) else {
            self.miss_streak += 1;
            return Ok(Vec::new());
        };
        self.vpos = anchor_pos;
        self.miss_streak = 0;
        let rem_after = self.verify_draft.len().saturating_sub(self.vpos + 1);
        let k = rem_after.min(max_draft);
        if k == 0 {
            self.vpos = self.verify_draft.len();
            return Ok(Vec::new());
        }
        Ok(self.verify_draft[(self.vpos + 1)..(self.vpos + 1 + k)].to_vec())
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        matched_all: bool,
        _next_tok: i32,
        _verified_hidden: Option<&Array>,
    ) -> Result<(), VoiceError> {
        if spec_draft.is_empty() {
            return Ok(());
        }
        if matched_all {
            self.vpos = (self.vpos + 1 + spec_draft.len()).min(self.verify_draft.len());
        } else {
            // Advance past the anchor plus all accepted tokens so the very next `propose` resyncs
            // immediately from the exact mismatch boundary instead of abandoning the rest of the
            // long-utterance preview.
            self.vpos = (self.vpos + 1 + accepted).min(self.verify_draft.len());
        }
        Ok(())
    }
}

/// Cursor-guided Prompt-Lookup Speculative Drafter (`PLD`) for Pass 2 `mode: deliver`.
struct PromptLookupDrafter<'a> {
    prev_ids: &'a [i32],
    draft_ids: &'a [i32],
    append_tag: Vec<i32>,
    rewrite_tag: Vec<i32>,
    is_rewrite: bool,
    header_done: bool,
    primary_cursor: usize,
    matched_header_spec: bool,
    matched_end: Option<usize>,
}

impl<'a> PromptLookupDrafter<'a> {
    const fn new(
        prev_ids: &'a [i32],
        draft_ids: &'a [i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
    ) -> Self {
        Self {
            prev_ids,
            draft_ids,
            append_tag,
            rewrite_tag,
            is_rewrite: false,
            header_done: false,
            primary_cursor: 0,
            matched_header_spec: false,
            matched_end: None,
        }
    }
}

impl SpeculativeDrafter for PromptLookupDrafter<'_> {
    fn propose(
        &mut self,
        out_ids: &[i32],
        next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let mut with_anchor = Vec::with_capacity(out_ids.len() + 1);
        with_anchor.extend_from_slice(out_ids);
        with_anchor.push(next_tok);

        let mut just_finished_header = false;
        if !self.header_done {
            if !self.append_tag.is_empty() && with_anchor == self.append_tag {
                self.header_done = true;
                self.is_rewrite = false;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if !self.rewrite_tag.is_empty() && with_anchor == self.rewrite_tag {
                self.header_done = true;
                self.is_rewrite = true;
                just_finished_header = true;
                self.primary_cursor = 0;
            } else if with_anchor.len() >= self.append_tag.len().max(self.rewrite_tag.len()) + 2 {
                self.header_done = true;
            }
        }

        self.matched_header_spec = false;
        self.matched_end = None;
        if max_draft == 0 {
            return Ok(Vec::new());
        }

        if !self.header_done
            && !self.append_tag.is_empty()
            && with_anchor.len() < self.append_tag.len()
            && self.append_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.append_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            buf.extend_from_slice(&self.draft_ids[..self.draft_ids.len().min(body_room)]);
            return Ok(buf);
        }

        if !self.header_done
            && !self.rewrite_tag.is_empty()
            && with_anchor.len() < self.rewrite_tag.len()
            && self.rewrite_tag.starts_with(&with_anchor)
        {
            self.matched_header_spec = true;
            let rem_hdr = &self.rewrite_tag[with_anchor.len()..];
            let mut buf = Vec::with_capacity(max_draft);
            let hdr_take = rem_hdr.len().min(max_draft);
            buf.extend_from_slice(&rem_hdr[..hdr_take]);
            let body_room = max_draft.saturating_sub(buf.len());
            let primary = if self.prev_ids.is_empty() {
                self.draft_ids
            } else {
                self.prev_ids
            };
            buf.extend_from_slice(&primary[..primary.len().min(body_room)]);
            return Ok(buf);
        }

        if just_finished_header {
            let primary = if self.is_rewrite && !self.prev_ids.is_empty() {
                self.prev_ids
            } else {
                self.draft_ids
            };
            let take = primary.len().min(max_draft);
            self.matched_end = Some(0);
            return Ok(primary[..take].to_vec());
        }

        let (primary, secondary) = if self.is_rewrite {
            (self.prev_ids, self.draft_ids)
        } else {
            (self.draft_ids, self.prev_ids)
        };
        let (draft, matched_end) = lookup_prompt_draft(
            primary,
            secondary,
            &with_anchor,
            self.primary_cursor,
            max_draft,
        );
        self.matched_end = matched_end;
        Ok(draft)
    }

    fn on_verify_result(
        &mut self,
        out_ids: &[i32],
        _spec_draft: &[i32],
        accepted: usize,
        _matched_all: bool,
        _next_tok: i32,
        _verified_hidden: Option<&Array>,
    ) -> Result<(), VoiceError> {
        if self.matched_header_spec && !self.header_done {
            if !self.append_tag.is_empty() && out_ids.starts_with(&self.append_tag) {
                self.header_done = true;
                self.is_rewrite = false;
                self.primary_cursor = out_ids.len() - self.append_tag.len();
            } else if !self.rewrite_tag.is_empty() && out_ids.starts_with(&self.rewrite_tag) {
                self.header_done = true;
                self.is_rewrite = true;
                self.primary_cursor = out_ids.len() - self.rewrite_tag.len();
            }
        }
        if let Some(start_pos) = self.matched_end
            && accepted > 0
        {
            self.primary_cursor = start_pos + accepted;
        }
        Ok(())
    }
}

/// Number of tokens drafted per verification pass by [`EagleVoiceDrafter`] (`v0.24` 2L EAGLE-3
/// achieves `2.744 tok/verify` at `K = 4`).
const EAGLE_DRAFT_K: usize = 4;

/// Lossless 1L/2L `EAGLE-3` speculative drafter for Pass 1 acoustic transcription powered by
/// [`chime_mlx::EagleDraftHead`] with O(1) KV cache rewind on verification divergence.
struct EagleVoiceDrafter<'a> {
    engine: &'a Qwen3AsrEngine,
    eagle: &'a EagleDraftHead,
    kv: EagleKvState,
    committed_kv_len: i32,
    pending_h: Option<Array>,
    pending_tok_emb: Option<Array>,
}

impl<'a> EagleVoiceDrafter<'a> {
    fn new(
        engine: &'a Qwen3AsrEngine,
        eagle: &'a EagleDraftHead,
        prefill_normed_h: Array,
        prefill_embeds: &Array,
        first_tok: i32,
    ) -> Result<Self, VoiceError> {
        let p_len = prefill_normed_h.shape()[1];
        let first_arr = Array::from_slice(&[first_tok], &[1]);
        let first_emb = engine.mlx()?.embed.lookup_ids(&first_arr)?;
        let first_emb_3d = first_emb
            .reshape(&[1, 1, first_emb.shape()[1]])
            .map_err(|e| VoiceError::Mlx(format!("eagle first emb reshape failed: {e}")))?;

        let shifted_emb = if p_len > 1 {
            let tail = prefill_embeds
                .try_index((.., 1..p_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("eagle prefill tail slice failed: {e}")))?;
            let tail_cast = if tail.dtype() == first_emb_3d.dtype() {
                tail
            } else {
                tail.as_dtype(first_emb_3d.dtype())
                    .map_err(|e| VoiceError::Mlx(format!("eagle tail cast failed: {e}")))?
            };
            concatenate(&[&tail_cast, &first_emb_3d], 1)
                .map_err(|e| VoiceError::Mlx(format!("eagle prefill concat failed: {e}")))?
        } else {
            first_emb_3d
        };

        Ok(Self {
            engine,
            eagle,
            kv: eagle.new_kv_state(),
            committed_kv_len: 0,
            pending_h: Some(prefill_normed_h),
            pending_tok_emb: Some(shifted_emb),
        })
    }
}

impl SpeculativeDrafter for EagleVoiceDrafter<'_> {
    fn needs_hidden(&self) -> bool {
        true
    }

    fn propose(
        &mut self,
        _out_ids: &[i32],
        _next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let k_target = max_draft.min(EAGLE_DRAFT_K);
        if k_target == 0 {
            return Ok(Vec::new());
        }
        let (Some(h_in), Some(e_in)) = (self.pending_h.take(), self.pending_tok_emb.take()) else {
            return Ok(Vec::new());
        };

        // Sync EAGLE KV with all newly committed true backbone hidden states first.
        let mut h_hat = self.eagle.step_draft(&h_in, &e_in, &mut self.kv)?;
        self.committed_kv_len = self.kv.offset();

        let mut draft = Vec::with_capacity(k_target);
        for step in 0..k_target {
            let tid = if let Some(short_tid) = self.eagle.project_shortlist_argmax(&h_hat)? {
                short_tid
            } else {
                let tok_arr = self.engine.project_argmax_scalar(&h_hat)?;
                eval([&tok_arr])
                    .map_err(|e| VoiceError::Mlx(format!("eagle draft argmax eval failed: {e}")))?;
                tok_arr.item_cast::<i32>()
            };
            draft.push(tid);
            if self.engine.cfg.eos_token_ids.contains(&tid) || step + 1 == k_target {
                break;
            }
            let id_arr = Array::from_slice(&[tid], &[1]);
            let emb = self.engine.mlx()?.embed.lookup_ids(&id_arr)?;
            let emb_3d = emb
                .reshape(&[1, 1, emb.shape()[1]])
                .map_err(|e| VoiceError::Mlx(format!("eagle rollout emb reshape failed: {e}")))?;
            h_hat = self.eagle.step_draft(&h_hat, &emb_3d, &mut self.kv)?;
        }
        Ok(draft)
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        _matched_all: bool,
        next_tok: i32,
        verified_hidden: Option<&Array>,
    ) -> Result<(), VoiceError> {
        // Rewind EAGLE KV back to last committed backbone position (O(1) buffer view).
        self.kv.truncate(self.committed_kv_len);
        let Some(vh) = verified_hidden else {
            return Ok(());
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let keep_len = (accepted + 1) as i32;
        let true_h = vh
            .try_index((.., ..keep_len, ..))
            .map_err(|e| VoiceError::Mlx(format!("eagle true_h slice failed: {e}")))?;

        let mut true_toks = Vec::with_capacity(accepted + 1);
        true_toks.extend_from_slice(&spec_draft[..accepted]);
        true_toks.push(next_tok);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let id_arr = Array::from_slice(&true_toks, &[true_toks.len() as i32]);
        let emb = self.engine.mlx()?.embed.lookup_ids(&id_arr)?;
        let es = emb.shape();
        let true_emb = emb
            .reshape(&[1, es[0], es[1]])
            .map_err(|e| VoiceError::Mlx(format!("eagle true_emb reshape failed: {e}")))?;

        self.pending_h = Some(true_h);
        self.pending_tok_emb = Some(true_emb);
        Ok(())
    }
}

/// Normalizes Qwen3-ASR's Token-1 language tag (`language English` -> `language Chinese`) while
/// keeping `language None` (silence) and every post-header token 100% untouched.
fn normalize_asr_lang_token(
    lang_whitelist: Option<(i32, i32, i32, i32)>,
    eos_token_ids: &[i32],
    out_ids: &[i32],
    tok: i32,
) -> i32 {
    if let Some((lang_id, zh_id, none_id, asr_tag_id)) = lang_whitelist
        && out_ids.len() == 1
        && out_ids[0] == lang_id
        && tok != zh_id
        && tok != none_id
        && tok != asr_tag_id
        && !eos_token_ids.contains(&tok)
    {
        return zh_id;
    }
    tok
}

/// First-principles content-aware Prompt-Echo detector for Pass 1 autoregressive LLM-ASR
/// (`#1257`: induction-head prefix hijacking where the decoder parrots the comma-separated
/// `system_prompt` entity list verbatim instead of transcribing audio).
#[must_use]
pub(crate) fn is_pass1_prompt_echo(transcript: &str, system_prompt: &str) -> bool {
    let t = transcript.trim();
    let p = system_prompt.trim();
    if t.is_empty() || p.is_empty() {
        return false;
    }
    let prompt_terms: Vec<String> = p
        .lines()
        .filter(|ln| {
            let l = ln.trim();
            !l.is_empty() && !l.starts_with("mode:") && !l.starts_with("prev:")
        })
        .flat_map(|ln| ln.split([',', '，', ';', '；']))
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .collect();
    if prompt_terms.len() < 2 {
        return false;
    }

    let t_clean = t
        .trim_end_matches(['.', '。', ',', '，', '!', '！', '?', '？'])
        .trim()
        .to_ascii_lowercase();
    let p_lower = p.to_ascii_lowercase();

    // Invariant 1: transcript verbatim/substring-copies >= 2 comma-joined prompt terms.
    if t_clean.contains(',') || t_clean.contains('，') {
        if p_lower.contains(&t_clean) && t_clean.split([',', '，']).count() >= 2 {
            return true;
        }
        let t_parts: Vec<&str> = t_clean
            .split([',', '，'])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .collect();
        if t_parts.len() >= 3 {
            let matched = t_parts
                .iter()
                .filter(|part| prompt_terms.iter().any(|pt| pt == *part))
                .count();
            if matched * 10 >= t_parts.len() * 6 {
                return true;
            }
        }
    }

    // Invariant 2: >= 3 distinct prompt terms appear in exact sequential prompt order and account
    // for >= 65% of the transcript's alphanumeric/CJK characters (catches space-separated copies).
    let mut cursor = 0usize;
    let mut ordered_hits = 0usize;
    let mut matched_chars = 0usize;
    for pt in &prompt_terms {
        if let Some(pos) = t_clean[cursor..].find(pt.as_str()) {
            ordered_hits += 1;
            matched_chars += pt.chars().filter(|c| c.is_alphanumeric()).count();
            cursor += pos + pt.len();
        }
    }
    let total_alnum = t_clean.chars().filter(|c| c.is_alphanumeric()).count();
    ordered_hits >= 3 && total_alnum > 0 && matched_chars * 100 >= total_alnum * 65
}

/// Warp-aligned speculative verification window (`1` anchor token + up to `7` draft tokens =
/// `L = 8`), matching Apple Silicon MLX's fast `M <= 8` `qmv` matrix-vector kernel for both
/// 4-bit decoder layers and the 8-bit `120k` `lm_head`.
const MAX_SPEC_DRAFT: usize = 7;
const SPEC_VERIFY_LEN: usize = MAX_SPEC_DRAFT + 1;

/// Packs `[next_tok, draft...]` into a fixed verification shape (`L = 1` or `L = 8`) to prevent
/// Metal JIT pipeline recompilation across varying draft lengths.
fn pack_spec_verify_ids(next_tok: i32, draft: &[i32]) -> Vec<i32> {
    let k = draft.len();
    if k == 0 {
        return vec![next_tok];
    }
    let mut v = vec![0_i32; SPEC_VERIFY_LEN];
    v[0] = next_tok;
    v[1..=k].copy_from_slice(draft);
    v
}

/// Searches `primary` forward from `cursor` (then wrapping around, then `secondary`) for the
/// longest matching suffix of `generated` (`n = 3, 2, 1`) and returns `(draft_tokens,
/// matched_primary_start)` so repeated particles (`的`, `，`) advance monotonically through long
/// utterances instead of colliding with earlier occurrences.
fn lookup_prompt_draft(
    primary: &[i32],
    secondary: &[i32],
    generated: &[i32],
    cursor: usize,
    max_draft: usize,
) -> (Vec<i32>, Option<usize>) {
    if max_draft == 0 || generated.is_empty() {
        return (Vec::new(), None);
    }
    for n in (1..=3.min(generated.len())).rev() {
        let needle = &generated[generated.len() - n..];
        if primary.len() > n {
            let max_i = primary.len() - n;
            let start_i = cursor.saturating_sub(n).min(max_i);
            // Scan forward from monotonic cursor first, then earlier prefix if needed.
            for i in (start_i..max_i).chain(0..start_i) {
                if &primary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(primary.len());
                    return (primary[start..end].to_vec(), Some(start));
                }
            }
        }
        if secondary.len() > n {
            for i in 0..(secondary.len() - n) {
                if &secondary[i..i + n] == needle {
                    let start = i + n;
                    let end = (start + max_draft).min(secondary.len());
                    return (secondary[start..end].to_vec(), None);
                }
            }
        }
    }
    (Vec::new(), None)
}

fn longest_common_prefix(a: &[i32], b: &[i32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

/// Detects trailing single-token (`>= 8` identical tokens) or multi-token n-gram (`period 2..=8`,
/// `>= 4` consecutive identical blocks, e.g. `用户，继续，用户，继续，...`) repetition loops.
/// Returns the trimmed length keeping only the first copy of the repeated cycle.
fn detect_repetition_loop(ids: &[i32]) -> Option<usize> {
    let n = ids.len();
    if n >= 8 && ids[n - 8..].iter().all(|&t| t == ids[n - 1]) {
        return Some(n - 7);
    }
    for period in 2..=8 {
        let span = period * 4;
        if n < span {
            continue;
        }
        let tail = &ids[n - period..n];
        if ids[n - period * 2..n - period] == *tail
            && ids[n - period * 3..n - period * 2] == *tail
            && ids[n - span..n - period * 3] == *tail
        {
            return Some(n - period * 3);
        }
    }
    None
}

/// Flags ASR outputs that either entered a repetition loop or emitted physically implausible
/// token counts relative to audio duration (a reliable signature of system-prompt echo
/// hallucinations on quiet audio onset).
fn is_suspicious_asr_output(
    out_ids: &[i32],
    hit_loop: bool,
    asr_tag_id: i32,
    pcm_len: usize,
) -> bool {
    if hit_loop {
        return true;
    }
    let text_tokens = out_ids
        .iter()
        .position(|&id| id == asr_tag_id)
        .map_or(out_ids.len(), |pos| out_ids.len().saturating_sub(pos + 1));
    let max_plausible = (pcm_len * 10 / 16_000).saturating_add(18);
    text_tokens > max_plausible
}

fn feat_out_len(input_len: usize) -> usize {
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

fn build_sinusoidal_pos_emb(length: usize, channels: usize) -> Result<Array, VoiceError> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        #[allow(clippy::cast_precision_loss)]
        inv.push((-log_inc * (i as f64)).exp());
    }
    let mut data = vec![0.0_f32; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let angle = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                data[row + i] = angle.sin() as f32;
                data[row + half + i] = angle.cos() as f32;
            }
        }
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let arr = Array::from_slice(&data, &[length as i32, channels as i32])
        .as_dtype(Dtype::Float16)
        .map_err(|e| VoiceError::Mlx(format!("pos_emb cast failed: {e}")))?;
    eval([&arr]).map_err(|e| VoiceError::Mlx(format!("pos_emb eval failed: {e}")))?;
    Ok(arr)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lookup_prompt_draft_advances_cursor_past_repeated_tokens() {
        // Repeated token `99` (e.g. `的` / `，`) appears at index 1 and index 5.
        let primary = [10, 99, 20, 21, 22, 99, 30, 31, 32];
        let secondary = [50, 51, 52, 53];
        // At cursor=0, matching `99` picks the first span `[20, 21, 22]`.
        let (d1, pos1) = lookup_prompt_draft(&primary, &secondary, &[99], 0, 3);
        assert_eq!(d1, vec![20, 21, 22]);
        assert_eq!(pos1, Some(2));
        // After advancing cursor to 5, matching `99` picks the forward span `[30, 31, 32]`!
        let (d2, pos2) = lookup_prompt_draft(&primary, &secondary, &[99], 5, 3);
        assert_eq!(d2, vec![30, 31, 32]);
        assert_eq!(pos2, Some(6));
        // Secondary fallback works when primary has no match.
        let (d3, pos3) = lookup_prompt_draft(&primary, &secondary, &[50, 51], 5, 2);
        assert_eq!(d3, vec![52, 53]);
        assert_eq!(pos3, None);
    }

    #[test]
    fn test_detect_repetition_loop_single_and_multi_token() {
        // Normal speech with natural 2x repetition must never trigger.
        assert_eq!(detect_repetition_loop(&[10, 20, 30, 10, 20, 30]), None);
        assert_eq!(detect_repetition_loop(&[5, 5, 5, 5, 5, 5, 5]), None);

        // Single-token 8x run triggers and trims to 1 copy.
        assert_eq!(
            detect_repetition_loop(&[1, 2, 5, 5, 5, 5, 5, 5, 5, 5]),
            Some(3)
        );

        // 4-token cycle (`用户，继续，`) repeated 4x triggers and trims to 1 copy.
        let mut cycle = vec![100, 101];
        for _ in 0..4 {
            cycle.extend_from_slice(&[11, 12, 13, 12]);
        }
        assert_eq!(detect_repetition_loop(&cycle), Some(6));
    }

    #[test]
    fn test_is_suspicious_asr_output_token_rate_guard() {
        // 0.5s of audio (`8000` samples) allows at most 5 + 18 = 23 text tokens.
        let mut ok_ids = vec![151_704];
        ok_ids.extend(0..10);
        assert!(!is_suspicious_asr_output(&ok_ids, false, 151_704, 8_000));
        assert!(is_suspicious_asr_output(&ok_ids, true, 151_704, 8_000));

        // 40 tokens on 0.5s of audio is a clear prompt-echo hallucination.
        let mut echo_ids = vec![151_704];
        echo_ids.extend(0..40);
        assert!(is_suspicious_asr_output(&echo_ids, false, 151_704, 8_000));
    }

    #[test]
    fn test_parse_lora_tensor_key_supports_peft_and_mlx_conventions() {
        assert_eq!(
            parse_lora_tensor_key(
                "base_model.model.thinker.model.layers.0.self_attn.q_proj.lora_A.weight"
            ),
            Some(("model.layers.0.self_attn.q_proj".to_string(), false))
        );
        assert_eq!(
            parse_lora_tensor_key("thinker.audio_tower.layers.17.fc1.lora_B.weight"),
            Some(("audio_tower.layers.17.fc1".to_string(), true))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.lora_a"),
            Some(("model.layers.5.mlp.down_proj".to_string(), false))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.lora_b"),
            Some(("model.layers.5.mlp.down_proj".to_string(), true))
        );
        assert_eq!(
            parse_lora_tensor_key("model.layers.5.mlp.down_proj.weight"),
            None
        );
    }

    #[test]
    fn test_dual_path_lora_linear_matches_reference_sum() -> Result<(), Box<dyn std::error::Error>>
    {
        // Base W: [2, 3] = [[1, 0, 0], [0, 1, 0]]; x: [1, 3] = [2, 3, 4] -> base = [2, 3].
        // LoRA: A: [1, 3] = [1, 1, 1], B: [2, 1] = [[0.5], [-0.5]], scale = 2.0
        // -> (x @ A^T) = 9, delta = [9 * 1.0, 9 * -1.0] = [9, -9] -> total = [11, -6].
        let w_t = Array::from_slice(&[1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0], &[3, 2])
            .as_dtype(Dtype::Float16)?;
        let a_t = Array::from_slice(&[1.0_f32, 1.0, 1.0], &[3, 1]).as_dtype(Dtype::Float16)?;
        let b_t_scaled = Array::from_slice(&[1.0_f32, -1.0], &[1, 2]).as_dtype(Dtype::Float16)?;
        let lin = LinearWeight {
            inner: Linear::Dense { weight_t: w_t },
            bias: None,
            loras: vec![LoraOverlay { a_t, b_t_scaled }],
        };
        let x = Array::from_slice(&[2.0_f32, 3.0, 4.0], &[1, 3]).as_dtype(Dtype::Float16)?;
        let out = lin.forward(&x)?.as_dtype(Dtype::Float32)?;
        eval([&out])?;
        let vals = out.as_slice::<f32>();
        assert!((vals[0] - 11.0).abs() < 1e-2, "got {vals:?}");
        assert!((vals[1] - (-6.0)).abs() < 1e-2, "got {vals:?}");
        Ok(())
    }

    #[test]
    fn test_preview_cancel_and_spec_verify_packing() {
        let generation = AtomicU64::new(4);
        let tok = PreviewCancel::new(&generation, 4);
        assert!(!tok.is_cancelled());
        generation.fetch_add(1, Ordering::Release);
        assert!(tok.is_cancelled());

        assert_eq!(pack_spec_verify_ids(42, &[]), vec![42]);
        assert_eq!(
            pack_spec_verify_ids(42, &[10, 20, 30]),
            vec![42, 10, 20, 30, 0, 0, 0, 0]
        );
        assert_eq!(
            pack_spec_verify_ids(1, &[2, 3, 4, 5, 6, 7, 8]),
            vec![1, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn test_preview_verify_drafter_resyncs_past_mid_sentence_diff() {
        let preview: Vec<i32> = (100..130).collect();
        let mut drafter = PreviewVerifyDrafter::new(&preview);
        // Step 1: exact match on anchor 100 -> proposes 101..=107
        let p1 = drafter.propose(&[], 100, 7).unwrap_or_default();
        assert_eq!(p1, vec![101, 102, 103, 104, 105, 106, 107]);
        // Suppose token 103 mismatched (only 2 draft tokens 101, 102 accepted) -> next_tok = 999
        let _ = drafter.on_verify_result(&[100, 101, 102], &p1, 2, false, 999, None);
        assert!(!drafter.stop_on_mismatch());
        // Token 999 is a 1-token substitution: propose returns empty without aborting
        assert!(drafter.can_accept_anchor(999));
        let p_miss = drafter
            .propose(&[100, 101, 102], 999, 7)
            .unwrap_or_default();
        assert_eq!(p_miss, Vec::<i32>::new());
        assert!(!drafter.stop_when_empty());
        // Next token 104 resyncs cleanly into preview and proposes 105..=111!
        let p2 = drafter
            .propose(&[100, 101, 102, 999], 104, 7)
            .unwrap_or_default();
        assert_eq!(p2, vec![105, 106, 107, 108, 109, 110, 111]);
    }

    #[test]
    fn test_normalize_asr_lang_token_whitelists_chinese_and_none_only() {
        // (lang_id=11425, zh_id=8384, none_id=2232, asr_tag_id=151704)
        let wl = Some((11425, 8384, 2232, 151_704));
        let eos = &[151_645];
        // Token 1 after `language`: ` English` (6321) -> ` Chinese` (8384)
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 6321), 8384);
        // Token 1 after `language`: ` Arabic` (23456) / ` Korean` (34567) -> ` Chinese` (8384)
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 23456), 8384);
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 34567), 8384);
        // Token 1 after `language`: ` None` (silence) stays untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 2232), 2232);
        // Token 1 after `language`: ` Chinese` stays untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[11425], 8384), 8384);
        // EOS and `<asr_text>` stay untouched!
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425], 151_645),
            151_645
        );
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425], 151_704),
            151_704
        );
        // Later body tokens stay untouched!
        assert_eq!(
            normalize_asr_lang_token(wl, eos, &[11425, 8384, 123_455], 6321),
            6321
        );
        // Pass 2 `[APPEND]` / `[REWRITE]` outputs never start with `language` -> untouched!
        assert_eq!(normalize_asr_lang_token(wl, eos, &[999], 6321), 6321);
    }

    #[test]
    fn test_is_pass1_prompt_echo_catches_id1257_without_false_positives() {
        let prompt = "git, rust, qwen4-rs, mycode, agy, invoking, esc, diff, ctrl, cellis";
        // Live #1257 verbatim prompt copy
        assert!(is_pass1_prompt_echo(prompt, prompt));
        // Partial prefix prompt copy
        assert!(is_pass1_prompt_echo("git, rust, qwen4-rs", prompt));
        // Space-separated ordered prompt copy
        assert!(is_pass1_prompt_echo("git rust qwen4-rs mycode agy", prompt));
        // Normal user sentences mentioning 1-2 prompt terms MUST NOT trigger!
        assert!(!is_pass1_prompt_echo("GitHub CI 的问题搞定了吗？", prompt));
        assert!(!is_pass1_prompt_echo(
            "帮我看看 rust 里的 git diff 有没有问题。",
            prompt
        ));
        assert!(!is_pass1_prompt_echo("今天把 qwen4-rs 编过了。", prompt));
    }
}
