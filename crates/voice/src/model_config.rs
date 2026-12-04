//! Backend-neutral voice-pack configuration schema and the lock-free preview-cancellation probe.
//!
//! Moved verbatim out of `model.rs` (L38-148) so shared code compiles without any backend.

use std::{
    fs,
    path::Path,
    sync::atomic::{AtomicU64, Ordering},
};

use serde::{Deserialize, Serialize};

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
pub(crate) struct LoraAdapterConfig {
    pub(crate) scale: Option<f32>,
    pub(crate) alpha: Option<f32>,
    pub(crate) rank: Option<usize>,
}

/// Normalizes PEFT / MLX `LoRA` tensor keys into `(layer_prefix, is_b)` pairs, accepting both
/// `HuggingFace` PEFT (`base_model.model.thinker.<p>.lora_A.weight`) and compact MLX
/// (`<p>.lora_a` / `<p>.lora_b`) conventions.
pub(crate) fn parse_lora_tensor_key(key: &str) -> Option<(String, bool)> {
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

/// Reads the human-readable voice model version stamp (`manifest.json`'s `model_version` or
/// `pack_id@sha8`) and appends any attached external `LoRA` adapter names.
pub(crate) fn resolve_model_version(dir: &Path, lora_names: &[String]) -> String {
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
