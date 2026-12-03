//! Configuration schemas (`ModelConfig`, `QuantizationConfig`) and synthetic `TinyModelBuilder`
//! test bundle generator for Chime's MLX Metal Qwen3/Qwen2.5 rerankers.

use std::{collections::HashMap, path::Path};

use safetensors::{Dtype, tensor::TensorView};
use serde::{Deserialize, Serialize};

use crate::NeuralError;

/// Optional MLX affine quantization metadata (`group_size = 64, bits = 4`, with optional
/// mixed-precision override for `embed_tokens` / tied `lm_head`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct QuantizationConfig {
    /// Group size along input dimension for transformer layers (typically `64` or `32`).
    pub group_size: i32,
    /// Bits per quantized weight for transformer layers (`4`, `6`, or `8`).
    pub bits: i32,
    /// Optional precision override for `embed_tokens` and tied `lm_head` (`4`, `6`, `8`, or `16`
    /// when stored as dense `FP16`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_bits: Option<i32>,
    /// Optional group size override for `embed_tokens` and tied `lm_head`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub embed_group_size: Option<i32>,
}

/// Hyperparameters for the compact Causal Transformer reranker (`config.json`).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelConfig {
    /// Hidden embedding dimension (`d_model`, e.g. 1024 for `Qwen3-0.6B`).
    pub hidden_size: usize,
    /// `SwiGLU` intermediate dimension (`d_ff`, e.g. 3072 for `Qwen3-0.6B`).
    pub intermediate_size: usize,
    /// Number of transformer decoder blocks.
    pub num_hidden_layers: usize,
    /// Number of query attention heads.
    pub num_attention_heads: usize,
    /// Number of key/value heads (Grouped-Query Attention).
    pub num_key_value_heads: usize,
    /// Optional explicit per-head dimension (`128` in `Qwen3-0.6B`, `None` defaults to
    /// `hidden_size / num_attention_heads`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Compact vocabulary size (e.g. 24,576).
    pub vocab_size: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// Rotary embedding base frequency (`theta`).
    pub rope_theta: f32,
    /// Optional native MLX 4-bit/8-bit quantization config.
    #[serde(default)]
    pub quantization: Option<QuantizationConfig>,
    /// Optional conditioning mode (e.g. `"pinyin_char_v1"` for full-sentence Pinyin lookahead).
    #[serde(default)]
    pub conditioning: Option<String>,
    /// Optional Self-Normalizing LM Head constant `C ≈ E[logsumexp(logits)]`. When set on a
    /// tied-embedding model, the backend LM skips the full `[B, vocab_size]` `lm_head`
    /// projection + `logsumexp` and evaluates only the allowed candidate rows (`h @ E_sub^T - C`).
    #[serde(default)]
    pub snlm_log_z: Option<f32>,
}

impl ModelConfig {
    /// Returns the explicit `head_dim` if configured (`Qwen3`), or `hidden_size /
    /// num_attention_heads`.
    #[must_use]
    pub const fn effective_head_dim(&self) -> usize {
        match self.head_dim {
            Some(hd) if hd > 0 => hd,
            _ => self.hidden_size / self.num_attention_heads,
        }
    }

    /// Returns true if this bundle was trained for Pinyin-conditioned decoding (`pinyin_char_v1`).
    #[must_use]
    pub fn is_pinyin_conditioned(&self) -> bool {
        self.conditioning.as_deref() == Some("pinyin_char_v1")
    }
}

/// Helper to create a valid Qwen2.5-arch `.safetensors` reranker bundle for tests and local
/// bootstrapping.
#[derive(Debug)]
pub struct TinyModelBuilder;

impl TinyModelBuilder {
    /// Writes a self-contained tiny Qwen2.5-arch bundle (`config.json`, `vocab.json`,
    /// `model.safetensors`) encoding contextual associations `associations` (e.g. `[("端侧",
    /// "量化")]`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if serialization or file writing fails.
    #[allow(clippy::too_many_lines)]
    pub fn write_demo_bundle(
        out_dir: &Path,
        associations: &[(&str, &str)],
    ) -> Result<(), NeuralError> {
        std::fs::create_dir_all(out_dir)?;
        let mut vocab_list: Vec<String> = vec![
            "<bos>".into(),
            "<unk>".into(),
            "端侧".into(),
            "模型".into(),
            "量化".into(),
            "亮化".into(),
            "帮我".into(),
            "review".into(),
            "这个".into(),
            "PR".into(),
            "个人".into(),
            "macOS".into(),
            "GitHub".into(),
        ];
        for &(ctx, tgt) in associations {
            if !vocab_list.iter().any(|s| s == ctx) {
                vocab_list.push(ctx.to_string());
            }
            if !vocab_list.iter().any(|s| s == tgt) {
                vocab_list.push(tgt.to_string());
            }
        }

        let d = 16usize;
        let ff = 32usize;
        let v = vocab_list.len();
        let cfg = ModelConfig {
            hidden_size: d,
            intermediate_size: ff,
            num_hidden_layers: 1,
            num_attention_heads: 2,
            num_key_value_heads: 2,
            head_dim: None,
            vocab_size: v,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quantization: None,
            conditioning: None,
            snlm_log_z: None,
        };

        // Construct orthogonal basis embeddings so context -> target associations score
        // deterministically higher!
        let mut embed = vec![0.0f32; v * d];
        for tok_idx in 0..v {
            embed[tok_idx * d + (tok_idx % d)] = 1.0;
        }
        let mut lm_head = embed.clone();
        for &(ctx_word, tgt_word) in associations {
            if let (Some(c_idx), Some(t_idx)) = (
                vocab_list.iter().position(|w| w == ctx_word),
                vocab_list.iter().position(|w| w == tgt_word),
            ) {
                lm_head[t_idx * d + (c_idx % d)] += 3.5;
            }
        }

        let ones_d = vec![1.0f32; d];
        let zeros_dd = vec![0.0f32; d * d];
        let zeros_ffd = vec![0.0f32; ff * d];

        let mut raw_tensors: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        insert_f32_tensor(
            &mut raw_tensors,
            "model.embed_tokens.weight",
            vec![v, d],
            &embed,
        );
        insert_f32_tensor(&mut raw_tensors, "model.norm.weight", vec![d], &ones_d);
        insert_f32_tensor(&mut raw_tensors, "lm_head.weight", vec![v, d], &lm_head);
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.input_layernorm.weight",
            vec![d],
            &ones_d,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.q_proj.weight",
            vec![d, d],
            &zeros_dd,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.k_proj.weight",
            vec![d, d],
            &zeros_dd,
        );
        // Set v_proj and o_proj slightly positive so attention averages context!
        let mut eye_dd = vec![0.0f32; d * d];
        for i in 0..d {
            eye_dd[i * d + i] = 0.6;
        }
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.v_proj.weight",
            vec![d, d],
            &eye_dd,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.self_attn.o_proj.weight",
            vec![d, d],
            &eye_dd,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.post_attention_layernorm.weight",
            vec![d],
            &ones_d,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.gate_proj.weight",
            vec![ff, d],
            &zeros_ffd,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.up_proj.weight",
            vec![ff, d],
            &zeros_ffd,
        );
        insert_f32_tensor(
            &mut raw_tensors,
            "model.layers.0.mlp.down_proj.weight",
            vec![d, ff],
            &zeros_ffd,
        );

        let views: Vec<(&str, TensorView<'_>)> = raw_tensors
            .iter()
            .filter_map(|(name, (shape, bytes))| {
                TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .ok()
                    .map(|tv| (name.as_str(), tv))
            })
            .collect();
        let serialized = safetensors::serialize(views, None)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;

        std::fs::write(
            out_dir.join("config.json"),
            serde_json::to_vec_pretty(&cfg)?,
        )?;
        std::fs::write(
            out_dir.join("vocab.json"),
            serde_json::to_vec_pretty(&vocab_list)?,
        )?;
        std::fs::write(out_dir.join("model.safetensors"), serialized)?;
        Ok(())
    }
}

impl TinyModelBuilder {
    /// Writes a synthetic Rank-`rank` `LoRA` adapter (`lora.safetensors`) across layer 0
    /// `gate_proj`, `up_proj` and `down_proj`, using the backend-neutral `safetensors` writer.
    ///
    /// Replaces the `mlx_rs::Array::save_safetensors` code that used to live inside the
    /// `chime-neural` unit tests, so the same test runs on every backend. The tensor values are
    /// the exact formulas of the original test.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if serialization or file writing fails.
    pub fn write_demo_lora(
        path: &Path,
        hidden: usize,
        intermediate: usize,
        rank: usize,
    ) -> Result<(), NeuralError> {
        let (d, inter) = (hidden, intermediate);
        let mlp_in_low: Vec<f32> = (0..rank * d)
            .map(|i| if i % 2 == 0 { 0.45 } else { -0.25 })
            .collect();
        let mlp_out_low: Vec<f32> = (0..inter * rank)
            .map(|i| if i % 3 == 0 { 0.55 } else { 0.15 })
            .collect();
        let down_in_low: Vec<f32> = (0..rank * inter)
            .map(|i| if i % 3 == 0 { 0.4 } else { -0.2 })
            .collect();
        let down_out_low: Vec<f32> = (0..d * rank)
            .map(|i| if i % 2 == 0 { 0.5 } else { -0.35 })
            .collect();
        let mut raw: HashMap<String, (Vec<usize>, Vec<u8>)> = HashMap::new();
        for proj in ["gate_proj", "up_proj"] {
            insert_f32_tensor(
                &mut raw,
                &format!("model.layers.0.mlp.{proj}.lora_A"),
                vec![rank, d],
                &mlp_in_low,
            );
            insert_f32_tensor(
                &mut raw,
                &format!("model.layers.0.mlp.{proj}.lora_B"),
                vec![inter, rank],
                &mlp_out_low,
            );
        }
        insert_f32_tensor(
            &mut raw,
            "model.layers.0.mlp.down_proj.lora_A",
            vec![rank, inter],
            &down_in_low,
        );
        insert_f32_tensor(
            &mut raw,
            "model.layers.0.mlp.down_proj.lora_B",
            vec![d, rank],
            &down_out_low,
        );
        let views: Vec<(&str, TensorView<'_>)> = raw
            .iter()
            .filter_map(|(name, (shape, bytes))| {
                TensorView::new(Dtype::F32, shape.clone(), bytes)
                    .ok()
                    .map(|tv| (name.as_str(), tv))
            })
            .collect();
        let serialized = safetensors::serialize(views, None)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        std::fs::write(path, serialized)?;
        Ok(())
    }
}

fn insert_f32_tensor(
    map: &mut HashMap<String, (Vec<usize>, Vec<u8>)>,
    name: &str,
    shape: Vec<usize>,
    values: &[f32],
) {
    let bytes: Vec<u8> = values.iter().flat_map(|f| f.to_le_bytes()).collect();
    map.insert(name.to_string(), (shape, bytes));
}
