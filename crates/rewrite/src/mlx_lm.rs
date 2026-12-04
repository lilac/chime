//! MLX implementation of the rewrite decoder seam ([`ChatLm`]): Qwen3 Instruct layers with fused
//! QKV / gate-up projections, optional rewrite `LoRA` overlays and the chunked KV cache.
//!
//! Moved out of `model.rs` (layers, weight loading, `forward_tokens`, greedy argmax); every tensor
//! op is unchanged.

use std::{collections::HashMap, fs, path::Path};

use chime_mlx::{
    ChunkedKvCache, Embedding, Linear, LoraOverlay, QuantConfig, eval_batch, mlx_dim, take_tensor,
    transpose_2d,
};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::{ScaledDotProductAttentionMask, rms_norm, rope, scaled_dot_product_attention},
    nn::silu,
    ops::indexing::{TryIndexOp, argmax_axis},
    transforms::eval,
};
use serde::Deserialize;

use crate::{
    RewriteError,
    backend::ChatLm,
    model::{Qwen3Config, SamplingConfig, sample_from_host_logits},
};

#[derive(Debug, Clone)]
struct Qwen3Layer {
    input_norm: Array,
    qkv_proj: Linear,
    q_bias: Option<Array>,
    q_norm: Option<Array>,
    k_bias: Option<Array>,
    k_norm: Option<Array>,
    v_bias: Option<Array>,
    o_proj: Linear,
    post_attn_norm: Array,
    gate_up_proj: Linear,
    down_proj: Linear,
    q_lora: Vec<LoraOverlay>,
    v_lora: Vec<LoraOverlay>,
    o_lora: Vec<LoraOverlay>,
    down_lora: Vec<LoraOverlay>,
}

#[derive(Debug, Deserialize)]
struct RewriteLoraConfig {
    #[serde(default)]
    rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    scale: Option<f32>,
}

struct RawLoraBundle {
    tensors: HashMap<String, Array>,
    scale: f32,
}

fn load_optional_rewrite_lora(model_dir: &Path) -> Result<Option<RawLoraBundle>, RewriteError> {
    let st_path = model_dir.join("rewrite_lora.safetensors");
    if !st_path.is_file() {
        return Ok(None);
    }
    let scale = {
        let cfg_path = model_dir.join("rewrite_lora_config.json");
        if cfg_path.is_file() {
            let bytes = fs::read(&cfg_path).map_err(|e| {
                RewriteError::InvalidPack(format!("failed to read {}: {e}", cfg_path.display()))
            })?;
            let cfg: RewriteLoraConfig = serde_json::from_slice(&bytes)?;
            cfg.scale.unwrap_or_else(|| match (cfg.alpha, cfg.rank) {
                (Some(a), Some(r)) if r > 0.0 => a / r,
                _ => 1.0,
            })
        } else {
            1.0
        }
    };
    let tensors = Array::load_safetensors(&st_path)
        .map_err(|e| RewriteError::Mlx(format!("failed to load {}: {e}", st_path.display())))?;
    Ok(Some(RawLoraBundle { tensors, scale }))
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

fn apply_bias_opt(x: Array, bias: Option<&Array>) -> Result<Array, RewriteError> {
    match bias {
        Some(b) => x.add(b).map_err(mlx_err),
        None => Ok(x),
    }
}

impl Qwen3Layer {
    fn load(
        raw: &mut HashMap<String, Array>,
        lora_raw: &mut Option<RawLoraBundle>,
        idx: usize,
        qcfg: Option<QuantConfig>,
    ) -> Result<Self, RewriteError> {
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
        Ok(Self {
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

    fn forward_mlp(
        &self,
        after_attn: &Array,
        inter_dim: i32,
        eps: f32,
    ) -> Result<Array, RewriteError> {
        let post = rms_norm(after_attn, Some(&self.post_attn_norm), eps).map_err(mlx_err)?;
        let gu = self.gate_up_proj.forward(&post)?;
        let gate_raw = gu.try_index((.., .., ..inter_dim)).map_err(mlx_err)?;
        let up = gu
            .try_index((.., .., inter_dim..(inter_dim * 2)))
            .map_err(mlx_err)?;
        let gated = silu(&gate_raw)
            .map_err(mlx_err)?
            .multiply(&up)
            .map_err(mlx_err)?;
        let down = self
            .down_proj
            .forward_with_bias_and_loras(&gated, None, &self.down_lora)?;
        after_attn.add(&down).map_err(mlx_err)
    }

    fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.qkv_proj.collect_arrays(out);
        self.gate_up_proj.collect_arrays(out);
        for lora in self
            .q_lora
            .iter()
            .chain(self.v_lora.iter())
            .chain(self.o_lora.iter())
            .chain(self.down_lora.iter())
        {
            out.push(&lora.a_t);
            out.push(&lora.b_t_scaled);
        }
    }
}

/// MLX Qwen3 Instruct decoder.
#[derive(Debug)]
pub struct MlxChatLm {
    config: Qwen3Config,
    embed_tokens: Embedding,
    layers: Vec<Qwen3Layer>,
    final_norm: Array,
    lm_head: Linear,
}

impl ChatLm for MlxChatLm {
    type Kv = Vec<ChunkedKvCache>;
    type Logits = Array;

    fn load(model_dir: &Path, config: &Qwen3Config) -> Result<Self, RewriteError> {
        let mut raw = load_safetensors_dir(model_dir)?;
        let mut lora_raw = load_optional_rewrite_lora(model_dir)?;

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
            layers.push(Qwen3Layer::load(&mut raw, &mut lora_raw, idx, qcfg)?);
        }

        // Single batched Metal eval across all fused projections and optional LoRA overlays.
        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 14 + 1);
        for layer in &layers {
            layer.collect_eval_arrays(&mut to_eval);
        }
        to_eval.push(&final_norm);
        eval_batch(&to_eval)?;

        Ok(Self {
            config: config.clone(),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
        })
    }

    fn new_kv(&self) -> Vec<ChunkedKvCache> {
        (0..self.config.num_hidden_layers)
            .map(|_| ChunkedKvCache::new())
            .collect()
    }

    fn forward_tokens(
        &self,
        tokens: &[i32],
        caches: &mut Vec<ChunkedKvCache>,
    ) -> Result<Array, RewriteError> {
        self.forward_tokens_impl(tokens, caches)
    }

    fn sample_next(
        &self,
        logits: &Array,
        sampling: &SamplingConfig,
        rng_state: &mut u64,
    ) -> Result<u32, RewriteError> {
        if sampling.temperature <= 1e-5 {
            let tok_arr = argmax_axis(logits, -1, false)
                .and_then(|a| a.reshape(&[]))
                .and_then(|a| a.as_dtype(MlxDtype::Uint32))
                .map_err(mlx_err)?;
            eval([&tok_arr]).map_err(mlx_err)?;
            return tok_arr
                .as_slice::<u32>()
                .first()
                .copied()
                .ok_or_else(|| RewriteError::Mlx("empty argmax output".into()));
        }
        let logits_f32 = if logits.dtype() == MlxDtype::Float32 {
            logits.clone()
        } else {
            logits.as_dtype(MlxDtype::Float32).map_err(mlx_err)?
        };
        eval([&logits_f32]).map_err(mlx_err)?;
        let vals = logits_f32.as_slice::<f32>();
        if vals.is_empty() {
            return Err(RewriteError::Mlx("empty logits slice".into()));
        }
        Ok(sample_from_host_logits(vals, sampling, rng_state))
    }
}

impl MlxChatLm {
    fn forward_tokens_impl(
        &self,
        tokens: &[i32],
        caches: &mut [ChunkedKvCache],
    ) -> Result<Array, RewriteError> {
        let step_len = mlx_dim("step_len", tokens.len())?;
        let d_model = mlx_dim("hidden_size", self.config.hidden_size)?;
        let n_heads = mlx_dim("num_attention_heads", self.config.num_attention_heads)?;
        let n_kv = mlx_dim("num_key_value_heads", self.config.num_key_value_heads)?;
        let head_dim = mlx_dim("head_dim", self.config.effective_head_dim())?;
        let inter_dim = mlx_dim("intermediate_size", self.config.intermediate_size)?;
        let vocab_size = mlx_dim("vocab_size", self.config.vocab_size)?;

        let q_out_dim = n_heads * head_dim;
        let kv_out_dim = n_kv * head_dim;
        #[allow(clippy::cast_precision_loss)]
        let scale = 1.0_f32 / (head_dim as f32).sqrt();
        let eps = self.config.rms_norm_eps;
        let rope_theta = self.config.rope_theta;

        let mut hidden = self
            .embed_tokens
            .lookup_batch(tokens, 1, step_len, d_model)?;

        for (layer, cache) in self.layers.iter().zip(caches.iter_mut()) {
            let offset = cache.offset();
            let normed = rms_norm(&hidden, Some(&layer.input_norm), eps).map_err(mlx_err)?;
            let qkv = layer.qkv_proj.forward(&normed)?;

            let q_end = q_out_dim;
            let k_end = q_end + kv_out_dim;
            let v_end = k_end + kv_out_dim;

            let q_lin = apply_bias_opt(
                Linear::apply_loras(
                    qkv.try_index((.., .., ..q_end)).map_err(mlx_err)?,
                    &normed,
                    &layer.q_lora,
                )?,
                layer.q_bias.as_ref(),
            )?;
            let k_lin = apply_bias_opt(
                qkv.try_index((.., .., q_end..k_end)).map_err(mlx_err)?,
                layer.k_bias.as_ref(),
            )?;
            let v_lin = apply_bias_opt(
                Linear::apply_loras(
                    qkv.try_index((.., .., k_end..v_end)).map_err(mlx_err)?,
                    &normed,
                    &layer.v_lora,
                )?,
                layer.v_bias.as_ref(),
            )?;

            let mut q_reshaped = q_lin
                .reshape(&[1, step_len, n_heads, head_dim])
                .map_err(mlx_err)?;
            if let Some(qn) = &layer.q_norm {
                q_reshaped = rms_norm(&q_reshaped, Some(qn), eps).map_err(mlx_err)?;
            }
            let q_heads = q_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;

            let mut k_reshaped = k_lin
                .reshape(&[1, step_len, n_kv, head_dim])
                .map_err(mlx_err)?;
            if let Some(kn) = &layer.k_norm {
                k_reshaped = rms_norm(&k_reshaped, Some(kn), eps).map_err(mlx_err)?;
            }
            let k_heads = k_reshaped.transpose_axes(&[0, 2, 1, 3]).map_err(mlx_err)?;

            let v_heads = v_lin
                .reshape(&[1, step_len, n_kv, head_dim])
                .map_err(mlx_err)?
                .transpose_axes(&[0, 2, 1, 3])
                .map_err(mlx_err)?;

            let q_rope =
                rope(&q_heads, head_dim, false, rope_theta, 1.0, offset, None).map_err(mlx_err)?;
            let k_rope =
                rope(&k_heads, head_dim, false, rope_theta, 1.0, offset, None).map_err(mlx_err)?;

            let (k_full, v_full) = cache.update_and_fetch(&k_rope, &v_heads)?;

            let mask = (step_len > 1).then_some(ScaledDotProductAttentionMask::Causal);
            let attn = scaled_dot_product_attention(&q_rope, &k_full, &v_full, scale, mask, None)
                .map_err(mlx_err)?;
            let attn_flat = attn
                .transpose_axes(&[0, 2, 1, 3])
                .map_err(mlx_err)?
                .reshape(&[1, step_len, q_out_dim])
                .map_err(mlx_err)?;
            let attn_proj =
                layer
                    .o_proj
                    .forward_with_bias_and_loras(&attn_flat, None, &layer.o_lora)?;
            let after_attn = hidden.add(&attn_proj).map_err(mlx_err)?;
            hidden = layer.forward_mlp(&after_attn, inter_dim, eps)?;
        }

        let last_h = hidden
            .try_index((.., (step_len - 1)..step_len, ..))
            .map_err(mlx_err)?;
        let out_norm = rms_norm(&last_h, Some(&self.final_norm), eps).map_err(mlx_err)?;
        let logits = self
            .lm_head
            .forward(&out_norm)?
            .reshape(&[vocab_size])
            .map_err(mlx_err)?;
        Ok(logits)
    }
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

fn mlx_err(err: impl std::fmt::Display) -> RewriteError {
    RewriteError::Mlx(err.to_string())
}
