//! Shared 1-layer / multi-layer (`EAGLE-3 2L`) speculative draft head on Apple Silicon MLX.
//!
//! Used by both:
//! - `chime-neural` (`EagleGhostHead`: 1L & v0.24 2L Ghost-Tab phrase continuation), and
//! - `chime-voice` (`EagleVoiceDrafter`: 1L & v0.24 2L `2.744 tok/verify` lossless speculative Pass
//!   1 / Pass 2 drafting).
//!
//! Tensor layout matches `tools/train_asr_eagle_draft.py::EagleASRDraftLayer::export_bundle`
//! (`eagle.fc`, `eagle.{input_norm,q_proj,...}`, optional `eagle.extra_layers.{i}.*`, and
//! `eagle.out_norm.weight`), with fused `qkv_proj` + `gate_up_proj`, single batched `eval_batch`,
//! and incremental per-layer [`ChunkedKvCache`] with O(1) truncation on verification divergence.

use std::{collections::HashMap, fs, path::Path};

use mlx_rs::{
    Array, Dtype,
    fast::rms_norm,
    ops::{
        concatenate,
        indexing::{TryIndexOp, argmax_axis},
    },
    transforms::eval,
};
use serde::Deserialize;

use crate::{
    ChunkedKvCache, Linear, MlxError, QuantConfig, Qwen3AttnConfig, Qwen3Layer, eval_batch,
    map_mlx_err, mlx_dim, take_tensor,
};

/// Deserialized `eagle_config.json` metadata.
#[derive(Debug, Clone, Deserialize)]
pub struct EagleConfig {
    /// Number of transformer layers in the EAGLE draft head (`1` for legacy 1L, `2` for v0.24 2L).
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// MLP intermediate dimension (`2048` default).
    #[serde(default = "default_inter_size")]
    pub inter_size: usize,
    /// Optional explicit attention head count (falls back to backbone config when `None`).
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    /// Optional explicit KV head count (falls back to backbone config when `None`).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Optional explicit head dimension (falls back to backbone config when `None`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Optional explicit `RMSNorm` epsilon (falls back to backbone config when `None`).
    #[serde(default)]
    pub rms_norm_eps: Option<f32>,
    /// Optional explicit `RoPE` base theta (falls back to backbone config when `None`).
    #[serde(default)]
    pub rope_theta: Option<f32>,
    /// Optional MLX affine quantization config (`group_size`, `bits`).
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Optional separate quantization config for `eagle.shortlist_head` (defaults to
    /// `quantization`).
    #[serde(default)]
    pub shortlist_quantization: Option<QuantConfig>,
    /// Optional shortlist vocabulary token IDs (`K`, e.g., `4096`) mapping rows of
    /// `eagle.shortlist_head` back to backbone vocabulary token IDs (Paper H10 bandwidth-safe
    /// speculative drafting).
    #[serde(default)]
    pub shortlist_ids: Option<Vec<i32>>,
}

const fn default_num_layers() -> usize {
    1
}

const fn default_inter_size() -> usize {
    2048
}

impl Default for EagleConfig {
    fn default() -> Self {
        Self {
            num_layers: 1,
            inter_size: 2048,
            num_attention_heads: None,
            num_key_value_heads: None,
            head_dim: None,
            rms_norm_eps: None,
            rope_theta: None,
            quantization: None,
            shortlist_quantization: None,
            shortlist_ids: None,
        }
    }
}

/// Backbone geometry parameters used as defaults when `eagle_config.json` omits them.
#[derive(Debug, Clone, Copy)]
pub struct EagleBackboneShape {
    /// Query attention head count.
    pub num_attention_heads: usize,
    /// Key/value attention head count.
    pub num_key_value_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// `RoPE` base theta.
    pub rope_theta: f32,
}

fn load_eagle_layer(
    raw: &mut HashMap<String, Array>,
    prefix: &str,
    qcfg: Option<QuantConfig>,
) -> Result<Qwen3Layer, MlxError> {
    let input_norm = take_tensor(raw, &format!("{prefix}.input_norm.weight"))?;
    let q_proj = Linear::load(raw, &format!("{prefix}.q_proj"), qcfg)?;
    let k_proj = Linear::load(raw, &format!("{prefix}.k_proj"), qcfg)?;
    let v_proj = Linear::load(raw, &format!("{prefix}.v_proj"), qcfg)?;
    let qkv_proj = Linear::concat_outputs_lazy(&[&q_proj, &k_proj, &v_proj])?;
    let q_norm = Some(take_tensor(raw, &format!("{prefix}.q_norm.weight"))?);
    let k_norm = Some(take_tensor(raw, &format!("{prefix}.k_norm.weight"))?);
    let o_proj = Linear::load(raw, &format!("{prefix}.o_proj"), qcfg)?;
    let post_attn_norm = take_tensor(raw, &format!("{prefix}.post_norm.weight"))?;
    let gate_proj = Linear::load(raw, &format!("{prefix}.gate_proj"), qcfg)?;
    let up_proj = Linear::load(raw, &format!("{prefix}.up_proj"), qcfg)?;
    let gate_up_proj = Linear::concat_outputs_lazy(&[&gate_proj, &up_proj])?;
    let down_proj = Linear::load(raw, &format!("{prefix}.down_proj"), qcfg)?;
    Ok(Qwen3Layer {
        input_norm,
        qkv_proj,
        q_bias: None,
        q_norm,
        k_bias: None,
        k_norm,
        v_bias: None,
        o_proj,
        post_attn_norm,
        gate_up_proj,
        down_proj,
        q_lora: Vec::new(),
        v_lora: Vec::new(),
        o_lora: Vec::new(),
        down_lora: Vec::new(),
    })
}

/// Per-layer incremental KV cache state for [`EagleDraftHead`].
#[derive(Debug, Clone)]
pub struct EagleKvState {
    caches: Vec<ChunkedKvCache>,
}

impl EagleKvState {
    /// Creates an empty KV state with one [`ChunkedKvCache`] per EAGLE layer.
    #[must_use]
    pub fn new(num_layers: usize) -> Self {
        Self {
            caches: (0..num_layers).map(|_| ChunkedKvCache::new()).collect(),
        }
    }

    /// Returns the number of cached sequence positions.
    #[must_use]
    pub fn offset(&self) -> i32 {
        self.caches.first().map_or(0, ChunkedKvCache::offset)
    }

    /// Rewinds every layer's KV cache to `new_offset` in O(1) without reallocating Metal buffers.
    pub fn truncate(&mut self, new_offset: i32) {
        for cache in &mut self.caches {
            cache.truncate(new_offset);
        }
    }
}

/// Shared 1-layer or multi-layer (`EAGLE-3 2L`) speculative draft head.
#[derive(Debug, Clone)]
pub struct EagleDraftHead {
    fc: Linear,
    layers: Vec<Qwen3Layer>,
    out_norm: Array,
    shortlist_head: Option<(Linear, Vec<i32>)>,
    n_heads: i32,
    n_kv: i32,
    head_dim: i32,
    inter_size: i32,
    eps: f32,
    rope_theta: f32,
}

impl EagleDraftHead {
    /// Loads an EAGLE draft head from `st_path` and optional `cfg_path` (`eagle_config.json`),
    /// auto-detecting `1`-layer vs `2+`-layer (`eagle.extra_layers.*`) architectures.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if files cannot be read, parsed, or fused onto Metal.
    pub fn load(
        st_path: &Path,
        cfg_path: Option<&Path>,
        backbone: EagleBackboneShape,
    ) -> Result<Self, MlxError> {
        let ecfg: EagleConfig = if let Some(cp) = cfg_path
            && cp.is_file()
        {
            let bytes = fs::read(cp)
                .map_err(|e| MlxError::Mlx(format!("failed to read {}: {e}", cp.display())))?;
            serde_json::from_slice(&bytes)
                .map_err(|e| MlxError::Mlx(format!("invalid {}: {e}", cp.display())))?
        } else {
            EagleConfig::default()
        };

        let mut raw = Array::load_safetensors(st_path).map_err(|e| {
            MlxError::Mlx(format!(
                "MLX load_safetensors {} failed: {e}",
                st_path.display()
            ))
        })?;
        let qcfg = ecfg.quantization;
        let fc = Linear::load(&mut raw, "eagle.fc", qcfg)?;

        let mut layers = Vec::with_capacity(ecfg.num_layers.max(1));
        layers.push(load_eagle_layer(&mut raw, "eagle", qcfg)?);

        // Load any extra EAGLE-3 layers (`eagle.extra_layers.0.*`, `1.*`, ...), stopping cleanly
        // when no more extra layer keys exist even if `num_layers` wasn't explicitly set.
        let mut extra_idx = 0usize;
        loop {
            let prefix = format!("eagle.extra_layers.{extra_idx}");
            if !raw.contains_key(&format!("{prefix}.input_norm.weight")) {
                break;
            }
            layers.push(load_eagle_layer(&mut raw, &prefix, qcfg)?);
            extra_idx += 1;
        }

        let out_norm = take_tensor(&mut raw, "eagle.out_norm.weight")?;

        let shortlist_head = if let Some(ids) = ecfg.shortlist_ids
            && !ids.is_empty()
            && raw.contains_key("eagle.shortlist_head.weight")
        {
            let sq = ecfg.shortlist_quantization.or(qcfg);
            let head = Linear::load(&mut raw, "eagle.shortlist_head", sq)?;
            Some((head, ids))
        } else {
            None
        };

        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 10 + 4);
        for layer in &layers {
            layer.collect_eval_arrays(&mut to_eval);
        }
        to_eval.push(&out_norm);
        if let Some((head, _)) = &shortlist_head {
            head.collect_arrays(&mut to_eval);
        }
        eval_batch(&to_eval)?;

        let n_heads = mlx_dim(
            "eagle.num_attention_heads",
            ecfg.num_attention_heads
                .unwrap_or(backbone.num_attention_heads),
        )?;
        let n_kv = mlx_dim(
            "eagle.num_key_value_heads",
            ecfg.num_key_value_heads
                .unwrap_or(backbone.num_key_value_heads),
        )?;
        let head_dim = mlx_dim("eagle.head_dim", ecfg.head_dim.unwrap_or(backbone.head_dim))?;
        let inter_size = mlx_dim("eagle.inter_size", ecfg.inter_size)?;

        Ok(Self {
            fc,
            layers,
            out_norm,
            shortlist_head,
            n_heads,
            n_kv,
            head_dim,
            inter_size,
            eps: ecfg.rms_norm_eps.unwrap_or(backbone.rms_norm_eps),
            rope_theta: ecfg.rope_theta.unwrap_or(backbone.rope_theta),
        })
    }

    /// Returns the number of transformer layers in this draft head (`1` or `2`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.layers.len()
    }

    /// Returns whether this draft head includes a dedicated Top-K shortlist output head.
    #[must_use]
    pub const fn has_shortlist_head(&self) -> bool {
        self.shortlist_head.is_some()
    }

    /// Projects `h_hat` (`[1, 1, D]`) through the optional bandwidth-safe Top-K `shortlist_head`,
    /// returning the mapped backbone token ID directly (`Ok(Some(tid))`), or `Ok(None)` when this
    /// draft head delegates projection to the backbone's tied `lm_head`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if the MLX projection, argmax, or shortlist index lookup fails.
    pub fn project_shortlist_argmax(&self, h_hat: &Array) -> Result<Option<i32>, MlxError> {
        let Some((head, ids)) = self.shortlist_head.as_ref() else {
            return Ok(None);
        };
        let logits = head.forward(h_hat)?;
        let idx_arr = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(map_mlx_err)?;
        eval([&idx_arr]).map_err(map_mlx_err)?;
        let idx_i32 = idx_arr.item_cast::<i32>();
        let idx = usize::try_from(idx_i32).map_err(|_| {
            MlxError::Mlx(format!("negative eagle shortlist argmax index: {idx_i32}"))
        })?;
        let tid = *ids.get(idx).ok_or_else(|| {
            MlxError::Mlx(format!(
                "eagle shortlist argmax {idx} out of bounds (len={})",
                ids.len()
            ))
        })?;
        Ok(Some(tid))
    }

    /// Creates a fresh [`EagleKvState`] matching this draft head's layer count.
    #[must_use]
    pub fn new_kv_state(&self) -> EagleKvState {
        EagleKvState::new(self.layers.len())
    }

    /// Advances the draft head by one chunk (`[1, L, D]` hidden states + `[1, L, D]` shifted token
    /// embeddings) using incremental per-layer KV caches and returns the predicted final-position
    /// RMS-normalized hidden state `[1, 1, D]`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if any MLX Metal operation fails.
    pub fn step_draft(
        &self,
        h_step: &Array,
        tok_emb_step: &Array,
        kv: &mut EagleKvState,
    ) -> Result<Array, MlxError> {
        let step_len = h_step.shape()[1];
        let rope_offset = kv.offset();
        let tok_cast = if tok_emb_step.dtype() == h_step.dtype() {
            tok_emb_step.clone()
        } else {
            tok_emb_step.as_dtype(h_step.dtype()).map_err(map_mlx_err)?
        };
        let fused_in = concatenate(&[h_step, &tok_cast], -1).map_err(map_mlx_err)?;
        let mut x = self.fc.forward(&fused_in)?;

        let attn_cfg = Qwen3AttnConfig {
            n_heads: self.n_heads,
            n_kv_heads: self.n_kv,
            head_dim: self.head_dim,
            inter_size: self.inter_size,
            eps: self.eps,
            rope_theta: self.rope_theta,
        };

        for (layer, cache) in self.layers.iter().zip(kv.caches.iter_mut()) {
            x = layer.forward_causal_cached(&x, &attn_cfg, rope_offset, cache)?;
        }

        let out = rms_norm(&x, Some(&self.out_norm), self.eps).map_err(map_mlx_err)?;
        out.try_index((.., (step_len - 1)..step_len, ..))
            .map_err(map_mlx_err)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn eagle_config_deserializes_legacy_and_shortlist() -> Result<(), serde_json::Error> {
        let legacy: EagleConfig = serde_json::from_str(r#"{"num_layers": 2, "inter_size": 1536}"#)?;
        assert_eq!(legacy.num_layers, 2);
        assert!(legacy.shortlist_ids.is_none());
        assert!(legacy.shortlist_quantization.is_none());

        let short: EagleConfig = serde_json::from_str(
            r#"{
                "num_layers": 1,
                "inter_size": 1536,
                "quantization": {"group_size": 64, "bits": 4},
                "shortlist_quantization": {"group_size": 64, "bits": 4},
                "shortlist_ids": [151645, 42, 128, 999]
            }"#,
        )?;
        assert_eq!(short.num_layers, 1);
        assert_eq!(
            short.quantization,
            Some(QuantConfig {
                group_size: 64,
                bits: 4
            })
        );
        assert_eq!(
            short.shortlist_quantization,
            Some(QuantConfig {
                group_size: 64,
                bits: 4
            })
        );
        assert_eq!(
            short.shortlist_ids.as_deref(),
            Some(&[151_645, 42, 128, 999][..])
        );
        Ok(())
    }
}
