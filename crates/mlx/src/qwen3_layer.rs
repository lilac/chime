//! Shared Qwen3 Transformer decoder / bidirectional block (`clade:RFC-64` M5.3).
//!
//! Centralizes `RMSNorm`, fused QKV projection, optional Q/K/V biases, optional QK-Norm, GQA
//! `RoPE`, scaled dot-product attention, optional `LoRA` overlays, and fused `SwiGLU` MLP so
//! `eagle`, `chime-rewrite`, `chime-voice` (`edit_tagger` / decoder), and `chime-neural` share one
//! numerically verified Metal implementation instead of maintaining divergent copies.

use mlx_rs::{
    Array,
    fast::{ScaledDotProductAttentionMask, rms_norm, rope, scaled_dot_product_attention},
    nn::silu,
    ops::indexing::TryIndexOp,
};

use crate::{ChunkedKvCache, Linear, LoraOverlay, MlxError, map_mlx_err};

/// Static geometry and normalization hyperparameters for a [`Qwen3Layer`].
#[derive(Debug, Clone, Copy)]
pub struct Qwen3AttnConfig {
    /// Number of query attention heads.
    pub n_heads: i32,
    /// Number of key/value heads (GQA when `< n_heads`).
    pub n_kv_heads: i32,
    /// Per-head feature dimension.
    pub head_dim: i32,
    /// `SwiGLU` intermediate projection width (half of fused `gate_up_proj` output width).
    pub inter_size: i32,
    /// `RMSNorm` epsilon.
    pub eps: f32,
    /// Rotary embedding base theta.
    pub rope_theta: f32,
}

impl Qwen3AttnConfig {
    /// Total query projection width (`n_heads * head_dim`).
    #[must_use]
    pub const fn q_dim(&self) -> i32 {
        self.n_heads * self.head_dim
    }

    /// Total key/value projection width (`n_kv_heads * head_dim`).
    #[must_use]
    pub const fn kv_dim(&self) -> i32 {
        self.n_kv_heads * self.head_dim
    }

    /// Scaled dot-product attention scale (`1 / sqrt(head_dim)`).
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn sdpa_scale(&self) -> f32 {
        1.0_f32 / (self.head_dim as f32).sqrt()
    }
}

/// Applies `silu(gate) * up` to a fused `[B, T, 2 * inter_size]` gate-up projection tensor.
///
/// # Errors
///
/// Returns [`MlxError`] if slicing or elementwise ops fail.
pub fn swiglu_gate_up(gate_up: &Array, inter_size: i32) -> Result<Array, MlxError> {
    let gate = gate_up
        .try_index((.., .., ..inter_size))
        .map_err(map_mlx_err)?;
    let up = gate_up
        .try_index((.., .., inter_size..(inter_size * 2)))
        .map_err(map_mlx_err)?;
    silu(&gate)
        .and_then(|g| g.multiply(&up))
        .map_err(map_mlx_err)
}

/// Shared Qwen3 Transformer layer supporting optional Q/K/V biases, QK-Norm, and `LoRA` overlays.
#[derive(Debug, Clone)]
pub struct Qwen3Layer {
    /// Pre-attention `RMSNorm` weight `[d_model]`.
    pub input_norm: Array,
    /// Fused `[Q; K; V]` output-concatenated linear projection.
    pub qkv_proj: Linear,
    /// Optional Q projection bias (Qwen2.5 style).
    pub q_bias: Option<Array>,
    /// Optional per-head Q `RMSNorm` weight (Qwen3 style).
    pub q_norm: Option<Array>,
    /// Optional K projection bias.
    pub k_bias: Option<Array>,
    /// Optional per-head K `RMSNorm` weight.
    pub k_norm: Option<Array>,
    /// Optional V projection bias.
    pub v_bias: Option<Array>,
    /// Attention output projection (`o_proj`).
    pub o_proj: Linear,
    /// Post-attention / pre-MLP `RMSNorm` weight `[d_model]`.
    pub post_attn_norm: Array,
    /// Fused `[gate; up]` `SwiGLU` projection.
    pub gate_up_proj: Linear,
    /// `SwiGLU` down projection (`down_proj`).
    pub down_proj: Linear,
    /// Optional `LoRA` overlays on `q_proj`.
    pub q_lora: Vec<LoraOverlay>,
    /// Optional `LoRA` overlays on `v_proj`.
    pub v_lora: Vec<LoraOverlay>,
    /// Optional `LoRA` overlays on `o_proj`.
    pub o_lora: Vec<LoraOverlay>,
    /// Optional `LoRA` overlays on `down_proj`.
    pub down_lora: Vec<LoraOverlay>,
}

impl Qwen3Layer {
    /// Appends all fused and `LoRA` arrays into `out` for a single batched `eval_batch` barrier.
    pub fn collect_eval_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.input_norm);
        if let Some(ref qn) = self.q_norm {
            out.push(qn);
        }
        if let Some(ref kn) = self.k_norm {
            out.push(kn);
        }
        out.push(&self.post_attn_norm);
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

    /// Computes normalized, `RoPE`-rotated `(Q, K)` and head-transposed `V` tensors with shapes
    /// `Q: [B, n_heads, T, head_dim]`, `K/V: [B, n_kv_heads, T, head_dim]`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if any Metal tensor op fails.
    pub fn project_qkv(
        &self,
        hidden: &Array,
        cfg: &Qwen3AttnConfig,
        rope_offset: i32,
    ) -> Result<(Array, Array, Array), MlxError> {
        let shape = hidden.shape();
        let batch = shape[0];
        let seq_len = shape[1];
        let q_dim = cfg.q_dim();
        let kv_dim = cfg.kv_dim();

        let normed = rms_norm(hidden, Some(&self.input_norm), cfg.eps).map_err(map_mlx_err)?;
        let qkv = self.qkv_proj.forward(&normed)?;

        let mut q_proj_out = Linear::apply_loras(
            qkv.try_index((.., .., ..q_dim)).map_err(map_mlx_err)?,
            &normed,
            &self.q_lora,
        )?;
        if let Some(ref bias) = self.q_bias {
            q_proj_out = q_proj_out.add(bias).map_err(map_mlx_err)?;
        }
        let q_heads = q_proj_out
            .reshape(&[batch, seq_len, cfg.n_heads, cfg.head_dim])
            .map_err(map_mlx_err)?;
        let q_normed = match self.q_norm.as_ref() {
            Some(qn) => rms_norm(&q_heads, Some(qn), cfg.eps).map_err(map_mlx_err)?,
            None => q_heads,
        }
        .transpose_axes(&[0, 2, 1, 3])
        .map_err(map_mlx_err)?;

        let mut k_proj_out = qkv
            .try_index((.., .., q_dim..(q_dim + kv_dim)))
            .map_err(map_mlx_err)?;
        if let Some(ref bias) = self.k_bias {
            k_proj_out = k_proj_out.add(bias).map_err(map_mlx_err)?;
        }
        let k_heads = k_proj_out
            .reshape(&[batch, seq_len, cfg.n_kv_heads, cfg.head_dim])
            .map_err(map_mlx_err)?;
        let k_normed = match self.k_norm.as_ref() {
            Some(kn) => rms_norm(&k_heads, Some(kn), cfg.eps).map_err(map_mlx_err)?,
            None => k_heads,
        }
        .transpose_axes(&[0, 2, 1, 3])
        .map_err(map_mlx_err)?;

        let mut v_proj_out = Linear::apply_loras(
            qkv.try_index((.., .., (q_dim + kv_dim)..(q_dim + kv_dim * 2)))
                .map_err(map_mlx_err)?,
            &normed,
            &self.v_lora,
        )?;
        if let Some(ref bias) = self.v_bias {
            v_proj_out = v_proj_out.add(bias).map_err(map_mlx_err)?;
        }
        let v_heads = v_proj_out
            .reshape(&[batch, seq_len, cfg.n_kv_heads, cfg.head_dim])
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .map_err(map_mlx_err)?;

        let q_rope = rope(
            &q_normed,
            cfg.head_dim,
            false,
            cfg.rope_theta,
            1.0,
            rope_offset,
            None,
        )
        .map_err(map_mlx_err)?;
        let k_rope = rope(
            &k_normed,
            cfg.head_dim,
            false,
            cfg.rope_theta,
            1.0,
            rope_offset,
            None,
        )
        .map_err(map_mlx_err)?;
        Ok((q_rope, k_rope, v_heads))
    }

    /// Projects attention head output `[B, n_heads, T, head_dim]` back to `[B, T, d_model]` and
    /// adds `residual`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if reshape, `o_proj`, or residual addition fails.
    pub fn forward_o_residual(
        &self,
        residual: &Array,
        attn_heads: &Array,
        cfg: &Qwen3AttnConfig,
    ) -> Result<Array, MlxError> {
        let shape = residual.shape();
        let b = shape[0];
        let t = shape[1];
        let merged = attn_heads
            .transpose_axes(&[0, 2, 1, 3])
            .and_then(|a| a.reshape(&[b, t, cfg.q_dim()]))
            .map_err(map_mlx_err)?;
        let o_out = self
            .o_proj
            .forward_with_bias_and_loras(&merged, None, &self.o_lora)?;
        residual.add(&o_out).map_err(map_mlx_err)
    }

    /// Runs the pre-MLP `RMSNorm` + fused `SwiGLU` MLP + optional `down_lora` + residual addition.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if any Metal tensor op fails.
    pub fn forward_mlp_residual(
        &self,
        residual: &Array,
        cfg: &Qwen3AttnConfig,
    ) -> Result<Array, MlxError> {
        let post = rms_norm(residual, Some(&self.post_attn_norm), cfg.eps).map_err(map_mlx_err)?;
        let gu = self.gate_up_proj.forward(&post)?;
        let gated = swiglu_gate_up(&gu, cfg.inter_size)?;
        let down = self
            .down_proj
            .forward_with_bias_and_loras(&gated, None, &self.down_lora)?;
        residual.add(&down).map_err(map_mlx_err)
    }

    /// Executes one full causal Transformer decoder block backed by [`ChunkedKvCache`].
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if projection, KV cache update, SDPA, or MLP fails.
    pub fn forward_causal_cached(
        &self,
        x: &Array,
        cfg: &Qwen3AttnConfig,
        rope_offset: i32,
        cache: &mut ChunkedKvCache,
    ) -> Result<Array, MlxError> {
        let step_len = x.shape()[1];
        let (q_rope, k_rope, v_heads) = self.project_qkv(x, cfg, rope_offset)?;
        let (k_full, v_full) = cache.update_and_fetch(&k_rope, &v_heads)?;
        let mask = (step_len > 1).then_some(ScaledDotProductAttentionMask::Causal);
        let attn =
            scaled_dot_product_attention(&q_rope, &k_full, &v_full, cfg.sdpa_scale(), mask, None)
                .map_err(map_mlx_err)?;
        let after_attn = self.forward_o_residual(x, &attn, cfg)?;
        self.forward_mlp_residual(&after_attn, cfg)
    }

    /// Executes one full unmasked bidirectional Transformer block (`mask = None`, `rope_offset =
    /// 0`).
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if projection, SDPA, or MLP fails.
    pub fn forward_bidirectional(
        &self,
        x: &Array,
        cfg: &Qwen3AttnConfig,
    ) -> Result<Array, MlxError> {
        let (q_rope, k_rope, v_heads) = self.project_qkv(x, cfg, 0)?;
        let attn =
            scaled_dot_product_attention(&q_rope, &k_rope, &v_heads, cfg.sdpa_scale(), None, None)
                .map_err(map_mlx_err)?;
        let after_attn = self.forward_o_residual(x, &attn, cfg)?;
        self.forward_mlp_residual(&after_attn, cfg)
    }
}

#[cfg(test)]
mod tests {
    use mlx_rs::{ops::ones, transforms::eval};

    use super::*;

    fn det_matrix(rows: i32, cols: i32, seed: f32) -> Array {
        let n = usize::try_from(rows * cols).unwrap_or(0);
        let mut data = Vec::with_capacity(n);
        for i in 0..n {
            #[allow(clippy::cast_precision_loss)]
            let v = ((i as f32 * 0.137 + seed).sin()) * 0.15;
            data.push(v);
        }
        Array::from_slice(&data, &[rows, cols])
    }

    fn build_tiny_layer() -> (Qwen3Layer, Qwen3AttnConfig) {
        let cfg = Qwen3AttnConfig {
            n_heads: 2,
            n_kv_heads: 1,
            head_dim: 4,
            inter_size: 16,
            eps: 1e-6,
            rope_theta: 10_000.0,
        };
        let d = 8;
        let q = Linear::Dense {
            weight_t: det_matrix(d, 8, 1.0),
        };
        let k = Linear::Dense {
            weight_t: det_matrix(d, 4, 2.0),
        };
        let v = Linear::Dense {
            weight_t: det_matrix(d, 4, 3.0),
        };
        let qkv_proj = Linear::concat_outputs_lazy(&[&q, &k, &v]).unwrap();
        let o_proj = Linear::Dense {
            weight_t: det_matrix(8, d, 4.0),
        };
        let gate = Linear::Dense {
            weight_t: det_matrix(d, 16, 5.0),
        };
        let up = Linear::Dense {
            weight_t: det_matrix(d, 16, 6.0),
        };
        let gate_up_proj = Linear::concat_outputs_lazy(&[&gate, &up]).unwrap();
        let down_proj = Linear::Dense {
            weight_t: det_matrix(16, d, 7.0),
        };
        let layer = Qwen3Layer {
            input_norm: ones::<f32>(&[d]).unwrap(),
            qkv_proj,
            q_bias: None,
            q_norm: Some(ones::<f32>(&[4]).unwrap()),
            k_bias: None,
            k_norm: Some(ones::<f32>(&[4]).unwrap()),
            v_bias: None,
            o_proj,
            post_attn_norm: ones::<f32>(&[d]).unwrap(),
            gate_up_proj,
            down_proj,
            q_lora: Vec::new(),
            v_lora: Vec::new(),
            o_lora: Vec::new(),
            down_lora: Vec::new(),
        };
        (layer, cfg)
    }

    #[test]
    fn causal_cached_stepwise_matches_full_prefill_parity() {
        let (layer, cfg) = build_tiny_layer();
        let x = det_matrix(4, 8, 9.0).reshape(&[1, 4, 8]).unwrap();

        let mut cache_full = ChunkedKvCache::new();
        let y_full = layer
            .forward_causal_cached(&x, &cfg, 0, &mut cache_full)
            .unwrap();
        eval([&y_full]).unwrap();

        let mut cache_step = ChunkedKvCache::new();
        let mut step_outs = Vec::new();
        for t in 0..4 {
            let xt = x.try_index((.., t..(t + 1), ..)).unwrap();
            let yt = layer
                .forward_causal_cached(&xt, &cfg, t, &mut cache_step)
                .unwrap();
            eval([&yt]).unwrap();
            step_outs.extend_from_slice(yt.as_slice::<f32>());
        }

        let full_slice = y_full.as_slice::<f32>();
        assert_eq!(full_slice.len(), step_outs.len());
        let max_diff = full_slice
            .iter()
            .zip(step_outs.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f32, f32::max);
        assert!(
            max_diff < 5e-4,
            "stepwise cached Qwen3Layer diverged from full causal prefill: max_diff={max_diff}"
        );
    }

    #[test]
    fn bidirectional_layer_differs_from_causal_on_prefix_tokens() {
        let (layer, cfg) = build_tiny_layer();
        let x = det_matrix(4, 8, 11.0).reshape(&[1, 4, 8]).unwrap();
        let mut cache = ChunkedKvCache::new();
        let y_causal = layer
            .forward_causal_cached(&x, &cfg, 0, &mut cache)
            .unwrap();
        let y_bidir = layer.forward_bidirectional(&x, &cfg).unwrap();
        eval([&y_causal, &y_bidir]).unwrap();
        let c = y_causal.as_slice::<f32>();
        let b = y_bidir.as_slice::<f32>();
        // Token 0 sees tokens 1..3 in bidirectional mode, so it must differ from causal token 0.
        let tok0_diff = c[..8]
            .iter()
            .zip(b[..8].iter())
            .map(|(u, v)| (u - v).abs())
            .fold(0.0_f32, f32::max);
        assert!(tok0_diff > 1e-4);
    }
}
