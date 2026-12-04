//! MLX implementation of the edit-tagging network ([`TaggerNet`]): 6-layer bidirectional
//! Qwen3-0.6B Full-BPE backbone, 4-bit MLX affine quantization, plus the four small heads.
//!
//! Moved out of `edit_tagger.rs`: every tensor op is unchanged. The host-side policy that used to
//! follow the device calls inside `edit_draft_with_prev` now lives (once) in `edit_tagger.rs`.

use std::path::Path;

use chime_mlx::{Embedding, Linear, QuantConfig, eval_batch, mlx_dim, take_tensor, transpose_2d};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::{rms_norm, rope, scaled_dot_product_attention},
    nn::silu,
    ops::{
        concatenate,
        indexing::{TryIndexOp, argmax_axis, take_axis},
    },
    transforms::eval,
};

use crate::{
    VoiceError,
    backend::{TagHeads, TaggerNet},
    edit_tagger::{EditTaggerConfig, LEGACY_V25_PUNCT_PRIOR_WEIGHTS},
};

#[derive(Debug)]
struct BidirLayer {
    in_norm: Array,
    qkv_proj: Linear,
    q_norm: Array,
    k_norm: Array,
    o_proj: Linear,
    post_norm: Array,
    gate_up_proj: Linear,
    down_proj: Linear,
}

#[derive(Debug)]
struct MlpHead {
    w0_t: Array,
    b0: Array,
    w2_t: Array,
    b2: Array,
}

impl MlpHead {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w0_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.0.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b0 = take_tensor(raw, &format!("{prefix}.0.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let w2_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.2.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b2 = take_tensor(raw, &format!("{prefix}.2.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w0_t, b0, w2_t, b2 })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w0_t);
        out.push(&self.b0);
        out.push(&self.w2_t);
        out.push(&self.b2);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        let h1 = silu(
            &x.matmul(&self.w0_t)
                .and_then(|v| v.add(&self.b0))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?,
        )
        .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        h1.matmul(&self.w2_t)
            .and_then(|v| v.add(&self.b2))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

#[derive(Debug)]
struct DenseLinearF32 {
    w_t: Array,
    b: Array,
}

impl DenseLinearF32 {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b = take_tensor(raw, &format!("{prefix}.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w_t, b })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w_t);
        out.push(&self.b);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        x.matmul(&self.w_t)
            .and_then(|v| v.add(&self.b))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

/// MLX edit-tagging network.
#[derive(Debug)]
pub struct MlxTaggerNet {
    cfg: EditTaggerConfig,
    embed: Embedding,
    layers: Vec<BidirLayer>,
    norm_w: Array,
    action_head: MlpHead,
    punct_head: MlpHead,
    ent_q: DenseLinearF32,
    ent_k: DenseLinearF32,
    null_ent_key: Option<Array>,
    utt_head: MlpHead,
}

impl TaggerNet for MlxTaggerNet {
    #[allow(clippy::too_many_lines)]
    fn load(dir: &Path, cfg: &EditTaggerConfig) -> Result<Self, VoiceError> {
        let st_path = [
            dir.join("model.safetensors"),
            dir.join("edit_tagger_fp16.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            VoiceError::Mlx(format!(
                "missing edit_tagger safetensors in {}",
                dir.display()
            ))
        })?;

        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger load_safetensors failed: {e}")))?;

        let layer_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
            bits: q.bits,
            group_size: q.group_size,
        });
        let embed_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
            bits: q.embed_bits.unwrap_or(q.bits),
            group_size: q.embed_group_size.unwrap_or(q.group_size),
        });

        let embed = Embedding::load(&mut raw, "model.embed_tokens", embed_qcfg)?;
        let norm_w = take_tensor(&mut raw, "model.norm.weight")?;
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let in_norm = take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?;
            let q = Linear::load(&mut raw, &format!("{p}.self_attn.q_proj"), layer_qcfg)?;
            let k = Linear::load(&mut raw, &format!("{p}.self_attn.k_proj"), layer_qcfg)?;
            let v = Linear::load(&mut raw, &format!("{p}.self_attn.v_proj"), layer_qcfg)?;
            let qkv_proj = Linear::concat_outputs_lazy(&[&q, &k, &v])?;
            let q_norm = take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?;
            let k_norm = take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?;
            let o_proj = Linear::load(&mut raw, &format!("{p}.self_attn.o_proj"), layer_qcfg)?;
            let post_norm = take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?;
            let gate = Linear::load(&mut raw, &format!("{p}.mlp.gate_proj"), layer_qcfg)?;
            let up = Linear::load(&mut raw, &format!("{p}.mlp.up_proj"), layer_qcfg)?;
            let gate_up_proj = Linear::concat_outputs_lazy(&[&gate, &up])?;
            let down_proj = Linear::load(&mut raw, &format!("{p}.mlp.down_proj"), layer_qcfg)?;
            layers.push(BidirLayer {
                in_norm,
                qkv_proj,
                q_norm,
                k_norm,
                o_proj,
                post_norm,
                gate_up_proj,
                down_proj,
            });
        }

        let action_head = MlpHead::load(&mut raw, "action_head")?;
        let mut punct_head = MlpHead::load(&mut raw, "punct_head")?;
        // Legacy `v0.25.0` exports baked `-ln(w)` into `action_head.2.bias` (indicated by
        // `bayes_action_prior_weights`) but omitted `-ln(w)` on `punct_head.2.bias`, inflating
        // comma odds `5.14x` over `NONE` and injecting stray commas into short utterances
        // (`"继续吧。"` -> `"继，续，吧。"`). Apply exact Bayes prior correction at load time
        // whenever `bayes_punct_prior_weights` is not already baked.
        if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
            let neg_log_w: Vec<f32> = LEGACY_V25_PUNCT_PRIOR_WEIGHTS
                .iter()
                .map(|w| -w.ln())
                .collect();
            let adj = Array::from_slice(&neg_log_w, &[7]);
            punct_head.b2 = punct_head.b2.add(&adj).map_err(|e| {
                VoiceError::Mlx(format!("punct_head Bayes prior shift failed: {e}"))
            })?;
        }
        let ent_q = DenseLinearF32::load(&mut raw, "ent_q")?;
        let ent_k = DenseLinearF32::load(&mut raw, "ent_k")?;
        let null_ent_key = if raw.contains_key("null_ent_key") {
            let k = take_tensor(&mut raw, "null_ent_key")?
                .as_dtype(MlxDtype::Float32)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let dim = k.shape().last().copied().unwrap_or(256);
            Some(
                k.reshape(&[1, dim])
                    .map_err(|e| VoiceError::Mlx(format!("null_ent_key reshape failed: {e}")))?,
            )
        } else {
            None
        };
        let utt_head = MlpHead::load(&mut raw, "utt_head")?;

        let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 14 + 26);
        to_eval.push(&norm_w);
        for l in &layers {
            to_eval.push(&l.in_norm);
            l.qkv_proj.collect_arrays(&mut to_eval);
            to_eval.push(&l.q_norm);
            to_eval.push(&l.k_norm);
            l.o_proj.collect_arrays(&mut to_eval);
            to_eval.push(&l.post_norm);
            l.gate_up_proj.collect_arrays(&mut to_eval);
            l.down_proj.collect_arrays(&mut to_eval);
        }
        action_head.collect_arrays(&mut to_eval);
        punct_head.collect_arrays(&mut to_eval);
        ent_q.collect_arrays(&mut to_eval);
        ent_k.collect_arrays(&mut to_eval);
        if let Some(ref k_null) = null_ent_key {
            to_eval.push(k_null);
        }
        utt_head.collect_arrays(&mut to_eval);
        eval_batch(&to_eval)?;

        Ok(Self {
            cfg: cfg.clone(),
            embed,
            layers,
            norm_w,
            action_head,
            punct_head,
            ent_q,
            ent_k,
            null_ent_key,
            utt_head,
        })
    }

    fn tag(
        &self,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
    ) -> Result<TagHeads, VoiceError> {
        let h_all = self.forward_hidden(ids)?; // [1, S, D]

        // Gather atom hidden states `[A, D]` and `<bos>` hidden state `[1, D]`.
        let atom_idx_i32: Vec<i32> = atom_pos
            .iter()
            .map(|&p| mlx_dim("atom_pos", p))
            .collect::<Result<_, _>>()?;
        let atom_idx = Array::from_slice(&atom_idx_i32, &[mlx_dim("atoms", atom_idx_i32.len())?]);
        let h_atoms = take_axis(&h_all, &atom_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let bos_idx = Array::from_slice(&[0_i32], &[1]);
        let h_bos = take_axis(&h_all, &bos_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let act_lg = self.action_head.forward(&h_atoms)?; // [A, 4]
        let pnc_lg = self.punct_head.forward(&h_atoms)?; // [A, 7]
        let utt_lg = self.utt_head.forward(&h_bos)?; // [1, 3]

        let pnc_pred = argmax_axis(&pnc_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("punct argmax failed: {e}")))?;
        let utt_pred = argmax_axis(&utt_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("utt argmax failed: {e}")))?;

        let (act_pred, ptr_pred) = if ent_pos.is_empty() {
            // Structurally forbid SUB_B / SUB_I when no entities are supplied (`KEEP`/`DEL` only).
            let keep_del = act_lg
                .try_index((.., ..2))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let ap = argmax_axis(&keep_del, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            (ap, None)
        } else {
            let ent_idx_i32: Vec<i32> = ent_pos
                .iter()
                .map(|&p| mlx_dim("ent_pos", p))
                .collect::<Result<_, _>>()?;
            let ent_idx = Array::from_slice(&ent_idx_i32, &[mlx_dim("ents", ent_idx_i32.len())?]);
            let h_ents = take_axis(&h_all, &ent_idx, 1)
                .and_then(|a| a.squeeze_axes(&[0]))
                .and_then(|a| a.as_dtype(MlxDtype::Float32))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let q_e = self.ent_q.forward(&h_atoms)?; // [A, 256]
            let k_e = self.ent_k.forward(&h_ents)?; // [E, 256]
            let k_all = if let Some(ref k_null) = self.null_ent_key {
                concatenate(&[k_null, &k_e], 0)
                    .map_err(|e| VoiceError::Mlx(format!("null_ent_key concat failed: {e}")))?
            } else {
                k_e
            };
            let k_all_t = transpose_2d(&k_all)?; // [256, E] or [256, 1+E]
            let ptr_lg = q_e
                .matmul(&k_all_t)
                .map_err(|e| VoiceError::Mlx(format!("entity pointer matmul failed: {e}")))?;
            let ap = argmax_axis(&act_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            let pp = argmax_axis(&ptr_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("ptr argmax failed: {e}")))?;
            (ap, Some(pp))
        };

        if let Some(ref pp) = ptr_pred {
            eval([&act_lg, &act_pred, &pnc_pred, &utt_pred, pp])
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        } else {
            eval([&act_lg, &act_pred, &pnc_pred, &utt_pred])
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        }

        let act_logits = act_lg.as_slice::<f32>().to_vec();
        let punct_pred: Vec<i32> = pnc_pred
            .as_slice::<u32>()
            .iter()
            .map(|&v| v.cast_signed())
            .collect();
        let act_pred_v: Vec<i32> = act_pred
            .as_slice::<u32>()
            .iter()
            .map(|&v| v.cast_signed())
            .collect();
        let ptr_pred_v: Option<Vec<i32>> = ptr_pred.map(|pp| {
            pp.as_slice::<u32>()
                .iter()
                .map(|&v| v.cast_signed())
                .collect()
        });
        Ok(TagHeads {
            act_logits,
            act_pred: act_pred_v,
            punct_pred,
            utt_pred: utt_pred.as_slice::<u32>()[0].cast_signed(),
            ptr_pred: ptr_pred_v,
            has_null_slot: self.null_ent_key.is_some(),
        })
    }
}

impl MlxTaggerNet {
    #[allow(clippy::cast_precision_loss)]
    fn forward_hidden(&self, token_ids: &[u32]) -> Result<Array, VoiceError> {
        let seq_i32 = mlx_dim("seq_len", token_ids.len())?;
        let d_model = mlx_dim("hidden_size", self.cfg.hidden_size)?;
        let n_heads = mlx_dim("num_attention_heads", self.cfg.num_attention_heads)?;
        let n_kv = mlx_dim("num_key_value_heads", self.cfg.num_key_value_heads)?;
        let head_dim = mlx_dim("head_dim", self.cfg.head_dim)?;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let inter = mlx_dim("intermediate_size", self.cfg.intermediate_size)?;
        let scale = 1.0_f32 / (self.cfg.head_dim as f32).sqrt();
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        let ids_arr = Array::from_slice(token_ids, &[seq_i32]);
        let mut h = self
            .embed
            .lookup_ids(&ids_arr)?
            .reshape(&[1, seq_i32, d_model])
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        for layer in &self.layers {
            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.in_norm), eps)
                .map_err(|e| VoiceError::Mlx(format!("edit_tagger in_norm failed: {e}")))?;
            let qkv = layer.qkv_proj.forward(&hn)?;
            let q_raw = qkv
                .try_index((.., .., ..q_dim))
                .and_then(|a| a.reshape(&[1, seq_i32, n_heads, head_dim]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_raw = qkv
                .try_index((.., .., q_dim..q_dim + kv_dim))
                .and_then(|a| a.reshape(&[1, seq_i32, n_kv, head_dim]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let v = qkv
                .try_index((.., .., q_dim + kv_dim..))
                .and_then(|a| a.reshape(&[1, seq_i32, n_kv, head_dim]))
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let q_normed = rms_norm(&q_raw, Some(&layer.q_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_normed = rms_norm(&k_raw, Some(&layer.k_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let q_rope = rope(&q_normed, head_dim, false, Some(theta), 1.0, 0, None)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let k_rope = rope(&k_normed, head_dim, false, Some(theta), 1.0, 0, None)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            // Unmasked full bidirectional self-attention (`mask = None`).
            let attn = scaled_dot_product_attention(&q_rope, &k_rope, &v, scale, None, None)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .and_then(|a| a.reshape(&[1, seq_i32, q_dim]))
                .map_err(|e| VoiceError::Mlx(format!("edit_tagger sdpa failed: {e}")))?;

            let o_out = layer.o_proj.forward(&attn)?;
            h = res
                .add(&o_out)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;

            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.post_norm), eps)
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let gate_up = layer.gate_up_proj.forward(&hn)?;
            let gate = gate_up
                .try_index((.., .., ..inter))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let up = gate_up
                .try_index((.., .., inter..))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let ff = silu(&gate)
                .and_then(|g| g.multiply(&up))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let down = layer.down_proj.forward(&ff)?;
            h = res.add(&down).map_err(|e| VoiceError::Mlx(e.to_string()))?;
        }

        rms_norm(&h, Some(&self.norm_w), eps).map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}
