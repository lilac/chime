//! score_candidates, prefix_cache_ops, ops_unit.

use anyhow::{Result, anyhow};
use chime_neural::{MlxPrefixCache, MlxTransformer, mlx_backend::oracle};
use mlx_rs::{
    Array, Dtype,
    fast::{
        ScaledDotProductAttentionMask, rms_norm, rope, rope_dynamic, scaled_dot_product_attention,
    },
    nn::silu,
};
use serde_json::{Value, json};

use crate::{
    models::{CLOSURE_WEIGHT, Models},
    util::*,
};

fn argmax(v: &[f32]) -> usize {
    v.iter()
        .enumerate()
        .fold((0, f32::NEG_INFINITY), |(bi, bv), (i, &x)| {
            if x > bv { (i, x) } else { (bi, bv) }
        })
        .0
}

fn fvec(v: &[f32]) -> Value {
    Value::Array(v.iter().map(|&x| fl(x)).collect())
}

pub fn score_candidates(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("score_candidates")?;
    let mut out = GroupOut::new("score_candidates");
    let mut cases = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow!("cases"))?
    {
        let variant = get(c, "variant")?.as_str().unwrap_or_default().to_string();
        let mdl: &MlxTransformer = if variant == "base" { &m.base } else { &m.lora };
        // the golden's own scales (compute_lora_scales is checked separately in lora_routing)
        let scales = as_f32s(get(c, "lora_scales")?)?;
        let prefix = as_u32s(get(c, "prefix_ids")?)?;
        let texts = as_strs(get(c, "candidates_text")?)?;
        let cands: Vec<Vec<u32>> = get(c, "candidates_ids")?
            .as_array()
            .ok_or_else(|| anyhow!("candidates_ids"))?
            .iter()
            .map(as_u32s)
            .collect::<Result<_>>()?;
        let closure_ids = as_u32s(get(c, "closure_ids")?)?;
        // tokenizer / prefix-construction check against the product's own functions
        let left = get(c, "left_context")?.as_str().unwrap_or_default();
        let prefix_equal =
            m.reranker
                .oracle_prefix_ids(left, "", chime_phonetics::ShuangpinScheme::Full)
                == prefix;
        let cands_equal = texts
            .iter()
            .zip(&cands)
            .all(|(t, ids)| &m.reranker.oracle_encode(t, false) == ids);
        let closure_equal = {
            let (cl, w) = m.reranker.oracle_closure();
            cl == closure_ids && w == CLOSURE_WEIGHT
        };
        let mut cache = MlxPrefixCache::new();
        mdl.ensure_prefix_cached_with_scales(&prefix, &scales, &mut cache)
            .x()?;
        let joint = mdl
            .score_candidates_joint_lps_with_scales(&cache, &cands, &scales)
            .x()?;
        let closure = mdl
            .score_candidates_with_closure(&cache, &cands, &scales, &closure_ids, CLOSURE_WEIGHT)
            .x()?;
        let (incl, excl) = if variant == "base" {
            (
                Some(mdl.score_candidates_batch(&cache, &cands, true).x()?),
                Some(mdl.score_candidates_batch(&cache, &cands, false).x()?),
            )
        } else {
            (None, None)
        };
        let lp = cache.next_token_log_probs();
        let (ids, vals) = topk_sorted(lp, 5);
        let top5: Vec<Value> = ids
            .iter()
            .zip(&vals)
            .map(|(&i, &v)| json!([i, m.vocab_tokens[i as usize], fl(v)]))
            .collect();
        cases.push(json!({
            "case": get(c, "case")?, "variant": variant,
            "prefix_ids_equal_golden": prefix_equal, "candidate_ids_equal_golden": cands_equal,
            "closure_ids_and_weight_equal_golden": closure_equal,
            "joint_lp": fvec(&joint), "closure_lp": fvec(&closure),
            "batch_norm_include_first": incl.as_deref().map(fvec),
            "batch_norm_exclude_first": excl.as_deref().map(fvec),
            "cache_top5": top5,
            "winner_joint": texts[argmax(&joint)], "winner_closure": texts[argmax(&closure)],
        }));
    }
    // edge cases (base model)
    let edge = get(&meta, "edge_cases")?;
    let prefix = as_u32s(get(edge, "prefix_ids")?)?;
    let mut cache = MlxPrefixCache::new();
    m.base.ensure_prefix_cached(&prefix, &mut cache).x()?;
    let mut edge_out = serde_json::Map::new();
    for name in ["empty_single_long", "ids_clamped"] {
        let cands: Vec<Vec<u32>> = get(get(edge, name)?, "cands")?
            .as_array()
            .ok_or_else(|| anyhow!("cands"))?
            .iter()
            .map(as_u32s)
            .collect::<Result<_>>()?;
        edge_out.insert(
            name.into(),
            json!({
                "joint_lp": fvec(&m.base.score_candidates_joint_lps(&cache, &cands).x()?),
                "closure_lp": fvec(&m.base.score_candidates_with_closure(&cache, &cands, &[], &m.closure_ids, CLOSURE_WEIGHT).x()?),
                "batch_norm_include_first": fvec(&m.base.score_candidates_batch(&cache, &cands, true).x()?),
                "batch_norm_exclude_first": fvec(&m.base.score_candidates_batch(&cache, &cands, false).x()?),
            }),
        );
    }
    out.set("cases", Value::Array(cases));
    out.set("edge_cases", Value::Object(edge_out));
    Ok(out)
}

pub fn prefix_cache_ops(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("prefix_cache_ops")?;
    let mut out = GroupOut::new("prefix_cache_ops");
    let mut cache = MlxPrefixCache::new();
    let mut log = Vec::new();
    for (i, op) in get(&meta, "ops")?
        .as_array()
        .ok_or_else(|| anyhow!("ops"))?
        .iter()
        .enumerate()
    {
        let toks = as_u32s(get(op, "target_ids")?)?;
        let scales = as_f32s(get(op, "lora_scales")?)?;
        let _ = oracle::take_prefix_stats();
        m.lora
            .ensure_prefix_cached_with_scales(&toks, &scales, &mut cache)
            .x()?;
        let st = oracle::take_prefix_stats();
        let n = cache.oracle_cached_tokens().len();
        log.push(json!({
            "op": i, "name": get(op, "name")?,
            "keep": st.and_then(|s| s.keep), "common": st.map(|s| s.common),
            "hit": st.map(|s| s.hit), "delta_len": st.map(|s| s.delta_len),
            "cached_len_after": n,
            "lora_sig_after": cache.oracle_lora_sig(),
            "cached_tokens_after": cache.oracle_cached_tokens(),
        }));
        if n > 0 && !cache.next_token_log_probs().is_empty() {
            let (ids, vals) = topk_sorted(cache.next_token_log_probs(), 32);
            out.put_i32(&format!("op{i}.top32_ids"), vec![32], ids);
            out.put_f32(&format!("op{i}.top32_lp"), vec![32], vals);
            let nn = i32::try_from(n)?;
            out.put_as(
                &format!("op{i}.k_l0"),
                &cache.oracle_keys()[0],
                &[8, nn, 128],
            )?;
            out.put_as(
                &format!("op{i}.v_l11"),
                &cache.oracle_values()[11],
                &[8, nn, 128],
            )?;
        }
    }
    out.set("ops", Value::Array(log));
    Ok(out)
}

pub fn ops_unit(m: &Models, g: &Golden) -> Result<GroupOut> {
    let gt = g.tensors("ops_unit")?;
    let mut out = GroupOut::new("ops_unit");
    let cfg = m.base.config();
    let (eps, theta) = (cfg.rms_norm_eps, cfg.rope_theta);
    let f16 = |name: &str| -> Result<Array> {
        gt.get(name)
            .ok_or_else(|| anyhow!("missing ops_unit tensor {name}"))?
            .as_dtype(Dtype::Float16)
            .x()
    };
    let l0 = m.base.oracle_layer(0);

    // consistency: the golden's stored weight inputs ARE the real model's weights
    let w_ok = bits_equal(&f16("rms.w")?, l0.input_norm)?
        && l0.q_norm.is_some_and(|q| {
            f16("rms_head.w")
                .and_then(|w| bits_equal(&w, q))
                .unwrap_or(false)
        });
    out.set("golden_weights_equal_real_weights", Value::Bool(w_ok));

    // rms_norm over hidden (real input_layernorm of layer 0) and per-head over head_dim (real
    // q_norm of layer 0)
    out.put(
        "rms.out",
        &rms_norm(f16("rms.x")?, Some(l0.input_norm), eps).x()?,
    )?;
    let q_norm = l0.q_norm.ok_or_else(|| anyhow!("layer 0 has no q_norm"))?;
    out.put(
        "rms_head.out",
        &rms_norm(f16("rms_head.x")?, Some(q_norm), eps).x()?,
    )?;

    // rope (non-traditional, scale 1.0, scalar offset and per-row offsets)
    let xr = f16("rope.x")?;
    for off in [0i32, 17] {
        out.put(
            &format!("rope.scalar{off}.out"),
            &rope(&xr, 128, false, theta, 1.0, off, None).x()?,
        )?;
    }
    let offs = to_i32_vec(&gt["rope.rows.offsets"])?;
    let offs_arr = Array::from_slice(&offs, &[i32::try_from(offs.len())?]);
    out.put(
        "rope.rows.out",
        &rope_dynamic(f16("rope.rows.x")?, 128, false, theta, 1.0, &offs_arr, None).x()?,
    )?;
    out.put(
        "rope.rows_kv.out",
        &rope_dynamic(
            f16("rope.rows_kv.x")?,
            128,
            false,
            theta,
            1.0,
            &offs_arr,
            None,
        )
        .x()?,
    )?;

    // scaled dot product attention, GQA 16:8, head_dim 128 (scale exactly as forward_layer computes
    // it)
    #[allow(clippy::cast_precision_loss)]
    let scale = 1.0_f32 / (128_f32).sqrt();
    let (q3, k10, v10) = (f16("sdpa.q3")?, f16("sdpa.k10")?, f16("sdpa.v10")?);
    out.put(
        "sdpa.causal_lower_right.out",
        &scaled_dot_product_attention(
            &q3,
            &k10,
            &v10,
            scale,
            Some(ScaledDotProductAttentionMask::Causal),
            None,
        )
        .x()?,
    )?;
    out.put(
        "sdpa.decode_nomask.out",
        &scaled_dot_product_attention(
            f16("sdpa.q1")?,
            &k10,
            &v10,
            scale,
            None::<ScaledDotProductAttentionMask>,
            None,
        )
        .x()?,
    )?;
    out.put(
        "sdpa.bidirectional.out",
        &scaled_dot_product_attention(
            f16("sdpa.q4")?,
            f16("sdpa.k4")?,
            f16("sdpa.v4")?,
            scale,
            None::<ScaledDotProductAttentionMask>,
            None,
        )
        .x()?,
    )?;
    let mask = f16("sdpa.arraymask.mask")?;
    out.put(
        "sdpa.arraymask.out",
        &scaled_dot_product_attention(
            f16("sdpa.q2")?,
            f16("sdpa.k11")?,
            f16("sdpa.v11")?,
            scale,
            Some(ScaledDotProductAttentionMask::Array(&mask)),
            None,
        )
        .x()?,
    )?;

    // SwiGLU product exactly as forward_layer: silu(gate) (mlx-rs nn::silu is a compiled fused
    // kernel) * up
    let gate = f16("silu_mul.gate")?;
    let up = f16("silu_mul.up")?;
    out.put("silu_mul.out", &silu(&gate).x()?.multiply(&up).x()?)?;

    // quantized embedding rows (8-bit g64)
    let ids = to_i32_vec(&gt["dequant8.ids"])?;
    let ids_arr = Array::from_slice(&ids, &[i32::try_from(ids.len())?]);
    out.put(
        "dequant8.out",
        &m.base.oracle_embed_tokens().lookup_ids(&ids_arr).x()?,
    )?;

    // quantized matmuls on the real layer-3 weights (2-D inputs, as stored)
    let l3 = m.base.oracle_layer(3);
    for mrows in [1, 2, 8, 17, 48] {
        out.put(
            &format!("qmm4_fusedqkv_L3.out_M{mrows}"),
            &l3.qkv_proj
                .forward(&f16(&format!("qmm4_fusedqkv_L3.x_M{mrows}"))?)
                .x()?,
        )?;
    }
    out.put(
        "qmm4_o_L3.out_M8",
        &l3.o_proj.forward(&f16("qmm4_o_L3.x_M8")?).x()?,
    )?;
    out.put(
        "qmm4_fusedgateup_L3.out_M8",
        &l3.gate_up_proj
            .forward(&f16("qmm4_fusedgateup_L3.x_M8")?)
            .x()?,
    )?;
    out.put(
        "qmm4_down_L3.out_M8",
        &l3.down_proj.forward(&f16("qmm4_down_L3.x_M8")?).x()?,
    )?;
    out.put(
        "qmm8_lmhead.out_M2",
        &m.base
            .oracle_lm_head()
            .forward(&f16("qmm8_lmhead.x_M2")?)
            .x()?,
    )?;
    Ok(out)
}
