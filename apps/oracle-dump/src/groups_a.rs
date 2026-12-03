//! forward_seqs, mask_modes, snlm_rows, incremental.

use anyhow::Result;
use chime_neural::{AttentionMask, MlxPrefixCache, MlxTransformer, mlx_backend::oracle};
use mlx_rs::{
    Array, Dtype,
    ops::{broadcast_to, indexing::TryIndexOp, logsumexp_axis},
};
use serde_json::{Value, json};

use crate::{models::Models, util::*};

/// The product's SNLM branch (`step_beams_gather_lps_inner`, mlx_backend.rs:1653-1674) applied to
/// given hidden rows.
pub fn snlm_scores(model: &MlxTransformer, h_rows: &Array, ids: &[i32]) -> Result<Array> {
    let d = i32::try_from(model.config().hidden_size)?;
    let m = i32::try_from(ids.len())?;
    let sub_w = model
        .oracle_embed_tokens()
        .lookup_batch(ids, 1, m, d)
        .x()?
        .reshape(&[m, d])
        .x()?;
    let sub_w_t = sub_w.transpose().x()?;
    let sub_logits = h_rows.matmul(&sub_w_t).x()?.as_dtype(Dtype::Float32).x()?;
    let log_z = model
        .config()
        .snlm_log_z
        .ok_or_else(|| anyhow::anyhow!("model has no snlm_log_z"))?;
    sub_logits.subtract(&Array::from_f32(log_z)).x()
}

/// Exact log-softmax gathered at `ids` (the non-SNLM branch, mlx_backend.rs:1676-1695).
pub fn exact_gather(model: &MlxTransformer, h_rows: &Array, ids: &[i32]) -> Result<Array> {
    let b = h_rows.shape()[0];
    let m = i32::try_from(ids.len())?;
    let logits = model
        .oracle_lm_head()
        .forward(h_rows)
        .x()?
        .as_dtype(Dtype::Float32)
        .x()?;
    let lse = logsumexp_axis(&logits, -1, true).x()?;
    let ids1 = Array::from_slice(ids, &[1, m]);
    let ids2 = broadcast_to(&ids1, &[b, m]).x()?;
    logits.take_along_axis(&ids2, -1).x()?.subtract(&lse).x()
}

pub fn forward_seqs(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("forward_seqs")?;
    let mut out = GroupOut::new("forward_seqs");
    let full_cases = as_strs(get(&meta, "full_lp_cases")?)?;
    let layers: Vec<usize> = get(&meta, "layers_saved")?
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("layers_saved"))?
        .iter()
        .filter_map(|v| v.as_u64().map(|n| n as usize))
        .collect();
    let d = m.d();
    let mut cases = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("cases"))?
    {
        let sid = get(c, "id")?.as_str().unwrap_or_default().to_string();
        let toks = as_u32s(get(c, "tokens")?)?;
        let len = i32::try_from(toks.len())?;
        let fc = m
            .base
            .oracle_forward_collect(&toks, AttentionMask::Causal, &[])
            .x()?;
        // the hook must be the product function: compare with the public API bit for bit
        let h_pub = m
            .base
            .forward_hidden_sequence_with_mask(&toks, AttentionMask::Causal)
            .x()?;
        let same = bits_equal(&h_pub, &fc.h_final)?;
        out.put_as(&format!("{sid}.embed"), &fc.embed, &[len, d])?;
        for &l in &layers {
            out.put_as(&format!("{sid}.h_layer{l}"), &fc.residuals[l], &[len, d])?;
        }
        out.put_as(&format!("{sid}.h_final"), &fc.h_final, &[len, d])?;
        // next-token distribution through the production prefix-cache path (NOT through h_final)
        let mut cache = MlxPrefixCache::new();
        m.base.ensure_prefix_cached(&toks, &mut cache).x()?;
        let lp = cache.next_token_log_probs();
        let (ids, vals) = topk_sorted(lp, 32);
        out.put_i32(&format!("{sid}.top32_ids"), vec![32], ids.clone());
        out.put_f32(&format!("{sid}.top32_lp"), vec![32], vals.clone());
        if full_cases.contains(&sid) {
            out.put_f32(&format!("{sid}.full_lp"), vec![lp.len()], lp.to_vec());
        }
        let h_last = fc.h_final.try_index((.., (len - 1)..len, ..)).x()?;
        let (tid, p) = m.base.lm_head_top1(&h_last).x()?;
        cases.push(json!({
            "id": sid,
            "collect_hook_equals_public_forward_bitwise": same,
            "lm_head_top1": {"id": tid, "prob": fl(p)},
            "top1_margin_nats": fl(vals[0] - vals[1]),
        }));
    }
    out.set("cases", Value::Array(cases));
    Ok(out)
}

pub fn mask_modes(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("mask_modes")?;
    let mut out = GroupOut::new("mask_modes");
    let d = m.d();
    let mut used = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("cases"))?
    {
        let sid = get(c, "id")?.as_str().unwrap_or_default().to_string();
        let toks = as_u32s(get(c, "tokens")?)?;
        let len = i32::try_from(toks.len())?;
        let fc = m
            .base
            .oracle_forward_collect(&toks, AttentionMask::Bidirectional, &[])
            .x()?;
        let h_pub = m
            .base
            .forward_hidden_sequence_with_mask(&toks, AttentionMask::Bidirectional)
            .x()?;
        out.put_as(
            &format!("{sid}.bidir_h_layer0"),
            &fc.residuals[0],
            &[len, d],
        )?;
        out.put_as(
            &format!("{sid}.bidir_h_layer11"),
            &fc.residuals[11],
            &[len, d],
        )?;
        out.put_as(&format!("{sid}.bidir_h_final"), &fc.h_final, &[len, d])?;
        used.push(json!({"id": sid, "collect_hook_equals_public_forward_bitwise": bits_equal(&h_pub, &fc.h_final)?}));
    }
    out.set("cases", Value::Array(used));
    Ok(out)
}

pub fn snlm_rows(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("snlm_rows")?;
    let gt = g.tensors("snlm_rows")?;
    let mut out = GroupOut::new("snlm_rows");
    // INPUT: final-normed last-position hidden of 6 sequences (f16 values stored as f32)
    let h_rows = gt["h"].as_dtype(Dtype::Float16).x()?;
    let sets = get(&meta, "sets")?
        .as_object()
        .ok_or_else(|| anyhow::anyhow!("sets"))?;
    for (name, s) in sets {
        let ids = ids_i32(&as_u32s(get(s, "ids")?)?);
        out.put(
            &format!("{name}.scores"),
            &snlm_scores(&m.base, &h_rows, &ids)?,
        )?;
        out.put(
            &format!("{name}.exact_lp"),
            &exact_gather(&m.base, &h_rows, &ids)?,
        )?;
    }
    Ok(out)
}

pub fn incremental(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("incremental")?;
    let gt = g.tensors("incremental")?;
    let mut out = GroupOut::new("incremental");
    let d = m.d();
    let v = i32::try_from(m.vocab_size())?;
    let default_scales = m.base.oracle_default_scales();
    let mut cases_json = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow::anyhow!("cases"))?
    {
        let name = get(c, "id")?.as_str().unwrap_or_default().to_string();
        let toks = as_u32s(get(c, "tokens")?)?;
        let n = as_usize(get(c, "n_prefill")?)?;
        let k = as_usize(get(c, "k_steps")?)?;
        let allowed_i32 = to_i32_vec(&gt[&format!("{name}.allowed_ids")])?;
        let allowed: Vec<u32> = allowed_i32.iter().map(|&i| i as u32).collect();
        let (ni, ki) = (i32::try_from(n)?, i32::try_from(k)?);
        let len = i32::try_from(toks.len())?;

        // (full) all-position full-vocab log-probs and hidden states in one pass
        let fc = m
            .base
            .oracle_forward_collect(&toks, AttentionMask::Causal, &[])
            .x()?;
        let lp_all = m.base.oracle_all_position_logprobs(&toks, &[]).x()?;
        let full_lp = lp_all.try_index(((ni - 1)..(ni + ki + 1), ..)).x()?;
        out.put(&format!("{name}.full_lp"), &full_lp)?;

        // (pc) prefix-cache chain with ONE cache object
        let mut cache = MlxPrefixCache::new();
        let mut pc_rows: Vec<f32> = Vec::new();
        let mut pc_stats = Vec::new();
        for j in 0..=k {
            m.base
                .ensure_prefix_cached_with_scales(&toks[..n + j], &default_scales, &mut cache)
                .x()?;
            let st = oracle::take_prefix_stats();
            pc_rows.extend_from_slice(cache.next_token_log_probs());
            pc_stats.push(match st {
                Some(s) => json!({"prefix_len": n + j, "keep": s.keep, "common": s.common, "hit": s.hit, "delta_len": s.delta_len}),
                None => json!({"prefix_len": n + j, "error": "no stats recorded"}),
            });
        }
        out.put_f32(
            &format!("{name}.pc_lp"),
            vec![k + 1, m.vocab_size()],
            pc_rows,
        );

        // (beam) single-beam chain from a fresh n-token prefix cache
        let mut root_cache = MlxPrefixCache::new();
        m.base
            .ensure_prefix_cached(&toks[..n], &mut root_cache)
            .x()?;
        let mut parent = root_cache.to_beam_kv();
        let mut beam_rows: Vec<f32> = Vec::new();
        for j in 0..k {
            let (lps, mut kids) = m
                .base
                .step_beams_gather_lps(&[&parent], &[toks[n + j]], &allowed, &[])
                .x()?;
            beam_rows.extend_from_slice(&lps);
            parent = kids.pop().ok_or_else(|| anyhow::anyhow!("no child kv"))?;
        }
        anyhow::ensure!(parent.seq_len == n + k, "beam chain length");
        out.put_f32(
            &format!("{name}.beam_snlm"),
            vec![k, allowed.len()],
            beam_rows,
        );
        let h_slice = fc
            .h_final
            .reshape(&[len, d])
            .x()?
            .try_index((ni..(ni + ki), ..))
            .x()?;
        out.put(
            &format!("{name}.full_snlm"),
            &snlm_scores(&m.base, &h_slice, &allowed_i32)?,
        )?;
        for l in [0usize, 11] {
            out.put_as(
                &format!("{name}.beam_k_l{l}"),
                &parent.keys[l],
                &[8, len, 128],
            )?;
            out.put_as(
                &format!("{name}.beam_v_l{l}"),
                &parent.vals[l],
                &[8, len, 128],
            )?;
            out.put_as(&format!("{name}.full_k_l{l}"), &fc.keys[l], &[8, len, 128])?;
            out.put_as(&format!("{name}.full_v_l{l}"), &fc.vals[l], &[8, len, 128])?;
        }
        out.put_i32(
            &format!("{name}.allowed_ids"),
            vec![allowed_i32.len()],
            allowed_i32,
        );
        let _ = v;
        cases_json.push(json!({"id": name, "pc_stats": pc_stats}));
    }
    out.set("cases", Value::Array(cases_json));
    Ok(out)
}
