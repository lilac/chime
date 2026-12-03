//! beam_steps, lora, lora_routing.

use std::collections::HashMap;

use anyhow::{Result, anyhow};
use chime_neural::{
    AttentionMask, LoraRouting, MlxBeamKv, MlxPrefixCache, MlxTransformer, mlx_backend::oracle,
};
use mlx_rs::{Array, Dtype};
use serde_json::{Value, json};

use crate::{
    groups_a::snlm_scores,
    models::{CLOSURE_WEIGHT, Models, mount_default_loras, mount_synth},
    util::*,
};

const N_LAYERS: usize = 12;

fn kv_from_golden(t: &HashMap<String, Array>, name: &str, seq_len: usize) -> Result<MlxBeamKv> {
    let sl = i32::try_from(seq_len)?;
    let mut keys = Vec::with_capacity(N_LAYERS);
    let mut vals = Vec::with_capacity(N_LAYERS);
    for l in 0..N_LAYERS {
        let k = t
            .get(&format!("parent.{name}.k_l{l}"))
            .ok_or_else(|| anyhow!("missing parent.{name}.k_l{l}"))?;
        let v = t
            .get(&format!("parent.{name}.v_l{l}"))
            .ok_or_else(|| anyhow!("missing parent.{name}.v_l{l}"))?;
        let k = k.reshape(&[1, 8, sl, 128]).x()?;
        let v = v.reshape(&[1, 8, sl, 128]).x()?;
        k.eval().x()?;
        v.eval().x()?;
        keys.push(k);
        vals.push(v);
    }
    Ok(MlxBeamKv {
        keys,
        vals,
        seq_len,
    })
}

struct StepOut {
    lps: Vec<f32>,
    kids: Vec<MlxBeamKv>,
    cap: Option<oracle::BeamStepCapture>,
}

fn run_step(
    model: &MlxTransformer,
    parents: &[&MlxBeamKv],
    tokens: &[u32],
    allowed: &[u32],
    scales: &[f32],
    need_kv: bool,
) -> Result<StepOut> {
    let _ = oracle::take_beam_step_capture();
    let (lps, kids) = if need_kv {
        model
            .step_beams_gather_lps(parents, tokens, allowed, scales)
            .x()?
    } else {
        (
            model
                .step_beams_gather_lps_no_kv(parents, tokens, allowed, scales)
                .x()?,
            Vec::new(),
        )
    };
    Ok(StepOut {
        lps,
        kids,
        cap: oracle::take_beam_step_capture(),
    })
}

/// Rebuilds the parent tree under `scales` exactly as Route A grows it (replaying the golden plan
/// tokens).
fn build_beam_tree(
    model: &MlxTransformer,
    scales: &[f32],
    meta: &Value,
) -> Result<HashMap<String, MlxBeamKv>> {
    let pids = as_u32s(get(meta, "prefix_ids")?)?;
    let allowed = as_u32s(get(meta, "allowed_ids")?)?;
    let top8 = as_u32s(get(meta, "top8_root")?)?;
    let plan = get(meta, "plan")?;
    let pend2 = as_u32s(get(plan, "pend2")?)?;
    let pend3 = as_u32s(get(plan, "pend3")?)?;
    let pend4 = as_u32s(get(plan, "pend4")?)?;
    let mut cache = MlxPrefixCache::new();
    model
        .ensure_prefix_cached_with_scales(&pids, scales, &mut cache)
        .x()?;
    let root = cache.to_beam_kv();
    let mut objs: HashMap<String, MlxBeamKv> = HashMap::new();
    // level 1: B=8 children of the SAME root object
    let s1 = run_step(model, &[&root; 8], &top8, &allowed, scales, true)?;
    for (i, kid) in s1.kids.into_iter().enumerate() {
        objs.insert(format!("c1_{i}"), kid);
    }
    // level 2: 8 distinct parents of equal length (concat path)
    let p2: Vec<&MlxBeamKv> = (0..8).map(|i| &objs[&format!("c1_{i}")]).collect();
    let s2 = run_step(model, &p2, &pend2, &allowed, scales, true)?;
    let kids2 = s2.kids;
    // level 3: two parents
    let s3 = run_step(
        model,
        &[&kids2[0], &kids2[1]],
        &pend3[..2],
        &allowed,
        scales,
        true,
    )?;
    let kids3 = s3.kids;
    // level 4: one parent (B=1)
    let s4 = run_step(model, &[&kids3[0]], &pend4[..1], &allowed, scales, true)?;
    for (i, kid) in kids2.into_iter().enumerate() {
        objs.insert(format!("c2_{i}"), kid);
    }
    for (i, kid) in kids3.into_iter().enumerate() {
        objs.insert(format!("c3_{i}"), kid);
    }
    for (i, kid) in s4.kids.into_iter().enumerate() {
        objs.insert(format!("c4_{i}"), kid);
    }
    objs.insert("root".into(), root);
    Ok(objs)
}

pub fn beam_steps(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("beam_steps")?;
    let gt = g.tensors("beam_steps")?;
    let mut out = GroupOut::new("beam_steps");
    let d = m.d();
    // parents stored in the golden (INPUT, f16)
    let mut objs: HashMap<String, MlxBeamKv> = HashMap::new();
    for (name, p) in get(&meta, "parents")?
        .as_object()
        .ok_or_else(|| anyhow!("parents"))?
    {
        objs.insert(
            name.clone(),
            kv_from_golden(&gt, name, as_usize(get(p, "seq_len")?)?)?,
        );
    }
    // LoRA tree: parents are NOT stored -> rebuilt by the real engine under the scenario's scales
    let lora_scales_s8 = {
        let sc = get(&meta, "scenarios")?
            .as_array()
            .ok_or_else(|| anyhow!("scenarios"))?
            .iter()
            .find(|s| s["id"].as_str() == Some("s8_ragged_b8_lora"))
            .ok_or_else(|| anyhow!("s8 missing"))?;
        as_f32s(get(sc, "lora_scales")?)?
    };
    let lobjs = build_beam_tree(&m.lora, &lora_scales_s8, &meta)?;

    let mut scenarios = Vec::new();
    for sc in get(&meta, "scenarios")?
        .as_array()
        .ok_or_else(|| anyhow!("scenarios"))?
    {
        let id = get(sc, "id")?.as_str().unwrap_or_default().to_string();
        let variant = get(sc, "model_variant")?.as_str().unwrap_or_default();
        let names = as_strs(get(sc, "parents")?)?;
        let tokens = as_u32s(get(sc, "step_tokens")?)?;
        let allowed = as_u32s(get(sc, "allowed_ids")?)?;
        let scales = as_f32s(get(sc, "lora_scales")?)?;
        let need_kv = get(sc, "need_child_kv")?.as_bool().unwrap_or(true);
        let store_kv = get(sc, "child_kv_stored")?.as_bool().unwrap_or(false);
        let (model, tree): (&MlxTransformer, &HashMap<String, MlxBeamKv>) = match variant {
            "base_snlm" => (&m.base, &objs),
            "base_no_snlm" => (&m.nosnlm, &objs),
            "lora_classics_tech_snlm" => (&m.lora, &lobjs),
            other => anyhow::bail!("unknown model variant {other}"),
        };
        // identical names -> the SAME object (pointer-equal): drives the shared-parent branch
        let parents: Vec<&MlxBeamKv> = names
            .iter()
            .map(|n| {
                tree.get(n)
                    .ok_or_else(|| anyhow!("{id}: parent {n} missing"))
            })
            .collect::<Result<_>>()?;
        let b = parents.len();
        let mm = allowed.len();
        let so = run_step(model, &parents, &tokens, &allowed, &scales, need_kv)?;
        let cap = so
            .cap
            .ok_or_else(|| anyhow!("{id}: no beam-step capture (hooks not compiled in?)"))?;
        out.put_f32(&format!("{id}.lps"), vec![b, mm], so.lps.clone());
        out.put_as(
            &format!("{id}.out_norm"),
            &cap.out_norm,
            &[i32::try_from(b)?, d],
        )?;
        if need_kv && store_kv {
            for (bi, kid) in so.kids.iter().enumerate() {
                let len = i32::try_from(kid.seq_len)?;
                for l in [0usize, 11] {
                    out.put_as(
                        &format!("{id}.child{bi}.k_l{l}"),
                        &kid.keys[l],
                        &[8, len, 128],
                    )?;
                    out.put_as(
                        &format!("{id}.child{bi}.v_l{l}"),
                        &kid.vals[l],
                        &[8, len, 128],
                    )?;
                }
            }
        }
        let mut entry = json!({
            "id": id,
            "path": cap.path,
            "child_seq_lens": so.kids.iter().map(|k| k.seq_len).collect::<Vec<_>>(),
            "parent_seq_lens": parents.iter().map(|p| p.seq_len).collect::<Vec<_>>(),
        });
        // in-situ check of the SNLM transcription used by snlm_rows / incremental: same ops on the
        // captured hidden
        if model.config().snlm_log_z.is_some() {
            let h2 = cap.out_norm.reshape(&[i32::try_from(b)?, d]).x()?;
            let ids = ids_i32(&allowed);
            let re = snlm_scores(model, &h2, &ids)?;
            let re_v = to_f32_vec(&re)?;
            entry["snlm_transcription_bitwise_equal"] = Value::Bool(
                re_v.len() == so.lps.len()
                    && re_v
                        .iter()
                        .zip(&so.lps)
                        .all(|(a, b)| a.to_bits() == b.to_bits()),
            );
        }
        if id == "s7_ragged_b8_closure_no_kv" {
            // apply_closure_bonus (beam_decoder.rs:2082) arithmetic, f32
            let closure: Vec<Value> = so
                .lps
                .chunks(mm)
                .map(|row| {
                    let max_lp = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let sum_exp: f32 = row.iter().map(|&x| (x - max_lp).exp()).sum();
                    fl((max_lp + sum_exp.max(1e-12).ln()).clamp(-9.5, 0.0))
                })
                .collect();
            entry["closure_lp_f32"] = Value::Array(closure);
            entry["closure_weight"] = fl(CLOSURE_WEIGHT);
        }
        scenarios.push(entry);
    }
    out.set("scenarios", Value::Array(scenarios));
    // tokenizer / prefix-construction check: the product's build_route_a_prefix_ids of the prefix
    // text
    let ptext = get(&meta, "prefix_text")?.as_str().unwrap_or_default();
    let gp = as_u32s(get(&meta, "prefix_ids")?)?;
    out.set(
        "prefix_ids_equal_golden",
        Value::Bool(
            m.reranker
                .oracle_prefix_ids(ptext, "", chime_phonetics::ShuangpinScheme::Full)
                == gp,
        ),
    );
    Ok(out)
}

// ----------------------------------------------------------------------------------------------
// lora
pub fn lora(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("lora")?;
    let gt = g.tensors("lora")?;
    let mut out = GroupOut::new("lora");
    let d = m.d();
    let mut lora3 = crate::models::load_model(&m.cfg, &m.paths.model_dir)?;
    mount_default_loras(&mut lora3, &m.paths, &["classics", "tech"])?;
    mount_synth(&mut lora3, &m.paths)?;
    anyhow::ensure!(
        lora3.oracle_adapter_ids() == ["classics-poetry", "tech-developer", "synth-r4"],
        "lora3 mount order"
    );
    let seqs = get(&meta, "sequences")?
        .as_object()
        .ok_or_else(|| anyhow!("sequences"))?;
    let mut cfg_json = Vec::new();
    for c in get(&meta, "configs")?
        .as_array()
        .ok_or_else(|| anyhow!("configs"))?
    {
        let cname = get(c, "id")?.as_str().unwrap_or_default().to_string();
        let scales = as_f32s(get(c, "lora_scales")?)?;
        let mdl: &MlxTransformer = if cname.starts_with("lora3") {
            &lora3
        } else {
            &m.lora
        };
        let mut sig_after: Vec<i32> = Vec::new();
        for (sname, toks) in seqs {
            let toks = as_u32s(toks)?;
            let len = i32::try_from(toks.len())?;
            let mut cache = MlxPrefixCache::new();
            mdl.ensure_prefix_cached_with_scales(&toks, &scales, &mut cache)
                .x()?;
            sig_after = cache.oracle_lora_sig().to_vec();
            let lp = cache.next_token_log_probs();
            let (ids, vals) = topk_sorted(lp, 32);
            out.put_i32(&format!("{cname}.{sname}.top32_ids"), vec![32], ids);
            out.put_f32(&format!("{cname}.{sname}.top32_lp"), vec![32], vals);
            // ORACLE extension of the Python side: the same layers with explicit LoRA scales
            let fc = mdl
                .oracle_forward_collect(&toks, AttentionMask::Causal, &scales)
                .x()?;
            out.put_as(&format!("{cname}.{sname}.h_final"), &fc.h_final, &[len, d])?;
            if sname == "A_poem20" {
                out.put_as(
                    &format!("{cname}.{sname}.h_layer0"),
                    &fc.residuals[0],
                    &[len, d],
                )?;
                out.put_as(
                    &format!("{cname}.{sname}.h_layer11"),
                    &fc.residuals[11],
                    &[len, d],
                )?;
            }
            if ["both_half", "lora3_equal", "off_empty"].contains(&cname.as_str())
                && sname == "A_poem20"
            {
                out.put_f32(
                    &format!("{cname}.{sname}.full_lp"),
                    vec![lp.len()],
                    lp.to_vec(),
                );
            }
        }
        cfg_json.push(json!({
            "id": cname,
            "adapters": mdl.oracle_adapter_ids(),
            "lora_sig": sig_after,
        }));
    }
    // projection-level unit goldens
    let unit_scales = get(&meta, "unit_scales")?
        .as_object()
        .ok_or_else(|| anyhow!("unit_scales"))?;
    let mut unit_json = Vec::new();
    for uc in get(&meta, "unit_cases")?
        .as_array()
        .ok_or_else(|| anyhow!("unit_cases"))?
    {
        let layer = as_usize(get(uc, "layer")?)?;
        let proj = get(uc, "proj")?.as_str().unwrap_or_default().to_string();
        let din = i32::try_from(as_usize(get(uc, "d_in")?)?)?;
        let dout = i32::try_from(as_usize(get(uc, "d_out")?)?)?;
        let x = gt[&format!("unit.L{layer}_{proj}.x")]
            .as_dtype(Dtype::Float16)
            .x()?;
        let out_in = gt[&format!("unit.L{layer}_{proj}.out_in")]
            .as_dtype(Dtype::Float16)
            .x()?;
        for (cname, sc) in unit_scales {
            let scales = as_f32s(sc)?;
            let res = m
                .lora
                .oracle_apply_stacked_lora(
                    layer,
                    &proj,
                    out_in.reshape(&[1, 8, dout]).x()?,
                    &x.reshape(&[1, 8, din]).x()?,
                    &scales,
                )
                .x()?;
            out.put_as(&format!("unit.L{layer}_{proj}.{cname}"), &res, &[8, dout])?;
        }
        unit_json.push(json!({
            "layer": layer, "proj": proj,
            "rank_slices": m.lora.oracle_lora_slices(layer, &proj),
        }));
    }
    out.set("configs", Value::Array(cfg_json));
    out.set("unit_cases", Value::Array(unit_json));
    Ok(out)
}

pub fn lora_routing(m: &Models, g: &Golden) -> Result<GroupOut> {
    let meta = g.json("lora_routing")?;
    let mut out = GroupOut::new("lora_routing");
    let mut cases = Vec::new();
    for c in get(&meta, "cases")?
        .as_array()
        .ok_or_else(|| anyhow!("cases"))?
    {
        let app = get(c, "app_bundle_id")?.as_str().unwrap_or_default();
        let ctxt = get(c, "left_context")?.as_str().unwrap_or_default();
        let cands = as_strs(get(c, "candidate_texts")?)?;
        let scales = m.lora.compute_lora_scales(app, ctxt, &cands);
        // adapters: classics-poetry (classical) then tech-developer (developer), base_scale 1.0
        let raw: Vec<f32> = [LoraRouting::Classical, LoraRouting::Developer]
            .iter()
            .map(|r| r.effective_scale(1.0, app, ctxt, &cands))
            .collect();
        cases.push(json!({
            "id": get(c, "id")?,
            "scales": scales.iter().map(|&s| fl(s)).collect::<Vec<_>>(),
            "raw_effective": raw.iter().map(|&s| fl(s)).collect::<Vec<_>>(),
        }));
    }
    let mut always = Vec::new();
    for c in get(&meta, "always_cases")?
        .as_array()
        .ok_or_else(|| anyhow!("always_cases"))?
    {
        let ctxt = get(c, "left_context")?.as_str().unwrap_or_default();
        let cands = as_strs(get(c, "candidate_texts")?)?;
        always.push(json!({
            "left_context": ctxt,
            "scale": fl(LoraRouting::Always.effective_scale(1.0, "", ctxt, &cands)),
        }));
    }
    out.set("cases", Value::Array(cases));
    out.set("always_cases", Value::Array(always));
    Ok(out)
}
