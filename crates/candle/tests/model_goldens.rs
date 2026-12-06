//! The kit assembled into the real Pinyin model and judged against the neural oracle: the
//! `forward_seqs` goldens (prefix path through `KvArena`, 21 sequences up to the tile boundaries
//! 31..33 and 47..48) and the `beam_steps` goldens (ragged beam steps over parents injected from
//! the golden KV, through `RaggedStep` with arena KV, SNLM and exact heads, child KV compared with
//! `BeamKvHandle::gather_layer`), the `incremental` goldens (one full pass, the prefix cache's
//! one-token extensions and single-beam steps on the same tokens) and the `mask_modes` goldens
//! (bidirectional attention), on CPU and Metal, against the shipped MLX build and the primary
//! build. This is the evidence that the KV design (no concatenation, shared arena, tree
//! attention) reproduces the MLX numerics, ahead of the engine that WS-N builds on top of it.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]

mod common;

use chime_candle::{
    attn::{Mask, sdpa},
    block::StepCtx,
    device::{DType, Tensor},
    kv::{BeamKvHandle, KvArena, RaggedStep},
    norm::rms_norm,
    ops::{fused_calls, residual_fusion_allowed},
};
use chime_golden::{Golden, Group, judge_top1, judge_topk};
use common::{
    BUILDS, Verdicts, devices, golden, host,
    model::{CFG, LAYERS, Model},
    model_path, to_device,
};

/// `forward_seqs`: embeddings, residuals, final hidden, top-32 log-probs (+ full for two).
fn forward_seqs(model: &Model, gold: &Golden, label: &str, v: &mut Verdicts) {
    let g: Group = gold.group("forward_seqs").expect("forward_seqs");
    let tol_lp = gold.tolerances().tol_lp();
    for case in g.cases() {
        let id = case["id"].as_str().expect("id");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let (emb, residuals, _arena) = model.prefill(&tokens);
        let mut put = |name: &str, got: &Tensor| {
            let key = format!("{id}.{name}");
            v.judge(
                gold,
                "forward_seqs",
                &key,
                g.tensor(&key).expect("golden"),
                &host(got),
                &model.device,
            );
        };
        put("embed", &emb);
        for l in [0usize, 1, 5, 11] {
            put(&format!("h_layer{l}"), &residuals[l]);
        }
        let h_final =
            rms_norm(&residuals[LAYERS - 1], &model.final_norm, 1e-6).expect("final norm");
        put("h_final", &h_final);
        // the prefix path: exact log-probs of the last position
        let len = tokens.len();
        let last = h_final
            .narrow(1, len - 1, 1)
            .expect("last")
            .reshape((1, CFG.hidden))
            .expect("row");
        let lp = model.exact(&last);
        let mut order: Vec<usize> = (0..lp.len()).collect();
        order.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]).then(a.cmp(&b)));
        let top: Vec<usize> = order.into_iter().take(32).collect();
        let top_lp: Vec<f32> = top.iter().map(|&i| lp[i]).collect();
        let key = format!("{id}.top32_lp");
        v.judge(
            gold,
            "forward_seqs",
            &key,
            g.tensor(&key).expect("golden"),
            &top_lp,
            &model.device,
        );
        // the argmax / top-k rules of the oracle
        let (gi, gl) = (
            g.tensor(&format!("{id}.top32_ids")).expect("ids").as_i32(),
            &g.tensor(&key).expect("lp").data,
        );
        let got_ids: Vec<i32> = top.iter().map(|&i| i32::try_from(i).expect("id")).collect();
        if let Err(e) = judge_top1(&format!("{id} on {label}"), got_ids[0], &gi, gl, tol_lp)
            .and_then(|()| judge_topk(&format!("{id} on {label}"), &got_ids, &gi, gl, tol_lp))
        {
            v.failures.push(e);
        }
        if let Ok(full) = g.tensor(&format!("{id}.full_lp")) {
            v.judge(
                gold,
                "forward_seqs",
                &format!("{id}.full_lp"),
                full,
                &lp,
                &model.device,
            );
        }
    }
}

/// A parent of a beam scenario: its KV injected from the golden into an arena of its own.
fn parent_handle(model: &Model, g: &Group, name: &str, len: usize) -> BeamKvHandle {
    let mut arena = KvArena::new(Model::shape(), len + 192, &model.device).expect("arena");
    let step = arena.begin(len).expect("begin");
    for l in 0..LAYERS {
        let kv = |which: &str| {
            let t = g
                .tensor(&format!("parent.{name}.{which}_l{l}"))
                .expect("parent kv");
            to_device(t, DType::F16, &model.device)
                .reshape((1, 8, len, 128))
                .expect("reshape")
        };
        step.append_rows(l, &kv("k"), &kv("v")).expect("append");
    }
    arena.commit(step).expect("commit");
    arena.to_beam_kv()
}

fn beam_steps(model: &Model, gold: &Golden, v: &mut Verdicts) {
    let g: Group = gold.group("beam_steps").expect("beam_steps");
    let mut cache: std::collections::HashMap<String, BeamKvHandle> =
        std::collections::HashMap::new();
    for sc in g.meta["scenarios"].as_array().expect("scenarios") {
        let id = sc["id"].as_str().expect("id");
        if sc["model_variant"] == "lora_classics_tech_snlm" {
            continue; // parents are not stored: needs the cartridges, covered by the engine tests
        }
        let names: Vec<&str> = sc["parents"]
            .as_array()
            .expect("parents")
            .iter()
            .map(|p| p.as_str().expect("name"))
            .collect();
        let lens: Vec<usize> = sc["parent_seq_lens"]
            .as_array()
            .expect("lens")
            .iter()
            .map(|n| usize::try_from(n.as_u64().expect("len")).expect("usize"))
            .collect();
        for (n, &len) in names.iter().zip(&lens) {
            cache
                .entry((*n).to_string())
                .or_insert_with(|| parent_handle(model, &g, n, len));
        }
        let parents: Vec<&BeamKvHandle> = names.iter().map(|n| &cache[*n]).collect();
        let tokens: Vec<u32> = sc["step_tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("t")).expect("u32"))
            .collect();
        let allowed: Vec<u32> = sc["allowed_ids"]
            .as_array()
            .expect("allowed")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("t")).expect("u32"))
            .collect();
        let b = parents.len();
        let step = RaggedStep::beams(&parents).expect("plan");
        assert_eq!(
            step.positions(),
            lens,
            "{id}: RoPE positions are the parent lengths"
        );
        let pos = model.rope.positions(step.positions()).expect("positions");
        let ctx = StepCtx {
            rope: &model.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let mut h = model.embed.lookup_batch(&tokens, b, 1).expect("embed");
        for (l, block) in model.blocks.iter().enumerate() {
            h = block
                .forward_layer(&h, &ctx, step.layer(l, CFG.attn_scale()))
                .expect("block");
        }
        let normed = rms_norm(&h, &model.final_norm, 1e-6)
            .expect("norm")
            .reshape((b, CFG.hidden))
            .expect("rows");
        v.judge(
            gold,
            "beam_steps",
            &format!("{id}.out_norm"),
            g.tensor(&format!("{id}.out_norm")).expect("golden"),
            &host(&normed),
            &model.device,
        );
        let lps: Vec<f32> = if sc["model_variant"] == "base_no_snlm" {
            let lp = model.exact(&normed);
            let vocab = model.embed.vocab_size();
            (0..b)
                .flat_map(|r| allowed.iter().map(move |&a| (r, a as usize)))
                .map(|(r, a)| lp[r * vocab + a.min(vocab - 1)])
                .collect()
        } else {
            host(&model.embed.rows_dot(&normed, &allowed).expect("rows_dot"))
                .iter()
                .map(|d| d - model.log_z)
                .collect()
        };
        v.judge(
            gold,
            "beam_steps",
            &format!("{id}.lps"),
            g.tensor(&format!("{id}.lps")).expect("golden"),
            &lps,
            &model.device,
        );
        if sc["need_child_kv"] == false {
            assert!(step.finish(false).expect("finish").is_empty());
            continue;
        }
        let children = step.finish(true).expect("finish");
        let child_lens: Vec<usize> = sc["child_seq_lens"]
            .as_array()
            .expect("child lens")
            .iter()
            .map(|n| usize::try_from(n.as_u64().expect("len")).expect("usize"))
            .collect();
        for (i, (kid, &len)) in children.iter().zip(&child_lens).enumerate() {
            assert_eq!(kid.seq_len(), len, "{id}: child {i} length");
            if sc["child_kv_stored"] != true {
                continue;
            }
            for l in [0usize, LAYERS - 1] {
                let (k, vv) = kid.gather_layer(l).expect("gather");
                for (which, t) in [("k", k), ("v", vv)] {
                    let key = format!("{id}.child{i}.{which}_l{l}");
                    let got = host(&t.reshape((8, len, 128)).expect("reshape"));
                    v.judge(
                        gold,
                        "beam_steps",
                        &key,
                        g.tensor(&key).expect("golden kv"),
                        &got,
                        &model.device,
                    );
                }
            }
        }
    }
}

/// `incremental`: the same token string through three decode paths (one full causal pass; the
/// prefix cache: a prefill then one-token extensions; the beam path: single-beam steps from the
/// prefix cache's root), with the exact log-probabilities, the SNLM scores and the KV of
/// layers 0 and 11.
fn incremental(model: &Model, gold: &Golden, v: &mut Verdicts) {
    let g: Group = gold.group("incremental").expect("incremental");
    for case in g.cases() {
        let id = case["id"].as_str().expect("id");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let n = usize::try_from(case["n_prefill"].as_u64().expect("n")).expect("usize");
        let k = usize::try_from(case["k_steps"].as_u64().expect("k")).expect("usize");
        let allowed: Vec<u32> = g
            .tensor(&format!("{id}.allowed_ids"))
            .expect("allowed")
            .as_i32()
            .iter()
            .map(|&a| u32::try_from(a).expect("id"))
            .collect();
        let mut put = |name: &str, got: &[f32]| {
            let key = format!("{id}.{name}");
            v.judge(
                gold,
                "incremental",
                &key,
                g.tensor(&key).expect("golden"),
                got,
                &model.device,
            );
        };
        // (full) one causal pass over all the tokens
        let (_, residuals, full_arena) = model.prefill(&tokens[..n + k]);
        let h_final = rms_norm(&residuals[LAYERS - 1], &model.final_norm, 1e-6).expect("norm");
        let rows_at = |h: &Tensor, from: usize, count: usize| -> Tensor {
            h.narrow(1, from, count)
                .expect("rows")
                .reshape((count, CFG.hidden))
                .expect("reshape")
        };
        // row j: the distribution after tokens[..n + j], i.e. the hidden of position n + j - 1
        put("full_lp", &model.exact(&rows_at(&h_final, n - 1, k + 1)));
        let snlm = |hidden: &Tensor| -> Vec<f32> {
            host(&model.embed.rows_dot(hidden, &allowed).expect("rows_dot"))
                .iter()
                .map(|d| d - model.log_z)
                .collect()
        };
        put("full_snlm", &snlm(&rows_at(&h_final, n, k)));
        // (pc) prefill n tokens, then k one-token extensions
        let (_, residuals, mut pc_arena) = model.prefill(&tokens[..n]);
        let last = |h: &Tensor| -> Tensor {
            let h = rms_norm(h, &model.final_norm, 1e-6).expect("norm");
            let len = h.dim(1).expect("len");
            rows_at(&h, len - 1, 1)
        };
        let mut pc_lp = model.exact(&last(&residuals[LAYERS - 1]));
        for j in 0..k {
            let h = model.extend(&mut pc_arena, &tokens[n + j..=n + j]);
            pc_lp.extend(model.exact(&last(&h)));
        }
        put("pc_lp", &pc_lp);
        // (beam) the root of the prefix cache, then single-beam steps
        let (_, _, root_arena) = model.prefill(&tokens[..n]);
        let mut handle = root_arena.to_beam_kv();
        let mut beam_snlm = Vec::new();
        for j in 0..k {
            let (scores, mut kids) =
                model.step_beams(&[&handle], &tokens[n + j..=n + j], &allowed, true);
            beam_snlm.extend(scores);
            handle = kids.remove(0);
        }
        put("beam_snlm", &beam_snlm);
        // the KV of layers 0 and 11: the beam path and the full pass
        for l in [0usize, LAYERS - 1] {
            let (bk, bv) = handle.gather_layer(l).expect("gather");
            let (fk, fv) = full_arena.views(l).expect("views");
            let flat = |t: &Tensor| host(&t.reshape((8, n + k, 128)).expect("reshape"));
            put(&format!("beam_k_l{l}"), &flat(&bk));
            put(&format!("beam_v_l{l}"), &flat(&bv));
            put(&format!("full_k_l{l}"), &flat(&fk));
            put(&format!("full_v_l{l}"), &flat(&fv));
        }
    }
}

/// `mask_modes`: the bidirectional pass (every position attends every position, no mask) of the
/// tagger / judge encoders, with the residual stream after layers 0 and 11 and the final hidden.
fn mask_modes(model: &Model, gold: &Golden, v: &mut Verdicts) {
    let g: Group = gold.group("mask_modes").expect("mask_modes");
    for case in g.cases() {
        let id = case["id"].as_str().expect("id");
        let tokens: Vec<u32> = case["tokens"]
            .as_array()
            .expect("tokens")
            .iter()
            .map(|t| u32::try_from(t.as_u64().expect("tok")).expect("u32"))
            .collect();
        let pos = model.rope.offset(0, 1).expect("positions");
        let ctx = StepCtx {
            rope: &model.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let mut h = model
            .embed
            .lookup_batch(&tokens, 1, tokens.len())
            .expect("embed");
        let put = |name: &str, got: &Tensor, v: &mut Verdicts| {
            let key = format!("{id}.{name}");
            let rows = got.reshape((tokens.len(), CFG.hidden)).expect("rows");
            v.judge(
                gold,
                "mask_modes",
                &key,
                g.tensor(&key).expect("golden"),
                &host(&rows),
                &model.device,
            );
        };
        for (l, block) in model.blocks.iter().enumerate() {
            h = block
                .forward(&h, &ctx, |q, k, vv| {
                    sdpa(q, k, vv, CFG.attn_scale(), Mask::None)
                })
                .expect("block");
            if l == 0 || l == LAYERS - 1 {
                put(&format!("bidir_h_layer{l}"), &h, v);
            }
        }
        let normed = rms_norm(&h, &model.final_norm, 1e-6).expect("norm");
        put("bidir_h_final", &normed, v);
    }
}

#[test]
fn the_kit_reproduces_the_forward_and_beam_step_goldens() {
    let Some(dir) = model_path("base/neural") else {
        return;
    };
    for device in devices() {
        let model = Model::load(&dir, &device);
        // the parameters of the shipped pack are inside the bound of the fused norm products: no
        // layer falls back to the composed code (`Qwen3Block::effective_fusion`)
        for (l, block) in model.blocks.iter().enumerate() {
            assert_eq!(
                block.effective_fusion(),
                block.fusion(),
                "layer {l}: a fused norm product is off for the shipped pack"
            );
        }
        for (label, build) in BUILDS {
            let Some(gold) = golden(build) else { return };
            let mut v = Verdicts::default();
            let fused_before = fused_calls();
            let residual_allowed = residual_fusion_allowed(&device);
            forward_seqs(&model, &gold, label, &mut v);
            let forward_count = v.judged.len();
            // (the beam steps are [beams, 1, hidden] inputs, the shape that a decode step has and
            // the one that the engine is optimized for; the other passes are [1, tokens, hidden])
            let (before_beams, residual_beams) = (fused_calls(), residual_fusion_allowed(&device));
            beam_steps(&model, &gold, &mut v);
            let beam_ran = fused_calls().since(before_beams);
            let beam_count = v.judged.len();
            let (before_incremental, residual_incremental) =
                (fused_calls(), residual_fusion_allowed(&device));
            incremental(&model, &gold, &mut v);
            let incremental_ran = fused_calls().since(before_incremental);
            let incremental_count = v.judged.len();
            mask_modes(&model, &gold, &mut v);
            eprintln!(
                "{} tensors of forward_seqs, {} of beam_steps, {} of incremental and {} of \
                 mask_modes",
                forward_count,
                beam_count - forward_count,
                incremental_count - beam_count,
                v.judged.len() - incremental_count
            );
            // the fused ops are what the goldens judged on the GPU
            if chime_candle::device::is_gpu(&device) {
                use chime_candle::ops::{fused_attention, qk_rope_append, ragged_sdpa};
                assert!(
                    !qk_rope_append::enabled() || qk_rope_append::calls() > 0,
                    "the fused q / k norm + rope + append never ran"
                );
                assert!(
                    !ragged_sdpa::enabled() || ragged_sdpa::calls() + fused_attention::calls() > 0,
                    "the fused ragged attention never ran"
                );
                assert!(
                    !(fused_attention::enabled()
                        && qk_rope_append::enabled()
                        && ragged_sdpa::enabled())
                        || fused_attention::calls() > 0,
                    "the one-dispatch attention never ran"
                );
                // and so are the fused norm, gate/up and residual products of the layers (the
                // policy of the environment: all of them by default): what a layer computes is the
                // same with the composed code up to rounding, so only the count can tell
                let ran = fused_calls().since(fused_before);
                let asked = model.blocks[0].fusion();
                assert_eq!(
                    (ran.norm_linear > 0, ran.gate_up > 0, ran.gelu),
                    (asked.norm_linear, asked.gate_up, 0),
                    "fused products of the layers on {} vs {label}: {ran:?} (asked: {asked:?})",
                    chime_candle::device::name(&device),
                );
                // the residual add is fused where the GPU allows it (the neural accelerators); the
                // first products of a process whose accelerator kernels cannot be built may go
                // either way
                let allowed = (residual_allowed, residual_fusion_allowed(&device));
                if !allowed.0 || !asked.residual {
                    assert_eq!(
                        ran.residual, 0,
                        "{ran:?}: the residual add is not fused here"
                    );
                } else if allowed.1 {
                    assert!(
                        ran.residual > 0,
                        "{ran:?}: the fused residual add never ran"
                    );
                    // o_proj and down_proj of every layer pass that ran the fused gate/up product
                    // (the accelerators cover the same passes with all three): the loss of the hook
                    // of one of the two would halve it. A request in the environment fuses the
                    // residual on GPUs whose kernels cover fewer rows for gate/up than for it.
                    if std::env::var_os("CHIME_CANDLE_FUSION").is_none() {
                        assert!(
                            ran.residual >= 2 * ran.gate_up,
                            "{ran:?}: a layer pass ran its fused gate/up product without both of \
                             its fused residual products"
                        );
                    }
                }
                eprintln!("fused products of the layers: {ran:?}");
                // the beam steps and the incremental steps each ran them as well (the aggregate
                // above is dominated by the forward passes: a hook or a row count that is lost
                // for the shape of one phase only would not move it)
                eprintln!("  beam steps: {beam_ran:?}, incremental: {incremental_ran:?}");
                for (phase, ran, residual_now) in [
                    ("beam steps ([beams, 1, hidden])", beam_ran, residual_beams),
                    ("incremental steps", incremental_ran, residual_incremental),
                ] {
                    assert_eq!(
                        (ran.norm_linear > 0, ran.gate_up > 0, ran.gelu),
                        (asked.norm_linear, asked.gate_up, 0),
                        "fused products of the {phase} on {}: {ran:?} (asked: {asked:?})",
                        chime_candle::device::name(&device),
                    );
                    if !residual_now || !asked.residual {
                        assert_eq!(
                            ran.residual, 0,
                            "{phase}: {ran:?}: the residual add is not fused"
                        );
                    } else {
                        assert!(
                            ran.residual > 0,
                            "{phase}: {ran:?}: the fused residual never ran"
                        );
                        if std::env::var_os("CHIME_CANDLE_FUSION").is_none() {
                            assert!(
                                ran.residual >= 2 * ran.gate_up,
                                "{phase}: {ran:?}: a layer pass ran its fused gate/up product \
                                 without both of its fused residual products"
                            );
                        }
                    }
                }
            }
            assert!(
                v.failures.is_empty(),
                "{} violations on {} vs {label}:\n{}",
                v.failures.len(),
                chime_candle::device::name(&device),
                v.failures.join("\n")
            );
            eprintln!(
                "model goldens on {} vs {label}: {} tensors within candle_tol, worst max_abs \
                 ratio {:.3} ({}), worst rms ratio {:.3} ({})",
                chime_candle::device::name(&device),
                v.judged.len(),
                v.worst.0,
                v.worst_names.0,
                v.worst.1,
                v.worst_names.1
            );
        }
    }
}
