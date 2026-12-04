//! The kit assembled into the real Pinyin model and judged against the neural oracle: the
//! `forward_seqs` goldens (prefix path through `KvArena`, 21 sequences up to the tile boundaries
//! 31..33 and 47..48) and the `beam_steps` goldens (ragged beam steps over parents injected from
//! the golden KV, through `RaggedStep` with arena KV, SNLM and exact heads, child KV compared with
//! `BeamKvHandle::gather_layer`), on CPU and Metal, against the shipped MLX build and the primary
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
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{DType, Device, Tensor},
    embedding::Embedding,
    kv::{BeamKvHandle, KvArena, KvShape, RaggedStep},
    loader::{RawTensors, load_raw_tensors, take},
    norm::rms_norm,
    quant::QuantSpec,
    rope::RopeTables,
};
use chime_golden::{Golden, Group, judge_top1, judge_topk};
use common::{BUILDS, Verdicts, devices, golden, host, model_path, to_device};

const LAYERS: usize = 12;
const CFG: BlockConfig = BlockConfig {
    hidden: 1024,
    n_heads: 16,
    n_kv_heads: 8,
    head_dim: 128,
    intermediate: 3072,
    rms_eps: 1e-6,
};

/// The Pinyin model made of kit parts.
struct Model {
    embed: Embedding,
    blocks: Vec<Qwen3Block>,
    final_norm: Tensor,
    rope: RopeTables,
    log_z: f32,
    device: Device,
}

impl Model {
    fn load(dir: &std::path::Path, device: &Device) -> Self {
        let mut raw: RawTensors =
            load_raw_tensors(&dir.join("model.safetensors"), device).expect("model");
        let embed = Embedding::load(&mut raw, "model.embed_tokens", Some(QuantSpec::new(8, 64)))
            .expect("embed");
        let final_norm = take(&mut raw, "model.norm.weight").expect("norm");
        let blocks = (0..LAYERS)
            .map(|i| {
                Qwen3Block::load(
                    &mut raw,
                    &format!("model.layers.{i}"),
                    CFG,
                    Some(QuantSpec::new(4, 64)),
                )
                .expect("block")
            })
            .collect();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config"))
                .expect("json");
        Self {
            embed,
            blocks,
            final_norm,
            rope: RopeTables::new(128, 1e6, 256, device).expect("rope"),
            log_z: config["snlm_log_z"].as_f64().expect("snlm_log_z") as f32,
            device: device.clone(),
        }
    }

    fn shape() -> KvShape {
        KvShape {
            layers: LAYERS,
            n_kv: 8,
            head_dim: 128,
            dtype: DType::F16,
        }
    }

    /// Prefills `tokens` in one chunk; returns the embeddings, the residual stream after every
    /// layer and the arena (the prefix cache).
    fn prefill(&self, tokens: &[u32]) -> (Tensor, Vec<Tensor>, KvArena) {
        let mut arena =
            KvArena::new(Self::shape(), tokens.len() + 192, &self.device).expect("arena");
        let step = arena.begin(tokens.len()).expect("begin");
        let pos = self.rope.offset(0, 1).expect("pos");
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let emb = self
            .embed
            .lookup_batch(tokens, 1, tokens.len())
            .expect("embed");
        let mut h = emb.clone();
        let mut residuals = Vec::new();
        for (l, block) in self.blocks.iter().enumerate() {
            h = block
                .forward(&h, &ctx, |q, k, v| {
                    step.attend(l, q, k, v, CFG.attn_scale())
                })
                .expect("block");
            residuals.push(h.clone());
        }
        arena.commit(step).expect("commit");
        (emb, residuals, arena)
    }

    /// Exact log-probabilities after a final-normed hidden row `[rows, d]`: `[rows, vocab]` f32.
    fn exact(&self, normed: &Tensor) -> Vec<f32> {
        host(&self.embed.log_probs(normed).expect("log_probs"))
    }
}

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
                .forward(&h, &ctx, |q, k, vv| {
                    step.attend(l, q, k, vv, CFG.attn_scale())
                })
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

#[test]
fn the_kit_reproduces_the_forward_and_beam_step_goldens() {
    let Some(dir) = model_path("base/neural") else {
        return;
    };
    for device in devices() {
        let model = Model::load(&dir, &device);
        for (label, build) in BUILDS {
            let Some(gold) = golden(build) else { return };
            let mut v = Verdicts::default();
            forward_seqs(&model, &gold, label, &mut v);
            let forward_count = v.judged.len();
            beam_steps(&model, &gold, &mut v);
            eprintln!(
                "{} tensors of forward_seqs and {} of beam_steps",
                forward_count,
                v.judged.len() - forward_count
            );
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
