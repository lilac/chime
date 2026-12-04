//! Gate K.1: the `ops_unit` goldens (52 tensors, 21 outputs) of the neural oracle, judged within
//! `candle_tol` by `chime-golden` on CPU and Metal against the shipped MLX build (`alt_mlx_0.32.2`)
//! and the primary NAX build.
//!
//! Every output is produced by the kit function the model uses: `norm::rms_norm`,
//! `norm::rms_norm_heads`, `rope::{rope, rope_rows}`, `attn::sdpa`, `block::silu_mul`,
//! `Embedding::{lookup_slice, project_logits}` and `Linear::concat_outputs` / `Linear::forward`
//! with the real weights of `models/base/neural`.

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
    block::silu_mul,
    device::{DType, Device, Tensor},
    embedding::Embedding,
    loader::{RawTensors, load_raw_tensors},
    norm::{rms_norm, rms_norm_heads},
    quant::{Linear, QuantSpec},
    rope::{RopeTables, rope, rope_rows},
};
use chime_golden::Group;
use common::{BUILDS, Verdicts, devices, golden, host, model_path, to_device};

const EPS: f32 = 1e-6;
const THETA: f32 = 1e6;

/// The projections of layer 3 and the tied head, as the model builds them.
struct Weights {
    qkv: Linear,
    o_proj: Linear,
    gate_up: Linear,
    down: Linear,
    embed: Embedding,
}

fn weights(path: &std::path::Path, device: &Device) -> Weights {
    let mut raw: RawTensors =
        load_raw_tensors(&path.join("model.safetensors"), device).expect("model");
    let spec = Some(QuantSpec::new(4, 64));
    let mut lin =
        |name: &str| Linear::load(&mut raw, &format!("model.layers.3.{name}"), spec).expect(name);
    let (q, k, v) = (
        lin("self_attn.q_proj"),
        lin("self_attn.k_proj"),
        lin("self_attn.v_proj"),
    );
    let (gate, up) = (lin("mlp.gate_proj"), lin("mlp.up_proj"));
    Weights {
        qkv: Linear::concat_outputs(&[&q, &k, &v]).expect("qkv"),
        o_proj: lin("self_attn.o_proj"),
        gate_up: Linear::concat_outputs(&[&gate, &up]).expect("gate_up"),
        down: lin("mlp.down_proj"),
        embed: Embedding::load(&mut raw, "model.embed_tokens", Some(QuantSpec::new(8, 64)))
            .expect("embed"),
    }
}

#[test]
fn ops_unit_within_candle_tolerance_on_cpu_and_metal() {
    let (Some(model), true) = (
        model_path("base/neural"),
        std::env::var_os("CHIME_GOLDEN_DIR").is_some(),
    ) else {
        eprintln!("SKIP: golden or model fixtures are missing");
        return;
    };
    for device in devices() {
        let w = weights(&model, &device);
        for (label, build) in BUILDS {
            let Some(gold) = golden(build) else { return };
            let g: Group = gold.group("ops_unit").expect("ops_unit");
            let t = |name: &str| g.tensor(name).unwrap_or_else(|e| panic!("{e}"));
            let up = |name: &str| to_device(t(name), DType::F16, &device);
            let scale = g.meta["scale_sdpa"].as_f64().expect("scale") as f32;
            let mut v = Verdicts::default();
            let mut check = |name: &str, got: &Tensor| {
                v.judge(&gold, "ops_unit", name, t(name), &host(got), &device);
            };

            // rms norm over the hidden axis and per head
            let rms = rms_norm(&up("rms.x"), &up("rms.w"), EPS).expect("rms");
            check("rms.out", &rms);
            let head = rms_norm_heads(&up("rms_head.x"), &up("rms_head.w"), EPS).expect("rms_head");
            check("rms_head.out", &head);

            // rope: scalar offsets, per-row offsets for q-shaped and kv-shaped inputs
            let tables = RopeTables::new(128, THETA, 64, &device).expect("tables");
            for off in [0usize, 17] {
                let y = rope(&up("rope.x"), &tables, off).expect("rope");
                check(&format!("rope.scalar{off}.out"), &y);
            }
            let offsets: Vec<usize> = t("rope.rows.offsets")
                .as_i32()
                .iter()
                .map(|&o| usize::try_from(o).expect("offset"))
                .collect();
            let pos = tables.positions(&offsets).expect("positions");
            check(
                "rope.rows.out",
                &rope_rows(&up("rope.rows.x"), &pos, &tables).expect("rows"),
            );
            check(
                "rope.rows_kv.out",
                &rope_rows(&up("rope.rows_kv.x"), &pos, &tables).expect("rows_kv"),
            );

            // attention: causal lower-right, a single query, bidirectional, an additive array mask
            let causal = sdpa(
                &up("sdpa.q3"),
                &up("sdpa.k10"),
                &up("sdpa.v10"),
                scale,
                Mask::Causal,
            )
            .expect("causal");
            check("sdpa.causal_lower_right.out", &causal);
            let decode = sdpa(
                &up("sdpa.q1"),
                &up("sdpa.k10"),
                &up("sdpa.v10"),
                scale,
                Mask::None,
            )
            .expect("decode");
            check("sdpa.decode_nomask.out", &decode);
            let bidir = sdpa(
                &up("sdpa.q4"),
                &up("sdpa.k4"),
                &up("sdpa.v4"),
                scale,
                Mask::None,
            )
            .expect("bidir");
            check("sdpa.bidirectional.out", &bidir);
            let mask = up("sdpa.arraymask.mask");
            let masked = sdpa(
                &up("sdpa.q2"),
                &up("sdpa.k11"),
                &up("sdpa.v11"),
                scale,
                Mask::Additive(&mask),
            )
            .expect("mask");
            check("sdpa.arraymask.out", &masked);

            // SwiGLU product and the quantized embedding rows
            check(
                "silu_mul.out",
                &silu_mul(&up("silu_mul.gate"), &up("silu_mul.up")).expect("silu"),
            );
            let ids: Vec<u32> = t("dequant8.ids")
                .as_i32()
                .iter()
                .map(|&i| u32::try_from(i).expect("id"))
                .collect();
            check("dequant8.out", &w.embed.lookup_slice(&ids).expect("lookup"));

            // quantized matmuls at M = 1..48 and the other projections of layer 3, the 8-bit head
            for m in [1, 2, 8, 17, 48] {
                let y = w
                    .qkv
                    .forward(&up(&format!("qmm4_fusedqkv_L3.x_M{m}")))
                    .expect("qkv");
                check(&format!("qmm4_fusedqkv_L3.out_M{m}"), &y);
            }
            check(
                "qmm4_o_L3.out_M8",
                &w.o_proj.forward(&up("qmm4_o_L3.x_M8")).expect("o"),
            );
            check(
                "qmm4_fusedgateup_L3.out_M8",
                &w.gate_up
                    .forward(&up("qmm4_fusedgateup_L3.x_M8"))
                    .expect("gate_up"),
            );
            check(
                "qmm4_down_L3.out_M8",
                &w.down.forward(&up("qmm4_down_L3.x_M8")).expect("down"),
            );
            check(
                "qmm8_lmhead.out_M2",
                &w.embed
                    .project_logits(&up("qmm8_lmhead.x_M2"))
                    .expect("head"),
            );

            v.finish(&gold, "ops_unit", label, &device, 21);
        }
    }
}
