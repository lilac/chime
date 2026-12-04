//! Single-sequence decode steps on the kit's Pinyin model: the shape of the voice and rewrite
//! decoders (one new token per step over a KV cache of 100 to 1000 tokens, `CachedStep`), used to
//! check that the fused attention ops do not slow down the long-KV decode.
//!
//! ```text
//! export CHIME_MODELS=$CHIME_PORT/models
//! cargo build --release -p chime-candle --example decode_bench
//! $CHIME_PORT/bin/with-bench-lock target/release/examples/decode_bench --variants base,f2 --kv 100,300,1000
//! ```
//!
//! A step is the model-API call of a decoder: `begin(1)`, 12 layers through the layer handle of
//! the step, `commit`, the final norm and a host readback of one hidden row (the head is left out:
//! it is not attention). The cache is rewound to its length (`truncate`) after every step so that
//! the length is the same for every sample. The variants are timed alternately in one process.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::print_stdout,
    missing_docs
)]

#[path = "../tests/common/model.rs"]
mod model;
#[path = "support/mod.rs"]
mod support;

use std::{path::PathBuf, time::Instant};

use chime_candle::{
    block::StepCtx,
    device::{DType, Device, Tensor, default_device, synchronize},
    norm::rms_norm,
};
use model::{CFG, Model};
use support::{QuietGate, flag_arg, list_arg, load_avg, ms_between, p10_50_95};

fn pack() -> PathBuf {
    let root = std::env::var_os("CHIME_MODELS").expect("set CHIME_MODELS");
    PathBuf::from(root).join("base/neural")
}

fn prompt(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| u32::try_from((i * 37 + 11) % 30_000).unwrap() + 2)
        .collect()
}

fn set_variant(name: &str) {
    use chime_candle::ops::{fused_attention, qk_rope_append, ragged_sdpa};
    let on = |op: &str| name == "all" || name.split('+').any(|o| o == op);
    ragged_sdpa::set_enabled(on("f3") || on("f23"));
    qk_rope_append::set_enabled(on("f2") || on("f23"));
    fused_attention::set_enabled(on("f23"));
    assert!(
        name == "base"
            || name == "all"
            || name.split('+').all(|o| ["f2", "f3", "f23"].contains(&o)),
        "unknown variant {name}"
    );
}

fn host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("readback")
}

fn main() {
    let variants: Vec<String> = list_arg("--variants").unwrap_or_else(|| vec!["base".into()]);
    let kvs: Vec<usize> = list_arg("--kv").map_or_else(
        || vec![16, 100, 300, 1000],
        |l| l.iter().map(|v| v.parse().expect("--kv")).collect(),
    );
    let iters: usize = list_arg("--iters").map_or(300, |v| v[0].parse().expect("--iters"));
    let device = default_device();
    let model = Model::load(&pack(), &device);
    let mut gate = QuietGate::new(!flag_arg("--no-gate"));
    println!(
        "decode_bench: single-sequence decode steps (12 layers, no head), {iters} timed \
         iterations after 40 warm-up, load {:?}",
        load_avg()
    );
    println!(
        "{:<8} {:<10} {:>9} {:>9} {:>9}",
        "KV", "variant", "p10 ms", "p50 ms", "p95 ms"
    );
    for &kv in &kvs {
        let (_, _, mut arena) = model.prefill(&prompt(kv));
        let rope = &model.rope;
        let mut step_once = |variant: &str| -> f64 {
            set_variant(variant);
            let t = Instant::now();
            let step = arena.begin(1).expect("begin");
            let pos = rope.offset(step.start(), 1).expect("positions");
            let ctx = StepCtx {
                rope,
                positions: &pos,
                lora_scales: &[],
            };
            let mut h = model.embed.lookup_batch(&[1234], 1, 1).expect("embed");
            for (l, block) in model.blocks.iter().enumerate() {
                h = block
                    .forward_layer(&h, &ctx, step.layer(l, CFG.attn_scale()))
                    .expect("block");
            }
            arena.commit(step).expect("commit");
            let normed = rms_norm(&h, &model.final_norm, 1e-6).expect("norm");
            std::hint::black_box(host(&normed));
            let ms = ms_between(t, Instant::now());
            arena.truncate(kv).expect("rewind");
            ms
        };
        // warm-up (compiles the kernels of every variant)
        for v in &variants {
            for _ in 0..40 {
                step_once(v);
            }
        }
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
        for round in 0..iters {
            if round % 50 == 0 {
                gate.wait(&device);
            }
            for k in 0..variants.len() {
                let vi = (k + round) % variants.len();
                samples[vi].push(step_once(&variants[vi]));
            }
        }
        for (vi, v) in variants.iter().enumerate() {
            let (p10, p50, p95) = p10_50_95(&samples[vi]);
            println!("{kv:<8} {v:<10} {p10:>9.3} {p50:>9.3} {p95:>9.3}");
        }
        synchronize(&device).expect("sync");
    }
}
