//! The model-API step of the kit on the grid of the decode-step spike and of the real engine's
//! baseline (`bench/results/real_engine_api`): `kind` (single parent, `equal` length distinct
//! parents, `hetero` lengths, `same` parent) x B x KV, with the variants (composed code, fused
//! ops) timed alternately in one process. A step is the engine's `step_beams_gather_lps`: plan +
//! 12 layers + SNLM head over 32 ids + host readback; the children are not kept (the arena does
//! not grow), as in the spike and in `kit_bench`.
//!
//! ```text
//! export CHIME_MODELS=$CHIME_PORT/models
//! $CHIME_PORT/bin/with-bench-lock target/release/examples/step_grid --variants base,f2+f3,f23
//! ```
//!
//! One JSON line per (cell, variant): `kind`, `B`, `kv`, `p10`, `p50`, `p95` in milliseconds.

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

use chime_candle::{device::default_device, kv::BeamKvHandle};
use model::Model;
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

fn allowed(m: usize) -> Vec<u32> {
    (0..m)
        .map(|i| u32::try_from(100 + i * 7).unwrap())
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

/// The parents of a scenario (the same as `kit_bench`).
fn parents_for(
    model: &Model,
    root: &BeamKvHandle,
    kind: &str,
    b: usize,
    ids: &[u32],
) -> Vec<BeamKvHandle> {
    let toks = prompt(b);
    match kind {
        "single" => vec![root.clone()],
        "same" => vec![root.clone(); b],
        "equal" => model.step_beams(&vec![root; b], &toks, ids, true).1,
        _ => {
            // lengths L, L+1, L+2 round robin
            let first = model.step_beams(&vec![root; b], &toks, ids, true).1;
            let second = model
                .step_beams(&first.iter().collect::<Vec<_>>(), &toks, ids, true)
                .1;
            (0..b)
                .map(|i| match i % 3 {
                    0 => root.clone(),
                    1 => first[i].clone(),
                    _ => second[i].clone(),
                })
                .collect()
        }
    }
}

fn main() {
    let variants: Vec<String> = list_arg("--variants").unwrap_or_else(|| vec!["base".into()]);
    let kvs: Vec<usize> = list_arg("--kv").map_or_else(
        || vec![4, 8, 16, 64, 256],
        |l| l.iter().map(|v| v.parse().expect("--kv")).collect(),
    );
    let bs: Vec<usize> = list_arg("--b").map_or_else(
        || vec![2, 4, 8, 12, 18],
        |l| l.iter().map(|v| v.parse().expect("--b")).collect(),
    );
    let kinds: Vec<String> =
        list_arg("--kinds").unwrap_or_else(|| vec!["equal".into(), "hetero".into(), "same".into()]);
    let iters: usize = list_arg("--iters").map_or(300, |v| v[0].parse().expect("--iters"));
    let device = default_device();
    let model = Model::load(&pack(), &device);
    let ids = allowed(32);
    let mut gate = QuietGate::new(!flag_arg("--no-gate"));
    eprintln!(
        "step_grid: variants {variants:?}, {iters} timed iterations after 40 warm-up, load {:?}",
        load_avg()
    );
    let mut cells: Vec<(String, usize)> = vec![("single".into(), 1)];
    for kind in &kinds {
        for &b in &bs {
            cells.push((kind.clone(), b));
        }
    }
    for (kind, b) in cells {
        for &kv in &kvs {
            let arena = model.prefill(&prompt(kv)).2;
            let root = arena.to_beam_kv();
            let parents = parents_for(&model, &root, &kind, b, &ids);
            let refs: Vec<&BeamKvHandle> = parents.iter().collect();
            let toks = prompt(refs.len());
            let run = |variant: &str| -> f64 {
                set_variant(variant);
                let t = Instant::now();
                let (scores, _) = model.step_beams(&refs, &toks, &ids, false);
                std::hint::black_box(scores);
                ms_between(t, Instant::now())
            };
            for v in &variants {
                for _ in 0..40 {
                    run(v);
                }
            }
            let mut samples: Vec<Vec<f64>> = vec![Vec::new(); variants.len()];
            let mut quiet_all = true;
            for round in 0..iters {
                if round % 100 == 0 {
                    quiet_all &= gate.wait(&device);
                }
                for k in 0..variants.len() {
                    let vi = (k + round) % variants.len();
                    samples[vi].push(run(&variants[vi]));
                }
            }
            for (vi, v) in variants.iter().enumerate() {
                let (p10, p50, p95) = p10_50_95(&samples[vi]);
                println!(
                    "{{\"variant\":\"{v}\",\"kind\":\"{kind}\",\"B\":{b},\"kv\":{kv},\"p10\":{p10:\
                     .4},\"p50\":{p50:.4},\"p95\":{p95:.4},\"quiet\":{quiet_all}}}"
                );
            }
        }
    }
}
