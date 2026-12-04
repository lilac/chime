//! Host cost of planning a beam step: `RaggedStep::beams` (parents, chains, positions, the key
//! plan and its upload) and the rotary positions, for B parents whose chains are `depth` positions
//! deep, with no model work. A step that is planned and dropped claims nothing.
//!
//! ```text
//! cargo run --release -p chime-candle --example plan_bench -- --b 1,8,18 --depth 0,6,12,24
//! ```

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

#[path = "support/mod.rs"]
mod support;

use std::time::Instant;

use chime_candle::{
    device::{DType, default_device},
    kv::{BeamKvHandle, KvArena, KvShape, RaggedStep},
    rope::RopeTables,
};
use support::{list_arg, p10_50_95};

fn main() {
    let device = default_device();
    let bs: Vec<usize> = list_arg("--b").map_or_else(
        || vec![1, 8, 18],
        |l| l.iter().map(|v| v.parse().unwrap()).collect(),
    );
    let depths: Vec<usize> = list_arg("--depth").map_or_else(
        || vec![0, 6, 12, 24],
        |l| l.iter().map(|v| v.parse().unwrap()).collect(),
    );
    // The cost of the small uploads of a step: tensors of a few u32 words from the host.
    println!("upload of n u32 words (us): n p10 p50 p95");
    for n in [1usize, 8, 64, 400] {
        let words: Vec<u32> = (0..n as u32).collect();
        let mut samples = Vec::new();
        for i in 0..2040 {
            let t = Instant::now();
            let tensor = chime_candle::device::Tensor::from_slice(&words, n, &device).unwrap();
            if i >= 40 {
                samples.push(t.elapsed().as_secs_f64() * 1e6);
            }
            drop(tensor);
        }
        let (p10, p50, p95) = p10_50_95(&samples);
        println!("{n:>4} {p10:>8.1} {p50:>8.1} {p95:>8.1}");
    }
    let shape = KvShape {
        layers: 12,
        n_kv: 8,
        head_dim: 128,
        dtype: DType::F16,
    };
    let rope = RopeTables::new(128, 1e6, 512, &device).unwrap();
    println!(
        "{:>4} {:>6} {:>10} {:>10} {:>10}  (us per step: RaggedStep::beams + rope positions)",
        "B", "depth", "p10", "p50", "p95"
    );
    for &b in &bs {
        for &depth in &depths {
            let mut arena = KvArena::new(shape, 8 + b * (depth + 2) + 64, &device).unwrap();
            let step = arena.begin(8).unwrap();
            arena.commit(step).unwrap();
            let mut parents: Vec<BeamKvHandle> = vec![arena.to_beam_kv(); b];
            for _ in 0..depth {
                let refs: Vec<&BeamKvHandle> = parents.iter().collect();
                parents = RaggedStep::beams(&refs).unwrap().finish(true).unwrap();
            }
            let refs: Vec<&BeamKvHandle> = parents.iter().collect();
            let mut samples = Vec::new();
            for i in 0..2040 {
                let t = Instant::now();
                let step = RaggedStep::beams(&refs).unwrap();
                let pos = rope.positions(step.positions()).unwrap();
                std::hint::black_box((&step, &pos));
                if i >= 40 {
                    samples.push(t.elapsed().as_secs_f64() * 1e6);
                }
                drop(step);
            }
            let (p10, p50, p95) = p10_50_95(&samples);
            println!("{b:>4} {depth:>6} {p10:>10.1} {p50:>10.1} {p95:>10.1}");
        }
    }
}
