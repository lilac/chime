//! Kit measurements on the real Pinyin pack: the cold start of the runtime MSL compilation (gate
//! K.5), the latency of one model step built from the kit (the engine's `step_beams_gather_lps`
//! shape, comparable with `bench/results/real_engine_api/SUMMARY.md`), and the cost of cloning a
//! beam handle.
//!
//! ```text
//! export CHIME_MODELS=$CHIME_PORT/models
//! cargo run --release -p chime-candle --example kit_bench -- cold
//! CANDLE_METAL_ENABLE_FAST_MATH=0 cargo run --release -p chime-candle --example kit_bench -- cold
//! $CHIME_PORT/bin/with-bench-lock target/release/examples/kit_bench steps
//! target/release/examples/kit_bench clone
//! target/release/examples/kit_bench cold --prewarm     # the warm-up of the cold-start policy
//! target/release/examples/kit_bench digest             # hash of the bits of a forward pass
//! $CHIME_PORT/bin/with-bench-lock target/release/examples/kit_bench ab --kv 4,16 --cases same:8
//! ```
//!
//! `ab` times the same step with several [`FusionPolicy`] settings in turn (one policy per
//! iteration, round robin, in one process) behind a quiet gate (a GPU round-trip probe), the way
//! to compare the fused ops with the composed code.
//!
//! Without the ahead-of-time build (see the kit's Cargo.toml) Metal compiles every kernel library
//! from source at first use and the system caches the result per source and compile options.
//! `CANDLE_METAL_ENABLE_FAST_MATH=0` changes the compile options, so its first run is a guaranteed
//! cache miss and its second run a hit. A cache miss of every compile without touching the other
//! programs' entries is `MTL_SHADER_CACHE_SIZE=0` (the system's shader cache is not used by that
//! process at all: the true cold start, also of the GPU code of the pipelines).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::print_stdout,
    missing_docs
)]

#[path = "../tests/common/model.rs"]
mod model;

use std::{path::PathBuf, time::Instant};

use chime_candle::{
    device::{DType, Device, Tensor, default_device, name, synchronize},
    kv::{BeamKvHandle, KvArena, RaggedStep},
    ops::{FusionPolicy, fused_calls},
};
use model::{CFG, Model};

/// Host copy of a tensor as f32 (the readback that ends every engine step).
fn host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("readback")
}

fn pack() -> PathBuf {
    let root = std::env::var_os("CHIME_MODELS").expect("set CHIME_MODELS");
    PathBuf::from(root).join("base/neural")
}

/// A deterministic prompt of `n` token ids.
fn prompt(n: usize) -> Vec<u32> {
    (0..n)
        .map(|i| u32::try_from((i * 37 + 11) % 30_000).unwrap() + 2)
        .collect()
}

/// Candidate ids of the Route-A step (`M` distinct tokens).
fn allowed(m: usize) -> Vec<u32> {
    (0..m)
        .map(|i| u32::try_from(100 + i * 7).unwrap())
        .collect()
}

fn ms(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

/// Times `f` and waits for the device.
fn timed<R>(device: &Device, f: impl FnOnce() -> R) -> (R, f64) {
    let t = Instant::now();
    let r = f();
    synchronize(device).expect("sync");
    (r, ms(t.elapsed()))
}

fn cold() {
    let t0 = Instant::now();
    let device = default_device();
    println!(
        "device {} created in {:.1} ms",
        name(&device),
        ms(t0.elapsed())
    );
    // `--prewarm`: create the pipelines of the manifest on background threads while the model loads
    let prewarm = std::env::args().any(|a| a == "--prewarm").then(|| {
        chime_candle::device::prewarm(&device, chime_candle::device::manifests::PINYIN_LM)
    });
    let fast_math =
        std::env::var("CANDLE_METAL_ENABLE_FAST_MATH").unwrap_or_else(|_| "default (on)".into());
    println!("CANDLE_METAL_ENABLE_FAST_MATH = {fast_math}");
    let (model, load_ms) = timed(&device, || Model::load(&pack(), &device));
    println!(
        "{:<44} {load_ms:9.1} ms (file read + upload, no kernel yet)",
        "load model"
    );
    let tokens = prompt(11);
    let ids = allowed(24);
    let mut total_first = 0.0;
    let mut total_second = 0.0;
    let mut phase = |label: &str, run: &mut dyn FnMut()| {
        let ((), first) = timed(&device, &mut *run);
        let ((), second) = timed(&device, &mut *run);
        total_first += first;
        total_second += second;
        println!(
            "{label:<44} first {first:9.1} ms   second {second:7.2} ms   compile+first-use {:9.1} \
             ms",
            first - second
        );
    };
    phase("prefill 11 tokens (norm, rope, qmm, sdpa)", &mut || {
        let (_, _, arena) = model.prefill(&tokens);
        drop(arena);
    });
    let (_, _, arena) = model.prefill(&tokens);
    let root = arena.to_beam_kv();
    phase("beam step B=1 (vector kernels)", &mut || {
        let _ = model.step_beams(&[&root], &tokens[..1], &ids, false);
    });
    phase("beam step B=8, shared parent", &mut || {
        let parents: Vec<&BeamKvHandle> = vec![&root; 8];
        let _ = model.step_beams(&parents, &tokens[..8], &ids, false);
    });
    phase("beam step B=12 (tiled attention)", &mut || {
        let parents: Vec<&BeamKvHandle> = vec![&root; 12];
        let toks: Vec<u32> = prompt(12);
        let _ = model.step_beams(&parents, &toks, &ids, false);
    });
    phase("exact head: log_probs of 1 row", &mut || {
        let (_, res, _) = model.prefill(&tokens[..4]);
        let h = res[res.len() - 1]
            .narrow(1, 3, 1)
            .unwrap()
            .reshape((1, CFG.hidden))
            .unwrap();
        let _ = host(&model.embed.log_probs(&h).unwrap());
    });
    phase("candidate pass, 24 rows", &mut || {
        let step = RaggedStep::candidates(&root, &[6, 6, 6, 6]).unwrap();
        let rows = step.rows();
        let pos = model.rope.positions(step.positions()).unwrap();
        let ctx = chime_candle::block::StepCtx {
            rope: &model.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let toks = prompt(rows);
        let mut h = model.embed.lookup_batch(&toks, rows, 1).unwrap();
        for (l, block) in model.blocks.iter().enumerate() {
            h = block
                .forward(&h, &ctx, |q, k, v| {
                    step.attend(l, q, k, v, CFG.attn_scale())
                })
                .unwrap();
        }
        let _ = host(&h);
    });
    println!(
        "{:<44} first {total_first:9.1} ms   second {total_second:7.2} ms   total cold-start \
         overhead {:9.1} ms",
        "TOTAL of the phases",
        total_first - total_second
    );
    println!(
        "process wall time from device creation: {:.1} ms",
        ms(t0.elapsed())
    );
    if let Some(prewarm) = prewarm {
        let summary = prewarm.wait();
        println!(
            "prewarm: {} pipelines requested, {} created by it, {} failed, ended {:.1} ms after \
             it started",
            summary.requested,
            summary.created,
            summary.failed,
            ms(summary.elapsed)
        );
    }
}

/// A deterministic forward pass of the real model (prefill, beam steps of 1, 8 and 12 beams over
/// a shared and over distinct parents, the exact head, a candidate pass) reduced to a hash of the
/// bits of every value it produces: two builds or two kernel sets (for instance
/// `CANDLE_METAL_ENABLE_AOT=0` against the default) give the same digest exactly when they give
/// bit for bit the same results.
fn digest() {
    struct Fnv(u64);
    impl Fnv {
        fn feed(&mut self, values: &[f32]) {
            for v in values {
                for b in v.to_bits().to_le_bytes() {
                    self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
                }
            }
        }
    }
    let device = default_device();
    let model = Model::load(&pack(), &device);
    let tokens = prompt(11);
    let ids = allowed(24);
    let mut hash = Fnv(0xcbf2_9ce4_8422_2325);
    let mut values = 0usize;
    let mut feed = |label: &str, v: &[f32]| {
        hash.feed(v);
        values += v.len();
        println!("{label:<28} {} values", v.len());
    };
    let (emb, residuals, arena) = model.prefill(&tokens);
    feed("embeddings", &host(&emb));
    for (l, r) in residuals.iter().enumerate() {
        feed(&format!("layer {l}"), &host(r));
    }
    let root = arena.to_beam_kv();
    for b in [1usize, 8, 12] {
        let parents: Vec<&BeamKvHandle> = vec![&root; b];
        let (scores, children) = model.step_beams(&parents, &prompt(b), &ids, true);
        feed(&format!("step B={b}"), &scores);
        // a second step from the children: parents of different lengths do not occur, but the
        // child contexts (KV of 12 tokens) are read
        let refs: Vec<&BeamKvHandle> = children.iter().collect();
        let (scores, _) = model.step_beams(&refs, &prompt(b), &ids, false);
        feed(&format!("step B={b} from children"), &scores);
    }
    let (_, res, _) = model.prefill(&tokens[..4]);
    let h = res[res.len() - 1]
        .narrow(1, 3, 1)
        .unwrap()
        .reshape((1, CFG.hidden))
        .unwrap();
    feed("exact head", &host(&model.embed.log_probs(&h).unwrap()));
    println!(
        "digest {:016x} over {values} values on {}",
        hash.0,
        name(&device)
    );
}

/// The parents of a scenario: `kind` is `single`, `same`, `concat` (equal-length distinct) or
/// `hetero`.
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
        "concat" => model.step_beams(&vec![root; b], &toks, ids, true).1,
        _ => {
            // lengths L, L+1, L+2 round robin (the real engine's `hetero` benchmark: L, L-1, L-2)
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

/// `--name a,b,c` from the arguments after the sub-command.
fn list_arg(name: &str) -> Option<Vec<String>> {
    let args: Vec<String> = std::env::args().collect();
    let at = args.iter().position(|a| a == name)?;
    Some(args.get(at + 1)?.split(',').map(str::to_string).collect())
}

fn steps() {
    // `steps [--kv 16,64] [--cases single:1,hetero:8]` restricts the grid.
    let kvs: Vec<usize> = list_arg("--kv").map_or_else(
        || vec![4, 8, 16, 64, 128, 256],
        |l| l.iter().map(|v| v.parse().expect("--kv")).collect(),
    );
    let cases: Vec<(String, usize)> = list_arg("--cases").map_or_else(
        || {
            [
                ("single", 1usize),
                ("same", 8),
                ("same", 12),
                ("concat", 8),
                ("concat", 12),
                ("hetero", 8),
                ("hetero", 12),
                ("hetero", 18),
            ]
            .iter()
            .map(|&(k, b)| (k.to_string(), b))
            .collect()
        },
        |l| {
            l.iter()
                .map(|c| {
                    let (k, b) = c.split_once(':').expect("--cases kind:B");
                    (k.to_string(), b.parse().expect("B"))
                })
                .collect()
        },
    );
    let device = default_device();
    println!(
        "device {}; model-API step = plan + 12 layers + SNLM head over M=32 ids + host readback; \
         300 timed iterations after 40 warm-up",
        name(&device)
    );
    println!(
        "{:<8} {:>3} {:>5} {:>9} {:>9} {:>9} {:>11}   (ms; encode = host time until the readback \
         is requested)",
        "kind", "B", "KV", "p50", "p95", "p10", "p50 encode"
    );
    let model = Model::load(&pack(), &device);
    let ids = allowed(32);
    for (kind, b) in cases.iter().map(|(k, b)| (k.as_str(), *b)) {
        for &kv in &kvs {
            let tokens = prompt(kv);
            let mut arena: KvArena = model.prefill(&tokens).2;
            let root = arena.to_beam_kv();
            let parents = parents_for(&model, &root, kind, b, &ids);
            let refs: Vec<&BeamKvHandle> = parents.iter().collect();
            let toks = prompt(refs.len());
            let (mut samples, mut encode) = (Vec::with_capacity(300), Vec::with_capacity(300));
            for i in 0..340 {
                let t = Instant::now();
                let (scores, _) = model.step_beams(&refs, &toks, &ids, false);
                std::hint::black_box(scores);
                if i >= 40 {
                    samples.push(ms(t.elapsed()));
                    encode.push(ms(model.last_encode.get()));
                }
            }
            samples.sort_by(f64::total_cmp);
            encode.sort_by(f64::total_cmp);
            println!(
                "{kind:<8} {b:>3} {kv:>5} {:>9.2} {:>9.2} {:>9.2} {:>11.2}",
                percentile(&samples, 0.5),
                percentile(&samples, 0.95),
                percentile(&samples, 0.10),
                percentile(&encode, 0.5)
            );
            drop(arena.reset());
        }
    }
}

/// Median of 40 GPU round trips of a tiny command buffer, in microseconds.
fn probe(device: &Device) -> f64 {
    let x = Tensor::zeros((8, 8), DType::F16, device).expect("probe tensor");
    let mut v: Vec<f64> = (0..40)
        .map(|_| {
            let t = Instant::now();
            let y = x.affine(1.0, 0.0).expect("probe op");
            synchronize(device).expect("sync");
            std::hint::black_box(&y);
            t.elapsed().as_secs_f64() * 1e6
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// Waits (at most 10 s) until a probe is within 1.3x of the best seen; returns (probe us, quiet).
fn quiet_gate(device: &Device, best: &mut f64) -> (f64, bool) {
    let t = Instant::now();
    loop {
        let p = probe(device);
        *best = best.min(p).max(80.0);
        if p <= 1.3 * *best || t.elapsed().as_secs() >= 10 {
            return (p, p <= 1.3 * *best);
        }
        std::thread::sleep(std::time::Duration::from_millis(50));
    }
}

/// Turns the kernels for the neural accelerators of the M5 on (`Some(true)`), off (`Some(false)`)
/// or back to the environment (`None`) for the steps that follow.
#[cfg(target_vendor = "apple")]
fn set_accelerators(on: Option<bool>) {
    candle_nn::affine::set_nax_override(on);
}

#[cfg(not(target_vendor = "apple"))]
fn set_accelerators(_: Option<bool>) {}

/// `ab [--kv ..] [--cases ..] [--policies all,none,..] [--iters N]`: the step with several fusion
/// policies, one iteration of each in turn (the p10 / p50 of every policy and its ratio to the
/// first; a `#` line after each case says how many fused kernels one step of every policy runs).
/// A policy `nax0:all` runs `all` with the kernels for the neural accelerators off and `nax1:all`
/// with them on (the others follow `CANDLE_METAL_DISABLE_NAX`), so that those kernels are
/// compared in the same process, one step after the other. The residual add is fused only with
/// the accelerators on (`ops::residual_fusion_allowed`), so `nax0:all` runs it composed; set
/// `CHIME_CANDLE_FUSION=residual` (any value, read once per process) to fuse it with them off too.
fn ab() {
    let kvs: Vec<usize> = list_arg("--kv").map_or_else(
        || vec![4, 16, 64],
        |l| l.iter().map(|v| v.parse().expect("--kv")).collect(),
    );
    let cases: Vec<(String, usize)> = list_arg("--cases").map_or_else(
        || {
            [
                ("single", 1usize),
                ("same", 4),
                ("same", 6),
                ("same", 8),
                ("concat", 8),
                ("hetero", 8),
                ("concat", 12),
                ("hetero", 18),
            ]
            .iter()
            .map(|&(k, b)| (k.to_string(), b))
            .collect()
        },
        |l| {
            l.iter()
                .map(|c| {
                    let (k, b) = c.split_once(':').expect("--cases kind:B");
                    (k.to_string(), b.parse().expect("B"))
                })
                .collect()
        },
    );
    let policies: Vec<(String, FusionPolicy, Option<bool>)> = list_arg("--policies")
        .unwrap_or_else(|| vec!["none".into(), "all".into()])
        .into_iter()
        .map(|p| {
            let (accelerators, fusion) = match p.split_once(':') {
                Some(("nax0", rest)) => (Some(false), rest),
                Some(("nax1", rest)) => (Some(true), rest),
                _ => (None, p.as_str()),
            };
            let policy = FusionPolicy::parse(fusion);
            (p.clone(), policy, accelerators)
        })
        .collect();
    let iters: usize = list_arg("--iters").map_or(400, |v| v[0].parse().expect("--iters"));
    let device = default_device();
    println!(
        "device {}; model-API step (plan + 12 layers + SNLM head over 32 ids + readback), {iters} \
         iterations after 40 warm-up,          policies timed in turn; ms; load average at start \
         {}",
        name(&device),
        std::fs::read_to_string("/proc/loadavg")
            .unwrap_or_default()
            .trim()
    );
    let mut model = Model::load(&pack(), &device);
    let ids = allowed(32);
    let mut best_probe = f64::INFINITY;
    println!(
        "{:<8} {:>3} {:>5} {:<14} {:>8} {:>8} {:>8} {:>7}  {:>9} quiet",
        "kind", "B", "KV", "policy", "p10", "p50", "p95", "ratio", "probe us"
    );
    for (kind, b) in cases.iter().map(|(k, b)| (k.as_str(), *b)) {
        for &kv in &kvs {
            let tokens = prompt(kv);
            let mut arena: KvArena = model.prefill(&tokens).2;
            let root = arena.to_beam_kv();
            let parents = parents_for(&model, &root, kind, b, &ids);
            let refs: Vec<&BeamKvHandle> = parents.iter().collect();
            let toks = prompt(refs.len());
            // the fused kernels that one step of each policy runs: two policies that run the same
            // ones measure nothing, and a hook that stopped reaching its op would not show in the
            // times of a comparison between them until somebody asks why they are equal
            let counts: Vec<String> = policies
                .iter()
                .map(|(name, policy, accelerators)| {
                    for block in &mut model.blocks {
                        block.set_fusion(*policy);
                    }
                    set_accelerators(*accelerators);
                    let before = fused_calls();
                    std::hint::black_box(model.step_beams(&refs, &toks, &ids, false));
                    let ran = fused_calls().since(before);
                    format!(
                        "{name}: norm_linear {} gate_up {} residual {}",
                        ran.norm_linear, ran.gate_up, ran.residual
                    )
                })
                .collect();
            let (p, quiet) = quiet_gate(&device, &mut best_probe);
            let mut samples: Vec<Vec<f64>> = vec![Vec::with_capacity(iters); policies.len()];
            for i in 0..iters + 40 {
                for (pi, (_, policy, accelerators)) in policies.iter().enumerate() {
                    for block in &mut model.blocks {
                        block.set_fusion(*policy);
                    }
                    set_accelerators(*accelerators);
                    let t = Instant::now();
                    let (scores, _) = model.step_beams(&refs, &toks, &ids, false);
                    std::hint::black_box(scores);
                    if i >= 40 {
                        samples[pi].push(ms(t.elapsed()));
                    }
                }
            }
            let base = {
                let mut s = samples[0].clone();
                s.sort_by(f64::total_cmp);
                percentile(&s, 0.5)
            };
            set_accelerators(None);
            for ((name, _, _), s) in policies.iter().zip(&mut samples) {
                s.sort_by(f64::total_cmp);
                println!(
                    "{kind:<8} {b:>3} {kv:>5} {name:<14} {:>8.3} {:>8.3} {:>8.3} {:>7.3}  \
                     {p:>9.1} {quiet}",
                    percentile(s, 0.10),
                    percentile(s, 0.5),
                    percentile(s, 0.95),
                    percentile(s, 0.5) / base
                );
            }
            println!(
                "# {kind} B={b} KV={kv}: fused kernels in one step, {}",
                counts.join("; ")
            );
            drop(arena.reset());
        }
    }
}

/// `loop KIND B KV ITERS`: runs one scenario for a profiler (`xctrace`), printing nothing per step.
fn looped(args: &[String]) {
    let device = default_device();
    let (kind, b, kv, iters) = (
        args[0].as_str(),
        args[1].parse::<usize>().expect("B"),
        args[2].parse::<usize>().expect("KV"),
        args[3].parse::<usize>().expect("ITERS"),
    );
    let model = Model::load(&pack(), &device);
    let ids = allowed(32);
    let arena = model.prefill(&prompt(kv)).2;
    let root = arena.to_beam_kv();
    let parents = parents_for(&model, &root, kind, b, &ids);
    let refs: Vec<&BeamKvHandle> = parents.iter().collect();
    let toks = prompt(refs.len());
    let t = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(model.step_beams(&refs, &toks, &ids, false));
    }
    println!(
        "{iters} steps of {kind} B={b} KV={kv} in {:.1} ms ({:.3} ms/step)",
        ms(t.elapsed()),
        ms(t.elapsed()) / iters as f64
    );
}

fn clone_cost() {
    let device = Device::Cpu;
    let model = Model::load(&pack(), &device);
    let (_, _, arena) = model.prefill(&prompt(20));
    let root = arena.to_beam_kv();
    let kid = model
        .step_beams(&[&root], &prompt(1), &allowed(4), true)
        .1
        .remove(0);
    let n = 1_000_000u32;
    let t = Instant::now();
    for _ in 0..n {
        let c = std::hint::black_box(kid.clone());
        drop(c);
    }
    println!(
        "BeamKvHandle::clone + drop of a 21-token context: {:.1} ns",
        t.elapsed().as_secs_f64() * 1e9 / f64::from(n)
    );
}

fn main() {
    match std::env::args().nth(1).as_deref() {
        Some("cold") => cold(),
        Some("digest") => digest(),
        Some("steps") => steps(),
        Some("clone") => clone_cost(),
        Some("loop") => looped(&std::env::args().skip(2).collect::<Vec<_>>()),
        Some("ab") => ab(),
        _ => eprintln!(
            "usage: kit_bench cold [--prewarm]|digest|steps|ab|clone|loop KIND B KV ITERS"
        ),
    }
}
