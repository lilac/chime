//! CPU-path measurements of the candle kit on the real Pinyin pack: the latency of one model step
//! on `Device::Cpu` (the grid of `kit_bench steps`), the anatomy of a step (where the wall time of
//! the 12 layers goes, operation by operation), and micro-benchmarks of the quantized projections
//! and of the attention at production shapes.
//!
//! ```text
//! export CHIME_MODELS=$CHIME_PORT/models
//! cargo run --release -p chime-candle --example cpu_bench -- steps --kv 8,16,64 --cases single:1,hetero:8
//! cargo run --release -p chime-candle --example cpu_bench -- anatomy hetero 8 16 200
//! cargo run --release -p chime-candle --example cpu_bench -- qmm
//! cargo run --release -p chime-candle --example cpu_bench -- loop hetero 8 16 2000   # for a profiler
//! ```
//!
//! Timing runs go through `$CHIME_PORT/bin/with-bench-lock`; `CANDLE_NUM_THREADS` (or
//! `RAYON_NUM_THREADS`) sizes the pool.
//! The anatomy replicates `Qwen3Block::forward` (fused q/k path) from the public pieces of the kit
//! and times every statement, so the sum of its lines is the step.

#![allow(
    clippy::many_single_char_names,
    clippy::single_match_else,
    clippy::similar_names,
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

use std::{fmt::Write as _, path::PathBuf, time::Instant};

use chime_candle::{
    attn::{RaggedPlan, RowKeys, sdpa_ragged},
    block::silu_mul,
    device::{DType, Device, Tensor},
    kv::{BeamKvHandle, KvArena, RaggedStep},
    loader::{RawTensors, load_raw_tensors, take},
    norm::{add_rms_norm, rms_norm, rms_norm_heads},
    quant::{Linear, QuantSpec},
    rope::rope_rows,
};
use model::{CFG, LAYERS, Model};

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

/// The parents of a scenario: `single`, `same`, `concat` (equal-length distinct) or `hetero`.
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
    let kvs: Vec<usize> = list_arg("--kv").map_or_else(
        || vec![4, 8, 16, 64],
        |l| l.iter().map(|v| v.parse().expect("--kv")).collect(),
    );
    let cases: Vec<(String, usize)> = list_arg("--cases").map_or_else(
        || {
            [
                ("single", 1usize),
                ("same", 8),
                ("hetero", 4),
                ("hetero", 8),
                ("hetero", 12),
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
    let iters: usize = list_arg("--iters").map_or(300, |l| l[0].parse().expect("--iters"));
    let device = Device::Cpu;
    println!(
        "device cpu, {}; model-API step = plan + 12 layers + SNLM head over M=32 ids; {iters} \
         timed iterations after 40 warm-up",
        threads()
    );
    println!(
        "{:<8} {:>3} {:>5} {:>9} {:>9} {:>9}   (ms)",
        "kind", "B", "KV", "p10", "p50", "p95"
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
            let mut samples = Vec::with_capacity(iters);
            for i in 0..iters + 40 {
                let t = Instant::now();
                let (scores, _) = model.step_beams(&refs, &toks, &ids, false);
                std::hint::black_box(scores);
                if i >= 40 {
                    samples.push(ms(t.elapsed()));
                }
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "{kind:<8} {b:>3} {kv:>5} {:>9.3} {:>9.3} {:>9.3}",
                percentile(&samples, 0.10),
                percentile(&samples, 0.5),
                percentile(&samples, 0.95),
            );
            drop(arena.reset());
        }
    }
}

/// The threads the CPU kernels of the fork run on: the barrier pool of candle-core (sized by
/// `CANDLE_NUM_THREADS`, else `RAYON_NUM_THREADS`, else the performance cores), and the rayon pool
/// that code which has not moved to the barrier pool still uses (every core unless
/// `RAYON_NUM_THREADS` says otherwise).
fn threads() -> String {
    let rayon = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, usize::from));
    format!(
        "{} barrier pool threads, {rayon} rayon threads",
        candle_core::utils::barrier_pool().n_workers() + 1
    )
}

/// `loop KIND B KV ITERS`: runs one scenario for a profiler, printing nothing per step.
fn looped(args: &[String]) {
    let (kind, b, kv, iters) = (
        args[0].as_str(),
        args[1].parse::<usize>().expect("B"),
        args[2].parse::<usize>().expect("KV"),
        args[3].parse::<usize>().expect("ITERS"),
    );
    let model = Model::load(&pack(), &Device::Cpu);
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

/// The weights of one layer, loaded through the public kit API.
struct Layer {
    input_norm: Tensor,
    qkv: Linear,
    o_proj: Linear,
    post_norm: Tensor,
    gate_up: Linear,
    down: Linear,
    ones: Tensor,
    qk_weight: Tensor,
}

fn load_layers(device: &Device) -> Vec<Layer> {
    let mut raw: RawTensors =
        load_raw_tensors(&pack().join("model.safetensors"), device).expect("model");
    let spec = Some(QuantSpec::new(4, 64));
    (0..LAYERS)
        .map(|i| {
            let p = format!("model.layers.{i}");
            let name = |s: &str| format!("{p}.{s}");
            let q = Linear::load(&mut raw, &name("self_attn.q_proj"), spec).unwrap();
            let k = Linear::load(&mut raw, &name("self_attn.k_proj"), spec).unwrap();
            let v = Linear::load(&mut raw, &name("self_attn.v_proj"), spec).unwrap();
            let q_norm = take(&mut raw, &name("self_attn.q_norm.weight")).unwrap();
            let k_norm = take(&mut raw, &name("self_attn.k_norm.weight")).unwrap();
            let d = CFG.head_dim;
            let rows = |w: &Tensor, n: usize| {
                w.reshape((1, 1, d))
                    .unwrap()
                    .broadcast_as((n, 1, d))
                    .unwrap()
                    .contiguous()
                    .unwrap()
            };
            let qk_weight = Tensor::cat(
                &[rows(&q_norm, CFG.n_heads), rows(&k_norm, CFG.n_kv_heads)],
                0,
            )
            .unwrap();
            let gate = Linear::load(&mut raw, &name("mlp.gate_proj"), spec).unwrap();
            let up = Linear::load(&mut raw, &name("mlp.up_proj"), spec).unwrap();
            Layer {
                input_norm: take(&mut raw, &name("input_layernorm.weight")).unwrap(),
                qkv: Linear::concat_outputs(&[&q, &k, &v]).unwrap(),
                o_proj: Linear::load(&mut raw, &name("self_attn.o_proj"), spec).unwrap(),
                post_norm: take(&mut raw, &name("post_attention_layernorm.weight")).unwrap(),
                gate_up: Linear::concat_outputs(&[&gate, &up]).unwrap(),
                down: Linear::load(&mut raw, &name("mlp.down_proj"), spec).unwrap(),
                ones: Tensor::ones(d, q_norm.dtype(), device).unwrap(),
                qk_weight,
            }
        })
        .collect()
}

/// Accumulated nanoseconds per named region.
#[derive(Default)]
struct Clock {
    names: Vec<&'static str>,
    nanos: Vec<u128>,
    last: Option<Instant>,
}

impl Clock {
    fn start(&mut self) {
        self.last = Some(Instant::now());
    }
    /// Charges the time since the previous mark to `name`.
    fn mark(&mut self, name: &'static str) {
        let now = Instant::now();
        let dt = now.duration_since(self.last.unwrap()).as_nanos();
        self.last = Some(now);
        match self.names.iter().position(|n| *n == name) {
            Some(i) => self.nanos[i] += dt,
            None => {
                self.names.push(name);
                self.nanos.push(dt);
            }
        }
    }
    fn report(&self, iters: usize, total_ms: f64) {
        let mut rows: Vec<(f64, &str)> = self
            .names
            .iter()
            .zip(&self.nanos)
            .map(|(n, &t)| (t as f64 / 1e6 / iters as f64, *n))
            .collect();
        rows.sort_by(|a, b| b.0.total_cmp(&a.0));
        let sum: f64 = rows.iter().map(|r| r.0).sum();
        for (t, n) in rows {
            println!("  {n:<34} {t:8.3} ms  {:5.1} %", 100.0 * t / sum);
        }
        println!(
            "  {:<34} {sum:8.3} ms  (step wall {total_ms:.3} ms)",
            "sum of the regions"
        );
    }
}

/// `anatomy KIND B KV ITERS`: the 12 layers of a beam step with a stopwatch between statements.
fn anatomy(args: &[String]) {
    let (kind, b, kv, iters) = (
        args[0].as_str(),
        args[1].parse::<usize>().expect("B"),
        args[2].parse::<usize>().expect("KV"),
        args[3].parse::<usize>().expect("ITERS"),
    );
    let device = Device::Cpu;
    let model = Model::load(&pack(), &device);
    let layers = load_layers(&device);
    let ids = allowed(32);
    let arena = model.prefill(&prompt(kv)).2;
    let root = arena.to_beam_kv();
    let parents = parents_for(&model, &root, kind, b, &ids);
    let refs: Vec<&BeamKvHandle> = parents.iter().collect();
    let toks = prompt(refs.len());
    let rows = refs.len();
    let c = &CFG;
    let mut clock = Clock::default();
    let mut total = 0.0;
    for it in 0..iters + 20 {
        let measuring = it >= 20;
        let t0 = Instant::now();
        clock.start();
        let step = RaggedStep::beams(&refs).expect("plan");
        let pos = model.rope.positions(step.positions()).expect("positions");
        let mut h = model.embed.lookup_batch(&toks, rows, 1).expect("embed");
        let mut local = Clock::default();
        local.start();
        local.mark("plan + positions + embed");
        for (l, ly) in layers.iter().enumerate() {
            let x = &h;
            let normed = rms_norm(x, &ly.input_norm, c.rms_eps).unwrap();
            local.mark("rms_norm (input)");
            let qkv = ly.qkv.forward(&normed).unwrap();
            local.mark("qkv projection");
            let all = qkv
                .reshape((rows, 1, c.n_heads + 2 * c.n_kv_heads, c.head_dim))
                .unwrap();
            let qk = all
                .narrow(2, 0, c.n_heads + c.n_kv_heads)
                .unwrap()
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap();
            local.mark("qk transpose copy");
            let qk = rms_norm_heads(&qk, &ly.ones, c.rms_eps).unwrap();
            local.mark("qk norm");
            let qk = qk.broadcast_mul(&ly.qk_weight).unwrap();
            local.mark("qk norm weight (broadcast_mul)");
            let qk = rope_rows(&qk, &pos, &model.rope).unwrap();
            local.mark("rope_rows");
            let v = all
                .narrow(2, c.n_heads + c.n_kv_heads, c.n_kv_heads)
                .unwrap()
                .transpose(1, 2)
                .unwrap();
            let q = qk.narrow(1, 0, c.n_heads).unwrap();
            let k = qk.narrow(1, c.n_heads, c.n_kv_heads).unwrap();
            local.mark("views");
            let attn = step.attend(l, &q, &k, &v, c.attn_scale()).unwrap();
            local.mark("attention (kv append + sdpa)");
            let flat = attn
                .transpose(1, 2)
                .unwrap()
                .contiguous()
                .unwrap()
                .reshape((rows, 1, c.q_dim()))
                .unwrap();
            local.mark("attn transpose copy");
            let o = ly.o_proj.forward(&flat).unwrap();
            local.mark("o_proj");
            let (resid, post) = add_rms_norm(x, &o, &ly.post_norm, c.rms_eps).unwrap();
            local.mark("add + rms_norm (post)");
            let gu = ly.gate_up.forward(&post).unwrap();
            local.mark("gate/up projection");
            let gate = gu.narrow(2, 0, c.intermediate).unwrap();
            let up = gu.narrow(2, c.intermediate, c.intermediate).unwrap();
            let act = silu_mul(&gate, &up).unwrap();
            local.mark("silu * up");
            let down = ly.down.forward(&act).unwrap();
            local.mark("down projection");
            h = resid.add(&down).unwrap();
            local.mark("residual add");
        }
        let normed = rms_norm(&h, &model.final_norm, 1e-6)
            .unwrap()
            .reshape((rows, c.hidden))
            .unwrap();
        local.mark("final norm");
        let dots = model.embed.rows_dot(&normed, &ids).unwrap();
        local.mark("head rows_dot (M=32 rows)");
        let host = dots
            .to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        std::hint::black_box(host);
        local.mark("readback");
        let _ = step.finish(false);
        if measuring {
            total += ms(t0.elapsed());
            for (n, t) in local.names.iter().zip(&local.nanos) {
                match clock.names.iter().position(|x| x == n) {
                    Some(i) => clock.nanos[i] += t,
                    None => {
                        clock.names.push(n);
                        clock.nanos.push(*t);
                    }
                }
            }
        }
    }
    println!(
        "anatomy {kind} B={b} KV={kv} on {}, mean of {iters} steps (stopwatch between statements):",
        threads()
    );
    clock.report(iters, total / iters as f64);
}

/// Times `f` `reps` times after `warm` runs; returns sorted milliseconds.
fn time_ms(warm: usize, reps: usize, mut f: impl FnMut()) -> Vec<f64> {
    for _ in 0..warm {
        f();
    }
    let mut v: Vec<f64> = (0..reps)
        .map(|_| {
            let t = Instant::now();
            f();
            ms(t.elapsed())
        })
        .collect();
    v.sort_by(f64::total_cmp);
    v
}

fn noise_tensor(dims: &[usize], dtype: DType, seed: u64) -> Tensor {
    let n: usize = dims.iter().product();
    let mut s = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let v: Vec<f32> = (0..n)
        .map(|_| {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            ((s >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 2.0
        })
        .collect();
    Tensor::from_vec(v, dims.to_vec(), &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
}

type Pick = fn(&Layer) -> &Linear;

/// `qmm`: the four projections of a layer and the head at M = 1..16, weights rotated through a
/// footprint much larger than the caches (the layers of a step are read once).
fn qmm() {
    let device = Device::Cpu;
    let layers = load_layers(&device);
    println!(
        "{}; Linear::forward of F16 activations over the 12 layers of the pack (the weights of 12 \
         layers rotate), per call",
        threads()
    );
    println!(
        "{:<8} {:>3} {:>10} {:>10} {:>10} {:>9} {:>9}",
        "shape", "M", "p10 us", "p50 us", "p95 us", "GB/s", "GMAC/s"
    );
    let shapes: [(&str, Pick); 4] = [
        ("qkv", |l| &l.qkv),
        ("o", |l| &l.o_proj),
        ("gate_up", |l| &l.gate_up),
        ("down", |l| &l.down),
    ];
    let ms_list: Vec<usize> = list_arg("--ms").map_or_else(
        || vec![1, 2, 4, 8, 12, 16],
        |l| l.iter().map(|v| v.parse().expect("--ms")).collect(),
    );
    for (name, pick) in shapes {
        let lin0 = pick(&layers[0]);
        let (k, n) = (lin0.in_features(), lin0.out_features());
        // 4-bit weights + f16 scales and biases per 64 values
        let bytes = (n * k / 2 + 2 * n * (k / 64) * 2) as f64;
        for &m in &ms_list {
            let x = noise_tensor(&[m, 1, k], DType::F16, 7);
            let mut i = 0usize;
            let v = time_ms(24, 300, || {
                let y = pick(&layers[i % LAYERS]).forward(&x).unwrap();
                std::hint::black_box(y);
                i += 1;
            });
            let (p10, p50, p95) = (
                percentile(&v, 0.1),
                percentile(&v, 0.5),
                percentile(&v, 0.95),
            );
            println!(
                "{name:<8} {m:>3} {:>10.1} {:>10.1} {:>10.1} {:>9.1} {:>9.1}",
                p10 * 1e3,
                p50 * 1e3,
                p95 * 1e3,
                bytes / (p50 * 1e-3) / 1e9,
                (m * n * k) as f64 / (p50 * 1e-3) / 1e9
            );
        }
    }
}

/// `attn`: the attention of a beam step over an arena of `T` positions (`rows` rows, each seeing
/// `visible` keys), the composed CPU path, per call.
fn attn_micro() {
    let device = Device::Cpu;
    println!("{}; sdpa_ragged on the CPU, per call", threads());
    println!(
        "{:<5} {:>6} {:>8} {:>10} {:>10}",
        "rows", "arena", "visible", "p10 us", "p50 us"
    );
    for &rows in &[1usize, 8, 12] {
        for &(arena, visible) in &[(16usize, 16usize), (64, 16), (64, 40), (256, 24)] {
            let q = noise_tensor(&[rows, 16, 1, 128], DType::F16, 1);
            let k = noise_tensor(&[1, 8, arena, 128], DType::F16, 2);
            let v = noise_tensor(&[1, 8, arena, 128], DType::F16, 3);
            let keys: Vec<RowKeys> = (0..rows)
                .map(|r| RowKeys {
                    prefix: 0..(visible - 1).min(arena),
                    extra: vec![((arena - 1 - r % 2).min(arena - 1)) as u32],
                })
                .collect();
            let plan = RaggedPlan::new(keys, arena, DType::F16, &device).unwrap();
            let t = time_ms(30, 400, || {
                std::hint::black_box(sdpa_ragged(&q, &k, &v, &plan, 0.088_388_35).unwrap());
            });
            println!(
                "{rows:<5} {arena:>6} {visible:>8} {:>10.1} {:>10.1}",
                percentile(&t, 0.1) * 1e3,
                percentile(&t, 0.5) * 1e3
            );
        }
    }
}

/// `dump KIND B KV OUT`: the scores of one step (and of the step after it, from the children),
/// as text, one value per line, to compare two builds.
fn dump(args: &[String]) {
    let (kind, b, kv) = (
        args[0].as_str(),
        args[1].parse::<usize>().expect("B"),
        args[2].parse::<usize>().expect("KV"),
    );
    let model = Model::load(&pack(), &Device::Cpu);
    let ids = allowed(32);
    let arena = model.prefill(&prompt(kv)).2;
    let root = arena.to_beam_kv();
    let parents = parents_for(&model, &root, kind, b, &ids);
    let refs: Vec<&BeamKvHandle> = parents.iter().collect();
    let toks = prompt(refs.len());
    let (first, children) = model.step_beams(&refs, &toks, &ids, true);
    let second = model
        .step_beams(&children.iter().collect::<Vec<_>>(), &toks, &ids, false)
        .0;
    let mut text = String::new();
    for v in first.iter().chain(&second) {
        writeln!(text, "{v:.9}").expect("string");
    }
    std::fs::write(&args[3], text).expect("write");
}

fn main() {
    let args: Vec<String> = std::env::args().skip(2).collect();
    match std::env::args().nth(1).as_deref() {
        Some("dump") => dump(&args),
        Some("steps") => steps(),
        Some("loop") => looped(&args),
        Some("anatomy") => anatomy(&args),
        Some("qmm") => qmm(),
        Some("attn") => attn_micro(),
        _ => eprintln!("usage: cpu_bench steps|loop|anatomy|qmm|attn ..."),
    }
}
