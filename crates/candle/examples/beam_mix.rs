//! Replay of the real engine's beam-search steps on the kit's Pinyin model: the end-to-end
//! benchmark of the attention and KV work (WS-O4), weighted by the PRODUCT MIX.
//!
//! The step log of the real engine (`bench/results/determinism_real_engine/H1_hooks_fwd.steplog`,
//! 7351 `step_beams_gather_lps` calls of 346 beam searches: batch size B, length of the parents,
//! heterogeneous lengths, shared parent, whether the children are kept) is replayed search by
//! search: the root is prefilled, every step picks its parents among the children of the earlier
//! steps (same length, same shape of call as the log) and keeps its children when the engine
//! did, so the arena grows exactly like in a real search (every step claims B positions that stay
//! in the arena until the next root). The time of a step is the wall time of the model-API call:
//! plan + 12 layers + SNLM head over the step's `m` allowed ids + host readback, comparable with
//! `bench/results/real_engine_api/SUMMARY.md`.
//!
//! ```text
//! export CHIME_MODELS=$CHIME_PORT/models
//! export CHIME_STEP_LOG=$CHIME_PORT/bench/results/determinism_real_engine/H1_hooks_fwd.steplog
//! cargo build --release -p chime-candle --example beam_mix
//! $CHIME_PORT/bin/with-bench-lock target/release/examples/beam_mix --variants base,fused --reps 3
//! ```
//!
//! Variants are timed alternately search by search in ONE process (the machine is shared), the
//! quiet gate (GPU round trip + CPU spin probe) runs before every block of searches, and each
//! (variant, search) keeps its fastest repetition. `--searches N` limits the replay to the
//! first `N` searches, `--out FILE` writes every step sample as JSON lines, `--log FILE` names the
//! step log (instead of `CHIME_STEP_LOG`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::print_stdout,
    clippy::similar_names,
    missing_docs
)]

#[path = "../tests/common/model.rs"]
mod model;
#[path = "support/mod.rs"]
mod support;

use std::{collections::BTreeMap, path::PathBuf, time::Instant};

use chime_candle::{device::default_device, kv::BeamKvHandle};
use model::Model;
use support::{
    QuietGate, Rng, Search, StepSpec, flag_arg, list_arg, load_avg, ms_between, p10_50_95,
    parse_step_log,
};

/// How many children per length a search keeps as candidate parents.
const POOL_CAP: usize = 24;

/// The step log of the real engine: `--log FILE` or the environment variable `CHIME_STEP_LOG`.
/// There is no default: the log is a measurement artifact of the real engine that this repository
/// does not carry.
fn step_log_path() -> PathBuf {
    let from_flag = list_arg("--log").map(|v| PathBuf::from(&v[0]));
    let Some(path) = from_flag.or_else(|| std::env::var_os("CHIME_STEP_LOG").map(PathBuf::from))
    else {
        eprintln!(
            "beam_mix: the step log of the real engine is needed: --log FILE or CHIME_STEP_LOG \
             (see the module documentation)"
        );
        std::process::exit(2);
    };
    path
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

/// `m` distinct candidate ids (the Route-A step).
fn allowed(m: usize) -> Vec<u32> {
    (0..m)
        .map(|i| u32::try_from(100 + i * 7).unwrap())
        .collect()
}

/// The parents of a step: handles of the pool with the lengths the log asks for.
fn choose_parents(
    pool: &BTreeMap<usize, Vec<BeamKvHandle>>,
    spec: &StepSpec,
    rng: &mut Rng,
    fallbacks: &mut usize,
) -> Vec<BeamKvHandle> {
    // The pool entry of a length, or the closest length that has one.
    let nearest = |len: usize, fallbacks: &mut usize| -> &Vec<BeamKvHandle> {
        if let Some(v) = pool.get(&len).filter(|v| !v.is_empty()) {
            return v;
        }
        *fallbacks += 1;
        pool.iter()
            .filter(|(_, v)| !v.is_empty())
            .min_by_key(|(l, _)| l.abs_diff(len))
            .map(|(_, v)| v)
            .expect("the pool holds at least the root")
    };
    if spec.same_parent {
        let h = nearest(spec.min_len, fallbacks)[0].clone();
        return vec![h; spec.b];
    }
    // The lengths of the rows: all equal, or round robin over the range of a heterogeneous step.
    let span = spec.max_len.saturating_sub(spec.min_len) + 1;
    (0..spec.b)
        .map(|i| {
            let len = if spec.hetero && span > 1 {
                spec.min_len + i % span
            } else {
                spec.min_len
            };
            let v = nearest(len, fallbacks);
            v[rng.below(v.len())].clone()
        })
        .collect()
}

/// The fastest repetition of a (variant, search): its total time and its step samples.
type Best = (f64, Vec<Sample>);

/// One step sample.
#[derive(Debug, Clone, Copy)]
struct Sample {
    spec: StepSpec,
    ms: f64,
    /// Host time of the call until the readback was requested (planning + encoding).
    encode_ms: f64,
}

/// Replays one search; returns the samples (with the root prefill excluded) and the number of
/// steps whose parents had to be taken from a different length than the log's.
fn replay(model: &Model, search: &Search, seed: u64) -> (Vec<Sample>, usize) {
    let root_len = search[0].min_len.max(1);
    let (_, _, arena) = model.prefill(&prompt(root_len));
    let root = arena.to_beam_kv();
    let mut pool: BTreeMap<usize, Vec<BeamKvHandle>> = BTreeMap::new();
    pool.entry(root.seq_len()).or_default().push(root);
    let mut rng = Rng(seed | 1);
    let (mut samples, mut fallbacks) = (Vec::with_capacity(search.len()), 0usize);
    for spec in search {
        let parents = choose_parents(&pool, spec, &mut rng, &mut fallbacks);
        let refs: Vec<&BeamKvHandle> = parents.iter().collect();
        let toks = prompt(refs.len());
        let ids = allowed(spec.m.max(1));
        let t = Instant::now();
        let (scores, children) = model.step_beams(&refs, &toks, &ids, spec.need_kv);
        let ms = ms_between(t, Instant::now());
        std::hint::black_box(scores);
        samples.push(Sample {
            spec: *spec,
            ms,
            encode_ms: ms_between_dur(model.last_encode.get()),
        });
        for child in children {
            let slot = pool.entry(child.seq_len()).or_default();
            if slot.len() >= POOL_CAP {
                let i = rng.below(POOL_CAP);
                slot[i] = child;
            } else {
                slot.push(child);
            }
        }
    }
    (samples, fallbacks)
}

fn ms_between_dur(d: std::time::Duration) -> f64 {
    d.as_secs_f64() * 1e3
}

/// Selects the code path of a variant: `base` is the composed attention of the kit before the
/// fused ops, every other name switches on the fused ops it lists, joined by `+`: `f2` = fused q/k
/// norm + rope + KV append, `f3` = ragged attention, `f23` = both in one dispatch (`all` = every
/// fused op).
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

fn b_class(b: usize) -> &'static str {
    match b {
        1 => "B=1",
        2..=5 => "B=2-5",
        6..=7 => "B=6-7",
        8 => "B=8",
        9..=17 => "B=9-17",
        _ => "B=18",
    }
}

fn len_class(max_len: usize) -> &'static str {
    match max_len {
        0..=3 => "len<=3",
        4..=5 => "len4-5",
        6..=7 => "len6-7",
        _ => "len8+",
    }
}

fn main() {
    let variants: Vec<String> = list_arg("--variants").unwrap_or_else(|| vec!["base".into()]);
    let reps: usize = list_arg("--reps").map_or(3, |v| v[0].parse().expect("--reps"));
    let limit: usize = list_arg("--searches").map_or(usize::MAX, |v| v[0].parse().expect("N"));
    let log = step_log_path();
    let out = list_arg("--out").map(|v| PathBuf::from(&v[0]));
    let gate_on = !flag_arg("--no-gate");
    let mut searches = parse_step_log(&std::fs::read_to_string(&log).expect("step log"));
    searches.truncate(limit);
    let total_steps: usize = searches.iter().map(Vec::len).sum();
    let device = default_device();
    println!(
        "beam_mix: {} searches, {total_steps} steps from {}; variants {variants:?}, {reps} reps; \
         load at start {:?}",
        searches.len(),
        log.display(),
        load_avg()
    );
    let model = Model::load(&pack(), &device);

    // Warm-up: compiles the kernels (every variant) and warms the allocator.
    for v in &variants {
        set_variant(v);
        for s in searches.iter().take(3) {
            let _ = replay(&model, s, 1);
        }
    }

    let mut gate = QuietGate::new(gate_on);
    // best[variant][search] = (total ms, samples) of the fastest repetition.
    let mut best: Vec<Vec<Option<Best>>> = vec![vec![None; searches.len()]; variants.len()];
    let mut fallbacks = 0usize;
    let mut noisy_blocks = 0usize;
    let mut blocks = 0usize;
    for rep in 0..reps {
        for (block_start, block) in searches.chunks(4).enumerate().map(|(i, c)| (i * 4, c)) {
            let quiet = gate.wait(&device);
            blocks += 1;
            noisy_blocks += usize::from(!quiet);
            for (si, search) in block.iter().enumerate() {
                let si = block_start + si;
                // rotate the variant order so that none is always first
                for k in 0..variants.len() {
                    let vi = (k + si + rep) % variants.len();
                    set_variant(&variants[vi]);
                    let (samples, fb) = replay(&model, search, 0x9E37_79B9 + si as u64);
                    fallbacks += fb;
                    let total: f64 = samples.iter().map(|s| s.ms).sum();
                    let slot = &mut best[vi][si];
                    if slot.as_ref().is_none_or(|(t, _)| total < *t) {
                        *slot = Some((total, samples));
                    }
                }
            }
        }
        eprintln!("rep {} of {reps} done", rep + 1);
    }

    println!(
        "fused kernel calls in this process: q/k norm + rope + append {}, ragged attention {}, \
         one-dispatch attention {}",
        chime_candle::ops::qk_rope_append::calls(),
        chime_candle::ops::ragged_sdpa::calls(),
        chime_candle::ops::fused_attention::calls()
    );
    println!(
        "gate: {blocks} blocks, {noisy_blocks} not quiet after waiting (best probe round trip \
         {:.0} us); parents with a fallback length (pool had no handle of the log's length): {} \
         of {} calls; load at end {:?}",
        gate.best_rt_us,
        fallbacks / (reps * variants.len()).max(1),
        total_steps,
        load_avg()
    );

    // Aggregate: the mix is the log itself, every step counts once.
    println!(
        "\n{:<10} {:>10} {:>10} {:>9} {:>9} {:>9} {:>11} {:>14}",
        "variant", "steps", "total ms", "mean ms", "p50 ms", "p10 ms", "encode ms", "vs first"
    );
    let first_total: f64 = best[0].iter().flatten().map(|(t, _)| *t).sum();
    for (vi, v) in variants.iter().enumerate() {
        let samples: Vec<f64> = best[vi]
            .iter()
            .flatten()
            .flat_map(|(_, s)| s.iter().map(|x| x.ms))
            .collect();
        let total: f64 = best[vi].iter().flatten().map(|(t, _)| *t).sum();
        let (p10, p50, _) = p10_50_95(&samples);
        let encode: Vec<f64> = best[vi]
            .iter()
            .flatten()
            .flat_map(|(_, s)| s.iter().map(|x| x.encode_ms))
            .collect();
        println!(
            "{v:<10} {:>10} {total:>10.1} {:>9.3} {p50:>9.3} {p10:>9.3} {:>11.3} {:>13.3}x",
            samples.len(),
            total / samples.len().max(1) as f64,
            support::mean(&encode),
            total / first_total
        );
    }

    // Per class: mean ms of the steps of the class, per variant.
    let mut classes: BTreeMap<(String, String), Vec<Vec<f64>>> = BTreeMap::new();
    for (vi, _) in variants.iter().enumerate() {
        for (_, samples) in best[vi].iter().flatten() {
            for s in samples {
                classes
                    .entry((b_class(s.spec.b).into(), len_class(s.spec.max_len).into()))
                    .or_insert_with(|| vec![Vec::new(); variants.len()])[vi]
                    .push(s.ms);
            }
        }
    }
    println!("\nmean ms per step by class (share of the mix); p50 in brackets");
    print!("{:<8} {:<8} {:>7}", "B", "len", "share");
    for v in &variants {
        print!(" {v:>16}");
    }
    println!();
    for ((b, l), per_variant) in &classes {
        let n = per_variant[0].len();
        print!(
            "{b:<8} {l:<8} {:>6.1}%",
            100.0 * n as f64 / total_steps as f64
        );
        for samples in per_variant {
            let (_, p50, _) = p10_50_95(samples);
            print!(" {:>8.3} [{p50:>5.3}]", support::mean(samples));
        }
        println!();
    }

    if let Some(path) = out {
        use std::fmt::Write as _;
        let mut lines = String::new();
        for (vi, v) in variants.iter().enumerate() {
            for (si, slot) in best[vi].iter().enumerate() {
                let Some((_, samples)) = slot else { continue };
                for (i, s) in samples.iter().enumerate() {
                    let _ = writeln!(
                        lines,
                        "{{\"variant\":\"{v}\",\"search\":{si},\"step\":{i},\"b\":{},\"m\":{},\"\
                         min_len\":{},\"max_len\":{},\"hetero\":{},\"same_parent\":{},\"need_kv\":\
                         {},\"ms\":{:.4},\"encode_ms\":{:.4}}}",
                        s.spec.b,
                        s.spec.m,
                        s.spec.min_len,
                        s.spec.max_len,
                        s.spec.hetero,
                        s.spec.same_parent,
                        s.spec.need_kv,
                        s.ms,
                        s.encode_ms
                    );
                }
            }
        }
        std::fs::write(&path, lines).expect("write samples");
        println!("\nsamples written to {}", path.display());
    }
}
