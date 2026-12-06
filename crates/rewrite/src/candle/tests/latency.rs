//! R.3: latency and memory against the MLX engine (by hand, under the bench lock).
//!
//! `generate_stream` is timed over the five dumped prompts, `CHIME_BENCH_ROUNDS` (default 6) rounds
//! each; the very first request is reported on its own (it carries whatever the engine still has
//! to compile) and the others give the time to the first token (TTFT: prompt assembly, tokenizer,
//! prefill, first sample and callback) and the interval between consecutive tokens. Every test is
//! one engine on one variant, so that each process reports its own peak memory:
//!
//! ```text
//! source $CHIME_PORT/env.sh
//! # candle (no MLX needed)
//! with-bench-lock /usr/bin/time -l cargo test -p chime-rewrite --release \
//!     --no-default-features --features candle --lib candle::tests::latency::candle_lora \
//!     -- --ignored --exact --nocapture
//! # MLX: the same loop through the MLX decoder, built with both engines
//! source $CHIME_PORT/bin/mlx-env.sh <tag>
//! with-bench-lock /usr/bin/time -l cargo test -p chime-rewrite --release --features mlx,candle \
//!     --lib candle::tests::latency::mlx_lora -- --ignored --exact --nocapture
//! ```
//!
//! `candle_step_split` separates the host time of a decode step (`forward_tokens` encodes 28
//! layers and returns) from the wait of `sample_next`; `CHIME_BENCH_STEPS` sets the steps per
//! prompt. `CHIME_TEST_DEVICES=cpu` times the candle engine on the CPU; the number of kernels per
//! Metal command buffer is the environment variable `CANDLE_METAL_COMPUTE_PER_BUFFER` of the fork.

use std::time::Instant;

use chime_candle::{
    CandleBackend, device,
    ops::fused_attention::{self, DecodeSwitch, scoped_decode_switch},
};

use super::{apply_device_request, golden::golden_cases, model_pack, voice_golden_dir};
use crate::{
    ChatLm, Qwen3Config, Qwen3RewriteModel, RewriteBackend, SamplingConfig,
    candle::{ahead, lm::CandleChatLm},
};

fn percentile(sorted: &[f64], p: f64) -> f64 {
    sorted[((sorted.len() - 1) as f64 * p).round() as usize]
}

fn run<B: RewriteBackend>(label: &str, variant: &str, rounds: usize, sampled: bool) {
    let rounds = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(rounds);
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, &format!("rewrite-run-{variant}")) else {
        return;
    };
    apply_device_request();
    let t0 = Instant::now();
    let model = Qwen3RewriteModel::<B>::load(&pack).unwrap();
    let load_ms = t0.elapsed().as_secs_f64() * 1e3;
    let sampling = if sampled {
        SamplingConfig::default()
    } else {
        SamplingConfig {
            max_tokens: Some(160),
            ..SamplingConfig::greedy()
        }
    };
    let cases = golden_cases(&golden, variant);
    let (mut ttft, mut first_ttft, mut tok_ms, mut tps, mut prompt_tokens) =
        (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
    for round in 0..rounds {
        for case in &cases {
            let mut stamps = Vec::new();
            let start = Instant::now();
            let r = model
                .generate_stream(
                    &case.selected,
                    &case.instruction,
                    &case.history,
                    &sampling,
                    |_| {
                        stamps.push(start.elapsed().as_secs_f64() * 1e3);
                        true
                    },
                )
                .unwrap();
            let first = stamps.first().copied().unwrap_or(0.0);
            if round == 0 && case.name == cases[0].name {
                first_ttft.push(first);
                continue;
            }
            ttft.push(first);
            prompt_tokens.push(case.prompt_ids.len() as f64);
            tok_ms.extend(stamps.windows(2).map(|w| w[1] - w[0]));
            if stamps.len() > 1 {
                tps.push((stamps.len() - 1) as f64 / ((stamps[stamps.len() - 1] - first) / 1e3));
            }
            let _ = r;
        }
    }
    ttft.sort_by(f64::total_cmp);
    tok_ms.sort_by(f64::total_cmp);
    tps.sort_by(f64::total_cmp);
    let q = |v: &[f64]| [0.0, 0.05, 0.1, 0.5, 0.95].map(|p| percentile(v, p));
    let [t0, t5, t10, t50, t95] = q(&ttft);
    let [k0, k5, k10, k50, k95] = q(&tok_ms);
    eprintln!(
        "R3 {label} {variant} {}: load {load_ms:.0} ms | first request TTFT {:.0} ms | TTFT \
         min/p5/p10/p50/p95 {t0:.1}/{t5:.1}/{t10:.1}/{t50:.1}/{t95:.1} ms (prompts {:.0} tokens \
         avg) | per-token min/p5/p10/p50/p95 {k0:.2}/{k5:.2}/{k10:.2}/{k50:.2}/{k95:.2} ms | \
         decode {:.0} tok/s p50 ({} requests, {} tokens)",
        if sampled { "sampled T0.2" } else { "greedy" },
        first_ttft[0],
        prompt_tokens.iter().sum::<f64>() / prompt_tokens.len() as f64,
        percentile(&tps, 0.5),
        ttft.len(),
        tok_ms.len(),
    );
}

#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_lora() {
    run::<CandleBackend>("candle", "lora", 6, false);
}

#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_lora_sampled() {
    run::<CandleBackend>("candle", "lora", 6, true);
}

#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_nolora() {
    run::<CandleBackend>("candle", "nolora", 6, false);
}

#[cfg(chime_mlx)]
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn mlx_lora() {
    run::<chime_mlx::MlxBackend>("mlx", "lora", 6, false);
}

#[cfg(chime_mlx)]
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn mlx_lora_sampled() {
    run::<chime_mlx::MlxBackend>("mlx", "lora", 6, true);
}

#[cfg(chime_mlx)]
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn mlx_nolora() {
    run::<chime_mlx::MlxBackend>("mlx", "nolora", 6, false);
}

/// The prefill by length of the prompt, in the lengths of the large-M gate of the CPU kernels: the
/// longest dumped prompt, repeated to each of `CHIME_BENCH_PROMPT_LENS` (default `128,512`)
/// tokens; `CHIME_BENCH_ROUNDS` (default 8) prefills of each, the first of them not counted. The
/// time is that of `forward_tokens` and of the first sample, which is what the first token of a
/// request waits for (without the tokenizer). The 512 tokens are a long selection with its
/// history: the attention of a prefill of that length is where a CPU kernel that is slow for many
/// queries shows, the dumped prompts of about 128 tokens do not.
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_prefill_by_length() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, "rewrite-run-lora") else {
        return;
    };
    apply_device_request();
    let rounds = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(8usize);
    let lens: Vec<usize> = std::env::var("CHIME_BENCH_PROMPT_LENS")
        .unwrap_or_else(|_| "128,512".to_string())
        .split(',')
        .map(|l| l.trim().parse().expect("CHIME_BENCH_PROMPT_LENS"))
        .collect();
    let cfg: Qwen3Config =
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
    let lm = CandleChatLm::load_on(&pack, &cfg, &device::default_device()).unwrap();
    let longest = golden_cases(&golden, "lora")
        .into_iter()
        .max_by_key(|c| c.prompt_ids.len())
        .unwrap();
    for len in lens {
        let ids: Vec<i32> = longest
            .prompt_ids
            .iter()
            .cycle()
            .take(len)
            .copied()
            .collect();
        let mut times = Vec::new();
        for round in 0..=rounds {
            let mut kv = lm.new_kv();
            let t = Instant::now();
            let logits = lm.forward_tokens(&ids, &mut kv).unwrap();
            let mut rng = 0u64;
            lm.sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                .unwrap();
            if round > 0 {
                times.push(t.elapsed().as_secs_f64() * 1e3);
            }
        }
        times.sort_by(f64::total_cmp);
        eprintln!(
            "R3 prefill {len} tokens: min {:.1} p10 {:.1} p50 {:.1} p90 {:.1} ms ({} prefills)",
            percentile(&times, 0.0),
            percentile(&times, 0.1),
            percentile(&times, 0.5),
            percentile(&times, 0.9),
            times.len()
        );
    }
}

/// Where a decode step of the candle engine goes: the host time of `forward_tokens` (it encodes
/// the 28 layers and returns without waiting) against the time `sample_next` then waits for the
/// device (the GPU work not yet done plus the readback of the sampled id), for `steps` greedy
/// decode steps after the prefill of each dumped prompt. A step whose encode time is close to its
/// total is bound by the host (kernel count), one with a long wait by the device.
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_step_split() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, "rewrite-run-lora") else {
        return;
    };
    apply_device_request();
    let steps = std::env::var("CHIME_BENCH_STEPS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(60);
    let cfg: Qwen3Config =
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
    let lm = CandleChatLm::load_on(&pack, &cfg, &device::default_device()).unwrap();
    let (mut prefill, mut encode, mut wait) = (Vec::new(), Vec::new(), Vec::new());
    for round in 0..3 {
        for case in golden_cases(&golden, "lora") {
            let mut kv = lm.new_kv();
            let t = Instant::now();
            let mut logits = lm.forward_tokens(&case.prompt_ids, &mut kv).unwrap();
            let encoded = t.elapsed().as_secs_f64() * 1e3;
            let mut rng = 0u64;
            let mut tok = lm
                .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                .unwrap();
            if round > 0 {
                prefill.push(t.elapsed().as_secs_f64() * 1e3);
                eprintln!(
                    "prefill {} tokens: encode {encoded:.1} ms, total with first sample {:.1} ms",
                    case.prompt_ids.len(),
                    prefill[prefill.len() - 1]
                );
            }
            for _ in 0..steps {
                let t = Instant::now();
                logits = lm
                    .forward_tokens(&[i32::try_from(tok).unwrap()], &mut kv)
                    .unwrap();
                let e = t.elapsed().as_secs_f64() * 1e3;
                tok = lm
                    .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                    .unwrap();
                if round > 0 {
                    encode.push(e);
                    wait.push(t.elapsed().as_secs_f64() * 1e3 - e);
                }
            }
        }
    }
    let total: Vec<f64> = encode.iter().zip(&wait).map(|(e, w)| e + w).collect();
    let line = |name: &str, v: &[f64]| {
        let mut v = v.to_vec();
        v.sort_by(f64::total_cmp);
        eprintln!(
            "R3 step split {name}: min {:.2} p5 {:.2} p10 {:.2} p50 {:.2} p95 {:.2} ms ({} steps)",
            percentile(&v, 0.0),
            percentile(&v, 0.05),
            percentile(&v, 0.1),
            percentile(&v, 0.5),
            percentile(&v, 0.95),
            v.len()
        );
    };
    line("forward_tokens (host encode)", &encode);
    line("sample_next (wait + readback)", &wait);
    line("token total", &total);
}

/// The greedy decode with and without the step that runs ahead of the host (`ahead.rs`),
/// interleaved in one process over the five dumped prompts of the `LoRA` variant: the order of the
/// two alternates every round. The time to the first token, the interval between consecutive tokens
/// and the decode rate of every request are reported for both.
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_lora_ahead_ab() {
    let rounds: usize = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(6);
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, "rewrite-run-lora") else {
        return;
    };
    apply_device_request();
    // a pause between the requests (`CHIME_BENCH_GAP_MS`, default none): with none the step that
    // the decode of one request leaves in flight at its end is still running when the next request
    // submits its prefill
    let gap_ms: u64 = std::env::var("CHIME_BENCH_GAP_MS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(0);
    let model = Qwen3RewriteModel::<CandleBackend>::load(&pack).unwrap();
    let sampling = SamplingConfig {
        max_tokens: Some(160),
        ..SamplingConfig::greedy()
    };
    let cases = golden_cases(&golden, "lora");
    let mut ttft = [Vec::new(), Vec::new()];
    let mut tok_ms = [Vec::new(), Vec::new()];
    let mut tps = [Vec::new(), Vec::new()];
    let mut texts: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    for round in 0..=rounds {
        for j in 0..2 {
            let ahead = (j + round) % 2 == 1;
            ahead::set_enabled(ahead);
            for case in &cases {
                if gap_ms > 0 {
                    std::thread::sleep(std::time::Duration::from_millis(gap_ms));
                }
                let mut stamps = Vec::new();
                let start = Instant::now();
                let r = model
                    .generate_stream(
                        &case.selected,
                        &case.instruction,
                        &case.history,
                        &sampling,
                        |_| {
                            stamps.push(start.elapsed().as_secs_f64() * 1e3);
                            true
                        },
                    )
                    .unwrap();
                if round == 0 {
                    // the first round warms up both variants (kernels, arenas); its texts are the
                    // check that both give the same transcripts
                    texts[usize::from(ahead)].push(r.raw_text);
                    continue;
                }
                let first = stamps.first().copied().unwrap_or(0.0);
                ttft[usize::from(ahead)].push(first);
                tok_ms[usize::from(ahead)].extend(stamps.windows(2).map(|w| w[1] - w[0]));
                if stamps.len() > 1 {
                    tps[usize::from(ahead)].push(
                        (stamps.len() - 1) as f64 / ((stamps[stamps.len() - 1] - first) / 1e3),
                    );
                }
            }
        }
    }
    ahead::set_enabled(true);
    assert_eq!(texts[0], texts[1], "the two decodes give the same text");
    if gap_ms > 0 {
        eprintln!("R3 AB: {gap_ms} ms between the requests");
    }
    for (i, name) in ["sequential", "step ahead"].into_iter().enumerate() {
        ttft[i].sort_by(f64::total_cmp);
        tok_ms[i].sort_by(f64::total_cmp);
        tps[i].sort_by(f64::total_cmp);
        let q = |v: &[f64]| [0.0, 0.1, 0.5, 0.9].map(|p| percentile(v, p));
        let [t0, t10, t50, t90] = q(&ttft[i]);
        let [k0, k10, k50, k90] = q(&tok_ms[i]);
        eprintln!(
            "R3 AB {name}: TTFT min/p10/p50/p90 {t0:.1}/{t10:.1}/{t50:.1}/{t90:.1} ms | per-token \
             min/p10/p50/p90 {k0:.2}/{k10:.2}/{k50:.2}/{k90:.2} ms | decode {:.0} tok/s p50 ({} \
             requests, {} tokens)",
            percentile(&tps[i], 0.5),
            ttft[i].len(),
            tok_ms[i].len(),
        );
    }
}

/// The attention of the decode step in one dispatch against the composed one (the seven dispatches
/// of the closure form: `CHIME_CANDLE_FUSED_DECODE_ATTN=0`), interleaved in one process on the
/// `LoRA` variant, the order of the two alternating every round:
///
/// * the five dumped prompts through `generate_stream` (the time to the first token, the interval
///   between the tokens, the decode rate), which must give the same texts;
/// * greedy decode steps after a prompt of `CHIME_BENCH_KV` tokens (default `118,500,900,1500`, the
///   last above the 1,024 keys from which the kernel is not used; random ids), `CHIME_BENCH_STEPS`
///   of them (default 64) per sample: milliseconds per token.
#[test]
#[ignore = "R.3 timing: run by hand under with-bench-lock"]
fn candle_lora_decode_attention_ab() {
    let rounds: usize = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(6);
    let steps: usize = std::env::var("CHIME_BENCH_STEPS")
        .ok()
        .and_then(|r| r.parse().ok())
        .unwrap_or(64);
    let lengths: Vec<usize> = std::env::var("CHIME_BENCH_KV")
        .unwrap_or_else(|_| "118,500,900,1500".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .collect();
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, "rewrite-run-lora") else {
        return;
    };
    apply_device_request();
    let switch = |on: bool| {
        if on {
            DecodeSwitch::On
        } else {
            DecodeSwitch::Off
        }
    };
    let name = |on: bool| if on { "one dispatch" } else { "composed" };
    let model = Qwen3RewriteModel::<CandleBackend>::load(&pack).unwrap();
    let sampling = SamplingConfig {
        max_tokens: Some(160),
        ..SamplingConfig::greedy()
    };
    let cases = golden_cases(&golden, "lora");
    let mut ttft = [Vec::new(), Vec::new()];
    let mut tok_ms = [Vec::new(), Vec::new()];
    let mut tps = [Vec::new(), Vec::new()];
    let mut texts: [Vec<String>; 2] = [Vec::new(), Vec::new()];
    let mut kernels = [0usize; 2];
    for round in 0..=rounds {
        for j in 0..2 {
            let on = (j + round) % 2 == 1;
            let _scoped = scoped_decode_switch(switch(on));
            let before = fused_attention::decode_calls();
            for case in &cases {
                let mut stamps = Vec::new();
                let start = Instant::now();
                let r = model
                    .generate_stream(
                        &case.selected,
                        &case.instruction,
                        &case.history,
                        &sampling,
                        |_| {
                            stamps.push(start.elapsed().as_secs_f64() * 1e3);
                            true
                        },
                    )
                    .unwrap();
                if round == 0 {
                    texts[usize::from(on)].push(r.raw_text);
                    continue;
                }
                let first = stamps.first().copied().unwrap_or(0.0);
                ttft[usize::from(on)].push(first);
                tok_ms[usize::from(on)].extend(stamps.windows(2).map(|w| w[1] - w[0]));
                if stamps.len() > 1 {
                    tps[usize::from(on)].push(
                        (stamps.len() - 1) as f64 / ((stamps[stamps.len() - 1] - first) / 1e3),
                    );
                }
            }
            kernels[usize::from(on)] += fused_attention::decode_calls() - before;
        }
    }
    eprintln!(
        "R3 DA kernel runs on the thread of the test: composed {}, one dispatch {}",
        kernels[0], kernels[1]
    );
    assert_eq!(kernels[0], 0, "the composed variant ran the kernel");
    assert!(
        kernels[1] > 0,
        "the one-dispatch variant never ran the kernel"
    );
    assert_eq!(texts[0], texts[1], "the two decodes give the same text");
    for on in [false, true] {
        let i = usize::from(on);
        ttft[i].sort_by(f64::total_cmp);
        tok_ms[i].sort_by(f64::total_cmp);
        tps[i].sort_by(f64::total_cmp);
        let q = |v: &[f64]| [0.0, 0.1, 0.5, 0.9].map(|p| percentile(v, p));
        let [t0, t10, t50, t90] = q(&ttft[i]);
        let [k0, k10, k50, k90] = q(&tok_ms[i]);
        eprintln!(
            "R3 DA {}: TTFT min/p10/p50/p90 {t0:.1}/{t10:.1}/{t50:.1}/{t90:.1} ms | per-token \
             min/p10/p50/p90 {k0:.2}/{k10:.2}/{k50:.2}/{k90:.2} ms | decode {:.0} tok/s p50 ({} \
             requests, {} tokens)",
            name(on),
            percentile(&tps[i], 0.5),
            ttft[i].len(),
            tok_ms[i].len(),
        );
    }

    // greedy steps at longer caches
    let cfg: Qwen3Config =
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
    let lm = CandleChatLm::load_on(&pack, &cfg, &device::default_device()).unwrap();
    let vocab = i32::try_from(cfg.vocab_size).unwrap();
    for &len in &lengths {
        let prompt: Vec<i32> = (0..len)
            .map(|i| i32::try_from((i * 7919 + 13) % 100_000).unwrap() % vocab)
            .collect();
        let run = |on: bool| -> f64 {
            let _scoped = scoped_decode_switch(switch(on));
            let mut kv = lm.new_kv();
            let mut logits = lm.forward_tokens(&prompt, &mut kv).unwrap();
            let mut rng = 0u64;
            let mut tok = lm
                .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                .unwrap();
            let t = Instant::now();
            for _ in 0..steps {
                logits = lm
                    .forward_tokens(&[i32::try_from(tok).unwrap()], &mut kv)
                    .unwrap();
                tok = lm
                    .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                    .unwrap();
            }
            t.elapsed().as_secs_f64() * 1e3 / steps as f64
        };
        for on in [true, false] {
            let _ = run(on);
        }
        let mut samples = [Vec::new(), Vec::new()];
        for round in 0..rounds * 2 {
            for j in 0..2 {
                let on = (j + round) % 2 == 1;
                samples[usize::from(on)].push(run(on));
            }
        }
        // round by round (the two samples of a round are taken one after the other)
        let mut ratios: Vec<f64> = samples[0]
            .iter()
            .zip(&samples[1])
            .map(|(a, b)| b / a)
            .collect();
        ratios.sort_by(f64::total_cmp);
        eprintln!(
            "R3 DA ratio one dispatch / composed after a prompt of {len} tokens over {} rounds: \
             p10 {:.3} p50 {:.3} p90 {:.3}",
            ratios.len(),
            percentile(&ratios, 0.1),
            percentile(&ratios, 0.5),
            percentile(&ratios, 0.9)
        );
        for on in [false, true] {
            let v = &mut samples[usize::from(on)];
            v.sort_by(f64::total_cmp);
            eprintln!(
                "R3 DA {}: ms per token after a prompt of {len} tokens: min {:.2} p10 {:.2} p50 \
                 {:.2} p90 {:.2} ({} samples of {steps} steps)",
                name(on),
                percentile(v, 0.0),
                percentile(v, 0.1),
                percentile(v, 0.5),
                percentile(v, 0.9),
                v.len()
            );
        }
    }
}

/// How far the one-dispatch decode attention moves a decode step of the whole decoder (28 layers,
/// `f32`), from the very same state, on the five dumped rewrites of the `LoRA` variant: every
/// token of the greedy transcript is fed to the step twice (the kernel, then the composed code),
/// the cache being rewound in between and the trajectory following the composed code. Prints the
/// relative difference of the logits (`||new - old|| / ||old||`), the largest difference of a
/// logit, the margin of the greedy token (top 1 minus top 2 of the composed code) and the number
/// of steps where the argmax differs; asserts the last is zero.
#[test]
#[ignore = "diagnostic: prints the numerics of the one-dispatch decode attention on the dumped \
            rewrites"]
fn numerics_of_the_decode_attention_on_the_dumped_rewrites() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, "rewrite-run-lora") else {
        return;
    };
    apply_device_request();
    let cfg: Qwen3Config =
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
    let device = device::default_device();
    let lm = CandleChatLm::load_on(&pack, &cfg, &device).unwrap();
    let host =
        |l: &crate::candle::ahead::CandleLogits| crate::candle::sample::host_logits(l).unwrap();
    let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let (mut rel, mut abs, mut margins) = (Vec::new(), Vec::new(), Vec::new());
    let (mut steps, mut flips, mut tight) = (0usize, 0usize, 0usize);
    for case in golden_cases(&golden, "lora") {
        let mut kv = lm.new_kv();
        {
            let _off = scoped_decode_switch(DecodeSwitch::Off);
            lm.forward_tokens(&case.prompt_ids, &mut kv).unwrap();
        }
        for &token in &case.generated {
            let base = kv.offset();
            let new = {
                let _on = scoped_decode_switch(DecodeSwitch::On);
                host(&lm.forward_tokens(&[token], &mut kv).unwrap())
            };
            kv.rewind(base).unwrap();
            let old = {
                let _off = scoped_decode_switch(DecodeSwitch::Off);
                host(&lm.forward_tokens(&[token], &mut kv).unwrap())
            };
            let delta: Vec<f32> = new.iter().zip(&old).map(|(a, b)| a - b).collect();
            rel.push(norm(&delta) / norm(&old));
            let dl = new
                .iter()
                .zip(&old)
                .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            abs.push(f64::from(dl));
            let (mut best, mut second) = (f32::MIN, f32::MIN);
            for &v in &old {
                if v > best {
                    second = best;
                    best = v;
                } else if v > second {
                    second = v;
                }
            }
            let margin = f64::from(best - second);
            margins.push(margin);
            let top = |l: &[f32]| {
                l.iter()
                    .enumerate()
                    .fold(
                        (0usize, f32::MIN),
                        |m, (i, &v)| if v > m.1 { (i, v) } else { m },
                    )
                    .0
            };
            steps += 1;
            flips += usize::from(top(&new) != top(&old));
            tight += usize::from(margin < 2.0 * f64::from(dl));
        }
    }
    let q = |v: &mut Vec<f64>, p: f64| {
        v.sort_by(f64::total_cmp);
        v[((v.len() - 1) as f64 * p).round() as usize]
    };
    eprintln!(
        "NUMERICS rewrite lora {}: {steps} teacher-forced steps | relative logit difference p50 \
         {:.2e} p90 {:.2e} max {:.2e} | max logit difference p50 {:.2e} p90 {:.2e} max {:.2e} | \
         margin of the greedy token min {:.3} p10 {:.3} p50 {:.3} | argmax flips {flips} | steps \
         with margin < 2 x logit difference {tight}",
        device::name(&device),
        q(&mut rel, 0.5),
        q(&mut rel, 0.9),
        q(&mut rel, 1.0),
        q(&mut abs, 0.5),
        q(&mut abs, 0.9),
        q(&mut abs, 1.0),
        q(&mut margins, 0.0),
        q(&mut margins, 0.1),
        q(&mut margins, 0.5),
    );
    assert_eq!(flips, 0, "the argmax moved");
}
