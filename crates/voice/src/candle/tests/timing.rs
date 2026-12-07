//! Timing arms of WS-V2 (gate V2.6 and the performance report): ignored tests, run one at a time
//! in release mode under `with-bench-lock` (they are not part of the correctness suite):
//!
//! ```text
//! with-bench-lock <test binary> --ignored --exact candle::tests::timing::<name> --nocapture
//! ```
//!
//! They time the pieces of one dictation on the real packs: the host mel, the audio tower, the
//! decoder prefill at the sizes of the product, one decoder step (with the host readback of the
//! token, and the host encode time alone), a verification pass, the whole greedy decode and the
//! whole clip. The MLX engine is timed by the same public-API driver in its own tree (see the
//! report); numbers here are candle only.
//!
//! `CHIME_BENCH_ITERS` sets the repetitions (default 30), `CHIME_BENCH_PACKS` a comma list of
//! `0.6b,pro,pro-lora` (default `0.6b,pro`), `CHIME_BENCH_CPU=1` adds the CPU.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::many_single_char_names,
    missing_docs
)]

use std::{
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use chime_candle::{
    device::{Device, Tensor, select, synchronize},
    ops::{
        FusionPolicy, OneRowOps,
        fused_attention::{DecodeSwitch, scoped_decode_switch},
    },
};
use chime_nn::ComputeDevice;

use super::{
    super::{asr::CandleAsrDevice, decoder::Decoder},
    fixtures::{
        Pack, asr_json, clip_pcm, clip_prompt, device_name, fixtures, ids_of, load_device, serial,
        voice_config,
    },
};
use crate::{AsrDevice, model_config::PreviewCancel};

fn iters() -> usize {
    std::env::var("CHIME_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30)
}

fn bench_packs() -> Vec<Pack> {
    let want = std::env::var("CHIME_BENCH_PACKS").unwrap_or_else(|_| "0.6b,pro".into());
    Pack::ALL
        .into_iter()
        .filter(|p| want.split(',').any(|w| w == p.tag()))
        .collect()
}

fn bench_devices() -> Vec<Device> {
    let mut v = Vec::new();
    if let Ok(gpu) = select(ComputeDevice::Gpu) {
        v.push(gpu);
    }
    if std::env::var("CHIME_BENCH_CPU").is_ok_and(|v| v == "1") || v.is_empty() {
        v.push(Device::Cpu);
    }
    v
}

fn stats(mut samples: Vec<f64>) -> (f64, f64, f64, f64) {
    samples.sort_by(f64::total_cmp);
    let q = |p: f64| samples[((samples.len() - 1) as f64 * p).round() as usize];
    (
        samples[0],
        q(0.5),
        q(0.9),
        samples.iter().sum::<f64>() / samples.len() as f64,
    )
}

fn report(what: &str, samples: Vec<f64>) {
    let mut sorted = samples.clone();
    sorted.sort_by(f64::total_cmp);
    // the tenth percentile is the noise-robust estimate of the cost on an idle machine
    let p10 = sorted[((sorted.len() - 1) as f64 * 0.1).round() as usize];
    let (min, p50, p90, mean) = stats(samples);
    eprintln!(
        "BENCH {what:46} min {min:8.3} p10 {p10:8.3} p50 {p50:8.3} p90 {p90:8.3} mean {mean:8.3} \
         ms"
    );
}

/// The ratio of the second variant to the first, round by round (the two samples of a round are
/// taken one after the other, so that a load that changes slowly changes both): the quantiles of
/// the ratios are the robust estimate of the speed-up on a machine that is not quiet.
fn report_ratio(what: &str, first: &[f64], second: &[f64]) {
    let mut ratios: Vec<f64> = first.iter().zip(second).map(|(a, b)| b / a).collect();
    ratios.sort_by(f64::total_cmp);
    let q = |p: f64| ratios[((ratios.len() - 1) as f64 * p).round() as usize];
    let geo = (ratios.iter().map(|r| r.ln()).sum::<f64>() / ratios.len() as f64).exp();
    eprintln!(
        "BENCH {what:46} ratio second/first over {} rounds: p10 {:6.3} p50 {:6.3} p90 {:6.3} \
         geometric mean {geo:6.3}",
        ratios.len(),
        q(0.1),
        q(0.5),
        q(0.9)
    );
}

fn time_ms(device: &Device, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    synchronize(device).unwrap();
    t.elapsed().as_secs_f64() * 1e3
}

/// Decoder step, prefill and verification pass times on the 15 s clip's prompt.
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_decoder() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let n = iters();
    for device in bench_devices() {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let (x, ids) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let (_, prompt_len, _) = x.dims3().unwrap();
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            let mut arena = dec
                .lease(Decoder::arena_positions(prompt_len, 512))
                .unwrap();
            // warm up the kernels of every path
            for _ in 0..3 {
                arena.reset().unwrap();
                let _ = dec.prefill(&x, &mut arena).unwrap();
                let _ = dec.step_token(ids[0], &mut arena).unwrap();
                let _ = dec
                    .verify_batch(ids[0], &ids[1..8], false, &mut arena)
                    .unwrap();
            }

            // prefill of the whole prompt (forward, head, readback)
            let mut samples = Vec::new();
            for _ in 0..n {
                arena.reset().unwrap();
                samples.push(time_ms(&device, || {
                    let _ = dec.prefill(&x, &mut arena).unwrap();
                }));
            }
            report(&format!("{tag}: prefill {prompt_len} rows"), samples);

            // one token: embed, 28 layers, head, argmax, readback
            arena.reset().unwrap();
            let _ = dec.prefill(&x, &mut arena).unwrap();
            let mut steps = Vec::new();
            let mut encode_only = Vec::new();
            for i in 0..n * 4 {
                let t = Instant::now();
                let _ = dec.step_token(ids[i % ids.len()], &mut arena).unwrap();
                steps.push(t.elapsed().as_secs_f64() * 1e3);
            }
            report(&format!("{tag}: step (kv {prompt_len}+)"), steps);
            // the host encode time of a step alone (no readback inside the timed region)
            for i in 0..n * 4 {
                let emb = dec.text_embeds(&[ids[i % ids.len()]]).unwrap();
                let t = Instant::now();
                let h = dec.forward(&emb, &mut arena).unwrap();
                encode_only.push(t.elapsed().as_secs_f64() * 1e3);
                synchronize(&device).unwrap();
                drop(h);
            }
            report(&format!("{tag}: step host encode only"), encode_only);

            // a verification pass with the whole draft accepted and rejected
            let mut verify = Vec::new();
            for _ in 0..n {
                let base = arena.offset();
                let t = Instant::now();
                let _ = dec
                    .verify_batch(ids[0], &ids[1..8], false, &mut arena)
                    .unwrap();
                verify.push(t.elapsed().as_secs_f64() * 1e3);
                arena.truncate(base).unwrap();
            }
            report(&format!("{tag}: verify pass (8 rows)"), verify);

            // the whole greedy decode of the clip
            let mut whole = Vec::new();
            for _ in 0..n {
                let t = Instant::now();
                let out = dec.decode(&x, &[], &[], 256, None).unwrap();
                whole.push(t.elapsed().as_secs_f64() * 1e3);
                assert_eq!(out.ids, ids);
            }
            report(&format!("{tag}: decode {} tokens", ids.len()), whole);
        }
    }
}

/// Prefill time against the number of prompt rows (the kernels change at 48 rows).
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_prefill_sizes() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let n = iters();
    for device in bench_devices() {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let (x, _) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let (_, full, _) = x.dims3().unwrap();
            let mut arena = dec.lease(Decoder::arena_positions(full, 8)).unwrap();
            for rows in [16, 32, 48, 49, 64, 96, 128, 215] {
                let rows = rows.min(full);
                let part = x.narrow(1, 0, rows).unwrap();
                for _ in 0..3 {
                    arena.reset().unwrap();
                    let _ = dec.prefill(&part, &mut arena).unwrap();
                }
                let mut samples = Vec::new();
                for _ in 0..n {
                    arena.reset().unwrap();
                    samples.push(time_ms(&device, || {
                        let _ = dec.prefill(&part, &mut arena).unwrap();
                    }));
                }
                report(
                    &format!(
                        "{} {}: prefill {rows} rows",
                        pack.tag(),
                        device_name(&device)
                    ),
                    samples,
                );
            }
        }
    }
}

/// The stages of one dictation of the 15 s clip: host mel, audio tower, decoder, and the whole
/// `transcribe`.
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_clip_stages() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let n = iters();
    for device in bench_devices() {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let asr = asr_json(fx, pack);
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            for clip in ["zh_short_1s", "zh_long_15s"] {
                let c = &asr["clips"][clip];
                let prefix = ids_of(&c["prefix_ids"]);
                let suffix = ids_of(&c["suffix_ids"]);
                let pcm = clip_pcm(fx, clip);
                let (mut mel_t, mut tower_t, mut dec_t, mut all_t) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for i in 0..n + 3 {
                    let t0 = Instant::now();
                    let t = Instant::now();
                    let (mel, _) = dev.mel_with_max(&pcm).unwrap();
                    let a = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    let feats = dev.encode_audio(&mel).unwrap();
                    synchronize(&device).unwrap();
                    let b = t.elapsed().as_secs_f64() * 1e3;
                    let t = Instant::now();
                    let _ = dev
                        .decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, None)
                        .unwrap();
                    let d = t.elapsed().as_secs_f64() * 1e3;
                    let total = t0.elapsed().as_secs_f64() * 1e3;
                    if i >= 3 {
                        mel_t.push(a);
                        tower_t.push(b);
                        dec_t.push(d);
                        all_t.push(total);
                    }
                }
                report(&format!("{tag} {clip}: host mel + upload"), mel_t);
                report(&format!("{tag} {clip}: audio tower"), tower_t);
                report(&format!("{tag} {clip}: prefill + greedy decode"), dec_t);
                report(&format!("{tag} {clip}: whole clip"), all_t);
            }
        }
    }
}

/// A steady loop of decoder steps (and of prefills, `CHIME_BENCH_LOOP=prefill`, or of whole greedy
/// decodes of the 15 s clip, `CHIME_BENCH_LOOP=decode`: `CHIME_BENCH_LOOPS` of them, the loop that
/// runs a step ahead unless `CHIME_CANDLE_VOICE_PIPELINE=0`) for `gpu-trace` (Metal System Trace):
/// `CHIME_BENCH_PACKS` selects the model (first one), `CHIME_BENCH_LOOPS` the number of steps
/// (default 400).
#[test]
#[ignore = "benchmark: record with gpu-trace"]
fn bench_decode_loop_for_traces() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let loops: usize = std::env::var("CHIME_BENCH_LOOPS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(400);
    let prefill = std::env::var("CHIME_BENCH_LOOP").is_ok_and(|v| v == "prefill");
    let whole = std::env::var("CHIME_BENCH_LOOP").is_ok_and(|v| v == "decode");
    let Some(device) = bench_devices().into_iter().next() else {
        return;
    };
    let pack = bench_packs()[0];
    let dev = load_device(fx, pack, &device);
    let dec = dev.decoder();
    let (x, ids) = clip_prompt(fx, pack, "zh_long_15s", &dev);
    let (_, prompt_len, _) = x.dims3().unwrap();
    let mut arena = dec
        .lease(Decoder::arena_positions(prompt_len, 512))
        .unwrap();
    for _ in 0..3 {
        arena.reset().unwrap();
        let _ = dec.prefill(&x, &mut arena).unwrap();
        let _ = dec.step_token(ids[0], &mut arena).unwrap();
    }
    synchronize(&device).unwrap();
    eprintln!("TRACE-WINDOW-START {} {}", pack.tag(), device_name(&device));
    let t0 = Instant::now();
    if whole {
        drop(arena);
        for _ in 0..loops {
            let out = dec.decode(&x, &[], &[], 256, None).unwrap();
            assert_eq!(out.ids, ids);
        }
    } else if prefill {
        for _ in 0..loops {
            arena.reset().unwrap();
            let _ = dec.prefill(&x, &mut arena).unwrap();
        }
    } else {
        arena.reset().unwrap();
        let _ = dec.prefill(&x, &mut arena).unwrap();
        for i in 0..loops {
            if arena.offset() + 2 >= prompt_len + 400 {
                arena.reset().unwrap();
                let _ = dec.prefill(&x, &mut arena).unwrap();
            }
            let _ = dec.step_token(ids[i % ids.len()], &mut arena).unwrap();
        }
    }
    synchronize(&device).unwrap();
    eprintln!(
        "TRACE-WINDOW-END {}: {:.3} ms per call over {loops}",
        pack.tag(),
        t0.elapsed().as_secs_f64() * 1e3 / loops as f64
    );
}

/// How fast a decode runs when the token never leaves the device (the ideal of a pipelined loop):
/// `n` steps encoded back to back from device-resident ids with one readback at the end, against
/// the same steps with a readback per token.
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_device_resident_steps() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let n = iters().max(8) * 4;
    for device in bench_devices() {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let (x, ids) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let (_, prompt_len, _) = x.dims3().unwrap();
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            let mut arena = dec
                .lease(Decoder::arena_positions(prompt_len, 512))
                .unwrap();
            let run = |arena: &mut chime_candle::kv::KvArena, resident: bool| -> f64 {
                arena.reset().unwrap();
                let first = dec.prefill(&x, arena).unwrap();
                synchronize(&device).unwrap();
                let t = Instant::now();
                if resident {
                    let mut tok =
                        Tensor::from_vec(vec![u32::try_from(first).unwrap()], 1, &device).unwrap();
                    for _ in 0..n {
                        let emb = dec.embed_device_ids(&tok).unwrap();
                        let h = dec.forward(&emb, arena).unwrap();
                        tok = dec.argmax_last_device(&h).unwrap();
                    }
                    let _ = tok.to_vec1::<u32>().unwrap();
                } else {
                    let mut tok = first;
                    for _ in 0..n {
                        tok = dec.step_token(tok, arena).unwrap();
                    }
                }
                t.elapsed().as_secs_f64() * 1e3 / n as f64
            };
            for _ in 0..2 {
                let _ = run(&mut arena, true);
                let _ = run(&mut arena, false);
            }
            let mut resident = Vec::new();
            let mut synced = Vec::new();
            for _ in 0..8 {
                resident.push(run(&mut arena, true));
                synced.push(run(&mut arena, false));
            }
            report(
                &format!("{tag}: step, ids device-resident, one readback"),
                resident,
            );
            report(&format!("{tag}: step, a readback per token (now)"), synced);
            let _ = &ids;
        }
    }
}

/// How many encoders (one per kernel launch, a copy included) the Metal queue of `device` has
/// handed out so far; zero on the CPU.
#[cfg(target_vendor = "apple")]
fn encoders(device: &Device) -> u64 {
    match device {
        Device::Metal(d) => d.encoders_acquired(),
        _ => 0,
    }
}

/// Non-Apple builds have no GPU queue to count.
#[cfg(not(target_vendor = "apple"))]
fn encoders(_device: &Device) -> u64 {
    0
}

/// The dispatches of one decode step, per layer and for the rest of the step (the embedding, the
/// final norm and head, the argmax): the difference of the encoder counter of the queue around
/// every part of `step_token`.
#[test]
#[ignore = "diagnostic: prints the dispatch counts of one decode step (Metal)"]
fn count_step_dispatches() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for device in bench_devices().into_iter().filter(Device::is_metal) {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let (x, ids) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let (_, prompt_len, _) = x.dims3().unwrap();
            let mut arena = dec
                .lease(Decoder::arena_positions(prompt_len, 512))
                .unwrap();
            let _ = dec.prefill(&x, &mut arena).unwrap();
            // the attention of the step in one dispatch (forced), in the two of the earlier
            // versions (off), and what the pack does by default (the one dispatch for the 0.6B
            // decoder on a GPU with the accelerators, the two for the Pro decoder)
            for (switch, &t) in [DecodeSwitch::On, DecodeSwitch::Off, DecodeSwitch::Auto]
                .into_iter()
                .zip(ids.iter().skip(3))
            {
                let _scoped = scoped_decode_switch(switch);
                // a few steps first: the kernels of the step exist from here on
                for &t in ids.iter().take(3) {
                    let _ = dec.step_token(t, &mut arena).unwrap();
                }
                let e0 = encoders(&device);
                let emb = dec.text_embeds(&[t]).unwrap();
                let e1 = encoders(&device);
                let h = dec.forward(&emb, &mut arena).unwrap();
                let e2 = encoders(&device);
                let _ = dec.argmax_last(&h).unwrap();
                let e3 = encoders(&device);
                let layers = dec.layer_count();
                eprintln!(
                    "DISPATCHES {} {} (decode attention switch {switch:?}): embedding {}, \
                     {layers} layers {} ({:.2} per layer), head + argmax {}, whole step {}",
                    pack.tag(),
                    device_name(&device),
                    e1 - e0,
                    e2 - e1,
                    (e2 - e1) as f64 / layers as f64,
                    e3 - e2,
                    e3 - e0
                );
            }
        }
    }
}

/// The decode loops of the product against the loops that it replaces, interleaved in one process
/// (the order of the variants rotates every round) on the 15 s clip of the real packs:
///
/// * `before`: the composed layers (twelve dispatches per layer), every token read back before the
///   next step is encoded (the integrated tree at `candle/int3`);
/// * `fused rows`: the products of one row fused (six dispatches per layer), the same sequential
///   loop;
/// * `composed, ahead`: the composed layers, the loop that encodes a step before it has read the
///   token;
/// * `now`: both (the product);
/// * `now, gate_up + head` and `now, no residual`: the loop that runs ahead with only some of the
///   products of one row fused (`CHIME_CANDLE_ONE_ROW` names them: the ones that leave a near tie
///   of the product replay where it was).
///
/// A decode of `n` tokens is timed in full and as `max_tokens = 1` (the prefill and the first token
/// only); the time per token is `(full - first) / (n - 1)`, and the whole decode is reported too.
/// `CHIME_BENCH_ROUNDS` sets the rounds (default 8), `CHIME_BENCH_ITERS` the decodes per round and
/// variant (default 3, then the best of them is the sample of the round).
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_o7b_loops() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let rounds: usize = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let reps = std::env::var("CHIME_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    for device in bench_devices().into_iter().filter(Device::is_metal) {
        for pack in bench_packs() {
            let dir = fx.pack_dir(pack);
            let cfg = voice_config(&dir);
            // the layers of `old` stay composed; those of `new` get the products of one row of the
            // variant before every call
            let (old, _) =
                CandleAsrDevice::load_on_with(&dir, &cfg, &device, FusionPolicy::default())
                    .unwrap();
            let (new, _) =
                CandleAsrDevice::load_on_with(&dir, &cfg, &device, FusionPolicy::default())
                    .unwrap();
            let (x, golden) = clip_prompt(fx, pack, "zh_long_15s", &new);
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            let some = |norm_linear, residual| OneRowOps {
                norm_linear,
                residual,
                ..OneRowOps::ALL
            };
            // (name, 0 = the composed layers, 1 = the layers that get the products of one row of
            // the variant, run a step ahead, products of one row)
            let variants: [(&str, usize, bool, OneRowOps); 6] = [
                ("before (composed, sequential)", 0, false, OneRowOps::ALL),
                ("fused rows, sequential", 1, false, OneRowOps::ALL),
                ("composed, ahead", 0, true, OneRowOps::ALL),
                ("now (fused rows, ahead)", 1, true, OneRowOps::ALL),
                ("now, gate_up + head only", 1, true, some(false, false)),
                ("now, no residual fused", 1, true, some(true, false)),
            ];
            let mut devs = [old, new];
            let n = golden.len();
            // warm up every variant (kernels, arena, the first call of a path)
            for (_, dev, ahead, ops) in &variants {
                for _ in 0..3 {
                    let _ = time_decode(&mut devs[*dev], *ops, *ahead, &x, reps, 256);
                }
            }
            let mut per_token = vec![Vec::new(); variants.len()];
            let mut whole = vec![Vec::new(); variants.len()];
            let mut first = vec![Vec::new(); variants.len()];
            for round in 0..rounds {
                for j in 0..variants.len() {
                    let i = (j + round) % variants.len();
                    let (_, dev, ahead, ops) = &variants[i];
                    let (one, _) = time_decode(&mut devs[*dev], *ops, *ahead, &x, reps, 1);
                    let (full, got) = time_decode(&mut devs[*dev], *ops, *ahead, &x, reps, 256);
                    // a near tie may move with the products that are fused: only the count is
                    // asserted
                    assert!(
                        got.abs_diff(n) <= 3,
                        "{tag}: variant {i} decoded {got} tokens, golden {n}"
                    );
                    first[i].push(one);
                    whole[i].push(full);
                    per_token[i].push((full - one) / (got.max(2) - 1) as f64);
                }
            }
            for (i, (name, ..)) in variants.iter().enumerate() {
                report(
                    &format!("{tag}: {name}: ms per token ({n} tokens)"),
                    per_token[i].clone(),
                );
                report(&format!("{tag}: {name}: whole decode"), whole[i].clone());
                report(
                    &format!("{tag}: {name}: prefill + first token"),
                    first[i].clone(),
                );
            }
        }
    }
}

/// One decode of the clip `x` with the products of one row `ops` fused in the layers of `dev` (and
/// in its head), the loop that runs ahead or the sequential one: the best of `reps` wall times in
/// ms and the number of tokens decoded.
fn time_decode(
    dev: &mut CandleAsrDevice,
    ops: OneRowOps,
    ahead: bool,
    x: &Tensor,
    reps: usize,
    tokens: usize,
) -> (f64, usize) {
    dev.decoder_mut()
        .set_fusion(FusionPolicy::default().with_one_row_ops(ops));
    dev.decoder().set_pipelined(ahead);
    let mut best = f64::MAX;
    let mut got = 0;
    for _ in 0..reps {
        let t = Instant::now();
        let out = dev.decoder().decode(x, &[], &[], tokens, None).unwrap();
        best = best.min(t.elapsed().as_secs_f64() * 1e3);
        got = out.ids.len();
    }
    (best, got)
}

/// What each product of one row buys on its own, per model: the loop of the product (a step runs
/// ahead of the host) with the products of one row fused one by one, interleaved in one process
/// (the order of the variants rotates every round) on the 15 s clip of the real packs, the data of
/// the choice of `one_row.rs`: `none` (the composed layers), `all`, each of the five alone (the
/// four products and the attention of the step in one dispatch), `all` without each of the five,
/// and the table's sets. A decode of `n` tokens is timed in full and as `max_tokens = 1`,
/// the time per token is `(full - first) / (n - 1)` as in `bench_o7b_loops`. The summary lines
/// (`ONEROW`) give the median and the tenth percentile per token and the ratio to `none` and to
/// `all`, and the median of the per-round ratios (`paired`: the variants of a round run back to
/// back, so what the machine does between two rounds cancels in it). `CHIME_BENCH_ROUNDS` (default
/// 12), `CHIME_BENCH_ITERS` (decodes per sample, default 3), `CHIME_BENCH_VARIANTS` (a
/// comma-separated list of the names above, exactly as the summary prints them: only those and the
/// two references `none` and `all` run, which spends the time of a session on more rounds of the
/// few variants of one question).
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_one_row_products() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let rounds: usize = std::env::var("CHIME_BENCH_ROUNDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(12);
    let reps = std::env::var("CHIME_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(3);
    for device in bench_devices().into_iter().filter(Device::is_metal) {
        for pack in bench_packs() {
            let dir = fx.pack_dir(pack);
            let cfg = voice_config(&dir);
            let (mut dev, _) =
                CandleAsrDevice::load_on_with(&dir, &cfg, &device, FusionPolicy::default())
                    .unwrap();
            let (x, golden) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            let alone = |f: fn(&mut OneRowOps)| {
                let mut ops = OneRowOps::NONE;
                f(&mut ops);
                ops
            };
            let without = |f: fn(&mut OneRowOps)| {
                let mut ops = OneRowOps::ALL;
                f(&mut ops);
                ops
            };
            // the table of `one_row.rs` for the 0.6B decoder (the three products and the attention
            // of the step), and the table without each of its four members, the calls of the rule
            // ("what taking it out of the set costs")
            let table =
                |norm_linear: bool, gate_up: bool, residual: bool, attention: bool| OneRowOps {
                    norm_linear,
                    gate_up,
                    residual,
                    head: false,
                    attention,
                    ..OneRowOps::ALL
                };
            // the sets that keep the replay of the Pro pack with its acoustic adapter where the
            // composed code has it (`one_row.rs`): subsets of the three products that do not move
            // its near tie
            let safe = |gate_up: bool, head: bool, attention: bool| OneRowOps {
                gate_up,
                head,
                attention,
                ..OneRowOps::NONE
            };
            let every: [(&str, OneRowOps); 20] = [
                ("none", OneRowOps::NONE),
                ("all", OneRowOps::ALL),
                ("norm_linear alone", alone(|o| o.norm_linear = true)),
                ("gate_up alone", alone(|o| o.gate_up = true)),
                ("residual alone", alone(|o| o.residual = true)),
                ("head alone", alone(|o| o.head = true)),
                ("attention alone", alone(|o| o.attention = true)),
                ("all but norm_linear", without(|o| o.norm_linear = false)),
                ("all but gate_up", without(|o| o.gate_up = false)),
                ("all but residual", without(|o| o.residual = false)),
                ("all but head", without(|o| o.head = false)),
                ("all but attention", without(|o| o.attention = false)),
                ("table products (nl+gu+res)", table(true, true, true, false)),
                ("table (nl+gu+res+attention)", table(true, true, true, true)),
                ("table but norm_linear", table(false, true, true, true)),
                ("table but gate_up", table(true, false, true, true)),
                ("table but residual", table(true, true, false, true)),
                ("gate_up + attention", safe(true, false, true)),
                ("gate_up + head", safe(true, true, false)),
                ("gate_up + head + attention", safe(true, true, true)),
            ];
            // the variants a session asks for (all of them by default); `none` and `all` are the
            // references of the columns and always run
            let asked: Option<Vec<String>> = std::env::var("CHIME_BENCH_VARIANTS")
                .ok()
                .map(|v| v.split(',').map(|name| name.trim().to_owned()).collect());
            if let Some(asked) = &asked {
                for name in asked {
                    assert!(
                        every.iter().any(|(known, _)| known == name),
                        "CHIME_BENCH_VARIANTS names {name:?}, which is not a variant"
                    );
                }
            }
            let variants: Vec<(&str, OneRowOps)> = every
                .iter()
                .filter(|(name, _)| {
                    matches!(*name, "none" | "all")
                        || asked
                            .as_ref()
                            .is_none_or(|asked| asked.iter().any(|a| a == name))
                })
                .copied()
                .collect();
            let n = golden.len();
            for (_, ops) in &variants {
                for _ in 0..3 {
                    let _ = time_decode(&mut dev, *ops, true, &x, reps, 256);
                }
            }
            let mut per_token = vec![Vec::new(); variants.len()];
            for round in 0..rounds {
                for j in 0..variants.len() {
                    let i = (j + round) % variants.len();
                    let (_, ops) = &variants[i];
                    let (one, _) = time_decode(&mut dev, *ops, true, &x, reps, 1);
                    let (full, got) = time_decode(&mut dev, *ops, true, &x, reps, 256);
                    assert!(
                        got.abs_diff(n) <= 3,
                        "{tag}: variant {i} decoded {got} tokens, golden {n}"
                    );
                    per_token[i].push((full - one) / (got.max(2) - 1) as f64);
                }
            }
            let quantile = |v: &[f64], q: f64| {
                let mut s = v.to_vec();
                s.sort_by(f64::total_cmp);
                s[((s.len() - 1) as f64 * q).round() as usize]
            };
            let at = |name: &str| {
                variants
                    .iter()
                    .position(|(known, _)| *known == name)
                    .unwrap()
            };
            let (none_at, all_at) = (at("none"), at("all"));
            let (none50, all50) = (
                quantile(&per_token[none_at], 0.5),
                quantile(&per_token[all_at], 0.5),
            );
            let (none10, all10) = (
                quantile(&per_token[none_at], 0.1),
                quantile(&per_token[all_at], 0.1),
            );
            // the median of the ratios of the samples of ONE round (the variants of a round run
            // back to back, so what the machine does between rounds cancels): `paired`
            let paired = |i: usize, reference: usize| {
                let ratios: Vec<f64> = per_token[i]
                    .iter()
                    .zip(&per_token[reference])
                    .map(|(a, b)| a / b)
                    .collect();
                (quantile(&ratios, 0.5) - 1.0) * 100.0
            };
            for (i, (name, _)) in variants.iter().enumerate() {
                let (p50, p10) = (quantile(&per_token[i], 0.5), quantile(&per_token[i], 0.1));
                eprintln!(
                    "ONEROW {tag} {name:22} p50 {p50:7.3} p10 {p10:7.3} ms/token  p50 vs none \
                     {:+6.1} % vs all {:+6.1} %   p10 vs none {:+6.1} % vs all {:+6.1} %   paired \
                     vs none {:+6.1} % vs all {:+6.1} %",
                    (p50 / none50 - 1.0) * 100.0,
                    (p50 / all50 - 1.0) * 100.0,
                    (p10 / none10 - 1.0) * 100.0,
                    (p10 / all10 - 1.0) * 100.0,
                    paired(i, none_at),
                    paired(i, all_at),
                );
            }
        }
    }
}

/// How long a decode takes to return after its preview is cancelled: the flag is raised a few
/// tokens into a long decode of the 15 s clip (10 ms after the prefill and the first token, which
/// a flag cannot interrupt; `CHIME_BENCH_CANCEL_MS` sets the delay from the start of the decode
/// instead) and the time to the return of `decode` is measured, for the sequential loop and for
/// the loop that runs a step ahead, alternately.
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_o7b_cancel_latency() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let n = iters().max(10);
    for device in bench_devices().into_iter().filter(Device::is_metal) {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let (x, _) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            // the delay of the flag: the prefill and the first token (best of three), then 10 ms
            let delay = std::env::var("CHIME_BENCH_CANCEL_MS")
                .ok()
                .and_then(|v| v.parse::<f64>().ok())
                .unwrap_or_else(|| {
                    let first = (0..3)
                        .map(|_| {
                            let t = Instant::now();
                            let _ = dev.decoder().decode(&x, &[], &[], 1, None).unwrap();
                            t.elapsed().as_secs_f64() * 1e3
                        })
                        .fold(f64::MAX, f64::min);
                    first + 10.0
                });
            let mut samples = [Vec::new(), Vec::new()];
            for round in 0..n * 2 {
                let ahead = round % 2 == 1;
                dev.decoder().set_pipelined(ahead);
                let generation = AtomicU64::new(1);
                let cancel = PreviewCancel::new(&generation, 1);
                let raised = std::sync::Mutex::new(None);
                let returned = std::thread::scope(|scope| {
                    scope.spawn(|| {
                        std::thread::sleep(Duration::from_secs_f64(delay / 1e3));
                        *raised.lock().unwrap() = Some(Instant::now());
                        generation.store(2, Ordering::Release);
                    });
                    // the first decode cannot end before the flag (the 15 s clip has 42 tokens, and
                    // a pipelined token takes more than 1 ms)
                    let out = dev
                        .decoder()
                        .decode(&x, &[], &[], 256, Some(cancel))
                        .unwrap();
                    (out.cancelled, Instant::now())
                });
                let (cancelled, at) = returned;
                if cancelled {
                    let raised = raised.lock().unwrap().unwrap();
                    samples[usize::from(ahead)].push(at.duration_since(raised).as_secs_f64() * 1e3);
                }
            }
            dev.decoder().set_pipelined(true);
            for (ahead, s) in samples.into_iter().enumerate() {
                if !s.is_empty() {
                    report(
                        &format!("{tag}: flag raised to return, lookahead {}", ahead == 1),
                        s,
                    );
                }
            }
        }
    }
}

/// The attention of the decode step in one dispatch against the two dispatches that it replaces
/// (`CHIME_CANDLE_FUSED_DECODE_ATTN=0`), interleaved in one process on the real packs, the order of
/// the two alternating every round:
///
/// * the whole greedy decode of the 15 s clip through the loop of the product (the loop that runs a
///   step ahead): milliseconds per token, `(full - first) / (n - 1)` as in `bench_o7b_loops`;
/// * `n` steps of the decode loop at cache lengths of the product and beyond (the prompt of that
///   clip, tiled to `CHIME_BENCH_KV` rows: a 22 s window is about 400, a long dictation 1,000): the
///   ids stay on the device, one readback at the end, milliseconds per step.
///
/// `CHIME_BENCH_ROUNDS` sets the rounds (default 10), `CHIME_BENCH_ITERS` the decodes per round and
/// variant of the first part (default 3, the best is the sample), `CHIME_BENCH_KV` the cache
/// lengths (default `400,700,900,1500`, the last above the 1,024 keys from which the kernel is not
/// used; `0` skips the second part), `CHIME_BENCH_STEPS` the steps per
/// sample.
#[test]
#[ignore = "benchmark: run under with-bench-lock in release mode"]
fn bench_o7c_attention() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let env_usize = |name: &str, default: usize| {
        std::env::var(name)
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(default)
    };
    let rounds = env_usize("CHIME_BENCH_ROUNDS", 10);
    let reps = env_usize("CHIME_BENCH_ITERS", 3);
    let steps = env_usize("CHIME_BENCH_STEPS", 48);
    let lengths: Vec<usize> = std::env::var("CHIME_BENCH_KV")
        .unwrap_or_else(|_| "400,700,900,1500".into())
        .split(',')
        .filter_map(|v| v.trim().parse().ok())
        .filter(|&n| n > 0)
        .collect();
    let switch = |on: bool| {
        if on {
            DecodeSwitch::On
        } else {
            DecodeSwitch::Off
        }
    };
    for device in bench_devices().into_iter().filter(Device::is_metal) {
        for pack in bench_packs() {
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let (x, golden) = clip_prompt(fx, pack, "zh_long_15s", &dev);
            let tag = format!("{} {}", pack.tag(), device_name(&device));
            let name = |on: bool| if on { "one dispatch" } else { "two dispatches" };
            let n = golden.len();
            let time = |on: bool, tokens: usize| {
                let _scoped = scoped_decode_switch(switch(on));
                let mut best = f64::MAX;
                let mut got = 0;
                for _ in 0..reps {
                    let t = Instant::now();
                    let out = dec.decode(&x, &[], &[], tokens, None).unwrap();
                    best = best.min(t.elapsed().as_secs_f64() * 1e3);
                    got = out.ids.len();
                }
                (best, got)
            };
            for on in [true, false] {
                for _ in 0..3 {
                    let _ = time(on, 256);
                }
            }
            let mut per_token = [Vec::new(), Vec::new()];
            let mut whole = [Vec::new(), Vec::new()];
            let mut ids_agree = true;
            for round in 0..rounds {
                for j in 0..2 {
                    let on = (j + round) % 2 == 1;
                    let (one, _) = time(on, 1);
                    let (full, got) = time(on, 256);
                    ids_agree &= got == n;
                    per_token[usize::from(on)].push((full - one) / (got.max(2) - 1) as f64);
                    whole[usize::from(on)].push(full);
                }
            }
            for on in [false, true] {
                let i = usize::from(on);
                report(
                    &format!("{tag}: {}: ms per token ({n} tokens)", name(on)),
                    per_token[i].clone(),
                );
                report(
                    &format!("{tag}: {}: whole decode", name(on)),
                    whole[i].clone(),
                );
            }
            report_ratio(
                &format!("{tag}: one dispatch / two: per token"),
                &per_token[0],
                &per_token[1],
            );
            report_ratio(
                &format!("{tag}: one dispatch / two: whole decode"),
                &whole[0],
                &whole[1],
            );
            eprintln!("BENCH {tag}: every decode of the clip had {n} tokens: {ids_agree}");

            // the steps at longer caches
            let (_, prompt_len, _) = x.dims3().unwrap();
            for &len in &lengths {
                let copies = len.div_ceil(prompt_len);
                let refs: Vec<&Tensor> = (0..copies).map(|_| &x).collect();
                let tiled = Tensor::cat(&refs, 1)
                    .and_then(|t| t.narrow(1, 0, len))
                    .unwrap();
                let mut arena = dec.lease(Decoder::arena_positions(len, steps + 8)).unwrap();
                let mut run = |on: bool| -> f64 {
                    let _scoped = scoped_decode_switch(switch(on));
                    arena.reset().unwrap();
                    let first = dec.prefill(&tiled, &mut arena).unwrap();
                    synchronize(&device).unwrap();
                    let t = Instant::now();
                    let mut tok =
                        Tensor::from_vec(vec![u32::try_from(first).unwrap()], 1, &device).unwrap();
                    for _ in 0..steps {
                        let emb = dec.embed_device_ids(&tok).unwrap();
                        let h = dec.forward(&emb, &mut arena).unwrap();
                        tok = dec.argmax_last_device(&h).unwrap();
                    }
                    let _ = tok.to_vec1::<u32>().unwrap();
                    t.elapsed().as_secs_f64() * 1e3 / steps as f64
                };
                for on in [true, false] {
                    for _ in 0..2 {
                        let _ = run(on);
                    }
                }
                let mut samples = [Vec::new(), Vec::new()];
                for round in 0..rounds * 2 {
                    for j in 0..2 {
                        let on = (j + round) % 2 == 1;
                        samples[usize::from(on)].push(run(on));
                    }
                }
                for on in [false, true] {
                    report(
                        &format!(
                            "{tag}: {}: ms per step, cache {len}..{}",
                            name(on),
                            len + steps
                        ),
                        samples[usize::from(on)].clone(),
                    );
                }
                report_ratio(
                    &format!("{tag}: one dispatch / two: cache {len}"),
                    &samples[0],
                    &samples[1],
                );
            }
        }
    }
}
