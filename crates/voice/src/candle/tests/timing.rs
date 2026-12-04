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

use std::time::Instant;

use chime_candle::device::{Device, Tensor, select, synchronize};
use chime_nn::ComputeDevice;

use super::{
    super::{asr::CandleAsrDevice, decoder::Decoder},
    fixtures::{
        Pack, asr_json, asr_tensors, clip_pcm, device_name, fixtures, ids_of, load_device, serial,
    },
};
use crate::AsrDevice;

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
    let (min, p50, p90, mean) = stats(samples);
    eprintln!("BENCH {what:46} min {min:8.3} p50 {p50:8.3} p90 {p90:8.3} mean {mean:8.3} ms");
}

fn time_ms(device: &Device, mut f: impl FnMut()) -> f64 {
    let t = Instant::now();
    f();
    synchronize(device).unwrap();
    t.elapsed().as_secs_f64() * 1e3
}

/// The prompt embeddings of a clip from the golden features, and its golden ids.
fn clip_prompt(
    fx: &super::fixtures::Fixtures,
    pack: Pack,
    clip: &str,
    dev: &CandleAsrDevice,
) -> (Tensor, Vec<i32>) {
    let asr = asr_json(fx, pack);
    let c = &asr["clips"][clip];
    let tensors = asr_tensors(fx, pack);
    let feats = tensors[&format!("{clip}.audio.proj_out")]
        .to_device(dev.device())
        .unwrap()
        .to_dtype(dev.decoder().dtype())
        .unwrap();
    let x = dev
        .decoder()
        .prompt_embeds(
            &ids_of(&c["prefix_ids"]),
            &feats,
            &ids_of(&c["suffix_ids"]),
            &[],
        )
        .unwrap();
    (x, ids_of(&c["out_ids"]))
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

/// A steady loop of decoder steps (and of prefills, `CHIME_BENCH_LOOP=prefill`) for `gpu-trace`
/// (Metal System Trace): `CHIME_BENCH_PACKS` selects the model (first one), `CHIME_BENCH_LOOPS` the
/// number of steps (default 400).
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
    if prefill {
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
