//! Tests of the greedy loop that reads its token one step late (`Decoder::greedy_tail`, WS-O7B):
//! the output of the loop that encodes a step before it has read the token that the step consumes
//! is the output of the sequential loop of the reference engine, bit for bit, whatever ends the
//! decode (an end of sequence, the budget, a repetition loop, a cancellation), and the step that
//! the lookahead commits beyond the end of a sequence is never read.
//!
//! * the tiny models (a 2-layer Qwen3 decoder with the packed 4-bit weights, 64-wide heads and
//!   `f16` activations of the shipped formats, so that every fused kernel of the decode step runs)
//!   check every ending of a decode on a GPU in a few milliseconds each;
//! * the real packs check the 13 clips of the dumps on a GPU (they skip without the fixtures);
//! * both run on a KV arena whose unwritten positions hold NaN: a kernel that reads a position that
//!   no step has written, or a stale one of the step that was discarded, would show.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::many_single_char_names,
    missing_docs
)]

use std::{
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
    time::{Duration, Instant},
};

// (only the tests that count the dispatches of a GPU use it)
#[cfg(target_vendor = "apple")]
use chime_candle::ops::FusionPolicy;
use chime_candle::{
    device::{DType, Device, Tensor, select},
    loader::RawTensors,
    ops::{
        OneRowOps,
        fused_attention::{self, DecodeSwitch, scoped_decode_switch},
    },
    quant::AffineQTensor,
};
use chime_nn::ComputeDevice;
use serde_json::json;

use super::{
    super::{
        asr::CandleAsrDevice,
        audio_lora::OverlayMap,
        decoder::{Decoded, Decoder},
        one_row, poll_hook,
    },
    fixtures::{
        Pack, asr_json, clip_prompt, device_name, fixtures, load_device, serial, skip,
        speech_clips, voice_config,
    },
};
use crate::{VoiceModelConfig, model_config::PreviewCancel};

const VOCAB: usize = 1024;
const HIDDEN: usize = 256;
const INTER: usize = 512;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 64;
/// An id outside the vocabulary: no token ends the generation.
const NO_EOS: i32 = 9999;

/// splitmix64.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in `[-1, 1)`.
    fn uniform(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

fn config(eos: &[i32]) -> VoiceModelConfig {
    serde_json::from_value(json!({
        "format": "tiny",
        "quantization": {"mode": "affine", "group_size": 64, "audio_bits": 8, "embed_bits": 8,
                          "decoder_bits": 4},
        "eos_token_ids": eos,
        "audio": {"num_mel_bins": 128, "d_model": 32, "downsample_hidden_size": 8,
                  "encoder_attention_heads": 2, "encoder_ffn_dim": 32, "encoder_layers": 1,
                  "max_source_positions": 64, "n_window": 50, "n_window_infer": 800,
                  "output_dim": HIDDEN},
        "text": {"vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": INTER,
                 "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
                 "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
                 "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0}
    }))
    .unwrap()
}

/// A packed weight `[rows, cols]` of the given bit width (group 64) from random values, as the
/// three tensors of the pack on `device`.
fn packed(
    raw: &mut RawTensors,
    name: &str,
    rows: usize,
    cols: usize,
    bits: usize,
    scale: f32,
    rng: &mut Rng,
    device: &Device,
) {
    let values: Vec<f32> = (0..rows * cols).map(|_| rng.uniform() * scale).collect();
    let w = Tensor::from_vec(values, (rows, cols), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let q = AffineQTensor::quantize(&w, bits, 64).unwrap();
    for (suffix, t) in [
        ("weight", q.weight()),
        ("scales", q.scales()),
        ("biases", q.biases()),
    ] {
        raw.insert(format!("{name}.{suffix}"), t.to_device(device).unwrap());
    }
}

fn vector(raw: &mut RawTensors, name: &str, n: usize, device: &Device) {
    let v: Vec<f32> = (0..n).map(|i| 1.0 + 0.05 * (i % 5) as f32).collect();
    raw.insert(
        name.to_string(),
        Tensor::from_vec(v, n, device)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap(),
    );
}

/// The packed weights of a tiny model drawn by a seeded generator.
fn raw_tensors(seed: u64, device: &Device) -> RawTensors {
    let mut rng = Rng(seed);
    let mut raw = RawTensors::new();
    packed(
        &mut raw,
        "model.embed_tokens",
        VOCAB,
        HIDDEN,
        8,
        0.5,
        &mut rng,
        device,
    );
    let (q_dim, kv_dim) = (HEADS * HEAD_DIM, KV_HEADS * HEAD_DIM);
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        for (name, rows, cols, scale) in [
            ("self_attn.q_proj", q_dim, HIDDEN, 0.15),
            ("self_attn.k_proj", kv_dim, HIDDEN, 0.15),
            ("self_attn.v_proj", kv_dim, HIDDEN, 0.15),
            ("self_attn.o_proj", HIDDEN, q_dim, 0.4),
            ("mlp.gate_proj", INTER, HIDDEN, 0.15),
            ("mlp.up_proj", INTER, HIDDEN, 0.15),
            ("mlp.down_proj", HIDDEN, INTER, 0.4),
        ] {
            packed(
                &mut raw,
                &format!("{p}.{name}"),
                rows,
                cols,
                4,
                scale,
                &mut rng,
                device,
            );
        }
        for (name, width) in [
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
        ] {
            vector(&mut raw, &format!("{p}.{name}.weight"), width, device);
        }
    }
    vector(&mut raw, "model.norm.weight", HIDDEN, device);
    raw
}

fn gpu() -> Option<Device> {
    select(ComputeDevice::Gpu).ok().filter(Device::is_metal)
}

fn decoder(seed: u64, eos: &[i32], device: &Device) -> Decoder {
    let mut raw = raw_tensors(seed, device);
    Decoder::load(&mut raw, &mut OverlayMap::new(), &config(eos), device).unwrap()
}

/// A prompt of `len` random embeddings `[1, len, hidden]` in the decoder's dtype.
fn prompt(seed: u64, len: usize, dec: &Decoder, device: &Device) -> Tensor {
    let mut rng = Rng(seed ^ 0xABCD);
    let values: Vec<f32> = (0..len * HIDDEN).map(|_| rng.uniform()).collect();
    Tensor::from_vec(values, (1, len, HIDDEN), device)
        .unwrap()
        .to_dtype(dec.dtype())
        .unwrap()
}

/// What the three loops answer for one request: the sequential reference, the loop that reads
/// every token before it encodes the next step, and the loop that runs a step ahead.
fn three(
    dec: &Decoder,
    x: &Tensor,
    forced: &[i32],
    draft: &[i32],
    max_tokens: usize,
) -> [Decoded; 3] {
    let reference = dec
        .decode_synchronous(x, forced, draft, max_tokens, None)
        .unwrap();
    dec.set_pipelined(false);
    let plain = dec.decode(x, forced, draft, max_tokens, None).unwrap();
    dec.set_pipelined(true);
    let ahead = dec.decode(x, forced, draft, max_tokens, None).unwrap();
    [reference, plain, ahead]
}

fn same(what: &str, got: &[Decoded; 3]) {
    let want = &got[0];
    for (name, d) in [("no lookahead", &got[1]), ("lookahead", &got[2])] {
        assert_eq!(d.ids, want.ids, "{what}: {name}");
        assert_eq!(d.hit_loop, want.hit_loop, "{what}: {name} hit_loop");
        assert_eq!(d.cancelled, want.cancelled, "{what}: {name} cancelled");
    }
}

/// Seeds whose greedy decode of `prompt(seed, 6)` fills 48 tokens without a repetition loop.
fn healthy_seeds(device: &Device) -> Vec<u64> {
    let seeds: Vec<u64> = (100..400)
        .filter(|&seed| {
            let dec = decoder(seed, &[NO_EOS], device);
            let x = prompt(seed, 6, &dec, device);
            let out = dec.decode_synchronous(&x, &[], &[], 48, None).unwrap();
            !out.hit_loop && out.ids.len() == 48
        })
        .take(6)
        .collect();
    assert!(
        seeds.len() >= 3,
        "no tiny model decodes a varied output: {seeds:?}"
    );
    seeds
}

#[test]
fn the_loop_that_runs_a_step_ahead_equals_the_sequential_loop_for_every_budget() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    for seed in healthy_seeds(&device) {
        let dec = decoder(seed, &[NO_EOS], &device);
        assert!(dec.pipelined(), "a GPU decoder runs ahead by default");
        let x = prompt(seed, 6, &dec, &device);
        for budget in [0usize, 1, 2, 3, 4, 5, 9, 17, 33, 48] {
            same(
                &format!("seed {seed} budget {budget}"),
                &three(&dec, &x, &[], &[], budget),
            );
        }
        // a forced prefix: the prompt carries the forced rows, the budget comes on top
        let free = dec.decode_synchronous(&x, &[], &[], 24, None).unwrap();
        let forced = &free.ids[..4];
        let rows = dec
            .embed_ids(forced)
            .unwrap()
            .unwrap()
            .unsqueeze(0)
            .unwrap();
        let x_forced = Tensor::cat(&[&x, &rows], 1).unwrap();
        for budget in [0usize, 1, 2, 7, 20] {
            same(
                &format!("seed {seed} forced budget {budget}"),
                &three(&dec, &x_forced, forced, &[], budget),
            );
        }
    }
}

#[test]
fn an_end_of_sequence_ends_the_decode_at_every_position_identically() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    for seed in healthy_seeds(&device).into_iter().take(3) {
        let free = {
            let dec = decoder(seed, &[NO_EOS], &device);
            let x = prompt(seed, 6, &dec, &device);
            dec.decode_synchronous(&x, &[], &[], 30, None).unwrap()
        };
        // every token of the free decode as the end of sequence: its first occurrence cuts the
        // output there (the first token included: an empty answer, no step at all)
        for k in 0..free.ids.len() {
            if free.ids[..k].contains(&free.ids[k]) {
                continue;
            }
            let dec = decoder(seed, &[free.ids[k]], &device);
            let x = prompt(seed, 6, &dec, &device);
            let got = three(&dec, &x, &[], &[], 30);
            same(&format!("seed {seed} eos at {k}"), &got);
            assert_eq!(got[2].ids, free.ids[..k], "seed {seed} eos at {k}");
            // the same through the verification loop that hands off to the plain loop. The three
            // loops agree (`same`); what they answer is the free decode up to the end of sequence
            // when the verification passes (several rows) and the plain steps (one row) agree on
            // every argmax, which a random model does not guarantee: its near ties move with the
            // products that are fused (`CHIME_CANDLE_ONE_ROW`), a verified token may differ from
            // a cold one there (the module documentation of `decoder.rs`). So the end of sequence
            // is never emitted, and the tokens the draft covers are the free decode's.
            let drafted = three(&dec, &x, &[], &free.ids[..k.min(5)], 30);
            same(&format!("seed {seed} eos at {k}, drafted"), &drafted);
            let out = &drafted[2].ids;
            assert!(
                !out.contains(&free.ids[k]),
                "seed {seed} eos at {k}: the end of sequence is in the output {out:?}"
            );
            let covered = k.min(5).min(out.len());
            assert_eq!(
                out[..covered],
                free.ids[..covered],
                "seed {seed} eos at {k}: the tokens of the draft"
            );
        }
    }
}

#[test]
fn a_repetition_loop_is_trimmed_identically_by_the_loop_that_runs_ahead() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let mut looped = 0;
    for seed in 0..80 {
        let dec = decoder(seed, &[NO_EOS], &device);
        let x = prompt(seed, 5, &dec, &device);
        let got = three(&dec, &x, &[], &[], 200);
        same(&format!("seed {seed}"), &got);
        if got[0].hit_loop {
            looped += 1;
            assert!(got[2].hit_loop);
            // the verification loop with the trimmed output as the draft hands off to it
            same(
                &format!("seed {seed} drafted"),
                &three(&dec, &x, &[], &got[0].ids, 200),
            );
        }
    }
    assert!(looped >= 3, "only {looped} of 80 tiny models looped");
}

#[test]
fn drafts_of_any_quality_hand_off_to_the_loop_that_runs_ahead() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    for seed in healthy_seeds(&device).into_iter().take(4) {
        let dec = decoder(seed, &[NO_EOS], &device);
        let x = prompt(seed, 6, &dec, &device);
        let free = dec.decode_synchronous(&x, &[], &[], 48, None).unwrap();
        let n = free.ids.len();
        let mut rng = Rng(seed);
        let mut sub = free.ids.clone();
        sub[n / 2] = (sub[n / 2] + 1) % VOCAB as i32;
        let mut ins = free.ids.clone();
        ins.insert(n / 2, 5);
        let random: Vec<i32> = (0..20).map(|_| rng.below(VOCAB) as i32).collect();
        for (i, draft) in [
            free.ids.clone(),
            free.ids[..n / 2].to_vec(),
            free.ids[n / 3..].to_vec(),
            vec![7; 12],
            random,
            sub,
            ins,
        ]
        .iter()
        .enumerate()
        {
            same(
                &format!("seed {seed} draft {i}"),
                &three(&dec, &x, &[], draft, 48),
            );
        }
    }
}

/// The step that the lookahead commits beyond the end of a sequence writes keys and values at a
/// position that the host does not keep, and nothing reads it: with every unwritten position of the
/// arena holding NaN, before the decode (the pooled arena of the earlier requests) and after a
/// decode that ended in an end of sequence or a loop (the garbage of the extra step), every output
/// is still the sequential one. NaN in a key or a value that is read turns the logits to NaN.
#[test]
fn the_extra_step_is_never_read_not_even_by_the_next_decode_on_the_same_arena() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let poison = |dec: &Decoder, rows: usize| {
        let mut lease = dec.lease(rows).unwrap();
        lease.reset().unwrap();
        lease.poison_unwritten(f32::NAN).unwrap();
    };
    for seed in healthy_seeds(&device).into_iter().take(3) {
        let free = {
            let dec = decoder(seed, &[NO_EOS], &device);
            let x = prompt(seed, 6, &dec, &device);
            dec.decode_synchronous(&x, &[], &[], 30, None).unwrap()
        };
        let k = (3..free.ids.len())
            .find(|&k| !free.ids[..k].contains(&free.ids[k]))
            .unwrap();
        let dec = decoder(seed, &[free.ids[k]], &device);
        // different prompt lengths on the same pooled arena, longer and shorter than each other,
        // each decode ending in the end of sequence with its extra step beyond it
        let mut rng = Rng(seed + 7);
        for round in 0..12 {
            let len = 3 + rng.below(40);
            let x = prompt(seed + round, len, &dec, &device);
            let budgets = [30usize, 3, 1, 12];
            let budget = budgets[round as usize % budgets.len()];
            let want = dec.decode_synchronous(&x, &[], &[], budget, None).unwrap();
            poison(&dec, len + budget + 16);
            let got = dec.decode(&x, &[], &[], budget, None).unwrap();
            assert_eq!(got.ids, want.ids, "seed {seed} round {round} len {len}");
            assert_eq!(got.hit_loop, want.hit_loop);
            // the arena now holds the garbage of the extra step; decode again WITHOUT poisoning
            // again, on the arena as the last decode left it
            let again = dec.decode(&x, &[], &[], budget, None).unwrap();
            assert_eq!(again.ids, want.ids, "seed {seed} round {round} (second)");
        }
        // the end of sequence itself, on a poisoned arena
        let x = prompt(seed, 6, &dec, &device);
        poison(&dec, 64);
        let got = dec.decode(&x, &[], &[], 30, None).unwrap();
        assert_eq!(got.ids, free.ids[..k], "seed {seed}");
    }
}

/// The cancellation is polled once per token by both loops: a flag that is raised while a long
/// decode runs ends it with `cancelled` and no ids, within a few tokens, and the engine is usable
/// at once (the next decode on the same pooled arena is the sequential one).
#[test]
fn a_raised_flag_cancels_the_loop_that_runs_ahead_within_a_few_tokens() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let seed = healthy_seeds(&device)[0];
    let dec = decoder(seed, &[NO_EOS], &device);
    let x = prompt(seed, 6, &dec, &device);
    let want = dec.decode_synchronous(&x, &[], &[], 48, None).unwrap();
    let mut latencies = Vec::new();
    for pipelined in [false, true] {
        dec.set_pipelined(pipelined);
        // a decode of the tiny model ends by itself (a repetition loop) after a few tens of
        // milliseconds: on a machine that is busy the thread that raises the flag may come too
        // late for some of the attempts, which then say nothing about the cancellation
        let mut cancelled = 0;
        for _ in 0..40 {
            let generation = AtomicU64::new(1);
            let cancel = PreviewCancel::new(&generation, 1);
            let raised = std::sync::Mutex::new(None);
            let (out, returned) = std::thread::scope(|scope| {
                scope.spawn(|| {
                    std::thread::sleep(Duration::from_millis(3));
                    *raised.lock().unwrap() = Some(Instant::now());
                    generation.store(2, Ordering::Release);
                });
                let out = dec.decode(&x, &[], &[], 1_000_000, Some(cancel)).unwrap();
                (out, Instant::now())
            });
            if !out.cancelled {
                continue;
            }
            assert!(out.ids.is_empty() && !out.hit_loop, "pipelined {pipelined}");
            let raised = raised.lock().unwrap().unwrap();
            latencies.push((pipelined, returned.duration_since(raised)));
            // usable at once, on the arena the cancelled decode left
            let after = dec.decode(&x, &[], &[], 48, None).unwrap();
            assert_eq!(after.ids, want.ids, "pipelined {pipelined}");
            cancelled += 1;
            if cancelled == 12 {
                break;
            }
        }
        assert!(
            cancelled >= 3,
            "pipelined {pipelined}: only {cancelled} of 40 decodes were still running when the \
             flag was raised"
        );
    }
    for pipelined in [false, true] {
        let mut ms: Vec<f64> = latencies
            .iter()
            .filter(|(p, _)| *p == pipelined)
            .map(|(_, d)| d.as_secs_f64() * 1e3)
            .collect();
        ms.sort_by(f64::total_cmp);
        eprintln!(
            "CANCEL tiny model, lookahead {pipelined}: flag to return min {:.2} p50 {:.2} max \
             {:.2} ms",
            ms[0],
            ms[ms.len() / 2],
            ms[ms.len() - 1]
        );
        assert!(ms[ms.len() - 1] < 250.0, "{ms:?}");
    }
}

/// What the three loops answer when the flag is raised at poll number `at` (`None`: never) of the
/// decode, and how many polls each of them made.
fn three_cancelled(
    dec: &Decoder,
    x: &Tensor,
    draft: &[i32],
    max_tokens: usize,
    at: Option<usize>,
) -> ([Decoded; 3], [usize; 3]) {
    let run = |decode: &dyn Fn(Option<PreviewCancel<'_>>) -> Decoded| {
        let generation = Arc::new(AtomicU64::new(1));
        let _hook = poll_hook::install(at, &generation);
        let out = decode(Some(PreviewCancel::new(&generation, 1)));
        (out, poll_hook::polls())
    };
    let (reference, p0) = run(&|cancel| {
        dec.decode_synchronous(x, &[], draft, max_tokens, cancel)
            .unwrap()
    });
    dec.set_pipelined(false);
    let (plain, p1) = run(&|cancel| dec.decode(x, &[], draft, max_tokens, cancel).unwrap());
    dec.set_pipelined(true);
    let (ahead, p2) = run(&|cancel| dec.decode(x, &[], draft, max_tokens, cancel).unwrap());
    ([reference, plain, ahead], [p0, p1, p2])
}

/// The flag raised before EVERY poll of one decode (the poll counter of `poll_hook`, so
/// that the step index is chosen and not the time at which a sleeping thread wakes up): the
/// sequential loop, the loop that reads every token before it encodes the next step and the loop
/// that runs a step ahead make the same polls, answer the same (cancelled with no ids when the
/// flag came before the end of the decode, the whole decode when it came after), and the next
/// decode on the arena that the cancelled one left is the uncancelled one.
fn sweep_the_polls(what: &str, dec: &Decoder, x: &Tensor, draft: &[i32], max_tokens: usize) {
    let (full, polls) = three_cancelled(dec, x, draft, max_tokens, None);
    same(&format!("{what}: no flag"), &full);
    assert_eq!(polls[0], polls[1], "{what}: polls of the loops {polls:?}");
    assert_eq!(polls[1], polls[2], "{what}: polls of the loops {polls:?}");
    let total = polls[0];
    assert!(total >= 2, "{what}: only {total} polls");
    for at in 0..=total + 1 {
        let (got, made) = three_cancelled(dec, x, draft, max_tokens, Some(at));
        let label = format!("{what}: flag before poll {at} of {total}");
        same(&label, &got);
        if at < total {
            assert!(got[2].cancelled && got[2].ids.is_empty(), "{label}");
            assert_eq!(made, [at + 1; 3], "{label}: polls made");
        } else {
            assert!(!got[2].cancelled, "{label}: the decode was over");
            assert_eq!(got[2].ids, full[0].ids, "{label}");
            assert_eq!(made, polls, "{label}: polls made");
        }
        let after = dec.decode(x, &[], draft, max_tokens, None).unwrap();
        assert_eq!(after.ids, full[0].ids, "{label}: the decode after it");
        assert_eq!(
            after.hit_loop, full[0].hit_loop,
            "{label}: the decode after it"
        );
    }
}

#[test]
fn a_flag_raised_before_every_poll_cancels_all_three_loops_alike() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    for seed in healthy_seeds(&device).into_iter().take(2) {
        let dec = decoder(seed, &[NO_EOS], &device);
        let x = prompt(seed, 6, &dec, &device);
        let free = dec.decode_synchronous(&x, &[], &[], 24, None).unwrap();
        sweep_the_polls(&format!("seed {seed}"), &dec, &x, &[], 10);
        // the verification loop (its own polls) hands off to the plain loop
        sweep_the_polls(
            &format!("seed {seed}, drafted"),
            &dec,
            &x,
            &free.ids[..6],
            10,
        );
        // an end of sequence at the fourth distinct token
        let k = (3..free.ids.len())
            .find(|&k| !free.ids[..k].contains(&free.ids[k]))
            .unwrap();
        let ending = decoder(seed, &[free.ids[k]], &device);
        sweep_the_polls(&format!("seed {seed}, eos at {k}"), &ending, &x, &[], 30);
    }
    // a repetition loop that the guard trims
    let (seed, dec) = (0..80)
        .map(|seed| (seed, decoder(seed, &[NO_EOS], &device)))
        .find(|(seed, dec)| {
            let x = prompt(*seed, 5, dec, &device);
            dec.decode_synchronous(&x, &[], &[], 200, None)
                .unwrap()
                .hit_loop
        })
        .expect("a tiny model that loops");
    let x = prompt(seed, 5, &dec, &device);
    sweep_the_polls(
        &format!("seed {seed}, a repetition loop"),
        &dec,
        &x,
        &[],
        200,
    );
    dec.set_pipelined(true);
}

#[test]
fn a_decode_that_is_cancelled_before_it_starts_launches_nothing_and_the_pool_is_fine() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let seed = healthy_seeds(&device)[1];
    let dec = decoder(seed, &[NO_EOS], &device);
    let x = prompt(seed, 6, &dec, &device);
    let want = dec.decode_synchronous(&x, &[], &[], 20, None).unwrap();
    let generation = AtomicU64::new(7);
    let stale = PreviewCancel::new(&generation, 6);
    for pipelined in [false, true] {
        dec.set_pipelined(pipelined);
        let out = dec.decode(&x, &[], &[], 20, Some(stale)).unwrap();
        assert!(out.cancelled && out.ids.is_empty());
        let fresh = PreviewCancel::new(&generation, 7);
        let out = dec.decode(&x, &[], &[], 20, Some(fresh)).unwrap();
        assert_eq!(out.ids, want.ids);
    }
}

/// The real packs on a GPU: the 13 clips of the dumps through both loops and the sequential one,
/// for budgets that cut the transcript at every kind of place, on an arena that holds NaN beyond
/// what the decode has written; the ids are the golden ones where the budget allows them.
fn run_real_clips(pack: Pack) {
    let Some(fx) = fixtures() else {
        return;
    };
    let Some(device) = gpu() else {
        return;
    };
    if !fx.has_pack(pack) {
        return;
    }
    let _serial = serial();
    let dev = load_device(fx, pack, &device);
    let dec = dev.decoder();
    let asr = asr_json(fx, pack);
    let tag = format!("{} {}", pack.tag(), device_name(&device));
    for clip in speech_clips(asr) {
        let (x, golden) = clip_prompt(fx, pack, &clip, &dev);
        let n = golden.len();
        for budget in [1usize, 2, 3, 8, n.saturating_sub(1), n, n + 1, 256] {
            {
                let mut lease = dec
                    .lease(x.dim(1).unwrap() + budget.min(1024) + 32)
                    .unwrap();
                lease.reset().unwrap();
                lease.poison_unwritten(f32::NAN).unwrap();
            }
            let got = three(dec, &x, &[], &[], budget);
            same(&format!("{tag} {clip} budget {budget}"), &got);
            if budget >= n {
                assert_eq!(
                    got[2].ids, golden,
                    "{tag} {clip} budget {budget}: the golden ids"
                );
            }
        }
    }
    dec.set_pipelined(true);
}

#[test]
fn real_clips_through_both_loops_0_6b() {
    run_real_clips(Pack::Base);
}

#[test]
fn real_clips_through_both_loops_pro() {
    run_real_clips(Pack::Pro);
}

/// Whether a decoder takes the one-dispatch attention on `device` under `switch`: its layers ask
/// for it when the products of one row that it fuses name the attention (`fused`: the policy of the
/// decoder, `CHIME_CANDLE_ONE_ROW` over it), and the switch lets the GPU have it.
fn takes_the_kernel(fused: OneRowOps, switch: DecodeSwitch, device: &Device) -> bool {
    fused.attention
        && match switch {
            DecodeSwitch::On => true,
            DecodeSwitch::Off => false,
            DecodeSwitch::Auto => chime_candle::ops::has_accelerators(device),
        }
}

/// The decode steps of the loops are the ones that take the one-dispatch attention (a kernel per
/// layer and per single-token step, counted on this thread), whatever the loop: the prefill of the
/// prompt and the verification passes of the speculative loop are not. With the switch off nothing
/// takes it, and by default the GPUs with the neural accelerators do (the switch is the thread's
/// own: nothing here changes what the other tests of the process see).
#[test]
fn the_decode_steps_of_the_loops_run_the_one_dispatch_attention() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let seed = healthy_seeds(&device)[0];
    let dec = decoder(seed, &[NO_EOS], &device);
    let x = prompt(seed, 6, &dec, &device);
    let free = dec.decode_synchronous(&x, &[], &[], 24, None).unwrap();
    for (switch, pipelined, draft) in [
        (DecodeSwitch::On, false, false),
        (DecodeSwitch::On, true, false),
        (DecodeSwitch::On, true, true),
        (DecodeSwitch::Off, true, false),
        (DecodeSwitch::Auto, true, false),
    ] {
        let _scoped = scoped_decode_switch(switch);
        let asks = takes_the_kernel(dec.fusion().one_row, switch, &device);
        dec.set_pipelined(pipelined);
        let before = fused_attention::decode_calls();
        let out = dec
            .decode(&x, &[], if draft { &free.ids } else { &[] }, 24, None)
            .unwrap();
        let ran = fused_attention::decode_calls() - before;
        let name = format!("switch {switch:?}, lookahead {pipelined}, draft {draft}");
        if asks && !draft {
            // 24 tokens: the first comes from the prefill, each of the 23 others from one step
            assert_eq!(out.ids.len(), 24, "{name}");
            assert_eq!(
                ran,
                LAYERS * 23,
                "{name}: kernels of the single-token steps"
            );
        } else if asks {
            // a draft is verified in batches of rows (no kernel); the tail that it does not cover
            // runs single-token steps
            assert_eq!(ran % LAYERS, 0, "{name}");
            assert!(ran <= LAYERS * 23, "{name}: {ran} kernels");
        } else {
            assert_eq!(ran, 0, "{name}");
        }
    }
    dec.set_pipelined(true);
}

/// The ids of the 13 clips of the dumps with the default of the product (what the table of
/// `one_row.rs` says for the model on a GPU with the neural accelerators) or, with `ask_for_it`,
/// with the one-dispatch decode attention asked for by name (what
/// `CHIME_CANDLE_ONE_ROW=...,attention` does for a model whose entry leaves it out), and without
/// the kernel are the same bit for bit, and the golden ones (both through the loop that runs a step
/// ahead and the sequential one): the fused kernel changes the rounding of the attention at the
/// `1e-3` level, and no clip of the dumps sits on a tie that it moves.
fn run_real_clips_with_and_without_the_decode_attention(
    pack: Pack,
    switch: DecodeSwitch,
    ask_for_it: bool,
) {
    let Some(fx) = fixtures() else {
        return;
    };
    let Some(device) = gpu() else {
        return;
    };
    if !fx.has_pack(pack) {
        return;
    }
    let _serial = serial();
    // the cached device of the pack runs the policy of the table; a device that is asked to take
    // the attention is the pack's own load (the cached one is shared with the other tests)
    let shared = load_device(fx, pack, &device);
    let own;
    let dev = if ask_for_it {
        let dir = fx.pack_dir(pack);
        let cfg = voice_config(&dir);
        let table = one_row::policy(&cfg);
        let ops = OneRowOps {
            attention: true,
            ..table.one_row
        };
        own = CandleAsrDevice::load_on_with(&dir, &cfg, &device, table.with_one_row_ops(ops))
            .unwrap()
            .0;
        &own
    } else {
        &*shared
    };
    let dec = dev.decoder();
    let asr = asr_json(fx, pack);
    let tag = format!(
        "{} {} {switch:?}{}",
        pack.tag(),
        device_name(&device),
        if ask_for_it { " (asked for)" } else { "" }
    );
    let asks = takes_the_kernel(dec.fusion().one_row, switch, &device);
    for clip in speech_clips(asr) {
        let (x, golden) = clip_prompt(fx, pack, &clip, dev);
        for pipelined in [true, false] {
            dec.set_pipelined(pipelined);
            let mut answers = Vec::new();
            for with in [switch, DecodeSwitch::Off] {
                let _scoped = scoped_decode_switch(with);
                let before = fused_attention::decode_calls();
                let out = dec.decode(&x, &[], &[], 256, None).unwrap();
                let ran = fused_attention::decode_calls() - before;
                if with == switch && asks {
                    assert!(ran >= golden.len() - 1, "{tag} {clip}: {ran} kernels");
                } else {
                    assert_eq!(ran, 0, "{tag} {clip}: switch {with:?}");
                }
                answers.push(out);
            }
            let (new, old) = (&answers[0], &answers[1]);
            assert_eq!(
                new.ids, old.ids,
                "{tag} {clip} lookahead {pipelined}: ids with and without the decode attention"
            );
            assert_eq!(new.hit_loop, old.hit_loop, "{tag} {clip}");
            assert_eq!(new.ids, golden, "{tag} {clip}: the golden ids");
        }
    }
    dec.set_pipelined(true);
}

#[test]
fn real_clips_with_and_without_the_decode_attention_0_6b() {
    run_real_clips_with_and_without_the_decode_attention(Pack::Base, DecodeSwitch::Auto, false);
}

/// What the table says for the Pro decoder (no kernel runs when it leaves the attention out, the
/// golden ids either way), and the ids with the one dispatch asked for by name and forced on every
/// GPU, with or without the accelerators, are the same bit for bit: the rounding of the one
/// dispatch moves no clip of the dumps.
#[test]
fn real_clips_with_and_without_the_decode_attention_pro() {
    run_real_clips_with_and_without_the_decode_attention(Pack::Pro, DecodeSwitch::Auto, false);
    run_real_clips_with_and_without_the_decode_attention(Pack::Pro, DecodeSwitch::On, true);
}

/// The same for the 0.6B pack with the kernel forced on every GPU (the default leaves it off on
/// the GPUs without the accelerators: the product replay of the 0.6B pack moves one transcript
/// there, see `DecodeSwitch::Auto`); a diagnostic of what asking for it by name does.
#[test]
#[ignore = "diagnostic: the kernel forced on every GPU"]
fn real_clips_with_the_decode_attention_forced_on_0_6b() {
    run_real_clips_with_and_without_the_decode_attention(Pack::Base, DecodeSwitch::On, true);
}

/// How far the one-dispatch decode attention moves a step of the whole decoder (28 layers), from
/// the very same state, on the real packs: every token of every clip of the dumps is fed to the
/// step twice (the attention in one dispatch, then in the two of the earlier versions), the cache
/// being rewound in between and the trajectory of the clip following the earlier path, so that each
/// step starts from the same cache. Prints the relative difference of the hidden state of the step
/// (`||h_new - h_old|| / ||h_old||` over the 1,024 or 2,048 values), the largest difference of a
/// logit, the margin of the greedy token (top 1 minus top 2 of the earlier path) and the number of
/// steps where the argmax differs; asserts the last is zero.
#[test]
#[ignore = "diagnostic: prints the numerics of the one-dispatch decode attention on the real packs"]
fn numerics_of_the_decode_attention_on_the_real_clips() {
    for pack in [Pack::Base, Pack::Pro] {
        let Some(fx) = fixtures() else {
            return;
        };
        let Some(device) = gpu() else {
            return;
        };
        if !fx.has_pack(pack) {
            continue;
        }
        let _serial = serial();
        let dev = load_device(fx, pack, &device);
        let dec = dev.decoder();
        let asr = asr_json(fx, pack);
        let tag = format!("{} {}", pack.tag(), device_name(&device));
        let (mut rel, mut abs_logit, mut margins) = (Vec::new(), Vec::new(), Vec::new());
        let (mut steps, mut flips, mut tight) = (0usize, 0usize, 0usize);
        let host = |t: &Tensor| -> Vec<f32> {
            t.flatten_all()
                .unwrap()
                .to_dtype(DType::F32)
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        for clip in speech_clips(asr) {
            let (x, golden) = clip_prompt(fx, pack, &clip, &dev);
            let mut arena = dec
                .lease(Decoder::arena_positions(
                    x.dim(1).unwrap(),
                    golden.len() + 8,
                ))
                .unwrap();
            arena.reset().unwrap();
            let _ = {
                let _off = scoped_decode_switch(DecodeSwitch::Off);
                dec.prefill(&x, &mut arena).unwrap()
            };
            for &token in &golden {
                let emb = dec.text_embeds(&[token]).unwrap();
                let at = arena.offset();
                let (h_new, l_new) = {
                    let _on = scoped_decode_switch(DecodeSwitch::On);
                    let h = dec.forward(&emb, &mut arena).unwrap();
                    (host(&h), host(&dec.logits(&h).unwrap()))
                };
                arena.truncate(at).unwrap();
                let (h_old, l_old) = {
                    let _off = scoped_decode_switch(DecodeSwitch::Off);
                    let h = dec.forward(&emb, &mut arena).unwrap();
                    (host(&h), host(&dec.logits(&h).unwrap()))
                };
                let norm = |v: &[f32]| v.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
                let delta: Vec<f32> = h_new.iter().zip(&h_old).map(|(a, b)| a - b).collect();
                rel.push(norm(&delta) / norm(&h_old));
                let dl = l_new
                    .iter()
                    .zip(&l_old)
                    .fold(0f32, |m, (a, b)| m.max((a - b).abs()));
                abs_logit.push(f64::from(dl));
                let (mut best, mut second) = (f32::MIN, f32::MIN);
                for &v in &l_old {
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
                if top(&l_new) != top(&l_old) {
                    flips += 1;
                }
                // a step whose margin is within twice the logit difference could have gone the
                // other way with a slightly different rounding
                if margin < 2.0 * f64::from(dl) {
                    tight += 1;
                }
            }
        }
        let q = |v: &mut Vec<f64>, p: f64| {
            v.sort_by(f64::total_cmp);
            v[((v.len() - 1) as f64 * p).round() as usize]
        };
        eprintln!(
            "NUMERICS {tag}: {steps} steps of {} clips | relative hidden-state difference p50 \
             {:.2e} p90 {:.2e} max {:.2e} | max logit difference p50 {:.3} p90 {:.3} max {:.3} | \
             margin of the greedy token min {:.3} p10 {:.3} p50 {:.3} | argmax flips {flips} | \
             steps with margin < 2 x logit difference {tight}",
            speech_clips(asr).len(),
            q(&mut rel, 0.5),
            q(&mut rel, 0.9),
            q(&mut rel, 1.0),
            q(&mut abs_logit, 0.5),
            q(&mut abs_logit, 0.9),
            q(&mut abs_logit, 1.0),
            q(&mut margins, 0.0),
            q(&mut margins, 0.1),
            q(&mut margins, 0.5),
        );
        assert_eq!(flips, 0, "{tag}: the argmax moved");
    }
}

/// The greedy rule of the decoder is one function of the logits on every path: the device argmax
/// that the loop uses takes the lowest index among equal maxima across a whole row of the real
/// vocabulary, in `f16` and `f32`, whatever the position of the ties (the row of the head of the
/// Pro pack has 51,648 values).
#[test]
fn the_argmax_of_the_loop_takes_the_lowest_index_among_equal_logits() {
    use chime_candle::device::argmax_last_dim;
    for device in super::fixtures::devices() {
        let name = device_name(&device);
        let n = 51_648;
        for dtype in [DType::F16, DType::F32] {
            for ties in [
                vec![7, 30_000, 51_647],
                vec![30_000, 51_647],
                vec![1_023, 1_024, 40_000],
                vec![51_646, 51_647],
                vec![0, 1],
                vec![255, 256, 257, 4_096, 49_152],
            ] {
                let mut row = vec![-3.0_f32; n];
                let mut rng = Rng(ties[0] as u64);
                for v in &mut row {
                    *v += rng.uniform();
                }
                for &t in &ties {
                    row[t] = 20.5; // exactly representable in f16
                }
                let logits = Tensor::from_vec(row, (1, n), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .to_device(&device)
                    .unwrap();
                let got = argmax_last_dim(&logits).unwrap().to_vec1::<u32>().unwrap();
                assert_eq!(got, [ties[0] as u32], "{name} {dtype:?} ties {ties:?}");
            }
        }
    }
}

/// How many encoders (one per kernel launch) the Metal queue of `device` has handed out so far.
#[cfg(target_vendor = "apple")]
fn encoders(device: &Device) -> u64 {
    match device {
        Device::Metal(d) => d.encoders_acquired(),
        _ => 0,
    }
}

/// The key of the table is the hidden size of the text decoder alone (`one_row::default_for`), and
/// the shipped packs match on it: the real `voice_config.json` of the 0.6B pack selects
/// `SMALL_DECODER`, those of the Pro pack and of the Pro pack with its acoustic adapter select
/// `PRO_DECODER`. A size that no entry names gets none of the fused products of one row (the
/// table is silently off for it), so this fails when a shipped pack stops matching its entry. It
/// reads the configurations only and loads nothing (the test below loads the packs).
///
/// What no test of a configuration can see is a pack with the hidden size of an entry and other
/// weights or bit widths: it takes that entry without asking, and the entry was validated as a
/// set on the shipped weights. `one_row.rs` and the README of the kit say that such a pack is
/// replayed before it ships.
#[test]
fn the_real_configs_of_the_shipped_packs_select_their_entries_of_the_table() {
    let Some(fx) = fixtures() else {
        return;
    };
    for pack in Pack::ALL {
        let dir = fx.pack_dir(pack);
        if !dir.join("voice_config.json").is_file() {
            skip::<()>(&format!("the {} pack ({})", pack.tag(), dir.display()));
            continue;
        }
        let cfg = voice_config(&dir);
        let entry = match pack {
            Pack::Base => one_row::SMALL_DECODER,
            Pack::Pro | Pack::ProLora => one_row::PRO_DECODER,
        };
        assert_eq!(
            one_row::default_for(&cfg),
            entry,
            "{}: the real configuration (hidden size {}) no longer selects its entry of the table \
             of one_row.rs (a size that no entry names gets none of the fused products)",
            pack.tag(),
            cfg.text.hidden_size
        );
    }
}

/// The product loads each shipped pack with the products of one row that the table of `one_row.rs`
/// names for its decoder: those of `SMALL_DECODER` (the products and the attention of the step)
/// for the 0.6B pack, those of `PRO_DECODER` (the gate/up product) for the Pro pack (with or
/// without the acoustic adapter, which touches the encoder only), and `CHIME_CANDLE_ONE_ROW`
/// replaces the table as a whole.
#[test]
fn each_shipped_pack_loads_with_the_products_of_one_row_of_its_table() {
    use chime_candle::ops::one_row_override;
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for pack in Pack::ALL {
        let dir = fx.pack_dir(pack);
        let cfg = voice_config(&dir);
        let table = match pack {
            Pack::Base => one_row::SMALL_DECODER,
            Pack::Pro | Pack::ProLora => one_row::PRO_DECODER,
        };
        let device = Device::Cpu;
        let dev = load_device(fx, pack, &device);
        assert_eq!(
            dev.decoder().fusion().one_row,
            one_row_override().unwrap_or(table),
            "{}: the policy of the loaded decoder",
            pack.tag()
        );
        assert_eq!(
            one_row::default_for(&cfg),
            table,
            "{}: the table",
            pack.tag()
        );
    }
}

/// The final norm and the head of a decode step are one dispatch when the switch of the head
/// says so, by itself (`CHIME_CANDLE_ONE_ROW=gate_up,head` leaves the input norm + QKV product of
/// the layers composed), and two when it does not: the switch of the head is not the one of the
/// norm + QKV product. The policies are explicit (`FusionPolicy::all()`, not `default()`, which
/// reads `CHIME_CANDLE_FUSION`): the test holds whatever the environment says.
#[cfg(target_vendor = "apple")]
#[test]
fn the_switch_of_the_head_fuses_the_head_by_itself() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    // a decoder whose layers fuse the products of one row (the policy is the decoder's own, no
    // process-wide switch: the environment is not consulted)
    let mut dec = {
        let mut raw = raw_tensors(11, &device);
        Decoder::load_with(
            &mut raw,
            &mut OverlayMap::new(),
            &config(&[NO_EOS]),
            &device,
            FusionPolicy::all().with_one_row(true),
        )
        .unwrap()
    };
    let mut rng = Rng(5);
    let values: Vec<f32> = (0..HIDDEN).map(|_| rng.uniform()).collect();
    let h = Tensor::from_vec(values, (1, 1, HIDDEN), &device)
        .unwrap()
        .to_dtype(dec.dtype())
        .unwrap();
    let mut count = |ops: OneRowOps| {
        dec.set_fusion(FusionPolicy::all().with_one_row_ops(ops));
        let _ = dec.argmax_last_device(&h).unwrap(); // the pipelines exist from here on
        let before = encoders(&device);
        let _ = dec.argmax_last_device(&h).unwrap();
        encoders(&device) - before
    };
    let all = count(OneRowOps::ALL);
    let head_by_itself = count(OneRowOps {
        norm_linear: false,
        gate_up: false,
        residual: false,
        ..OneRowOps::ALL
    });
    let no_head = count(OneRowOps {
        head: false,
        ..OneRowOps::ALL
    });
    assert_eq!(head_by_itself, all, "the head is fused by its own switch");
    assert_eq!(
        no_head,
        all + 1,
        "without it the norm and the product are two dispatches"
    );
}
