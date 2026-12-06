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
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};

use chime_candle::{
    device::{DType, Device, Tensor, select},
    loader::RawTensors,
    ops::{FusionPolicy, fused_attention, one_row_ops},
    quant::AffineQTensor,
};
use chime_nn::ComputeDevice;
use serde_json::json;

use super::{
    super::{
        audio_lora::OverlayMap,
        decoder::{Decoded, Decoder},
    },
    fixtures::{
        Pack, asr_json, clip_prompt, device_name, fixtures, load_device, serial, speech_clips,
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

/// Puts the switch of the one-dispatch decode attention back as it was, whatever happens in a test.
struct RestoreDecodeAttention(bool);

impl Drop for RestoreDecodeAttention {
    fn drop(&mut self) {
        fused_attention::set_decode_enabled(self.0);
    }
}

/// The decode steps of the loops are the ones that take the one-dispatch attention (a kernel per
/// layer and per single-token step, counted on this thread), whatever the loop: the prefill of the
/// prompt and the verification passes of the speculative loop are not. With the switch off nothing
/// takes it.
#[test]
fn the_decode_steps_of_the_loops_run_the_one_dispatch_attention() {
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let _restore = RestoreDecodeAttention(fused_attention::decode_enabled());
    let seed = healthy_seeds(&device)[0];
    let dec = decoder(seed, &[NO_EOS], &device);
    let x = prompt(seed, 6, &dec, &device);
    let free = dec.decode_synchronous(&x, &[], &[], 24, None).unwrap();
    // the layers of the product fuse the products of one row unless the environment says not to
    // (and the block then does not ask for the attention either)
    let asks = one_row_ops().any();
    for (on, pipelined, draft) in [
        (true, false, false),
        (true, true, false),
        (true, true, true),
        (false, true, false),
    ] {
        fused_attention::set_decode_enabled(on);
        dec.set_pipelined(pipelined);
        let before = fused_attention::decode_calls();
        let out = dec
            .decode(&x, &[], if draft { &free.ids } else { &[] }, 24, None)
            .unwrap();
        let ran = fused_attention::decode_calls() - before;
        let name = format!("switch {on}, lookahead {pipelined}, draft {draft}");
        if on && asks && !draft {
            // 24 tokens: the first comes from the prefill, each of the 23 others from one step
            assert_eq!(out.ids.len(), 24, "{name}");
            assert_eq!(
                ran,
                LAYERS * 23,
                "{name}: kernels of the single-token steps"
            );
        } else if on && asks {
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

/// The ids of the 13 clips of the dumps with the one-dispatch decode attention and without it
/// are the same bit for bit, and the golden ones (both through the loop that runs a step ahead
/// and the sequential one): the fused kernel changes the rounding of the attention at the
/// `1e-3` level, and no clip of the dumps sits on a tie that it moves.
fn run_real_clips_with_and_without_the_decode_attention(pack: Pack) {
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
    let _restore = RestoreDecodeAttention(fused_attention::decode_enabled());
    let dev = load_device(fx, pack, &device);
    let dec = dev.decoder();
    let asr = asr_json(fx, pack);
    let tag = format!("{} {}", pack.tag(), device_name(&device));
    let asks = one_row_ops().any();
    for clip in speech_clips(asr) {
        let (x, golden) = clip_prompt(fx, pack, &clip, &dev);
        for pipelined in [true, false] {
            dec.set_pipelined(pipelined);
            let mut answers = Vec::new();
            for on in [true, false] {
                fused_attention::set_decode_enabled(on);
                let before = fused_attention::decode_calls();
                let out = dec.decode(&x, &[], &[], 256, None).unwrap();
                let ran = fused_attention::decode_calls() - before;
                if on && asks {
                    assert!(ran >= golden.len() - 1, "{tag} {clip}: {ran} kernels");
                } else {
                    assert_eq!(ran, 0, "{tag} {clip}: switch {on}");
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
    run_real_clips_with_and_without_the_decode_attention(Pack::Base);
}

#[test]
fn real_clips_with_and_without_the_decode_attention_pro() {
    run_real_clips_with_and_without_the_decode_attention(Pack::Pro);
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

/// Puts the products of one row back as they were, whatever happens in a test.
#[cfg(target_vendor = "apple")]
struct RestoreOneRowOps(chime_candle::ops::OneRowOps);

#[cfg(target_vendor = "apple")]
impl Drop for RestoreOneRowOps {
    fn drop(&mut self) {
        chime_candle::ops::set_one_row_ops(self.0);
    }
}

/// The final norm and the head of a decode step are one dispatch when the switch of the head
/// says so, by itself (`CHIME_CANDLE_ONE_ROW=gate_up,head` leaves the input norm + QKV product of
/// the layers composed), and two when it does not: the switch of the head is not the one of the
/// norm + QKV product.
#[cfg(target_vendor = "apple")]
#[test]
fn the_switch_of_the_head_fuses_the_head_by_itself() {
    use chime_candle::ops::{OneRowOps, one_row_ops, set_one_row_ops};
    let Some(device) = gpu() else {
        return;
    };
    let _serial = serial();
    let _restore = RestoreOneRowOps(one_row_ops());
    // a decoder whose layers fuse the products of one row, whatever the environment says
    let dec = {
        let mut raw = raw_tensors(11, &device);
        Decoder::load_with(
            &mut raw,
            &mut OverlayMap::new(),
            &config(&[NO_EOS]),
            &device,
            FusionPolicy::default().with_one_row(true),
        )
        .unwrap()
    };
    let mut rng = Rng(5);
    let values: Vec<f32> = (0..HIDDEN).map(|_| rng.uniform()).collect();
    let h = Tensor::from_vec(values, (1, 1, HIDDEN), &device)
        .unwrap()
        .to_dtype(dec.dtype())
        .unwrap();
    let count = |ops: OneRowOps| {
        set_one_row_ops(ops);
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
