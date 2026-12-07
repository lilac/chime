//! Tests of the decoder logic on tiny random models (no fixtures, CPU, milliseconds): the greedy
//! loop, the end-of-sequence, budget, forced-prefix, repetition-loop and cancellation rules, the
//! lossless verification loop against arbitrary drafts and a hidden-state drafter, the decoder
//! `LoRA` overlays against merged weights, and the pooled KV arena.
//!
//! The model is a 2-layer Qwen3 decoder with `f32` dense weights drawn by a seeded generator
//! (`hidden` 32, 4 query heads over 2 key/value heads of 8, vocabulary 512): large enough for
//! grouped-query attention, the fused projections and the fused q/k norm to be exercised, small
//! enough that a decode is a few hundred microseconds.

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

use std::sync::atomic::{AtomicU64, Ordering};

use chime_candle::{
    CandleBackend,
    device::{DType, Device, Tensor},
    loader::RawTensors,
    lora::LoraOverlay,
};
use serde_json::json;

use super::super::{
    asr::CandleAsrDevice,
    audio_lora::OverlayMap,
    decoder::{Decoded, Decoder},
    spec::{self, verify_loop},
    stream::CandleAudioCache,
};
use crate::{
    AsrEngine, VoiceError, VoiceModelConfig, model_config::PreviewCancel,
    spec_decode::SpeculativeDrafter,
};

const VOCAB: usize = 512;
const HIDDEN: usize = 32;
const INTER: usize = 48;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HEAD_DIM: usize = 8;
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
        "quantization": {"mode": "affine", "group_size": 32, "audio_bits": 16, "embed_bits": 16,
                          "decoder_bits": 16},
        "eos_token_ids": eos,
        "audio": {"num_mel_bins": 128, "d_model": 32, "downsample_hidden_size": 8,
                  "encoder_attention_heads": 2, "encoder_ffn_dim": 32, "encoder_layers": 1,
                  "max_source_positions": 64, "n_window": 50, "n_window_infer": 800,
                  "output_dim": HIDDEN},
        "text": {"vocab_size": VOCAB, "hidden_size": HIDDEN, "intermediate_size": INTER,
                 "num_hidden_layers": LAYERS, "num_attention_heads": HEADS,
                 "num_key_value_heads": KV_HEADS, "head_dim": HEAD_DIM,
                 "rms_norm_eps": 1e-6, "rope_theta": 10000.0}
    }))
    .unwrap()
}

fn matrix(rng: &mut Rng, rows: usize, cols: usize, scale: f32) -> Vec<f32> {
    (0..rows * cols).map(|_| rng.uniform() * scale).collect()
}

fn tensor(values: Vec<f32>, shape: &[usize]) -> Tensor {
    Tensor::from_vec(values, shape, &Device::Cpu).unwrap()
}

/// The random weights of a tiny model as the pack's tensors; `edit` may change a weight (by
/// name, `[out, in]` values) before it is turned into a tensor.
fn raw_tensors(seed: u64, edit: impl Fn(&str, &mut Vec<f32>)) -> RawTensors {
    let mut rng = Rng(seed);
    let mut raw = RawTensors::new();
    let mut put = |name: &str, rows: usize, cols: usize, scale: f32, shape: &[usize]| {
        let mut values = matrix(&mut rng, rows, cols, scale);
        edit(name, &mut values);
        raw.insert(name.to_string(), tensor(values, shape));
    };
    put(
        "model.embed_tokens.weight",
        VOCAB,
        HIDDEN,
        0.5,
        &[VOCAB, HIDDEN],
    );
    let q_dim = HEADS * HEAD_DIM;
    let kv_dim = KV_HEADS * HEAD_DIM;
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        put(
            &format!("{p}.self_attn.q_proj.weight"),
            q_dim,
            HIDDEN,
            0.3,
            &[q_dim, HIDDEN],
        );
        put(
            &format!("{p}.self_attn.k_proj.weight"),
            kv_dim,
            HIDDEN,
            0.3,
            &[kv_dim, HIDDEN],
        );
        put(
            &format!("{p}.self_attn.v_proj.weight"),
            kv_dim,
            HIDDEN,
            0.3,
            &[kv_dim, HIDDEN],
        );
        put(
            &format!("{p}.self_attn.o_proj.weight"),
            HIDDEN,
            q_dim,
            1.5,
            &[HIDDEN, q_dim],
        );
        put(
            &format!("{p}.mlp.gate_proj.weight"),
            INTER,
            HIDDEN,
            0.3,
            &[INTER, HIDDEN],
        );
        put(
            &format!("{p}.mlp.up_proj.weight"),
            INTER,
            HIDDEN,
            0.3,
            &[INTER, HIDDEN],
        );
        put(
            &format!("{p}.mlp.down_proj.weight"),
            HIDDEN,
            INTER,
            1.5,
            &[HIDDEN, INTER],
        );
    }
    for l in 0..LAYERS {
        let p = format!("model.layers.{l}");
        for (name, width) in [
            ("input_layernorm", HIDDEN),
            ("post_attention_layernorm", HIDDEN),
            ("self_attn.q_norm", HEAD_DIM),
            ("self_attn.k_norm", HEAD_DIM),
        ] {
            raw.insert(
                format!("{p}.{name}.weight"),
                tensor(
                    (0..width).map(|i| 1.0 + 0.05 * (i % 5) as f32).collect(),
                    &[width],
                ),
            );
        }
    }
    raw.insert(
        "model.norm.weight".into(),
        tensor(vec![1.0; HIDDEN], &[HIDDEN]),
    );
    raw
}

fn decoder_with(seed: u64, eos: &[i32], overlays: &mut OverlayMap) -> Decoder {
    let mut raw = raw_tensors(seed, |_, _| {});
    Decoder::load(&mut raw, overlays, &config(eos), &Device::Cpu).unwrap()
}

fn decoder(seed: u64, eos: &[i32]) -> Decoder {
    decoder_with(seed, eos, &mut OverlayMap::new())
}

/// A prompt of `len` random embeddings `[1, len, hidden]`.
fn prompt(seed: u64, len: usize) -> Tensor {
    let mut rng = Rng(seed ^ 0xABCD);
    tensor(matrix(&mut rng, len, HIDDEN, 1.0), &[1, len, HIDDEN])
}

fn cold(dec: &Decoder, x: &Tensor, forced: &[i32], max_tokens: usize) -> Decoded {
    dec.decode(x, forced, &[], max_tokens, None).unwrap()
}

/// Seeds whose greedy decode of `prompt(seed, 6)` fills a budget of 48 tokens without falling
/// into a repetition loop (a random tiny model often settles on one repeated token; the tests that
/// need a long, varied output use these). Found once per process.
fn healthy_seeds() -> &'static [u64] {
    static SEEDS: std::sync::OnceLock<Vec<u64>> = std::sync::OnceLock::new();
    SEEDS.get_or_init(|| {
        let seeds: Vec<u64> = (100..400)
            .filter(|&seed| {
                let out = cold(&decoder(seed, &[NO_EOS]), &prompt(seed, 6), &[], 48);
                !out.hit_loop && out.ids.len() == 48
            })
            .take(6)
            .collect();
        assert!(
            seeds.len() >= 3,
            "no tiny model of 300 decodes a varied output: {seeds:?}"
        );
        seeds
    })
}

#[test]
fn the_greedy_decode_is_deterministic_and_fills_the_budget() {
    let seed = healthy_seeds()[0];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let a = cold(&dec, &x, &[], 40);
    let b = cold(&dec, &x, &[], 40);
    assert_eq!(a.ids, b.ids);
    assert_eq!(a.ids.len(), 40);
    assert!(!a.hit_loop);
    assert!(a.ids.iter().all(|&t| (0..VOCAB as i32).contains(&t)));
    let c = cold(&dec, &x, &[], 5);
    assert_eq!(c.ids, a.ids[..5]);
}

#[test]
fn an_end_of_sequence_token_stops_the_decode_and_is_not_emitted() {
    let seed = healthy_seeds()[1];
    let free = cold(&decoder(seed, &[NO_EOS]), &prompt(seed, 6), &[], 30);
    // the first token that did not occur before: ending on it cuts the output right there
    let k = (3..free.ids.len())
        .find(|&k| !free.ids[..k].contains(&free.ids[k]))
        .unwrap();
    let eos = free.ids[k];
    let stopped = cold(&decoder(seed, &[eos]), &prompt(seed, 6), &[], 30);
    assert_eq!(stopped.ids, free.ids[..k]);
    assert!(!stopped.hit_loop && !stopped.cancelled);
    // the same through the verification loop, with the free output as the draft
    let verified = decoder(seed, &[eos])
        .decode(&prompt(seed, 6), &[], &free.ids, 30, None)
        .unwrap();
    assert_eq!(verified.ids, stopped.ids);
}

#[test]
fn the_forced_prefix_is_part_of_the_output_and_the_budget_comes_on_top() {
    let seed = healthy_seeds()[2];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let free = cold(&dec, &x, &[], 24);
    // forcing the first tokens of the free decode must not change the result: the prompt has the
    // forced rows appended, so the caller passes embeddings that include them
    let forced = &free.ids[..4];
    let rows = dec
        .embed_ids(forced)
        .unwrap()
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let x_forced = Tensor::cat(&[&x, &rows], 1).unwrap();
    let got = dec.decode(&x_forced, forced, &[], 20, None).unwrap();
    assert_eq!(got.ids[..4], *forced);
    assert!(got.ids.len() <= 4 + 20);
    let common = got.ids.len().min(free.ids.len());
    assert_eq!(got.ids[..common], free.ids[..common]);
}

/// Mutations of a decode used as verification drafts.
fn drafts(ids: &[i32], rng: &mut Rng) -> Vec<Vec<i32>> {
    let n = ids.len();
    let mut out = vec![
        ids.to_vec(),
        ids[..n / 2].to_vec(),
        ids[n / 3..].to_vec(),
        vec![7; 12],
        (0..20).map(|_| rng.below(VOCAB) as i32).collect(),
    ];
    // one substituted token, one inserted, one deleted, in the middle
    let mut sub = ids.to_vec();
    sub[n / 2] = (sub[n / 2] + 1) % VOCAB as i32;
    out.push(sub);
    let mut ins = ids.to_vec();
    ins.insert(n / 2, 5);
    out.push(ins);
    let mut del = ids.to_vec();
    del.remove(n / 2);
    out.push(del);
    out
}

#[test]
fn the_verification_loop_is_lossless_for_any_draft() {
    for &seed in healthy_seeds() {
        let dec = decoder(seed, &[NO_EOS]);
        let x = prompt(seed, 6);
        let want = cold(&dec, &x, &[], 48);
        let mut rng = Rng(seed);
        for (i, draft) in drafts(&want.ids, &mut rng).iter().enumerate() {
            let got = dec.decode(&x, &[], draft, 48, None).unwrap();
            assert_eq!(got.ids, want.ids, "seed {seed}, draft {i}: {draft:?}");
            assert_eq!(got.hit_loop, want.hit_loop, "seed {seed}, draft {i}");
        }
    }
}

#[test]
fn prompt_lookup_speculation_equals_greedy_decoding() {
    for &seed in healthy_seeds() {
        let dec = decoder(seed, &[NO_EOS]);
        let x = prompt(seed, 6);
        let want = dec.decode(&x, &[], &[], 40, None).unwrap();
        let mut rng = Rng(100 + seed);
        for (i, draft) in drafts(&want.ids, &mut rng).iter().enumerate() {
            // the cursor-guided lookup over (prev, draft): the output is copied from them
            for (prev, tags) in [
                (&[][..], (vec![], vec![])),
                (&want.ids[..], (vec![9, 8], vec![8, 9])),
            ] {
                let got = spec::deliver_speculative(
                    &dec,
                    &x,
                    prev,
                    draft,
                    tags.0.clone(),
                    tags.1.clone(),
                    40,
                )
                .unwrap();
                assert_eq!(got.ids, want.ids, "seed {seed}, draft {i}");
            }
        }
    }
}

#[test]
fn a_repetition_loop_is_trimmed_identically_by_every_path() {
    // tiny models fall into cycles: find seeds whose greedy decode ends in a trimmed loop
    let mut looped = 0;
    for seed in 0..60 {
        let dec = decoder(seed, &[NO_EOS]);
        let x = prompt(seed, 5);
        let want = cold(&dec, &x, &[], 200);
        if !want.hit_loop {
            continue;
        }
        looped += 1;
        let verified = dec.decode(&x, &[], &want.ids, 200, None).unwrap();
        assert_eq!(verified.ids, want.ids, "seed {seed}");
        assert!(verified.hit_loop, "seed {seed}");
        let lookup =
            spec::deliver_speculative(&dec, &x, &want.ids, &want.ids, vec![], vec![], 200).unwrap();
        assert_eq!(lookup.ids, want.ids, "seed {seed}");
        assert!(lookup.hit_loop, "seed {seed}");
    }
    assert!(looped >= 3, "only {looped} of 60 tiny models looped");
}

#[test]
fn a_cancelled_decode_returns_nothing_and_leaves_the_device_usable() {
    let seed = healthy_seeds()[0];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let want = cold(&dec, &x, &[], 40);

    let generation = AtomicU64::new(7);
    let stale = PreviewCancel::new(&generation, 6);
    for draft in [&[][..], &want.ids[..]] {
        let out = dec.decode(&x, &[], draft, 40, Some(stale)).unwrap();
        assert!(out.cancelled && out.ids.is_empty() && !out.hit_loop);
    }
    // a token that is still current does not cancel
    let fresh = PreviewCancel::new(&generation, 7);
    let out = dec.decode(&x, &[], &[], 40, Some(fresh)).unwrap();
    assert!(!out.cancelled);
    assert_eq!(out.ids, want.ids);
}

/// A drafter that bumps the cancellation generation when it is asked for its `k`-th draft and
/// otherwise proposes the free decode (so that the loop is cancelled in the middle of a stream).
struct CancelAt<'a> {
    ids: &'a [i32],
    calls: usize,
    k: usize,
    generation: &'a AtomicU64,
}

impl SpeculativeDrafter<Tensor> for CancelAt<'_> {
    fn propose(
        &mut self,
        out_ids: &[i32],
        _next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        self.calls += 1;
        if self.calls == self.k {
            self.generation.fetch_add(1, Ordering::Release);
        }
        let from = (out_ids.len() + 1).min(self.ids.len());
        Ok(self.ids[from..].iter().copied().take(max_draft).collect())
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        _spec_draft: &[i32],
        _accepted: usize,
        _matched_all: bool,
        _next_tok: i32,
        _verified_hidden: Option<&Tensor>,
    ) -> Result<(), VoiceError> {
        Ok(())
    }
}

#[test]
fn the_verification_loop_observes_a_cancellation_between_passes() {
    let seed = healthy_seeds()[0];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let want = cold(&dec, &x, &[], 40);
    let generation = AtomicU64::new(0);
    let cancel = PreviewCancel::new(&generation, 0);
    let mut arena = dec.lease(Decoder::arena_positions(6, 40)).unwrap();
    let first = dec.prefill(&x, &mut arena).unwrap();
    let mut drafter = CancelAt {
        ids: &want.ids,
        calls: 0,
        k: 2,
        generation: &generation,
    };
    let mut out = Vec::new();
    let outcome = verify_loop(
        &dec,
        &mut drafter,
        first,
        &mut out,
        40,
        &mut arena,
        Some(cancel),
    )
    .unwrap();
    assert!(outcome.cancelled && outcome.stopped);
    // the first pass committed its tokens; the loop stopped before the second one
    assert!(
        !out.is_empty() && out.len() < want.ids.len(),
        "{} of {}",
        out.len(),
        want.ids.len()
    );
    assert_eq!(out[..], want.ids[..out.len()]);
    drop(arena);
    // the pooled arena is reusable: a fresh decode is the cold one
    assert_eq!(cold(&dec, &x, &[], 40).ids, want.ids);
}

/// A drafter that wants the hidden states back and checks their shape.
struct NeedsHidden<'a> {
    ids: &'a [i32],
    seen: Vec<(usize, Vec<usize>)>,
}

impl SpeculativeDrafter<Tensor> for NeedsHidden<'_> {
    fn needs_hidden(&self) -> bool {
        true
    }

    fn propose(
        &mut self,
        out_ids: &[i32],
        _next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let from = (out_ids.len() + 1).min(self.ids.len());
        // half of the proposals are wrong so that both outcomes are exercised
        let mut d: Vec<i32> = self.ids[from..].iter().copied().take(max_draft).collect();
        if out_ids.len() % 2 == 1
            && let Some(last) = d.last_mut()
        {
            *last = (*last + 3) % VOCAB as i32;
        }
        Ok(d)
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        _accepted: usize,
        _matched_all: bool,
        _next_tok: i32,
        verified_hidden: Option<&Tensor>,
    ) -> Result<(), VoiceError> {
        let hidden = verified_hidden.expect("needs_hidden asked for the hidden states");
        self.seen
            .push((spec_draft.len() + 1, hidden.dims().to_vec()));
        Ok(())
    }
}

#[test]
fn a_hidden_state_drafter_gets_the_normed_rows_and_cannot_change_the_output() {
    let seed = healthy_seeds()[1];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let want = cold(&dec, &x, &[], 40);
    let mut arena = dec.lease(Decoder::arena_positions(6, 40)).unwrap();
    let first = dec.prefill(&x, &mut arena).unwrap();
    let mut drafter = NeedsHidden {
        ids: &want.ids,
        seen: Vec::new(),
    };
    let mut out = Vec::new();
    let outcome = verify_loop(&dec, &mut drafter, first, &mut out, 40, &mut arena, None).unwrap();
    assert!(outcome.stopped);
    assert_eq!(out, want.ids);
    assert!(drafter.seen.len() > 3);
    for (valid, dims) in &drafter.seen {
        assert_eq!(dims, &[1, *valid, HIDDEN]);
    }
}

#[test]
fn the_preview_drafter_hands_off_to_plain_decoding_and_the_tail_is_still_greedy() {
    // a draft that is right for a while and then stops matching for good: the drafter gives up
    // (six misses) and the plain loop finishes the decode
    let seed = healthy_seeds()[2];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let want = cold(&dec, &x, &[], 48);
    let mut draft = want.ids[..10].to_vec();
    draft.extend(std::iter::repeat_n(0, 30));
    super::super::probe::start();
    let got = dec.decode(&x, &[], &draft, 48, None).unwrap();
    let probe = super::super::probe::finish();
    assert_eq!(got.ids, want.ids);
    assert!(probe.verify.len() > 1, "the draft needs several passes");
    // the first pass verified seven drafted tokens at once
    assert_eq!(probe.verify[0].anchor, want.ids[0]);
    assert_eq!(probe.verify[0].draft, want.ids[1..8]);
    assert!(probe.verify[0].matched_all);
}

#[test]
fn a_decoder_overlay_equals_the_merged_weights() {
    // `W' = W + (A^T B^T)^T` for a rank-3 overlay on q, an overlay on the gate and two stacked
    // overlays on down: the overlay path of the block against plain dense weights
    let mut rng = Rng(77);
    let q_dim = HEADS * HEAD_DIM;
    let mk = |rng: &mut Rng, n_in: usize, n_out: usize, rank: usize| {
        let a_t = matrix(rng, n_in, rank, 0.4);
        let b_t = matrix(rng, rank, n_out, 0.4);
        (a_t, b_t, rank, n_in, n_out)
    };
    let q = mk(&mut rng, HIDDEN, q_dim, 3);
    let gate = mk(&mut rng, HIDDEN, INTER, 2);
    let down1 = mk(&mut rng, INTER, HIDDEN, 2);
    let down2 = mk(&mut rng, INTER, HIDDEN, 4);
    let overlay =
        |(a_t, b_t, rank, n_in, n_out): &(Vec<f32>, Vec<f32>, usize, usize, usize)| LoraOverlay {
            a_t: tensor(a_t.clone(), &[*n_in, *rank]),
            b_t: tensor(b_t.clone(), &[*rank, *n_out]),
        };
    let delta = |(a_t, b_t, rank, n_in, n_out): &(Vec<f32>, Vec<f32>, usize, usize, usize),
                 out: usize,
                 inp: usize,
                 w: &mut Vec<f32>| {
        // W is [out, in]; delta[o][i] = sum_r A^T[i][r] B^T[r][o]
        assert_eq!((*n_in, *n_out), (inp, out));
        for o in 0..out {
            for i in 0..inp {
                let d: f32 = (0..*rank)
                    .map(|r| a_t[i * rank + r] * b_t[r * n_out + o])
                    .sum();
                w[o * inp + i] += d;
            }
        }
    };

    let mut overlays = OverlayMap::new();
    overlays.insert("model.layers.0.self_attn.q_proj".into(), vec![overlay(&q)]);
    overlays.insert("model.layers.1.mlp.gate_proj".into(), vec![overlay(&gate)]);
    overlays.insert(
        "model.layers.1.mlp.down_proj".into(),
        vec![overlay(&down1), overlay(&down2)],
    );
    let with_overlays = decoder_with(5, &[NO_EOS], &mut overlays);
    assert!(overlays.is_empty(), "every overlay was consumed");

    let mut merged_raw = raw_tensors(5, |name, w| match name {
        "model.layers.0.self_attn.q_proj.weight" => delta(&q, q_dim, HIDDEN, w),
        "model.layers.1.mlp.gate_proj.weight" => delta(&gate, INTER, HIDDEN, w),
        "model.layers.1.mlp.down_proj.weight" => {
            delta(&down1, HIDDEN, INTER, w);
            delta(&down2, HIDDEN, INTER, w);
        }
        _ => {}
    });
    let merged = Decoder::load(
        &mut merged_raw,
        &mut OverlayMap::new(),
        &config(&[NO_EOS]),
        &Device::Cpu,
    )
    .unwrap();
    let plain = decoder(5, &[NO_EOS]);

    let x = prompt(5, 9);
    let logits = |dec: &Decoder| {
        let mut arena = dec.lease(Decoder::arena_positions(9, 4)).unwrap();
        let h = dec.forward(&x, &mut arena).unwrap();
        let (_, seq, _) = h.dims3().unwrap();
        super::fixtures::host(&dec.logits(&h.narrow(1, seq - 1, 1).unwrap()).unwrap())
    };
    let a = logits(&with_overlays);
    let b = logits(&merged);
    let c = logits(&plain);
    let m = super::fixtures::measure(&a, &b);
    assert!(m.max_abs < 2e-4, "overlays vs merged weights: {m:?}");
    // the adapters change the model: the plain logits are clearly different
    let far = super::fixtures::measure(&a, &c);
    assert!(far.max_abs > 20.0 * m.max_abs.max(1e-6), "{far:?} vs {m:?}");
}

#[test]
fn an_overlay_that_does_not_fit_fails_the_load_with_its_name() {
    let mut overlays = OverlayMap::new();
    overlays.insert(
        "model.layers.0.self_attn.k_proj".into(),
        vec![LoraOverlay {
            a_t: tensor(vec![0.0; HIDDEN * 2], &[HIDDEN, 2]),
            b_t: tensor(vec![0.0; 2 * HEADS * HEAD_DIM], &[2, HEADS * HEAD_DIM]),
        }],
    );
    let mut raw = raw_tensors(1, |_, _| {});
    let err = Decoder::load(&mut raw, &mut overlays, &config(&[NO_EOS]), &Device::Cpu)
        .unwrap_err()
        .to_string();
    assert!(err.contains("model.layers.0.self_attn.k_proj"), "{err}");
}

#[test]
fn the_pooled_arena_is_reused_and_grows_for_a_long_request() {
    let seed = healthy_seeds()[0];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let want = cold(&dec, &x, &[], 30);
    // a request bigger than the pooled arena (1,024 positions) grows it
    let big = prompt(41, 1_500);
    let _ = dec.decode(&big, &[], &[], 10, None).unwrap();
    // the arena that grew serves a small request again
    assert_eq!(cold(&dec, &x, &[], 30).ids, want.ids);
    assert_eq!(dec.dtype(), DType::F32);
}

/// The arena that a load builds while the weights are read is the one the first request leases
/// (and gives the same tokens as one that the request builds itself); an arena of another
/// geometry is not pooled.
#[test]
fn a_prebuilt_arena_is_the_pooled_one() {
    let seed = healthy_seeds()[0];
    let x = prompt(seed, 6);
    let cfg = config(&[NO_EOS]);
    let shape = Decoder::arena_shape(&cfg.text, DType::F32);
    let want = cold(&decoder(seed, &[NO_EOS]), &x, &[], 30);

    let dec = decoder(seed, &[NO_EOS]);
    let arena = Decoder::build_arena(shape, &Device::Cpu).unwrap();
    assert_eq!(arena.shape(), shape);
    dec.pool_arena(arena);
    {
        let lease = dec.lease(10).unwrap();
        assert_eq!((lease.shape(), lease.capacity()), (shape, 1_024));
    }
    assert_eq!(cold(&dec, &x, &[], 30).ids, want.ids);

    // an arena of another geometry (another number of layers) is dropped, not pooled
    let dec = decoder(seed, &[NO_EOS]);
    let other = chime_candle::kv::KvShape {
        layers: shape.layers + 1,
        ..shape
    };
    dec.pool_arena(Decoder::build_arena(other, &Device::Cpu).unwrap());
    assert_eq!(dec.lease(10).unwrap().shape(), shape);
    // a second arena does not replace the pooled one
    let dec = decoder(seed, &[NO_EOS]);
    dec.pool_arena(Decoder::build_arena(shape, &Device::Cpu).unwrap());
    dec.pool_arena(Decoder::build_arena(shape, &Device::Cpu).unwrap());
    assert_eq!(cold(&dec, &x, &[], 30).ids, want.ids);
}

#[test]
fn malformed_inputs_are_errors_not_panics() {
    let dec = decoder(50, &[NO_EOS]);
    assert!(dec.embed_ids(&[-1]).is_err());
    assert!(dec.text_embeds(&[]).is_err());
    // audio features of the wrong width
    let feats = Tensor::zeros((3, HIDDEN + 1), DType::F32, &Device::Cpu).unwrap();
    assert!(dec.prompt_embeds(&[1, 2], &feats, &[3], &[]).is_err());
    // ids beyond the table are clamped like the reference engine does
    assert!(dec.embed_ids(&[VOCAB as i32 + 5]).is_ok());
}

#[test]
fn the_budget_of_zero_emits_only_the_forced_prefix() {
    let dec = decoder(60, &[NO_EOS]);
    let x = prompt(60, 5);
    let out = dec.decode(&x, &[4, 5], &[], 0, None).unwrap();
    assert_eq!(out.ids, [4, 5]);
    let out = dec.decode(&x, &[], &[1, 2, 3], 0, None).unwrap();
    assert_eq!(out.ids.len(), 0);
}

/// MLX's `argmax` returns the lowest index among equal maxima, and the greedy rule of the ASR
/// decoder depends on it (an `f16` logit row has ties). The candle device reduction must agree on
/// every device and at every position of the row, also across the thread groups of a long row.
#[test]
fn the_device_argmax_of_equal_logits_is_the_lowest_index() {
    use chime_candle::device::D;
    for device in super::fixtures::devices() {
        let name = super::fixtures::device_name(&device);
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
                // some noise below the maximum so that the reduction has real work to do
                let mut rng = Rng(ties[0] as u64);
                for v in &mut row {
                    *v += rng.uniform();
                }
                for &t in &ties {
                    row[t] = 20.5; // exactly representable in f16
                }
                let logits = Tensor::from_vec(row, (1, 1, n), &Device::Cpu)
                    .unwrap()
                    .to_dtype(dtype)
                    .unwrap()
                    .to_device(&device)
                    .unwrap();
                let got = logits
                    .argmax(D::Minus1)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<u32>()
                    .unwrap();
                assert_eq!(got, [ties[0] as u32], "{name} {dtype:?} ties {ties:?}");
            }
        }
    }
}

#[test]
fn a_budget_beyond_the_reservation_grows_the_arena_instead_of_failing() {
    // the reservation is capped (a hint), the decode itself runs as long as it is allowed to
    assert_eq!(
        Decoder::arena_positions(10, usize::MAX),
        10 + 1024 + crate::spec_decode::SPEC_VERIFY_LEN
    );
    let seed = healthy_seeds()[0];
    let dec = decoder(seed, &[NO_EOS]);
    let x = prompt(seed, 6);
    let b = dec.decode(&x, &[], &[], usize::MAX, None).unwrap();
    assert_eq!(b.ids, cold(&dec, &x, &[], 5_000).ids);

    // steps beyond the 1,024 pooled positions grow the arena; the next token is the one a big
    // arena gives, and the arena that grew goes back to the pool
    let tokens: Vec<i32> = (0..1_100).map(|i| (i * 7 % VOCAB as i32).max(1)).collect();
    let run = |positions: usize| {
        let mut arena = dec.lease(positions).unwrap();
        let mut tok = dec.prefill(&x, &mut arena).unwrap();
        for &t in &tokens {
            tok = dec.step_token(t, &mut arena).unwrap();
        }
        (tok, arena.capacity())
    };
    let (grown_tok, grown_cap) = run(16);
    assert!(grown_cap > 1_100, "the arena grew to {grown_cap}");
    let (big_tok, _) = run(4_000);
    assert_eq!(grown_tok, big_tok);
    // the pool keeps the bigger arena and a small request still decodes the same ids
    assert_eq!(cold(&dec, &x, &[], 30).ids, b.ids[..30.min(b.ids.len())]);
}

#[test]
fn a_pack_with_a_missing_or_misshaped_tensor_is_an_invalid_pack_error() {
    let load = |raw: &mut RawTensors, cfg: &VoiceModelConfig| {
        Decoder::load(raw, &mut OverlayMap::new(), cfg, &Device::Cpu)
            .unwrap_err()
            .to_string()
    };
    for key in [
        "model.embed_tokens.weight",
        "model.norm.weight",
        "model.layers.1.mlp.down_proj.weight",
        "model.layers.0.self_attn.q_norm.weight",
        "model.layers.1.input_layernorm.weight",
    ] {
        let mut raw = raw_tensors(1, |_, _| {});
        raw.remove(key);
        let err = load(&mut raw, &config(&[NO_EOS]));
        assert!(err.contains("invalid voice model pack"), "{key}: {err}");
        // the error names the tensor or its layer
        let layer_or_key = key.rsplit_once('.').unwrap().0;
        assert!(
            err.contains(layer_or_key)
                || err.contains(key.rsplit_once('.').unwrap().0.rsplit_once('.').unwrap().0),
            "{key}: {err}"
        );
    }
    // a vocabulary that disagrees with the configuration
    let mut raw = raw_tensors(1, |_, _| {});
    let mut cfg = config(&[NO_EOS]);
    cfg.text.vocab_size += 1;
    let err = load(&mut raw, &cfg);
    assert!(err.contains("model.embed_tokens"), "{err}");
    // a degenerate configuration
    let mut raw = raw_tensors(1, |_, _| {});
    let mut cfg = config(&[NO_EOS]);
    cfg.text.num_key_value_heads = 3; // 4 query heads are not a multiple of 3
    assert!(load(&mut raw, &cfg).contains("multiple"));
    let mut cfg = config(&[NO_EOS]);
    cfg.text.num_hidden_layers = 0;
    let mut raw = raw_tensors(1, |_, _| {});
    assert!(load(&mut raw, &cfg).contains("positive"));
}

/// What the child of `a_hostile_layer_count_is_an_error_at_once` is told: the layer count.
const HOSTILE_LAYERS: &str = "CHIME_VOICE_HOSTILE_LAYERS";

/// The child: a load of the decoder of a file of `LAYERS` layers whose configuration says another
/// count (nothing in the normal run of the test binary).
#[test]
fn child_loads_the_decoder_with_a_hostile_layer_count() {
    let Some(count) = chime_candle::hostile::child_value(HOSTILE_LAYERS) else {
        return;
    };
    let layers: usize = count.parse().unwrap();
    let mut cfg = config(&[NO_EOS]);
    cfg.text.num_hidden_layers = layers;
    let mut raw = raw_tensors(1, |_, _| {});
    let started = std::time::Instant::now();
    let err = Decoder::load(&mut raw, &mut OverlayMap::new(), &cfg, &Device::Cpu)
        .unwrap_err()
        .to_string();
    // the first layer that the file lacks, not a count that the file does not back
    assert!(err.contains(&format!("model.layers.{LAYERS}")), "{err}");
    eprintln!(
        "HOSTILE {layers} layers: `{err}` in {:?}",
        started.elapsed()
    );
}

/// The layer count of `voice_config.json` is what a hostile pack says it is: the decoder's load
/// with 50 million, 10^9 or `usize::MAX` layers is the error of the first layer that the file
/// lacks, at once and with the memory of the file, like the MLX decoder's (it built four keys for
/// every counted layer before it looked at the first: 2 GB a second, until a daemon killed the
/// worker). The load runs in a child that is killed past 1 GiB or 20 s.
#[test]
fn a_hostile_layer_count_is_an_error_at_once() {
    for count in ["50000000", "1000000000", &usize::MAX.to_string()] {
        let run = chime_candle::hostile::run_test(
            "candle::tests::synthetic::child_loads_the_decoder_with_a_hostile_layer_count",
            &[(HOSTILE_LAYERS, count)],
            chime_candle::hostile::Limits {
                rss_mib: 1024,
                time: std::time::Duration::from_secs(20),
            },
        );
        eprintln!("decoder, {count} layers: {run}");
        assert!(run.passed(), "{count} layers: {run}");
    }
}

/// The engine of the candle backend moves between threads and is shared behind a lock, like the
/// MLX one (`chime-ffi` keeps its engine in a `Mutex` inside a handle the host may call from any
/// thread): the device must be `Send` and `Sync`, its audio cache and the engine `Send`.
#[test]
fn the_engine_of_the_candle_backend_can_move_between_threads() {
    fn send<T: Send>() {}
    fn sync<T: Sync>() {}
    send::<CandleAsrDevice>();
    sync::<CandleAsrDevice>();
    send::<CandleAudioCache>();
    send::<AsrEngine<CandleBackend>>();
}
