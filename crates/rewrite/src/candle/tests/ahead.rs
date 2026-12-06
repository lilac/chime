//! The step that runs ahead of the host (`ahead.rs`, WS-O7B): a greedy decode through
//! `forward_tokens` / `sample_next` launches the step after the one it was asked for before the
//! host has the token that the step consumes. The logits and the tokens are the sequential
//! decode's, bit for bit; a token that is not the one the step consumed, several tokens, a sampled
//! request and a decode that is dropped half way leave nothing behind.
//!
//! Every test runs on the CPU (where the protocol is the same without overlap) and on the GPU, over
//! the four tiny packs of `reference.rs` (dense and 4-bit, tied and not, with and without the
//! adapter).

use chime_candle::device;
use tempfile::tempdir;

use super::{
    Rng, host,
    reference::{SPECS, ids, to_i32, write_tiny_pack},
    tiny_devices,
};
use crate::{
    ChatLm, SamplingConfig,
    candle::{lm::CandleChatLm, sample},
};

/// The greedy decode of `steps` tokens after `prompt`, the way the generation loop of `model.rs`
/// makes it (`sample_next`, then `forward_tokens` of the token), with the logits of every step.
fn through_the_seam(
    lm: &CandleChatLm,
    prompt: &[u32],
    steps: usize,
    expect_ahead: bool,
) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut kv = lm.new_kv();
    // the protocol is tested on the CPU as well, where it does not run by itself
    kv.force_ahead = expect_ahead;
    let mut logits = lm.forward_tokens(&to_i32(prompt), &mut kv).unwrap();
    let (mut tokens, mut rows) = (Vec::new(), Vec::new());
    let mut rng = 0u64;
    for step in 0..steps {
        rows.push(host(&logits));
        let token = lm
            .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
            .unwrap();
        tokens.push(token);
        if step + 1 < steps {
            logits = lm
                .forward_tokens(&[i32::try_from(token).unwrap()], &mut kv)
                .unwrap();
            // from the first decode step on a step is in flight ahead of the host
            assert_eq!(
                kv.ahead.is_some(),
                expect_ahead,
                "step {step}: a step runs ahead"
            );
            // the host's length of the cache is the prompt and the tokens it fed
            assert_eq!(kv.len(), prompt.len() + step + 1, "step {step}");
        }
    }
    (tokens, rows)
}

/// The same decode with no step ahead: the token is taken from the logits by the plain tensor path
/// (which does not tell `forward_tokens` that the sampling is greedy).
fn sequentially(lm: &CandleChatLm, prompt: &[u32], steps: usize) -> (Vec<u32>, Vec<Vec<f32>>) {
    let mut kv = lm.new_kv();
    let mut logits = lm.forward_tokens(&to_i32(prompt), &mut kv).unwrap();
    let (mut tokens, mut rows) = (Vec::new(), Vec::new());
    for step in 0..steps {
        rows.push(host(&logits));
        let token = sample::next_token(&logits, &SamplingConfig::greedy(), &mut 0).unwrap();
        tokens.push(token);
        if step + 1 < steps {
            logits = lm
                .forward_tokens(&[i32::try_from(token).unwrap()], &mut kv)
                .unwrap();
            assert!(kv.ahead.is_none(), "step {step}: nothing runs ahead");
        }
    }
    (tokens, rows)
}

#[test]
fn greedy_decoding_with_a_step_ahead_equals_the_sequential_decoding_bit_for_bit() {
    for (n, spec) in SPECS.into_iter().enumerate() {
        let dir = tempdir().unwrap();
        let cfg = write_tiny_pack(dir.path(), spec, 7 + n as u64);
        let prompt = ids(&mut Rng::new(11 + n as u64), 9);
        for device in tiny_devices() {
            let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
            let want = sequentially(&lm, &prompt, 40);
            let got = through_the_seam(&lm, &prompt, 40, true);
            let name = device::name(&device);
            assert_eq!(got.0, want.0, "{spec:?} on {name}: the tokens");
            for (step, (a, b)) in got.1.iter().zip(&want.1).enumerate() {
                assert_eq!(a, b, "{spec:?} on {name}: the logits of step {step}");
            }
        }
    }
}

/// A host that feeds back another token than the one it sampled, or several tokens at once, gets
/// the logits of that input: the step that ran ahead is rewound and not used. A second cache that
/// never sees `sample_next` (so that nothing runs ahead in it) is fed the same tokens: the logits
/// and the length of the cache agree after every call.
#[test]
fn a_token_that_is_not_the_one_the_step_consumed_discards_the_step() {
    let spec = SPECS[1];
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), spec, 5);
    let prompt = ids(&mut Rng::new(2), 9);
    for device in tiny_devices() {
        let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let name = device::name(&device);
        // the host's feed diverges from its samples at step `at`
        for (at, input) in [
            (0usize, vec![3i32]),
            (1, vec![3]),
            (2, vec![7]),
            (3, vec![4, 9]),
            (4, vec![1, 2, 3]),
        ] {
            let (mut kv, mut kv_plain) = (lm.new_kv(), lm.new_kv());
            kv.force_ahead = true;
            let mut logits = lm.forward_tokens(&to_i32(&prompt), &mut kv).unwrap();
            lm.forward_tokens(&to_i32(&prompt), &mut kv_plain).unwrap();
            let mut rng = 0u64;
            let mut saw_discard = false;
            for step in 0..8 {
                let token = lm
                    .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                    .unwrap();
                let feed = if step == at {
                    input.clone()
                } else {
                    vec![i32::try_from(token).unwrap()]
                };
                let ahead_before = kv.ahead.is_some();
                logits = lm.forward_tokens(&feed, &mut kv).unwrap();
                let plain = lm.forward_tokens(&feed, &mut kv_plain).unwrap();
                saw_discard |= step == at && ahead_before;
                assert_eq!(
                    host(&logits),
                    host(&plain),
                    "{name}: diverging at {at} with {input:?}, step {step}: the logits"
                );
                assert_eq!(
                    kv.len(),
                    kv_plain.len(),
                    "{name}: diverging at {at}, step {step}: the cache"
                );
            }
            // a step ahead was discarded where the host did not feed back its sample
            assert!(
                at == 0 || saw_discard,
                "{name}: diverging at {at}: nothing was in flight"
            );
        }
    }
}

/// A sampled request never launches a step; its tokens are the host sampler's.
#[test]
fn a_sampled_request_launches_nothing() {
    let spec = SPECS[0];
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), spec, 4);
    let prompt = ids(&mut Rng::new(8), 7);
    let sampling = SamplingConfig {
        temperature: 0.8,
        top_p: 0.9,
        seed: 31,
        max_tokens: None,
    };
    for device in tiny_devices() {
        let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let (mut kv, mut kv_ref) = (lm.new_kv(), lm.new_kv());
        let mut logits = lm.forward_tokens(&to_i32(&prompt), &mut kv).unwrap();
        let mut logits_ref = lm.forward_tokens(&to_i32(&prompt), &mut kv_ref).unwrap();
        let (mut state, mut state_ref) = (sampling.seed, sampling.seed);
        for step in 0..20 {
            let token = lm.sample_next(&logits, &sampling, &mut state).unwrap();
            let want = sample::next_token(&logits_ref, &sampling, &mut state_ref).unwrap();
            assert_eq!(token, want, "step {step}");
            assert_eq!(state, state_ref);
            let t = i32::try_from(token).unwrap();
            logits = lm.forward_tokens(&[t], &mut kv).unwrap();
            logits_ref = lm.forward_tokens(&[t], &mut kv_ref).unwrap();
            assert!(kv.ahead.is_none(), "step {step}: no step runs ahead");
            assert_eq!(host(&logits), host(&logits_ref));
        }
    }
}

/// `sample_next` answers the same for the same logits however often it is asked and in whatever
/// mode, and a decode that is dropped with a step in flight leaves the engine as it was.
#[test]
fn sampling_the_same_logits_again_and_dropping_a_decode_in_flight_are_harmless() {
    let spec = SPECS[1];
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), spec, 9);
    let prompt = ids(&mut Rng::new(3), 8);
    for device in tiny_devices() {
        let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let want = sequentially(&lm, &prompt, 12);
        for stop_at in [0usize, 1, 2, 5, 11] {
            // a decode that stops at `stop_at` with its step in flight, and is dropped
            let mut kv = lm.new_kv();
            kv.force_ahead = true;
            let mut logits = lm.forward_tokens(&to_i32(&prompt), &mut kv).unwrap();
            let mut rng = 0u64;
            for step in 0..=stop_at {
                let a = lm
                    .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                    .unwrap();
                let b = lm
                    .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                    .unwrap();
                assert_eq!((a, b), (want.0[step], want.0[step]), "step {step}");
                if step < stop_at {
                    logits = lm
                        .forward_tokens(&[i32::try_from(a).unwrap()], &mut kv)
                        .unwrap();
                }
            }
            drop(kv);
            // the engine is as it was: a whole decode is the sequential one
            let again = through_the_seam(&lm, &prompt, 12, true);
            assert_eq!(again.0, want.0, "after a decode dropped at {stop_at}");
        }
    }
}

/// By itself the step runs ahead on a GPU only: on the CPU nothing is launched before the host
/// asks (it would run at once, and the step beyond the end of the generation would be waste), and
/// the decode is the same.
#[test]
fn the_step_runs_ahead_by_itself_on_a_gpu_only() {
    let spec = SPECS[1];
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), spec, 6);
    let prompt = ids(&mut Rng::new(5), 9);
    for device in tiny_devices() {
        let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let want = sequentially(&lm, &prompt, 16);
        let mut kv = lm.new_kv();
        let mut logits = lm.forward_tokens(&to_i32(&prompt), &mut kv).unwrap();
        let mut rng = 0u64;
        let mut tokens = Vec::new();
        for step in 0..16 {
            let token = lm
                .sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
                .unwrap();
            tokens.push(token);
            if step + 1 < 16 {
                logits = lm
                    .forward_tokens(&[i32::try_from(token).unwrap()], &mut kv)
                    .unwrap();
                assert_eq!(
                    kv.ahead.is_some(),
                    device.is_metal(),
                    "{}: step {step}",
                    device::name(&device)
                );
            }
        }
        assert_eq!(tokens, want.0, "{}", device::name(&device));
    }
}
