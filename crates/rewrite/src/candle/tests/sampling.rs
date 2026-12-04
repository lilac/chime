//! Next-token selection: the greedy tie rule, the host sampler and the `rewrite_sampler` dump.

use chime_candle::device::{self, DType, Tensor};

use super::{Rng, read_golden, read_json, tiny_devices, voice_golden_dir};
use crate::{SamplingConfig, candle::sample, sample_from_host_logits};

#[test]
fn greedy_takes_the_lowest_index_among_equal_maxima() {
    let mut rng = Rng::new(4);
    for device in tiny_devices() {
        for (vocab, ties) in [
            (1000usize, vec![17usize, 400, 999]),
            (151_936, vec![3, 70_000, 151_935]),
            (151_936, vec![151_935, 151_934]),
            (64, vec![0, 63]),
        ] {
            let mut logits: Vec<f32> = rng.vec(vocab, 1.0);
            for &i in &ties {
                logits[i] = 50.0;
            }
            let t = Tensor::from_vec(logits.clone(), vocab, &device).unwrap();
            let mut rng_state = 1u64;
            let got = sample::next_token(&t, &SamplingConfig::greedy(), &mut rng_state).unwrap();
            assert_eq!(
                got as usize,
                *ties.iter().min().unwrap(),
                "{} vocab {vocab}",
                device::name(&device)
            );
            assert_eq!(rng_state, 1, "greedy does not consume the RNG");
            // The rule also holds for the half-precision logits of the bf16 engine.
            let t16 = t.to_dtype(DType::BF16).unwrap();
            let got = sample::next_token(&t16, &SamplingConfig::greedy(), &mut rng_state).unwrap();
            assert_eq!(got as usize, *ties.iter().min().unwrap());
        }
    }
}

#[test]
fn sampled_tokens_come_from_the_shared_host_sampler() {
    let mut rng = Rng::new(8);
    for device in tiny_devices() {
        let vals: Vec<f32> = rng.vec(5000, 3.0);
        let t = Tensor::from_vec(vals.clone(), vals.len(), &device).unwrap();
        for sampling in [
            SamplingConfig::default(),
            SamplingConfig {
                temperature: 1.0,
                top_p: 0.9,
                seed: 7,
                max_tokens: None,
            },
            SamplingConfig {
                temperature: 0.7,
                top_p: 0.5,
                seed: 42,
                max_tokens: None,
            },
        ] {
            let (mut a, mut b) = (sampling.seed, sampling.seed);
            for _ in 0..16 {
                let got = sample::next_token(&t, &sampling, &mut a).unwrap();
                let want = sample_from_host_logits(&vals, &sampling, &mut b);
                assert_eq!(got, want);
                assert_eq!(a, b);
            }
        }
    }
}

/// `rewrite_sampler.{json,safetensors}`: the product's sampler draws, bit for bit.
#[test]
fn r1_the_sampler_dump_is_reproduced_bit_for_bit() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let dir = golden.join("real_engine");
    let json = read_json(&dir.join("rewrite_sampler.json"));
    let tensors = read_golden(&dir.join("rewrite_sampler.safetensors"));
    let mut checked = 0;
    for (case, spec) in json["cases"].as_object().unwrap() {
        let (li, _) = case.split_once('.').unwrap();
        let (_, logits) = &tensors[li];
        let sampling = SamplingConfig {
            temperature: spec["temperature"].as_f64().unwrap() as f32,
            top_p: spec["top_p"].as_f64().unwrap() as f32,
            seed: spec["seed"].as_u64().unwrap(),
            max_tokens: None,
        };
        let want: Vec<u32> = spec["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t.as_u64().unwrap() as u32)
            .collect();
        for device in tiny_devices() {
            let t = Tensor::from_vec(logits.clone(), logits.len(), &device).unwrap();
            let mut state = if sampling.seed == 0 {
                0x9e37_79b9_7f4a_7c15
            } else {
                sampling.seed
            };
            let got: Vec<u32> = (0..want.len())
                .map(|_| sample::next_token(&t, &sampling, &mut state).unwrap())
                .collect();
            assert_eq!(got, want, "{case} on {}", device::name(&device));
        }
        checked += 1;
    }
    assert_eq!(checked, 10);
}
