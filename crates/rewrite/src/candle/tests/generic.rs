//! The generic generation tests of `model.rs` (`synthetic_tiny_qwen3_streams_and_cancels`,
//! `sharded_safetensors_and_tokenizer_json_load_end_to_end`) on the candle engine, over a
//! zero-weight pack of the same shape. The builders of the originals are private to `model.rs`,
//! which the shared-logic steward owns: the one-line `on_candle` arm that the doc comment of its
//! `backend_tests!` macro shows would make these copies redundant.

use std::{collections::HashMap, fs, path::Path};

use chime_candle::CandleBackend;
use chime_nn::build_gpt2_byte_encoder;
use serde_json::Value;
use tempfile::tempdir;

use super::{Pack, apply_device_request};
use crate::{EosTokenIds, Qwen3Config, Qwen3RewriteModel, RewriteError, SamplingConfig};

fn write_zero_tokenizer(dir: &Path, use_tokenizer_json: bool) -> (u32, u32) {
    let enc = build_gpt2_byte_encoder();
    let mut vocab: HashMap<String, u32> = HashMap::new();
    for (i, &ch) in enc.iter().enumerate() {
        vocab.insert(ch.to_string(), u32::try_from(i).unwrap());
    }
    let (im_start, im_end, endoftext, think_start, think_end) = (256u32, 257u32, 258u32, 259, 260);
    for (tok, id) in [
        ("<|im_start|>", im_start),
        ("<|im_end|>", im_end),
        ("<|endoftext|>", endoftext),
        ("<think>", think_start),
        ("</think>", think_end),
    ] {
        vocab.insert(tok.into(), id);
    }
    if use_tokenizer_json {
        let tok = serde_json::json!({
            "model": { "type": "BPE", "vocab": vocab, "merges": [] },
            "added_tokens": [
                { "id": im_start, "content": "<|im_start|>", "special": true },
                { "id": im_end, "content": "<|im_end|>", "special": true },
                { "id": endoftext, "content": "<|endoftext|>", "special": true },
                { "id": think_start, "content": "<think>", "special": true },
                { "id": think_end, "content": "</think>", "special": true }
            ]
        });
        fs::write(
            dir.join("tokenizer.json"),
            serde_json::to_string(&tok).unwrap(),
        )
        .unwrap();
    } else {
        fs::write(
            dir.join("vocab.json"),
            serde_json::to_string(&vocab).unwrap(),
        )
        .unwrap();
        fs::write(dir.join("merges.txt"), "#version: 0.2\n").unwrap();
    }
    (im_end, endoftext)
}

/// The tiny model of `model.rs`: zero projections, so the logits are `lm_head(norm(embed(token)))`
/// of a hand-made embedding that spells `OK!` and then `<|im_end|>`.
fn write_zero_pack(dir: &Path, sharded: bool, use_tokenizer_json: bool) {
    let (im_end, endoftext) = write_zero_tokenizer(dir, use_tokenizer_json);
    let cfg = Qwen3Config {
        hidden_size: 16,
        intermediate_size: 32,
        num_hidden_layers: 2,
        num_attention_heads: 2,
        num_key_value_heads: 1,
        head_dim: Some(8),
        vocab_size: 264,
        rms_norm_eps: 1e-6,
        rope_theta: 1_000_000.0,
        tie_word_embeddings: false,
        eos_token_id: Some(EosTokenIds::Multiple(vec![im_end, endoftext])),
        quantization: None,
        quantization_config: None,
    };
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let (vocab, d) = (cfg.vocab_size, cfg.hidden_size);
    let (ff, heads, kv, hd) = (cfg.intermediate_size, 2usize, 1usize, 8usize);

    let (tok_o, tok_k, tok_excl, nl) = (
        usize::from(b'O'),
        usize::from(b'K'),
        usize::from(b'!'),
        usize::from(b'\n'),
    );
    let mut embed = vec![0.0f32; vocab * d];
    for id in 0..vocab {
        embed[id * d + (id % d)] = 1.0;
    }
    for row in [nl, tok_o, tok_k, tok_excl] {
        embed[row * d..(row + 1) * d].fill(0.0);
    }
    embed[nl * d] = 1.0;
    embed[tok_o * d + 1] = 1.0;
    embed[tok_k * d + 2] = 1.0;
    embed[tok_excl * d + 3] = 1.0;
    let mut lm_head = vec![0.0f32; vocab * d];
    lm_head[tok_o * d] = 8.0;
    lm_head[tok_k * d + 1] = 8.0;
    lm_head[tok_excl * d + 2] = 8.0;
    lm_head[(im_end as usize) * d + 3] = 8.0;

    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = vec![
        ("model.embed_tokens.weight".into(), vec![vocab, d], embed),
        ("model.norm.weight".into(), vec![d], vec![1.0; d]),
        ("lm_head.weight".into(), vec![vocab, d], lm_head),
    ];
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        for (name, shape) in [
            ("input_layernorm.weight", vec![d]),
            ("post_attention_layernorm.weight", vec![d]),
            ("self_attn.q_norm.weight", vec![hd]),
            ("self_attn.k_norm.weight", vec![hd]),
        ] {
            let n = shape[0];
            tensors.push((format!("{p}.{name}"), shape, vec![1.0; n]));
        }
        for (name, shape) in [
            ("self_attn.q_proj.weight", vec![heads * hd, d]),
            ("self_attn.k_proj.weight", vec![kv * hd, d]),
            ("self_attn.v_proj.weight", vec![kv * hd, d]),
            ("self_attn.o_proj.weight", vec![d, d]),
            ("mlp.gate_proj.weight", vec![ff, d]),
            ("mlp.up_proj.weight", vec![ff, d]),
            ("mlp.down_proj.weight", vec![d, ff]),
        ] {
            let n = shape.iter().product();
            tensors.push((format!("{p}.{name}"), shape, vec![0.0; n]));
        }
    }
    let save = |path: &Path, keep: &dyn Fn(&str) -> bool| {
        let mut pack = Pack::default();
        for (name, shape, data) in &tensors {
            if keep(name) {
                pack.f32(name, shape, data);
            }
        }
        pack.save(path);
    };
    if sharded {
        let second = |n: &str| n.starts_with("model.layers.1") || n == "lm_head.weight";
        save(&dir.join("model-00001-of-00002.safetensors"), &|n| {
            !second(n)
        });
        save(&dir.join("model-00002-of-00002.safetensors"), &second);
        let map: serde_json::Map<String, Value> = tensors
            .iter()
            .map(|(n, _, _)| {
                let shard = if second(n) { 2 } else { 1 };
                (
                    n.clone(),
                    Value::String(format!("model-0000{shard}-of-00002.safetensors")),
                )
            })
            .collect();
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_string(&serde_json::json!({ "weight_map": map })).unwrap(),
        )
        .unwrap();
    } else {
        save(&dir.join("model.safetensors"), &|_| true);
    }
}

#[test]
fn synthetic_tiny_qwen3_streams_and_cancels() {
    let tmp = tempdir().unwrap();
    write_zero_pack(tmp.path(), false, false);
    apply_device_request();
    let model = Qwen3RewriteModel::<CandleBackend>::load(tmp.path()).unwrap();

    // 1. Streaming greedy decode produces exact deterministic output `OK!`.
    let mut streamed = String::new();
    let mut delta_calls = 0usize;
    let res = model
        .generate_stream(
            "rough draft",
            "polish this",
            &[],
            &SamplingConfig::greedy(),
            |chunk| {
                streamed.push_str(chunk);
                delta_calls += 1;
                true
            },
        )
        .unwrap();
    assert_eq!(streamed, "OK!");
    assert_eq!(res.final_text, "OK!");
    assert_eq!(res.tokens_generated, 3);
    assert_eq!(delta_calls, 3);
    assert!(!res.stopped_by_repetition_guard);

    // 2. Immediate cancellation when the streaming callback returns `false`.
    let mut cancel_seen = String::new();
    let cancelled = model.generate_stream(
        "rough draft",
        "polish this",
        &[],
        &SamplingConfig::greedy(),
        |chunk| {
            cancel_seen.push_str(chunk);
            false
        },
    );
    assert!(matches!(cancelled, Err(RewriteError::Cancelled)));
    assert_eq!(cancel_seen, "O");

    // 3. Low-temperature top-p sampling also succeeds cleanly.
    let sampled = model.generate_stream(
        "rough draft",
        "polish this",
        &[],
        &SamplingConfig {
            temperature: 0.2,
            top_p: 0.9,
            seed: 7,
            max_tokens: Some(8),
        },
        |_| true,
    );
    assert!(
        sampled.is_ok(),
        "sampled decode failed: {:?}",
        sampled.err()
    );
}

#[test]
fn sharded_safetensors_and_tokenizer_json_load_end_to_end() {
    let tmp = tempdir().unwrap();
    write_zero_pack(tmp.path(), true, true);
    apply_device_request();
    let model = Qwen3RewriteModel::<CandleBackend>::load(tmp.path()).unwrap();
    let res = model
        .generate_stream("hello", "rewrite", &[], &SamplingConfig::greedy(), |_| true)
        .unwrap();
    assert_eq!(res.final_text, "OK!");
}
