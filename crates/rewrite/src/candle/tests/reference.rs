//! A random tiny pack and an independent `f64` reference decoder: the numerical test of the
//! engine without any fixture.

use std::{collections::HashMap, fs, path::Path};

use chime_candle::{
    device::{self, DType, Device, Tensor},
    embedding::Embedding,
    loader,
    ops::fused_attention,
    quant::{AffineQTensor, Linear, QuantSpec},
};
use tempfile::tempdir;

use super::{Pack, Rng, gpu, host, logit_tolerance, read_json, tiny_devices};
use crate::{
    ChatLm, Qwen3Config, RewriteError, RewriteQuantConfig,
    candle::{lm::CandleChatLm, sample},
};

const HIDDEN: usize = 128;
const INTERMEDIATE: usize = 256;
const LAYERS: usize = 2;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
/// A head size that the kit's one-dispatch decode attention covers (64 and 128 are the sizes of its
/// kernel): the tests of the engine run its decode steps through it on a GPU.
const HEAD_DIM: usize = 64;
const VOCAB: usize = 160;
const RANK: usize = 4;
const THETA: f32 = 10_000.0;

#[derive(Clone, Copy, Debug)]
pub(super) struct PackSpec {
    /// 4-bit g64 projections and an 8-bit g64 embedding (else dense F32).
    pub(super) quantized: bool,
    /// No `lm_head.weight`: the embedding is the head.
    pub(super) tied: bool,
    /// A rank-4 adapter on `q`, `v`, `o`, `down` (`alpha / rank = 2`).
    pub(super) lora: bool,
}

pub(super) const SPECS: [PackSpec; 4] = [
    PackSpec {
        quantized: true,
        tied: true,
        lora: false,
    },
    PackSpec {
        quantized: true,
        tied: true,
        lora: true,
    },
    PackSpec {
        quantized: false,
        tied: false,
        lora: false,
    },
    PackSpec {
        quantized: false,
        tied: true,
        lora: true,
    },
];

fn tiny_config(spec: PackSpec) -> Qwen3Config {
    Qwen3Config {
        hidden_size: HIDDEN,
        intermediate_size: INTERMEDIATE,
        num_hidden_layers: LAYERS,
        num_attention_heads: HEADS,
        num_key_value_heads: KV_HEADS,
        head_dim: Some(HEAD_DIM),
        vocab_size: VOCAB,
        rms_norm_eps: 1e-6,
        rope_theta: THETA,
        tie_word_embeddings: spec.tied,
        eos_token_id: None,
        quantization: spec.quantized.then_some(RewriteQuantConfig {
            group_size: 64,
            bits: 4,
            embed_bits: Some(8),
            embed_group_size: None,
        }),
        quantization_config: None,
    }
}

/// `(name, out, in)` of the seven projections of a layer.
fn projections() -> [(&'static str, usize, usize); 7] {
    [
        ("self_attn.q_proj", HEADS * HEAD_DIM, HIDDEN),
        ("self_attn.k_proj", KV_HEADS * HEAD_DIM, HIDDEN),
        ("self_attn.v_proj", KV_HEADS * HEAD_DIM, HIDDEN),
        ("self_attn.o_proj", HIDDEN, HEADS * HEAD_DIM),
        ("mlp.gate_proj", INTERMEDIATE, HIDDEN),
        ("mlp.up_proj", INTERMEDIATE, HIDDEN),
        ("mlp.down_proj", HIDDEN, INTERMEDIATE),
    ]
}

/// Writes `config.json`, `model.safetensors` and, with `spec.lora`, `rewrite_lora.safetensors`
/// plus its config into `dir`.
pub(super) fn write_tiny_pack(dir: &Path, spec: PackSpec, seed: u64) -> Qwen3Config {
    let cfg = tiny_config(spec);
    fs::write(
        dir.join("config.json"),
        serde_json::to_string_pretty(&cfg).unwrap(),
    )
    .unwrap();
    let mut rng = Rng::new(seed);
    let layer_q = QuantSpec::new(4, 64);
    let embed_q = QuantSpec::new(8, 64);
    let mut pack = Pack::default();

    let table = |pack: &mut Pack, rng: &mut Rng, prefix: &str, n: usize, k: usize| {
        let w = rng.vec(n * k, 0.5);
        if spec.quantized {
            pack.quantized(prefix, &w, n, k, embed_q);
        } else {
            pack.f32(&format!("{prefix}.weight"), &[n, k], &w);
        }
    };
    table(&mut pack, &mut rng, "model.embed_tokens", VOCAB, HIDDEN);
    if !spec.tied {
        table(&mut pack, &mut rng, "lm_head", VOCAB, HIDDEN);
    }
    let norm = |pack: &mut Pack, rng: &mut Rng, name: &str, n: usize| {
        let w: Vec<f32> = rng.vec(n, 0.1).into_iter().map(|x| 1.0 + x).collect();
        pack.bf16(name, &[n], &w);
    };
    norm(&mut pack, &mut rng, "model.norm.weight", HIDDEN);
    for layer in 0..LAYERS {
        let p = format!("model.layers.{layer}");
        norm(
            &mut pack,
            &mut rng,
            &format!("{p}.input_layernorm.weight"),
            HIDDEN,
        );
        norm(
            &mut pack,
            &mut rng,
            &format!("{p}.post_attention_layernorm.weight"),
            HIDDEN,
        );
        norm(
            &mut pack,
            &mut rng,
            &format!("{p}.self_attn.q_norm.weight"),
            HEAD_DIM,
        );
        norm(
            &mut pack,
            &mut rng,
            &format!("{p}.self_attn.k_norm.weight"),
            HEAD_DIM,
        );
        for (name, n, k) in projections() {
            let w = rng.vec(n * k, 1.0 / (k as f32).sqrt());
            if spec.quantized {
                pack.quantized(&format!("{p}.{name}"), &w, n, k, layer_q);
            } else {
                pack.f32(&format!("{p}.{name}.weight"), &[n, k], &w);
            }
        }
    }
    pack.save(&dir.join("model.safetensors"));

    if spec.lora {
        let mut lora = Pack::default();
        for layer in 0..LAYERS {
            let p = format!("model.layers.{layer}");
            for (name, n, k) in projections() {
                if ![
                    "self_attn.q_proj",
                    "self_attn.v_proj",
                    "self_attn.o_proj",
                    "mlp.down_proj",
                ]
                .contains(&name)
                {
                    continue;
                }
                let a = rng.vec(RANK * k, 1.0 / (k as f32).sqrt());
                let b = rng.vec(n * RANK, 0.5);
                lora.f32(&format!("{p}.{name}.lora_A.weight"), &[RANK, k], &a);
                lora.f32(&format!("{p}.{name}.lora_B.weight"), &[n, RANK], &b);
            }
        }
        lora.save(&dir.join("rewrite_lora.safetensors"));
        fs::write(
            dir.join("rewrite_lora_config.json"),
            format!("{{\"rank\": {RANK}, \"alpha\": {}}}", 2 * RANK),
        )
        .unwrap();
    }
    cfg
}

/// A dense `[rows, cols]` matrix of `f64`.
struct Mat {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Mat {
    fn from_tensor(t: &Tensor) -> Self {
        let (rows, cols) = t.dims2().unwrap();
        Self {
            rows,
            cols,
            data: host(t).into_iter().map(f64::from).collect(),
        }
    }

    fn row(&self, i: usize) -> &[f64] {
        &self.data[i * self.cols..(i + 1) * self.cols]
    }

    fn matvec(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols);
        (0..self.rows)
            .map(|r| self.row(r).iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }
}

/// One adapter projection: `delta(x) = B_scaled (A x)`, `A` `[rank, in]`, `B_scaled` `[out, rank]`.
struct RefLora {
    a: Mat,
    b: Mat,
}

impl RefLora {
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        self.b.matvec(&self.a.matvec(x))
    }
}

struct RefLayer {
    input_norm: Vec<f64>,
    post_norm: Vec<f64>,
    q_norm: Vec<f64>,
    k_norm: Vec<f64>,
    proj: HashMap<&'static str, Mat>,
    lora: HashMap<&'static str, RefLora>,
}

/// An independent decoder in `f64`, written from the architecture and the `mlx_lm.rs` ordering
/// (`LoRA` added to the q/v slices BEFORE the per-head norm and the rotation, to the `o_proj`
/// output and to the `down_proj` output), reading the weights back from the pack the engine loaded
/// (dequantized with the kit, so the two see the same numbers).
struct RefModel {
    embed: Mat,
    head: Mat,
    final_norm: Vec<f64>,
    layers: Vec<RefLayer>,
}

/// `scale * q + bias` in `f32` with the stored (`bf16`) scales and biases, i.e. what the kernels
/// multiply (`AffineQTensor::dequantize` rounds the result to the dtype of the scales first).
fn exact_dequantize(w: &AffineQTensor) -> Tensor {
    AffineQTensor::new(
        w.weight().clone(),
        w.scales().to_dtype(DType::F32).unwrap(),
        w.biases().to_dtype(DType::F32).unwrap(),
        w.bits(),
        w.group_size(),
    )
    .unwrap()
    .dequantize(DType::F32)
    .unwrap()
}

fn exact_weight(l: &Linear) -> Tensor {
    match l {
        Linear::Affine { w, .. } => exact_dequantize(w),
        Linear::Dense { .. } => l.dense_weight(DType::F32).unwrap(),
    }
}

fn vec64(t: &Tensor) -> Vec<f64> {
    host(t).into_iter().map(f64::from).collect()
}

impl RefModel {
    fn load(dir: &Path, cfg: &Qwen3Config) -> Self {
        let mut raw = loader::load_sharded(dir, &Device::Cpu).unwrap();
        let quant = cfg.effective_quant();
        let layer_spec = quant.map(|q| QuantSpec::new(q.bits as usize, q.group_size as usize));
        let embed_spec = quant.map(|q| {
            QuantSpec::new(
                q.embed_bits.unwrap_or(q.bits) as usize,
                q.embed_group_size.unwrap_or(q.group_size) as usize,
            )
        });
        // The lookup rounds the dequantized row to the dtype of the scales (`bf16`), the matmuls
        // multiply the unrounded `scale * q + bias`: the reference does the same.
        let (embed, head_table) = match Embedding::load(&mut raw, "model.embed_tokens", embed_spec)
            .unwrap()
        {
            Embedding::Affine { w } => (w.dequantize(DType::F32).unwrap(), exact_dequantize(&w)),
            Embedding::Dense { weight } => (weight.clone(), weight),
        };
        let head = if raw.contains_key("lm_head.weight") {
            let l = Linear::load(&mut raw, "lm_head", embed_spec).unwrap();
            Mat::from_tensor(&exact_weight(&l))
        } else {
            Mat::from_tensor(&head_table)
        };
        let final_norm = vec64(&loader::take(&mut raw, "model.norm.weight").unwrap());

        let mut lora_raw = dir
            .join("rewrite_lora.safetensors")
            .is_file()
            .then(|| loader::load_raw_tensors(&dir.join("rewrite_lora.safetensors"), &Device::Cpu))
            .transpose()
            .unwrap();
        let scale = dir
            .join("rewrite_lora_config.json")
            .is_file()
            .then(|| read_json(&dir.join("rewrite_lora_config.json")))
            .map_or(1.0, |c| {
                c["alpha"].as_f64().unwrap() as f32 / c["rank"].as_f64().unwrap() as f32
            });
        let scale_f16 = Tensor::new(scale, &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();

        let layers = (0..cfg.num_hidden_layers)
            .map(|i| {
                let p = format!("model.layers.{i}");
                let mut layer = RefLayer {
                    input_norm: vec64(
                        &loader::take(&mut raw, &format!("{p}.input_layernorm.weight")).unwrap(),
                    ),
                    post_norm: vec64(
                        &loader::take(&mut raw, &format!("{p}.post_attention_layernorm.weight"))
                            .unwrap(),
                    ),
                    q_norm: vec64(
                        &loader::take(&mut raw, &format!("{p}.self_attn.q_norm.weight")).unwrap(),
                    ),
                    k_norm: vec64(
                        &loader::take(&mut raw, &format!("{p}.self_attn.k_norm.weight")).unwrap(),
                    ),
                    proj: HashMap::new(),
                    lora: HashMap::new(),
                };
                for (name, _, _) in projections() {
                    let l = Linear::load(&mut raw, &format!("{p}.{name}"), layer_spec).unwrap();
                    layer.proj.insert(name, Mat::from_tensor(&exact_weight(&l)));
                    if let Some(lora) = lora_raw.as_mut()
                        && let Some(a) = lora.remove(&format!("{p}.{name}.lora_A.weight"))
                    {
                        let b = lora.remove(&format!("{p}.{name}.lora_B.weight")).unwrap();
                        // The engine's adapter: A and B through f16, B scaled in f16.
                        let a = a
                            .to_dtype(DType::F16)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap();
                        let b = b
                            .to_dtype(DType::F16)
                            .unwrap()
                            .broadcast_mul(&scale_f16)
                            .unwrap()
                            .to_dtype(DType::F32)
                            .unwrap();
                        layer.lora.insert(
                            name,
                            RefLora {
                                a: Mat::from_tensor(&a),
                                b: Mat::from_tensor(&b),
                            },
                        );
                    }
                }
                layer
            })
            .collect();
        Self {
            embed: Mat::from_tensor(&embed),
            head,
            final_norm,
            layers,
        }
    }

    /// The logits after the last of `tokens` (the whole prefix is recomputed).
    fn logits(&self, tokens: &[u32]) -> Vec<f64> {
        let mut xs: Vec<Vec<f64>> = tokens
            .iter()
            .map(|&t| self.embed.row(t as usize).to_vec())
            .collect();
        for layer in &self.layers {
            Self::layer(layer, &mut xs);
        }
        let h = rms_norm(xs.last().unwrap(), &self.final_norm);
        self.head.matvec(&h)
    }

    fn layer(l: &RefLayer, xs: &mut [Vec<f64>]) {
        let project = |name: &'static str, x: &[f64]| {
            let mut y = l.proj[name].matvec(x);
            if let Some(lora) = l.lora.get(name) {
                for (a, d) in y.iter_mut().zip(lora.apply(x)) {
                    *a += d;
                }
            }
            y
        };
        let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
        for (pos, x) in xs.iter().enumerate() {
            let n = rms_norm(x, &l.input_norm);
            let mut q = project("self_attn.q_proj", &n);
            let mut k = project("self_attn.k_proj", &n);
            let v = project("self_attn.v_proj", &n);
            for head in q.chunks_mut(HEAD_DIM) {
                head.copy_from_slice(&rope(&rms_norm(head, &l.q_norm), pos));
            }
            for head in k.chunks_mut(HEAD_DIM) {
                head.copy_from_slice(&rope(&rms_norm(head, &l.k_norm), pos));
            }
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let scale = 1.0 / (HEAD_DIM as f64).sqrt();
        for pos in 0..xs.len() {
            let mut attn = vec![0.0; HEADS * HEAD_DIM];
            for h in 0..HEADS {
                let kvh = h / (HEADS / KV_HEADS);
                let q = &qs[pos][h * HEAD_DIM..(h + 1) * HEAD_DIM];
                let scores: Vec<f64> = (0..=pos)
                    .map(|j| {
                        let k = &ks[j][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                        q.iter().zip(k).map(|(a, b)| a * b).sum::<f64>() * scale
                    })
                    .collect();
                let max = scores.iter().copied().fold(f64::MIN, f64::max);
                let exps: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
                let total: f64 = exps.iter().sum();
                for (j, e) in exps.iter().enumerate() {
                    let v = &vs[j][kvh * HEAD_DIM..(kvh + 1) * HEAD_DIM];
                    for d in 0..HEAD_DIM {
                        attn[h * HEAD_DIM + d] += e / total * v[d];
                    }
                }
            }
            let o = project("self_attn.o_proj", &attn);
            for (x, d) in xs[pos].iter_mut().zip(o) {
                *x += d;
            }
            let n = rms_norm(&xs[pos], &l.post_norm);
            let gate = project("mlp.gate_proj", &n);
            let up = project("mlp.up_proj", &n);
            let act: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = project("mlp.down_proj", &act);
            for (x, d) in xs[pos].iter_mut().zip(down) {
                *x += d;
            }
        }
    }
}

fn rms_norm(x: &[f64], w: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + 1e-6).sqrt();
    x.iter().zip(w).map(|(v, w)| v * inv * w).collect()
}

/// Rotate-half `RoPE` of one head at `pos`.
fn rope(x: &[f64], pos: usize) -> Vec<f64> {
    let half = x.len() / 2;
    let mut out = vec![0.0; x.len()];
    for i in 0..half {
        let angle = pos as f64 * f64::from(THETA).powf(-2.0 * i as f64 / x.len() as f64);
        let (s, c) = angle.sin_cos();
        out[i] = x[i] * c - x[i + half] * s;
        out[i + half] = x[i] * s + x[i + half] * c;
    }
    out
}

fn max_abs_diff(a: &[f32], b: &[f64]) -> (f64, f64) {
    assert_eq!(a.len(), b.len());
    let mut max = 0.0f64;
    let mut scale = 0.0f64;
    for (&x, &y) in a.iter().zip(b) {
        assert!(x.is_finite(), "non-finite logit {x}");
        max = max.max((f64::from(x) - y).abs());
        scale = scale.max(y.abs());
    }
    (max, scale)
}

pub(super) fn ids(rng: &mut Rng, n: usize) -> Vec<u32> {
    (0..n).map(|_| rng.below(VOCAB) as u32).collect()
}

pub(super) fn to_i32(tokens: &[u32]) -> Vec<i32> {
    tokens.iter().map(|&t| t as i32).collect()
}

#[test]
fn the_engine_matches_an_independent_f64_decoder_through_prefill_and_decode() {
    let mut failures = Vec::new();
    for spec in SPECS {
        let dir = tempdir().unwrap();
        let cfg = write_tiny_pack(dir.path(), spec, 7);
        let reference = RefModel::load(dir.path(), &cfg);
        let tokens = ids(&mut Rng::new(11), 14);
        for device in tiny_devices() {
            let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
            let mut kv = lm.new_kv();
            // A 9-token prefill, then single-token steps: every row against the reference.
            let mut at = 9;
            let kernel_before = fused_attention::decode_calls();
            let mut logits = lm.forward_tokens(&to_i32(&tokens[..at]), &mut kv).unwrap();
            loop {
                let got = sample::host_logits(&logits).unwrap();
                let want = reference.logits(&tokens[..at]);
                let (max, scale) = max_abs_diff(&got, &want);
                eprintln!(
                    "{spec:?} on {}: after {at} tokens max |diff| {max:.3e} (logit scale \
                     {scale:.2})",
                    device::name(&device)
                );
                // f32 kernels against f64: a few 1e-6 relative, with margin (TF32 where the
                // products of several rows may take the accelerators, see `logit_tolerance`).
                if max > logit_tolerance(&device, spec.quantized) * (1.0 + scale) {
                    failures.push(format!(
                        "{spec:?} on {}: after {at} tokens max |diff| {max} (logit scale {scale})",
                        device::name(&device)
                    ));
                }
                assert_eq!(kv.len(), at);
                if at == tokens.len() {
                    break;
                }
                logits = lm.forward_tokens(&[tokens[at] as i32], &mut kv).unwrap();
                at += 1;
            }
            // Every single-token step of every layer ran the one-dispatch attention on a GPU
            // (the prefill and the CPU never do): the reference above judged that kernel's result
            // (unless the switch is off in the environment of the run).
            let ran = fused_attention::decode_calls() - kernel_before;
            let steps = tokens.len() - 9;
            let want =
                if device.is_metal() && fused_attention::decode_enabled_for(&device, DType::F32) {
                    LAYERS * steps
                } else {
                    0
                };
            assert_eq!(ran, want, "{spec:?} on {}", device::name(&device));
        }
    }
    assert!(failures.is_empty(), "{failures:#?}");
}

#[test]
fn a_chunked_prefill_and_a_long_decode_agree_with_one_shot_prefill() {
    // 300 single-token steps outgrow the arena (prompt + 128 positions): the cache must grow
    // without changing a single row it already holds.
    let spec = SPECS[1];
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), spec, 3);
    let tokens = ids(&mut Rng::new(5), 300);
    for device in tiny_devices() {
        let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let mut one_shot_kv = lm.new_kv();
        let one_shot = host(
            &lm.forward_tokens(&to_i32(&tokens), &mut one_shot_kv)
                .unwrap(),
        );

        let mut kv = lm.new_kv();
        lm.forward_tokens(&to_i32(&tokens[..4]), &mut kv).unwrap();
        let mut last = None;
        for t in &tokens[4..] {
            last = Some(lm.forward_tokens(&[*t as i32], &mut kv).unwrap());
        }
        let stepped = host(&last.unwrap());
        assert_eq!(kv.len(), 300);
        let (max, scale) = max_abs_diff(
            &stepped,
            &one_shot.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        );
        let tolerance = logit_tolerance(&device, spec.quantized);
        assert!(
            max <= tolerance * (1.0 + scale),
            "{}: 296 steps vs one prefill: max |diff| {max}",
            device::name(&device)
        );

        // Two chunks with a non-trivial offset for the second one.
        let mut kv = lm.new_kv();
        lm.forward_tokens(&to_i32(&tokens[..137]), &mut kv).unwrap();
        let chunked = host(&lm.forward_tokens(&to_i32(&tokens[137..]), &mut kv).unwrap());
        let (max, _) = max_abs_diff(
            &chunked,
            &one_shot.iter().map(|&x| f64::from(x)).collect::<Vec<_>>(),
        );
        assert!(
            max <= tolerance * (1.0 + scale),
            "chunked prefill: max |diff| {max}"
        );
    }
}

#[test]
fn an_empty_step_and_a_negative_id_are_errors_not_panics() {
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 1);
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &device::default_device()).unwrap();
    let mut kv = lm.new_kv();
    assert!(matches!(
        lm.forward_tokens(&[], &mut kv),
        Err(RewriteError::Backend { .. })
    ));
    assert!(matches!(
        lm.forward_tokens(&[3, -1], &mut kv),
        Err(RewriteError::Backend { .. })
    ));
    // The failed calls left the cache usable.
    assert!(kv.is_empty());
    assert!(lm.forward_tokens(&[3, 4], &mut kv).is_ok());
}

#[test]
fn a_broken_pack_is_an_invalid_pack_error() {
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 1);
    let device = device::default_device();
    // No weights at all.
    let empty = tempdir().unwrap();
    assert!(matches!(
        CandleChatLm::load_on(empty.path(), &cfg, &device),
        Err(RewriteError::InvalidPack(m)) if m.contains("missing model.safetensors")
    ));
    // A config that disagrees with the tensors.
    let mut wrong = cfg.clone();
    wrong.intermediate_size += 64;
    assert!(matches!(
        CandleChatLm::load_on(dir.path(), &wrong, &device),
        Err(RewriteError::InvalidPack(_))
    ));
    let mut wrong = cfg.clone();
    wrong.vocab_size += 1;
    assert!(matches!(
        CandleChatLm::load_on(dir.path(), &wrong, &device),
        Err(RewriteError::InvalidPack(m)) if m.contains("embed_tokens")
    ));
    let mut wrong = cfg;
    wrong.num_hidden_layers = 3;
    assert!(matches!(
        CandleChatLm::load_on(dir.path(), &wrong, &device),
        Err(RewriteError::InvalidPack(m)) if m.contains("layers.2")
    ));
}

/// What the child of `a_hostile_layer_count_is_an_error_at_once` is told: the layer count.
const HOSTILE_LAYERS: &str = "CHIME_REWRITE_HOSTILE_LAYERS";

/// The child: a load of a pack of `LAYERS` layers whose `config.json` says another count (nothing
/// in the normal run of the test binary).
#[test]
fn child_loads_the_pack_with_a_hostile_layer_count() {
    let Some(count) = chime_candle::hostile::child_value(HOSTILE_LAYERS) else {
        return;
    };
    let dir = tempdir().unwrap();
    let mut cfg = write_tiny_pack(dir.path(), SPECS[0], 1);
    cfg.num_hidden_layers = count.parse().unwrap();
    let started = std::time::Instant::now();
    let err = match CandleChatLm::load_on(dir.path(), &cfg, &Device::Cpu) {
        Err(RewriteError::InvalidPack(m)) => m,
        Err(other) => panic!("not an invalid pack: {other}"),
        Ok(_) => panic!("a pack of {LAYERS} layers loaded with a count of {count}"),
    };
    // the first layer that the file lacks, not a count that the file does not back
    assert!(err.contains(&format!("layers.{LAYERS}")), "{err}");
    eprintln!("HOSTILE {count} layers: `{err}` in {:?}", started.elapsed());
}

/// The layer count of `config.json` is what a hostile pack says it is: the rewrite engine's load
/// with 50 million, 10^9 or `usize::MAX` layers is the `InvalidPack` error of the first layer that
/// the file lacks, at once and with the memory of the file, like the MLX engine's. The load runs
/// in a child that is killed past 1 GiB or 20 s.
#[test]
fn a_hostile_layer_count_is_an_error_at_once() {
    for count in ["50000000", "1000000000", &usize::MAX.to_string()] {
        let run = chime_candle::hostile::run_test(
            "candle::tests::reference::child_loads_the_pack_with_a_hostile_layer_count",
            &[(HOSTILE_LAYERS, count)],
            chime_candle::hostile::Limits {
                rss_mib: 1024,
                time: std::time::Duration::from_secs(20),
            },
        );
        eprintln!("rewrite, {count} layers: {run}");
        assert!(run.passed(), "{count} layers: {run}");
    }
}

#[test]
fn rope_tables_grow_on_demand() {
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[2], 1);
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &Device::Cpu).unwrap();
    let initial = lm.rope_tables(10).unwrap().max_positions();
    assert!(initial >= 4096);
    assert_eq!(lm.rope_tables(initial).unwrap().max_positions(), initial);
    let grown = lm.rope_tables(initial + 1).unwrap().max_positions();
    assert!(grown > initial && grown.is_power_of_two());
    assert_eq!(lm.rope_tables(5).unwrap().max_positions(), grown);
}

#[test]
fn a_prefill_across_the_rope_table_growth_matches_one_shot() {
    // Only where the fused attention keeps this cheap: 4200 positions cross the initial 4096.
    let Some(device) = gpu() else {
        eprintln!("SKIP: no GPU for the 4200-token prefill");
        return;
    };
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[1], 9);
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
    let tokens = ids(&mut Rng::new(2), 4200);
    let mut kv = lm.new_kv();
    let one_shot = host(&lm.forward_tokens(&to_i32(&tokens), &mut kv).unwrap());
    let mut kv = lm.new_kv();
    lm.forward_tokens(&to_i32(&tokens[..2100]), &mut kv)
        .unwrap();
    let chunked = host(
        &lm.forward_tokens(&to_i32(&tokens[2100..]), &mut kv)
            .unwrap(),
    );
    let scale = one_shot.iter().fold(0.0f32, |m, x| m.max(x.abs()));
    let max = one_shot
        .iter()
        .zip(&chunked)
        .fold(0.0f32, |m, (a, b)| m.max((a - b).abs()));
    assert!(
        max <= 2e-3 * (1.0 + scale),
        "max |diff| {max} at logit scale {scale}"
    );
}
