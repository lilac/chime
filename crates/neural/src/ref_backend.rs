//! `RefBackend`: a pure-Rust, dependency-free, **dense-f32** reference implementation of the
//! [`NeuralBackend`] seam.
//!
//! It exists for three reasons:
//!
//! 1. **Shared logic is testable everywhere.** Beam search, `Reranker`, Tier-2 gating, the worker
//!    and the `LoRA` routing run in `cargo test` on any machine (no Metal compiler, no candle
//!    device) against `TinyModelBuilder` bundles.
//! 2. **It keeps the seam honest.** Two independent implementations of every trait method (this one
//!    and the production backends) prevent MLX-isms from leaking into the trait definitions.
//! 3. **It is a third N-version oracle** for the conformance suite: slow but obviously correct.
//!
//! It deliberately supports only what `TinyModelBuilder` and the unit tests need: dense `F32`
//! weights, optional `q_norm`/`k_norm`/biases, multi-`LoRA`. Quantized bundles are rejected.

// Reference math keeps the single-letter names of the formulas it transcribes (`d`, `h`, `q`, `k`,
// `v`, ...) and one long forward pass; readability here means "looks like the paper".
#![allow(
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names
)]

use std::{collections::HashMap, path::Path, sync::Arc};

use chime_nn::{Backend, BackendKind, ComputeDevice, NnError};

use crate::{
    AttentionMask, CausalLm, GhostDrafter, ListwiseJudge, LoraAdapterInfo, LoraMountSpec,
    LoraRouting, ModelConfig, NeuralBackend, NeuralError, PrefixCache, SmartPunct,
};

/// Zero-sized marker of the reference backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct RefBackend;

impl Backend for RefBackend {
    const KIND: BackendKind = BackendKind::Reference;

    fn configure(_model_dir: &Path) {}

    fn set_cache_limit(_bytes: usize) {}

    fn clear_cache() {}

    fn set_compute_device(_device: ComputeDevice) -> Result<(), NnError> {
        Ok(())
    }
}

impl NeuralBackend for RefBackend {
    type Lm = RefLm;
    type SmartPunct = NoHead;
    type Eagle = NoHead;
    type Judge = RefJudge;
}

/// Placeholder for optional components the reference backend does not implement.
#[derive(Debug)]
pub struct NoHead;

fn unsupported(what: &str) -> NeuralError {
    NeuralError::Safetensors(format!("reference backend does not implement {what}"))
}

impl SmartPunct<RefLm> for NoHead {
    fn load_safetensors(_path: &Path) -> Result<Self, NeuralError> {
        Err(unsupported("SmartPunct"))
    }

    fn predict_last(&self, _h_seq: &RefHidden) -> Result<(usize, f32), NeuralError> {
        Err(unsupported("SmartPunct"))
    }
}

impl GhostDrafter<RefLm> for NoHead {
    fn load_dir(_model_dir: &Path, _base_cfg: &ModelConfig) -> Result<Self, NeuralError> {
        Err(unsupported("EAGLE ghost"))
    }

    fn draft_phrase(
        &self,
        _backbone: &RefLm,
        _prompt_ids: &[u32],
        _h_seq: &RefHidden,
        _vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError> {
        Err(unsupported("EAGLE ghost"))
    }
}

// ----------------------------------------------------------------------------------------------
// Tensors
// ----------------------------------------------------------------------------------------------

/// Row-major `[rows(out), cols(in)]` weight; `y = x @ W^T`.
#[derive(Debug, Clone)]
struct Mat {
    w: Vec<f32>,
    rows: usize,
    cols: usize,
}

impl Mat {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let n = x.len() / self.cols;
        let mut out = vec![0.0; n * self.rows];
        for t in 0..n {
            let xr = &x[t * self.cols..(t + 1) * self.cols];
            for r in 0..self.rows {
                let wr = &self.w[r * self.cols..(r + 1) * self.cols];
                out[t * self.rows + r] = xr.iter().zip(wr).map(|(a, b)| a * b).sum();
            }
        }
        out
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, dim: usize) -> Vec<f32> {
    let mut out = vec![0.0; x.len()];
    for (xr, orow) in x.chunks(dim).zip(out.chunks_mut(dim)) {
        #[allow(clippy::cast_precision_loss)]
        let ms = xr.iter().map(|v| v * v).sum::<f32>() / dim as f32;
        let inv = 1.0 / (ms + eps).sqrt();
        for ((o, v), g) in orow.iter_mut().zip(xr).zip(w) {
            *o = v * inv * g;
        }
    }
    out
}

fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Non-traditional (`GPT-NeoX` / MLX `traditional=false`) `RoPE` on one `[hd]` head vector.
fn rope_head(x: &mut [f32], pos: usize, theta: f32) {
    let hd = x.len();
    let half = hd / 2;
    for i in 0..half {
        #[allow(clippy::cast_precision_loss)]
        let freq = theta.powf(-(2.0 * i as f32) / hd as f32);
        #[allow(clippy::cast_precision_loss)]
        let ang = pos as f32 * freq;
        let (s, c) = ang.sin_cos();
        let (a, b) = (x[i], x[i + half]);
        x[i] = a * c - b * s;
        x[i + half] = b * c + a * s;
    }
}

fn log_softmax(logits: &[f32]) -> Vec<f32> {
    let m = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = m + logits.iter().map(|v| (v - m).exp()).sum::<f32>().ln();
    logits.iter().map(|v| v - lse).collect()
}

fn load_f32(
    map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
    key: &str,
) -> Result<(Vec<usize>, Vec<f32>), NeuralError> {
    map.remove(key)
        .ok_or_else(|| NeuralError::Safetensors(format!("missing tensor `{key}`")))
}

type RawTensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

fn read_all_f32(path: &Path) -> Result<RawTensors, NeuralError> {
    let bytes = std::fs::read(path)?;
    let st = safetensors::SafeTensors::deserialize(&bytes)
        .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
    let mut out = HashMap::new();
    for (name, view) in st.tensors() {
        if view.dtype() != safetensors::Dtype::F32 {
            return Err(unsupported("non-F32 / quantized weights"));
        }
        let data: Vec<f32> = view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect();
        out.insert(name, (view.shape().to_vec(), data));
    }
    Ok(out)
}

fn take_mat(
    map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
    prefix: &str,
) -> Result<Mat, NeuralError> {
    let (shape, w) = load_f32(map, &format!("{prefix}.weight"))?;
    Ok(Mat {
        rows: shape[0],
        cols: shape[1],
        w,
    })
}

// ----------------------------------------------------------------------------------------------
// Model
// ----------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct RefLayer {
    input_norm: Vec<f32>,
    q: Mat,
    k: Mat,
    v: Mat,
    o: Mat,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_norm: Vec<f32>,
    gate: Mat,
    up: Mat,
    down: Mat,
}

#[derive(Debug, Clone)]
struct RefLoraPair {
    a: Mat, // [rank, in]
    b: Mat, // [out, rank]
}

#[derive(Debug, Clone, Default)]
struct RefLoraLayer {
    gate: Option<RefLoraPair>,
    up: Option<RefLoraPair>,
    down: Option<RefLoraPair>,
}

#[derive(Debug)]
struct RefLoraAdapter {
    id: String,
    base_scale: f32,
    routing: LoraRouting,
    layers: Vec<RefLoraLayer>,
}

/// Per-sequence KV: `keys[layer]` is `[n_kv, seq_len, head_dim]` row-major.
#[derive(Debug, Clone, Default)]
pub struct RefKv {
    keys: Vec<Vec<f32>>,
    vals: Vec<Vec<f32>>,
    seq_len: usize,
}

/// Cheap-to-clone beam KV handle (`Arc`), mirroring the "clone is a refcount bump" contract.
pub type RefBeamKv = Arc<RefKv>;

/// Hidden states `[L, D]` (final-RMS-normalized).
#[derive(Debug)]
pub struct RefHidden {
    /// Row-major `[len, d]`.
    pub data: Vec<f32>,
    /// Sequence length.
    pub len: usize,
    /// Hidden size.
    pub d: usize,
}

/// Dense-f32 reference Qwen transformer.
#[derive(Debug)]
pub struct RefLm {
    cfg: ModelConfig,
    embed: Vec<f32>,
    final_norm: Vec<f32>,
    lm_head: Mat,
    layers: Vec<RefLayer>,
    loras: Vec<RefLoraAdapter>,
}

/// Prefix cache of the reference backend (same bookkeeping as `MlxPrefixCache`).
#[derive(Debug, Default)]
pub struct RefPrefixCache {
    cached_tokens: Vec<i32>,
    lora_sig: Vec<i32>,
    kv: Option<Arc<RefKv>>,
    next_token_log_probs: Vec<f32>,
}

impl PrefixCache for RefPrefixCache {
    type BeamKv = RefBeamKv;

    fn next_token_log_probs(&self) -> &[f32] {
        &self.next_token_log_probs
    }

    fn to_beam_kv(&self) -> RefBeamKv {
        self.kv.clone().unwrap_or_default()
    }
}

impl RefLm {
    fn load_tensors(
        cfg: &ModelConfig,
        mut raw: HashMap<String, (Vec<usize>, Vec<f32>)>,
    ) -> Result<Self, NeuralError> {
        let (_, embed) = load_f32(&mut raw, "model.embed_tokens.weight")?;
        let (_, final_norm) = load_f32(&mut raw, "model.norm.weight")?;
        let lm_head = if raw.contains_key("lm_head.weight") {
            take_mat(&mut raw, "lm_head")?
        } else {
            Mat {
                w: embed.clone(),
                rows: cfg.vocab_size,
                cols: cfg.hidden_size,
            }
        };
        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for i in 0..cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            layers.push(RefLayer {
                input_norm: load_f32(&mut raw, &format!("{p}.input_layernorm.weight"))?.1,
                q: take_mat(&mut raw, &format!("{p}.self_attn.q_proj"))?,
                k: take_mat(&mut raw, &format!("{p}.self_attn.k_proj"))?,
                v: take_mat(&mut raw, &format!("{p}.self_attn.v_proj"))?,
                o: take_mat(&mut raw, &format!("{p}.self_attn.o_proj"))?,
                q_norm: raw
                    .remove(&format!("{p}.self_attn.q_norm.weight"))
                    .map(|t| t.1),
                k_norm: raw
                    .remove(&format!("{p}.self_attn.k_norm.weight"))
                    .map(|t| t.1),
                post_norm: load_f32(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?.1,
                gate: take_mat(&mut raw, &format!("{p}.mlp.gate_proj"))?,
                up: take_mat(&mut raw, &format!("{p}.mlp.up_proj"))?,
                down: take_mat(&mut raw, &format!("{p}.mlp.down_proj"))?,
            });
        }
        Ok(Self {
            cfg: cfg.clone(),
            embed,
            final_norm,
            lm_head,
            layers,
            loras: Vec::new(),
        })
    }

    fn lora_delta(&self, layer: usize, which: u8, x: &[f32], scales: &[f32], out: &mut [f32]) {
        for (idx, ad) in self.loras.iter().enumerate() {
            let s = scales.get(idx).copied().unwrap_or(0.0);
            if s.abs() <= 1e-4 {
                continue;
            }
            let Some(ll) = ad.layers.get(layer) else {
                continue;
            };
            let pair = match which {
                0 => ll.gate.as_ref(),
                1 => ll.up.as_ref(),
                _ => ll.down.as_ref(),
            };
            let Some(pair) = pair else { continue };
            let low = pair.a.forward(x);
            let delta = pair.b.forward(&low);
            for (o, d) in out.iter_mut().zip(delta) {
                *o += s * d;
            }
        }
    }

    /// Runs `tokens` after `past` and returns `(hidden_before_final_norm [L, d], extended KV)`.
    fn forward(
        &self,
        tokens: &[u32],
        past: Option<&RefKv>,
        lora_scales: &[f32],
    ) -> (Vec<f32>, RefKv) {
        self.forward_masked(tokens, past, lora_scales, AttentionMask::Causal)
    }

    /// [`Self::forward`] under either attention mask: `Bidirectional` lets every position attend to
    /// every position (the Tier-2 judge's unmasked cross-encoder pass).
    fn forward_masked(
        &self,
        tokens: &[u32],
        past: Option<&RefKv>,
        lora_scales: &[f32],
        mask: AttentionMask,
    ) -> (Vec<f32>, RefKv) {
        let c = &self.cfg;
        let (d, nh, nkv, hd) = (
            c.hidden_size,
            c.num_attention_heads,
            c.num_key_value_heads,
            c.effective_head_dim(),
        );
        let l = tokens.len();
        let p0 = past.map_or(0, |p| p.seq_len);
        let mut h = Vec::with_capacity(l * d);
        for &t in tokens {
            let t = (t as usize).min(c.vocab_size - 1);
            h.extend_from_slice(&self.embed[t * d..(t + 1) * d]);
        }
        let mut kv = RefKv {
            keys: Vec::new(),
            vals: Vec::new(),
            seq_len: p0 + l,
        };
        for (li, layer) in self.layers.iter().enumerate() {
            let normed = rms_norm(&h, &layer.input_norm, c.rms_norm_eps, d);
            let mut q = layer.q.forward(&normed);
            let mut k = layer.k.forward(&normed);
            let v = layer.v.forward(&normed);
            if let Some(qn) = &layer.q_norm {
                q = rms_norm(&q, qn, c.rms_norm_eps, hd);
            }
            if let Some(kn) = &layer.k_norm {
                k = rms_norm(&k, kn, c.rms_norm_eps, hd);
            }
            for t in 0..l {
                for hh in 0..nh {
                    rope_head(
                        &mut q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd],
                        p0 + t,
                        c.rope_theta,
                    );
                }
                for hh in 0..nkv {
                    rope_head(
                        &mut k[(t * nkv + hh) * hd..(t * nkv + hh + 1) * hd],
                        p0 + t,
                        c.rope_theta,
                    );
                }
            }
            // Assemble [n_kv, seq, hd] = past ++ new.
            let total = p0 + l;
            let mut kfull = vec![0.0; nkv * total * hd];
            let mut vfull = vec![0.0; nkv * total * hd];
            for hh in 0..nkv {
                if let Some(p) = past {
                    let src = &p.keys[li][hh * p0 * hd..(hh + 1) * p0 * hd];
                    kfull[hh * total * hd..hh * total * hd + p0 * hd].copy_from_slice(src);
                    let srcv = &p.vals[li][hh * p0 * hd..(hh + 1) * p0 * hd];
                    vfull[hh * total * hd..hh * total * hd + p0 * hd].copy_from_slice(srcv);
                }
                for t in 0..l {
                    let dst = hh * total * hd + (p0 + t) * hd;
                    kfull[dst..dst + hd]
                        .copy_from_slice(&k[(t * nkv + hh) * hd..(t * nkv + hh + 1) * hd]);
                    vfull[dst..dst + hd]
                        .copy_from_slice(&v[(t * nkv + hh) * hd..(t * nkv + hh + 1) * hd]);
                }
            }
            // Causal GQA attention.
            let group = nh / nkv;
            #[allow(clippy::cast_precision_loss)]
            let scale = 1.0 / (hd as f32).sqrt();
            let mut attn = vec![0.0; l * nh * hd];
            for t in 0..l {
                for hh in 0..nh {
                    let kvh = hh / group;
                    let qv = &q[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
                    let upto = match mask {
                        AttentionMask::Causal => p0 + t + 1,
                        AttentionMask::Bidirectional => total,
                    };
                    let mut scores: Vec<f32> = (0..upto)
                        .map(|j| {
                            let kj =
                                &kfull[kvh * total * hd + j * hd..kvh * total * hd + (j + 1) * hd];
                            qv.iter().zip(kj).map(|(a, b)| a * b).sum::<f32>() * scale
                        })
                        .collect();
                    let m = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    let mut z = 0.0;
                    for s in &mut scores {
                        *s = (*s - m).exp();
                        z += *s;
                    }
                    let o = &mut attn[(t * nh + hh) * hd..(t * nh + hh + 1) * hd];
                    for (j, s) in scores.iter().enumerate() {
                        let vj = &vfull[kvh * total * hd + j * hd..kvh * total * hd + (j + 1) * hd];
                        for (oo, vv) in o.iter_mut().zip(vj) {
                            *oo += s / z * vv;
                        }
                    }
                }
            }
            kv.keys.push(kfull);
            kv.vals.push(vfull);
            let o = layer.o.forward(&attn);
            let after_attn: Vec<f32> = h.iter().zip(&o).map(|(a, b)| a + b).collect();
            let post = rms_norm(&after_attn, &layer.post_norm, c.rms_norm_eps, d);
            let mut gate = layer.gate.forward(&post);
            self.lora_delta(li, 0, &post, lora_scales, &mut gate);
            let mut up = layer.up.forward(&post);
            self.lora_delta(li, 1, &post, lora_scales, &mut up);
            let act: Vec<f32> = gate.iter().zip(&up).map(|(g, u)| silu(*g) * u).collect();
            let mut down = layer.down.forward(&act);
            self.lora_delta(li, 2, &act, lora_scales, &mut down);
            h = after_attn.iter().zip(&down).map(|(a, b)| a + b).collect();
        }
        (h, kv)
    }

    fn logits_last(&self, h: &[f32]) -> Vec<f32> {
        let d = self.cfg.hidden_size;
        let last = &h[h.len() - d..];
        let normed = rms_norm(last, &self.final_norm, self.cfg.rms_norm_eps, d);
        self.lm_head.forward(&normed)
    }
}

/// Dense-f32 reference of the Tier-2 bidirectional listwise judge: the Qwen3 backbone under the
/// unmasked attention pass, then `silu(h W0^T + b0) W2^T + b2` on the marker rows
/// (`score_head.{0,2}.{weight,bias}`), exactly the structure `MlxJudge` implements.
///
/// Reads `judge_fp16.safetensors` or `model.safetensors`; `F32`, `F16` and `BF16` dense tensors are
/// widened to `f32` (a quantized judge bundle is rejected).
#[derive(Debug)]
pub struct RefJudge {
    lm: RefLm,
    head0: Mat,
    head0_b: Vec<f32>,
    head2: Mat,
    head2_b: Vec<f32>,
}

impl ListwiseJudge for RefJudge {
    fn try_load(model_dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>, NeuralError> {
        let Some(path) = ["judge_fp16.safetensors", "model.safetensors"]
            .iter()
            .map(|f| model_dir.join(f))
            .find(|p| p.is_file())
        else {
            return Ok(None);
        };
        if !chime_nn::st_header::has_tensor(&path, "score_head.0.weight")? {
            return Ok(None);
        }
        let mut raw = chime_nn::st_header::read_all_f32(&path)?;
        if raw.keys().any(|k| k.ends_with(".scales")) {
            return Err(unsupported("a quantized judge bundle"));
        }
        let head0 = take_mat(&mut raw, "score_head.0")?;
        let head0_b = load_f32(&mut raw, "score_head.0.bias")?.1;
        let head2 = take_mat(&mut raw, "score_head.2")?;
        let head2_b = load_f32(&mut raw, "score_head.2.bias")?.1;
        if head0.cols != cfg.hidden_size || head2.cols != head0.rows || head2.rows != 1 {
            return Err(NeuralError::Safetensors(format!(
                "judge head shapes [{}, {}] and [{}, {}] do not fit hidden size {}",
                head0.rows, head0.cols, head2.rows, head2.cols, cfg.hidden_size
            )));
        }
        let lm = RefLm::load_tensors(cfg, raw)?;
        Ok(Some(Self {
            lm,
            head0,
            head0_b,
            head2,
            head2_b,
        }))
    }

    fn score_markers(&self, ids: &[u32], markers: &[usize]) -> Result<Vec<f32>, NeuralError> {
        if ids.is_empty() {
            return Err(NeuralError::Safetensors(
                "judge forward requires non-empty tokens".into(),
            ));
        }
        let d = self.lm.cfg.hidden_size;
        let (h, _) = self
            .lm
            .forward_masked(ids, None, &[], AttentionMask::Bidirectional);
        let normed = rms_norm(&h, &self.lm.final_norm, self.lm.cfg.rms_norm_eps, d);
        markers
            .iter()
            .map(|&m| {
                let row = normed.get(m * d..(m + 1) * d).ok_or_else(|| {
                    NeuralError::Safetensors(format!(
                        "marker {m} is outside the {}-token sequence",
                        ids.len()
                    ))
                })?;
                let hidden: Vec<f32> = self
                    .head0
                    .forward(row)
                    .iter()
                    .zip(&self.head0_b)
                    .map(|(v, b)| silu(v + b))
                    .collect();
                Ok(self.head2.forward(&hidden)[0] + self.head2_b[0])
            })
            .collect()
    }
}

impl CausalLm for RefLm {
    type PrefixCache = RefPrefixCache;
    type BeamKv = RefBeamKv;
    type Hidden = RefHidden;

    fn load_file(cfg: &ModelConfig, st_path: &Path) -> Result<Self, NeuralError> {
        Self::load_tensors(cfg, read_all_f32(st_path)?)
    }

    fn load_dir(cfg: &ModelConfig, model_dir: &Path) -> Result<Self, NeuralError> {
        Self::load_file(cfg, &model_dir.join("model.safetensors"))
    }

    fn mount_lora(&mut self, spec: &LoraMountSpec) -> Result<(), NeuralError> {
        let mut raw = read_all_f32(&spec.path)?;
        let mut layers = Vec::new();
        let mut any = false;
        for i in 0..self.cfg.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let mut pair = |proj: &str| -> Option<RefLoraPair> {
                let a = raw.remove(&format!("{p}.{proj}.lora_A"))?;
                let b = raw.remove(&format!("{p}.{proj}.lora_B"))?;
                any = true;
                Some(RefLoraPair {
                    a: Mat {
                        rows: a.0[0],
                        cols: a.0[1],
                        w: a.1,
                    },
                    b: Mat {
                        rows: b.0[0],
                        cols: b.0[1],
                        w: b.1,
                    },
                })
            };
            layers.push(RefLoraLayer {
                gate: pair("mlp.gate_proj"),
                up: pair("mlp.up_proj"),
                down: pair("mlp.down_proj"),
            });
        }
        if !any {
            return Err(NeuralError::Safetensors("no valid lora tensors".into()));
        }
        self.loras.retain(|a| a.id != spec.id);
        self.loras.push(RefLoraAdapter {
            id: spec.id.clone(),
            base_scale: spec.scale,
            routing: spec.routing,
            layers,
        });
        Ok(())
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn lora_adapters(&self) -> impl ExactSizeIterator<Item = LoraAdapterInfo<'_>> {
        self.loras.iter().map(|a| LoraAdapterInfo {
            id: &a.id,
            base_scale: a.base_scale,
            routing: a.routing,
        })
    }

    #[allow(clippy::cast_possible_truncation)]
    fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut RefPrefixCache,
    ) -> Result<(), NeuralError> {
        let target: Vec<i32> = prefix_ids
            .iter()
            .map(|&id| i32::try_from(id).unwrap_or(0))
            .collect();
        if target.is_empty() {
            return Ok(());
        }
        let sig: Vec<i32> = lora_scales
            .iter()
            .map(|&s| (s * 1000.0).round() as i32)
            .collect();
        let same = cache.lora_sig == sig;
        let common = if same {
            cache
                .cached_tokens
                .iter()
                .zip(&target)
                .take_while(|(a, b)| a == b)
                .count()
        } else {
            0
        };
        if same
            && common == target.len()
            && common == cache.cached_tokens.len()
            && !cache.next_token_log_probs.is_empty()
        {
            return Ok(());
        }
        let keep = if common == target.len() {
            common.saturating_sub(1)
        } else if common > 0 && cache.kv.is_some() {
            common
        } else {
            0
        };
        let (past, base_tokens): (Option<RefKv>, Vec<i32>) = if keep == 0 {
            (None, Vec::new())
        } else {
            let kv = cache
                .kv
                .as_ref()
                .ok_or_else(|| NeuralError::Safetensors("kv".into()))?;
            let (nkv, hd) = (self.cfg.num_key_value_heads, self.cfg.effective_head_dim());
            let trunc = |full: &Vec<f32>| -> Vec<f32> {
                let mut out = Vec::with_capacity(nkv * keep * hd);
                for hh in 0..nkv {
                    out.extend_from_slice(
                        &full[hh * kv.seq_len * hd..hh * kv.seq_len * hd + keep * hd],
                    );
                }
                out
            };
            (
                Some(RefKv {
                    keys: kv.keys.iter().map(trunc).collect(),
                    vals: kv.vals.iter().map(trunc).collect(),
                    seq_len: keep,
                }),
                cache.cached_tokens[..keep].to_vec(),
            )
        };
        let delta: Vec<u32> = target[keep..]
            .iter()
            .map(|&t| u32::try_from(t).unwrap_or(0))
            .collect();
        let (h, kv) = self.forward(&delta, past.as_ref(), lora_scales);
        let lps = log_softmax(&self.logits_last(&h));
        cache.kv = Some(Arc::new(kv));
        cache.lora_sig = sig;
        cache.cached_tokens = base_tokens;
        cache.cached_tokens.extend_from_slice(&target[keep..]);
        cache.next_token_log_probs = lps;
        Ok(())
    }

    fn score_candidates_with_closure(
        &self,
        cache: &RefPrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        if cands.is_empty() || cache.next_token_log_probs.is_empty() {
            return Ok(vec![0.0; cands.len()]);
        }
        let use_closure = !closure_token_ids.is_empty() && closure_weight > 0.0;
        let mut results = vec![0.0_f32; cands.len()];
        let vocab_max = self.cfg.vocab_size.saturating_sub(1);
        let vocab_max_u32 = u32::try_from(vocab_max).unwrap_or(u32::MAX);
        for (ci, ids) in cands.iter().enumerate() {
            if ids.is_empty() {
                continue;
            }
            let first = (ids[0] as usize).min(cache.next_token_log_probs.len() - 1);
            results[ci] = cache.next_token_log_probs[first];
            let steps = if use_closure {
                ids.len()
            } else {
                ids.len() - 1
            };
            if steps == 0 {
                continue;
            }
            let inputs: Vec<u32> = ids[..steps].iter().map(|&t| t.min(vocab_max_u32)).collect();
            let kv = cache.kv.as_deref();
            for s in 0..steps {
                // Re-run the prefix of the candidate each step: O(n^2) but trivially correct.
                let (h, _) = self.forward(&inputs[..=s], kv, lora_scales);
                let lps = log_softmax(&self.logits_last(&h));
                if s + 1 < ids.len() {
                    results[ci] += lps[(ids[s + 1] as usize).min(vocab_max)];
                }
                if use_closure && s + 1 == ids.len() {
                    let p: Vec<f32> = closure_token_ids
                        .iter()
                        .map(|&c| lps[(c as usize).min(vocab_max)])
                        .collect();
                    let max_lp = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                    if max_lp.is_finite() {
                        let sum_exp: f32 = p.iter().map(|&x| (x - max_lp).exp()).sum();
                        let closure_lp = (max_lp + sum_exp.max(1e-12).ln()).clamp(-9.5, 0.0);
                        results[ci] += closure_weight * closure_lp;
                    }
                }
            }
        }
        Ok(results)
    }

    fn step_beams_gather_lps(
        &self,
        beam_parents: &[&RefBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<RefBeamKv>), NeuralError> {
        let mut flat = Vec::new();
        let mut kids = Vec::new();
        if beam_parents.is_empty()
            || beam_parents.len() != step_tokens.len()
            || allowed_next_ids.is_empty()
        {
            return Ok((flat, kids));
        }
        let vocab_max = self.cfg.vocab_size.saturating_sub(1);
        let vocab_max_u32 = u32::try_from(vocab_max).unwrap_or(u32::MAX);
        for (p, &tok) in beam_parents.iter().zip(step_tokens) {
            let past = if p.seq_len == 0 {
                None
            } else {
                Some(p.as_ref())
            };
            let (h, kv) = self.forward(&[tok.min(vocab_max_u32)], past, lora_scales);
            let logits = self.logits_last(&h);
            if let Some(z) = self.cfg.snlm_log_z {
                flat.extend(
                    allowed_next_ids
                        .iter()
                        .map(|&a| logits[(a as usize).min(vocab_max)] - z),
                );
            } else {
                let lps = log_softmax(&logits);
                flat.extend(
                    allowed_next_ids
                        .iter()
                        .map(|&a| lps[(a as usize).min(vocab_max)]),
                );
            }
            kids.push(Arc::new(kv));
        }
        Ok((flat, kids))
    }

    fn step_beams_gather_lps_no_kv(
        &self,
        beam_parents: &[&RefBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        Ok(self
            .step_beams_gather_lps(beam_parents, step_tokens, allowed_next_ids, lora_scales)?
            .0)
    }

    fn forward_hidden_sequence(&self, tokens: &[u32]) -> Result<RefHidden, NeuralError> {
        if tokens.is_empty() {
            return Err(NeuralError::Safetensors(
                "forward_hidden_sequence requires non-empty tokens".into(),
            ));
        }
        let d = self.cfg.hidden_size;
        let (h, _) = self.forward(tokens, None, &[]);
        Ok(RefHidden {
            data: rms_norm(&h, &self.final_norm, self.cfg.rms_norm_eps, d),
            len: tokens.len(),
            d,
        })
    }
}
