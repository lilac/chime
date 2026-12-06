//! EAGLE draft head (ownership: WS-E): the speculative draft head shared by the neural ghost-Tab
//! drafter (`chime-neural`) and the voice drafter (`chime-voice`), the candle counterpart of
//! `chime_mlx::eagle`.
//!
//! ```text
//! backbone hidden h [1, L, D]  +  embeddings of the SHIFTED tokens e [1, L, D]
//!   -> fc([h ; e])                      4-bit [2D -> D]
//!   -> n x draft block                  the kit's Qwen3Block: RMS norm, fused QKV, per-head q/k norm,
//!                                       RoPE at `kv.offset() + t`, attention over the head's OWN KV
//!                                       (causal for a chunk of several rows, none for one row),
//!                                       o_proj, residual, RMS norm, fused gate/up SwiGLU, down,
//!                                       residual; the residual stream starts at fc(..), the
//!                                       backbone hidden has no skip connection
//!   -> RMS norm (out_norm)  -> last row [1, 1, D]
//! ```
//!
//! A draft run feeds one chunk (the whole prompt: its hidden states and the embeddings of the
//! prompt shifted left by one token plus the first drafted token), then single rows (the previous
//! output and the embedding of its argmax token); every step appends to the head's own
//! [`EagleKvState`], which can be rewound ([`EagleKvState::truncate`]) when speculative
//! verification rejects the trailing draft tokens.
//!
//! # Checkpoint layout
//!
//! `tools/train_asr_eagle_draft.py::EagleASRDraftLayer::export_bundle` names the tensors
//! `eagle.fc`, `eagle.{input_norm,post_norm,q_norm,k_norm}.weight`,
//! `eagle.{q,k,v,o,gate,up,down}_proj` (MLX affine 4-bit g64 in the shipped pack, scales and biases
//! in F16), optional `eagle.extra_layers.{i}.*` with the same names (the 2-layer variant),
//! `eagle.out_norm.weight` and the optional `eagle.shortlist_head` (a Top-K output head whose rows
//! are mapped back to vocabulary ids by `shortlist_ids` of `eagle_config.json`). The names differ
//! from the Qwen3 names the kit's block reads, so the loader renames the entries of each layer in
//! the tensor map (a move, no copy) and lets [`Qwen3Block::load`] fuse them: the draft layer *is*
//! the kit's layer, with its fused q/k norm + `RoPE` path.
//!
//! # Differences from the MLX API (`crates/mlx/src/eagle.rs`)
//!
//! * [`EagleDraftHead::load`] takes the device the weights go to (the caller's backbone device);
//! * [`EagleDraftHead::new_kv_state`] and [`EagleKvState::truncate`] are fallible (the KV state is
//!   a kit [`KvArena`]: allocating it or rewinding a shared one can fail on a device error), and
//!   positions are `usize`;
//! * the final RMS norm runs on the last row only (the norm is row-wise, so the values are the ones
//!   MLX gets by normalizing every row and slicing afterwards);
//! * the inputs of a step may be of any float dtype: they are converted to the dtype of the head
//!   (F16 in the shipped pack), like MLX converts the embedding to the dtype of the hidden state.
//!
//! No shipped voice pack contains an EAGLE head today; the shortlist head and the extra layers
//! are exercised by synthetic weights only, the single-layer 4-bit Pinyin ghost head by the
//! oracle goldens (`eagle` group, 27 tensors).

use std::{fs, path::Path};

use chime_nn::QuantConfig;
use serde::Deserialize;

use crate::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{DType, Device, Error, Result, Tensor},
    kv::{KvArena, KvShape},
    loader::{LoadOptions, RawTensors, load_raw_tensors_with, take},
    norm::rms_norm,
    quant::{Linear, QuantSpec},
    rope::RopeTables,
};

/// Positions the rotary tables of a head cover. A ghost-Tab prompt is a few dozen tokens, a voice
/// prompt a few hundred; a longer sequence is an error, never a clamp (see
/// [`RopeTables::max_positions`]).
const MAX_POSITIONS: usize = 4096;

/// Positions a fresh [`EagleKvState`] holds without growing (a 41-token prompt plus the draft
/// steps; the arena doubles when a longer sequence needs more).
const KV_CAPACITY: usize = 64;

/// Deserialized `eagle_config.json` metadata (the same schema as `chime_mlx::EagleConfig`).
#[derive(Debug, Clone, Deserialize)]
pub struct EagleConfig {
    /// Number of transformer layers in the draft head (`1` legacy, `2` for the v0.24 2L head).
    /// Informational: the loader counts the `eagle.extra_layers.*` tensors it finds.
    #[serde(default = "default_num_layers")]
    pub num_layers: usize,
    /// MLP intermediate dimension (`2048` default).
    #[serde(default = "default_inter_size")]
    pub inter_size: usize,
    /// Optional explicit attention head count (falls back to the backbone's when `None`).
    #[serde(default)]
    pub num_attention_heads: Option<usize>,
    /// Optional explicit KV head count (falls back to the backbone's when `None`).
    #[serde(default)]
    pub num_key_value_heads: Option<usize>,
    /// Optional explicit head dimension (falls back to the backbone's when `None`).
    #[serde(default)]
    pub head_dim: Option<usize>,
    /// Optional explicit `RMSNorm` epsilon (falls back to the backbone's when `None`).
    #[serde(default)]
    pub rms_norm_eps: Option<f32>,
    /// Optional explicit `RoPE` base theta (falls back to the backbone's when `None`).
    #[serde(default)]
    pub rope_theta: Option<f32>,
    /// Optional MLX affine quantization of the head (`group_size`, `bits`).
    #[serde(default)]
    pub quantization: Option<QuantConfig>,
    /// Optional separate quantization of `eagle.shortlist_head` (defaults to `quantization`).
    #[serde(default)]
    pub shortlist_quantization: Option<QuantConfig>,
    /// Optional shortlist vocabulary token ids (`K`, e.g. 4096): row `i` of
    /// `eagle.shortlist_head` scores backbone token `shortlist_ids[i]`.
    #[serde(default)]
    pub shortlist_ids: Option<Vec<i32>>,
}

const fn default_num_layers() -> usize {
    1
}

const fn default_inter_size() -> usize {
    2048
}

impl Default for EagleConfig {
    fn default() -> Self {
        Self {
            num_layers: 1,
            inter_size: 2048,
            num_attention_heads: None,
            num_key_value_heads: None,
            head_dim: None,
            rms_norm_eps: None,
            rope_theta: None,
            quantization: None,
            shortlist_quantization: None,
            shortlist_ids: None,
        }
    }
}

/// Backbone geometry used as the defaults when `eagle_config.json` omits a value.
#[derive(Debug, Clone, Copy)]
pub struct EagleBackboneShape {
    /// Query attention head count.
    pub num_attention_heads: usize,
    /// Key/value attention head count.
    pub num_key_value_heads: usize,
    /// Per-head dimension.
    pub head_dim: usize,
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    /// `RoPE` base theta.
    pub rope_theta: f32,
}

/// Incremental KV state of an [`EagleDraftHead`]: one kit [`KvArena`] holding every layer of the
/// head (all its keys and values in one device buffer).
#[derive(Debug, Clone)]
pub struct EagleKvState {
    arena: KvArena,
}

impl EagleKvState {
    /// Number of cached sequence positions: the `RoPE` offset of the next step.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.arena.offset()
    }

    /// Rewinds the cache to its first `new_offset` positions (a no-op at or beyond
    /// [`Self::offset`]), without reallocating device buffers: the O(1) rollback of a speculative
    /// draft whose trailing tokens were rejected.
    ///
    /// # Errors
    ///
    /// Fails when a copy-on-write storage cannot be allocated (only when the state shares its
    /// storage with a clone).
    pub fn truncate(&mut self, new_offset: usize) -> Result<()> {
        self.arena.truncate(new_offset)
    }
}

/// The 1-layer (or multi-layer, `EAGLE-3 2L`) speculative draft head; see the
/// [module docs](self).
#[derive(Debug)]
pub struct EagleDraftHead {
    /// `[h ; e]` (`2 * hidden`) to the residual stream (`hidden`).
    fc: Linear,
    blocks: Vec<Qwen3Block>,
    out_norm: Tensor,
    /// The Top-K output head and the vocabulary id of each of its rows.
    shortlist: Option<(Linear, Vec<i32>)>,
    rope: RopeTables,
    hidden: usize,
    eps: f32,
    /// `1 / sqrt(head_dim)`.
    scale: f32,
    /// The dtype the head computes in (that of its norm weights: F16 in the shipped pack).
    dtype: DType,
    /// Geometry of the KV arena of a state.
    kv_shape: KvShape,
}

impl EagleDraftHead {
    /// Loads an EAGLE draft head from `st_path` onto `device`, with the optional `cfg_path`
    /// (`eagle_config.json`), auto-detecting the 1-layer and the `2+`-layer
    /// (`eagle.extra_layers.*`) architectures.
    ///
    /// # Errors
    ///
    /// Fails when a file cannot be read or parsed, a tensor is missing, or the shapes disagree
    /// with the configuration.
    pub fn load(
        st_path: &Path,
        cfg_path: Option<&Path>,
        backbone: EagleBackboneShape,
        device: &Device,
    ) -> Result<Self> {
        let cfg = match cfg_path.filter(|p| p.is_file()) {
            Some(path) => {
                let bytes = fs::read(path)
                    .map_err(|e| Error::Msg(format!("failed to read {}: {e}", path.display())))?;
                serde_json::from_slice(&bytes)
                    .map_err(|e| Error::Msg(format!("invalid {}: {e}", path.display())))?
            }
            None => EagleConfig::default(),
        };
        let mut raw = load_raw_tensors_with(st_path, device, &LoadOptions::new().with_bounds())?;
        Self::from_raw(&mut raw, &cfg, backbone)
    }

    /// Builds the head out of tensors that already live on a device, removing the consumed
    /// tensors from `raw` (the device is that of `eagle.out_norm.weight`).
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn from_raw(
        raw: &mut RawTensors,
        cfg: &EagleConfig,
        backbone: EagleBackboneShape,
    ) -> Result<Self> {
        let quant = cfg.quantization.map(QuantSpec::try_from).transpose()?;
        let fc = Linear::load(raw, "eagle.fc", quant)?;
        let hidden = fc.out_features();
        if fc.in_features() != 2 * hidden {
            return Err(Error::Msg(format!(
                "`eagle.fc` maps {} inputs to {hidden} outputs: a draft head reads [h ; e], i.e. \
                 twice its width",
                fc.in_features()
            )));
        }
        let eps = cfg.rms_norm_eps.unwrap_or(backbone.rms_norm_eps);
        let rope_theta = cfg.rope_theta.unwrap_or(backbone.rope_theta);
        let n_heads = cfg
            .num_attention_heads
            .unwrap_or(backbone.num_attention_heads);
        let n_kv_heads = cfg
            .num_key_value_heads
            .unwrap_or(backbone.num_key_value_heads);
        let head_dim = cfg.head_dim.unwrap_or(backbone.head_dim);
        let block_cfg = BlockConfig {
            hidden,
            n_heads,
            n_kv_heads,
            head_dim,
            intermediate: cfg.inter_size,
            rms_eps: eps,
        };

        let mut blocks = vec![load_layer(raw, "eagle", 0, block_cfg, quant)?];
        // Extra EAGLE-3 layers: stop at the first missing one, whatever `num_layers` says.
        let mut extra = 0usize;
        while raw.contains_key(&format!("eagle.extra_layers.{extra}.input_norm.weight")) {
            blocks.push(load_layer(
                raw,
                &format!("eagle.extra_layers.{extra}"),
                extra + 1,
                block_cfg,
                quant,
            )?);
            extra += 1;
        }
        let out_norm = take(raw, "eagle.out_norm.weight")?;
        if out_norm.dims() != [hidden] {
            return Err(Error::Msg(format!(
                "`eagle.out_norm.weight` has shape {:?}, expected [{hidden}]",
                out_norm.shape()
            )));
        }
        let shortlist = match &cfg.shortlist_ids {
            Some(ids) if !ids.is_empty() && raw.contains_key("eagle.shortlist_head.weight") => {
                let q = cfg
                    .shortlist_quantization
                    .map(QuantSpec::try_from)
                    .transpose()?
                    .or(quant);
                let head = Linear::load(raw, "eagle.shortlist_head", q)?;
                if head.in_features() != hidden || head.out_features() != ids.len() {
                    return Err(Error::Msg(format!(
                        "`eagle.shortlist_head` is {} -> {}, expected {hidden} -> {} (one row per \
                         shortlist id)",
                        head.in_features(),
                        head.out_features(),
                        ids.len()
                    )));
                }
                Some((head, ids.clone()))
            }
            _ => None,
        };

        let dtype = out_norm.dtype();
        let rope = RopeTables::new(head_dim, rope_theta, MAX_POSITIONS, out_norm.device())?;
        #[allow(clippy::cast_precision_loss)] // head sizes are tiny
        let scale = 1.0 / (head_dim as f32).sqrt();
        Ok(Self {
            fc,
            kv_shape: KvShape {
                layers: blocks.len(),
                n_kv: n_kv_heads,
                head_dim,
                dtype,
            },
            blocks,
            out_norm,
            shortlist,
            rope,
            hidden,
            eps,
            scale,
            dtype,
        })
    }

    /// Number of transformer layers of the head (`1` or `2`).
    #[must_use]
    pub fn num_layers(&self) -> usize {
        self.blocks.len()
    }

    /// Width of the hidden states the head reads and writes (the backbone's hidden size).
    #[must_use]
    pub const fn hidden_size(&self) -> usize {
        self.hidden
    }

    /// The device of the weights.
    #[must_use]
    pub fn device(&self) -> &Device {
        self.out_norm.device()
    }

    /// Whether the head has its own Top-K output head (otherwise projection is the backbone's
    /// tied `lm_head`).
    #[must_use]
    pub const fn has_shortlist_head(&self) -> bool {
        self.shortlist.is_some()
    }

    /// Projects `h_hat` (`[1, 1, D]`) through the Top-K shortlist head and returns the vocabulary
    /// id of the highest-scoring row (the first one on a tie), or `Ok(None)` when the head
    /// delegates projection to the backbone's `lm_head`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch, or when the argmax index has no id.
    pub fn project_shortlist_argmax(&self, h_hat: &Tensor) -> Result<Option<i32>> {
        let Some((head, ids)) = &self.shortlist else {
            return Ok(None);
        };
        let logits = head
            .forward(&to_dtype(h_hat, self.dtype)?)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        let mut best: Option<(usize, f32)> = None;
        for (i, &v) in logits.iter().enumerate() {
            if best.is_none_or(|(_, b)| v > b) {
                best = Some((i, v));
            }
        }
        let (idx, _) = best.ok_or_else(|| Error::Msg("empty shortlist logits".into()))?;
        ids.get(idx).copied().map(Some).ok_or_else(|| {
            Error::Msg(format!(
                "eagle shortlist argmax {idx} out of bounds (len={})",
                ids.len()
            ))
        })
    }

    /// A fresh, empty [`EagleKvState`] on the device of the head, one cache per layer.
    ///
    /// # Errors
    ///
    /// Fails when the device cannot allocate the state.
    pub fn new_kv_state(&self) -> Result<EagleKvState> {
        Ok(EagleKvState {
            arena: KvArena::new(self.kv_shape, KV_CAPACITY, self.device())?,
        })
    }

    /// Advances the head by one chunk (`h_step` `[1, L, D]` hidden states and `tok_emb_step`
    /// `[1, L, D]` shifted token embeddings) over the incremental KV state and returns the
    /// RMS-normalized hidden state of the chunk's final row, `[1, 1, D]` in the dtype of the head.
    /// A failed step leaves the state as it was.
    ///
    /// # Errors
    ///
    /// Fails when the inputs are not two `[1, L, D]` tensors of the head's width, on a dtype or
    /// device mismatch, or when the sequence outgrows the rotary tables.
    pub fn step_draft(
        &self,
        h_step: &Tensor,
        tok_emb_step: &Tensor,
        kv: &mut EagleKvState,
    ) -> Result<Tensor> {
        let (batch, step_len, width) = h_step.dims3()?;
        if batch != 1
            || step_len == 0
            || width != self.hidden
            || tok_emb_step.dims() != h_step.dims()
        {
            return Err(Error::Msg(format!(
                "eagle step: expected two [1, L, {}] tensors, got hidden {:?} and embeddings {:?}",
                self.hidden,
                h_step.shape(),
                tok_emb_step.shape()
            )));
        }
        let fused = Tensor::cat(
            &[
                &to_dtype(h_step, self.dtype)?,
                &to_dtype(tok_emb_step, self.dtype)?,
            ],
            2,
        )?;
        let mut x = self.fc.forward(&fused)?;
        let positions = self.rope.offset(kv.offset(), 1)?;
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &positions,
            lora_scales: &[],
        };
        let step = kv.arena.begin(step_len)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            x = block.forward(&x, &ctx, |q, k, v| step.attend(layer, q, k, v, self.scale))?;
        }
        kv.arena.commit(step)?;
        rms_norm(&x.narrow(1, step_len - 1, 1)?, &self.out_norm, self.eps)
    }
}

/// Moves the tensors of the draft layer `src` (`eagle`, `eagle.extra_layers.1`) to the Qwen3
/// names of layer `index` and loads it as a kit block.
fn load_layer(
    raw: &mut RawTensors,
    src: &str,
    index: usize,
    cfg: BlockConfig,
    quant: Option<QuantSpec>,
) -> Result<Qwen3Block> {
    let dst = format!("eagle_layer.{index}");
    let moves: Vec<(String, String)> = raw
        .keys()
        .filter_map(|key| {
            let rest = key.strip_prefix(src)?.strip_prefix('.')?;
            Some((key.clone(), format!("{dst}.{}", qwen3_name(rest)?)))
        })
        .collect();
    for (from, to) in moves {
        if let Some(tensor) = raw.remove(&from) {
            raw.insert(to, tensor);
        }
    }
    Qwen3Block::load(raw, &dst, cfg, quant)
}

/// The Qwen3 spelling of a draft-layer tensor (`q_proj.scales` -> `self_attn.q_proj.scales`);
/// `None` for everything that is not a per-layer tensor (`fc.*`, `out_norm.*`,
/// `shortlist_head.*`, `extra_layers.*`).
fn qwen3_name(rest: &str) -> Option<String> {
    let (stem, field) = rest.split_once('.')?;
    let name = match stem {
        "input_norm" => "input_layernorm".to_owned(),
        "post_norm" => "post_attention_layernorm".to_owned(),
        "q_proj" | "k_proj" | "v_proj" | "o_proj" | "q_norm" | "k_norm" => {
            format!("self_attn.{stem}")
        }
        "gate_proj" | "up_proj" | "down_proj" => format!("mlp.{stem}"),
        _ => return None,
    };
    Some(format!("{name}.{field}"))
}

/// `t` in `dtype` (a clone when it already is).
fn to_dtype(t: &Tensor, dtype: DType) -> Result<Tensor> {
    if t.dtype() == dtype {
        Ok(t.clone())
    } else {
        t.to_dtype(dtype)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::type_complexity
)]
mod tests {
    use super::*;
    use crate::device::{
        name,
        testing::{devices, diff, noise, tensor, to_f32},
    };

    const D: usize = 64;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 16;
    const INTER: usize = 96;
    const THETA: f32 = 1e4;
    const EPS: f32 = 1e-6;

    fn backbone() -> EagleBackboneShape {
        EagleBackboneShape {
            num_attention_heads: NH,
            num_key_value_heads: NKV,
            head_dim: HD,
            rms_norm_eps: EPS,
            rope_theta: THETA,
        }
    }

    fn config() -> EagleConfig {
        EagleConfig {
            inter_size: INTER,
            ..EagleConfig::default()
        }
    }

    /// The prefix of the tensors of draft layer `layer` (`eagle`, `eagle.extra_layers.0`, ...).
    fn prefix(layer: usize) -> String {
        if layer == 0 {
            "eagle".to_owned()
        } else {
            format!("eagle.extra_layers.{}", layer - 1)
        }
    }

    /// Host (f32) copy of a synthetic head with DENSE projections, so that an f64 reference can
    /// read the very weights the kernels use.
    struct Weights {
        layers: usize,
        by_name: Vec<(String, Vec<usize>, Vec<f32>)>,
        seed: u64,
    }

    impl Weights {
        fn new(layers: usize, shortlist: Option<usize>) -> Self {
            let mut w = Self {
                layers,
                by_name: Vec::new(),
                seed: 100,
            };
            w.mat("eagle.fc.weight", D, 2 * D);
            for layer in 0..layers {
                let p = prefix(layer);
                w.mat(&format!("{p}.q_proj.weight"), NH * HD, D);
                w.mat(&format!("{p}.k_proj.weight"), NKV * HD, D);
                w.mat(&format!("{p}.v_proj.weight"), NKV * HD, D);
                w.mat(&format!("{p}.o_proj.weight"), D, NH * HD);
                w.mat(&format!("{p}.gate_proj.weight"), INTER, D);
                w.mat(&format!("{p}.up_proj.weight"), INTER, D);
                w.mat(&format!("{p}.down_proj.weight"), D, INTER);
                w.norm(&format!("{p}.input_norm.weight"), D);
                w.norm(&format!("{p}.post_norm.weight"), D);
                w.norm(&format!("{p}.q_norm.weight"), HD);
                w.norm(&format!("{p}.k_norm.weight"), HD);
            }
            w.norm("eagle.out_norm.weight", D);
            if let Some(k) = shortlist {
                w.mat("eagle.shortlist_head.weight", k, D);
            }
            w
        }

        fn mat(&mut self, name: &str, n: usize, k: usize) {
            self.seed += 1;
            let v = noise(n * k, self.seed, 0.2);
            self.by_name.push((name.to_owned(), vec![n, k], v));
        }

        fn norm(&mut self, name: &str, n: usize) {
            self.seed += 1;
            let v = noise(n, self.seed, 0.3).iter().map(|x| x + 1.0).collect();
            self.by_name.push((name.to_owned(), vec![n], v));
        }

        fn raw(&self, dtype: DType, device: &Device) -> RawTensors {
            self.by_name
                .iter()
                .map(|(n, shape, v)| (n.clone(), tensor(v, shape, dtype, device).unwrap()))
                .collect()
        }

        /// The weight `name` as rounded to `dtype` (what the kernels see), widened to f64.
        fn get(&self, name: &str, dtype: DType) -> Vec<f64> {
            let (_, shape, v) = self.by_name.iter().find(|(n, ..)| n == name).unwrap();
            let t = tensor(v, shape, dtype, &Device::Cpu).unwrap();
            to_f32(&t).unwrap().iter().map(|&x| f64::from(x)).collect()
        }

        /// A safetensors file with the tensors of the head (`dtype` on disk) in `dir`.
        fn write(&self, dir: &Path, dtype: DType) -> std::path::PathBuf {
            let tensors = self.raw(dtype, &Device::Cpu);
            let path = dir.join("eagle_ghost.safetensors");
            candle_core::safetensors::save(&tensors, &path).unwrap();
            path
        }
    }

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chime-candle-eagle-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn matmul_t(x: &[f64], rows: usize, k: usize, w: &[f64], n: usize) -> Vec<f64> {
        let mut y = vec![0f64; rows * n];
        for r in 0..rows {
            for j in 0..n {
                y[r * n + j] = (0..k).map(|i| x[r * k + i] * w[j * k + i]).sum();
            }
        }
        y
    }

    fn rms_rows(x: &[f64], n: usize, w: &[f64], eps: f64) -> Vec<f64> {
        x.chunks(n)
            .flat_map(|row| {
                let ms = row.iter().map(|v| v * v).sum::<f64>() / n as f64;
                let inv = 1.0 / (ms + eps).sqrt();
                row.iter().zip(w).map(move |(v, g)| v * inv * g)
            })
            .collect()
    }

    /// f64 reference of the whole head over `n` input rows `(h[r], e[r])` (`[n, D]` each), with
    /// full recomputation and a causal mask: the final-normed output of EVERY row, `[n, D]`.
    fn reference(w: &Weights, dtype: DType, h: &[f64], e: &[f64], n: usize) -> Vec<f64> {
        let get = |name: &str| w.get(name, dtype);
        let eps = f64::from(EPS);
        let mut fused = Vec::with_capacity(n * 2 * D);
        for r in 0..n {
            fused.extend_from_slice(&h[r * D..(r + 1) * D]);
            fused.extend_from_slice(&e[r * D..(r + 1) * D]);
        }
        let mut x = matmul_t(&fused, n, 2 * D, &get("eagle.fc.weight"), D);
        for layer in 0..w.layers {
            let p = prefix(layer);
            let hn = rms_rows(&x, D, &get(&format!("{p}.input_norm.weight")), eps);
            let q = matmul_t(&hn, n, D, &get(&format!("{p}.q_proj.weight")), NH * HD);
            let k = matmul_t(&hn, n, D, &get(&format!("{p}.k_proj.weight")), NKV * HD);
            let v = matmul_t(&hn, n, D, &get(&format!("{p}.v_proj.weight")), NKV * HD);
            // [n, heads, d] -> per-head norm -> rotate half at the row index -> [heads, n, d]
            let prep = |t: &[f64], heads: usize, norm: &str| -> Vec<f64> {
                let nw = get(&format!("{p}.{norm}.weight"));
                let normed = rms_rows(t, HD, &nw, eps);
                let half = HD / 2;
                let mut out = vec![0f64; heads * n * HD];
                for pos in 0..n {
                    for hd in 0..heads {
                        let src = &normed[(pos * heads + hd) * HD..][..HD];
                        let dst = &mut out[(hd * n + pos) * HD..][..HD];
                        for i in 0..half {
                            let f = f64::from(THETA).powf(-2.0 * i as f64 / HD as f64);
                            let (s, c) = (pos as f64 * f).sin_cos();
                            dst[i] = src[i] * c - src[i + half] * s;
                            dst[i + half] = src[i + half] * c + src[i] * s;
                        }
                    }
                }
                out
            };
            let qh = prep(&q, NH, "q_norm");
            let kh = prep(&k, NKV, "k_norm");
            let scale = 1.0 / (HD as f64).sqrt();
            let mut attn = vec![0f64; n * NH * HD];
            for hq in 0..NH {
                let kvh = hq / (NH / NKV);
                for i in 0..n {
                    let qrow = &qh[(hq * n + i) * HD..][..HD];
                    let scores: Vec<f64> = (0..=i)
                        .map(|j| {
                            let krow = &kh[(kvh * n + j) * HD..][..HD];
                            scale * qrow.iter().zip(krow).map(|(a, b)| a * b).sum::<f64>()
                        })
                        .collect();
                    let top = scores.iter().copied().fold(f64::MIN, f64::max);
                    let exps: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                    let total: f64 = exps.iter().sum();
                    for (j, ex) in exps.iter().enumerate() {
                        let vrow = &v[(j * NKV + kvh) * HD..][..HD];
                        for d in 0..HD {
                            attn[(i * NH + hq) * HD + d] += ex / total * vrow[d];
                        }
                    }
                }
            }
            let o = matmul_t(&attn, n, NH * HD, &get(&format!("{p}.o_proj.weight")), D);
            let x1: Vec<f64> = x.iter().zip(&o).map(|(a, b)| a + b).collect();
            let h2 = rms_rows(&x1, D, &get(&format!("{p}.post_norm.weight")), eps);
            let gate = matmul_t(&h2, n, D, &get(&format!("{p}.gate_proj.weight")), INTER);
            let up = matmul_t(&h2, n, D, &get(&format!("{p}.up_proj.weight")), INTER);
            let act: Vec<f64> = gate
                .iter()
                .zip(&up)
                .map(|(g, u)| g / (1.0 + (-g).exp()) * u)
                .collect();
            let down = matmul_t(&act, n, INTER, &get(&format!("{p}.down_proj.weight")), D);
            x = x1.iter().zip(&down).map(|(a, b)| a + b).collect();
        }
        rms_rows(&x, D, &get("eagle.out_norm.weight"), eps)
    }

    fn rows(seed: u64, n: usize, dtype: DType) -> Vec<f64> {
        let t = tensor(&noise(n * D, seed, 1.0), &[n, D], dtype, &Device::Cpu).unwrap();
        to_f32(&t).unwrap().iter().map(|&x| f64::from(x)).collect()
    }

    fn as_tensor(rows: &[f64], n: usize, dtype: DType, device: &Device) -> Tensor {
        let v: Vec<f32> = rows.iter().map(|&x| x as f32).collect();
        tensor(&v, &[1, n, D], dtype, device).unwrap()
    }

    fn assert_close(what: &str, got: &Tensor, want: &[f64], tol: (f32, f32)) {
        let got = to_f32(got).unwrap();
        let want: Vec<f32> = want.iter().map(|&x| x as f32).collect();
        let (max, rms) = diff(&got, &want);
        eprintln!("{what}: max|C-G| {max:.2e}, rms {rms:.2e}");
        assert!(
            max <= tol.0 && rms <= tol.1,
            "{what}: max|C-G| {max:e} (tol {:e}), rms {rms:e} (tol {:e})",
            tol.0,
            tol.1
        );
    }

    /// A chunk of rows, single-row steps that chain the head's own outputs (what a draft run
    /// does), and a rewind: every output equals an f64 recomputation of the whole history, on the
    /// CPU and Metal, one and two layers, F32 and F16 weights.
    #[test]
    fn a_synthetic_head_matches_an_f64_reference_through_chunk_steps_and_a_rewind() {
        for device in devices() {
            // observed on CPU and Metal: F32 2e-6 max / 6e-7 rms, F16 5e-3 max / 2e-3 rms
            for (layers, dtype, tol) in [
                (1, DType::F32, (2e-5, 5e-6)),
                (2, DType::F32, (2e-5, 5e-6)),
                (2, DType::F16, (2e-2, 6e-3)),
            ] {
                let tag = format!("{} layers, {dtype:?}, {}", layers, name(&device));
                let w = Weights::new(layers, None);
                let mut raw = w.raw(dtype, &device);
                let head = EagleDraftHead::from_raw(&mut raw, &config(), backbone()).unwrap();
                assert!(raw.is_empty(), "{tag}: unread tensors {:?}", raw.keys());
                assert_eq!(head.num_layers(), layers);
                assert_eq!(head.hidden_size(), D);
                assert!(!head.has_shortlist_head());

                let l = 5;
                let h_seq = rows(1, l, dtype);
                let emb_init = rows(2, l, dtype);
                let embs: Vec<Vec<f64>> = (0..4).map(|i| rows(10 + i, 1, dtype)).collect();
                let mut kv = head.new_kv_state().unwrap();
                assert_eq!(kv.offset(), 0);

                // step 0: the whole prompt chunk
                let out0 = head
                    .step_draft(
                        &as_tensor(&h_seq, l, dtype, &device),
                        &as_tensor(&emb_init, l, dtype, &device),
                        &mut kv,
                    )
                    .unwrap();
                assert_eq!(out0.dims(), [1, 1, D]);
                assert_eq!(out0.dtype(), dtype);
                assert_eq!(kv.offset(), l);
                let full = reference(&w, dtype, &h_seq, &emb_init, l);
                assert_close(&format!("{tag} step0"), &out0, &full[(l - 1) * D..], tol);

                // steps 1 and 2: one row each, the previous output and a new embedding
                let out0_host: Vec<f64> = to_f32(&out0)
                    .unwrap()
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let step1 = head
                    .step_draft(&out0, &as_tensor(&embs[0], 1, dtype, &device), &mut kv)
                    .unwrap();
                assert_eq!(kv.offset(), l + 1);
                let (mut h1, mut e1) = (h_seq.clone(), emb_init.clone());
                h1.extend_from_slice(&out0_host);
                e1.extend_from_slice(&embs[0]);
                let full1 = reference(&w, dtype, &h1, &e1, l + 1);
                assert_close(&format!("{tag} step1"), &step1, &full1[l * D..], tol);

                let out1_host: Vec<f64> = to_f32(&step1)
                    .unwrap()
                    .iter()
                    .map(|&x| f64::from(x))
                    .collect();
                let step2 = head
                    .step_draft(&step1, &as_tensor(&embs[1], 1, dtype, &device), &mut kv)
                    .unwrap();
                assert_eq!(kv.offset(), l + 2);
                let (mut h2, mut e2) = (h1.clone(), e1.clone());
                h2.extend_from_slice(&out1_host);
                e2.extend_from_slice(&embs[1]);
                let full2 = reference(&w, dtype, &h2, &e2, l + 2);
                assert_close(&format!("{tag} step2"), &step2, &full2[(l + 1) * D..], tol);

                // rewind to the chunk plus one row and step again with another embedding: the
                // stale row of step 2 must not be visible, the positions continue at l + 1
                kv.truncate(l + 1).unwrap();
                assert_eq!(kv.offset(), l + 1);
                kv.truncate(l + 3).unwrap(); // beyond the offset: a no-op
                assert_eq!(kv.offset(), l + 1);
                let alt = head
                    .step_draft(&step1, &as_tensor(&embs[2], 1, dtype, &device), &mut kv)
                    .unwrap();
                assert_eq!(kv.offset(), l + 2);
                let (mut h3, mut e3) = (h1.clone(), e1.clone());
                h3.extend_from_slice(&out1_host);
                e3.extend_from_slice(&embs[2]);
                let full3 = reference(&w, dtype, &h3, &e3, l + 2);
                assert_close(
                    &format!("{tag} after the rewind"),
                    &alt,
                    &full3[(l + 1) * D..],
                    tol,
                );
                // the reference of the history that was rewound away differs: the test can tell
                let (worst, _) = diff(
                    &to_f32(&alt).unwrap(),
                    &full2
                        .iter()
                        .skip((l + 1) * D)
                        .map(|&x| x as f32)
                        .collect::<Vec<_>>(),
                );
                assert!(
                    worst > 10.0 * tol.0,
                    "{tag}: the rewound row left no trace ({worst:e})"
                );
            }
        }
    }

    /// A state is cheap to clone and the clones diverge independently (a draft run that is
    /// abandoned must not disturb the committed state).
    #[test]
    fn cloned_states_diverge_independently() {
        for device in devices() {
            let w = Weights::new(1, None);
            let mut raw = w.raw(DType::F32, &device);
            let head = EagleDraftHead::from_raw(&mut raw, &config(), backbone()).unwrap();
            let (h, e) = (rows(3, 4, DType::F32), rows(4, 4, DType::F32));
            let (ht, et) = (
                as_tensor(&h, 4, DType::F32, &device),
                as_tensor(&e, 4, DType::F32, &device),
            );
            let mut kv = head.new_kv_state().unwrap();
            head.step_draft(&ht, &et, &mut kv).unwrap();
            let mut fork = kv.clone();
            let next = as_tensor(&rows(5, 1, DType::F32), 1, DType::F32, &device);
            let other = as_tensor(&rows(6, 1, DType::F32), 1, DType::F32, &device);
            let a = head.step_draft(&next, &other, &mut fork).unwrap();
            assert_eq!((kv.offset(), fork.offset()), (4, 5));
            // the original state still steps from its 4 rows, to the same value as the fork did
            let b = head.step_draft(&next, &other, &mut kv).unwrap();
            let (max, _) = diff(&to_f32(&a).unwrap(), &to_f32(&b).unwrap());
            assert!(max < 1e-6, "{}: {max:e}", name(&device));
        }
    }

    /// Bad inputs are errors that name the problem, and a failed step leaves the state alone.
    #[test]
    fn bad_steps_are_errors_and_leave_the_state_alone() {
        let device = Device::Cpu;
        let w = Weights::new(1, None);
        let mut raw = w.raw(DType::F32, &device);
        let head = EagleDraftHead::from_raw(&mut raw, &config(), backbone()).unwrap();
        let mut kv = head.new_kv_state().unwrap();
        let ok = as_tensor(&rows(1, 3, DType::F32), 3, DType::F32, &device);
        for (h, e, what) in [
            (
                Tensor::zeros((1, 3, D + 1), DType::F32, &device).unwrap(),
                Tensor::zeros((1, 3, D + 1), DType::F32, &device).unwrap(),
                "width",
            ),
            (
                Tensor::zeros((2, 3, D), DType::F32, &device).unwrap(),
                Tensor::zeros((2, 3, D), DType::F32, &device).unwrap(),
                "batch",
            ),
            (
                ok.clone(),
                ok.narrow(1, 0, 2).unwrap(),
                "length of the embeddings",
            ),
            (
                Tensor::zeros((1, 0, D), DType::F32, &device).unwrap(),
                Tensor::zeros((1, 0, D), DType::F32, &device).unwrap(),
                "empty chunk",
            ),
        ] {
            let err = head.step_draft(&h, &e, &mut kv).unwrap_err().to_string();
            assert!(err.contains("eagle step"), "{what}: {err}");
            assert_eq!(kv.offset(), 0, "{what}: the state moved");
        }
        // a sequence beyond the rotary tables fails cleanly after the chunk that reaches it
        let long = 5000;
        let (h, e) = (
            Tensor::zeros((1, long, D), DType::F32, &device).unwrap(),
            Tensor::zeros((1, long, D), DType::F32, &device).unwrap(),
        );
        assert!(head.step_draft(&h, &e, &mut kv).is_err());
        assert_eq!(kv.offset(), 0);
        let after = head.step_draft(&ok, &ok, &mut kv).unwrap();
        assert_eq!(after.dims(), [1, 1, D]);
        assert_eq!(kv.offset(), 3);
    }

    /// Loading: names are renamed layer by layer, the shortlist head is read when the config
    /// lists ids, nothing is left over, and bad shapes are errors that name the tensor.
    #[test]
    fn loading_checks_the_checkpoint_and_the_shortlist_head() {
        for device in devices() {
            // 2 layers + a shortlist head of 7 rows
            let w = Weights::new(2, Some(7));
            let cfg = EagleConfig {
                shortlist_ids: Some(vec![151_645, 42, 128, 999, 7, 8, 9]),
                ..config()
            };
            let mut raw = w.raw(DType::F32, &device);
            let head = EagleDraftHead::from_raw(&mut raw, &cfg, backbone()).unwrap();
            assert!(raw.is_empty(), "unread tensors {:?}", raw.keys());
            assert_eq!(head.num_layers(), 2);
            assert!(head.has_shortlist_head());

            // the argmax row is mapped through the ids (and the first row wins a tie)
            let h_hat = as_tensor(&rows(9, 1, DType::F32), 1, DType::F32, &device);
            let host: Vec<f64> = to_f32(&h_hat)
                .unwrap()
                .iter()
                .map(|&x| f64::from(x))
                .collect();
            let logits = matmul_t(
                &host,
                1,
                D,
                &w.get("eagle.shortlist_head.weight", DType::F32),
                7,
            );
            let best = (0..7).fold(0, |b, i| if logits[i] > logits[b] { i } else { b });
            let ids = cfg.shortlist_ids.clone().unwrap();
            assert_eq!(
                head.project_shortlist_argmax(&h_hat).unwrap(),
                Some(ids[best])
            );

            // without ids in the config the shortlist tensor stays unread and there is no head
            let mut raw = w.raw(DType::F32, &device);
            let plain = EagleDraftHead::from_raw(&mut raw, &config(), backbone()).unwrap();
            assert!(!plain.has_shortlist_head());
            assert!(raw.contains_key("eagle.shortlist_head.weight"));
            assert_eq!(plain.project_shortlist_argmax(&h_hat).unwrap(), None);

            // a shortlist head whose rows do not match the ids is an error
            let mut raw = w.raw(DType::F32, &device);
            let few = EagleConfig {
                shortlist_ids: Some(vec![1, 2, 3]),
                ..config()
            };
            let err = EagleDraftHead::from_raw(&mut raw, &few, backbone())
                .unwrap_err()
                .to_string();
            assert!(err.contains("shortlist_head") && err.contains('3'), "{err}");

            // an fc that does not read [h ; e], a missing tensor
            let mut raw = w.raw(DType::F32, &device);
            raw.insert(
                "eagle.fc.weight".into(),
                Tensor::zeros((D, D), DType::F32, &device).unwrap(),
            );
            let err = EagleDraftHead::from_raw(&mut raw, &config(), backbone())
                .unwrap_err()
                .to_string();
            assert!(err.contains("eagle.fc") && err.contains("twice"), "{err}");
            let mut raw = w.raw(DType::F32, &device);
            raw.remove("eagle.out_norm.weight");
            let err = EagleDraftHead::from_raw(&mut raw, &config(), backbone())
                .unwrap_err()
                .to_string();
            assert!(err.contains("eagle.out_norm.weight"), "{err}");
            // a head count that does not match the weights names the layer
            let mut raw = w.raw(DType::F32, &device);
            let wrong = EagleBackboneShape {
                num_attention_heads: NH + 4,
                ..backbone()
            };
            let err = EagleDraftHead::from_raw(&mut raw, &config(), wrong)
                .unwrap_err()
                .to_string();
            assert!(err.contains("eagle_layer.0"), "{err}");
        }
    }

    /// The file path of loading: the file next to its `eagle_config.json`, F16 on disk.
    #[test]
    fn a_head_loads_from_a_file_with_its_config() {
        let dir = scratch("file");
        let w = Weights::new(1, None);
        let st = w.write(&dir, DType::F16);
        let cfg_path = dir.join("eagle_config.json");
        std::fs::write(
            &cfg_path,
            format!(r#"{{"num_layers": 1, "inter_size": {INTER}}}"#),
        )
        .unwrap();
        for device in devices() {
            let head = EagleDraftHead::load(&st, Some(&cfg_path), backbone(), &device).unwrap();
            assert_eq!(head.dtype, DType::F16);
            assert_eq!(head.device().is_cpu(), device.is_cpu());
            let (h, e) = (rows(1, 3, DType::F16), rows(2, 3, DType::F16));
            let mut kv = head.new_kv_state().unwrap();
            let out = head
                .step_draft(
                    &as_tensor(&h, 3, DType::F16, &device),
                    &as_tensor(&e, 3, DType::F16, &device),
                    &mut kv,
                )
                .unwrap();
            let want = reference(&w, DType::F16, &h, &e, 3);
            assert_close(
                &format!("file on {}", name(&device)),
                &out,
                &want[2 * D..],
                (2e-2, 6e-3),
            );
            // a missing or wrong config
            assert!(
                EagleDraftHead::load(&dir.join("none.safetensors"), None, backbone(), &device)
                    .is_err()
            );
        }
        // without a config file the defaults apply (inter_size 2048 does not fit this head)
        let err = EagleDraftHead::load(&st, None, backbone(), &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("eagle_layer.0"), "{err}");
        std::fs::write(&cfg_path, b"{not json").unwrap();
        let err = EagleDraftHead::load(&st, Some(&cfg_path), backbone(), &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("invalid"), "{err}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    /// A head and its state can move to another thread (the kit's other public types do: see
    /// `tests/send_sync.rs`).
    #[test]
    fn the_head_and_its_state_are_send_and_sync() {
        fn assert_send_sync<T: Send + Sync>() {}
        assert_send_sync::<EagleDraftHead>();
        assert_send_sync::<EagleKvState>();
        assert_send_sync::<EagleConfig>();
    }

    /// The config schema of `eagle_config.json` (the MLX crate's test, on the same JSON).
    #[test]
    fn eagle_config_deserializes_legacy_and_shortlist() {
        let legacy: EagleConfig =
            serde_json::from_str(r#"{"num_layers": 2, "inter_size": 1536}"#).unwrap();
        assert_eq!(legacy.num_layers, 2);
        assert!(legacy.shortlist_ids.is_none());
        assert!(legacy.shortlist_quantization.is_none());
        let short: EagleConfig = serde_json::from_str(
            r#"{
                "num_layers": 1,
                "inter_size": 1536,
                "quantization": {"group_size": 64, "bits": 4},
                "shortlist_quantization": {"group_size": 64, "bits": 4},
                "shortlist_ids": [151645, 42, 128, 999]
            }"#,
        )
        .unwrap();
        assert_eq!(short.num_layers, 1);
        let q = QuantConfig {
            group_size: 64,
            bits: 4,
        };
        assert_eq!(short.quantization, Some(q));
        assert_eq!(short.shortlist_quantization, Some(q));
        assert_eq!(
            short.shortlist_ids.as_deref(),
            Some(&[151_645, 42, 128, 999][..])
        );
        // the shipped pack's file: unknown keys (`architecture`, `metrics`, ...) are ignored
        let shipped: EagleConfig = serde_json::from_str(
            r#"{"architecture": "eagle_1l_qwen3", "hidden_size": 1024, "inter_size": 2048,
                "step": 3500, "metrics": {"agree_top1": 53.5},
                "quantization": {"bits": 4, "group_size": 64}}"#,
        )
        .unwrap();
        assert_eq!((shipped.num_layers, shipped.inter_size), (1, 2048));
    }

    #[test]
    fn layer_tensors_are_renamed_to_the_qwen3_spelling() {
        let cases = [
            ("input_norm.weight", Some("input_layernorm.weight")),
            ("post_norm.weight", Some("post_attention_layernorm.weight")),
            ("q_proj.scales", Some("self_attn.q_proj.scales")),
            ("o_proj.biases", Some("self_attn.o_proj.biases")),
            ("k_norm.weight", Some("self_attn.k_norm.weight")),
            ("gate_proj.weight", Some("mlp.gate_proj.weight")),
            ("down_proj.weight", Some("mlp.down_proj.weight")),
            ("fc.weight", None),
            ("out_norm.weight", None),
            ("shortlist_head.weight", None),
            ("extra_layers.0.input_norm.weight", None),
            ("weight", None),
        ];
        for (rest, want) in cases {
            assert_eq!(qwen3_name(rest).as_deref(), want, "{rest}");
        }
    }

    /// The 1-layer 4-bit Pinyin ghost head of the shipped pack against the oracle's `eagle` group
    /// (3 prompts, each: a prompt chunk, two single-row steps chained on the head's own outputs,
    /// and a rewind to the chunk plus one row followed by a step with another embedding): 12 judged
    /// tensors and 15 inputs. Judged with the calibrated `candle_tol` on every device against the
    /// shipped MLX build (reference) and the NAX build of the venv. Skips (prints SKIP, passes)
    /// without `CHIME_GOLDEN_DIR` and `CHIME_MODELS`; `CHIME_REQUIRE_FIXTURES=1` turns the skip
    /// into a failure.
    #[test]
    fn the_ghost_pack_reproduces_the_eagle_goldens() {
        use chime_golden::{Golden, judge};

        let require =
            std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0");
        let skip = |what: &str| {
            assert!(
                !require,
                "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
            );
            eprintln!("SKIP: {what}");
        };
        let Some(golden_root) = std::env::var_os("CHIME_GOLDEN_DIR") else {
            return skip("CHIME_GOLDEN_DIR");
        };
        let pack = std::env::var_os("CHIME_MODELS")
            .map(|m| std::path::Path::new(&m).join("base/neural"))
            .filter(|p| p.join("eagle_ghost.safetensors").is_file());
        let Some(pack) = pack else {
            return skip("CHIME_MODELS/base/neural/eagle_ghost.safetensors");
        };
        let cfg: serde_json::Value =
            serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
        let usize_of = |key: &str| usize::try_from(cfg[key].as_u64().unwrap()).unwrap();
        let backbone = EagleBackboneShape {
            num_attention_heads: usize_of("num_attention_heads"),
            num_key_value_heads: usize_of("num_key_value_heads"),
            head_dim: usize_of("head_dim"),
            rms_norm_eps: cfg["rms_norm_eps"].as_f64().unwrap() as f32,
            rope_theta: cfg["rope_theta"].as_f64().unwrap() as f32,
        };
        let on = |data: &[f32], shape: &[usize], device: &Device| {
            tensor(data, shape, DType::F16, device).unwrap()
        };
        for device in devices() {
            let head = EagleDraftHead::load(
                &pack.join("eagle_ghost.safetensors"),
                Some(&pack.join("eagle_config.json")),
                backbone,
                &device,
            )
            .unwrap();
            assert_eq!((head.num_layers(), head.hidden_size()), (1, 1024));
            assert!(!head.has_shortlist_head());
            for build in [Some("alt_mlx_0.32.2"), None] {
                let golden = Golden::open(std::path::Path::new(&golden_root), build).unwrap();
                let group = golden.group("eagle").unwrap();
                let (mut judged, mut inputs, mut failures) = (0usize, 0usize, Vec::new());
                let mut worst = (0f64, 0f64);
                let mut check = |key: String, got: &Tensor| {
                    let want = group.tensor(&key).unwrap();
                    let tol = golden.tolerances().get("eagle", &key).unwrap();
                    let got = to_f32(got).unwrap();
                    let (max, rms) = diff(&got, &want.data);
                    worst.0 = worst.0.max(f64::from(max) / tol.max_abs);
                    worst.1 = worst.1.max(f64::from(rms) / tol.rms);
                    judged += 1;
                    if let Err(e) = judge(
                        &format!("eagle/{key} on {}", name(&device)),
                        &got,
                        &want.data,
                        tol,
                    ) {
                        failures.push(e);
                    }
                };
                for case in group.cases() {
                    let id = case["id"].as_str().unwrap();
                    let mut input = |key: &str| {
                        let t = group.tensor(&format!("{id}.{key}")).unwrap();
                        inputs += 1;
                        on(&t.data, &[1, t.data.len() / 1024, 1024], &device)
                    };
                    let h_seq = input("h_seq");
                    let mut kv = head.new_kv_state().unwrap();
                    let l = h_seq.dim(1).unwrap();
                    let h0 = head
                        .step_draft(&h_seq, &input("emb_init"), &mut kv)
                        .unwrap();
                    assert_eq!(kv.offset(), l);
                    check(format!("{id}.step0.h_new"), &h0);
                    let h1 = head
                        .step_draft(&h0, &input("step1.emb_in"), &mut kv)
                        .unwrap();
                    check(format!("{id}.step1.h_new"), &h1);
                    let h2 = head
                        .step_draft(&h1, &input("step2.emb_in"), &mut kv)
                        .unwrap();
                    check(format!("{id}.step2.h_new"), &h2);
                    assert_eq!(kv.offset(), l + 2);
                    let to_offset =
                        usize::try_from(case["truncate"]["to_offset"].as_u64().unwrap()).unwrap();
                    assert_eq!(to_offset, l + 1);
                    kv.truncate(to_offset).unwrap();
                    let alt = head
                        .step_draft(&h1, &input("trunc.emb_alt"), &mut kv)
                        .unwrap();
                    check(format!("{id}.trunc.step2_alt_h_new"), &alt);
                    assert_eq!(kv.offset(), l + 2);
                }
                eprintln!(
                    "eagle on {} vs {}: {judged} tensors, worst max_abs ratio {:.3}, worst rms \
                     ratio {:.3}",
                    name(&device),
                    build.unwrap_or("primary 0.32.5 NAX"),
                    worst.0,
                    worst.1
                );
                assert_eq!(judged, 12, "eagle has 3 cases x 4 outputs");
                assert_eq!(inputs, 15, "eagle has 3 cases x 5 inputs");
                assert!(failures.is_empty(), "{}", failures.join("\n"));
            }
        }
    }
}
