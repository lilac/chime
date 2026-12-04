//! Candle Qwen3 Instruct decoder (ownership: WS-R): [`CandleChatLm`], the candle implementation of
//! [`ChatLm`].
//!
//! The layers are the kit's `Qwen3Block` (fused QKV and gate/up projections, per-head q/k RMS
//! norm, `RoPE`, grouped-query attention, `SwiGLU`), the cache is one `KvArena` per request, and
//! the weights stay packed 4-bit on the device. The optional rewrite `LoRA` of the MLX engine
//! (`rewrite_lora.safetensors` on `q_proj`, `v_proj`, `o_proj`, `down_proj`, applied unfused as
//! `out += (x A^T) (B^T * scale)`) is mounted as one kit adapter per layer with `B` pre-scaled in
//! `f16` exactly like `take_optional_lora`.
//!
//! # Activation dtype
//!
//! Every activation is `f32` ([`ACTIVATIONS`]); only the weights, scales and biases are narrower.
//! MLX runs the base in `bf16` and promotes the whole network to `f32` once the `LoRA` is
//! mounted, so `f32` is the regime of the shipped variant and, for the bare base, removes the
//! `bf16` rounding noise of the reference instead of copying it.
//!
//! # One command stream per token
//!
//! `forward_tokens` encodes the whole step (embedding, every layer, final norm, `lm_head` of the
//! last row) without waiting for the device; the only synchronization of a token is the readback
//! of the sampled id (or of the logits for non-greedy sampling) in `sample_next`.

use std::{
    fs,
    path::Path,
    sync::{PoisonError, RwLock},
};

use chime_candle::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{self, DType, Device, Tensor},
    embedding::Embedding,
    kv::KvShape,
    loader::{self, RawTensors},
    lora::{BlockLoras, LoraAdapterLayer, LoraOverlay},
    norm::rms_norm,
    quant::{Linear, QuantSpec},
    rope::RopeTables,
};
use chime_nn::QuantConfig;
use serde::Deserialize;

use super::{backend_error, kv::CandleKv, pack_error, sample};
use crate::{ChatLm, Qwen3Config, RewriteError, SamplingConfig};

/// Dtype of every activation of the network (see the module docs).
const ACTIVATIONS: DType = DType::F32;

/// Positions the `RoPE` tables cover when the model is loaded; they double when a request needs
/// more (a table row is 512 bytes).
const INITIAL_ROPE_POSITIONS: usize = 4096;

/// Tokens of the prefill that `load` runs (and then discards) so that the Metal kernels of the
/// prefill and decode paths are compiled before the first request instead of during it: more than
/// the 48 rows up to which the matrix-vector family of the quantized matmul is used.
const WARM_UP_PREFILL: usize = 64;

/// Candle Qwen3 Instruct decoder.
#[derive(Debug)]
pub struct CandleChatLm {
    config: Qwen3Config,
    device: Device,
    block: BlockConfig,
    embed: Embedding,
    blocks: Vec<Qwen3Block>,
    final_norm: Tensor,
    lm_head: Linear,
    /// Grown on demand by [`Self::rope_tables`].
    rope: RwLock<RopeTables>,
    /// Scales of the mounted adapters (`[1.0]` with the rewrite `LoRA`, whose scale is folded into
    /// `B` at load; empty without).
    lora_scales: Vec<f32>,
}

impl ChatLm for CandleChatLm {
    type Kv = CandleKv;
    /// The last position's logits `[vocab_size]` on the device.
    type Logits = Tensor;

    fn load(model_dir: &Path, cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        Self::load_on(model_dir, cfg, &device::default_device())
    }

    fn new_kv(&self) -> CandleKv {
        CandleKv::default()
    }

    fn forward_tokens(&self, tokens: &[i32], kv: &mut CandleKv) -> Result<Tensor, RewriteError> {
        let ids = token_ids(tokens)?;
        self.forward(&ids, kv)
    }

    fn sample_next(
        &self,
        logits: &Tensor,
        sampling: &SamplingConfig,
        rng_state: &mut u64,
    ) -> Result<u32, RewriteError> {
        sample::next_token(logits, sampling, rng_state)
    }
}

impl CandleChatLm {
    /// Loads the pack in `model_dir` onto `device`: `model.safetensors` (or the shards of
    /// `model.safetensors.index.json`) and the optional `rewrite_lora.safetensors` with
    /// `rewrite_lora_config.json`.
    ///
    /// # Errors
    ///
    /// Returns [`RewriteError::InvalidPack`] for a missing file or tensor or a shape that
    /// disagrees with `cfg`, and [`RewriteError::Backend`] when the device fails.
    pub(super) fn load_on(
        model_dir: &Path,
        cfg: &Qwen3Config,
        device: &Device,
    ) -> Result<Self, RewriteError> {
        check_dimensions(cfg)?;
        let block = BlockConfig {
            hidden: cfg.hidden_size,
            n_heads: cfg.num_attention_heads,
            n_kv_heads: cfg.num_key_value_heads,
            head_dim: cfg.effective_head_dim(),
            intermediate: cfg.intermediate_size,
            rms_eps: cfg.rms_norm_eps,
        };
        let quant = cfg.effective_quant();
        let layer_spec = quant
            .map(|q| quant_spec(q.bits, q.group_size))
            .transpose()?;
        let embed_spec = quant
            .map(|q| {
                quant_spec(
                    q.embed_bits.unwrap_or(q.bits),
                    q.embed_group_size.unwrap_or(q.group_size),
                )
            })
            .transpose()?;

        let mut raw = load_weights(model_dir, device)?;
        let mut lora = load_optional_lora(model_dir)?;

        let embed =
            Embedding::load(&mut raw, "model.embed_tokens", embed_spec).map_err(pack_error)?;
        if embed.vocab_size() != cfg.vocab_size || embed.dim() != cfg.hidden_size {
            return Err(RewriteError::InvalidPack(format!(
                "model.embed_tokens is {} x {}, config.json says {} x {}",
                embed.vocab_size(),
                embed.dim(),
                cfg.vocab_size,
                cfg.hidden_size
            )));
        }
        let final_norm = take_norm(&mut raw, "model.norm.weight")?;
        let lm_head = if raw.contains_key("lm_head.weight") {
            Linear::load(&mut raw, "lm_head", embed_spec).map_err(pack_error)?
        } else {
            embed.to_tied_linear()
        };
        if lm_head.out_features() != cfg.vocab_size || lm_head.in_features() != cfg.hidden_size {
            return Err(RewriteError::InvalidPack(format!(
                "lm_head is {} -> {}, config.json says {} -> {}",
                lm_head.in_features(),
                lm_head.out_features(),
                cfg.hidden_size,
                cfg.vocab_size
            )));
        }

        let mut blocks = Vec::with_capacity(cfg.num_hidden_layers);
        for idx in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{idx}");
            // Norm weights are stored `bf16`; converting them once keeps a cast out of every norm
            // of every step.
            for name in [
                "input_layernorm",
                "post_attention_layernorm",
                "self_attn.q_norm",
                "self_attn.k_norm",
            ] {
                cast_if_present(&mut raw, &format!("{prefix}.{name}.weight"))?;
            }
            let mut layer =
                Qwen3Block::load(&mut raw, &prefix, block, layer_spec).map_err(pack_error)?;
            if let Some(lora) = lora.as_mut()
                && let Some(loras) = layer_loras(lora, &prefix, device)?
            {
                layer.set_loras(loras);
            }
            blocks.push(layer);
        }

        let rope = RopeTables::new(
            block.head_dim,
            cfg.rope_theta,
            INITIAL_ROPE_POSITIONS,
            device,
        )
        .map_err(backend_error)?;
        let lm = Self {
            config: cfg.clone(),
            device: device.clone(),
            block,
            embed,
            blocks,
            final_norm,
            lm_head,
            rope: RwLock::new(rope),
            lora_scales: if lora.is_some() {
                vec![1.0]
            } else {
                Vec::new()
            },
        };
        lm.warm_up()?;
        Ok(lm)
    }

    /// Runs a short prefill and one decode step on a scratch cache and drops the result: the first
    /// real request then finds every kernel compiled.
    fn warm_up(&self) -> Result<(), RewriteError> {
        let mut kv = self.new_kv();
        let prompt = vec![0u32; WARM_UP_PREFILL];
        self.forward(&prompt, &mut kv)?;
        let logits = self.forward(&[0], &mut kv)?;
        sample::next_token(&logits, &SamplingConfig::greedy(), &mut 0).map(drop)
    }

    /// One step over `ids` after the positions cached in `kv`: appends their keys and values to
    /// the cache and returns the logits of the last position.
    fn forward(&self, ids: &[u32], kv: &mut CandleKv) -> Result<Tensor, RewriteError> {
        let Some(last) = ids.len().checked_sub(1) else {
            return Err(RewriteError::Backend {
                backend: "candle",
                message: "forward_tokens needs at least one token".into(),
            });
        };
        let b = &self.block;
        let shape = KvShape {
            layers: self.blocks.len(),
            n_kv: b.n_kv_heads,
            head_dim: b.head_dim,
            dtype: ACTIVATIONS,
        };
        let arena = kv
            .arena_mut(shape, ids.len(), &self.device)
            .map_err(backend_error)?;
        let offset = arena.offset();
        let rope = self
            .rope_tables(offset + ids.len())
            .map_err(backend_error)?;
        let positions = rope.offset(offset, 1).map_err(backend_error)?;
        let ctx = StepCtx {
            rope: &rope,
            positions: &positions,
            lora_scales: &self.lora_scales,
        };
        let scale = b.attn_scale();
        let step = arena.begin(ids.len()).map_err(backend_error)?;

        let mut hidden = self
            .embed
            .lookup_batch(ids, 1, ids.len())
            .and_then(|e| e.to_dtype(ACTIVATIONS))
            .map_err(backend_error)?;
        for (layer, block) in self.blocks.iter().enumerate() {
            hidden = block
                .forward(&hidden, &ctx, |q, k, v| step.attend(layer, q, k, v, scale))
                .map_err(backend_error)?;
        }
        arena.commit(step).map_err(backend_error)?;

        // Only the last row feeds the head: `[1, 1, hidden]` -> `[vocab]`.
        hidden
            .narrow(1, last, 1)
            .and_then(|h| rms_norm(&h, &self.final_norm, b.rms_eps))
            .and_then(|h| self.lm_head.forward(&h))
            .and_then(|l| l.reshape(self.config.vocab_size))
            .map_err(backend_error)
    }

    /// `RoPE` tables covering at least `needed` positions (doubling when a request outgrows them).
    pub(super) fn rope_tables(&self, needed: usize) -> device::Result<RopeTables> {
        {
            let tables = self.rope.read().unwrap_or_else(PoisonError::into_inner);
            if tables.max_positions() >= needed {
                return Ok(tables.clone());
            }
        }
        let mut tables = self.rope.write().unwrap_or_else(PoisonError::into_inner);
        if tables.max_positions() < needed {
            *tables = RopeTables::new(
                self.block.head_dim,
                self.config.rope_theta,
                needed.next_power_of_two().max(INITIAL_ROPE_POSITIONS),
                &self.device,
            )?;
        }
        Ok(tables.clone())
    }
}

/// Token ids as the `u32` the embedding lookup takes.
fn token_ids(tokens: &[i32]) -> Result<Vec<u32>, RewriteError> {
    tokens
        .iter()
        .map(|&t| {
            u32::try_from(t).map_err(|_| RewriteError::Backend {
                backend: "candle",
                message: format!("negative token id {t}"),
            })
        })
        .collect()
}

fn check_dimensions(cfg: &Qwen3Config) -> Result<(), RewriteError> {
    if cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.num_hidden_layers == 0
        || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || cfg.vocab_size == 0
        || cfg.effective_head_dim() == 0
    {
        return Err(RewriteError::InvalidPack(
            "invalid Qwen3Config dimensions (zero size, layer, head or vocab count)".into(),
        ));
    }
    Ok(())
}

fn quant_spec(bits: i32, group_size: i32) -> Result<QuantSpec, RewriteError> {
    QuantSpec::try_from(QuantConfig { group_size, bits }).map_err(pack_error)
}

/// Loads `model.safetensors`, or the shards named by `model.safetensors.index.json`.
fn load_weights(model_dir: &Path, device: &Device) -> Result<RawTensors, RewriteError> {
    if !model_dir.join("model.safetensors").is_file()
        && !model_dir.join("model.safetensors.index.json").is_file()
    {
        return Err(RewriteError::InvalidPack(format!(
            "missing model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }
    loader::load_sharded(model_dir, device).map_err(|e| {
        RewriteError::InvalidPack(format!(
            "candle load of the weights in {} failed: {e}",
            model_dir.display()
        ))
    })
}

/// Removes the norm weight `key` from `raw` in the activation dtype.
fn take_norm(raw: &mut RawTensors, key: &str) -> Result<Tensor, RewriteError> {
    loader::take(raw, key)
        .and_then(|w| w.to_dtype(ACTIVATIONS))
        .map_err(pack_error)
}

/// Converts the tensor `key` of `raw`, when there is one, to the activation dtype.
fn cast_if_present(raw: &mut RawTensors, key: &str) -> Result<(), RewriteError> {
    if let Some(w) = raw.get_mut(key) {
        *w = w.to_dtype(ACTIVATIONS).map_err(pack_error)?;
    }
    Ok(())
}

/// The scale of the `rewrite_lora_config.json` next to the adapter.
#[derive(Debug, Deserialize)]
struct RewriteLoraConfig {
    #[serde(default)]
    rank: Option<f32>,
    #[serde(default)]
    alpha: Option<f32>,
    #[serde(default)]
    scale: Option<f32>,
}

impl RewriteLoraConfig {
    /// `scale`, else `alpha / rank`, else `1.0` (the rule of the MLX engine).
    fn effective_scale(&self) -> f32 {
        self.scale.unwrap_or(match (self.alpha, self.rank) {
            (Some(a), Some(r)) if r > 0.0 => a / r,
            _ => 1.0,
        })
    }
}

/// The tensors of `rewrite_lora.safetensors` on the CPU, prepared like `take_optional_lora`: `A`
/// and `B` in `f16`, `B` multiplied by the config's scale in `f16`. The kit then mounts the
/// adapter with scale 1. `None` when the pack has no adapter.
fn load_optional_lora(model_dir: &Path) -> Result<Option<RawTensors>, RewriteError> {
    let path = model_dir.join("rewrite_lora.safetensors");
    if !path.is_file() {
        return Ok(None);
    }
    let config_path = model_dir.join("rewrite_lora_config.json");
    let scale = if config_path.is_file() {
        let bytes = fs::read(&config_path).map_err(|e| {
            RewriteError::InvalidPack(format!("failed to read {}: {e}", config_path.display()))
        })?;
        serde_json::from_slice::<RewriteLoraConfig>(&bytes)?.effective_scale()
    } else {
        1.0
    };
    let mut tensors = loader::load_raw_tensors(&path, &Device::Cpu).map_err(|e| {
        RewriteError::InvalidPack(format!("failed to load {}: {e}", path.display()))
    })?;
    let scale_f16 = if (scale - 1.0).abs() < 1e-6 {
        None
    } else {
        Some(
            Tensor::new(scale, &Device::Cpu)
                .and_then(|s| s.to_dtype(DType::F16))
                .map_err(pack_error)?,
        )
    };
    for (name, tensor) in &mut tensors {
        let is_b = name.ends_with(".lora_B") || name.ends_with(".lora_B.weight");
        let is_a = name.ends_with(".lora_A") || name.ends_with(".lora_A.weight");
        if !is_a && !is_b {
            continue;
        }
        let half = tensor.to_dtype(DType::F16).map_err(pack_error)?;
        *tensor = match (&scale_f16, is_b) {
            (Some(s), true) => half.broadcast_mul(s).map_err(pack_error)?,
            _ => half,
        };
    }
    Ok(Some(tensors))
}

/// The adapter of one layer as a kit stack on `device`: the four projections the rewrite `LoRA`
/// targets (`q`, `v`, `o`, `down`; other tensors of the file are ignored like the MLX engine
/// does). `None` when the layer has no adapter tensors.
fn layer_loras(
    lora: &mut RawTensors,
    prefix: &str,
    device: &Device,
) -> Result<Option<BlockLoras>, RewriteError> {
    let mut take = |projection: &str| {
        LoraOverlay::take(lora, &format!("{prefix}.{projection}"), ACTIVATIONS).map_err(pack_error)
    };
    let layer = LoraAdapterLayer {
        q: take("self_attn.q_proj")?,
        v: take("self_attn.v_proj")?,
        o: take("self_attn.o_proj")?,
        down: take("mlp.down_proj")?,
        ..LoraAdapterLayer::default()
    };
    if layer.is_empty() {
        return Ok(None);
    }
    BlockLoras::stack(&[&layer])
        .and_then(|stack| stack.to_device(device))
        .map(Some)
        .map_err(pack_error)
}
