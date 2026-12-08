//! Candle Qwen3 Instruct decoder (ownership: WS-R): [`CandleChatLm`], the candle implementation of
//! [`ChatLm`].
//!
//! The layers are [`RewriteLayer`] (the kit's `Qwen3Block` arithmetic: fused QKV and gate/up
//! projections, per-head q/k RMS norm, `RoPE`, grouped-query attention, `SwiGLU`, with the rewrite
//! adapter applied in a form that candle's Metal kernels run fast), the cache is one `KvArena` per
//! request, and the weights stay packed 4-bit on the device. The optional rewrite `LoRA` of the MLX
//! engine (`rewrite_lora.safetensors` on `q_proj`, `v_proj`, `o_proj`, `down_proj`, applied unfused
//! as `out += (x A^T) (B^T * scale)`) is loaded here with `A` and `B` cast to `f16` and `B`
//! multiplied by the scale in `f16`, exactly like `take_optional_lora`.
//!
//! # Activation dtype
//!
//! Every activation is `f32` ([`ACTIVATIONS`]); only the weights, scales and biases are narrower.
//! MLX runs the base in `bf16` and promotes the whole network to `f32` once the `LoRA` is
//! mounted, so `f32` is the regime of the shipped variant and, for the bare base, removes the
//! `bf16` rounding noise of the reference instead of copying it.
//!
//! # TF32 on the neural accelerators
//!
//! An `f32` product of four or more rows (the prefill) only reaches the neural accelerators of the
//! M5 at the precision of TF32, so the model asks for it when it loads, on a GPU that has them
//! (`chime_candle::tf32::allow_for`, the policy of the kit and its one switch: a decision of the
//! maintainer of 2026-12-08, and an explicit `CANDLE_METAL_ALLOW_TF32` in the environment wins).
//! Every other GPU and the CPU compute at the precision of `f32`, exactly as before. The products
//! of one row of the decode step never take the accelerators, so TF32 is a matter of the prefill:
//! on the real packs (`tf32_against_f32_on_the_real_packs`, two processes with
//! `CANDLE_METAL_ALLOW_TF32=0` and `=1`) the logits of the prefill of the dumped prompts differ
//! from those of `f32` by 4.6e-4 to 2.8e-3 of their rms (at most 0.046 on a logit, slope of the
//! TF32 values on the `f32` ones 0.9997 to 1.0007) and the greedy decode of every dumped prompt of
//! both variants has the same tokens as with `f32` (the closest step of those decodes has a margin
//! of 0.11 between its two largest logits). The gates R.1 and R.2 pass with it. That is a statement
//! about those prompts: TF32 moves the decisions that are within a rounding of a tie, and a wider
//! sample (66 prompts with and without the `LoRA`, 132 greedy decodes) took another token in 2 of
//! them, at margins of 0.016 and 0.0013 of the `f32` run (`chime_candle::tf32` has the numbers).
//!
//! # No synchronization inside a token
//!
//! `forward_tokens` encodes the whole step (embedding, every layer, final norm, `lm_head` of the
//! last row) without waiting for the device; the only synchronization of a token is the readback
//! of the sampled id (or of the logits for non-greedy sampling) in `sample_next`. The device
//! submits what is encoded in command buffers of `CANDLE_METAL_COMPUTE_PER_BUFFER` kernels (50 by
//! default, read when the device is created): a decode step is about 25 kernels per layer with
//! the rewrite `LoRA` and 16 without (by construction).

use std::{
    fs,
    path::Path,
    sync::{
        Arc, Mutex, PoisonError, RwLock,
        atomic::{AtomicUsize, Ordering},
    },
};

use chime_candle::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{self, DType, Device, Tensor},
    embedding::Embedding,
    kv::KvShape,
    loader::{self, RawTensors},
    norm::rms_norm,
    profile,
    quant::{Linear, QuantSpec},
    rope::RopeTables,
    tf32,
};
use chime_nn::QuantConfig;
use serde::Deserialize;

use super::{
    ahead::{self, Ahead, CandleLogits},
    backend_error,
    kv::CandleKv,
    layer::RewriteLayer,
    pack_error, sample,
};
use crate::{ChatLm, Qwen3Config, RewriteError, SamplingConfig};

/// Dtype of every activation of the network (see the module docs). `pub(super)`: the tests pin it
/// to the table of the TF32 policy (`chime_candle::tf32::Engine::gpu_activations`).
pub(super) const ACTIVATIONS: DType = DType::F32;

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
    layers: Vec<RewriteLayer>,
    final_norm: Tensor,
    lm_head: Linear,
    /// Grown on demand by [`Self::rope_tables`].
    rope: RwLock<RopeTables>,
}

impl ChatLm for CandleChatLm {
    type Kv = CandleKv;
    /// The last position's logits `[vocab_size]` on the device (they dereference to the tensor).
    type Logits = CandleLogits;

    fn load(model_dir: &Path, cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        Self::load_on(model_dir, cfg, &device::default_device())
    }

    fn new_kv(&self) -> CandleKv {
        CandleKv::default()
    }

    /// One step over `tokens` after the cached positions. After a greedy `sample_next` the step
    /// after it is launched too, before the host has the token it consumes (see `ahead.rs`).
    fn forward_tokens(
        &self,
        tokens: &[i32],
        kv: &mut CandleKv,
    ) -> Result<CandleLogits, RewriteError> {
        let ids = token_ids(tokens)?;
        // The step that ran ahead of the host is the answer when the host's token is the one it
        // consumed; otherwise the cache goes back to before it.
        if let Some(ahead) = kv.ahead.take() {
            if ids.len() == 1 && ahead.source.value() == Some(ids[0]) {
                let result = ahead.logits;
                self.run_ahead(&result, kv)?;
                kv.last = Some(Arc::clone(result.slot()));
                return Ok(result);
            }
            kv.rewind(ahead.base).map_err(backend_error)?;
        }
        let logits = CandleLogits::new(self.forward(&ids, kv)?);
        if ids.len() == 1
            && ahead::enabled()
            && self.overlaps(kv)
            && kv.last.as_ref().is_some_and(|slot| slot.was_greedy())
        {
            self.run_ahead(&logits, kv)?;
        }
        kv.last = Some(Arc::clone(logits.slot()));
        Ok(logits)
    }

    fn sample_next(
        &self,
        logits: &CandleLogits,
        sampling: &SamplingConfig,
        rng_state: &mut u64,
    ) -> Result<u32, RewriteError> {
        sample::next_token_of(logits, sampling, rng_state)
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
        let _profile = profile::scope("rewrite load");
        // This model computes in `f32`: on a GPU with the neural accelerators its products of
        // several rows run there at the precision of TF32 (the policy of the kit decides, see
        // the module docs; the decision of a load is of no use to the caller).
        let _ = tf32::allow_for(tf32::Engine::Rewrite, device, ACTIVATIONS);
        // The pipelines of the decoder are created on background threads while the weights load
        // (best effort: the handle is dropped, a failed warm-up never fails the load).
        let spawn = profile::span("prewarm.spawn");
        drop(device::prewarm(device, device::manifests::REWRITE_LM));
        drop(spawn);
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

        let weights_span = profile::span("weights");
        let mut raw = load_weights(model_dir, device, cfg.num_hidden_layers)?;
        drop(weights_span);
        let lora = {
            let _span = profile::span("lora_file");
            load_optional_lora(model_dir)?
        };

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

        let layers_span = profile::span("layers");
        // (no capacity from the count, which `config.json` can set to anything: the loop ends at
        // the first layer that the file lacks)
        let mut layers = Vec::new();
        for idx in 0..cfg.num_hidden_layers {
            let prefix = format!("model.layers.{idx}");
            layers.push(
                RewriteLayer::load(&mut raw, &prefix, block, layer_spec, ACTIVATIONS)
                    .map_err(pack_error)?,
            );
        }
        if let Some(lora) = lora {
            let _span = profile::span("lora");
            mount_adapters(&mut layers, lora, block, device)?;
        }
        drop(layers_span);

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
            layers,
            final_norm,
            lm_head,
            rope: RwLock::new(rope),
        };
        if device::forward_warmup_requested() {
            let _warm_up = profile::span("warm_up");
            lm.warm_up()?;
        }
        Ok(lm)
    }

    /// Runs a short prefill and one decode step on a scratch cache and drops the result: the first
    /// real request then finds every kernel compiled.
    fn warm_up(&self) -> Result<(), RewriteError> {
        let mut kv = self.new_kv();
        let prompt = vec![0u32; WARM_UP_PREFILL];
        self.forward(&prompt, &mut kv)?;
        let logits = self.forward(&[0], &mut kv)?;
        sample::next_token(&logits, &SamplingConfig::greedy(), &mut 0).map(drop)?;
        // the step that runs ahead of the host: the kernels of the device embedding, the argmax and
        // the read of the token (a greedy decode takes this path from its second token on)
        let mut kv = self.new_kv();
        let mut logits = self.forward_tokens(&[0; WARM_UP_PREFILL], &mut kv)?;
        let mut rng = 0;
        for _ in 0..3 {
            let token = self.sample_next(&logits, &SamplingConfig::greedy(), &mut rng)?;
            logits = self.forward_tokens(&[i32::try_from(token).unwrap_or(0)], &mut kv)?;
        }
        self.sample_next(&logits, &SamplingConfig::greedy(), &mut rng)
            .map(drop)
    }

    /// One step over `ids` after the positions cached in `kv`: appends their keys and values to
    /// the cache and returns the logits of the last position.
    fn forward(&self, ids: &[u32], kv: &mut CandleKv) -> Result<Tensor, RewriteError> {
        if ids.is_empty() {
            return Err(RewriteError::Backend {
                backend: "candle",
                message: "forward_tokens needs at least one token".into(),
            });
        }
        let hidden = self
            .embed
            .lookup_batch(ids, 1, ids.len())
            .and_then(|e| e.to_dtype(ACTIVATIONS))
            .map_err(backend_error)?;
        self.run_layers(hidden, kv)
    }

    /// The step that embeds `token` (a `u32 [1]` tensor on the device, the `argmax` of the step
    /// before) after the positions cached in `kv`, without the host having seen the token.
    fn forward_device(&self, token: &Tensor, kv: &mut CandleKv) -> Result<Tensor, RewriteError> {
        let rows = match &self.embed {
            Embedding::Affine { w } => w.gather_dequantize_unchecked(token),
            Embedding::Dense { .. } => self.embed.lookup_ids(token),
        };
        let hidden = rows
            .and_then(|e| e.to_dtype(ACTIVATIONS))
            .and_then(|e| e.reshape((1, 1, self.block.hidden)))
            .map_err(backend_error)?;
        self.run_layers(hidden, kv)
    }

    /// The step of `hidden` `[1, tokens, hidden]` (the embeddings of the tokens) through the
    /// layers, the final norm and the head of the last row.
    fn run_layers(&self, hidden: Tensor, kv: &mut CandleKv) -> Result<Tensor, RewriteError> {
        let ids_len = hidden.dim(1).map_err(backend_error)?;
        let last = ids_len - 1;
        let b = &self.block;
        let shape = KvShape {
            layers: self.layers.len(),
            n_kv: b.n_kv_heads,
            head_dim: b.head_dim,
            dtype: ACTIVATIONS,
        };
        let arena = kv
            .arena_mut(shape, ids_len, &self.device)
            .map_err(backend_error)?;
        let offset = arena.offset();
        let rope = self.rope_tables(offset + ids_len).map_err(backend_error)?;
        let positions = rope.offset(offset, 1).map_err(backend_error)?;
        let ctx = StepCtx {
            rope: &rope,
            positions: &positions,
            lora_scales: &[],
        };
        let scale = b.attn_scale();
        let step = arena.begin(ids_len).map_err(backend_error)?;

        let mut hidden = hidden;
        for (index, layer) in self.layers.iter().enumerate() {
            // The decode step of one token takes the layer handle: the kit offers the whole
            // attention in ONE dispatch (a prefill and every step that the kit does not take run
            // the composed attention through `step.attend`, like the closure form).
            hidden = if ids_len == 1 {
                layer.forward_layer(&hidden, &ctx, step.layer(index, scale))
            } else {
                layer.forward(&hidden, &ctx, |q, k, v| step.attend(index, q, k, v, scale))
            }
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

    /// Whether a step launched ahead of the host can overlap with the host's work: on a GPU. On the
    /// CPU the step would run at once and the one beyond the end of a generation would be a whole
    /// step of waste: the loop is the same without the overlap.
    #[cfg(not(test))]
    fn overlaps(&self, _kv: &CandleKv) -> bool {
        self.device.is_metal()
    }

    /// As above, and a cache that asks for it (the tests of the protocol on the CPU).
    #[cfg(test)]
    fn overlaps(&self, kv: &CandleKv) -> bool {
        self.device.is_metal() || kv.force_ahead
    }

    /// Launches the step that follows `logits` before the host has the token it consumes: starts
    /// the read of the `argmax` of `logits` (committed at once, so that the host's wait for it does
    /// not include the step that follows), then encodes the step that embeds it where it is and
    /// keeps it in `kv.ahead` (see `ahead.rs`).
    fn run_ahead(&self, logits: &CandleLogits, kv: &mut CandleKv) -> Result<(), RewriteError> {
        logits.slot().start_read(logits.tensor())?;
        let token = logits.slot().device_token(logits.tensor())?;
        let base = kv.offset();
        let next = CandleLogits::new(self.forward_device(&token, kv)?);
        kv.ahead = Some(Ahead {
            source: Arc::clone(logits.slot()),
            logits: next,
            base,
        });
        Ok(())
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

/// Mounts the adapters of `lora` (`rewrite_lora.safetensors`, on the CPU) on `layers`. The
/// adapters of a layer are made of tensors of that layer alone, so the layers are prepared on up to
/// eight threads (the conversion of the matrices to the activation type and their transposes are
/// CPU work that took 27 ms for the 28 layers of the shipped adapter).
fn mount_adapters(
    layers: &mut [RewriteLayer],
    lora: RawTensors,
    block: BlockConfig,
    device: &Device,
) -> Result<(), RewriteError> {
    // the tensors of every layer, by the index in their names
    let mut by_layer: Vec<RawTensors> = (0..layers.len()).map(|_| RawTensors::new()).collect();
    for (key, tensor) in lora {
        let index = key
            .strip_prefix("model.layers.")
            .and_then(|rest| rest.split('.').next())
            .and_then(|n| n.parse::<usize>().ok());
        if let Some(layer) = index.and_then(|i| by_layer.get_mut(i)) {
            layer.insert(key, tensor);
        }
    }
    let by_layer: Vec<Mutex<RawTensors>> = by_layer.into_iter().map(Mutex::new).collect();
    let made = parallel(layers.len(), |idx| {
        let mut raw = by_layer[idx].lock().unwrap_or_else(PoisonError::into_inner);
        RewriteLayer::load_lora(
            &mut raw,
            &format!("model.layers.{idx}"),
            &block,
            ACTIVATIONS,
            device,
        )
    });
    for (layer, lora) in layers.iter_mut().zip(made) {
        layer.set_lora(lora.map_err(pack_error)?);
    }
    Ok(())
}

/// Starts a helper thread of [`parallel`] in `scope`: `false` when it cannot be started (the
/// system has no thread to give, or, in the tests, the thread-local switch below says so).
fn start_helper<'scope, 'env>(
    scope: &'scope std::thread::Scope<'scope, 'env>,
    index: usize,
    work: impl FnOnce() + Send + 'scope,
) -> bool {
    #[cfg(test)]
    if parallel_tests::SPAWNS_FAIL.with(std::cell::Cell::get) {
        return false;
    }
    std::thread::Builder::new()
        .name(format!("chime-rewrite-load-{index}"))
        .spawn_scoped(scope, work)
        .is_ok()
}

/// `f(0)` .. `f(n - 1)` on up to eight threads (the calling one included), in order. A thread
/// that cannot be started is a thread fewer, as in the loader of the kit: the calling thread takes
/// the jobs that the others have not (it runs them all when none could be started), and the result
/// is the same.
fn parallel<T: Send>(n: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    let work = || {
        loop {
            let i = next.fetch_add(1, Ordering::Relaxed);
            if i >= n {
                break;
            }
            let value = f(i);
            *slots[i].lock().unwrap_or_else(PoisonError::into_inner) = Some(value);
        }
    };
    let threads = std::thread::available_parallelism()
        .map_or(4, std::num::NonZero::get)
        .min(8)
        .min(n);
    std::thread::scope(|scope| {
        for index in 1..threads {
            let _ = start_helper(scope, index, work);
        }
        work();
    });
    slots
        .into_iter()
        .filter_map(|slot| slot.into_inner().unwrap_or_else(PoisonError::into_inner))
        .collect()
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
fn load_weights(
    model_dir: &Path,
    device: &Device,
    layers: usize,
) -> Result<RawTensors, RewriteError> {
    if !model_dir.join("model.safetensors").is_file()
        && !model_dir.join("model.safetensors.index.json").is_file()
    {
        return Err(RewriteError::InvalidPack(format!(
            "missing model.safetensors or model.safetensors.index.json in {}",
            model_dir.display()
        )));
    }
    // the q/k/v and gate/up projections of a layer are read into one tensor each
    let options = Qwen3Block::fusion_options("model.layers", layers);
    loader::load_sharded_with(model_dir, device, &options).map_err(|e| {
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

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod parallel_tests {
    use std::{cell::Cell, collections::HashSet, sync::Mutex, thread::ThreadId};

    use super::parallel;

    thread_local! {
        /// Set by a test: the helper threads of [`parallel`] started from this thread "cannot be
        /// created" (the system's answer to a thread limit).
        pub(super) static SPAWNS_FAIL: Cell<bool> = const { Cell::new(false) };
    }

    /// The jobs `0..n` give their results in order, and the threads that ran them: with the
    /// helpers failing to start, every job runs on the calling thread and nothing panics (a
    /// `Scope::spawn` panics when the thread cannot be created).
    fn run(n: usize, spawns_fail: bool) -> (Vec<usize>, HashSet<ThreadId>) {
        SPAWNS_FAIL.with(|fail| fail.set(spawns_fail));
        let seen = Mutex::new(HashSet::new());
        let out = parallel(n, |i| {
            seen.lock().unwrap().insert(std::thread::current().id());
            // enough work that a started helper gets a job before the caller has taken them all
            std::thread::sleep(std::time::Duration::from_millis(2));
            i * 3
        });
        SPAWNS_FAIL.with(|fail| fail.set(false));
        (out, seen.into_inner().unwrap())
    }

    #[test]
    fn the_jobs_run_in_order_whether_or_not_the_helper_threads_could_be_started() {
        let want: Vec<usize> = (0..40).map(|i| i * 3).collect();
        let (out, threads) = run(40, false);
        assert_eq!(out, want);
        assert!(
            threads.len() > 1 || std::thread::available_parallelism().is_ok_and(|n| n.get() == 1),
            "the helpers started: more than one thread ran the jobs"
        );
        // no helper could be started: the calling thread does everything, and the answer is the
        // same
        let (out, threads) = run(40, true);
        assert_eq!(out, want);
        assert_eq!(threads, HashSet::from([std::thread::current().id()]));
        // nothing to do, one job
        assert_eq!(run(0, true).0, Vec::<usize>::new());
        assert_eq!(run(1, true).0, vec![0]);
    }
}
