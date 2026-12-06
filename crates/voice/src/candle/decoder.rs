//! Candle Qwen3 text decoder of the ASR device (ownership: WS-V2): [`Decoder`], the candle twin of
//! `MlxAsrDevice::{decoder_forward_hidden, decoder_step, decoder_verify_tokens*,
//! decode_greedy_from_embeds_inner}` (`model.rs`), specified in `golden/voice/ARCHITECTURE.md`
//! sections 5 to 7.
//!
//! # Structure
//!
//! 28 [`Qwen3Block`]s of the kit (fused QKV and gate/up projections over the affine-quantized
//! weights, one fused q/k norm and rotation, grouped-query attention, `SwiGLU`; the optional
//! external `LoRA` overlays of `dec_lora` ride on their projections), the final `RMSNorm` and the
//! tied `lm_head`, which is the embedding table itself (`Embedding::project_logits`, a quantized
//! matmul over the 51,648 rows; there is no `lm_head.weight`). Every call to a kit function is
//! through the kit's API, so the fused kernels of WS-O replace the composed ones without a change
//! here.
//!
//! # One KV arena per call, appended in place
//!
//! A decode owns one [`KvArena`] of the kit: a single preallocated `[2 * 28, n_kv, capacity,
//! head_dim]` buffer in which every layer appends its keys and values in place, so a token never
//! costs a concatenation of the cache. The layers run through the kit's layer handle
//! (`CachedStep::layer` given to `Qwen3Block::forward_layer`), which fuses the q / k norm, the
//! rotation and the cache write into one dispatch where the device has the kernel (the closure form
//! of `Qwen3Block::forward` runs the same math as separate ops). The cache of a single sequence
//! needs none of the kit's beam machinery: `begin` / `layer` / `commit` per step and `truncate`
//! for the speculative rollback (an in-place offset change while the arena is unshared, as it
//! always is here). The arena is leased from a one-slot pool, so a streaming
//! preview every 180 ms neither allocates nor zero-fills the 112 MiB of a 1,024-position cache
//! (28 layers x 2 x 8 heads x 128 x `f16` = 112 KiB per position).
//!
//! # No intermediate synchronization
//!
//! A step is encoded without waiting for the device; the only synchronization of a token is the
//! readback of its `u32` index (`argmax` over the `f16` logits, on the device: the lowest index
//! wins ties, like MLX's `argmax`, so the greedy rule is the same function of the logits). A
//! verification batch reads back one `u32` per verified row, once.
//!
//! What that readback costs, and what would remove it: reading token `t` waits for everything
//! encoded so far (the fork's `to_cpu` commits the current command buffer and waits on it; there
//! is no wait on one earlier buffer), so the host cannot encode step `t + 1` while it waits for
//! token `t`. The reference engine builds step `t + 1` from the symbolic `argmax` of step `t` and
//! `async_eval`s it before it reads token `t` (`ARCHITECTURE.md` section 7), which hides the round
//! trip behind the encoding of the next step. The upper bound of a loop whose tokens never leave
//! the device is the ignored test `bench_device_resident_steps`: on the 0.6B decoder at a cache of
//! 215 positions it measured 2.09 ms per step against 2.40 ms with a readback per token (-13 %,
//! `with-bench-lock`, load 5.5, p50 of 8 runs; about -8 % on the Pro pack, unlocked and therefore
//! indicative only). A pipelined loop needs a non-blocking readback in the fork (a blit committed
//! with the step that makes the token, and a wait on that buffer alone); reading back every few
//! tokens instead wastes up to a chunk of steps at every end of sequence, which eats most of the
//! gain on the short decodes of a streaming preview. `embed_device_ids` and `argmax_last_device`
//! (test-only today) are the two pieces such a loop needs.
//!
//! # Speculative verification
//!
//! A verification pass runs `[anchor, draft..]` as one causal batch padded with token 0 to the
//! fixed length 8 (`pack_spec_verify_ids`, as the reference device does so that every pass uses
//! the same kernels), normalizes and projects the `1 + draft.len()` valid rows and reads back
//! their `argmax`; the padded rows write junk keys beyond the valid offset which the rollback
//! discards. The loop itself is `spec.rs`.
//!
//! # Numerics
//!
//! Activations are `f16` on a GPU, like the reference engine, and `f32` on the CPU, whose matmul
//! has no half-precision kernel (the audio tower makes the same choice, so its features feed the
//! decoder without a cast on either device). The weights stay packed and the matmuls accumulate in
//! `f32` and round once to the activation dtype, like MLX. Greedy token ids therefore agree with
//! the reference wherever its own top-1/top-2 margin is beyond `f16` rounding noise
//! (`golden/voice/tolerances.json`, `parity.asr_decoder`; on the 13 clips x 3 models of the dumps
//! they are equal everywhere, on both devices). A verification pass uses the batch kernels of the
//! quantized matmul where plain decoding uses the single-row ones, so a verified token can differ
//! from a cold one only at a near-tie, exactly as in the reference device
//! (`ARCHITECTURE.md` section 9; the tests replay every verification pass of the dumps).

use std::{
    ops::{Deref, DerefMut},
    sync::{Mutex, PoisonError, RwLock},
};

use chime_candle::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{D, DType, Device, Tensor, cast},
    embedding::Embedding,
    kv::{KvArena, KvShape},
    loader::{RawTensors, take},
    norm::rms_norm,
    profile,
    quant::QuantSpec,
    rope::RopeTables,
};

use super::{
    audio_lora::OverlayMap,
    audio_tower::{activation_dtype, backend_err},
    dec_lora::{LayerDims, layer_overlays, unit_scales},
};
use crate::{
    VoiceError,
    model_config::{PreviewCancel, TextDecoderConfig, VoiceModelConfig},
    spec_decode::{SPEC_VERIFY_LEN, detect_repetition_loop, pack_spec_verify_ids},
};

/// Positions the `RoPE` tables cover when the model is loaded; they double when a request needs
/// more (a table row is 512 bytes).
const INITIAL_ROPE_POSITIONS: usize = 2048;

/// Capacity of the pooled KV arena: a 22-second rolling window is 286 audio rows plus 30 prompt
/// rows plus up to 384 generated ones, so 1,024 positions (112 MiB) cover every call of the
/// product without growing. A larger request grows the arena (one copy, doubling).
const POOLED_ARENA_POSITIONS: usize = 1024;

/// The most generated tokens an arena reserves room for up front (`arena_positions`).
const ARENA_BUDGET_HINT: usize = 1024;

/// The outcome of a decode loop: the ids, the loop flag and the cancellation flag (the triple of
/// `decode_greedy_from_embeds_inner`).
#[derive(Debug, Default)]
pub(super) struct Decoded {
    /// Emitted ids (the forced prefix included); empty when `cancelled`.
    pub(super) ids: Vec<i32>,
    /// A repetition loop was detected and trimmed.
    pub(super) hit_loop: bool,
    /// `PreviewCancel` fired; `ids` is empty.
    pub(super) cancelled: bool,
}

impl Decoded {
    /// The cancelled outcome.
    pub(super) fn cancelled() -> Self {
        Self {
            ids: Vec::new(),
            hit_loop: false,
            cancelled: true,
        }
    }
}

/// The candle Qwen3 decoder of one voice pack.
#[derive(Debug)]
pub(super) struct Decoder {
    device: Device,
    /// Activation dtype (`f16` on a GPU, `f32` on the CPU).
    dtype: DType,
    block: BlockConfig,
    embed: Embedding,
    layers: Vec<Qwen3Block>,
    final_norm: Tensor,
    eos: Vec<i32>,
    hidden: usize,
    /// All ones, one per overlay of the busiest projection (the adapter scale is part of `B`).
    lora_scales: Vec<f32>,
    /// Grown on demand by [`Self::rope_tables`].
    rope: RwLock<RopeTables>,
    rope_theta: f32,
    /// The one pooled KV arena (see the module docs).
    arena: Mutex<Option<KvArena>>,
}

/// A KV arena on loan from the pool of a [`Decoder`]; returned when dropped.
///
/// The pool gets a clone (a reference-count bump) of the arena: the lease's own handle is dropped
/// right after, so the pooled arena is unshared again and rewinds in place at the next lease.
#[derive(Debug)]
pub(super) struct ArenaLease<'a> {
    pool: &'a Mutex<Option<KvArena>>,
    arena: KvArena,
}

impl Deref for ArenaLease<'_> {
    type Target = KvArena;

    fn deref(&self) -> &KvArena {
        &self.arena
    }
}

impl DerefMut for ArenaLease<'_> {
    fn deref_mut(&mut self) -> &mut KvArena {
        &mut self.arena
    }
}

impl Drop for ArenaLease<'_> {
    fn drop(&mut self) {
        *self.pool.lock().unwrap_or_else(PoisonError::into_inner) = Some(self.arena.clone());
    }
}

/// Converts the norm weights of the pack to the activation dtype (a no-op for `f16` on a GPU):
/// the fused q/k norm of the kit block multiplies the activations by them, which needs equal
/// dtypes.
fn cast_norms(raw: &mut RawTensors, layers: usize, dtype: DType) -> Result<(), VoiceError> {
    let mut keys = vec!["model.norm.weight".to_string()];
    for index in 0..layers {
        for name in [
            "input_layernorm",
            "post_attention_layernorm",
            "self_attn.q_norm",
            "self_attn.k_norm",
        ] {
            keys.push(format!("model.layers.{index}.{name}.weight"));
        }
    }
    for key in keys {
        if let Some(weight) = raw.get_mut(&key)
            && weight.dtype() != dtype
        {
            *weight = weight.to_dtype(dtype).map_err(|e| backend_err(&key, e))?;
        }
    }
    Ok(())
}

/// The quantization spec of a component: `None` for 16 bits (dense), else `bits` with groups of
/// `group_size`.
fn quant_spec(bits: i32, group_size: i32) -> Result<Option<QuantSpec>, VoiceError> {
    if bits >= 16 {
        return Ok(None);
    }
    let conv = |v: i32, what: &str| {
        usize::try_from(v)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| VoiceError::InvalidPack(format!("voice_config: invalid {what} {v}")))
    };
    Ok(Some(QuantSpec::new(
        conv(bits, "bit width")?,
        conv(group_size, "group_size")?,
    )))
}

/// Token ids as the `u32` the embedding gather takes.
fn token_ids(ids: &[i32]) -> Result<Vec<u32>, VoiceError> {
    ids.iter()
        .map(|&id| {
            u32::try_from(id).map_err(|_| VoiceError::Backend {
                backend: "candle",
                message: format!("negative token id {id}"),
            })
        })
        .collect()
}

impl Decoder {
    /// Takes the `model.*` tensors out of `raw` (the map of `model.safetensors`, already on the
    /// device the decoder will run on) and the decoder overlays out of `overlays`.
    ///
    /// # Errors
    ///
    /// [`VoiceError::InvalidPack`] for a missing tensor, a shape that disagrees with the
    /// configuration or an overlay that does not fit its projection, [`VoiceError::Backend`] for a
    /// device error.
    pub(super) fn load(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        cfg: &VoiceModelConfig,
        device: &Device,
    ) -> Result<Self, VoiceError> {
        let text = &cfg.text;
        check_dimensions(text)?;
        let block = BlockConfig {
            hidden: text.hidden_size,
            n_heads: text.num_attention_heads,
            n_kv_heads: text.num_key_value_heads,
            head_dim: text.head_dim,
            intermediate: text.intermediate_size,
            rms_eps: text.rms_norm_eps,
        };
        let group = cfg.quantization.group_size;
        let embed_spec = quant_spec(cfg.quantization.embed_bits, group)?;
        let layer_spec = quant_spec(cfg.quantization.decoder_bits, group)?;
        let pack = |what: &str, e: chime_candle::device::Error| {
            VoiceError::InvalidPack(format!("{what}: {e}"))
        };

        let embed_span = profile::span("embedding");
        let embed = Embedding::load(raw, "model.embed_tokens", embed_spec)
            .map_err(|e| pack("model.embed_tokens", e))?;
        drop(embed_span);
        if embed.vocab_size() != text.vocab_size || embed.dim() != text.hidden_size {
            return Err(VoiceError::InvalidPack(format!(
                "model.embed_tokens is {} x {}, voice_config.json says {} x {}",
                embed.vocab_size(),
                embed.dim(),
                text.vocab_size,
                text.hidden_size
            )));
        }
        // Activations are `f16` on a GPU and `f32` on the CPU (like the audio tower: the CPU has no
        // half-precision matmul), the weights stay packed and the norm weights follow.
        let dtype = activation_dtype(device);
        let norms_span = profile::span("cast_norms");
        cast_norms(raw, text.num_hidden_layers, dtype)?;
        drop(norms_span);

        let dims = LayerDims {
            hidden: block.hidden,
            q_dim: block.q_dim(),
            kv_dim: block.kv_dim(),
            intermediate: block.intermediate,
        };
        let layers_span = profile::span("layers");
        let mut depth = 0;
        let mut layers = Vec::with_capacity(text.num_hidden_layers);
        for index in 0..text.num_hidden_layers {
            let prefix = format!("model.layers.{index}");
            // The kit block takes the q and k norms as optional (other Qwen families have none); a
            // Qwen3 decoder needs both, and a pack without them would run a different model
            // without an error, so they are required here (the MLX loader requires them too).
            for norm in ["q_norm", "k_norm"] {
                let key = format!("{prefix}.self_attn.{norm}.weight");
                if !raw.contains_key(&key) {
                    return Err(VoiceError::InvalidPack(format!(
                        "missing tensor `{key}` in model.safetensors"
                    )));
                }
            }
            let mut layer =
                Qwen3Block::load(raw, &prefix, block, layer_spec).map_err(|e| pack(&prefix, e))?;
            let found = layer_overlays(overlays, index, dims)?;
            depth = depth.max(found.depth);
            layer.set_loras(found.loras);
            layers.push(layer);
        }
        drop(layers_span);
        let final_norm =
            take(raw, "model.norm.weight").map_err(|e| pack("model.norm.weight", e))?;
        if final_norm.dims() != [text.hidden_size] {
            return Err(VoiceError::InvalidPack(format!(
                "model.norm.weight has shape {:?}, expected [{}]",
                final_norm.shape(),
                text.hidden_size
            )));
        }
        let rope_span = profile::span("rope_tables");
        let rope = RopeTables::new(
            block.head_dim,
            text.rope_theta,
            INITIAL_ROPE_POSITIONS,
            device,
        )
        .map_err(|e| backend_err("RoPE tables", e))?;
        drop(rope_span);
        Ok(Self {
            device: device.clone(),
            dtype,
            block,
            embed,
            layers,
            final_norm,
            eos: cfg.eos_token_ids.clone(),
            hidden: text.hidden_size,
            lora_scales: unit_scales(depth),
            rope: RwLock::new(rope),
            rope_theta: text.rope_theta,
            arena: Mutex::new(None),
        })
    }

    /// The dtype of the activations and of the prompt embeddings.
    #[cfg(test)]
    pub(super) const fn dtype(&self) -> DType {
        self.dtype
    }

    /// The model dimension (the width of the audio features).
    pub(super) const fn hidden(&self) -> usize {
        self.hidden
    }

    /// Whether `token` ends the generation (`eos_token_ids` of `voice_config.json`).
    pub(super) fn is_eos(&self, token: i32) -> bool {
        self.eos.contains(&token)
    }

    /// `RoPE` tables covering at least `needed` positions (doubling when a request outgrows them).
    fn rope_tables(&self, needed: usize) -> chime_candle::device::Result<RopeTables> {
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
                self.rope_theta,
                needed.next_power_of_two().max(INITIAL_ROPE_POSITIONS),
                &self.device,
            )?;
        }
        Ok(tables.clone())
    }

    /// The geometry of the arenas of a decoder with the text configuration `text` on a device that
    /// computes in `dtype`.
    pub(super) const fn arena_shape(text: &TextDecoderConfig, dtype: DType) -> KvShape {
        KvShape {
            layers: text.num_hidden_layers,
            n_kv: text.num_key_value_heads,
            head_dim: text.head_dim,
            dtype,
        }
    }

    /// Builds the pooled KV arena (see [`Self::pool_arena`]) and waits until it is on the device.
    /// It depends on the configuration alone, so a load can build it on a thread of its own while
    /// the weights are read: the arena is 112 MiB of fresh memory, which the first request would
    /// otherwise wait for.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] when the arena cannot be made.
    pub(super) fn build_arena(shape: KvShape, device: &Device) -> Result<KvArena, VoiceError> {
        let arena = KvArena::new(shape, POOLED_ARENA_POSITIONS, device)
            .map_err(|e| backend_err("KV arena", e))?;
        chime_candle::device::synchronize(device).map_err(|e| backend_err("KV arena", e))?;
        Ok(arena)
    }

    /// Puts `arena`, built by [`Self::build_arena`], into the pool unless there is one already
    /// (or it has the geometry of another decoder).
    pub(super) fn pool_arena(&self, arena: KvArena) {
        let shape = KvShape {
            layers: self.layers.len(),
            n_kv: self.block.n_kv_heads,
            head_dim: self.block.head_dim,
            dtype: self.dtype,
        };
        let mut pool = self.arena.lock().unwrap_or_else(PoisonError::into_inner);
        if pool.is_none() && arena.shape() == shape {
            *pool = Some(arena);
        }
    }

    /// An empty KV arena with room for `needed` positions: the pooled one when it exists (rewound,
    /// grown if it is too small), else a new one. It returns to the pool when dropped.
    pub(super) fn lease(&self, needed: usize) -> Result<ArenaLease<'_>, VoiceError> {
        let pooled = self
            .arena
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let arena = match pooled {
            Some(mut arena) if arena.capacity() >= needed => {
                arena
                    .reset()
                    .map_err(|e| backend_err("KV arena reset", e))?;
                arena
            }
            _ => KvArena::new(
                KvShape {
                    layers: self.layers.len(),
                    n_kv: self.block.n_kv_heads,
                    head_dim: self.block.head_dim,
                    dtype: self.dtype,
                },
                needed.max(POOLED_ARENA_POSITIONS),
                &self.device,
            )
            .map_err(|e| backend_err("KV arena", e))?,
        };
        Ok(ArenaLease {
            pool: &self.arena,
            arena,
        })
    }

    /// Embeds `ids` into `[n, hidden]` activations (an empty list gives `None`).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] for a negative id or a device failure.
    pub(super) fn embed_ids(&self, ids: &[i32]) -> Result<Option<Tensor>, VoiceError> {
        if ids.is_empty() {
            return Ok(None);
        }
        let rows = self
            .embed
            .lookup_slice(&token_ids(ids)?)
            .and_then(|e| cast(&e, self.dtype))
            .map_err(|e| backend_err("token embedding", e))?;
        Ok(Some(rows))
    }

    /// The decoder input `[1, L, hidden]` of an ASR prompt: `[prefix][audio features][suffix]
    /// [forced prefix]` (`decode_greedy_with_prefix_inner`).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] when the features do not have the model width or on a device
    /// failure.
    pub(super) fn prompt_embeds(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Tensor,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
    ) -> Result<Tensor, VoiceError> {
        let (_, width) = audio_feats
            .dims2()
            .map_err(|e| backend_err("audio features", e))?;
        if width != self.hidden {
            return Err(VoiceError::Backend {
                backend: "candle",
                message: format!(
                    "audio features are {width} wide, the decoder takes {}",
                    self.hidden
                ),
            });
        }
        let feats = cast(audio_feats, self.dtype).map_err(|e| backend_err("audio features", e))?;
        let mut parts: Vec<Tensor> = Vec::with_capacity(4);
        parts.extend(self.embed_ids(prefix_ids)?);
        parts.push(feats);
        parts.extend(self.embed_ids(suffix_ids)?);
        parts.extend(self.embed_ids(forced_prefix)?);
        let refs: Vec<&Tensor> = parts.iter().collect();
        Tensor::cat(&refs, 0)
            .and_then(|x| x.unsqueeze(0))
            .map_err(|e| backend_err("prompt embeddings", e))
    }

    /// The decoder input `[1, L, hidden]` of a tokenized text prompt (Pass 2).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] for an empty prompt, a negative id or a device failure.
    pub(super) fn text_embeds(&self, prompt_ids: &[i32]) -> Result<Tensor, VoiceError> {
        self.embed_ids(prompt_ids)?
            .ok_or_else(|| VoiceError::Backend {
                backend: "candle",
                message: "an empty prompt has nothing to decode".into(),
            })?
            .unsqueeze(0)
            .map_err(|e| backend_err("prompt embeddings", e))
    }

    /// One step over `x` `[1, L, hidden]` after the positions cached in `arena`: appends the keys
    /// and values of the `L` tokens in every layer and returns the hidden states `[1, L, hidden]`
    /// before the final norm (`decoder_forward_hidden`).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a shape, dtype or device failure.
    pub(super) fn forward(&self, x: &Tensor, arena: &mut KvArena) -> Result<Tensor, VoiceError> {
        self.forward_inner(x, arena)
            .map_err(|e| backend_err("decoder step", e))
    }

    fn forward_inner(
        &self,
        x: &Tensor,
        arena: &mut KvArena,
    ) -> Result<Tensor, chime_candle::device::Error> {
        let (_, seq, _) = x.dims3()?;
        let offset = arena.offset();
        let rope = self.rope_tables(offset + seq)?;
        let positions = rope.offset(offset, 1)?;
        let ctx = StepCtx {
            rope: &rope,
            positions: &positions,
            lora_scales: &self.lora_scales,
        };
        let scale = self.block.attn_scale();
        let step = arena.begin(seq)?;
        let mut hidden = x.clone();
        for (index, layer) in self.layers.iter().enumerate() {
            hidden = layer.forward_layer(&hidden, &ctx, step.layer(index, scale))?;
        }
        arena.commit(step)?;
        Ok(hidden)
    }

    /// The final norm and the tied head over the hidden states `h` `[1, rows, hidden]`: the logits
    /// `[1, rows, vocab]` in the activation dtype.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a shape, dtype or device failure.
    pub(super) fn logits(&self, h: &Tensor) -> Result<Tensor, VoiceError> {
        rms_norm(h, &self.final_norm, self.block.rms_eps)
            .and_then(|n| self.embed.project_logits(&n))
            .map_err(|e| backend_err("decoder head", e))
    }

    /// The final-normed hidden states `[1, rows, hidden]` and their logits `[1, rows, vocab]`.
    fn normed_logits(&self, h: &Tensor) -> Result<(Tensor, Tensor), VoiceError> {
        let normed = rms_norm(h, &self.final_norm, self.block.rms_eps)
            .map_err(|e| backend_err("decoder final norm", e))?;
        let logits = self
            .embed
            .project_logits(&normed)
            .map_err(|e| backend_err("decoder head", e))?;
        Ok((normed, logits))
    }

    /// The embeddings `[1, n, hidden]` of token ids that live on the device (a `U32` tensor, the
    /// `argmax` of the previous step): the gather reads them in place, without a host round trip
    /// and without checking them (an id outside the table selects a row of zeros).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a dtype or device mismatch.
    #[cfg(test)]
    pub(super) fn embed_device_ids(&self, ids: &Tensor) -> Result<Tensor, VoiceError> {
        let rows = match &self.embed {
            Embedding::Affine { w } => w.gather_dequantize_unchecked(ids),
            Embedding::Dense { .. } => self.embed.lookup_ids(ids),
        }
        .and_then(|e| cast(&e, self.dtype))
        .and_then(|e| e.unsqueeze(0))
        .map_err(|e| backend_err("token embedding", e))?;
        Ok(rows)
    }

    /// The greedy token after the last position of `h` `[1, L, hidden]`, left on the device as a
    /// `U32` tensor `[1]` (no synchronization).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    #[cfg(test)]
    pub(super) fn argmax_last_device(&self, h: &Tensor) -> Result<Tensor, VoiceError> {
        let (_, seq, _) = h.dims3().map_err(|e| backend_err("decoder head", e))?;
        let last = h
            .narrow(1, seq - 1, 1)
            .map_err(|e| backend_err("decoder head", e))?;
        self.logits(&last)?
            .argmax(D::Minus1)
            .and_then(|i| i.flatten_all())
            .map_err(|e| backend_err("argmax", e))
    }

    /// The greedy token after the last position of `h` `[1, L, hidden]` (`decoder_step`): the
    /// index of the largest logit, the lowest on ties, read back to the host (the one
    /// synchronization of a token).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn argmax_last(&self, h: &Tensor) -> Result<i32, VoiceError> {
        let (_, seq, _) = h.dims3().map_err(|e| backend_err("decoder head", e))?;
        let last = h
            .narrow(1, seq - 1, 1)
            .map_err(|e| backend_err("decoder head", e))?;
        let logits = self.logits(&last)?;
        let index = logits
            .argmax(D::Minus1)
            .and_then(|i| i.flatten_all())
            .and_then(|i| i.get(0))
            .and_then(|i| i.to_scalar::<u32>())
            .map_err(|e| backend_err("argmax", e))?;
        i32::try_from(index).map_err(|_| VoiceError::Backend {
            backend: "candle",
            message: format!("token index {index} does not fit an i32"),
        })
    }

    /// The greedy token after every one of the first `valid` rows of `h` `[1, rows, hidden]`, and
    /// the final-normed hidden states of those rows when `want_hidden` (the hidden states an
    /// `EAGLE` drafter reads back): `decoder_verify_tokens_with_hidden`, one synchronization.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn argmax_rows(
        &self,
        h: &Tensor,
        valid: usize,
        want_hidden: bool,
    ) -> Result<(Vec<i32>, Option<Tensor>), VoiceError> {
        let (_, rows, _) = h.dims3().map_err(|e| backend_err("decoder head", e))?;
        let active = if valid < rows {
            h.narrow(1, 0, valid)
                .map_err(|e| backend_err("decoder head", e))?
        } else {
            h.clone()
        };
        let (normed, logits) = self.normed_logits(&active)?;
        let preds = logits
            .argmax(D::Minus1)
            .and_then(|i| i.reshape(valid))
            .and_then(|i| i.to_vec1::<u32>())
            .map_err(|e| backend_err("argmax", e))?;
        let ids = preds
            .into_iter()
            .map(|p| {
                i32::try_from(p).map_err(|_| VoiceError::Backend {
                    backend: "candle",
                    message: format!("token index {p} does not fit an i32"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((ids, want_hidden.then_some(normed)))
    }

    /// Prefills `x` `[1, L, hidden]` into the empty `arena` and returns the first greedy token.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn prefill(&self, x: &Tensor, arena: &mut KvArena) -> Result<i32, VoiceError> {
        let h = self.forward(x, arena)?;
        self.argmax_last(&h)
    }

    /// Feeds `token` after the cached positions and returns the next greedy token.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn step_token(&self, token: i32, arena: &mut KvArena) -> Result<i32, VoiceError> {
        let x = self.text_embeds(&[token])?;
        let h = self.forward(&x, arena)?;
        self.argmax_last(&h)
    }

    /// One verification pass: runs `[anchor, draft..]` (padded to [`SPEC_VERIFY_LEN`] rows when a
    /// draft exists) through the decoder and returns the greedy prediction after each of the
    /// `1 + draft.len()` valid rows, plus their normed hidden states when `want_hidden`. The cache
    /// then holds the padded rows too: the caller rewinds it (`KvArena::truncate`) to the valid
    /// length it keeps.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn verify_batch(
        &self,
        anchor: i32,
        draft: &[i32],
        want_hidden: bool,
        arena: &mut KvArena,
    ) -> Result<(Vec<i32>, Option<Tensor>), VoiceError> {
        let ids = pack_spec_verify_ids(anchor, draft);
        let x = self.text_embeds(&ids)?;
        let h = self.forward(&x, arena)?;
        self.argmax_rows(&h, draft.len() + 1, want_hidden)
    }

    /// Positions to reserve in an arena for a decode of `prompt_len` prompt tokens and `budget`
    /// generated ones: the verification batches write [`SPEC_VERIFY_LEN`] rows past the valid
    /// offset. The reservation is a hint, the arena grows when a decode runs longer, so a huge
    /// budget does not ask for a huge arena (the end of sequence, the repetition guard or the
    /// caller's own limit end a decode long before).
    pub(super) const fn arena_positions(prompt_len: usize, budget: usize) -> usize {
        let budget = if budget < ARENA_BUDGET_HINT {
            budget
        } else {
            ARENA_BUDGET_HINT
        };
        prompt_len
            .saturating_add(budget)
            .saturating_add(SPEC_VERIFY_LEN)
    }

    /// The plain greedy decode from the prompt embeddings `x` `[1, L, hidden]`: prefill, then one
    /// token at a time until an end-of-sequence token, the budget (`max_tokens` beyond the forced
    /// prefix) or a repetition loop. With a non-empty `verify_draft` the draft is verified
    /// losslessly in parallel batches first (`decode_greedy_from_embeds_inner`).
    ///
    /// Cancellation is polled at entry and before every token; a cancelled decode returns
    /// [`Decoded::cancelled`].
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn decode(
        &self,
        x: &Tensor,
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Decoded, VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(Decoded::cancelled());
        }
        let (_, prompt_len, _) = x.dims3().map_err(|e| backend_err("prompt embeddings", e))?;
        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut hit_loop = false;

        let mut arena = self.lease(Self::arena_positions(prompt_len, max_tokens))?;
        let mut cur_tok = self.prefill(x, &mut arena)?;

        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut drafter = crate::spec_decode::PreviewVerifyDrafter::new(verify_draft);
            let outcome = super::spec::verify_loop(
                self,
                &mut drafter,
                cur_tok,
                &mut out_ids,
                total_cap,
                &mut arena,
                cancel,
            )?;
            hit_loop |= outcome.hit_repetition_loop;
            if outcome.cancelled {
                return Ok(Decoded::cancelled());
            }
            if outcome.stopped || out_ids.len() >= total_cap || self.is_eos(outcome.next_tok) {
                return Ok(Decoded {
                    ids: out_ids,
                    hit_loop,
                    cancelled: false,
                });
            }
            cur_tok = outcome.next_tok;
        }

        // Plain greedy for the remaining budget: `cur_tok` is predicted but not yet in the cache.
        let remaining = total_cap.saturating_sub(out_ids.len());
        for step in 0..remaining {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(Decoded::cancelled());
            }
            if self.is_eos(cur_tok) {
                break;
            }
            out_ids.push(cur_tok);
            if let Some(trimmed) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed);
                hit_loop = true;
                break;
            }
            if step + 1 == remaining {
                break;
            }
            cur_tok = self.step_token(cur_tok, &mut arena)?;
        }
        Ok(Decoded {
            ids: out_ids,
            hit_loop,
            cancelled: false,
        })
    }
}

/// Rejects configurations the kernels cannot run with a message that names the field.
fn check_dimensions(text: &TextDecoderConfig) -> Result<(), VoiceError> {
    if text.hidden_size == 0
        || text.intermediate_size == 0
        || text.num_hidden_layers == 0
        || text.num_attention_heads == 0
        || text.num_key_value_heads == 0
        || text.head_dim == 0
        || text.vocab_size == 0
    {
        return Err(VoiceError::InvalidPack(
            "voice_config.json: text hidden_size, intermediate_size, num_hidden_layers, \
             num_attention_heads, num_key_value_heads, head_dim and vocab_size must be positive"
                .into(),
        ));
    }
    if !text
        .num_attention_heads
        .is_multiple_of(text.num_key_value_heads)
    {
        return Err(VoiceError::InvalidPack(format!(
            "voice_config.json: {} query heads is not a multiple of {} key/value heads",
            text.num_attention_heads, text.num_key_value_heads
        )));
    }
    Ok(())
}
