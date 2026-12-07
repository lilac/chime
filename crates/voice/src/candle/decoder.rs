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
//! # No intermediate synchronization, and the token that never leaves the device
//!
//! A step is encoded without waiting for the device. The greedy loop of [`Decoder::decode`] goes
//! further than that: the token of a step is the `argmax` of its logits ([`argmax_last_dim`] of the
//! kit, one dispatch, the lowest index wins ties, like MLX's `argmax`), it stays in memory the host
//! shares, and the embedding lookup of the next step reads it there
//! (`AffineQTensor::gather_dequantize_unchecked`), so that the next step is encoded and committed
//! BEFORE the host has seen the token of the previous one. The host reads each token one step late
//! ([`PendingVec`], the contract is the documentation of that type in the fork): while the device
//! runs step `t + 1` the host handles token `t` (end of sequence, repetition guard, cancellation)
//! and encodes step `t + 2`. The loop is [`Decoder::greedy_tail`]; its argument that the extra step
//! of an end of sequence is harmless is in the documentation of that function. Without the overlap
//! (the CPU, `CHIME_CANDLE_VOICE_PIPELINE=0`) the same loop reads each token before it encodes the
//! next step, which is the synchronous loop of the reference engine (and of the earlier versions
//! of this file, kept as the test reference `decode_synchronous`).
//!
//! What a token costs: the readback of every token used to wait for everything encoded so far, so
//! the host could not encode step `t + 1` while the device ran step `t`, and the device idled from
//! the end of step `t` until the host had seen the token and encoded the first kernels of the
//! next step (`tests/timing.rs`, `bench_device_resident_steps`, `bench_o7b_loops`).
//!
//! # One row per step
//!
//! The layers can run the products of one row fused (the table of [`super::one_row`] says which for
//! which model): the input norm inside the QKV product, the residual add inside the `o_proj` and
//! `down_proj` products, the post-attention norm, the gate/up product and `silu(gate) * up` in one
//! kernel, and the final norm inside the head product: six dispatches per layer (twelve composed),
//! `f32` inside, one rounding. The 0.6B decoder fuses the three products of the layers by default
//! (not the head), the Pro decoder the gate/up product only (nine dispatches per layer, 257 for a
//! step: the norm + QKV and the residual products move a near tie of its replay with the acoustic
//! adapter, see the table of `one_row.rs`); `CHIME_CANDLE_ONE_ROW` chooses otherwise. The
//! attention of the step (the q / k norm, the rotation, the cache write and the attention) is ONE
//! dispatch as well (WS-O7C, `ops::fused_attention`, `CHIME_CANDLE_FUSED_DECODE_ATTN`, the
//! `attention` of the table) in the 0.6B decoder on a GPU with the neural accelerators: **five
//! dispatches per layer**, 145 for a step of 28 layers with the embedding and the head (counted:
//! `tests/timing.rs`, `count_step_dispatches`; the head is not fused by the table, 4 dispatches
//! with the argmax). The Pro decoder does not take it by default (12 dispatches per layer
//! composed, 341 for a step): the kernel saves 2 to 3 us a layer, 2.9 to 3.6 % of its 2.7 ms step
//! alone and 2.0 to 3.1 % on top of the gate/up product, which is not shown to be above the 3 %
//! line (it is asked for with `CHIME_CANDLE_ONE_ROW=gate_up,attention`). The other GPUs keep the
//! two dispatches of the attention for every model (the kernel moves one transcript of the product
//! replay of the 0.6B pack there, see `DecodeSwitch::Auto`), and so does a cache of 1,024 keys or
//! more. A verification pass of 8 rows and a prefill keep the kernels they had.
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
//!
//! The products of one row (a plain decode step) that are fused run in the kernel that keeps every
//! intermediate value in `f32` and rounds once, where the reference rounds the normalized
//! activations, the product and the residual sum to `f16` one after the other, and that sums over
//! `K` in another order than the composed products. The ids of the 13 clips x 3 models of the dumps
//! are still equal to the reference's with every product fused (`V2.2`: no deviation, near tie or
//! not). The transcripts of the worker replay (14 clips x 3 styles = 42 per pack, M5 Max, final
//! fork) are where the choice of the set shows, because the near ties of a greedy decode move with
//! it (`CHIME_CANDLE_ONE_ROW`, accelerators on; each row is the same replay):
//!
//! | pack | none | all | norm + QKV only | gate/up only | residual only | head only | gate/up + head |
//! |---|---|---|---|---|---|---|---|
//! | 0.6B | 42 | 42 | 42 | 42 | 42 | 42 | 42 |
//! | Pro | 42 | 42 | 42 | 42 | 42 | 42 | 42 |
//! | Pro with the acoustic adapter | 42 | **39** | **39** | 42 | **39** | 42 | 42 |
//!
//! The clip that moves is `zh_tech_01` of the Pro pack with the adapter (`candle` says `4D 简化`
//! where the real engine says `4D 算量化`: a near tie of two ids), in all three styles. Without the
//! accelerators (and with their kernels failing to build) the same clip moves with the composed
//! code already (39 of 42 in every setting: the replay of the composed code does not keep it
//! there), so no setting is worse there. The 0.6B pack is 42 of 42 with every set that was run
//! and without the accelerators too, except for the gate/up and residual products WITHOUT the
//! norm + QKV product, which move `mixed_codeswitch_02` there (39 of 42): which clip moves depends
//! on the exact set, and a set is safe only as a set. The single rounding is not what moves the tie
//! of the Pro pack (a copy of the kernel that rounds the product to `f16` before the residual add
//! moves it as well, measured on the replay): another kernel divides the sum over `K` differently
//! (the lanes of a simdgroup take consecutive chunks of 32 values) than the one of the composed
//! code, and a different order of the `f32` sum is presumably enough to move a near tie.
//!
//! The attention of the step in one dispatch (`attention`: WS-O7C) moves none of the transcripts of
//! the three packs on the accelerators, alone (42, 42 and 42 of 42, the Pro pack with the adapter
//! included, its products composed) or with the products of the table of the 0.6B pack (42 of 42).
//! Without the accelerators the kernel moves `mixed_codeswitch_02` of the 0.6B pack (a near tie
//! that the rounding of the attention in `f16` decides), which is why `DecodeSwitch::Auto` leaves
//! it to the GPUs that have them.

use std::{
    ops::{Deref, DerefMut},
    sync::{
        Mutex, OnceLock, PoisonError, RwLock,
        atomic::{AtomicBool, Ordering},
    },
};

use chime_candle::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{DType, Device, PendingVec, Tensor, argmax_last_dim, cast},
    embedding::Embedding,
    kv::{KvArena, KvShape},
    loader::{RawTensors, layer_keys, take, take_bound},
    norm::rms_norm,
    ops::{FusionPolicy, norm_product_is_safe, norm_product_is_safe_from, rms_norm_head_decode},
    profile,
    quant::{Linear, QuantSpec},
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
    /// The tied head as a projection (it shares the buffers of `embed`): the final norm and the
    /// head are one product for a single row.
    head: Linear,
    /// The norm weight and the head are safe in `f16` for the fused norm product
    /// ([`norm_product_is_safe`], read once at load, like the layers' own).
    head_norm_safe: bool,
    /// The fusions of the layers and of the head ([`super::one_row::policy`]).
    fusion: FusionPolicy,
    /// Whether [`Self::decode`] encodes a step before it has read the token that the step before
    /// it made (a GPU, unless `CHIME_CANDLE_VOICE_PIPELINE=0`). An atomic so that a test or a
    /// benchmark can alternate the two loops on one loaded decoder.
    pipelined: AtomicBool,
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
///
/// The weights are the ones that the FILE has below the configured layer count
/// ([`layer_keys`]), never a key per number up to the count: `voice_config.json` can say any
/// count, and 4 keys of 50 bytes for each of 10^9 layers are the gigabytes that this function
/// once asked for before the first error of a load that was bound to fail at the first layer the
/// file lacks.
fn cast_norms(raw: &mut RawTensors, layers: usize, dtype: DType) -> Result<(), VoiceError> {
    let mut keys = layer_keys(
        raw,
        "model.layers",
        layers,
        &[
            "input_layernorm.weight",
            "post_attention_layernorm.weight",
            "self_attn.q_norm.weight",
            "self_attn.k_norm.weight",
        ],
    );
    keys.push("model.norm.weight".to_string());
    for key in keys {
        if let Some(weight) = raw.get_mut(&key)
            && weight.dtype() != dtype
        {
            *weight = weight.to_dtype(dtype).map_err(|e| backend_err(&key, e))?;
        }
    }
    Ok(())
}

/// Whether the fused product of the final norm and the head (the tied embedding) is safe in `f16`
/// (`norm_product_is_safe`): from the bounds that the load computed from the bytes it read
/// (`LoadOptions::with_bounds`: the side entries of the norm weight and of the scales and biases of
/// the embedding, which this takes out of `raw`) when it has them, else from the parameters read
/// back from the device.
fn head_norm_is_safe(
    raw: &mut RawTensors,
    final_norm: &Tensor,
    head: &Linear,
) -> chime_candle::device::Result<bool> {
    let norm = take_bound(raw, "model.norm.weight");
    let scales = take_bound(raw, "model.embed_tokens.scales");
    let biases = take_bound(raw, "model.embed_tokens.biases");
    match (head.quantized(), norm, scales, biases) {
        (Some(w), Some(norm), Some(scales), Some(biases)) => Ok(norm_product_is_safe_from(
            f64::from(scales),
            f64::from(biases),
            w.bits(),
            f64::from(norm),
        )),
        _ => norm_product_is_safe(final_norm, head),
    }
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

/// A token id of the device (`u32`) as the `i32` of the engine.
fn token_from_index(index: Option<u32>) -> Result<i32, VoiceError> {
    let index = index.ok_or_else(|| VoiceError::Backend {
        backend: "candle",
        message: "the argmax of a step is empty".into(),
    })?;
    i32::try_from(index).map_err(|_| VoiceError::Backend {
        backend: "candle",
        message: format!("token index {index} does not fit an i32"),
    })
}

/// Whether the greedy loop may run a step ahead of the token it reads (a GPU): on unless
/// `CHIME_CANDLE_VOICE_PIPELINE` says `0` / `off` / `false` / `none` (read once).
fn pipeline_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var("CHIME_CANDLE_VOICE_PIPELINE").map_or(true, |v| {
            !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "off" | "false" | "none"
            )
        })
    })
}

impl Decoder {
    /// Takes the `model.*` tensors out of `raw` (the map of `model.safetensors`, already on the
    /// device the decoder will run on) and the decoder overlays out of `overlays`, for the tests
    /// of the tiny models: every product of one row fused (and the attention of the step in one
    /// dispatch where the GPU takes it) unless `CHIME_CANDLE_ONE_ROW` says otherwise, so that the
    /// kernels of the decode step are the ones under test whatever the size of the model (the
    /// product's choice is the table of [`super::one_row`], which has the shipped packs only).
    ///
    /// # Errors
    ///
    /// [`VoiceError::InvalidPack`] for a missing tensor, a shape that disagrees with the
    /// configuration or an overlay that does not fit its projection, [`VoiceError::Backend`] for a
    /// device error.
    #[cfg(test)]
    pub(super) fn load(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        cfg: &VoiceModelConfig,
        device: &Device,
    ) -> Result<Self, VoiceError> {
        Self::load_with(
            raw,
            overlays,
            cfg,
            device,
            FusionPolicy::decode_with(chime_candle::ops::OneRowOps::ALL),
        )
    }

    /// [`Self::load`] with the fusions of the layers and of the head chosen by the caller (tests
    /// and benchmarks that compare them: the policy of the product is [`super::one_row::policy`]).
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub(super) fn load_with(
        raw: &mut RawTensors,
        overlays: &mut OverlayMap,
        cfg: &VoiceModelConfig,
        device: &Device,
        fusion: FusionPolicy,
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
        // (no capacity from the count, which `voice_config.json` can set to anything: the loop ends
        // at the first layer that the file lacks)
        let mut layers = Vec::new();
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
            layer.set_fusion(fusion);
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
        let head = embed.to_tied_linear();
        let head_norm_safe =
            head_norm_is_safe(raw, &final_norm, &head).map_err(|e| pack("model.norm.weight", e))?;
        Ok(Self {
            device: device.clone(),
            dtype,
            block,
            embed,
            layers,
            final_norm,
            head,
            head_norm_safe,
            fusion,
            pipelined: AtomicBool::new(device.is_metal() && pipeline_enabled()),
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

    /// Number of decoder layers.
    #[cfg(test)]
    pub(super) fn layer_count(&self) -> usize {
        self.layers.len()
    }

    /// The fusions of the layers and of the head ([`super::one_row::policy`] for the product).
    #[cfg(test)]
    pub(super) const fn fusion(&self) -> FusionPolicy {
        self.fusion
    }

    /// Chooses the fusions of the layers and of the head (tests and benchmarks that compare them
    /// in one process).
    #[cfg(test)]
    pub(super) fn set_fusion(&mut self, fusion: FusionPolicy) {
        for layer in &mut self.layers {
            layer.set_fusion(fusion);
        }
        self.fusion = fusion;
    }

    /// Whether [`Self::decode`] runs a step ahead of the token it reads (tests and benchmarks that
    /// compare the two loops in one process; the loops give the same result).
    #[cfg(test)]
    pub(super) fn set_pipelined(&self, on: bool) {
        self.pipelined.store(on, Ordering::Relaxed);
    }

    /// Whether [`Self::decode`] runs a step ahead of the token it reads.
    #[cfg(test)]
    pub(super) fn pipelined(&self) -> bool {
        self.pipelined.load(Ordering::Relaxed)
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
    /// and without checking them (an id outside the table selects a row of zeros, which the
    /// `argmax` of a step never makes).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a dtype or device mismatch.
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

    /// The logits `[1, 1, vocab]` of the last position of `h` `[1, L, hidden]`: for a single row
    /// the final norm and the head are ONE product (the matrix-vector kernel of the fork with the
    /// norm inside, when the policy of the layers fuses one row, the parameters are safe in `f16`
    /// and the kernel covers the head), and the composed norm, then product, otherwise.
    fn last_logits(&self, h: &Tensor) -> Result<Tensor, VoiceError> {
        let (_, seq, _) = h.dims3().map_err(|e| backend_err("decoder head", e))?;
        let last = h
            .narrow(1, seq - 1, 1)
            .map_err(|e| backend_err("decoder head", e))?;
        if self.fusion.one_row.head && self.fusion.norm_linear && self.head_norm_safe {
            return rms_norm_head_decode(
                &last,
                &self.final_norm,
                self.block.rms_eps,
                &self.head,
                self.fusion.one_row,
            )
            .map_err(|e| backend_err("decoder head", e));
        }
        self.logits(&last)
    }

    /// The greedy token after the last position of `h` `[1, L, hidden]`, left on the device as a
    /// `U32` tensor `[1]` (no synchronization): the next step can embed it where it is, and the
    /// host can read it later ([`Tensor::to_vec1_async`]).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn argmax_last_device(&self, h: &Tensor) -> Result<Tensor, VoiceError> {
        let logits = self.last_logits(h)?;
        let vocab = logits.dim(2).map_err(|e| backend_err("decoder head", e))?;
        logits
            .reshape((1, vocab))
            .and_then(|l| argmax_last_dim(&l))
            .and_then(|i| i.reshape(1))
            .map_err(|e| backend_err("argmax", e))
    }

    /// The greedy token after the last position of `h` `[1, L, hidden]` (`decoder_step`): the
    /// index of the largest logit, the lowest on ties, read back to the host (this waits for
    /// everything encoded so far: the synchronization of the sequential loop).
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn argmax_last(&self, h: &Tensor) -> Result<i32, VoiceError> {
        let index = self
            .argmax_last_device(h)?
            .to_vec1::<u32>()
            .map_err(|e| backend_err("argmax", e))?;
        token_from_index(index.first().copied())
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
        if valid == 1 && !want_hidden {
            // A pass without a draft is a plain decode step: the head of one row.
            return Ok((vec![self.argmax_last(&active)?], None));
        }
        let (normed, logits) = self.normed_logits(&active)?;
        let vocab = logits.dim(2).map_err(|e| backend_err("decoder head", e))?;
        let preds = logits
            .reshape((valid, vocab))
            .and_then(|l| argmax_last_dim(&l))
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
    #[cfg(test)]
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
        if cancelled(cancel) {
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
        let tail = self.greedy_tail(
            cur_tok,
            &mut out_ids,
            remaining,
            &mut arena,
            cancel,
            self.pipelined.load(Ordering::Relaxed),
        )?;
        if tail.cancelled {
            return Ok(Decoded::cancelled());
        }
        hit_loop |= tail.hit_loop;
        Ok(Decoded {
            ids: out_ids,
            hit_loop,
            cancelled: false,
        })
    }

    /// The plain greedy loop: one token at a time from `first` (the token the decoder predicted
    /// after the last cached position, not yet in the cache and not yet in `out_ids`) until an
    /// end of sequence, `remaining` tokens, a repetition loop or a cancellation. The result is
    /// that of the sequential loop of the reference engine (`decode_synchronous`):
    ///
    /// ```text
    /// for step in 0..remaining {
    ///     if cancelled { return cancelled }            // 1. cancellation
    ///     if is_eos(cur) { break }                     // 2. end of sequence (not emitted)
    ///     out_ids.push(cur)                            // 3. emit
    ///     if repetition loop { trim; hit_loop; break } // 4. the guard
    ///     if step + 1 == remaining { break }           // 5. the budget
    ///     cur = argmax(step(cur))                      // 6. the model, read back
    /// }
    /// ```
    ///
    /// With `lookahead` (a GPU) step `t + 1` (the step makes token `t + 1` from token `t`) is
    /// encoded and committed before the host has the token `t` that it consumes: the token stays on
    /// the device (the `argmax` of the step before, embedded in place), the host reads it through a
    /// [`PendingVec`] one step late, and the device runs step `t + 1` while the host makes the
    /// decisions 1 to 5 about token `t` and encodes step `t + 2`. The decisions are the same values
    /// in the same order, so the output is the sequential loop's, bit for bit. What differs is only
    /// what the device has done when the loop ends:
    ///
    /// * **The extra step.** When the decisions about token `t` end the loop (an end of sequence, a
    ///   repetition loop, a cancellation), step `t + 1` (the step that consumes `t`) has already
    ///   been committed: it embedded `t`, wrote the keys and values of `t` at position `p = base +
    ///   (tokens fed so far)` of every layer, and made a token that nobody reads. The host never
    ///   advances its view of the cache past the tokens that it fed (`truncate` back to it before
    ///   returning: the arena's offset is host bookkeeping, no device work), so position `p` is
    ///   garbage beyond the end of the sequence. Nothing reads it: the attention of a step reads
    ///   the positions `0..offset + 1`, and every one of them was written by this decode before
    ///   (prefill rows `0..L`, then one row per fed token, each appended by the step that reads
    ///   it); a later decode that reuses the pooled arena starts with `reset` and a prefill that
    ///   rewrites `0..L'` in every layer, and its steps append position `p'` before they read it
    ///   (the fused q/k norm + `RoPE` + append dispatch precedes the attention in the same command
    ///   stream), so a stale `p` is overwritten before it can be read, whatever `L'` is. The
    ///   speculative verification of `spec.rs` relies on the same property (its padded rows write
    ///   junk beyond the valid offset).
    /// * **Work in flight.** The host drops the [`PendingVec`]s and the tensors of the step; the
    ///   allocator does not reuse their memory before the queued work has completed. A decode that
    ///   returns (end of sequence, cancellation, an error) leaves at most one step running on the
    ///   device, ahead of whatever the next request encodes on the same queue.
    ///
    /// Without `lookahead` (the CPU, `CHIME_CANDLE_VOICE_PIPELINE=0`) the token is read before the
    /// step that consumes it is encoded: no extra step, no overlap.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    pub(super) fn greedy_tail(
        &self,
        first: i32,
        out_ids: &mut Vec<i32>,
        remaining: usize,
        arena: &mut KvArena,
        cancel: Option<PreviewCancel<'_>>,
        lookahead: bool,
    ) -> Result<GreedyTail, VoiceError> {
        let mut tail = GreedyTail::default();
        if remaining == 0 {
            return Ok(tail);
        }
        // Step 0: `first` is known to the host, so the decisions come first (a decode that ends
        // here, an empty transcript for instance, costs no step) and the step is launched from an
        // uploaded id.
        if cancelled(cancel) {
            tail.cancelled = true;
            return Ok(tail);
        }
        if self.is_eos(first) {
            return Ok(tail);
        }
        out_ids.push(first);
        if let Some(trimmed) = detect_repetition_loop(out_ids) {
            out_ids.truncate(trimmed);
            tail.hit_loop = true;
            return Ok(tail);
        }
        if remaining == 1 {
            return Ok(tail);
        }
        let base = arena.offset();
        let id = u32::try_from(first).map_err(|_| VoiceError::Backend {
            backend: "candle",
            message: format!("negative token id {first}"),
        })?;
        let upload = Tensor::from_vec(vec![id], 1, &self.device)
            .map_err(|e| backend_err("token upload", e))?;
        let mut current = self.launch(&upload, arena)?;
        // The positions whose keys and values the host keeps: the steps that fed a token it
        // emitted and went on from.
        let mut kept = 1;
        let mut result = Ok(());
        for index in 1..remaining {
            // The step of token `index` is encoded before the host has read it, when it is needed
            // (the budget is known) and the device can run it meanwhile.
            let ahead = if lookahead && index + 1 < remaining {
                match self.launch(&current.token, arena) {
                    Ok(launched) => Some(launched),
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                }
            } else {
                None
            };
            let token = match current
                .read
                .wait()
                .map_err(|e| backend_err("argmax", e))
                .and_then(|v| token_from_index(v.first().copied()))
            {
                Ok(token) => token,
                Err(e) => {
                    result = Err(e);
                    break;
                }
            };
            if cancelled(cancel) {
                tail.cancelled = true;
                break;
            }
            if self.is_eos(token) {
                break;
            }
            out_ids.push(token);
            if let Some(trimmed) = detect_repetition_loop(out_ids) {
                out_ids.truncate(trimmed);
                tail.hit_loop = true;
                break;
            }
            if index + 1 == remaining {
                break;
            }
            current = match ahead {
                Some(launched) => launched,
                None => match self.launch(&current.token, arena) {
                    Ok(launched) => launched,
                    Err(e) => {
                        result = Err(e);
                        break;
                    }
                },
            };
            kept += 1;
        }
        // Drop what the host does not keep (the extra step, see above).
        arena
            .truncate(base + kept)
            .map_err(|e| backend_err("KV rewind", e))?;
        result.map(|()| tail)
    }

    /// Encodes the step that embeds `token` (a `U32 [1]` tensor on the device) after the cached
    /// positions, ends it with the `argmax` of its logits and commits the work (without waiting):
    /// the token it predicts, on the device, and the read of it that the caller waits for later.
    /// The cache offset of the host advances by the position of the step.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    fn launch(&self, token: &Tensor, arena: &mut KvArena) -> Result<Launched, VoiceError> {
        let x = self.embed_device_ids(token)?;
        let h = self.forward(&x, arena)?;
        let token = self.argmax_last_device(&h)?;
        let read = token
            .to_vec1_async::<u32>()
            .map_err(|e| backend_err("argmax", e))?;
        Ok(Launched { token, read })
    }

    /// The sequential loop of the earlier versions of this file and of the reference engine
    /// (`decode_greedy_from_embeds_inner`): every token is read back before the next step is
    /// encoded. The reference of the tests of [`Self::decode`], which must give the same
    /// [`Decoded`] bit for bit.
    ///
    /// # Errors
    ///
    /// [`VoiceError::Backend`] on a device failure.
    #[cfg(test)]
    pub(super) fn decode_synchronous(
        &self,
        x: &Tensor,
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<Decoded, VoiceError> {
        if cancelled(cancel) {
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

        let remaining = total_cap.saturating_sub(out_ids.len());
        for step in 0..remaining {
            if cancelled(cancel) {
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

/// How [`Decoder::greedy_tail`] ended (the ids are in the caller's `out_ids`).
#[derive(Debug, Default, Clone, Copy)]
pub(super) struct GreedyTail {
    /// A repetition loop was detected and trimmed.
    pub(super) hit_loop: bool,
    /// `PreviewCancel` fired.
    pub(super) cancelled: bool,
}

/// Whether the decode was cancelled: the flag of `cancel`, looked at once per token by every loop
/// (and once per round of the verification loop of `spec.rs`). In the tests a hook can raise the
/// flag at a chosen poll (`poll_hook`), so that a cancellation is tested at every step index of a
/// decode and not at the moment when a sleeping thread happens to wake up.
pub(super) fn cancelled(cancel: Option<PreviewCancel<'_>>) -> bool {
    #[cfg(test)]
    super::poll_hook::before_poll();
    cancel.is_some_and(PreviewCancel::is_cancelled)
}

/// A step that has been committed to the device (see [`Decoder::launch`]).
struct Launched {
    /// The token the step predicts, `U32 [1]` on the device.
    token: Tensor,
    /// The pending read of it.
    read: PendingVec<u32>,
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
