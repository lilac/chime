//! Multi-LoRA mounting for the candle LM (ownership: WS-N): loading `lora.safetensors` adapters
//! next to the frozen base weights and stacking them, rank-concatenated, into the blocks.
//!
//! The math is the real engine's (`y = Base(x) + sum_k s_k * (x @ A_k^T) @ B_k^T`, `mlx_backend.rs`
//! `mount_lora_safetensors` / `rebuild_stacked_loras` / `apply_stacked_lora`) on the kit's
//! [`LoraStack`](chime_candle::lora::LoraStack): `K` adapters are two small matmuls per projection
//! instead of `2K`, the per-adapter scales (positional in mount order, different on every call:
//! the routing policy of [`crate::lora::compute_lora_scales`]) are folded into the second matrix
//! once per distinct scale vector, and a call with every scale at zero costs nothing.
//!
//! Mounting rules (the MLX ones):
//!
//! * the key spellings are `model.layers.{i}.{proj}.lora_A` / `lora_B`, with or without a trailing
//!   `.weight`, for the seven projections `self_attn.{q,k,v,o}_proj` and `mlp.{gate,up,down}_proj`;
//!   a projection without a pair has no adapter;
//! * a file without a single pair is an error;
//! * a model of four layers or more needs an adapter that covers every layer and has no tensor
//!   under `model.layers.` that was not consumed ("incompatible `LoRA` layer depth"): such an
//!   adapter belongs to another base model and is refused instead of silently half-applied;
//! * mounting an id that is already mounted replaces it (and moves it to the end of the mount
//!   order, which is also the order of the scale vector).
//!
//! On top of that the candle engine checks the width of every overlay against the projection it
//! adapts, so that a mismatching adapter fails at mount time, not inside the first beam step.

use chime_candle::{
    block::{BlockConfig, Qwen3Block},
    device::{DType, Device},
    loader::load_raw_tensors,
    lora::{BlockLoras, LoraAdapterLayer, LoraOverlay},
};

use super::loader::{err, fail};
use crate::{LoraMountSpec, LoraRouting, ModelConfig, NeuralError};

/// One mounted adapter: routing metadata and the overlays of every layer (cheap to clone: the
/// tensors are reference counted).
#[derive(Debug, Clone)]
pub(super) struct Adapter {
    pub id: String,
    /// `alpha / rank`, the scale the routing policy starts from.
    pub base_scale: f32,
    pub routing: LoraRouting,
    layers: Vec<LoraAdapterLayer>,
}

/// Checks `overlay` against the `(in, out)` widths of the projection it adapts.
fn check_width(
    spec: &LoraMountSpec,
    layer: usize,
    proj: &str,
    overlay: Option<&LoraOverlay>,
    (n_in, n_out): (usize, usize),
) -> Result<(), NeuralError> {
    let Some(o) = overlay else {
        return Ok(());
    };
    if o.in_features() == n_in && o.out_features() == n_out {
        return Ok(());
    }
    Err(fail(format!(
        "LoRA {} does not fit the base model: layer {layer} {proj} maps {} -> {}, the projection \
         is {n_in} -> {n_out}",
        spec.path.display(),
        o.in_features(),
        o.out_features()
    )))
}

/// Loads the adapter of `spec` for a model of `cfg` (activations in `dtype`, tensors on `device`).
///
/// # Errors
///
/// Fails when the file cannot be read, holds no adapter pair, does not cover the base model, or
/// has overlays of the wrong width.
pub(super) fn load_adapter(
    spec: &LoraMountSpec,
    cfg: &ModelConfig,
    block: &BlockConfig,
    dtype: DType,
    device: &Device,
) -> Result<Adapter, NeuralError> {
    let mut raw = load_raw_tensors(&spec.path, device).map_err(|e| {
        fail(format!(
            "load LoRA safetensors {} failed: {e}",
            spec.path.display()
        ))
    })?;
    let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
    let mut matched_layers = 0usize;
    for idx in 0..cfg.num_hidden_layers {
        let layer =
            LoraAdapterLayer::load(&mut raw, &format!("model.layers.{idx}"), dtype).map_err(err)?;
        if !layer.is_empty() {
            matched_layers += 1;
        }
        for (proj, overlay, dims) in [
            ("self_attn.q_proj", &layer.q, (block.hidden, block.q_dim())),
            ("self_attn.k_proj", &layer.k, (block.hidden, block.kv_dim())),
            ("self_attn.v_proj", &layer.v, (block.hidden, block.kv_dim())),
            ("self_attn.o_proj", &layer.o, (block.q_dim(), block.hidden)),
            (
                "mlp.gate_proj",
                &layer.gate,
                (block.hidden, block.intermediate),
            ),
            ("mlp.up_proj", &layer.up, (block.hidden, block.intermediate)),
            (
                "mlp.down_proj",
                &layer.down,
                (block.intermediate, block.hidden),
            ),
        ] {
            check_width(spec, idx, proj, overlay.as_ref(), dims)?;
        }
        layers.push(layer);
    }
    if matched_layers == 0 {
        return Err(fail(format!(
            "no valid model.layers.* lora_A/lora_B tensors found in {}",
            spec.path.display()
        )));
    }
    let has_extra_layers = raw.keys().any(|k| k.starts_with("model.layers."));
    if cfg.num_hidden_layers >= 4 && (matched_layers != cfg.num_hidden_layers || has_extra_layers) {
        return Err(fail(format!(
            "incompatible LoRA layer depth in {} (matched {matched_layers}/{} base layers, \
             extra_layers={has_extra_layers}); skipping LoRA until pack is updated",
            spec.path.display(),
            cfg.num_hidden_layers
        )));
    }
    Ok(Adapter {
        id: spec.id.clone(),
        base_scale: spec.scale,
        routing: spec.routing,
        layers,
    })
}

/// Stacks `adapters` (mount order = scale order) into every block, replacing the previous stacks.
/// All stacks are built before the first block is touched, so a failure leaves the model as it was.
///
/// # Errors
///
/// Fails when the overlays of one projection cannot be stacked (different widths or dtypes).
pub(super) fn restack(adapters: &[Adapter], blocks: &mut [Qwen3Block]) -> Result<(), NeuralError> {
    let mut stacks = Vec::with_capacity(blocks.len());
    for idx in 0..blocks.len() {
        let mut layer_adapters: Vec<&LoraAdapterLayer> = Vec::with_capacity(adapters.len());
        for adapter in adapters {
            layer_adapters.push(adapter.layers.get(idx).ok_or_else(|| {
                fail(format!(
                    "LoRA `{}` has no entry for layer {idx}",
                    adapter.id
                ))
            })?);
        }
        stacks.push(BlockLoras::stack(&layer_adapters).map_err(err)?);
    }
    for (block, stack) in blocks.iter_mut().zip(stacks) {
        block.set_loras(stack);
    }
    Ok(())
}
