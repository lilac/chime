//! External `LoRA` overlays of the candle ASR decoder (ownership: WS-V2).
//!
//! The decoder half of the adapters that `audio_lora::load_overlays` reads (`lora.safetensors`
//! and the sorted `adapters/*.safetensors` of the pack; the file rules, the key spellings and the
//! scale rules are those of `load_lora_overlays` in `model.rs` and are documented there): the
//! projections under `model.layers.N.` named by an adapter get a static overlay, `y = x W^T + sum_i
//! (x A_i^T) (B_i^T s_i)`, with the scale folded into `B` in `f16` by the loader. The base weights
//! are never touched. A pack's own adapters (the shipped `acoustic_enc_r24` touches only the audio
//! tower, so a stock pack mounts no decoder overlay at all) and personal on-device adapters use
//! the same files.
//!
//! The decoder fuses q/k/v and gate/up into one projection each, but the overlays stay per
//! projection exactly like the reference device keeps them (`q_loras`, `k_loras`, `v_loras`,
//! `gate_loras`, `up_loras`): the kit block adds each delta to its slice of the fused output
//! (`Qwen3Block::split_qkv`, the gate/up narrows), and a layer with an overlay on q, k or v takes
//! the separate norm and rotation path.
//!
//! # Mapping to the kit
//!
//! The kit's [`LoraStack`] is the multi-adapter form of the neural engine (`K` adapters, per-call
//! scales). A voice adapter is mounted once with its scale already part of `B`, so every overlay of
//! a projection becomes one part of a stack with the adapter index = its position in the mount
//! order of that projection, and the scale vector handed to the block is all ones. The kit then
//! concatenates the ranks of the overlays of one projection and applies them as two products
//! instead of `2K`; for the usual single adapter this is the arithmetic of the reference device
//! (`(x A^T) B^T` in `f16`, added to the projection output), and for several adapters on one
//! projection the sum is the same up to the `f16` rounding order of the partial deltas.

use chime_candle::lora::{BlockLoras, LoraOverlay, LoraStack};

use super::audio_lora::OverlayMap;
use crate::VoiceError;

/// The projections of one decoder layer an adapter may name, with the widths they must have.
#[derive(Debug, Clone, Copy)]
pub(super) struct LayerDims {
    /// Model dimension.
    pub(super) hidden: usize,
    /// Width of the query projection (`n_heads * head_dim`).
    pub(super) q_dim: usize,
    /// Width of the key and of the value projection (`n_kv_heads * head_dim`).
    pub(super) kv_dim: usize,
    /// Feed-forward width.
    pub(super) intermediate: usize,
}

/// The stacked overlays of one layer, and how many overlays its busiest projection has.
#[derive(Debug, Default)]
pub(super) struct LayerOverlays {
    /// What the block mounts.
    pub(super) loras: BlockLoras,
    /// Largest number of overlays on one projection of the layer (the length the scale vector
    /// needs).
    pub(super) depth: usize,
}

/// A stack for the overlays of the projection `prefix` (`model.layers.3.self_attn.q_proj`),
/// removed from `overlays`; `None` when no adapter names the projection.
///
/// # Errors
///
/// [`VoiceError::InvalidPack`] when an overlay does not fit the projection (a wrong adapter for the
/// pack: it would fail with a shape error at the first forward otherwise).
fn stack_of(
    overlays: &mut OverlayMap,
    prefix: &str,
    (n_in, n_out): (usize, usize),
) -> Result<Option<(LoraStack, usize)>, VoiceError> {
    let Some(list) = overlays.remove(prefix) else {
        return Ok(None);
    };
    for overlay in &list {
        if overlay.in_features() != n_in || overlay.out_features() != n_out || overlay.rank() == 0 {
            return Err(VoiceError::InvalidPack(format!(
                "LoRA overlay on `{prefix}` is {} -> {} (rank {}), the projection is {n_in} -> \
                 {n_out}",
                overlay.in_features(),
                overlay.out_features(),
                overlay.rank()
            )));
        }
    }
    let parts: Vec<(usize, &LoraOverlay)> = list.iter().enumerate().collect();
    let stack = LoraStack::new(&parts).map_err(|e| {
        VoiceError::InvalidPack(format!(
            "LoRA overlays on `{prefix}` cannot be stacked: {e}"
        ))
    })?;
    Ok(Some((stack, list.len())))
}

/// Builds the overlays of layer `layer` (`model.layers.{layer}`) out of `overlays`.
///
/// # Errors
///
/// [`VoiceError::InvalidPack`] when an overlay does not fit its projection.
pub(super) fn layer_overlays(
    overlays: &mut OverlayMap,
    layer: usize,
    dims: LayerDims,
) -> Result<LayerOverlays, VoiceError> {
    let LayerDims {
        hidden,
        q_dim,
        kv_dim,
        intermediate,
    } = dims;
    let base = format!("model.layers.{layer}");
    let mut depth = 0;
    let mut take = |name: &str, shape: (usize, usize)| -> Result<Option<LoraStack>, VoiceError> {
        Ok(
            stack_of(overlays, &format!("{base}.{name}"), shape)?.map(|(stack, n)| {
                depth = depth.max(n);
                stack
            }),
        )
    };
    let loras = BlockLoras {
        q: take("self_attn.q_proj", (hidden, q_dim))?,
        k: take("self_attn.k_proj", (hidden, kv_dim))?,
        v: take("self_attn.v_proj", (hidden, kv_dim))?,
        o: take("self_attn.o_proj", (q_dim, hidden))?,
        gate: take("mlp.gate_proj", (hidden, intermediate))?,
        up: take("mlp.up_proj", (hidden, intermediate))?,
        down: take("mlp.down_proj", (intermediate, hidden))?,
    };
    Ok(LayerOverlays { loras, depth })
}

/// The scale vector the kit block takes for `depth` overlays per projection: every scale is 1
/// because the adapter scale is part of `B` (see the module docs).
pub(super) fn unit_scales(depth: usize) -> Vec<f32> {
    vec![1.0; depth]
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::float_cmp
)]
mod tests {
    use chime_candle::device::{DType, Device, Tensor};

    use super::*;

    fn overlay(n_in: usize, n_out: usize, rank: usize) -> LoraOverlay {
        LoraOverlay {
            a_t: Tensor::zeros((n_in, rank), DType::F32, &Device::Cpu).unwrap(),
            b_t: Tensor::zeros((rank, n_out), DType::F32, &Device::Cpu).unwrap(),
        }
    }

    const DIMS: LayerDims = LayerDims {
        hidden: 8,
        q_dim: 12,
        kv_dim: 4,
        intermediate: 16,
    };

    #[test]
    fn overlays_of_a_layer_become_stacks_and_leave_the_map() {
        let mut map = OverlayMap::new();
        map.insert(
            "model.layers.2.self_attn.q_proj".into(),
            vec![overlay(8, 12, 2), overlay(8, 12, 3)],
        );
        map.insert(
            "model.layers.2.mlp.down_proj".into(),
            vec![overlay(16, 8, 2)],
        );
        map.insert(
            "model.layers.3.self_attn.q_proj".into(),
            vec![overlay(8, 12, 2)],
        );
        let got = layer_overlays(&mut map, 2, DIMS).unwrap();
        assert!(got.loras.q.is_some() && got.loras.down.is_some());
        assert!(got.loras.k.is_none() && got.loras.v.is_none() && got.loras.o.is_none());
        assert!(got.loras.gate.is_none() && got.loras.up.is_none());
        assert_eq!(got.depth, 2);
        assert_eq!(got.loras.q.as_ref().unwrap().total_rank(), 5);
        // the other layer's entry stays for its own call, this layer's are consumed
        assert_eq!(map.len(), 1);
        assert!(map.contains_key("model.layers.3.self_attn.q_proj"));
        // all scales one: both overlays active
        assert!(got.loras.is_active(&unit_scales(got.depth)));
        assert!(!got.loras.is_active(&[]));
    }

    #[test]
    fn a_layer_without_adapters_has_no_overlay() {
        let mut map = OverlayMap::new();
        let got = layer_overlays(&mut map, 0, DIMS).unwrap();
        assert_eq!(got.depth, 0);
        assert!(!got.loras.is_active(&unit_scales(1)));
    }

    #[test]
    fn an_overlay_that_does_not_fit_its_projection_names_it() {
        let mut map = OverlayMap::new();
        map.insert(
            "model.layers.0.self_attn.k_proj".into(),
            vec![overlay(8, 12, 2)],
        );
        let err = layer_overlays(&mut map, 0, DIMS).unwrap_err().to_string();
        assert!(
            err.contains("model.layers.0.self_attn.k_proj") && err.contains("8 -> 12"),
            "{err}"
        );
    }
}
