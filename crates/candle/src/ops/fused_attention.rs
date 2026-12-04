//! The whole attention of a beam step in one dispatch (F2 + F3 fused): q / k norm, rotation,
//! cache write and ragged attention.
//!
//! [`crate::ops::qk_rope_append`] and [`crate::ops::ragged_sdpa`] take two dispatches per layer;
//! the fork's `candle_nn::attention::qk_norm_rope_sdpa_ragged` does both in one when the rows of
//! the step extend existing sequences instead of each other (a beam step; it checks the plan and
//! falls back to the two-dispatch composition for candidate passes), keeping the new key and value
//! of a row in threadgroup memory instead of reading them back from the arena. It is the first
//! choice of [`crate::kv::RaggedLayer`], which falls back to the two ops.
//!
//! The switch is process wide: `CHIME_CANDLE_FUSED_ATTENTION=0` in the environment (read once) or
//! [`set_enabled`].

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use candle_nn::attention::{RaggedKeys, qk_norm_rope_sdpa_ragged};

use crate::{
    attn::RawQkv,
    device::{Result, Tensor},
    ops::{qk_rope_append, ragged_sdpa},
};

const UNSET: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNSET);
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// How many times the fused kernel has run in this process (diagnostics).
#[must_use]
pub fn calls() -> usize {
    CALLS.load(Ordering::Relaxed)
}

/// Whether beam steps use the one-dispatch attention (default: yes;
/// `CHIME_CANDLE_FUSED_ATTENTION=0` turns it off, as does [`set_enabled`]).
#[must_use]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let on = std::env::var("CHIME_CANDLE_FUSED_ATTENTION").map_or(true, |v| v != "0");
            STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

/// Turns the one-dispatch attention on or off.
pub fn set_enabled(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// The attention of one layer of a beam step: `raw` are the projections of `raw.q.dim(0)` rows
/// of one token, `k_cache` / `v_cache` the arena views of the layer, `offset` the device copy of
/// `first_slot` (the arena slot of row 0), `keys` the plan of the step (every row lists its own
/// slot last), `scale` the attention scale. `None` when the fused kernel does not apply (the
/// caller then runs the two-dispatch ops).
///
/// # Errors
///
/// Fails when a position is beyond the rotary tables or on a device error.
pub(crate) fn apply(
    raw: &RawQkv<'_>,
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Option<Tensor>> {
    if !enabled() || !qk_rope_append::enabled() || !qk_rope_append::supported(raw) {
        return Ok(None);
    }
    // one long row: the vector kernels of the composed attention split it over more threadgroups
    if raw.q.dim(0)? == 1 && keys.max_keys() >= ragged_sdpa::SINGLE_ROW_COMPOSED_FROM {
        return Ok(None);
    }
    qk_rope_append::check_positions(raw)?;
    let (cos, sin) = raw.rope.tables();
    CALLS.fetch_add(1, Ordering::Relaxed);
    qk_norm_rope_sdpa_ragged(
        raw.q,
        raw.k,
        raw.v,
        raw.q_norm,
        raw.k_norm,
        raw.eps,
        (cos, sin, raw.positions.tensor()),
        (k_cache, v_cache, offset),
        first_slot,
        keys,
        scale,
    )
    .map(Some)
}
