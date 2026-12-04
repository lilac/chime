//! Ragged decode attention (F3): one fused kernel for the attention of a beam step.
//!
//! The rows of a beam step have different lengths and extend one shared prompt, so the arena of
//! the step holds the keys of every row side by side. The composed attention (`attn::sdpa` over the
//! arena broadcast to the rows with a dense additive mask) reads the mask of the whole window of
//! the arena for every row and head; the fork's `candle_nn::attention::sdpa_ragged` instead
//! reads, per row, only the keys of its [`RaggedKeys`] (the shared prompt run plus the row's own
//! positions): the cost follows the length of a row, not the size of the arena, and no dense mask
//! is built or uploaded. It is the fast path of [`crate::attn::sdpa_ragged`]; the composed code
//! stays the fallback (CPU, other head sizes, or the switch below turned off) and the reference of
//! the tests.
//!
//! The switch is process wide: `CHIME_CANDLE_RAGGED_SDPA=0` in the environment (read once) or
//! [`set_enabled`]. Plans remember the setting they were built with
//! ([`crate::attn::RaggedPlan::with_fused`]).

use std::{
    ops::Range,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
};

use candle_nn::attention::{RaggedKeys, sdpa_ragged};

use crate::{
    attn::RowKeys,
    device::{DType, Device, Result, Tensor},
};

const UNSET: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNSET);
static CALLS: AtomicUsize = AtomicUsize::new(0);

/// How many times the fused kernel has run in this process (diagnostics: tests and benchmarks
/// check that the path they mean to measure is the one that runs).
#[must_use]
pub fn calls() -> usize {
    CALLS.load(Ordering::Relaxed)
}

/// Whether new ragged plans use the fused kernel (default: yes; `CHIME_CANDLE_RAGGED_SDPA=0` turns
/// it off, as does [`set_enabled`]).
#[must_use]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let on = std::env::var("CHIME_CANDLE_RAGGED_SDPA").map_or(true, |v| v != "0");
            STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

/// Turns the fused ragged attention on or off for the plans built from now on.
pub fn set_enabled(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// The compact key plan of `rows` on `device`.
pub(crate) fn keys_for(rows: &[RowKeys], device: &Device) -> Result<RaggedKeys> {
    let rows: Vec<(Range<usize>, &[u32])> = rows
        .iter()
        .map(|r| (r.prefix.clone(), r.extra.as_slice()))
        .collect();
    RaggedKeys::new(&rows, device)
}

/// A single row of at least this many keys runs the composed attention: the vector kernels split
/// a long row over more threadgroups (and, from 1024 keys, over blocks) than the one threadgroup
/// per kv head of the ragged kernel (measured on an M5 Max: 1000 keys of one row take 18.6 us with
/// the vector kernels and 23 us with the ragged one; from 4 rows on the ragged kernel is never
/// slower).
pub(crate) const SINGLE_ROW_COMPOSED_FROM: usize = 256;

/// Whether the kernel handles this attention (Metal, a float dtype, head size 64 or 128, a GQA
/// factor of 1, 2 or 4, and not one long row); anything else runs the composed code.
pub(crate) fn supported(q: &Tensor, k: &Tensor, keys: &RaggedKeys) -> bool {
    let (Ok((rows, heads, _, d)), Ok((_, kv_heads, _, _))) = (q.dims4(), k.dims4()) else {
        return false;
    };
    (rows > 1 || keys.max_keys() < SINGLE_ROW_COMPOSED_FROM)
        && q.device().is_metal()
        && matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && [64, 128].contains(&d)
        && kv_heads > 0
        && heads % kv_heads == 0
        && [1, 2, 4].contains(&(heads / kv_heads))
}

/// The fused attention of `q[rows, heads, 1, d]` over the arena views `k`, `v`
/// `[1, kv_heads, kv_len, d]`.
pub(crate) fn apply(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Tensor> {
    CALLS.fetch_add(1, Ordering::Relaxed);
    sdpa_ragged(q, k, v, keys, scale)
}
