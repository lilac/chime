//! The whole attention of a decode step in one dispatch (F2 + F3 fused): q / k norm, rotation,
//! cache write and attention over the cache.
//!
//! [`crate::ops::qk_rope_append`] and [`crate::ops::ragged_sdpa`] take two dispatches per layer;
//! the fork's `candle_nn::attention::qk_norm_rope_sdpa_ragged` does both in one when the rows of
//! the step extend existing sequences instead of each other, keeping the new key and value of a
//! row in threadgroup memory instead of reading them back from the arena. Two callers use it:
//!
//! * a **beam step** ([`apply`]): the first choice of [`crate::kv::RaggedLayer`], which falls back
//!   to the two ops (candidate passes, whose rows extend each other, always do). The switch is
//!   process wide: `CHIME_CANDLE_FUSED_ATTENTION=0` in the environment (read once) or
//!   [`set_enabled`].
//! * the **decode step of a single sequence** ([`apply_decode`]): one row of one token over the
//!   cache of its sequence, the step of the voice and of the rewrite decoder. The kernel runs one
//!   threadgroup per query head when the step has few rows (the planner of the fork,
//!   `qk_rope_sdpa_ragged_heads_per_group`), which spreads the keys of the one row over 16
//!   threadgroups instead of the 8 of the key / value heads: 9.2 instead of 10.2 us for 215 keys,
//!   14 instead of 18 for 500 and 21 instead of 32 for 1000 (an M5 Max, f16, 16 heads of 128), and
//!   it replaces the two dispatches of the front half and the attention: **5 dispatches per layer**
//!   of a decode step instead of 6. Its predicate is [`decode_exclusion`], its switch
//!   `CHIME_CANDLE_FUSED_DECODE_ATTN=0` ([`set_decode_enabled`]).
//!
//! # The decode row and the pipelined loops
//!
//! The kernel appends the new key and value at the slot the host gives it (`offset[0]`, exactly as
//! the unfused `kv_append_rows` does) and attends the positions `0..=slot`: the key and the value
//! of the slot itself come from the values that the same threadgroup has just computed, never from
//! the cache, so the kernel reads no position that has not been written by an earlier step. The
//! extra step that the pipelined decode loops leave on the device when the host ends the sequence
//! one token late (`voice/src/candle/decoder.rs`, `rewrite/src/candle/ahead.rs`) writes one slot
//! beyond the host's length and attends only the positions below it: nothing ever reads that slot
//! before a later step has appended to it (the host rolls the length back, no data moves), the
//! property that the NaN-poisoned arena tests of both loops check.
//!
//! The ONE predicate that decides whether a step takes this path is [`decode_exclusion`]: it names
//! the reason when it does not, and every reason has a test.

use std::{
    ops::Range,
    sync::atomic::{AtomicU8, AtomicUsize, Ordering},
};

use candle_nn::attention::{RaggedKeys, qk_norm_rope_sdpa_ragged};

use crate::{
    attn::RawQkv,
    device::{DType, Device, Result, Tensor},
    ops::{qk_rope_append, ragged_sdpa},
};

const UNSET: u8 = 0;
const ON: u8 = 1;
const OFF: u8 = 2;
static STATE: AtomicU8 = AtomicU8::new(UNSET);
static CALLS: AtomicUsize = AtomicUsize::new(0);
static DECODE_STATE: AtomicU8 = AtomicU8::new(UNSET);

thread_local! {
    static DECODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// How many times the fused kernel has run for a beam step in this process (diagnostics).
#[must_use]
pub fn calls() -> usize {
    CALLS.load(Ordering::Relaxed)
}

/// How many times the fused kernel has run for the decode step of a single sequence **on the
/// calling thread** (diagnostics: tests and benchmarks check that the path they mean to measure is
/// the one that runs; take a count before and after a piece of work and subtract). Per thread like
/// [`crate::ops::fused_calls`]: the tests of one process run in parallel threads, and a count of
/// the process would be moved by another test, so that a block that lost its hook would pass.
#[must_use]
pub fn decode_calls() -> usize {
    DECODE_CALLS.get()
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

/// Turns the one-dispatch attention of beam steps on or off.
pub fn set_enabled(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// Whether the decode step of a single sequence uses the one-dispatch attention (default: yes;
/// `CHIME_CANDLE_FUSED_DECODE_ATTN` set to `0`, `off`, `false` or `none` turns it off, as does
/// [`set_decode_enabled`]; read once). The path is only offered to a block whose policy fuses the
/// products of one row ([`crate::ops::FusionPolicy::one_row`]: the voice decoder; the rewrite
/// decoder, which has no block, asks for it whenever it decodes one token), so that
/// `CHIME_CANDLE_ONE_ROW=0` is the composed step of the earlier versions, attention included, and
/// the Pinyin engine never takes it.
#[must_use]
pub fn decode_enabled() -> bool {
    match DECODE_STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let on = switch_is_on(
                std::env::var("CHIME_CANDLE_FUSED_DECODE_ATTN")
                    .ok()
                    .as_deref(),
            );
            DECODE_STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

/// The value of `CHIME_CANDLE_FUSED_DECODE_ATTN`: on unless it says `0`, `off`, `false` or `none`.
fn switch_is_on(value: Option<&str>) -> bool {
    value.is_none_or(|v| {
        !matches!(
            v.trim().to_ascii_lowercase().as_str(),
            "0" | "off" | "false" | "none"
        )
    })
}

/// Turns the one-dispatch attention of the decode step of a single sequence on or off (tests and
/// benchmarks that compare the two paths in one process; the layers read it at every step).
pub fn set_decode_enabled(on: bool) {
    DECODE_STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// Shared by the two entry points: the fork's one-dispatch attention of the rows of `raw`.
fn run(
    raw: &RawQkv<'_>,
    (k_cache, v_cache, offset): (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: &RaggedKeys,
    scale: f32,
) -> Result<Tensor> {
    qk_rope_append::check_positions(raw)?;
    let (cos, sin) = raw.rope.tables();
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
    caches: (&Tensor, &Tensor, &Tensor),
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
    CALLS.fetch_add(1, Ordering::Relaxed);
    run(raw, caches, first_slot, keys, scale).map(Some)
}

/// Why the decode step of a single sequence does not take the one-dispatch attention: the answer
/// of [`decode_exclusion`], which is the ONE predicate of that path.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeExclusion {
    /// `CHIME_CANDLE_FUSED_DECODE_ATTN=0` or [`set_decode_enabled`]`(false)`.
    Switch,
    /// The fused front half (`CHIME_CANDLE_QK_ROPE=0`) is off: the kernel takes the projections
    /// before the q / k norms and the rotation.
    FrontHalfOff,
    /// Not a Metal device (the CPU has no such kernel), or tensors on different devices.
    Device,
    /// Activations that are neither `f16` nor `f32` (`bf16`: no engine decodes with it, and its
    /// pipelines are in no manifest).
    Dtype,
    /// More than one row or more than one token: a beam step, a prefill, the verification pass of
    /// the speculative loop. They keep their own paths.
    Rows,
    /// A head size without a kernel (64 and 128 have one).
    HeadSize,
    /// Query heads per key / value head that the kernel does not cover (1, 2 and 4 do), or query
    /// heads that are not a multiple of the key / value heads.
    GroupSize,
    /// A norm on the queries and none on the keys, or the other way round.
    Norms,
    /// Projections whose shapes or dtypes disagree with each other (the composed code reports
    /// them).
    Shapes,
}

/// The head sizes of the kernel.
const DECODE_HEAD_DIMS: [usize; 2] = [64, 128];

/// The ONE predicate of the one-dispatch attention of the decode step of a single sequence: `None`
/// when the step may take it, else the reason it may not. `step_tokens` is the number of tokens of
/// the step (the KV owner's). Everything else of a decode loop keeps the path it had: beams,
/// several rows, a prefill, the verification passes of the speculative loop, the CPU, `bf16`
/// activations, head sizes and group sizes without a kernel, a norm on one of q and k only.
///
/// This is also what the fork's kernel needs: the fork composes the two ops itself for the cases
/// it does not cover, which would be a different path than the kit's own (so the kit never asks).
#[must_use]
pub fn decode_exclusion(raw: &RawQkv<'_>, step_tokens: usize) -> Option<DecodeExclusion> {
    exclusion(
        raw,
        step_tokens,
        decode_enabled(),
        qk_rope_append::enabled(),
    )
}

/// [`decode_exclusion`] with the two process wide switches given: the tests of each reason do not
/// flip a switch that the tests running beside them read.
fn exclusion(
    raw: &RawQkv<'_>,
    step_tokens: usize,
    decode_on: bool,
    front_half_on: bool,
) -> Option<DecodeExclusion> {
    use DecodeExclusion::{
        Device as NotMetal, Dtype, FrontHalfOff, GroupSize, HeadSize, Norms, Rows, Shapes, Switch,
    };
    if !decode_on {
        return Some(Switch);
    }
    if !front_half_on {
        return Some(FrontHalfOff);
    }
    if !raw.q.device().is_metal()
        || !raw.k.device().same_device(raw.q.device())
        || !raw.v.device().same_device(raw.q.device())
    {
        return Some(NotMetal);
    }
    if !matches!(raw.q.dtype(), DType::F16 | DType::F32) {
        return Some(Dtype);
    }
    let (Ok((rows, seq, n_heads, d)), Ok((k_rows, k_seq, n_kv, k_d)), Ok(v_dims)) =
        (raw.q.dims4(), raw.k.dims4(), raw.v.dims4())
    else {
        return Some(Shapes);
    };
    if rows != 1 || seq != 1 || step_tokens != 1 {
        return Some(Rows);
    }
    if (k_rows, k_seq, k_d) != (rows, seq, d)
        || v_dims != (rows, seq, n_kv, d)
        || raw.k.dtype() != raw.q.dtype()
        || raw.v.dtype() != raw.q.dtype()
    {
        return Some(Shapes);
    }
    if !DECODE_HEAD_DIMS.contains(&d) {
        return Some(HeadSize);
    }
    if n_kv == 0 || n_heads % n_kv != 0 || ![1, 2, 4].contains(&(n_heads / n_kv)) {
        return Some(GroupSize);
    }
    if raw.q_norm.is_some() != raw.k_norm.is_some() {
        return Some(Norms);
    }
    None
}

/// The plan of the keys of the decode row that writes the slot `slot` of its cache: the positions
/// `0..=slot` (its own slot last), the one plan that every layer of the step shares (one small
/// upload per step).
///
/// # Errors
///
/// Fails on a device error.
pub(crate) fn decode_keys(slot: usize, device: &Device) -> Result<RaggedKeys> {
    let rows: [(Range<usize>, [u32; 0]); 1] = [(0..slot + 1, [])];
    RaggedKeys::new(&rows, device)
}

/// The attention of one layer of the decode step of a single sequence, in one dispatch: the
/// projections `raw` of the one token of a step of `step_tokens` tokens, written to the slot
/// `first_slot` of the arena views `caches` (`k_cache`, `v_cache`, and `offset`, the device copy of
/// `first_slot`) and attended over the positions `0..=first_slot` (`keys`: the plan of
/// [`decode_keys`], asked for only when the step takes this path). `None` when
/// [`decode_exclusion`] names a reason (nothing has been done then).
///
/// # Errors
///
/// Fails when the position is beyond the rotary tables, when `keys` fails, or on a device error.
pub(crate) fn apply_decode<'k>(
    raw: &RawQkv<'_>,
    step_tokens: usize,
    caches: (&Tensor, &Tensor, &Tensor),
    first_slot: usize,
    keys: impl FnOnce() -> Result<&'k RaggedKeys>,
    scale: f32,
) -> Result<Option<Tensor>> {
    if decode_exclusion(raw, step_tokens).is_some() {
        return Ok(None);
    }
    let keys = keys()?;
    // the tensors that the kernel reads next to q, k, v: on its device, or the fork would run
    // the composition of the two ops
    let (k_cache, v_cache, offset) = caches;
    if ![k_cache, v_cache, offset, keys.plan()]
        .iter()
        .all(|t| t.device().same_device(raw.q.device()))
    {
        return Ok(None);
    }
    DECODE_CALLS.set(DECODE_CALLS.get() + 1);
    run(raw, caches, first_slot, keys, scale).map(Some)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_arguments
)]
mod tests {
    use super::*;
    use crate::{
        device::testing::{devices, noise, tensor},
        rope::{RopeTables, RowPositions},
    };

    /// The projections of one token (and of `rows` rows of `seq` tokens), the norm weights and the
    /// rotary tables: what `RawQkv` borrows.
    struct Fixture {
        q: Tensor,
        k: Tensor,
        v: Tensor,
        q_w: Tensor,
        k_w: Tensor,
        rope: RopeTables,
        positions: RowPositions,
    }

    fn fixture(
        (rows, seq): (usize, usize),
        (hq, hkv, d): (usize, usize, usize),
        dtype: DType,
        device: &Device,
    ) -> Fixture {
        let t = |shape: &[usize], seed: u64, scale: f32| {
            tensor(
                &noise(shape.iter().product(), seed, scale),
                shape,
                dtype,
                device,
            )
            .unwrap()
        };
        let rope = RopeTables::new(d, 1e6, 64, device).unwrap();
        let starts = vec![5; rows];
        Fixture {
            q: t(&[rows, seq, hq, d], 1, 2.0),
            k: t(&[rows, seq, hkv, d], 2, 2.0),
            v: t(&[rows, seq, hkv, d], 3, 2.0),
            q_w: t(&[d], 4, 0.3),
            k_w: t(&[d], 5, 0.3),
            positions: rope.positions(&starts).unwrap(),
            rope,
        }
    }

    impl Fixture {
        fn raw(&self, norms: (bool, bool)) -> RawQkv<'_> {
            RawQkv {
                q: &self.q,
                k: &self.k,
                v: &self.v,
                q_norm: norms.0.then_some(&self.q_w),
                k_norm: norms.1.then_some(&self.k_w),
                eps: 1e-6,
                rope: &self.rope,
                positions: &self.positions,
            }
        }
    }

    /// The Metal devices of the run (none without a GPU: the tests of the reasons that need one
    /// pass without it, like the other GPU tests of the kit).
    fn gpus() -> Vec<Device> {
        devices().into_iter().filter(Device::is_metal).collect()
    }

    /// The one-token step of a decode loop, all switches on.
    fn verdict(raw: &RawQkv<'_>, step_tokens: usize) -> Option<DecodeExclusion> {
        exclusion(raw, step_tokens, true, true)
    }

    #[test]
    fn the_switch_of_the_environment_reads_off_values() {
        assert!(switch_is_on(None));
        for on in ["1", "on", "all", "true", "", " yes ", "anything"] {
            assert!(switch_is_on(Some(on)), "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", " False", "none", "None "] {
            assert!(!switch_is_on(Some(off)), "{off:?}");
        }
    }

    #[test]
    fn a_decode_row_of_the_models_of_the_port_is_accepted() {
        // 16 query heads over 8 key / value heads of 128: the voice and the rewrite decoders; the
        // other group sizes and head sizes that the kernel has
        for device in gpus() {
            for dtype in [DType::F16, DType::F32] {
                for dims in [
                    (16, 8, 128),
                    (16, 8, 64),
                    (8, 8, 128),
                    (8, 2, 128),
                    (8, 2, 64),
                ] {
                    let f = fixture((1, 1), dims, dtype, &device);
                    for norms in [(true, true), (false, false)] {
                        assert_eq!(
                            verdict(&f.raw(norms), 1),
                            None,
                            "{dims:?} {dtype:?} norms {norms:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn the_switch_turns_the_path_off() {
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            let raw = f.raw((true, true));
            assert_eq!(
                exclusion(&raw, 1, false, true),
                Some(DecodeExclusion::Switch)
            );
            // the switch is the first reason: it answers even for a step that has others
            let f = fixture((2, 1), (16, 8, 128), DType::BF16, &device);
            assert_eq!(
                exclusion(&f.raw((true, true)), 1, false, true),
                Some(DecodeExclusion::Switch)
            );
        }
    }

    #[test]
    fn the_unfused_front_half_turns_the_path_off() {
        // the kernel takes the projections before the q / k norms and the rotation: with
        // `CHIME_CANDLE_QK_ROPE=0` the layer handle never offers them
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            assert_eq!(
                exclusion(&f.raw((true, true)), 1, true, false),
                Some(DecodeExclusion::FrontHalfOff)
            );
        }
    }

    #[test]
    fn the_cpu_keeps_the_composed_attention() {
        let f = fixture((1, 1), (16, 8, 128), DType::F32, &Device::Cpu);
        assert_eq!(
            verdict(&f.raw((true, true)), 1),
            Some(DecodeExclusion::Device)
        );
        // a projection on another device than the queries
        for gpu in gpus() {
            let mut f = fixture((1, 1), (16, 8, 128), DType::F16, &gpu);
            f.k = f.k.to_device(&Device::Cpu).unwrap();
            assert_eq!(
                verdict(&f.raw((true, true)), 1),
                Some(DecodeExclusion::Device)
            );
        }
    }

    #[test]
    fn bf16_activations_keep_their_path() {
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::BF16, &device);
            assert_eq!(
                verdict(&f.raw((true, true)), 1),
                Some(DecodeExclusion::Dtype)
            );
        }
    }

    #[test]
    fn several_rows_or_several_tokens_keep_their_paths() {
        for device in gpus() {
            // a beam step: rows of one token
            let f = fixture((4, 1), (16, 8, 128), DType::F16, &device);
            assert_eq!(
                verdict(&f.raw((true, true)), 1),
                Some(DecodeExclusion::Rows)
            );
            // a prefill and a verification pass: one row of several tokens
            for tokens in [2usize, 8, 215] {
                let f = fixture((1, tokens), (16, 8, 128), DType::F16, &device);
                assert_eq!(
                    verdict(&f.raw((true, true)), tokens),
                    Some(DecodeExclusion::Rows),
                    "{tokens} tokens"
                );
            }
            // the step says it has several tokens, the projections one (and the other way round)
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            for tokens in [0usize, 2, 8] {
                assert_eq!(
                    verdict(&f.raw((true, true)), tokens),
                    Some(DecodeExclusion::Rows),
                    "step of {tokens}"
                );
            }
        }
    }

    #[test]
    fn head_sizes_without_a_kernel_keep_their_path() {
        for device in gpus() {
            for d in [32usize, 96, 256] {
                let f = fixture((1, 1), (16, 8, d), DType::F16, &device);
                assert_eq!(
                    verdict(&f.raw((true, true)), 1),
                    Some(DecodeExclusion::HeadSize),
                    "head size {d}"
                );
            }
        }
    }

    #[test]
    fn group_sizes_without_a_kernel_keep_their_path() {
        for device in gpus() {
            // 3 and 8 query heads per key / value head: no kernel; 12 over 8: not a multiple
            for dims in [(24, 8, 128), (32, 4, 128), (12, 8, 128), (16, 3, 128)] {
                let f = fixture((1, 1), dims, DType::F16, &device);
                assert_eq!(
                    verdict(&f.raw((true, true)), 1),
                    Some(DecodeExclusion::GroupSize),
                    "{dims:?}"
                );
            }
        }
    }

    #[test]
    fn a_norm_on_one_of_q_and_k_keeps_its_path() {
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            for norms in [(true, false), (false, true)] {
                assert_eq!(
                    verdict(&f.raw(norms), 1),
                    Some(DecodeExclusion::Norms),
                    "{norms:?}"
                );
            }
        }
    }

    #[test]
    fn projections_that_disagree_keep_their_path() {
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            // keys of another head size, values of another number of heads, keys of another dtype
            let other = fixture((1, 1), (16, 4, 128), DType::F16, &device);
            let wrong_dim = fixture((1, 1), (16, 8, 64), DType::F16, &device);
            let wrong_dtype = fixture((1, 1), (16, 8, 128), DType::F32, &device);
            for (what, k, v) in [
                ("keys of 64", &wrong_dim.k, &f.v),
                ("values of 4 heads", &f.k, &other.v),
                ("f32 keys", &wrong_dtype.k, &f.v),
                ("f32 values", &f.k, &wrong_dtype.v),
            ] {
                let raw = RawQkv {
                    q: &f.q,
                    k,
                    v,
                    q_norm: Some(&f.q_w),
                    k_norm: Some(&f.k_w),
                    eps: 1e-6,
                    rope: &f.rope,
                    positions: &f.positions,
                };
                assert_eq!(verdict(&raw, 1), Some(DecodeExclusion::Shapes), "{what}");
            }
            // a query that is not four-dimensional
            let flat = f.q.reshape((16, 128)).unwrap();
            let raw = RawQkv {
                q: &flat,
                k: &f.k,
                v: &f.v,
                q_norm: Some(&f.q_w),
                k_norm: Some(&f.k_w),
                eps: 1e-6,
                rope: &f.rope,
                positions: &f.positions,
            };
            assert_eq!(verdict(&raw, 1), Some(DecodeExclusion::Shapes));
        }
    }

    #[test]
    fn the_plan_of_a_decode_row_lists_every_position_up_to_its_slot() {
        for device in devices() {
            for slot in [0usize, 1, 7, 214, 1023] {
                let keys = decode_keys(slot, &device).unwrap();
                assert_eq!(keys.rows(), 1);
                assert_eq!(keys.row(0), (0..slot + 1, &[][..]));
                assert_eq!((keys.max_keys(), keys.end_position()), (slot + 1, slot + 1));
            }
        }
    }
}
