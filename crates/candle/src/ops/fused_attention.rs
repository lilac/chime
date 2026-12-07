//! The whole attention of a decode step in one dispatch (F2 + F3 fused): q / k norm, rotation,
//! cache write and attention over the cache.
//!
//! [`crate::ops::qk_rope_append`] and [`crate::ops::ragged_sdpa`] take two dispatches per layer;
//! the fork's `candle_nn::attention::qk_norm_rope_sdpa_ragged` does both in one when the rows of
//! the step extend existing sequences instead of each other, keeping the new key and value of a
//! row in threadgroup memory instead of reading them back from the arena. Two callers use it:
//!
//! * a **beam step** (`apply`): the first choice of [`crate::kv::RaggedLayer`], which falls back to
//!   the two ops (candidate passes, whose rows extend each other, always do). The switch is process
//!   wide: `CHIME_CANDLE_FUSED_ATTENTION=0` in the environment (read once) or [`set_enabled`].
//! * the **decode step of a single sequence** (`apply_decode`): one row of one token over the cache
//!   of its sequence, the step of the voice and of the rewrite decoder. The kernel runs one
//!   threadgroup per query head when the step has few rows (the planner of the fork,
//!   `qk_rope_sdpa_ragged_heads_per_group`), and it replaces the two dispatches of the front half
//!   (q / k norm, rotation, cache write) and of the attention: **5 dispatches per layer** of a
//!   decode step instead of 6 (the voice decoder; 1 instead of 7 for the rewrite decoder, whose
//!   layer is composed). GPU time of that part of a layer, in a dependent chain (the fork's
//!   `sdpa_ragged_benchmarks`, an M5 Max, 16 heads over 8 of 128, one row; indicative: the machine
//!   was loaded): 2 to 3 us (15 to 24 %) less than the two dispatches for 100 to 950 keys, in `f16`
//!   and in `f32`, and 2 to 22 us MORE from 1,024 keys, where the vector kernel of the composed
//!   attention splits the keys over 64 blocks ([`DecodeExclusion::LongCache`]). Its predicate is
//!   [`decode_exclusion`]; its switch `CHIME_CANDLE_FUSED_DECODE_ATTN` ([`DecodeSwitch`]) is `auto`
//!   by default: the rewrite decoder (`f32`) takes it on every GPU, the voice decoder (`f16`) on
//!   the GPUs with the neural accelerators only, and only for the models whose entry in the table
//!   of the engine names the attention ([`crate::ops::OneRowOps::attention`]; the voice decoders'
//!   table is `crates/voice/src/candle/one_row.rs`): the saving is the same 2 to 3 us a layer
//!   whatever the model, 3.4 to 5.8 % of the 1.6 ms step of the 0.6B decoder and 1.7 to 3.0 % of
//!   the 3.1 to 3.3 ms step of the Pro decoder, which is what makes a default or not (3 % per token
//!   in the A/B of the whole decoder).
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
/// The state of [`decode_switch`]: not read yet, or one of the three answers.
const SWITCH_ON: u8 = 1;
const SWITCH_OFF: u8 = 2;
const SWITCH_AUTO: u8 = 3;
static DECODE_STATE: AtomicU8 = AtomicU8::new(UNSET);

thread_local! {
    static DECODE_CALLS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// What [`scoped_decode_switch`] says on this thread, if anything.
    static DECODE_SCOPED: std::cell::Cell<Option<DecodeSwitch>> = const { std::cell::Cell::new(None) };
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

/// What `CHIME_CANDLE_FUSED_DECODE_ATTN` says about the one-dispatch attention of the decode step
/// of a single sequence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DecodeSwitch {
    /// The default: for `f16` activations (the voice decoder) the GPUs with the neural accelerators
    /// (the M5 family) take it and the others do not; for `f32` activations (the rewrite decoder)
    /// every GPU does. An engine whose policy leaves the attention out of the products of one row
    /// ([`crate::ops::OneRowOps::attention`] off) does not ask for it, whatever the switch says:
    /// the switch lifts the conditions of the GPU and of the dtype, the policy names the models.
    /// The product replay of the voice engine
    /// (`golden/voice/real_engine/product_*.json`, the worker over the candle engine) is the same
    /// with and without the kernel on the first, and moves one transcript of the 0.6B pack on the
    /// others (`mixed_codeswitch_02`, a near tie that the rounding of the attention in `f16`
    /// decides: the parity gates decide the default, and a speed-up that moves a replay result is
    /// opt-in). In `f32` the kernel changes the logits of the rewrite decoder by 1e-6 of their
    /// size (4e-5 at most, against margins of 0.1 and more between the greedy token and the
    /// next), and its gates (R.1, R.2: the transcripts of the real engine) are the same with
    /// the kernel on every GPU.
    Auto,
    /// `1`, `on`, `all` or `true`: every GPU takes it.
    On,
    /// `0`, `off`, `false` or `none`: no GPU takes it.
    Off,
}

/// `CHIME_CANDLE_FUSED_DECODE_ATTN` as a switch: unset or `auto` is [`DecodeSwitch::Auto`], `0`,
/// `off`, `false` and `none` are [`DecodeSwitch::Off`], anything else is [`DecodeSwitch::On`].
fn parse_switch(value: Option<&str>) -> DecodeSwitch {
    let Some(v) = value else {
        return DecodeSwitch::Auto;
    };
    match v.trim().to_ascii_lowercase().as_str() {
        "auto" => DecodeSwitch::Auto,
        "0" | "off" | "false" | "none" => DecodeSwitch::Off,
        _ => DecodeSwitch::On,
    }
}

/// The switch of the one-dispatch attention of the decode step of a single sequence: what
/// [`scoped_decode_switch`] says on this thread, else what [`set_decode_enabled`] or the
/// environment variable `CHIME_CANDLE_FUSED_DECODE_ATTN` says (read once).
///
/// The path is only offered to a block whose policy fuses the products of one row
/// ([`crate::ops::FusionPolicy::one_row`]: the voice decoder; the rewrite decoder, which has no
/// block, asks for it whenever it decodes one token), so that `CHIME_CANDLE_ONE_ROW=0` is the
/// composed step of the earlier versions, attention included, and the Pinyin engine never takes
/// it; and only to a block whose policy names the attention ([`crate::ops::OneRowOps::attention`]:
/// the engine's table says for which model).
#[must_use]
pub fn decode_switch() -> DecodeSwitch {
    if let Some(scoped) = DECODE_SCOPED.get() {
        return scoped;
    }
    match DECODE_STATE.load(Ordering::Relaxed) {
        SWITCH_ON => DecodeSwitch::On,
        SWITCH_OFF => DecodeSwitch::Off,
        SWITCH_AUTO => DecodeSwitch::Auto,
        _ => {
            let switch = parse_switch(
                std::env::var("CHIME_CANDLE_FUSED_DECODE_ATTN")
                    .ok()
                    .as_deref(),
            );
            set_decode_switch(switch);
            switch
        }
    }
}

/// Chooses the switch for the whole process from now on.
pub fn set_decode_switch(switch: DecodeSwitch) {
    DECODE_STATE.store(
        match switch {
            DecodeSwitch::On => SWITCH_ON,
            DecodeSwitch::Off => SWITCH_OFF,
            DecodeSwitch::Auto => SWITCH_AUTO,
        },
        Ordering::Relaxed,
    );
}

/// Forces the kernel on every GPU (`true`) or on none (`false`) for the whole process from now on
/// (benchmarks that compare the two paths in one process; the layers read it at every step).
pub fn set_decode_enabled(on: bool) {
    set_decode_switch(if on {
        DecodeSwitch::On
    } else {
        DecodeSwitch::Off
    });
}

/// Whether the decode step of a single sequence on `device` with activations of `dtype` takes the
/// one-dispatch attention as far as the switch goes (the other reasons are [`decode_exclusion`]'s).
#[must_use]
pub fn decode_enabled_for(device: &Device, dtype: DType) -> bool {
    switch_allows(decode_switch(), dtype, || super::has_accelerators(device))
}

/// What a switch lets a GPU do for activations of `dtype`, given the answer about its accelerators
/// (asked for only by [`DecodeSwitch::Auto`] with `f16` activations).
fn switch_allows(switch: DecodeSwitch, dtype: DType, accelerators: impl FnOnce() -> bool) -> bool {
    match switch {
        DecodeSwitch::On => true,
        DecodeSwitch::Off => false,
        DecodeSwitch::Auto => dtype == DType::F32 || accelerators(),
    }
}

/// Puts the switch of the thread back when dropped (see [`scoped_decode_switch`]).
#[derive(Debug)]
pub struct ScopedDecodeSwitch(Option<DecodeSwitch>);

impl Drop for ScopedDecodeSwitch {
    fn drop(&mut self) {
        DECODE_SCOPED.set(self.0);
    }
}

/// Forces the switch for the calling thread until the guard is dropped, whatever the process says:
/// the tests of one process run in parallel threads, and one that flips the switch of the process
/// would change what the others test. The work of an engine call runs on the thread that calls it.
#[must_use = "the switch is the thread's own until the guard is dropped"]
pub fn scoped_decode_switch(switch: DecodeSwitch) -> ScopedDecodeSwitch {
    ScopedDecodeSwitch(DECODE_SCOPED.replace(Some(switch)))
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
    /// The switch is left at [`DecodeSwitch::Auto`], the activations are `f16` and the GPU has no
    /// neural accelerators.
    NoAccelerators,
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
    /// A cache so long that the composed attention is faster: from 1,024 keys (the fork's
    /// `SDPA_2PASS_MIN_KEYS`) the vector kernel of `candle_nn::ops::sdpa` splits the keys over 64
    /// blocks and two dispatches, and the one-dispatch kernel, which has one threadgroup per query
    /// head and runs its keys one after the other, is 5 to 25 % slower than that and the front half
    /// together (M5 Max, 16 heads of 128, f16 and f32, 1,023 to 4,000 keys), where it is 14 to 22 %
    /// faster below.
    LongCache,
}

/// The head sizes of the kernel.
const DECODE_HEAD_DIMS: [usize; 2] = [64, 128];

/// The ONE predicate of the one-dispatch attention of the decode step of a single sequence: `None`
/// when the step may take it, else the reason it may not. `step_tokens` is the number of tokens of
/// the step (the KV owner's), `keys` the number of keys the token attends (its own included).
/// Everything else of a decode loop keeps the path it had: beams, several rows, a prefill, the
/// verification passes of the speculative loop, the CPU, `bf16` activations, head sizes and group
/// sizes without a kernel, a norm on one of q and k only, caches that the composed attention reads
/// faster.
///
/// This is also what the fork's kernel needs: the fork composes the two ops itself for the cases
/// it does not cover, which would be a different path than the kit's own (so the kit never asks).
#[must_use]
pub fn decode_exclusion(
    raw: &RawQkv<'_>,
    step_tokens: usize,
    keys: usize,
) -> Option<DecodeExclusion> {
    exclusion(
        raw,
        (step_tokens, keys),
        decode_switch(),
        qk_rope_append::enabled(),
        || super::has_accelerators(raw.q.device()),
    )
}

/// [`decode_exclusion`] with the two switches of the process and the answer about the accelerators
/// given: the tests of each reason do not flip a switch that the tests running beside them read.
fn exclusion(
    raw: &RawQkv<'_>,
    (step_tokens, keys): (usize, usize),
    switch: DecodeSwitch,
    front_half_on: bool,
    accelerators: impl FnOnce() -> bool,
) -> Option<DecodeExclusion> {
    use DecodeExclusion::{
        Device as NotMetal, Dtype, FrontHalfOff, GroupSize, HeadSize, LongCache, NoAccelerators,
        Norms, Rows, Shapes, Switch,
    };
    if switch == DecodeSwitch::Off {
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
    if !switch_allows(switch, raw.q.dtype(), accelerators) {
        return Some(NoAccelerators);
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
    if composed_attention_is_two_pass(keys, n_heads / n_kv, d) {
        return Some(LongCache);
    }
    None
}

/// Whether the composed attention (`candle_nn::ops::sdpa`) of one query over `keys` keys runs the
/// 2-pass vector kernel of the fork, which is the faster path for the long caches (see
/// [`DecodeExclusion::LongCache`]); the kit asks the fork, so that its threshold is the fork's.
#[cfg(target_vendor = "apple")]
fn composed_attention_is_two_pass(keys: usize, gqa: usize, head_dim: usize) -> bool {
    candle_metal_kernels::sdpa_vector_2pass_blocks(keys, 1, gqa, head_dim).is_some()
}

/// Non-Apple builds have no Metal kernels, and no decode row reaches this far.
#[cfg(not(target_vendor = "apple"))]
fn composed_attention_is_two_pass(_keys: usize, _gqa: usize, _head_dim: usize) -> bool {
    false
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
    if decode_exclusion(raw, step_tokens, first_slot + 1).is_some() {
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

    /// The keys of the decode row of the tests: a clip of the product.
    const KEYS: usize = 216;

    /// The one-token step of a decode loop, the kernel forced on and the front half on.
    fn verdict(raw: &RawQkv<'_>, step_tokens: usize) -> Option<DecodeExclusion> {
        exclusion(raw, (step_tokens, KEYS), DecodeSwitch::On, true, || false)
    }

    #[test]
    fn the_switch_of_the_environment_reads_its_values() {
        assert_eq!(parse_switch(None), DecodeSwitch::Auto);
        for auto in ["auto", "AUTO", " Auto "] {
            assert_eq!(parse_switch(Some(auto)), DecodeSwitch::Auto, "{auto:?}");
        }
        for on in ["1", "on", "all", "true", "", " yes ", "anything"] {
            assert_eq!(parse_switch(Some(on)), DecodeSwitch::On, "{on:?}");
        }
        for off in ["0", "off", "OFF", "false", " False", "none", "None "] {
            assert_eq!(parse_switch(Some(off)), DecodeSwitch::Off, "{off:?}");
        }
    }

    #[test]
    fn the_scoped_switch_is_the_one_of_its_thread_until_it_is_dropped() {
        let outer = decode_switch();
        // a value that is not the process's: another thread must not see it
        let other = if outer == DecodeSwitch::Off {
            DecodeSwitch::On
        } else {
            DecodeSwitch::Off
        };
        {
            let _on = scoped_decode_switch(DecodeSwitch::On);
            assert_eq!(decode_switch(), DecodeSwitch::On);
            {
                let _other = scoped_decode_switch(other);
                assert_eq!(decode_switch(), other);
                assert_eq!(std::thread::spawn(decode_switch).join().unwrap(), outer);
            }
            assert_eq!(decode_switch(), DecodeSwitch::On);
        }
        assert_eq!(decode_switch(), outer);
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
                exclusion(&raw, (1, KEYS), DecodeSwitch::Off, true, || true),
                Some(DecodeExclusion::Switch)
            );
            // the switch is the first reason: it answers even for a step that has others
            let f = fixture((2, 1), (16, 8, 128), DType::BF16, &device);
            assert_eq!(
                exclusion(
                    &f.raw((true, true)),
                    (1, KEYS),
                    DecodeSwitch::Off,
                    true,
                    || true
                ),
                Some(DecodeExclusion::Switch)
            );
        }
    }

    #[test]
    fn by_default_f16_takes_the_path_on_the_accelerator_gpus_only_and_f32_on_every_gpu() {
        for device in gpus() {
            // f16 (the voice decoder): the accelerators decide
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            let raw = f.raw((true, true));
            let auto = |accelerators: bool| {
                exclusion(&raw, (1, KEYS), DecodeSwitch::Auto, true, move || {
                    accelerators
                })
            };
            assert_eq!(auto(false), Some(DecodeExclusion::NoAccelerators));
            assert_eq!(auto(true), None);
            // f32 (the rewrite decoder): every GPU, and the question is not even asked
            let g = fixture((1, 1), (16, 8, 128), DType::F32, &device);
            let raw32 = g.raw((true, true));
            assert_eq!(
                exclusion(&raw32, (1, KEYS), DecodeSwitch::Auto, true, || {
                    panic!("asked for the accelerators")
                }),
                None
            );
            // asked for by name, every GPU takes it
            assert_eq!(
                exclusion(&raw, (1, KEYS), DecodeSwitch::On, true, || false),
                None,
                "forced on"
            );
            // the question is not asked for a switch that already answers
            for switch in [DecodeSwitch::On, DecodeSwitch::Off] {
                exclusion(&raw, (1, KEYS), switch, true, || {
                    panic!("asked for the accelerators")
                });
            }
            // and the CPU is not "a GPU without accelerators"
            let cpu = fixture((1, 1), (16, 8, 128), DType::F32, &Device::Cpu);
            assert_eq!(
                exclusion(
                    &cpu.raw((true, true)),
                    (1, KEYS),
                    DecodeSwitch::Auto,
                    true,
                    || { false }
                ),
                Some(DecodeExclusion::Device)
            );
        }
    }

    #[test]
    fn a_switch_lets_the_gpus_do_what_it_says() {
        for dtype in [DType::F16, DType::F32] {
            assert!(switch_allows(DecodeSwitch::On, dtype, || false));
            assert!(!switch_allows(DecodeSwitch::Off, dtype, || true));
        }
        assert!(switch_allows(DecodeSwitch::Auto, DType::F16, || true));
        assert!(!switch_allows(DecodeSwitch::Auto, DType::F16, || false));
        assert!(switch_allows(DecodeSwitch::Auto, DType::F32, || false));
        for (fixed, dtype) in [
            (DecodeSwitch::On, DType::F16),
            (DecodeSwitch::Off, DType::F16),
            (DecodeSwitch::Auto, DType::F32),
        ] {
            switch_allows(fixed, dtype, || panic!("asked for the accelerators"));
        }
    }

    #[test]
    fn the_default_of_the_process_follows_the_accelerators_of_the_gpu_for_f16() {
        // (no variable of the environment says otherwise in the runs of the gates; the scoped
        // switch is the thread's own)
        for device in gpus() {
            let _auto = scoped_decode_switch(DecodeSwitch::Auto);
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            let raw = f.raw((true, true));
            let want = crate::ops::has_accelerators(&device) && qk_rope_append::enabled();
            assert_eq!(decode_exclusion(&raw, 1, KEYS).is_none(), want);
            assert_eq!(
                decode_enabled_for(&device, DType::F16),
                crate::ops::has_accelerators(&device)
            );
            assert!(decode_enabled_for(&device, DType::F32));
            let _off = scoped_decode_switch(DecodeSwitch::Off);
            assert_eq!(
                decode_exclusion(&raw, 1, KEYS),
                Some(DecodeExclusion::Switch)
            );
            assert!(!decode_enabled_for(&device, DType::F16));
            assert!(!decode_enabled_for(&device, DType::F32));
            let _on = scoped_decode_switch(DecodeSwitch::On);
            assert!(decode_enabled_for(&device, DType::F16));
        }
    }

    #[test]
    fn the_unfused_front_half_turns_the_path_off() {
        // the kernel takes the projections before the q / k norms and the rotation: with
        // `CHIME_CANDLE_QK_ROPE=0` the layer handle never offers them
        for device in gpus() {
            let f = fixture((1, 1), (16, 8, 128), DType::F16, &device);
            assert_eq!(
                exclusion(
                    &f.raw((true, true)),
                    (1, KEYS),
                    DecodeSwitch::On,
                    false,
                    || true
                ),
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
    fn a_cache_that_the_composed_attention_reads_faster_keeps_its_path() {
        // from 1,024 keys the composed attention is the 2-pass vector kernel of the fork, which
        // beats the one-dispatch kernel (one threadgroup per head, the keys one after the other)
        for device in gpus() {
            for dtype in [DType::F16, DType::F32] {
                let f = fixture((1, 1), (16, 8, 128), dtype, &device);
                let raw = f.raw((true, true));
                let at = |keys: usize| exclusion(&raw, (1, keys), DecodeSwitch::On, true, || false);
                for keys in [1, 215, 600, 1000, 1023] {
                    assert_eq!(at(keys), None, "{keys} keys {dtype:?}");
                }
                for keys in [1024, 1025, 2000, 4000, 100_000] {
                    assert_eq!(
                        at(keys),
                        Some(DecodeExclusion::LongCache),
                        "{keys} keys {dtype:?}"
                    );
                }
                // asked the fork's own question: the threshold is the fork's
                #[cfg(target_vendor = "apple")]
                assert_eq!(
                    (1..2100).find(|&k| composed_attention_is_two_pass(k, 2, 128)),
                    Some(candle_metal_kernels::SDPA_2PASS_MIN_KEYS)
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
