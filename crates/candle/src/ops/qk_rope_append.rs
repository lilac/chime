//! Fused q / k norm + rotary embedding + KV append (F2): the front half of the attention of a
//! layer in one dispatch.
//!
//! A layer of Qwen3 turns the output of the fused QKV projection into the rotated queries and the
//! rows of the KV cache with a copy, two norms, two scalings, a rotation and two cache writes: six
//! tiny dependent dispatches whose cost is their launch. The fork's
//! `candle_nn::attention::qk_norm_rope_kv_append` does all of it at once, reading q, k and v in
//! place (slices of the projection output, adapters applied) and writing the keys and values to
//! the arena slots of the step. It is reached through [`crate::attn::LayerAttend::attend_raw`] of
//! the layer handles of the KV owners ([`crate::kv::CachedStep::layer`],
//! [`crate::kv::RaggedStep::layer`]), which know the arena; the composed path of
//! [`crate::block::Qwen3Block`] stays the fallback (CPU, other head sizes, the switch below turned
//! off) and the reference of the tests.
//!
//! The switch is process wide: `CHIME_CANDLE_QK_ROPE=0` in the environment (read once) or
//! [`set_enabled`].

use std::sync::atomic::{AtomicU8, AtomicUsize, Ordering};

use candle_nn::attention::qk_norm_rope_kv_append;

use crate::{
    attn::RawQkv,
    device::{DType, Error, Result, Tensor},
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

/// Whether layers use the fused q / k norm + rope + append (default: yes;
/// `CHIME_CANDLE_QK_ROPE=0` turns it off, as does [`set_enabled`]).
#[must_use]
pub fn enabled() -> bool {
    match STATE.load(Ordering::Relaxed) {
        ON => true,
        OFF => false,
        _ => {
            let on = std::env::var("CHIME_CANDLE_QK_ROPE").map_or(true, |v| v != "0");
            STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
            on
        }
    }
}

/// Turns the fused q / k norm + rope + append on or off.
pub fn set_enabled(on: bool) {
    STATE.store(if on { ON } else { OFF }, Ordering::Relaxed);
}

/// Whether the kernel handles these projections: Metal, a float dtype, head size 64 or 128.
pub(crate) fn supported(raw: &RawQkv<'_>) -> bool {
    let Ok((_, _, _, d)) = raw.q.dims4() else {
        return false;
    };
    raw.q.device().is_metal()
        && matches!(raw.q.dtype(), DType::F16 | DType::BF16 | DType::F32)
        && [64, 128].contains(&d)
        && raw.q_norm.is_some() == raw.k_norm.is_some()
}

/// Checks on the host that the rows of `raw` and their positions fit the rotary tables (the
/// kernels would write NaNs for a position beyond them: the positions never leave the host check).
pub(crate) fn check_positions(raw: &RawQkv<'_>) -> Result<()> {
    let (rows, seq, _, _) = raw.q.dims4()?;
    if raw.positions.rows() != rows {
        return Err(Error::Msg(format!(
            "rope: {} start positions for {rows} batch rows",
            raw.positions.rows()
        )));
    }
    let last = raw.positions.starts().iter().max().map_or(0, |&s| s + seq);
    if last > raw.rope.max_positions() {
        return Err(Error::Msg(format!(
            "rope: position {} is beyond the {} positions of the tables",
            last - 1,
            raw.rope.max_positions()
        )));
    }
    Ok(())
}

/// Normalizes, rotates and caches the q, k, v of one layer of a step: returns the rotated queries
/// `[batch, n_heads, seq, head_dim]` and writes the keys and values to the slots
/// `offset[0] + b * seq + s` of `k_cache`, `v_cache` (`[1, n_kv_heads, cap, head_dim]` arena
/// views). `None` when the fused kernel does not apply (the caller then runs the composed code).
///
/// # Errors
///
/// Fails when a position is beyond the rotary tables or on a device error.
pub(crate) fn apply(
    raw: &RawQkv<'_>,
    k_cache: &Tensor,
    v_cache: &Tensor,
    offset: &Tensor,
) -> Result<Option<Tensor>> {
    if !enabled() || !supported(raw) {
        return Ok(None);
    }
    check_positions(raw)?;
    let (cos, sin) = raw.rope.tables();
    CALLS.fetch_add(1, Ordering::Relaxed);
    qk_norm_rope_kv_append(
        raw.q,
        raw.k,
        raw.v,
        raw.q_norm,
        raw.k_norm,
        raw.eps,
        (cos, sin, raw.positions.tensor()),
        (k_cache, v_cache, offset),
    )
    .map(Some)
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use candle_nn::kv_cache::kv_append_rows;

    use super::*;
    use crate::{
        device::{
            Device,
            testing::{devices, diff, noise, tensor, to_f32},
        },
        norm::rms_norm_heads,
        rope::{RopeTables, rope_rows},
    };

    const HEADS: usize = 4;
    const KV_HEADS: usize = 2;

    /// The projections of `rows` tokens of `seq` positions, the arena `[2, kv, cap, d]`.
    struct Fixture {
        qkv: Tensor,
        q_w: Tensor,
        k_w: Tensor,
        rope: RopeTables,
        arena: Tensor,
        offset: Tensor,
    }

    fn fixture(rows: usize, seq: usize, d: usize, device: &Device) -> Fixture {
        let total = HEADS + 2 * KV_HEADS;
        let qkv = tensor(
            &noise(rows * seq * total * d, 3, 3.0),
            &[rows, seq, total, d],
            DType::F16,
            device,
        )
        .unwrap();
        let weight = |seed| {
            let w: Vec<f32> = noise(d, seed, 0.4).iter().map(|v| v + 1.0).collect();
            tensor(&w, &[d], DType::F16, device).unwrap()
        };
        Fixture {
            qkv,
            q_w: weight(5),
            k_w: weight(6),
            rope: RopeTables::new(d, 1e6, 64, device).unwrap(),
            arena: tensor(
                &noise(2 * KV_HEADS * 40 * d, 7, 1.0),
                &[2, KV_HEADS, 40, d],
                DType::F16,
                device,
            )
            .unwrap(),
            offset: Tensor::from_vec(vec![9u32], 1, device).unwrap(),
        }
    }

    fn raw<'a>(
        f: &'a Fixture,
        views: &'a (Tensor, Tensor, Tensor),
        positions: &'a crate::rope::RowPositions,
        norms: bool,
    ) -> RawQkv<'a> {
        RawQkv {
            q: &views.0,
            k: &views.1,
            v: &views.2,
            q_norm: norms.then_some(&f.q_w),
            k_norm: norms.then_some(&f.k_w),
            eps: 1e-6,
            rope: &f.rope,
            positions,
        }
    }

    fn views(f: &Fixture) -> (Tensor, Tensor, Tensor) {
        (
            f.qkv.narrow(2, 0, HEADS).unwrap(),
            f.qkv.narrow(2, HEADS, KV_HEADS).unwrap(),
            f.qkv.narrow(2, HEADS + KV_HEADS, KV_HEADS).unwrap(),
        )
    }

    #[test]
    fn the_fused_front_half_equals_the_composed_code() {
        for device in devices() {
            for (rows, seq, d) in [(8usize, 1usize, 128usize), (1, 6, 128), (3, 1, 64)] {
                let f = fixture(rows, seq, d, &device);
                let starts: Vec<usize> = (0..rows).map(|r| 5 + 3 * r).collect();
                let positions = f.rope.positions(&starts).unwrap();
                let v = views(&f);
                let fused = apply(
                    &raw(&f, &v, &positions, true),
                    &f.arena.narrow(0, 0, 1).unwrap(),
                    &f.arena.narrow(0, 1, 1).unwrap(),
                    &f.offset,
                )
                .unwrap();
                if !device.is_metal() {
                    assert!(fused.is_none(), "no fused kernel off Metal");
                    continue;
                }
                let q_fused = fused.expect("the kernel applies");
                // the composed code: q / k norms, rotations, two cache appends
                let heads = |t: &Tensor, w: &Tensor| {
                    let t = t.transpose(1, 2).unwrap().contiguous().unwrap();
                    rope_rows(&rms_norm_heads(&t, w, 1e-6).unwrap(), &positions, &f.rope).unwrap()
                };
                let q_ref = heads(&v.0, &f.q_w);
                let k_ref = heads(&v.1, &f.k_w);
                let v_ref = v.2.transpose(1, 2).unwrap();
                let composed = tensor(
                    &to_f32(&f.arena).unwrap(),
                    &[2, KV_HEADS, 40, d],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let fold = |t: &Tensor| {
                    if rows > 1 {
                        t.transpose(0, 2).unwrap()
                    } else {
                        t.clone()
                    }
                };
                kv_append_rows(&composed.narrow(0, 0, 1).unwrap(), &fold(&k_ref), &f.offset)
                    .unwrap();
                kv_append_rows(&composed.narrow(0, 1, 1).unwrap(), &fold(&v_ref), &f.offset)
                    .unwrap();
                let (max, _) = diff(&to_f32(&q_fused).unwrap(), &to_f32(&q_ref).unwrap());
                assert!(max < 8e-3, "q {rows}x{seq} d={d}: {max}");
                let (max, _) = diff(&to_f32(&f.arena).unwrap(), &to_f32(&composed).unwrap());
                assert!(max < 8e-3, "cache {rows}x{seq} d={d}: {max}");
            }
        }
    }

    #[test]
    fn unsupported_cases_run_the_composed_code() {
        for device in devices() {
            // a norm on q only, and a head size without a kernel: the fused op is not offered
            for (norm_on_q_only, d) in [(true, 128usize), (false, 96)] {
                let f = fixture(2, 1, d, &device);
                let positions = f.rope.positions(&[1, 2]).unwrap();
                let v = views(&f);
                let (kc, vc) = (
                    f.arena.narrow(0, 0, 1).unwrap(),
                    f.arena.narrow(0, 1, 1).unwrap(),
                );
                let mut r = raw(&f, &v, &positions, true);
                if norm_on_q_only {
                    r.k_norm = None;
                }
                assert!(apply(&r, &kc, &vc, &f.offset).unwrap().is_none());
            }
        }
    }

    #[test]
    fn positions_beyond_the_tables_are_an_error() {
        for device in devices().into_iter().filter(Device::is_metal) {
            let f = fixture(1, 3, 128, &device);
            // the tables hold 64 positions: the tokens of a start 62 reach position 64
            let positions = f.rope.positions(&[62]).unwrap();
            let v = views(&f);
            let (kc, vc) = (
                f.arena.narrow(0, 0, 1).unwrap(),
                f.arena.narrow(0, 1, 1).unwrap(),
            );
            let err = apply(&raw(&f, &v, &positions, true), &kc, &vc, &f.offset).unwrap_err();
            assert!(err.to_string().contains("beyond"), "{err}");
            let ok = f.rope.positions(&[61]).unwrap();
            assert!(
                apply(&raw(&f, &v, &ok, true), &kc, &vc, &f.offset)
                    .unwrap()
                    .is_some()
            );
        }
    }
}
