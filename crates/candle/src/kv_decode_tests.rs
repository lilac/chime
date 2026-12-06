//! The decode row of a single sequence through the layer handle of a [`CachedStep`]
//! ([`LayerAttend::attend_decode`]: the whole attention of a layer in one dispatch, see
//! [`crate::ops::fused_attention`]): the kernel writes the new key and value to the slot that the
//! host gives it exactly as the two-dispatch path does, attends the positions up to the slot and
//! nothing else, and the extra step that a pipelined decode loop leaves behind is read by nothing.
//!
//! No test here flips a process wide switch (the tests of a binary run in parallel threads): each
//! takes the switch of its own thread ([`fused_attention::scoped_decode_switch`]), and what runs is
//! told by the per-thread count of the kernel ([`fused_attention::decode_calls`]) and by the
//! dispatches of a private queue.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::type_complexity
)]

use super::*;
use crate::{
    device::testing::{devices, diff, noise, tensor, to_f32},
    norm::rms_norm_heads,
    ops::{
        fused_attention::{DecodeSwitch, scoped_decode_switch},
        testing::{encoders, private_gpu},
    },
    rope::{RopeTables, RowPositions, rope_rows},
};

const EPS: f32 = 1e-6;
const LAYERS: usize = 2;

/// Query heads, key / value heads, head size and element type of a case.
#[derive(Clone, Copy, Debug)]
struct Dims {
    hq: usize,
    hkv: usize,
    d: usize,
    dtype: DType,
}

/// The production attention of the voice and rewrite decoders (16 query heads over 8 of 128), and a
/// small one with another head size and group size.
fn cases() -> Vec<Dims> {
    let mut v = Vec::new();
    for dtype in [DType::F16, DType::F32] {
        v.push(Dims {
            hq: 16,
            hkv: 8,
            d: 128,
            dtype,
        });
        v.push(Dims {
            hq: 4,
            hkv: 2,
            d: 64,
            dtype,
        });
    }
    v
}

fn metal_devices() -> Vec<Device> {
    devices().into_iter().filter(Device::is_metal).collect()
}

fn shape_of(c: Dims) -> KvShape {
    KvShape {
        layers: LAYERS,
        n_kv: c.hkv,
        head_dim: c.d,
        dtype: c.dtype,
    }
}

fn scale_of(c: Dims) -> f32 {
    1.0 / (c.d as f32).sqrt()
}

fn t(data: &[f32], shape: &[usize], c: Dims, device: &Device) -> Tensor {
    tensor(data, shape, c.dtype, device).unwrap()
}

/// The projections of one token of one layer (`[1, 1, heads, d]`, before the norms and the
/// rotation), as the block's fused QKV product leaves them.
struct Token {
    q: Tensor,
    k: Tensor,
    v: Tensor,
}

impl Token {
    fn new(c: Dims, seed: u64, device: &Device) -> Self {
        Self {
            q: t(&noise(c.hq * c.d, seed, 2.0), &[1, 1, c.hq, c.d], c, device),
            k: t(
                &noise(c.hkv * c.d, seed + 1, 2.0),
                &[1, 1, c.hkv, c.d],
                c,
                device,
            ),
            v: t(
                &noise(c.hkv * c.d, seed + 2, 2.0),
                &[1, 1, c.hkv, c.d],
                c,
                device,
            ),
        }
    }
}

/// The norm weights (around 1) and the rotary tables of a case.
struct Model {
    q_w: Tensor,
    k_w: Tensor,
    rope: RopeTables,
}

impl Model {
    fn new(c: Dims, device: &Device) -> Self {
        let w = |seed| {
            let v: Vec<f32> = noise(c.d, seed, 0.3).iter().map(|x| x + 1.0).collect();
            t(&v, &[c.d], c, device)
        };
        Self {
            q_w: w(41),
            k_w: w(42),
            rope: RopeTables::new(c.d, 1e6, 2048, device).unwrap(),
        }
    }

    fn raw<'a>(&'a self, tok: &'a Token, positions: &'a RowPositions) -> RawQkv<'a> {
        RawQkv {
            q: &tok.q,
            k: &tok.k,
            v: &tok.v,
            q_norm: Some(&self.q_w),
            k_norm: Some(&self.k_w),
            eps: EPS,
            rope: &self.rope,
            positions,
        }
    }
}

/// An arena that holds `cached` tokens of random keys and values (the same for the same `seed`),
/// written by the plain append, with room for `extra` more positions.
fn filled(c: Dims, cached: usize, extra: usize, seed: u64, device: &Device) -> KvArena {
    let mut arena = KvArena::new(shape_of(c), cached + extra, device).unwrap();
    if cached > 0 {
        let step = arena.begin(cached).unwrap();
        for l in 0..LAYERS {
            let n = c.hkv * cached * c.d;
            let k = t(
                &noise(n, seed + 10 * l as u64, 1.5),
                &[1, c.hkv, cached, c.d],
                c,
                device,
            );
            let v = t(
                &noise(n, seed + 10 * l as u64 + 1, 1.5),
                &[1, c.hkv, cached, c.d],
                c,
                device,
            );
            step.append_rows(l, &k, &v).unwrap();
        }
        arena.commit(step).unwrap();
    }
    arena
}

/// The three ways to run one decode step of every layer: the one-dispatch attention, the two
/// dispatches of `attend_raw` (norm + rotation + append, then the attention) and the composed code
/// of the closure form (the reference of both).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Way {
    Decode,
    TwoDispatches,
    Composed,
}

/// One decode step of every layer on `arena` with the token of the layer from `token`; returns
/// the attention output of every layer and how many times the one-dispatch kernel ran.
fn step(
    arena: &mut KvArena,
    way: Way,
    c: Dims,
    model: &Model,
    token: &dyn Fn(usize) -> Token,
    device: &Device,
) -> (Vec<Tensor>, usize) {
    let positions = model.rope.offset(arena.offset(), 1).unwrap();
    let before = fused_attention::decode_calls();
    let s = arena.begin(1).unwrap();
    let mut outs = Vec::new();
    for l in 0..LAYERS {
        let tok = token(l);
        let raw = model.raw(&tok, &positions);
        let layer = s.layer(l, scale_of(c));
        let out = match way {
            Way::Decode => layer.attend_decode(&raw).unwrap(),
            Way::TwoDispatches => layer.attend_raw(&raw).unwrap(),
            Way::Composed => {
                let heads = |x: &Tensor, w: &Tensor| {
                    let x = x.transpose(1, 2).unwrap().contiguous().unwrap();
                    rope_rows(
                        &rms_norm_heads(&x, w, EPS).unwrap(),
                        &positions,
                        &model.rope,
                    )
                    .unwrap()
                };
                let (q, k) = (heads(&tok.q, &model.q_w), heads(&tok.k, &model.k_w));
                let v = tok.v.transpose(1, 2).unwrap();
                Some(layer.attend(&q, &k, &v).unwrap())
            }
        };
        outs.push(out.unwrap_or_else(|| panic!("{way:?} does not take the step on {device:?}")));
    }
    arena.commit(s).unwrap();
    (outs, fused_attention::decode_calls() - before)
}

/// The cached keys and values of every layer of `arena` on the host.
fn cache_of(arena: &KvArena) -> Vec<Vec<f32>> {
    (0..LAYERS)
        .flat_map(|l| {
            let (k, v) = arena.views(l).unwrap();
            [to_f32(&k).unwrap(), to_f32(&v).unwrap()]
        })
        .collect()
}

/// `max |a - b|` and the rms of the difference of two lists of tensors.
fn worst(a: &[Tensor], b: &[Tensor]) -> (f32, f32) {
    a.iter()
        .zip(b)
        .map(|(x, y)| diff(&to_f32(x).unwrap(), &to_f32(y).unwrap()))
        .fold((0.0, 0.0), |(m, r), (dm, dr)| (m.max(dm), r.max(dr)))
}

/// Tolerances of an attention output of values of magnitude 2 in `dtype`: the kernels agree to the
/// rounding of the type.
fn tolerance(dtype: DType) -> (f32, f32) {
    if dtype == DType::F16 {
        (0.012, 0.004)
    } else {
        (2e-4, 5e-5)
    }
}

#[test]
fn the_decode_row_equals_the_two_dispatch_path_and_the_composed_code() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in metal_devices() {
        for c in cases() {
            let model = Model::new(c, &device);
            // the lengths of a decode: the first token, a few, a clip, a long window
            for cached in [0usize, 1, 5, 17, 130, 600] {
                let mut arenas = [Way::Decode, Way::TwoDispatches, Way::Composed]
                    .map(|way| (way, filled(c, cached, 8, 7, &device)));
                let token = |l: usize| Token::new(c, 100 + l as u64, &device);
                let mut results = Vec::new();
                for (way, arena) in &mut arenas {
                    let (outs, calls) = step(arena, *way, c, &model, &token, &device);
                    assert_eq!(
                        calls,
                        if *way == Way::Decode { LAYERS } else { 0 },
                        "{way:?} {c:?} cached {cached}: the kernel ran {calls} times"
                    );
                    results.push((outs, cache_of(arena)));
                }
                let (max, rms) = tolerance(c.dtype);
                for (name, other) in [("two dispatches", 1), ("composed", 2)] {
                    let (m, r) = worst(&results[0].0, &results[other].0);
                    assert!(
                        m < max && r < rms,
                        "{c:?} cached {cached}: output against {name}: max {m} rms {r}"
                    );
                    // the new key and value, and every cached position, are written alike
                    for (i, (a, b)) in results[0].1.iter().zip(&results[other].1).enumerate() {
                        let (m, _) = diff(a, b);
                        assert!(
                            m <= if c.dtype == DType::F16 { 8e-3 } else { 1e-4 },
                            "{c:?} cached {cached}: cache tensor {i} against {name}: {m}"
                        );
                    }
                }
                // The one-dispatch kernel writes the bytes of the two-dispatch append in `f16` (the
                // rounding hides the last bit of the `f32` arithmetic of the norm and the
                // rotation); in `f32` the two agree to the last bits.
                if c.dtype == DType::F16 {
                    assert!(
                        results[0].1 == results[1].1,
                        "{c:?} cached {cached}: the cache after the step is not the same bytes"
                    );
                } else {
                    for (a, b) in results[0].1.iter().zip(&results[1].1) {
                        let (m, _) = diff(a, b);
                        assert!(m < 1e-5, "{c:?} cached {cached}: f32 cache differs by {m}");
                    }
                }
            }
        }
    }
}

#[test]
fn the_decode_row_writes_the_slot_that_the_host_gives_it_and_nothing_else() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in metal_devices() {
        for c in cases() {
            let model = Model::new(c, &device);
            let cached = 23;
            let mut arena = filled(c, cached, 40, 9, &device);
            // look at the whole storage, not only at the committed positions: before and after
            let whole = |a: &KvArena| -> Vec<Vec<f32>> {
                (0..LAYERS)
                    .flat_map(|l| {
                        [
                            to_f32(&a.storage.keys[l]).unwrap(),
                            to_f32(&a.storage.values[l]).unwrap(),
                        ]
                    })
                    .collect()
            };
            let storage_before = whole(&arena);
            let token = |l: usize| Token::new(c, 300 + l as u64, &device);
            let (_, calls) = step(&mut arena, Way::Decode, c, &model, &token, &device);
            assert_eq!(calls, LAYERS);
            assert_eq!(arena.offset(), cached + 1);
            let storage_after = whole(&arena);
            let cap = arena.capacity();
            for (i, (b, a)) in storage_before.iter().zip(&storage_after).enumerate() {
                // [1, n_kv, cap, d]: row `p` of head `h` is at ((h * cap) + p) * d
                for h in 0..c.hkv {
                    for p in 0..cap {
                        let at = ((h * cap) + p) * c.d;
                        let (was, is) = (&b[at..at + c.d], &a[at..at + c.d]);
                        if p == cached {
                            assert_ne!(was, is, "tensor {i} head {h}: the slot was not written");
                            assert!(is.iter().all(|x| x.is_finite()));
                        } else {
                            assert_eq!(was, is, "tensor {i} head {h} position {p} was touched");
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn unwritten_positions_are_never_read() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    // Every position that no step has written holds a NaN: a kernel that read the slot before it
    // wrote it, or one position beyond it, would show it in its output.
    for device in metal_devices() {
        for c in cases() {
            let model = Model::new(c, &device);
            for cached in [0usize, 3, 64, 215] {
                let token = |l: usize| Token::new(c, 500 + l as u64, &device);
                let mut clean = filled(c, cached, 40, 11, &device);
                let (want, _) = step(&mut clean, Way::Decode, c, &model, &token, &device);
                let mut poisoned = filled(c, cached, 40, 11, &device);
                poisoned.poison_unwritten(f32::NAN).unwrap();
                let (got, calls) = step(&mut poisoned, Way::Decode, c, &model, &token, &device);
                assert_eq!(calls, LAYERS);
                for (l, (g, w)) in got.iter().zip(&want).enumerate() {
                    let (g, w) = (to_f32(g).unwrap(), to_f32(w).unwrap());
                    assert!(
                        g.iter().all(|x| x.is_finite()),
                        "{c:?} cached {cached} layer {l}: a NaN of the unwritten positions was \
                         read"
                    );
                    assert!(g == w, "{c:?} cached {cached} layer {l}: poisoned != clean");
                }
                assert!(
                    cache_of(&poisoned) == cache_of(&clean),
                    "{c:?} cached {cached}: the caches differ"
                );
            }
        }
    }
}

#[test]
fn the_extra_step_of_a_pipelined_loop_is_read_by_nothing() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    // The loops of the voice and the rewrite decoder commit the step after the last one that the
    // host keeps (it ends the sequence one token late): the step writes one slot beyond the
    // host's length, the host rolls its length back, and the next decode starts from a shorter
    // cache. Whatever sits in that slot must change nothing, with every unwritten position
    // poisoned.
    for device in metal_devices() {
        for c in cases() {
            let model = Model::new(c, &device);
            let cached = 37;
            for extra_steps in [1usize, 2] {
                let token_a = |l: usize| Token::new(c, 700 + l as u64, &device);
                let token_extra = |l: usize| Token::new(c, 800 + l as u64, &device);
                let token_b = |l: usize| Token::new(c, 900 + l as u64, &device);

                // the host that keeps `a` only, and then decodes `b` at the slot after it
                let mut plain = filled(c, cached, 60, 13, &device);
                plain.poison_unwritten(f32::NAN).unwrap();
                step(&mut plain, Way::Decode, c, &model, &token_a, &device);
                let (want, _) = step(&mut plain, Way::Decode, c, &model, &token_b, &device);

                // the pipelined loop: the extra steps run on the device, the host rewinds
                let mut piped = filled(c, cached, 60, 13, &device);
                piped.poison_unwritten(f32::NAN).unwrap();
                step(&mut piped, Way::Decode, c, &model, &token_a, &device);
                for _ in 0..extra_steps {
                    step(&mut piped, Way::Decode, c, &model, &token_extra, &device);
                }
                piped.truncate(cached + 1).unwrap();
                let (got, calls) = step(&mut piped, Way::Decode, c, &model, &token_b, &device);
                assert_eq!(calls, LAYERS);

                for (l, (g, w)) in got.iter().zip(&want).enumerate() {
                    let (g, w) = (to_f32(g).unwrap(), to_f32(w).unwrap());
                    assert!(g.iter().all(|x| x.is_finite()), "layer {l}");
                    assert!(
                        g == w,
                        "{c:?} {extra_steps} extra steps, layer {l}: output differs"
                    );
                }
                // the rewound loop holds exactly what the plain one holds
                assert!(
                    cache_of(&piped) == cache_of(&plain),
                    "{c:?} {extra_steps} extra steps: the caches differ"
                );
                assert_eq!(piped.offset(), cached + 2);
            }
        }
    }
}

#[test]
fn a_decode_row_that_ends_the_arena_fits_and_the_next_one_grows_it() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in metal_devices() {
        let c = cases()[0];
        let model = Model::new(c, &device);
        // the arena is exactly full after the step: the slot is the last position of the cache
        let mut arena = filled(c, 9, 1, 15, &device);
        assert_eq!(arena.capacity(), 10);
        let token = |l: usize| Token::new(c, 1100 + l as u64, &device);
        let (outs, calls) = step(&mut arena, Way::Decode, c, &model, &token, &device);
        assert_eq!((calls, arena.offset(), arena.capacity()), (LAYERS, 10, 10));
        // the same step on a copy through the two-dispatch path
        let mut other = filled(c, 9, 1, 15, &device);
        let (want, _) = step(&mut other, Way::TwoDispatches, c, &model, &token, &device);
        let (max, rms) = worst(&outs, &want);
        let (tol_max, tol_rms) = tolerance(c.dtype);
        assert!(max < tol_max && rms < tol_rms, "full arena: {max} {rms}");
        assert!(cache_of(&arena) == cache_of(&other) || c.dtype != DType::F16);
        // one more token: `begin` grows the arena, the plan follows the position, not the capacity
        let (outs, calls) = step(&mut arena, Way::Decode, c, &model, &token, &device);
        assert_eq!((calls, arena.offset()), (LAYERS, 11));
        assert!(arena.capacity() > 10);
        let (want, _) = step(&mut other, Way::TwoDispatches, c, &model, &token, &device);
        let (max, rms) = worst(&outs, &want);
        assert!(max < tol_max && rms < tol_rms, "grown arena: {max} {rms}");
        assert!(cache_of(&arena) == cache_of(&other) || c.dtype != DType::F16);
    }
}

#[test]
fn a_step_of_several_tokens_a_beam_step_and_the_cpu_keep_their_paths() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in devices() {
        let c = cases()[0];
        let model = Model::new(c, &device);
        // a prefill chunk (and the verification pass: several tokens)
        let mut arena = filled(c, 12, 16, 17, &device);
        let positions = model.rope.offset(12, 1).unwrap();
        let tokens = 8;
        let data = |seed, heads| {
            t(
                &noise(tokens * heads * c.d, seed, 2.0),
                &[1, tokens, heads, c.d],
                c,
                &device,
            )
        };
        let (q, k, v) = (data(1, c.hq), data(2, c.hkv), data(3, c.hkv));
        let raw = RawQkv {
            q: &q,
            k: &k,
            v: &v,
            q_norm: Some(&model.q_w),
            k_norm: Some(&model.k_w),
            eps: EPS,
            rope: &model.rope,
            positions: &positions,
        };
        let before = fused_attention::decode_calls();
        let s = arena.begin(tokens).unwrap();
        assert!(
            s.layer(0, scale_of(c))
                .attend_decode(&raw)
                .unwrap()
                .is_none()
        );
        drop(s);
        // a beam step: the layer handle of a ragged step never offers the decode path
        let root = filled(c, 12, 16, 17, &device).to_beam_kv();
        let beam = RaggedStep::beams(&[&root]).unwrap();
        let tok = Token::new(c, 5, &device);
        let beam_positions = model.rope.positions(beam.positions()).unwrap();
        assert!(
            beam.layer(0, scale_of(c))
                .attend_decode(&model.raw(&tok, &beam_positions))
                .unwrap()
                .is_none()
        );
        // on the CPU nothing fuses at all
        if !device.is_metal() {
            let mut cpu = filled(c, 12, 4, 19, &device);
            let s = cpu.begin(1).unwrap();
            let tok = Token::new(c, 6, &device);
            let one = model.rope.offset(12, 1).unwrap();
            let layer = s.layer(0, scale_of(c));
            assert!(!layer.fuses());
            assert!(
                layer
                    .attend_decode(&model.raw(&tok, &one))
                    .unwrap()
                    .is_none()
            );
        }
        assert_eq!(fused_attention::decode_calls(), before);
    }
}

#[test]
fn the_decode_row_is_one_dispatch_and_the_plan_is_one_upload_per_step() {
    // the default follows the GPU: these tests are about the kernel
    let _on = scoped_decode_switch(DecodeSwitch::On);
    let Some(device) = private_gpu() else {
        return;
    };
    let c = cases()[0];
    let model = Model::new(c, &device);
    let mut arena = filled(c, 215, 16, 21, &device);
    let positions = model.rope.offset(215, 1).unwrap();
    let toks: Vec<Token> = (0..LAYERS)
        .map(|l| Token::new(c, 40 + l as u64, &device))
        .collect();
    let s = arena.begin(1).unwrap();
    // the first call may create the pipeline, a later one is a dispatch like any other
    for round in 0..2 {
        let mut counts = Vec::new();
        for (l, tok) in toks.iter().enumerate() {
            let layer = s.layer(l, scale_of(c));
            let raw = model.raw(tok, &positions);
            let e0 = encoders(&device);
            assert!(layer.attend_decode(&raw).unwrap().is_some());
            let e1 = encoders(&device);
            assert!(layer.attend_raw(&raw).unwrap().is_some());
            let e2 = encoders(&device);
            counts.push((e1 - e0, e2 - e1));
        }
        assert!(
            counts.iter().all(|&c| c == (1, 2)),
            "round {round}: dispatches of (attend_decode, attend_raw) per layer: {counts:?}"
        );
    }
    // every layer of the step shares one plan
    assert!(s.decode_keys.get().is_some());
    drop(s);
}

#[test]
fn a_cache_of_1024_keys_keeps_the_composed_attention_and_one_of_1023_does_not() {
    // the one-dispatch kernel is for the caches below the 2-pass threshold of the composed
    // attention (`DecodeExclusion::LongCache`): the token of the step is the last key
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in metal_devices() {
        for c in [cases()[0], cases()[2]] {
            let model = Model::new(c, &device);
            let positions = |at: usize| model.rope.offset(at, 1).unwrap();
            for (cached, takes) in [
                (1021usize, true),
                (1022, true),
                (1023, false),
                (1030, false),
            ] {
                let mut arena = filled(c, cached, 8, 5, &device);
                let tok = Token::new(c, 900, &device);
                let pos = positions(cached);
                let raw = model.raw(&tok, &pos);
                let before = fused_attention::decode_calls();
                let s = arena.begin(1).unwrap();
                let got = s.layer(0, scale_of(c)).attend_decode(&raw).unwrap();
                assert_eq!(
                    got.is_some(),
                    takes,
                    "{c:?}: {cached} cached tokens, {} keys",
                    cached + 1
                );
                assert_eq!(
                    fused_attention::decode_calls() - before,
                    usize::from(takes),
                    "{c:?} {cached}"
                );
                // the step that does not take it is the two-dispatch path, which does
                let two = s.layer(0, scale_of(c)).attend_raw(&raw).unwrap();
                assert!(two.is_some());
                if let Some(a) = got {
                    let (max, rms) = worst(&[a], &[two.unwrap()]);
                    let (tol_max, tol_rms) = tolerance(c.dtype);
                    assert!(
                        max < tol_max && rms < tol_rms,
                        "{c:?} {cached}: {max} {rms}"
                    );
                }
            }
        }
    }
}

#[test]
fn the_last_position_of_the_rotary_tables_decodes_and_the_next_one_cannot_be_asked_for() {
    // the kernel writes NaN for a position that its tables do not cover: the positions of a step
    // cannot be built beyond them (and `check_positions` stops a hand-made one before a dispatch)
    let _on = scoped_decode_switch(DecodeSwitch::On);
    for device in metal_devices() {
        let c = cases()[0];
        let model = Model {
            q_w: Model::new(c, &device).q_w,
            k_w: Model::new(c, &device).k_w,
            rope: RopeTables::new(c.d, 1e6, 64, &device).unwrap(),
        };
        let mut arena = filled(c, 63, 8, 3, &device);
        let tok = Token::new(c, 77, &device);
        // the 64th position (index 63) is the last that the tables cover
        let pos = model.rope.offset(63, 1).unwrap();
        let s = arena.begin(1).unwrap();
        let out = s
            .layer(0, scale_of(c))
            .attend_decode(&model.raw(&tok, &pos))
            .unwrap()
            .expect("the decode path");
        assert!(to_f32(&out).unwrap().iter().all(|x| x.is_finite()));
        arena.commit(s).unwrap();
        let err = model.rope.offset(64, 1).unwrap_err();
        assert!(err.to_string().contains("beyond"), "{err}");
    }
}
