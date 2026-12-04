//! Hostile sizes through the public constructors and entry points of the kit, on the CPU and on
//! Metal.
//!
//! A size or a count that a caller (or a corrupt file) hands to the kit must never make it panic
//! on an arithmetic overflow, loop or allocate without bound, or abort the process in the
//! allocator: it is an `Err`. Every case below passes values like `usize::MAX`, `2^63 + 1`,
//! `u32::MAX + 1` or terabytes, and demands an error, **and** that the object it was called on is
//! unchanged and still computes afterwards. A case that is not guarded would abort this process
//! (the CPU allocator aborts on a request of terabytes), which is a loud failure too.
//!
//! Every case also runs under `catch_unwind`, so that a panic names the call that panicked.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::type_complexity
)]

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use chime_candle::{
    attn::{MAX_MASK_BYTES, RaggedPlan, RowKeys},
    conv::Conv2dNhwc,
    device::{DType, Device, Tensor, name},
    embedding::Embedding,
    kv::{BeamKvHandle, KvArena, KvShape, MAX_STEP_ROWS, RaggedStep, RowParent},
    loader::RawTensors,
    quant::{AffineQTensor, Linear, QuantSpec},
    rope::{MAX_HEAD_DIM, MAX_TABLE_BYTES, RopeTables},
};
use common::devices;

/// The sizes that are wrong in every way a `usize` can be.
const HUGE: [usize; 7] = [
    usize::MAX,
    usize::MAX - 1,
    usize::MAX / 2 + 1,
    (1 << 63) + 1,
    u32::MAX as usize + 1,
    1 << 48,
    1 << 40,
];

fn noise(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 40.0)
        .collect()
}

fn tensor(shape: &[usize], dtype: DType, device: &Device) -> Tensor {
    let n: usize = shape.iter().product();
    Tensor::from_slice(&noise(n, 3), shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to_device(device)
        .unwrap()
}

fn shape() -> KvShape {
    KvShape {
        layers: 2,
        n_kv: 2,
        head_dim: 64,
        dtype: DType::F16,
    }
}

/// An arena with `prefill` cached tokens.
fn arena(prefill: usize, device: &Device) -> KvArena {
    let s = shape();
    let mut a = KvArena::new(s, 8, device).unwrap();
    if prefill > 0 {
        let step = a.begin(prefill).unwrap();
        for layer in 0..s.layers {
            let k = tensor(&[1, s.n_kv, prefill, s.head_dim], s.dtype, device);
            step.append_rows(layer, &k, &k).unwrap();
        }
        a.commit(step).unwrap();
    }
    a
}

/// Succeeds when `r` is an error (with a message) and not a panic.
fn is_err<T>(what: &str, r: chime_candle::device::Result<T>) -> Result<(), String> {
    match r {
        Ok(_) => Err(format!("{what}: expected an error")),
        Err(e) if e.to_string().is_empty() => Err(format!("{what}: an error without a message")),
        Err(_) => Ok(()),
    }
}

/// Runs `body` under `catch_unwind`; a panic becomes a failure naming the case.
fn run(label: &str, device: &Device, body: impl FnOnce() -> Result<(), String>) -> Option<String> {
    match catch_unwind(AssertUnwindSafe(body)) {
        Ok(Ok(())) => None,
        Ok(Err(e)) => Some(format!("{label} on {}: {e}", name(device))),
        Err(payload) => {
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default();
            Some(format!("{label} on {}: PANIC {text}", name(device)))
        }
    }
}

fn cases(device: &Device) -> Vec<(&'static str, Box<dyn FnOnce() -> Result<(), String> + '_>)> {
    let d = device;
    let mut v: Vec<(&'static str, Box<dyn FnOnce() -> Result<(), String> + '_>)> = Vec::new();
    macro_rules! case {
        ($label:expr, $body:expr) => {
            v.push(($label, Box::new($body)));
        };
    }

    // ----- the KV arena
    case!("KvArena::new with a hostile capacity", move || {
        for cap in HUGE {
            is_err(&format!("capacity {cap}"), KvArena::new(shape(), cap, d))?;
        }
        // a capacity whose size is terabytes while every factor is small
        is_err("2^30 positions", KvArena::new(shape(), 1 << 30, d))?;
        Ok(())
    });
    case!("KvArena::new with a hostile geometry", move || {
        for h in HUGE {
            for s in [
                KvShape {
                    layers: h,
                    ..shape()
                },
                KvShape { n_kv: h, ..shape() },
                KvShape {
                    head_dim: h,
                    ..shape()
                },
                KvShape {
                    layers: h,
                    n_kv: h,
                    head_dim: h,
                    dtype: DType::F64,
                },
            ] {
                is_err(&format!("{s:?}"), KvArena::new(s, 8, d))?;
                is_err(&format!("{s:?} x 1"), KvArena::new(s, 1, d))?;
            }
        }
        Ok(())
    });
    case!("KvArena::new at the size limit", move || {
        // one position of a geometry that alone exceeds the limit
        let fat = KvShape {
            layers: 1 << 16,
            n_kv: 1 << 12,
            head_dim: 1 << 10,
            dtype: DType::F32,
        };
        is_err("a position of 2^39 bytes", KvArena::new(fat, 1, d))?;
        Ok(())
    });
    case!("KvArena::begin with a hostile token count", move || {
        for prefill in [0, 5] {
            let mut a = arena(prefill, d);
            for n in HUGE {
                is_err(&format!("begin({n}) after {prefill}"), a.begin(n))?;
            }
            // counts whose sum with the cached positions overflows
            is_err("begin(usize::MAX - 3)", a.begin(usize::MAX - 3))?;
            is_err("begin(usize::MAX - 4)", a.begin(usize::MAX - 4))?;
            // beyond the size limit of this geometry (2^30 positions of 1 KiB), allocated by nobody
            is_err("begin(2^30)", a.begin(1 << 30))?;
            // the failed calls changed nothing: the arena still computes
            if a.offset() != prefill {
                return Err(format!("offset {} after errors", a.offset()));
            }
            let step = a.begin(3).map_err(|e| e.to_string())?;
            let k = tensor(&[1, 2, 3, 64], DType::F16, d);
            step.append_rows(0, &k, &k).map_err(|e| e.to_string())?;
            a.commit(step).map_err(|e| e.to_string())?;
            if a.offset() != prefill + 3 {
                return Err("the step after the errors did not commit".into());
            }
        }
        Ok(())
    });
    case!(
        "RaggedStep::candidates with a hostile row count",
        move || {
            let a = arena(4, d);
            let root = a.to_beam_kv();
            for n in HUGE {
                is_err(&format!("steps [{n}]"), RaggedStep::candidates(&root, &[n]))?;
                is_err(
                    &format!("steps [{n}, 1]"),
                    RaggedStep::candidates(&root, &[n, 1]),
                )?;
                is_err(
                    &format!("steps [1, {n}, {n}]"),
                    RaggedStep::candidates(&root, &[1, n, n]),
                )?;
            }
            is_err(
                "one row more than the limit",
                RaggedStep::candidates(&root, &[MAX_STEP_ROWS + 1]),
            )?;
            is_err(
                "the limit split over candidates",
                RaggedStep::candidates(&root, &[MAX_STEP_ROWS, 1]),
            )?;
            // and the root still works for a normal pass
            let step = RaggedStep::candidates(&root, &[2, 1]).map_err(|e| e.to_string())?;
            if step.rows() != 3 {
                return Err("a normal candidate pass changed".into());
            }
            Ok(())
        }
    );
    case!("RaggedStep::new with more rows than the limit", move || {
        let a = arena(4, d);
        let root: BeamKvHandle = a.to_beam_kv();
        let parents = vec![RowParent::Handle(&root); MAX_STEP_ROWS + 1];
        is_err("rows over the limit", RaggedStep::new(&parents))?;
        let step = RaggedStep::new(&parents[..2]).map_err(|e| e.to_string())?;
        if step.rows() != 2 {
            return Err("a normal step changed".into());
        }
        Ok(())
    });

    // ----- the ragged plan
    case!("RaggedPlan::new with a hostile length", move || {
        let row = || RowKeys {
            prefix: 0..4,
            extra: vec![],
        };
        for kv_len in HUGE {
            is_err(
                &format!("kv_len {kv_len}"),
                RaggedPlan::new(vec![row()], kv_len, DType::F16, d),
            )?;
            is_err(
                &format!("2 rows x kv_len {kv_len}"),
                RaggedPlan::new(vec![row(), row()], kv_len, DType::F32, d),
            )?;
        }
        // rows x length above the byte limit while each factor is small
        let side = (MAX_MASK_BYTES / 2).isqrt() + 1;
        is_err(
            "a mask above the limit",
            RaggedPlan::new(vec![row(); side], side, DType::F16, d),
        )?;
        // a row whose range is hostile is an error, not a loop to usize::MAX
        for prefix in [0..usize::MAX, 5..usize::MAX, usize::MAX - 2..usize::MAX] {
            let hostile = RowKeys {
                prefix,
                extra: vec![u32::MAX],
            };
            // `len` saturates instead of overflowing
            if hostile.len() < 3 {
                return Err("RowKeys::len".into());
            }
            is_err(
                "a hostile range",
                RaggedPlan::new(vec![hostile], 16, DType::F16, d),
            )?;
        }
        // a normal plan still builds
        RaggedPlan::new(vec![row()], 8, DType::F16, d).map_err(|e| e.to_string())?;
        Ok(())
    });

    // ----- RoPE tables and positions
    case!("RopeTables::new with hostile sizes", move || {
        for n in HUGE {
            is_err(&format!("{n} positions"), RopeTables::new(128, 1e6, n, d))?;
        }
        for h in [usize::MAX - 1, 1 << 62, (1 << 40) + 2, MAX_HEAD_DIM * 2] {
            is_err(&format!("head dim {h}"), RopeTables::new(h, 1e6, 8, d))?;
            is_err(
                &format!("head dim {h}, 1 position"),
                RopeTables::new(h, 1e6, 1, d),
            )?;
        }
        // positions x dimensions above the byte limit while each factor is allowed
        let wide = MAX_TABLE_BYTES / (4 * MAX_HEAD_DIM) + 1;
        is_err(
            "tables above the byte limit",
            RopeTables::new(MAX_HEAD_DIM, 1e6, wide, d),
        )?;
        for theta in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -1.0, -0.0] {
            is_err(&format!("theta {theta}"), RopeTables::new(128, theta, 8, d))?;
        }
        // normal tables still build
        RopeTables::new(128, 1e6, 64, d).map_err(|e| e.to_string())?;
        Ok(())
    });
    case!(
        "RopeTables::offset and positions with hostile values",
        move || {
            let t = RopeTables::new(128, 1e6, 64, d).map_err(|e| e.to_string())?;
            for rows in HUGE {
                is_err(&format!("{rows} rows"), t.offset(0, rows))?;
            }
            is_err("rows over the limit", t.offset(0, (1 << 20) + 1))?;
            for p in HUGE {
                is_err(&format!("start {p}"), t.positions(&[p]))?;
                is_err(&format!("start {p}"), t.offset(p, 1))?;
            }
            t.offset(63, 3).map_err(|e| e.to_string())?;
            Ok(())
        }
    );

    // ----- embedding
    case!("Embedding::lookup_batch with a hostile shape", move || {
        let mut raw = RawTensors::new();
        raw.insert("p.weight".into(), tensor(&[16, 8], DType::F16, d));
        let e = Embedding::load(&mut raw, "p", None).map_err(|e| e.to_string())?;
        for n in HUGE {
            is_err(&format!("{n} x 2"), e.lookup_batch(&[1, 2, 3, 4], n, 2))?;
            is_err(&format!("2 x {n}"), e.lookup_batch(&[1, 2, 3, 4], 2, n))?;
            is_err(&format!("{n} x {n}"), e.lookup_batch(&[], n, n))?;
        }
        e.lookup_batch(&[1, 2, 3, 4], 2, 2)
            .map_err(|e| e.to_string())?;
        Ok(())
    });

    // ----- a hostile quantization spec on real tensors
    case!("Linear::load with a hostile QuantSpec", move || {
        let w = Tensor::from_slice(&noise(64 * 128, 3), &[64, 128], &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap();
        let q = AffineQTensor::quantize(&w, 4, 64).unwrap();
        let raw = |d: &Device| {
            let mut raw = RawTensors::new();
            raw.insert("p.weight".into(), q.weight().to_device(d).unwrap());
            raw.insert("p.scales".into(), q.scales().to_device(d).unwrap());
            raw.insert("p.biases".into(), q.biases().to_device(d).unwrap());
            raw
        };
        for n in HUGE.into_iter().chain([0, 1, 3, 5, 7, 63, 65, 128]) {
            for spec in [
                QuantSpec::new(n, n),
                QuantSpec::new(4, n),
                QuantSpec::new(n, 64),
                QuantSpec::new(n, 1),
                QuantSpec::new(1, n),
            ] {
                if spec == QuantSpec::new(4, 64) {
                    continue;
                }
                is_err(
                    &format!("{spec:?}"),
                    Linear::load(&mut raw(d), "p", Some(spec)),
                )?;
            }
        }
        let l = Linear::load(&mut raw(d), "p", Some(QuantSpec::new(4, 64)))
            .map_err(|e| e.to_string())?;
        if (l.in_features(), l.out_features()) != (128, 64) {
            return Err("the right spec no longer loads".into());
        }
        Ok(())
    });

    // ----- convolution
    case!(
        "Conv2dNhwc with hostile padding, stride and inputs",
        move || {
            let w = tensor(&[3, 3, 3, 2], DType::F16, d);
            for p in HUGE {
                is_err(
                    &format!("padding {p}"),
                    Conv2dNhwc::new(&w, None, (1, 1), (p, p)),
                )?;
            }
            is_err(
                "padding 4 > kernel 3",
                Conv2dNhwc::new(&w, None, (1, 1), (4, 4)),
            )?;
            // an enormous stride is legal: one output position
            let conv = Conv2dNhwc::new(&w, None, (usize::MAX, usize::MAX), (1, 1))
                .map_err(|e| e.to_string())?;
            let x = tensor(&[1, 8, 8, 2], DType::F16, d);
            let y = conv.forward(&x).map_err(|e| e.to_string())?;
            if y.dims() != [1, 1, 1, 3] {
                return Err(format!("{:?}", y.dims()));
            }
            // an input smaller than the kernel is an error (candle's own arithmetic underflows)
            let valid = Conv2dNhwc::new(&w, None, (1, 1), (0, 0)).map_err(|e| e.to_string())?;
            for dims in [[1, 2, 2, 2], [1, 2, 8, 2], [1, 8, 1, 2], [3, 2, 2, 2]] {
                is_err(
                    &format!("input {dims:?}"),
                    valid.forward(&tensor(&dims, DType::F16, d)),
                )?;
            }
            is_err(
                "a weight without element",
                Conv2dNhwc::new(&tensor(&[3, 0, 3, 2], DType::F16, d), None, (1, 1), (1, 1)),
            )?;
            is_err(
                "a weight without output channel",
                Conv2dNhwc::new(&tensor(&[0, 3, 3, 2], DType::F16, d), None, (1, 1), (1, 1)),
            )?;
            is_err(
                "a stride of zero",
                Conv2dNhwc::new(&w, None, (0, 0), (1, 1)),
            )?;
            Ok(())
        }
    );
    v
}

#[test]
fn hostile_sizes_are_errors_not_panics_aborts_or_state_changes() {
    let mut failures = Vec::new();
    let mut ran = 0;
    for device in devices() {
        for (label, body) in cases(&device) {
            ran += 1;
            let start = std::time::Instant::now();
            let failure = run(label, &device, body);
            println!(
                "{:<5} {:<8} {label} ({:.0?})",
                name(&device),
                if failure.is_some() { "FAIL" } else { "ok" },
                start.elapsed()
            );
            failures.extend(failure);
        }
        // a poisoned device would fail here: the cases above never dispatched anything bad
        let t = Tensor::ones(8, DType::F32, &device).unwrap();
        assert_eq!(t.sum_all().unwrap().to_scalar::<f32>().unwrap(), 8.0);
    }
    println!("{ran} cases, {} failed", failures.len());
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
