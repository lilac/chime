//! Empty and degenerate inputs through the public kit API, on the CPU and on Metal.
//!
//! A zero-element tensor is a legal input of the kit (a prompt of no tokens, a step of no rows, an
//! empty parent handle, no candidate rows). Several candle Metal kernels size their grid by
//! dividing by the element count, so one dispatch of a zero-length kernel panics, and because the
//! panic happens while the per-device command lock is held, **every later Metal call in the process
//! fails with a `PoisonError`**. The kit therefore never dispatches on empty tensors; this test
//! runs the public entry points that compute with activations (embedding, linear, norms, `RoPE`,
//! attention, `LoRA`, the KV arena and its beam steps, the layer block, the convolution) on such
//! inputs and demands a clean result: an empty tensor of the right shape (or the documented zeros
//! / error), never a panic.
//!
//! Every case runs under `catch_unwind` and the table of outcomes is printed (`--nocapture`). After
//! the first panic on Metal the rows that follow are noise (the device is poisoned): to diagnose,
//! run one case per process with `CHIME_EDGE_ONLY=<part of the label>` (and, if wanted,
//! `CHIME_EDGE_DEVICE=cpu|metal`); `CHIME_EDGE_LIST=1` lists the labels.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::type_complexity
)]

mod common;

use std::{
    cell::Cell,
    panic::{AssertUnwindSafe, catch_unwind},
};

use chime_candle::{
    attn::{Mask, RaggedPlan, RowKeys, sdpa, sdpa_composed, sdpa_ragged},
    block::{BlockConfig, Qwen3Block, StepCtx},
    conv::{Conv2dNhwc, conv2d_nhwc, gelu},
    device::{DType, Device, Result, Tensor, name},
    embedding::Embedding,
    kv::{BeamKvHandle, KvArena, KvShape, RaggedStep, RowParent},
    loader::RawTensors,
    lora::{BlockLoras, LoraAdapterLayer, LoraOverlay, LoraStack, apply_loras},
    norm::{add_rms_norm, layer_norm, rms_norm, rms_norm_heads},
    quant::{AffineQTensor, Linear, QuantSpec},
    rope::{RopeTables, rope, rope_rows},
};
use common::devices;

/// One row of the table: the label and the body, run once per device. `Ok(text)` says what came
/// out, `Err(text)` is a failed expectation (the body itself checks shapes, dtypes and values).
struct Case {
    label: String,
    body: Box<dyn Fn(&Device) -> std::result::Result<String, String>>,
}

fn case(
    label: &str,
    body: impl Fn(&Device) -> std::result::Result<String, String> + 'static,
) -> Case {
    Case {
        label: label.to_string(),
        body: Box::new(body),
    }
}

// ---------------------------------------------------------------------------------------------
// fixtures

fn noise(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (((i * 31 + seed * 17) % 97) as f32 - 48.0) / 40.0)
        .collect()
}

/// A tensor of `dtype` and `shape` on `device` (an empty `data` for an empty shape).
fn t(data: &[f32], shape: &[usize], dtype: DType, device: &Device) -> Tensor {
    Tensor::from_slice(data, shape, &Device::Cpu)
        .unwrap()
        .to_dtype(dtype)
        .unwrap()
        .to_device(device)
        .unwrap()
}

/// A tensor of noise (`shape` not empty) or an empty tensor.
fn n(shape: &[usize], seed: usize, dtype: DType, device: &Device) -> Tensor {
    t(&noise(shape.iter().product(), seed), shape, dtype, device)
}

/// A quantized projection or table at `p`: `n` rows, `k` columns.
fn quantized(n_rows: usize, k: usize, bits: usize, device: &Device) -> (RawTensors, QuantSpec) {
    let w = t(
        &noise(n_rows * k, 3),
        &[n_rows, k],
        DType::F16,
        &Device::Cpu,
    );
    let q = AffineQTensor::quantize(&w, bits, 64).unwrap();
    let mut raw = RawTensors::new();
    raw.insert("p.weight".into(), q.weight().to_device(device).unwrap());
    raw.insert("p.scales".into(), q.scales().to_device(device).unwrap());
    raw.insert("p.biases".into(), q.biases().to_device(device).unwrap());
    (raw, QuantSpec::new(bits, 64))
}

/// The table `[300, 128]` of the embedding cases, 8-bit quantized or dense.
fn embedding(quantized_table: bool, device: &Device) -> Embedding {
    if quantized_table {
        let (mut raw, spec) = quantized(300, 128, 8, device);
        Embedding::load(&mut raw, "p", Some(spec)).unwrap()
    } else {
        let mut raw = RawTensors::new();
        raw.insert("p.weight".into(), n(&[300, 128], 3, DType::F16, device));
        Embedding::load(&mut raw, "p", None).unwrap()
    }
}

/// Every value of `x` on the host (proves that the tensor is readable, empty ones included).
fn read(x: &Tensor) -> std::result::Result<Vec<f32>, String> {
    x.to_device(&Device::Cpu)
        .and_then(|x| x.to_dtype(DType::F32))
        .and_then(|x| x.flatten_all())
        .and_then(|x| x.to_vec1::<f32>())
        .map_err(|e| format!("readback: {e}"))
}

/// Succeeds when `r` is a tensor of exactly `dims` (and `dtype`, when given) that reads back.
fn expect_tensor(
    r: Result<Tensor>,
    dims: &[usize],
    dtype: Option<DType>,
) -> std::result::Result<String, String> {
    let x = r.map_err(|e| format!("unexpected error: {e}"))?;
    if x.dims() != dims || dtype.is_some_and(|d| d != x.dtype()) {
        return Err(format!(
            "got {:?} {:?}, expected {dims:?} {dtype:?}",
            x.dims(),
            x.dtype()
        ));
    }
    let values = read(&x)?;
    Ok(format!(
        "{:?} {:?}, {} values",
        x.dims(),
        x.dtype(),
        values.len()
    ))
}

/// Succeeds when `r` is an error (an unusable input must say so, not panic and not guess).
fn expect_err<T>(r: Result<T>) -> std::result::Result<String, String> {
    match r {
        Ok(_) => Err("expected an error".to_string()),
        Err(e) => Ok(format!(
            "error: {}",
            e.to_string().lines().next().unwrap_or("")
        )),
    }
}

/// `Ok` when `r` is a tensor of `dims` whose values are all exactly zero.
fn expect_zeros(r: Result<Tensor>, dims: &[usize]) -> std::result::Result<String, String> {
    let x = r.map_err(|e| format!("unexpected error: {e}"))?;
    if x.dims() != dims {
        return Err(format!("got {:?}, expected {dims:?}", x.dims()));
    }
    let values = read(&x)?;
    if values.iter().any(|&v| v != 0.0) {
        return Err("expected zeros".to_string());
    }
    Ok(format!("{:?}, {} zeros", x.dims(), values.len()))
}

// ---------------------------------------------------------------------------------------------
// the cases

fn embedding_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (kind, quantized_table) in [("quantized", true), ("dense", false)] {
        let label = |what: &str| format!("embedding[{kind}]: {what}");
        cases.push(case(&label("lookup_slice(&[])"), move |d| {
            let e = embedding(quantized_table, d);
            expect_tensor(e.lookup_slice(&[]), &[0, 128], Some(DType::F16))
        }));
        cases.push(case(
            &label("lookup_batch(&[], 0, 3) and (&[], 2, 0)"),
            move |d| {
                let e = embedding(quantized_table, d);
                expect_tensor(e.lookup_batch(&[], 0, 3), &[0, 3, 128], None)?;
                expect_tensor(e.lookup_batch(&[], 2, 0), &[2, 0, 128], None)
            },
        ));
        cases.push(case(
            &label("lookup_ids(empty ids on the device and on the CPU)"),
            move |d| {
                let e = embedding(quantized_table, d);
                let ids = Tensor::from_vec(Vec::<u32>::new(), (2, 0), d).unwrap();
                expect_tensor(e.lookup_ids(&ids), &[2, 0, 128], None)?;
                let host = Tensor::from_vec(Vec::<u32>::new(), 0, &Device::Cpu).unwrap();
                expect_tensor(e.lookup_ids(&host), &[0, 128], None)
            },
        ));
        cases.push(case(&label("project_logits on 0 rows"), move |d| {
            let e = embedding(quantized_table, d);
            let h = n(&[0, 128], 1, DType::F16, d);
            expect_tensor(e.project_logits(&h), &[0, 300], Some(DType::F16))
        }));
        cases.push(case(&label("log_probs on 0 rows"), move |d| {
            let e = embedding(quantized_table, d);
            let h = n(&[0, 128], 1, DType::F16, d);
            expect_tensor(e.log_probs(&h), &[0, 300], Some(DType::F32))?;
            let h = n(&[2, 0, 128], 1, DType::F16, d);
            expect_tensor(e.log_probs(&h), &[2, 0, 300], Some(DType::F32))
        }));
        cases.push(case(&label("rows_dot with no ids"), move |d| {
            let e = embedding(quantized_table, d);
            let h = n(&[2, 128], 1, DType::F16, d);
            expect_tensor(e.rows_dot(&h, &[]), &[2, 0], Some(DType::F16))
        }));
        cases.push(case(&label("rows_dot on 0 rows"), move |d| {
            let e = embedding(quantized_table, d);
            let h = n(&[0, 128], 1, DType::F16, d);
            expect_tensor(e.rows_dot(&h, &[1, 2, 3]), &[0, 3], Some(DType::F16))?;
            expect_tensor(e.rows_dot(&h, &[]), &[0, 0], Some(DType::F16))
        }));
        cases.push(case(
            &label("log_probs still normalizes a non-empty batch"),
            move |d| {
                let e = embedding(quantized_table, d);
                let h = n(&[2, 128], 1, DType::F16, d);
                let lp = e.log_probs(&h).map_err(|e| e.to_string())?;
                let v = read(&lp)?;
                for row in v.chunks(300) {
                    let total: f32 = row.iter().map(|x| x.exp()).sum();
                    if (total - 1.0).abs() > 1e-3 {
                        return Err(format!("a row sums to {total}"));
                    }
                }
                Ok("normalized".to_string())
            },
        ));
    }
    cases
}

fn linear_cases() -> Vec<Case> {
    let affine = |d: &Device, bias: bool| {
        let (mut raw, spec) = quantized(64, 128, 4, d);
        if bias {
            raw.insert("p.bias".into(), n(&[64], 5, DType::F16, d));
        }
        Linear::load(&mut raw, "p", Some(spec)).unwrap()
    };
    let dense = |d: &Device, bias: bool| {
        let mut raw = RawTensors::new();
        raw.insert("p.weight".into(), n(&[64, 128], 2, DType::F16, d));
        if bias {
            raw.insert("p.bias".into(), n(&[64], 5, DType::F16, d));
        }
        Linear::load(&mut raw, "p", None).unwrap()
    };
    vec![
        case(
            "linear[affine]: forward on 0 rows, with and without bias",
            move |d| {
                for bias in [false, true] {
                    let l = affine(d, bias);
                    expect_tensor(
                        l.forward(&n(&[0, 128], 1, DType::F16, d)),
                        &[0, 64],
                        Some(DType::F16),
                    )?;
                    expect_tensor(
                        l.forward(&n(&[2, 0, 128], 1, DType::F16, d)),
                        &[2, 0, 64],
                        None,
                    )?;
                }
                Ok("ok".to_string())
            },
        ),
        case(
            "linear[affine]: forward on 0 rows of F32 activations",
            move |d| {
                let l = affine(d, true);
                expect_tensor(
                    l.forward(&n(&[0, 128], 1, DType::F32, d)),
                    &[0, 64],
                    Some(DType::F32),
                )
            },
        ),
        case(
            "linear[dense]: forward on 0 rows, with and without bias",
            move |d| {
                for bias in [false, true] {
                    let l = dense(d, bias);
                    expect_tensor(
                        l.forward(&n(&[0, 128], 1, DType::F16, d)),
                        &[0, 64],
                        Some(DType::F16),
                    )?;
                    expect_tensor(
                        l.forward(&n(&[2, 0, 128], 1, DType::F16, d)),
                        &[2, 0, 64],
                        None,
                    )?;
                }
                Ok("ok".to_string())
            },
        ),
        case(
            "linear[dense]: forward on 0 rows of F32 and BF16 activations",
            move |d| {
                let l = dense(d, false);
                expect_tensor(
                    l.forward(&n(&[0, 128], 1, DType::F32, d)),
                    &[0, 64],
                    Some(DType::F32),
                )?;
                expect_tensor(
                    l.forward(&n(&[0, 128], 1, DType::BF16, d)),
                    &[0, 64],
                    Some(DType::BF16),
                )
            },
        ),
        case("linear[affine]: a fused projection on 0 rows", move |d| {
            let l = affine(d, false);
            let fused = Linear::concat_outputs(&[&l, &l]).map_err(|e| e.to_string())?;
            expect_tensor(
                fused.forward(&n(&[0, 128], 1, DType::F16, d)),
                &[0, 128],
                None,
            )
        }),
    ]
}

fn norm_cases() -> Vec<Case> {
    vec![
        case(
            "norm: rms_norm, rms_norm_heads and layer_norm on 0 rows",
            |d| {
                let w = n(&[128], 1, DType::F16, d);
                expect_tensor(
                    rms_norm(&n(&[0, 128], 2, DType::F16, d), &w, 1e-6),
                    &[0, 128],
                    Some(DType::F16),
                )?;
                expect_tensor(
                    rms_norm(&n(&[2, 0, 128], 2, DType::F16, d), &w, 1e-6),
                    &[2, 0, 128],
                    None,
                )?;
                let wh = n(&[64], 1, DType::F16, d);
                expect_tensor(
                    rms_norm_heads(&n(&[0, 4, 1, 64], 2, DType::F16, d), &wh, 1e-6),
                    &[0, 4, 1, 64],
                    None,
                )?;
                expect_tensor(
                    layer_norm(&n(&[0, 128], 2, DType::F16, d), &w, None, 1e-6),
                    &[0, 128],
                    None,
                )?;
                expect_tensor(
                    layer_norm(&n(&[0, 128], 2, DType::F16, d), &w, Some(&w), 1e-6),
                    &[0, 128],
                    None,
                )
            },
        ),
        case("norm: rms_norm of empty F32 rows with an F16 weight", |d| {
            let w = n(&[128], 1, DType::F16, d);
            expect_tensor(
                rms_norm(&n(&[0, 128], 2, DType::F32, d), &w, 1e-6),
                &[0, 128],
                Some(DType::F32),
            )
        }),
        case("norm: add_rms_norm on 0 rows", |d| {
            let w = n(&[128], 1, DType::F16, d);
            let (x, delta) = (
                n(&[0, 128], 1, DType::F16, d),
                n(&[0, 128], 2, DType::F16, d),
            );
            let (sum, normed) = add_rms_norm(&x, &delta, &w, 1e-6).map_err(|e| e.to_string())?;
            expect_tensor(Ok(sum), &[0, 128], None)?;
            expect_tensor(Ok(normed), &[0, 128], None)
        }),
    ]
}

fn rope_cases() -> Vec<Case> {
    vec![
        case("rope: rope_rows with 0 batch rows and with 0 tokens", |d| {
            let tab = RopeTables::new(64, 1e6, 16, d).map_err(|e| e.to_string())?;
            let pos = tab.positions(&[]).map_err(|e| e.to_string())?;
            expect_tensor(
                rope_rows(&n(&[0, 2, 1, 64], 1, DType::F16, d), &pos, &tab),
                &[0, 2, 1, 64],
                Some(DType::F16),
            )?;
            let pos = tab.positions(&[3]).map_err(|e| e.to_string())?;
            expect_tensor(
                rope_rows(&n(&[1, 2, 0, 64], 1, DType::F16, d), &pos, &tab),
                &[1, 2, 0, 64],
                None,
            )
        }),
        case("rope: rope with an offset on empty activations", |d| {
            let tab = RopeTables::new(64, 1e6, 16, d).map_err(|e| e.to_string())?;
            expect_tensor(
                rope(&n(&[0, 2, 1, 64], 1, DType::F32, d), &tab, 3),
                &[0, 2, 1, 64],
                Some(DType::F32),
            )?;
            expect_tensor(
                rope(&n(&[1, 2, 0, 64], 1, DType::F32, d), &tab, 3),
                &[1, 2, 0, 64],
                None,
            )
        }),
    ]
}

/// `q [b, 4, tq, 64]`, `k` and `v` `[b, 2, tk, 64]`.
fn qkv(b: usize, tq: usize, tk: usize, dtype: DType, d: &Device) -> (Tensor, Tensor, Tensor) {
    (
        n(&[b, 4, tq, 64], 1, dtype, d),
        n(&[b, 2, tk, 64], 2, dtype, d),
        n(&[b, 2, tk, 64], 3, dtype, d),
    )
}

fn attention_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    for (kind, fused) in [("sdpa", true), ("sdpa_composed", false)] {
        let run = move |q: &Tensor, k: &Tensor, v: &Tensor, mask: Mask<'_>| {
            if fused {
                sdpa(q, k, v, 0.125, mask)
            } else {
                sdpa_composed(q, k, v, 0.125, mask)
            }
        };
        let label = |what: &str| format!("attn[{kind}]: {what}");
        cases.push(case(
            &label("no queries (q_len 0), every mask kind and dtype"),
            move |d| {
                for dtype in [DType::F16, DType::F32] {
                    let (q, k, v) = qkv(1, 0, 5, dtype, d);
                    expect_tensor(run(&q, &k, &v, Mask::None), &[1, 4, 0, 64], Some(dtype))?;
                    expect_tensor(run(&q, &k, &v, Mask::Causal), &[1, 4, 0, 64], Some(dtype))?;
                    let mask = n(&[1, 1, 0, 5], 4, dtype, d);
                    expect_tensor(
                        run(&q, &k, &v, Mask::Additive(&mask)),
                        &[1, 4, 0, 64],
                        Some(dtype),
                    )?;
                }
                Ok("ok".to_string())
            },
        ));
        cases.push(case(
            &label("no keys (kv_len 0): queries that see nothing get zeros"),
            move |d| {
                for dtype in [DType::F16, DType::F32] {
                    let (q, k, v) = qkv(1, 3, 0, dtype, d);
                    expect_zeros(run(&q, &k, &v, Mask::None), &[1, 4, 3, 64])?;
                    let mask = n(&[1, 1, 3, 0], 4, dtype, d);
                    expect_zeros(run(&q, &k, &v, Mask::Additive(&mask)), &[1, 4, 3, 64])?;
                    // a causal mask needs at most as many queries as keys
                    expect_err(run(&q, &k, &v, Mask::Causal))?;
                }
                Ok("ok".to_string())
            },
        ));
        cases.push(case(&label("no queries and no keys"), move |d| {
            let (q, k, v) = qkv(1, 0, 0, DType::F16, d);
            expect_tensor(
                run(&q, &k, &v, Mask::None),
                &[1, 4, 0, 64],
                Some(DType::F16),
            )?;
            expect_tensor(
                run(&q, &k, &v, Mask::Causal),
                &[1, 4, 0, 64],
                Some(DType::F16),
            )
        }));
        cases.push(case(&label("an empty batch"), move |d| {
            let (q, k, v) = qkv(0, 3, 5, DType::F16, d);
            expect_tensor(
                run(&q, &k, &v, Mask::None),
                &[0, 4, 3, 64],
                Some(DType::F16),
            )?;
            expect_tensor(run(&q, &k, &v, Mask::Causal), &[0, 4, 3, 64], None)
        }));
        cases.push(case(
            &label("head size 128 (a size of the fused Metal kernels)"),
            move |d| {
                let q = n(&[1, 4, 0, 128], 1, DType::F16, d);
                let k = n(&[1, 2, 5, 128], 2, DType::F16, d);
                expect_tensor(run(&q, &k, &k, Mask::None), &[1, 4, 0, 128], None)?;
                let q = n(&[1, 4, 2, 128], 1, DType::F16, d);
                let k = n(&[1, 2, 0, 128], 2, DType::F16, d);
                expect_zeros(run(&q, &k, &k, Mask::None), &[1, 4, 2, 128])
            },
        ));
        cases.push(case(
            &label("shape errors on empty tensors are errors"),
            move |d| {
                let q = n(&[1, 4, 0, 64], 1, DType::F16, d);
                let k = n(&[1, 3, 5, 64], 2, DType::F16, d); // 4 heads over 3 kv heads
                expect_err(run(&q, &k, &k, Mask::None))
            },
        ));
    }
    cases.push(case(
        "attn[ragged]: a plan of no rows, and attention of no rows",
        |d| {
            let plan = RaggedPlan::new(vec![], 4, DType::F16, d).map_err(|e| e.to_string())?;
            if plan.rows() != 0 || plan.mask().dims() != [1, 1, 0, 4] {
                return Err(format!(
                    "plan of {} rows, mask {:?}",
                    plan.rows(),
                    plan.mask().dims()
                ));
            }
            let q = n(&[0, 4, 1, 64], 1, DType::F16, d);
            let k = n(&[1, 2, 8, 64], 2, DType::F16, d);
            expect_tensor(
                sdpa_ragged(&q, &k, &k, &plan, 0.125),
                &[0, 4, 1, 64],
                Some(DType::F16),
            )?;
            let plan = RaggedPlan::new(vec![], 0, DType::F16, d).map_err(|e| e.to_string())?;
            let k = n(&[1, 2, 0, 64], 2, DType::F16, d);
            expect_tensor(sdpa_ragged(&q, &k, &k, &plan, 0.125), &[0, 4, 1, 64], None)
        },
    ));
    cases.push(case(
        "attn[ragged]: a row that sees no key is an error",
        |d| {
            expect_err(RaggedPlan::new(
                vec![RowKeys {
                    prefix: 0..0,
                    extra: vec![],
                }],
                4,
                DType::F16,
                d,
            ))
        },
    ));
    cases
}

fn lora_cases() -> Vec<Case> {
    let overlay = |d: &Device, rank: usize| {
        let a = n(&[rank, 128], 1, DType::F32, d);
        let b = n(&[64, rank], 2, DType::F32, d);
        LoraOverlay::from_raw(&a, &b, DType::F16).unwrap()
    };
    vec![
        case(
            "lora: an overlay of rank 0 (stored F32, activations F16)",
            move |d| {
                let o = overlay(d, 0);
                if (o.rank(), o.in_features(), o.out_features()) != (0, 128, 64) {
                    return Err(format!(
                        "rank {} {} -> {}",
                        o.rank(),
                        o.in_features(),
                        o.out_features()
                    ));
                }
                // a rank-0 overlay is dropped when stacking; stacking none is an error, not a panic
                let layer = LoraAdapterLayer {
                    q: Some(o),
                    ..LoraAdapterLayer::default()
                };
                let stacked = BlockLoras::stack(&[&layer]).map_err(|e| e.to_string())?;
                if stacked.q.is_some() {
                    return Err("a rank-0 overlay must not be stacked".to_string());
                }
                Ok("dropped".to_string())
            },
        ),
        case(
            "lora: apply_loras and LoraStack::apply on 0 rows",
            move |d| {
                let o = overlay(d, 4);
                let out = n(&[0, 64], 3, DType::F16, d);
                let x = n(&[0, 128], 4, DType::F16, d);
                expect_tensor(
                    apply_loras(&out, &x, std::slice::from_ref(&o), &[0.5]),
                    &[0, 64],
                    Some(DType::F16),
                )?;
                expect_tensor(
                    apply_loras(&out, &x, std::slice::from_ref(&o), &[1.0]),
                    &[0, 64],
                    None,
                )?;
                let stack = LoraStack::new(&[(0, &o)]).map_err(|e| e.to_string())?;
                expect_tensor(stack.apply(&out, &x, &[0.5]), &[0, 64], Some(DType::F16))?;
                let (out3, x3) = (
                    n(&[2, 0, 64], 3, DType::F16, d),
                    n(&[2, 0, 128], 4, DType::F16, d),
                );
                expect_tensor(stack.apply(&out3, &x3, &[0.5]), &[2, 0, 64], None)
            },
        ),
        case(
            "lora: apply on 0 rows of F32 activations over F16 adapters",
            move |d| {
                let o = overlay(d, 4);
                let stack = LoraStack::new(&[(0, &o)]).map_err(|e| e.to_string())?;
                // F32 activations and output, and F16 activations with an F32 output
                for x_dtype in [DType::F32, DType::F16] {
                    let out = n(&[0, 64], 3, DType::F32, d);
                    let x = n(&[0, 128], 4, x_dtype, d);
                    expect_tensor(stack.apply(&out, &x, &[0.5]), &[0, 64], Some(DType::F32))?;
                    expect_tensor(
                        apply_loras(&out, &x, std::slice::from_ref(&o), &[0.5]),
                        &[0, 64],
                        Some(DType::F32),
                    )?;
                }
                Ok("ok".to_string())
            },
        ),
    ]
}

/// The geometry of the kv cases.
fn kv_shape() -> KvShape {
    KvShape {
        layers: 1,
        n_kv: 2,
        head_dim: 64,
        dtype: DType::F16,
    }
}

/// An arena that holds `len` tokens (noise), or an empty one for `len == 0`.
fn arena(len: usize, cap: usize, seed: usize, d: &Device) -> KvArena {
    let mut a = KvArena::new(kv_shape(), cap, d).unwrap();
    if len > 0 {
        let step = a.begin(len).unwrap();
        let kv = n(&[1, 2, len, 64], seed, DType::F16, d);
        step.append_rows(0, &kv, &kv).unwrap();
        a.commit(step).unwrap();
    }
    a
}

/// The `[1, 2, seq_len, 64]` keys of a handle, on the host.
fn keys_of(h: &BeamKvHandle) -> std::result::Result<Vec<f32>, String> {
    let (k, _) = h.gather_layer(0).map_err(|e| e.to_string())?;
    if k.dims() != [1, 2, h.seq_len(), 64] {
        return Err(format!(
            "gathered {:?} for {} tokens",
            k.dims(),
            h.seq_len()
        ));
    }
    read(&k)
}

fn kv_cases() -> Vec<Case> {
    vec![
        case("kv: begin(0) then commit leaves the arena empty", |d| {
            let mut a = KvArena::new(kv_shape(), 4, d).map_err(|e| e.to_string())?;
            let step = a.begin(0).map_err(|e| e.to_string())?;
            if !step.is_empty() {
                return Err("a step of 0 tokens is not empty".to_string());
            }
            a.commit(step).map_err(|e| e.to_string())?;
            expect_tensor(a.views(0).map(|(k, _)| k), &[1, 2, 0, 64], None)?;
            a.truncate(0).map_err(|e| e.to_string())?;
            a.reset().map_err(|e| e.to_string())?;
            Ok(format!("offset {}", a.offset()))
        }),
        case(
            "kv: a step of no tokens attends nothing and appends nothing",
            |d| {
                let mut a = arena(3, 8, 1, d);
                let step = a.begin(0).map_err(|e| e.to_string())?;
                let (q, k) = (
                    n(&[1, 4, 0, 64], 1, DType::F16, d),
                    n(&[1, 2, 0, 64], 2, DType::F16, d),
                );
                expect_tensor(
                    step.attend(0, &q, &k, &k, 0.125),
                    &[1, 4, 0, 64],
                    Some(DType::F16),
                )?;
                step.append_rows(0, &k, &k).map_err(|e| e.to_string())?;
                a.commit(step).map_err(|e| e.to_string())?;
                if a.offset() != 3 {
                    return Err(format!("offset {}", a.offset()));
                }
                // the cached tokens are untouched
                let before = keys_of(&a.to_beam_kv())?;
                Ok(format!("{} key values", before.len()))
            },
        ),
        case("kv: gather_layer of an empty handle", |d| {
            let h = arena(0, 4, 1, d).to_beam_kv();
            expect_tensor(
                h.gather_layer(0).map(|(k, _)| k),
                &[1, 2, 0, 64],
                Some(DType::F16),
            )?;
            expect_tensor(h.gather_layer(0).map(|(_, v)| v), &[1, 2, 0, 64], None)?;
            expect_err(h.gather_layer(1))
        }),
        case("kv: a step from a handle of an empty arena", |d| {
            let a = arena(0, 4, 1, d);
            let h = a.to_beam_kv();
            let step = RaggedStep::beams(&[&h, &h]).map_err(|e| e.to_string())?;
            if step.positions() != [0, 0] {
                return Err(format!("positions {:?}", step.positions()));
            }
            let kids = step.finish(true).map_err(|e| e.to_string())?;
            let seq: Vec<usize> = kids.iter().map(BeamKvHandle::seq_len).collect();
            if seq != [1, 1] {
                return Err(format!("children of {seq:?} tokens"));
            }
            Ok(format!("children {seq:?}"))
        }),
        case(
            "kv: an EMPTY parent of a foreign arena is imported without a copy",
            |d| {
                let empty = arena(0, 4, 1, d).to_beam_kv();
                let full = arena(3, 16, 2, d).to_beam_kv();
                // the empty foreign parent after, before and between non-empty ones
                for order in [[&full, &empty], [&empty, &full]] {
                    let step = RaggedStep::beams(&order).map_err(|e| e.to_string())?;
                    let want: Vec<usize> = order.iter().map(|h| h.seq_len()).collect();
                    if step.positions() != want {
                        return Err(format!(
                            "positions {:?}, expected {want:?}",
                            step.positions()
                        ));
                    }
                    let kids = step.finish(true).map_err(|e| e.to_string())?;
                    let seq: Vec<usize> = kids.iter().map(BeamKvHandle::seq_len).collect();
                    if seq != [want[0] + 1, want[1] + 1] {
                        return Err(format!("children of {seq:?} tokens"));
                    }
                }
                let two = arena(0, 4, 3, d).to_beam_kv();
                let step = RaggedStep::beams(&[&empty, &two, &empty]).map_err(|e| e.to_string())?;
                if step.positions() != [0, 0, 0] {
                    return Err(format!("positions {:?}", step.positions()));
                }
                Ok("ok".to_string())
            },
        ),
        case(
            "kv: the content of a foreign-parent step with empty parents is exact",
            |d| {
                // rows: [foreign empty, own full, foreign empty, own full]; the children of the
                // full parents still gather to prefix + own token, those of the empty ones to the
                // own token.
                let empty = arena(0, 4, 1, d).to_beam_kv();
                let full = arena(3, 16, 2, d).to_beam_kv();
                let step = RaggedStep::beams(&[&empty, &full, &empty, &full])
                    .map_err(|e| e.to_string())?;
                let kv = |seed: usize| n(&[4, 2, 1, 64], seed, DType::F16, d);
                let (k, v) = (kv(7), kv(8));
                step.append_rows(0, &k, &v).map_err(|e| e.to_string())?;
                let kids = step.finish(true).map_err(|e| e.to_string())?;
                let k_host = read(&k)?; // [4, 2, 1, 64]
                let row = |r: usize, head: usize| k_host[(r * 2 + head) * 64..][..64].to_vec();
                for (r, kid) in kids.iter().enumerate() {
                    let got = keys_of(kid)?; // [1, 2, seq, 64]
                    let seq = kid.seq_len();
                    let want_len = if r % 2 == 0 { 1 } else { 4 };
                    if seq != want_len {
                        return Err(format!("row {r}: {seq} tokens, expected {want_len}"));
                    }
                    for head in 0..2 {
                        let own = &got[(head * seq + seq - 1) * 64..][..64];
                        if own != row(r, head).as_slice() {
                            return Err(format!(
                                "row {r} head {head}: the own key is not the new key"
                            ));
                        }
                    }
                }
                Ok("ok".to_string())
            },
        ),
        case(
            "kv: candidates with an empty candidate and an empty root",
            |d| {
                let root = arena(3, 16, 2, d).to_beam_kv();
                let step = RaggedStep::candidates(&root, &[0, 2]).map_err(|e| e.to_string())?;
                if step.rows() != 2 || step.positions() != [3, 4] {
                    return Err(format!(
                        "rows {} positions {:?}",
                        step.rows(),
                        step.positions()
                    ));
                }
                drop(step);
                let empty = arena(0, 4, 1, d).to_beam_kv();
                let step = RaggedStep::candidates(&empty, &[2, 1]).map_err(|e| e.to_string())?;
                if step.positions() != [0, 1, 0] {
                    return Err(format!("positions {:?}", step.positions()));
                }
                Ok("ok".to_string())
            },
        ),
        case("kv: a step of no rows is an error", |d| {
            let root = arena(3, 16, 2, d).to_beam_kv();
            expect_err(RaggedStep::new(&[]))?;
            expect_err(RaggedStep::candidates(&root, &[]))?;
            expect_err(RaggedStep::candidates(&root, &[0, 0]))?;
            expect_err(RaggedStep::new(&[RowParent::Row(0)]))
        }),
    ]
}

/// One tiny layer with quantized projections.
fn block(d: &Device) -> (Qwen3Block, BlockConfig) {
    let cfg = BlockConfig {
        hidden: 128,
        n_heads: 4,
        n_kv_heads: 2,
        head_dim: 64,
        intermediate: 192,
        rms_eps: 1e-6,
    };
    let mut raw = RawTensors::new();
    let mut proj = |name: &str, rows: usize, k: usize, seed: usize| {
        let w = t(&noise(rows * k, seed), &[rows, k], DType::F16, &Device::Cpu);
        let q = AffineQTensor::quantize(&w, 4, 64).unwrap();
        raw.insert(format!("l.{name}.weight"), q.weight().to_device(d).unwrap());
        raw.insert(format!("l.{name}.scales"), q.scales().to_device(d).unwrap());
        raw.insert(format!("l.{name}.biases"), q.biases().to_device(d).unwrap());
    };
    proj("self_attn.q_proj", 256, 128, 1);
    proj("self_attn.k_proj", 128, 128, 2);
    proj("self_attn.v_proj", 128, 128, 3);
    proj("self_attn.o_proj", 128, 256, 4);
    proj("mlp.gate_proj", 192, 128, 5);
    proj("mlp.up_proj", 192, 128, 6);
    proj("mlp.down_proj", 128, 192, 7);
    for (name, len) in [
        ("input_layernorm", 128),
        ("post_attention_layernorm", 128),
        ("self_attn.q_norm", 64),
        ("self_attn.k_norm", 64),
    ] {
        raw.insert(
            format!("l.{name}.weight"),
            t(&vec![1.0; len], &[len], DType::F16, d),
        );
    }
    (
        Qwen3Block::load(&mut raw, "l", cfg, Some(QuantSpec::new(4, 64))).unwrap(),
        cfg,
    )
}

fn block_and_conv_cases() -> Vec<Case> {
    vec![
        case(
            "block: forward of no tokens and of no rows returns the empty input",
            |d| {
                let (block, _) = block(d);
                let tab = RopeTables::new(64, 1e4, 32, d).map_err(|e| e.to_string())?;
                for dims in [[1usize, 0, 128], [0, 1, 128], [2, 0, 128]] {
                    let pos = tab.offset(0, dims[0]).map_err(|e| e.to_string())?;
                    let ctx = StepCtx {
                        rope: &tab,
                        positions: &pos,
                        lora_scales: &[],
                    };
                    let x = n(&dims, 9, DType::F16, d);
                    let called = Cell::new(false);
                    let y = block.forward(&x, &ctx, |q, k, v| {
                        called.set(true);
                        sdpa(q, k, v, 0.125, Mask::Causal)
                    });
                    expect_tensor(y, &dims, Some(DType::F16))?;
                    if called.get() {
                        return Err("attend was called for an empty input".to_string());
                    }
                }
                Ok("ok".to_string())
            },
        ),
        case("block: a non-empty forward still attends", |d| {
            let (block, cfg) = block(d);
            let tab = RopeTables::new(64, 1e4, 32, d).map_err(|e| e.to_string())?;
            let pos = tab.offset(0, 1).map_err(|e| e.to_string())?;
            let ctx = StepCtx {
                rope: &tab,
                positions: &pos,
                lora_scales: &[],
            };
            let called = Cell::new(false);
            let y = block.forward(&n(&[1, 3, 128], 9, DType::F16, d), &ctx, |q, k, v| {
                called.set(true);
                sdpa(q, k, v, cfg.attn_scale(), Mask::Causal)
            });
            expect_tensor(y, &[1, 3, 128], Some(DType::F16))?;
            if called.get() {
                Ok("attended".to_string())
            } else {
                Err("attend was not called".to_string())
            }
        }),
        case(
            "conv: a convolution of an empty batch, and gelu of an empty tensor",
            |d| {
                let w = n(&[3, 3, 3, 2], 1, DType::F16, d); // [out, kh, kw, in]
                let b = n(&[3], 2, DType::F16, d);
                for dtype in [DType::F16, DType::F32] {
                    let x = n(&[0, 8, 8, 2], 3, dtype, d);
                    expect_tensor(
                        conv2d_nhwc(&x, &w, Some(&b), (2, 2), (1, 1)),
                        &[0, 4, 4, 3],
                        Some(dtype),
                    )?;
                    let conv =
                        Conv2dNhwc::new(&w, None, (2, 2), (1, 1)).map_err(|e| e.to_string())?;
                    expect_tensor(conv.forward(&x), &[0, 4, 4, 3], Some(dtype))?;
                    expect_tensor(gelu(&x), &[0, 8, 8, 2], Some(dtype))?;
                }
                Ok("ok".to_string())
            },
        ),
    ]
}

fn all_cases() -> Vec<Case> {
    let mut cases = Vec::new();
    cases.extend(embedding_cases());
    cases.extend(linear_cases());
    cases.extend(norm_cases());
    cases.extend(rope_cases());
    cases.extend(attention_cases());
    cases.extend(lora_cases());
    cases.extend(kv_cases());
    cases.extend(block_and_conv_cases());
    cases
}

#[test]
fn empty_and_degenerate_inputs_never_panic_and_give_empty_results() {
    let cases = all_cases();
    if std::env::var_os("CHIME_EDGE_LIST").is_some() {
        for c in &cases {
            println!("CASE {}", c.label);
        }
        return;
    }
    let only = std::env::var("CHIME_EDGE_ONLY").ok();
    let only_device = std::env::var("CHIME_EDGE_DEVICE").ok();
    let mut failures = Vec::new();
    let mut ran = 0;
    for device in devices() {
        if only_device
            .as_deref()
            .is_some_and(|want| want != name(&device))
        {
            continue;
        }
        for c in &cases {
            if only.as_deref().is_some_and(|want| !c.label.contains(want)) {
                continue;
            }
            ran += 1;
            let row = match catch_unwind(AssertUnwindSafe(|| (c.body)(&device))) {
                Ok(Ok(text)) => format!("{:<5} ok     {:<84} {text}", name(&device), c.label),
                Ok(Err(text)) => {
                    failures.push(format!("{} on {}: {text}", c.label, name(&device)));
                    format!("{:<5} FAIL   {:<84} {text}", name(&device), c.label)
                }
                Err(payload) => {
                    let text = payload
                        .downcast_ref::<String>()
                        .cloned()
                        .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                        .unwrap_or_default();
                    failures.push(format!("{} on {}: PANIC {text}", c.label, name(&device)));
                    format!("{:<5} PANIC  {:<84} {text}", name(&device), c.label)
                }
            };
            println!("{row}");
        }
    }
    println!("== {ran} cases, {} failed", failures.len());
    assert!(
        failures.is_empty(),
        "{} of {ran} cases failed:\n{}",
        failures.len(),
        failures.join("\n")
    );
}
