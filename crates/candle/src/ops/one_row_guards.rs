//! The guards of the products of one row (WS-O7B): the decode variants fuse the product of ONE row
//! with the matrix-vector kernel, and they run the composed code, bit for bit, wherever the plain
//! ops run it: `bf16` activations, dense weights, a norm weight of another dtype. (A projection
//! with an active adapter never reaches an op: `block.rs` keeps it out, see its tests. The CPU has
//! no fused kernel at all: every test here runs on it too, where both sides are the composed code.)

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    missing_docs
)]

use super::{
    OneRowOps, gate_up_swiglu, linear_residual, linear_residual_decode,
    rms_norm_gate_up_swiglu_decode, rms_norm_linear, rms_norm_linear_decode,
    testing::{activations, dense, force_one_row_ops, linear},
};
use crate::device::{
    DType, Tensor,
    testing::{devices, noise, tensor, to_f32},
};

const K: usize = 256;
const N: usize = 512;
const INTER: usize = 256;
const EPS: f32 = 1e-6;

fn same(what: &str, got: &Tensor, want: &Tensor, rows: usize) {
    assert_eq!(got.dtype(), want.dtype(), "{what}: rows={rows}: the dtype");
    assert_eq!(
        to_f32(got).unwrap(),
        to_f32(want).unwrap(),
        "{what}: rows={rows}"
    );
}

/// The three decode variants against the composed code they replace, for activations `x`
/// `[1, rows, K]`, a norm weight `weight`, the residual `residual` `[1, rows, K]` and projections
/// of the three shapes.
#[allow(clippy::too_many_arguments)]
fn all_three_equal_the_composed_code(
    x: &Tensor,
    weight: &Tensor,
    residual: &Tensor,
    act: &Tensor,
    (qkv, gate_up, down): (
        &crate::quant::Linear,
        &crate::quant::Linear,
        &crate::quant::Linear,
    ),
    rows: usize,
) {
    same(
        "rms_norm_linear_decode",
        &rms_norm_linear_decode(x, weight, EPS, qkv).unwrap(),
        &rms_norm_linear::composed(x, weight, EPS, qkv).unwrap(),
        rows,
    );
    same(
        "rms_norm_gate_up_swiglu_decode",
        &rms_norm_gate_up_swiglu_decode(x, weight, EPS, gate_up, INTER).unwrap(),
        &gate_up_swiglu::composed(x, weight, EPS, gate_up, INTER).unwrap(),
        rows,
    );
    same(
        "linear_residual_decode",
        &linear_residual_decode(act, down, residual).unwrap(),
        &linear_residual::composed(act, down, residual).unwrap(),
        rows,
    );
}

/// `bf16` activations run the composed code on every device, at one row as at more (the fused
/// kernels round once, the composed `bf16` expression does not: see `super::fusable`).
#[test]
fn bf16_activations_of_one_row_run_the_composed_code() {
    // (the guards are the guards of the products that are fused: every product, whatever the
    // environment says, or a guard that is gone would not show)
    let _one_row = force_one_row_ops(OneRowOps::ALL);
    for device in devices() {
        let weight = tensor(
            &noise(K, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
            &[K],
            DType::BF16,
            &device,
        )
        .unwrap();
        let qkv = linear(N, K, 5, false, &device);
        let gate_up = linear(2 * INTER, K, 6, false, &device);
        let down = linear(K, INTER, 7, false, &device);
        for rows in [1usize, 2, 3] {
            let bf16 = |t: Tensor| t.to_dtype(DType::BF16).unwrap();
            let x = bf16(activations(rows, K, 40 + rows as u64, &device));
            let act = bf16(activations(rows, INTER, 50 + rows as u64, &device));
            let residual = bf16(activations(rows, K, 60 + rows as u64, &device));
            all_three_equal_the_composed_code(
                &x,
                &weight,
                &residual,
                &act,
                (&qkv, &gate_up, &down),
                rows,
            );
        }
    }
}

/// Dense weights (no packed matrix for the kernel to read) and a norm weight whose dtype is not
/// the activations' run the composed code, at one row as at more.
#[test]
fn dense_weights_and_another_norm_dtype_at_one_row_run_the_composed_code() {
    let _one_row = force_one_row_ops(OneRowOps::ALL);
    for device in devices() {
        let weight = tensor(
            &noise(K, 3, 0.4).iter().map(|v| v + 1.0).collect::<Vec<_>>(),
            &[K],
            DType::F16,
            &device,
        )
        .unwrap();
        let weight_f32 = tensor(&noise(K, 4, 0.3), &[K], DType::F32, &device).unwrap();
        let qkv = linear(N, K, 5, false, &device);
        let gate_up = linear(2 * INTER, K, 6, false, &device);
        let down = linear(K, INTER, 7, false, &device);
        let (dense_qkv, dense_gate_up, dense_down) = (
            dense(&qkv, &device),
            dense(&gate_up, &device),
            dense(&down, &device),
        );
        for rows in [1usize, 2, 3] {
            let x = activations(rows, K, 40 + rows as u64, &device);
            let act = activations(rows, INTER, 50 + rows as u64, &device);
            let residual = activations(rows, K, 60 + rows as u64, &device);
            // dense projections
            all_three_equal_the_composed_code(
                &x,
                &weight,
                &residual,
                &act,
                (&dense_qkv, &dense_gate_up, &dense_down),
                rows,
            );
            // a norm weight of another dtype (the residual add has no norm weight)
            same(
                "rms_norm_linear_decode, f32 norm weight",
                &rms_norm_linear_decode(&x, &weight_f32, EPS, &qkv).unwrap(),
                &rms_norm_linear::composed(&x, &weight_f32, EPS, &qkv).unwrap(),
                rows,
            );
            same(
                "rms_norm_gate_up_swiglu_decode, f32 norm weight",
                &rms_norm_gate_up_swiglu_decode(&x, &weight_f32, EPS, &gate_up, INTER).unwrap(),
                &gate_up_swiglu::composed(&x, &weight_f32, EPS, &gate_up, INTER).unwrap(),
                rows,
            );
        }
    }
}
