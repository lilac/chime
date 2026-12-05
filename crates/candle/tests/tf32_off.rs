//! TF32 is off in every engine of the port: the products of `f32` activations are computed at the
//! precision of `f32`, also on the neural accelerators of the M5, which can multiply `f32` at the
//! precision of TF32 (10 bits of mantissa, 2 to 3 times the speed) when the process asks for it
//! (`CANDLE_METAL_ALLOW_TF32`, `candle_nn::affine::set_allow_tf32`). Whether to ask is a decision
//! about numerics that belongs to the maintainers of the product, so no engine does: the rewrite
//! model and the edit tagger (the engines that compute in `f32`) keep their MLX-comparable
//! accuracy, and this test fails the day something turns it on.
//!
//! It runs the quantized product the engines run (4 bit, group 64, `f32` activations over `bf16`
//! scales: the tagger and the rewrite model) with the row counts of the matrix-vector kernel and of
//! the tile kernel of the accelerators, against an exact product of the dequantized weights in
//! `f64`: the error of `f32` is about 1e-6 of the largest value, the error of TF32 about 1e-3.
//! (With the variable set in the environment the test has nothing to say and prints `SKIP`.)

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]

mod common;

use candle_nn::affine::AffineQTensor;
use chime_candle::device::{DType, Device, Tensor};
use common::{devices, host};

/// The weights of a 4 bit matrix of group 64 as `f64`, decoded exactly (`scale * q + bias` with the
/// scales and biases as they are in the file: not rounded to their own type, which is what
/// `dequantize` does).
fn decode_4bit(q: &AffineQTensor) -> Vec<f32> {
    let (n, k) = q.dims();
    let words: Vec<u32> = q
        .weight()
        .to_device(&Device::Cpu)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<u32>()
        .unwrap();
    let scales = host(q.scales());
    let biases = host(q.biases());
    let groups = k / 64;
    let mut out = vec![0f32; n * k];
    for row in 0..n {
        for col in 0..k {
            let word = words[row * (k / 8) + col / 8];
            let value = f64::from((word >> (4 * (col % 8))) & 0xF);
            let g = row * groups + col / 64;
            // (an f32 holds the product of a bf16 and a value below 16 exactly, and the sum nearly
            // so: the rounding to f32 is 1e-7 of the value, 2 orders below the error of TF32)
            out[row * k + col] = (f64::from(scales[g]) * value + f64::from(biases[g])) as f32;
        }
    }
    out
}

/// `f64` product `x @ w^T` of host data (`x` is `[m, k]`, `w` is `[n, k]`).
fn reference(x: &[f32], w: &[f32], (m, n, k): (usize, usize, usize)) -> Vec<f64> {
    let mut out = vec![0.0; m * n];
    for i in 0..m {
        for j in 0..n {
            out[i * n + j] = (0..k)
                .map(|l| f64::from(x[i * k + l]) * f64::from(w[j * k + l]))
                .sum();
        }
    }
    out
}

#[test]
fn products_of_f32_activations_keep_the_precision_of_f32_unless_asked() {
    if std::env::var_os("CANDLE_METAL_ALLOW_TF32").is_some_and(|v| !v.is_empty() && v != "0") {
        eprintln!("SKIP: CANDLE_METAL_ALLOW_TF32 is set in the environment");
        return;
    }
    let (n, k) = (512usize, 1024usize);
    for device in devices() {
        let w = Tensor::randn(0f32, 1f32, (n, k), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::BF16)
            .unwrap();
        let q = AffineQTensor::quantize(&w, 4, 64).unwrap();
        let q = AffineQTensor::new(
            q.weight().to_device(&device).unwrap(),
            q.scales().to_device(&device).unwrap(),
            q.biases().to_device(&device).unwrap(),
            4,
            64,
        )
        .unwrap();
        let dequantized = decode_4bit(&q);
        for rows in [1usize, 4, 8, 16, 33, 64, 256] {
            let x = Tensor::randn(0f32, 1f32, (rows, k), &Device::Cpu).unwrap();
            let want = reference(&host(&x), &dequantized, (rows, n, k));
            let got = q.matmul_t(&x.to_device(&device).unwrap()).unwrap();
            assert_eq!(got.dtype(), DType::F32);
            let got = host(&got);
            let peak = want.iter().fold(0f64, |m, v| m.max(v.abs()));
            let worst = got
                .iter()
                .zip(&want)
                .fold(0f64, |m, (g, w)| m.max((f64::from(*g) - w).abs()));
            assert!(
                worst <= 2e-5 * peak,
                "{device:?} rows={rows}: the error {worst} is {:.1e} of the largest value {peak}: \
                 TF32 is on (error about 1e-3)",
                worst / peak
            );
        }
    }
}
