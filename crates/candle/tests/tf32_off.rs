//! The kit leaves the products of `f32` activations at the precision of `f32`: TF32 is off in a
//! process that has loaded no engine. The neural accelerators of the M5 can multiply `f32` at the
//! precision of TF32 (10 bits of mantissa, 2 to 3 times the speed) when the process asks for it
//! (`CANDLE_METAL_ALLOW_TF32`, `candle_nn::affine::set_allow_tf32`), and the kit asks nowhere but
//! in `chime_candle::tf32`, which the two engines that compute in `f32` (the rewrite model and
//! the edit tagger) call when they load, on a GPU that has the accelerators, by the decision of
//! the maintainer of 2026-12-08 (`tests/tf32_policy.rs` tests that policy, in processes of their
//! own). The default of the KIT is off, the ENGINES ask: a test binary of the kit loads no
//! engine, so this test keeps saying that nothing but an engine turns it on (and fails the day
//! something in the kit does).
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
use common::{decode_4bit, devices, exact_product, host, relative_error};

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
            let want = exact_product(&host(&x), &dequantized, (rows, n, k));
            let got = q.matmul_t(&x.to_device(&device).unwrap()).unwrap();
            assert_eq!(got.dtype(), DType::F32);
            let error = relative_error(&host(&got), &want);
            assert!(
                error <= 2e-5,
                "{device:?} rows={rows}: the error is {error:.1e} of the largest value: TF32 is \
                 on (error about 1e-3) in a process that loaded no engine"
            );
        }
    }
}
