//! The first quantized product of a fresh process: what a kernel library and its pipeline cost
//! when nothing has been created yet (the cold start of one format), with the libraries that the
//! build compiled ahead of time, or compiled from source (`CANDLE_METAL_ENABLE_AOT=0`).
//!
//! ```text
//! first_use [BITS [ROWS [N K]]]       # default: 4 bits, 4 rows, a 1024 x 1024 matrix
//! MTL_SHADER_CACHE_SIZE=0 first_use   # nothing in the system's shader cache is used: the true cold start
//! ```
//!
//! One line says how long the product took from the call to its result on the host, the
//! pipelines and libraries that it created (`Kernels::stats`), and whether the neural accelerators
//! of the M5 ran it (the pipelines it created name them). Use a fresh copy of the binary for every
//! measurement that is meant to include the system's compile of the GPU code, and
//! `with-bench-lock` for any number that is reported.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    missing_docs
)]

#[cfg(not(target_vendor = "apple"))]
fn main() {
    println!("first_use measures the Metal kernels: nothing to do on this target");
}

#[cfg(target_vendor = "apple")]
fn arg(n: usize, default: usize) -> usize {
    std::env::args()
        .nth(n)
        .map_or(default, |v| v.parse().expect("a number"))
}

#[cfg(target_vendor = "apple")]
fn main() {
    use std::time::Instant;

    use chime_candle::{
        device::{DType, Device, Tensor},
        quant::AffineQTensor,
    };

    let (bits, rows) = (arg(1, 4), arg(2, 4));
    let (n, k) = (arg(3, 1024), arg(4, 1024));
    // everything before the product is made on the CPU or is the device itself, so that the time
    // measured is the product's
    let device = Device::new_metal(0).expect("a Metal device");
    let w = Tensor::randn(0f32, 1f32, (n, k), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let q = AffineQTensor::quantize(&w, bits, 64).unwrap();
    let q = AffineQTensor::new(
        q.weight().to_device(&device).unwrap(),
        q.scales().to_device(&device).unwrap(),
        q.biases().to_device(&device).unwrap(),
        bits,
        64,
    )
    .unwrap();
    let x = Tensor::randn(0f32, 1f32, (rows, k), &device)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    x.to_device(&Device::Cpu).unwrap(); // the input is there, and the device has done a first piece of work
    let metal = device.as_metal_device().unwrap();
    let before = metal.kernel_stats();
    let start = Instant::now();
    let y = q.matmul_t(&x).unwrap();
    y.to_device(&Device::Cpu).unwrap();
    let elapsed = start.elapsed();
    let after = metal.kernel_stats();
    let manifest = metal.kernels_manifest();
    let nax = manifest
        .lines()
        .any(|l| l.starts_with("AffineQuantizedNax"));
    println!(
        "first {bits}-bit product of {rows} rows ({n} x {k}): {:.1} ms; created {} pipelines, {} \
         libraries from source, {} from precompiled data; accelerator kernels: {nax}",
        elapsed.as_secs_f64() * 1e3,
        after.pipelines - before.pipelines,
        after.source_libraries - before.source_libraries,
        after.aot_libraries - before.aot_libraries,
    );
}
