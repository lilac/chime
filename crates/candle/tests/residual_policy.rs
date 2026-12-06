//! Where the residual add is fused into the product kernel (`ops::residual_fusion_allowed`): on a
//! GPU with the neural accelerators, and nowhere else. With the accelerators off (what an M4 or
//! older GPU is, or a system whose compiler cannot build their kernels), `linear_residual` IS the
//! composed code, bit for bit, at every number of rows; with them it runs the kernel, which rounds
//! once where the composed code rounds twice.
//!
//! The accelerators are switched with a process-wide override, so this is one test of a file of its
//! own (a process of its own): the tests of the other files run in parallel and must not see it
//! flip. A `CHIME_CANDLE_FUSION` in the environment decides where the residual is fused instead of
//! the accelerators (`tests/fusion_env.rs`), so the parts that assume the default rule skip then.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used, clippy::expect_used)]

use candle_nn::affine::AffineQTensor;
use chime_candle::{
    device::{DType, Device, Tensor, default_device, is_gpu},
    ops::{linear_residual, residual_fusion_allowed},
    quant::Linear,
};

/// A 4-bit, group-64 projection of `n` outputs over `k` inputs on `device`.
fn projection(n: usize, k: usize, device: &Device) -> Linear {
    let weights = Tensor::randn(0f32, 0.05, (n, k), &Device::Cpu)
        .unwrap()
        .to_dtype(DType::F16)
        .unwrap();
    let q = AffineQTensor::quantize(&weights, 4, 64).unwrap();
    let q = AffineQTensor::new(
        q.weight().to_device(device).unwrap(),
        q.scales().to_device(device).unwrap(),
        q.biases().to_device(device).unwrap(),
        4,
        64,
    )
    .unwrap();
    Linear::Affine { w: q, bias: None }
}

/// `linear_residual` and the composed code on `rows` random rows, as `f32` host values.
fn both(lin: &Linear, n: usize, k: usize, rows: usize, device: &Device) -> (Vec<f32>, Vec<f32>) {
    let on_device = |cols: usize, std: f32| {
        Tensor::randn(0f32, std, (1, rows, cols), &Device::Cpu)
            .unwrap()
            .to_dtype(DType::F16)
            .unwrap()
            .to_device(device)
            .unwrap()
    };
    let x = on_device(k, 1.0);
    let residual = on_device(n, 3.0);
    let host = |t: &Tensor| {
        t.to_dtype(DType::F32)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap()
    };
    let fused = linear_residual(&x, lin, &residual).unwrap();
    let composed = lin.forward(&x).unwrap().broadcast_add(&residual).unwrap();
    (host(&fused), host(&composed))
}

#[test]
fn the_residual_add_is_fused_only_on_the_accelerators() {
    let device = default_device();
    if !is_gpu(&device) {
        eprintln!("SKIP: no GPU");
        return;
    }
    let accelerators =
        candle_metal_kernels::nax_supported(device.as_metal_device().unwrap().device());
    // a layer of the Pinyin model: K is a multiple of 128, so that the kernels of the GPUs without
    // accelerators cover it as well
    let (n, k) = (1024usize, 1024usize);
    let lin = projection(n, k, &device);

    if std::env::var_os("CHIME_CANDLE_FUSION").is_some() {
        eprintln!("SKIP the part without accelerators: CHIME_CANDLE_FUSION asks for the fusions");
    } else {
        candle_nn::affine::set_nax_override(Some(false));
        assert!(!residual_fusion_allowed(&device));
        for rows in [1usize, 2, 3, 8, 16, 17, 32, 48, 49, 96] {
            let (fused, composed) = both(&lin, n, k, rows, &device);
            let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            assert_eq!(
                bits(&fused),
                bits(&composed),
                "rows={rows}: without the accelerators linear_residual is the composed code"
            );
        }
    }

    candle_nn::affine::set_nax_override(None);
    if std::env::var_os("CHIME_CANDLE_FUSION").is_some() {
        // the value decides on every GPU (tests/fusion_env.rs runs every setting)
        eprintln!("SKIP the part with the default rule: CHIME_CANDLE_FUSION decides");
        return;
    }
    assert_eq!(residual_fusion_allowed(&device), accelerators);
    if !accelerators {
        eprintln!("SKIP the part with accelerators: this GPU or system has none");
        return;
    }
    // the kernel runs: the answer is the composed one up to the second rounding (a few half
    // precision ulps of values of about 10), and not the same bits everywhere
    let mut differs = false;
    for rows in [8usize, 16, 48, 96] {
        let (fused, composed) = both(&lin, n, k, rows, &device);
        let worst = fused
            .iter()
            .zip(&composed)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst < 0.05, "rows={rows}: {worst}");
        differs |= fused != composed;
    }
    assert!(
        differs,
        "with the accelerators the fused kernel runs: its single rounding differs from the \
         composed code's somewhere"
    );
}
