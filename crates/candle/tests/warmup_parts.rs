//! The parts of the warm-up manifests: a GPU is warmed up with the common part and the part for its
//! kind, with or without the neural accelerators of the M5 (`warmup/README.md`).
//!
//! The accelerators are switched with a process-wide override, so this is one test of its own file
//! (a process of its own): the tests of `warmup.rs` run in parallel and must not see it flip.

#![cfg(target_vendor = "apple")]
#![allow(clippy::unwrap_used)]

use chime_candle::device::{
    default_device, is_gpu,
    manifests::{self, pipelines, select},
    prewarm,
};

#[test]
fn each_part_of_every_manifest_exists_on_this_gpu_in_its_mode() {
    let device = default_device();
    if !is_gpu(&device) {
        eprintln!("SKIP: no GPU");
        return;
    }
    let accelerators =
        candle_metal_kernels::nax_supported(device.as_metal_device().unwrap().device());
    for nax in [false, true] {
        if nax && !accelerators {
            eprintln!("SKIP the part for the accelerators: this GPU or system has none");
            continue;
        }
        // the accelerators off: what an M4 or older does with the same manifests
        candle_nn::affine::set_nax_override(if nax { None } else { Some(false) });
        for (name, manifest) in manifests::ALL {
            let summary = prewarm(&device, manifest).wait();
            let want = pipelines(&select(manifest, nax));
            assert_eq!(summary.nax, nax, "{name}: {summary:?}");
            assert_eq!(summary.requested, want, "{name}: {summary:?}");
            assert_eq!(
                summary.failed, 0,
                "{name} (accelerators {nax}): re-record the manifest"
            );
            assert_eq!(
                summary.skipped, 0,
                "{name} (accelerators {nax}): {summary:?}"
            );
            // the manifests list the pipelines of both kinds of GPU: neither part is empty
            assert!(want > 20, "{name} (accelerators {nax}): {want}");
        }
    }
    candle_nn::affine::set_nax_override(None);
}
