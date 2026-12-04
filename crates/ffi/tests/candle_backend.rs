//! The candle-only FFI build: the C ABI switches and the engine crates' backend controls reach the
//! candle device policy.
//!
//! Compiled only when the engines behind the C ABI are candle:
//!
//! ```text
//! cargo test -p chime-ffi --no-default-features --features neural-candle,voice-candle,rewrite-candle
//! ```
//!
//! In a build that carries MLX the same C functions drive MLX (`DefaultBackend` is MLX whenever it
//! is compiled in), and that path is covered by the engine tests instead.
#![cfg(all(feature = "voice-candle", not(feature = "voice-mlx")))]
#![allow(clippy::expect_used, clippy::unwrap_used)]

use std::{
    path::Path,
    sync::{Mutex, PoisonError},
};

use chime_candle::device;
use chime_ffi::chime_voice_inprocess_set_cpu_mode;
use chime_nn::{Backend, BackendKind};
use chime_voice::DefaultBackend;

#[cfg(target_vendor = "apple")]
const MIB: usize = 1 << 20;

/// The tests flip a process-wide switch: they must not interleave.
static SWITCH: Mutex<()> = Mutex::new(());

/// Restores the default policy (GPU allowed) when a test ends, whatever happened inside.
struct RestoreDefaultDevice;

impl Drop for RestoreDefaultDevice {
    fn drop(&mut self) {
        device::set_force_cpu(false);
    }
}

fn set_cpu_mode(use_cpu: bool) -> bool {
    // SAFETY: nothing runs concurrently with the test, and the function only flips the policy flag
    // (the contract of the C function: the caller serializes device switches).
    unsafe { chime_voice_inprocess_set_cpu_mode(use_cpu) }
}

#[test]
fn the_engines_behind_the_c_abi_are_candle() {
    assert_eq!(<DefaultBackend as Backend>::KIND, BackendKind::Candle);
}

#[test]
fn set_cpu_mode_switches_the_device_every_later_engine_lands_on() {
    let _lock = SWITCH.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = RestoreDefaultDevice;

    assert!(set_cpu_mode(true), "forcing the CPU never fails");
    assert!(device::force_cpu());
    assert!(device::default_device().is_cpu());

    // Releasing the CPU needs a GPU; an explicit GPU request is never silently downgraded.
    let released = set_cpu_mode(false);
    assert_eq!(released, device::gpu_available());
    if released {
        assert!(!device::force_cpu());
        assert!(!device::default_device().is_cpu());
    } else {
        assert!(device::default_device().is_cpu());
    }
}

#[cfg(target_vendor = "apple")]
#[test]
fn the_cache_controls_reach_the_metal_allocator() {
    let _lock = SWITCH.lock().unwrap_or_else(PoisonError::into_inner);
    let _restore = RestoreDefaultDevice;
    if !set_cpu_mode(false) {
        eprintln!("SKIP: no GPU on this machine, the cache controls are documented no-ops");
        return;
    }
    // `configure` has nothing to register for candle (no metallib): it must simply be harmless.
    <DefaultBackend as Backend>::configure(Path::new("/nonexistent/model/dir"));

    // The reranker sets 64 MiB at load, the rewrite engine 128 MiB: the allocator follows.
    for limit in [64 * MIB, 128 * MIB] {
        <DefaultBackend as Backend>::set_cache_limit(limit);
        let gpu = device::default_device();
        let metal = gpu.as_metal_device().expect("the default device is Metal");
        assert_eq!(metal.cache_limit(), limit);
    }
    <DefaultBackend as Backend>::clear_cache();
}
