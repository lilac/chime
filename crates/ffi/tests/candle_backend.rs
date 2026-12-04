//! The candle-only FFI build: the C ABI switches and the engine crates' backend controls reach the
//! candle device policy.
//!
//! Compiled only when the engines behind the C ABI are candle: off Apple (candle is the only engine
//! there, whatever the features say) and on Apple when MLX is left out:
//!
//! ```text
//! cargo test -p chime-ffi --no-default-features --features neural-candle,voice-candle,rewrite-candle
//! ```
//!
//! In a build that carries MLX the same C functions drive MLX (`DefaultBackend` is MLX whenever it
//! is compiled in), and that path is covered by the engine tests instead.
#![cfg(all(
    feature = "voice",
    any(
        not(target_vendor = "apple"),
        all(feature = "voice-candle", not(feature = "voice-mlx"))
    )
))]
#![allow(clippy::expect_used, clippy::unwrap_used, clippy::panic)]

#[cfg(target_vendor = "apple")]
use std::path::Path;
use std::{
    ffi::CString,
    path::PathBuf,
    sync::{Mutex, PoisonError},
};

use chime_candle::device;
use chime_ffi::{
    chime_voice_inprocess_create, chime_voice_inprocess_destroy, chime_voice_inprocess_set_cpu_mode,
};
use chime_nn::{Backend, BackendKind};
use chime_voice::{DefaultBackend, Qwen3AsrEngine};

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

/// The 0.6B voice pack: `CHIME_VOICE_PACK_DIR`, else `CHIME_MODELS/voice-0.6b/<pack>`.
fn voice_pack() -> Option<PathBuf> {
    let from_models = std::env::var_os("CHIME_MODELS").map(|m| {
        PathBuf::from(m)
            .join("voice-0.6b")
            .join("qwen3-asr-0.6b-a4e8d4-g64")
    });
    [
        std::env::var_os("CHIME_VOICE_PACK_DIR").map(PathBuf::from),
        from_models,
    ]
    .into_iter()
    .flatten()
    .find(|d| d.join("model.safetensors").is_file() && d.join("voice_config.json").is_file())
}

/// The candle voice decoder is still being written: until it lands the engine says so and the C ABI
/// answers with a null handle (never a crash, never another engine). Once it loads, the C ABI has
/// to hand out a handle too. The test therefore reports "not yet" instead of failing.
#[test]
fn the_voice_engine_loads_or_says_it_is_not_there_yet() {
    let Some(pack) = voice_pack() else {
        eprintln!(
            "SKIP: no voice pack (set CHIME_VOICE_PACK_DIR, or CHIME_MODELS with voice-0.6b)"
        );
        return;
    };
    let c_dir = CString::new(pack.to_str().expect("utf-8 path")).expect("no NUL in the path");
    let loaded = Qwen3AsrEngine::load_from_dir(&pack);
    // SAFETY: `c_dir` is a valid NUL-terminated string that outlives the call.
    let handle = unsafe { chime_voice_inprocess_create(c_dir.as_ptr()) };
    match loaded {
        Ok(_engine) => {
            assert!(!handle.is_null(), "the engine loads, so the C ABI must too");
            // SAFETY: `handle` came from `chime_voice_inprocess_create` and is freed once.
            unsafe { chime_voice_inprocess_destroy(handle) };
        }
        Err(e) if e.to_string().contains("not implemented yet") => {
            eprintln!("NOT YET: {e}");
            assert!(handle.is_null(), "a failed load must be a null handle");
        }
        Err(e) => panic!("the voice pack failed to load for another reason: {e}"),
    }
}
