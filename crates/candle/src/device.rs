//! Device selection and the process-wide device policy of the candle kit.
//!
//! Replaces `chime_mlx::configure_metallib` / `eval_batch` / `Device::set_default` for the candle
//! backend. The policy is deliberately tiny:
//!
//! * the default device is **Metal on Apple targets** (when a GPU can be created) and the **CPU
//!   everywhere else**;
//! * [`ComputeDevice::Cpu`] (see [`select`]) and [`set_force_cpu`] force the CPU for every device
//!   resolved *afterwards*: this is the path of the ffi `set_cpu_mode` switch (iOS background audio
//!   mode must not touch the GPU). A tensor is bound to the device it was created on, so engines
//!   that were already loaded keep their device until they move themselves with the `to_device`
//!   methods of the kit types.
//!
//! The module also re-exports the candle types that appear in the signatures of the whole kit, so
//! that the engine crates, which depend on `chime-candle` only, name them through the kit and
//! always get exactly the candle build (the Chime fork) the kit was compiled against.

use std::sync::{
    OnceLock,
    atomic::{AtomicBool, Ordering},
};

pub use candle_core::{DType, Device, Error, Result, Tensor};
use chime_nn::{ComputeDevice, NnError};

/// Set by [`set_force_cpu`]; read by [`default_device`] and [`select`].
static FORCE_CPU: AtomicBool = AtomicBool::new(false);

/// The lazily created GPU of this process (one per process: candle compiles its Metal kernels per
/// device, and all engines must share one command queue and one allocator).
static GPU: OnceLock<Option<Device>> = OnceLock::new();

/// Forces (`true`) or releases (`false`) the CPU for every device resolved afterwards by
/// [`default_device`] and [`select`].
///
/// Mirrors `mlx_rs::Device::set_default(cpu)` as used by the ffi `set_cpu_mode` switch. Already
/// created tensors and engines are unaffected.
pub fn set_force_cpu(force: bool) {
    FORCE_CPU.store(force, Ordering::SeqCst);
}

/// Whether [`set_force_cpu`] currently forces the CPU.
#[must_use]
pub fn force_cpu() -> bool {
    FORCE_CPU.load(Ordering::SeqCst)
}

/// The GPU of this process, created on first use, `None` when there is none (no Metal compiled
/// in, no GPU, or the device could not be created).
fn gpu() -> Option<&'static Device> {
    GPU.get_or_init(|| {
        if cfg!(target_vendor = "apple") {
            Device::new_metal(0).ok()
        } else {
            None
        }
    })
    .as_ref()
}

/// `true` when a GPU (Metal) can be used by this process, whatever [`force_cpu`] says.
///
/// Creates the GPU device on first call (tens of milliseconds); later calls are free.
#[must_use]
pub fn gpu_available() -> bool {
    gpu().is_some()
}

/// The device a model should be loaded on when the caller expresses no preference: the CPU when
/// [`force_cpu`] is set or no GPU exists, the shared Metal device otherwise.
///
/// Cheap after the first call (a `Device` is a reference-counted handle); every call returns the
/// same Metal device, so engines loaded one after the other share one allocator and one command
/// queue.
#[must_use]
pub fn default_device() -> Device {
    if force_cpu() {
        return Device::Cpu;
    }
    gpu().cloned().unwrap_or(Device::Cpu)
}

/// Resolves a [`ComputeDevice`] request.
///
/// * `Cpu` returns the CPU;
/// * `Gpu` returns the shared Metal device and fails when there is none, **also when [`force_cpu`]
///   is set**: an explicit GPU request is never silently downgraded (the caller decides what to do
///   with the error).
///
/// # Errors
///
/// Returns an error for [`ComputeDevice::Gpu`] when no GPU can be created.
pub fn select(device: ComputeDevice) -> Result<Device> {
    match device {
        ComputeDevice::Cpu => Ok(Device::Cpu),
        ComputeDevice::Gpu => gpu().cloned().ok_or_else(|| {
            Error::Msg(
                "no GPU device is available (Metal is not compiled in or not present)".into(),
            )
        }),
    }
}

/// Short stable name of the device kind for logs and flight-recorder provenance: `"cpu"`,
/// `"metal"` or `"cuda"`.
#[must_use]
pub fn name(device: &Device) -> &'static str {
    match device {
        Device::Cpu => "cpu",
        Device::Metal(_) => "metal",
        Device::Cuda(_) => "cuda",
    }
}

/// `true` for every device except the CPU.
#[must_use]
pub fn is_gpu(device: &Device) -> bool {
    !device.is_cpu()
}

/// Waits until everything queued on `device` has completed (a no-op on the CPU).
///
/// The kit never calls this inside a model step: a step synchronizes exactly once, when the
/// engine reads its result back to the host. Use it for timing and for tests.
///
/// # Errors
///
/// Returns the device error if the wait fails.
pub fn synchronize(device: &Device) -> Result<()> {
    device.synchronize()
}

/// Converts a candle error into the backend-neutral [`NnError`] the seam uses
/// (`NnError::Backend { backend: "candle", .. }`), keeping the whole error chain in the message.
#[must_use]
#[allow(clippy::needless_pass_by_value)] // used as `.map_err(nn_error)`
pub fn nn_error(err: Error) -> NnError {
    NnError::Backend {
        backend: "candle",
        message: format!("{err}"),
    }
}

/// The error returned by the stub bodies of the API-complete landing commit.
pub(crate) fn not_implemented<T>(what: &str) -> Result<T> {
    Err(Error::Msg(format!(
        "chime-candle: `{what}` is not implemented yet"
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cpu_request_is_always_the_cpu() {
        assert!(matches!(select(ComputeDevice::Cpu), Ok(Device::Cpu)));
        assert_eq!(name(&Device::Cpu), "cpu");
        assert!(!is_gpu(&Device::Cpu));
    }
}
