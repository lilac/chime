//! The candle backend marker.
//!
//! Ownership: WS-K (the kit). The controls drive the process-wide device policy of
//! [`crate::device`]: the default device is Metal on Apple targets and the CPU elsewhere,
//! [`ComputeDevice::Cpu`] forces the CPU for every device resolved afterwards, and the allocator
//! cache of the GPU can be capped and released.

use std::path::Path;

use chime_nn::{Backend, BackendKind, ComputeDevice, NnError};

use crate::device;

/// Zero-sized marker of the candle backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct CandleBackend;

impl Backend for CandleBackend {
    const KIND: BackendKind = BackendKind::Candle;

    /// Nothing to register for candle: Metal kernels are compiled at run time from source embedded
    /// in the binary, so no `.metallib` has to be located. Reserved for the pipeline-cache location
    /// of the cold-start work.
    fn configure(_model_dir: &Path) {}

    /// Caps the idle-buffer cache of the Metal allocator (`bytes`, `0` disables caching); applied
    /// when the GPU is created if it does not exist yet. A no-op without a GPU.
    fn set_cache_limit(bytes: usize) {
        device::set_gpu_cache_limit(bytes);
    }

    /// Releases the idle buffers of the Metal allocator to the system (waits for queued GPU work).
    fn clear_cache() {
        device::clear_gpu_cache();
    }

    /// `Cpu` forces the CPU for every device resolved afterwards (see [`device::set_force_cpu`]);
    /// `Gpu` releases that and verifies that a GPU can be created.
    ///
    /// # Errors
    ///
    /// Returns [`NnError::Backend`] for `Gpu` when no GPU is available (the CPU stays forced if it
    /// was).
    fn set_compute_device(target: ComputeDevice) -> Result<(), NnError> {
        match target {
            ComputeDevice::Cpu => device::set_force_cpu(true),
            ComputeDevice::Gpu => {
                device::select(ComputeDevice::Gpu).map_err(device::nn_error)?;
                device::set_force_cpu(false);
            }
        }
        Ok(())
    }
}
