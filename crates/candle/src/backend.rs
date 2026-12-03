//! The candle backend marker.
//!
//! Ownership: WS-K (the kit). Landing skeleton: every control is a no-op that succeeds. WS-K fills
//! in device selection (Metal by default on Apple targets, CPU everywhere, forced CPU for
//! `ComputeDevice::Cpu`), the allocator cache limit and cache clearing.

use std::path::Path;

use chime_nn::{Backend, BackendKind, ComputeDevice, NnError};

/// Zero-sized marker of the candle backend.
#[derive(Debug, Clone, Copy, Default)]
pub struct CandleBackend;

impl Backend for CandleBackend {
    const KIND: BackendKind = BackendKind::Candle;

    fn configure(_model_dir: &Path) {}

    fn set_cache_limit(_bytes: usize) {}

    fn clear_cache() {}

    fn set_compute_device(_device: ComputeDevice) -> Result<(), NnError> {
        Ok(())
    }
}
