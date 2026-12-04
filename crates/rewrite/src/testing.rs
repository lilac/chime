//! Test-only mock rewrite backend (worker-loop tests never load a model).

use std::path::Path;

use chime_nn::{Backend, BackendKind, ComputeDevice, NnError};

use crate::{
    RewriteError,
    backend::{ChatLm, RewriteBackend},
    model::{Qwen3Config, SamplingConfig},
};

/// Zero-sized mock backend marker.
#[derive(Debug, Clone, Copy, Default)]
pub struct MockBackend;

impl Backend for MockBackend {
    const KIND: BackendKind = BackendKind::Reference;

    fn configure(_model_dir: &Path) {}

    fn set_cache_limit(_bytes: usize) {}

    fn clear_cache() {}

    fn set_compute_device(_device: ComputeDevice) -> Result<(), NnError> {
        Ok(())
    }
}

impl RewriteBackend for MockBackend {
    type Lm = MockLm;
}

/// Mock decoder that refuses to load.
#[derive(Debug)]
pub struct MockLm;

impl ChatLm for MockLm {
    type Kv = ();
    type Logits = ();

    fn load(_model_dir: &Path, _cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        Err(RewriteError::InvalidPack("mock lm cannot load".into()))
    }

    fn new_kv(&self) {}

    fn forward_tokens(&self, _tokens: &[i32], _kv: &mut ()) -> Result<(), RewriteError> {
        Ok(())
    }

    fn sample_next(
        &self,
        _logits: &(),
        _sampling: &SamplingConfig,
        _rng_state: &mut u64,
    ) -> Result<u32, RewriteError> {
        Ok(0)
    }
}
