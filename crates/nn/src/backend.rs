//! The backend marker trait and runtime control surface.

use std::{fmt, path::Path, str::FromStr};

use crate::NnError;

/// Identifies a compute backend at runtime (CLI `--backend`, flight-recorder provenance).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BackendKind {
    /// Apple-only MLX (`mlx-rs`).
    Mlx,
    /// Portable `HuggingFace` candle (CPU everywhere, Metal / CUDA optional).
    Candle,
    /// Pure-Rust dense-f32 reference implementation (tests and conformance oracle only).
    Reference,
}

impl BackendKind {
    /// Stable lowercase name (`"mlx"` / `"candle"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::Candle => "candle",
            Self::Reference => "reference",
        }
    }
}

impl fmt::Display for BackendKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for BackendKind {
    type Err = NnError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "mlx" => Ok(Self::Mlx),
            "candle" => Ok(Self::Candle),
            "reference" | "ref" => Ok(Self::Reference),
            other => Err(NnError::Parse(format!("unknown backend `{other}`"))),
        }
    }
}

/// Process-wide default compute device (iOS background audio mode forces CPU).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ComputeDevice {
    /// CPU (Accelerate for MLX, gemm/NEON/AVX for candle).
    Cpu,
    /// GPU (Metal for MLX and `candle-metal`; CUDA once a CUDA workstream exists).
    Gpu,
}

/// Zero-sized marker for a compute backend. All engine types are associated types of the
/// domain-specific `*Backend` traits (`chime_neural::NeuralBackend`, `chime_voice::VoiceBackend`,
/// `chime_rewrite::RewriteBackend`), which all take `Backend` as a supertrait.
///
/// Generic code is monomorphized per backend: there is no `dyn Backend` anywhere.
pub trait Backend: Sized + Send + Sync + 'static {
    /// Runtime identifier of this backend.
    const KIND: BackendKind;

    /// Idempotent process-level initialisation tied to a model directory (MLX: locate and
    /// register `mlx.metallib`; candle: no-op or pipeline-cache location).
    fn configure(model_dir: &Path);

    /// Best-effort cap (bytes) on the device allocator cache.
    fn set_cache_limit(bytes: usize);

    /// Returns cached device buffers to the OS (idle timeout / OS memory pressure).
    fn clear_cache();

    /// Switches the process-default compute device.
    ///
    /// # Errors
    ///
    /// Returns [`NnError::Backend`] if the device cannot be selected.
    fn set_compute_device(device: ComputeDevice) -> Result<(), NnError>;
}
