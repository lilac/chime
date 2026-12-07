//! Error types for the native Apple Metal 3.1 runtime (`clade:RFC-66`).

use thiserror::Error;

/// Result alias for `chime-metal`.
pub type Result<T> = std::result::Result<T, MetalError>;

/// Errors returned by `chime-metal`.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum MetalError {
    /// No Apple Metal GPU device is available on this host.
    #[error("no Metal GPU device available")]
    NoDevice,
    /// Failed to create a Metal runtime object (queue, command buffer, encoder, etc.).
    #[error("Metal object creation failed: {0}")]
    CreationFailed(String),
    /// Failed to allocate a Metal GPU buffer.
    #[error("Metal buffer allocation failed: {0}")]
    Allocation(String),
    /// Failed to load the embedded AOT `.metallib` or compile a compute pipeline.
    #[error("Metal pipeline `{name}` error: {reason}")]
    Pipeline {
        /// Kernel or library name.
        name: String,
        /// Underlying error string.
        reason: String,
    },
    /// Invalid kernel arguments, shape mismatch, or out-of-bounds buffer slice.
    #[error("invalid Metal args in `{kernel}`: {reason}")]
    InvalidArgs {
        /// Kernel or API entry point.
        kernel: &'static str,
        /// Reason for rejection.
        reason: String,
    },
    /// Metal command buffer execution failed or timed out on GPU.
    #[error("Metal execution error: {0}")]
    Execution(String),
    /// Missing or invalid tensor in `.safetensors` or `config.json`.
    #[error("model weight/config error: {0}")]
    Weights(String),
    /// Underlying filesystem I/O error.
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),
}
