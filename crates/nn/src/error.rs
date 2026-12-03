//! Backend-neutral error type for model loading / tensor runtime failures.

use thiserror::Error;

/// Errors produced by backend-neutral helpers and surfaced by every backend implementation.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum NnError {
    /// Missing required tensor key in a `.safetensors` weight map.
    #[error("missing tensor `{0}`")]
    MissingTensor(String),
    /// Invalid or overflowing tensor dimension.
    #[error("invalid dimension `{name}` = {value}")]
    InvalidDim {
        /// Dimension name for diagnostics.
        name: &'static str,
        /// Out-of-range value.
        value: usize,
    },
    /// Failure reported by the compute backend runtime (`mlx-rs`, `candle`, ...).
    #[error("{backend} backend error: {message}")]
    Backend {
        /// Backend identifier (`mlx`, `candle`).
        backend: &'static str,
        /// Human-readable runtime message.
        message: String,
    },
    /// Tokenizer / metadata / file parsing failure.
    #[error("parse error: {0}")]
    Parse(String),
    /// The requested backend is not compiled into this binary.
    #[error("backend `{0}` is not compiled into this binary")]
    BackendUnavailable(&'static str),
}
