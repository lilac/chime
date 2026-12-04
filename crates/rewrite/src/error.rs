//! Error types for offline MLX selected-text voice rewriting and worker IPC.

use std::io;

use thiserror::Error;

/// Errors produced by `chime-rewrite`.
#[derive(Debug, Error)]
pub enum RewriteError {
    /// Model directory or required pack file is missing or invalid.
    #[error("invalid rewrite model pack: {0}")]
    InvalidPack(String),
    /// Failed to parse JSON metadata, config, or tokenizer tables.
    #[error("rewrite metadata parse error: {0}")]
    Parse(String),
    /// MLX Metal tensor or operator failure.
    #[error("MLX rewrite inference error: {0}")]
    Mlx(String),
    /// Failure reported by a non-MLX compute backend (candle, reference).
    #[error("{backend} rewrite inference error: {message}")]
    Backend {
        /// Backend identifier.
        backend: &'static str,
        /// Runtime message.
        message: String,
    },
    /// Filesystem or worker stdio I/O failure.
    #[error("rewrite I/O error: {0}")]
    Io(#[from] io::Error),
    /// NDJSON worker protocol error.
    #[error("rewrite worker protocol error: {0}")]
    Protocol(String),
    /// Active generation was cancelled by host request or shutdown.
    #[error("rewrite generation cancelled")]
    Cancelled,
}

impl From<chime_nn::NnError> for RewriteError {
    fn from(err: chime_nn::NnError) -> Self {
        match err {
            chime_nn::NnError::MissingTensor(key) => {
                Self::InvalidPack(format!("missing tensor `{key}` in model safetensors"))
            }
            chime_nn::NnError::Backend { backend, message } => Self::Backend { backend, message },
            other => Self::Parse(other.to_string()),
        }
    }
}

#[cfg(chime_mlx)]
impl From<chime_mlx::MlxError> for RewriteError {
    fn from(err: chime_mlx::MlxError) -> Self {
        match err {
            chime_mlx::MlxError::MissingTensor(key) => {
                Self::InvalidPack(format!("missing tensor `{key}` in model safetensors"))
            }
            other => Self::Mlx(other.to_string()),
        }
    }
}

impl From<serde_json::Error> for RewriteError {
    fn from(err: serde_json::Error) -> Self {
        Self::Parse(err.to_string())
    }
}
