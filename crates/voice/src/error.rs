//! Error types for offline MLX voice recognition and worker IPC.

use std::io;

use thiserror::Error;

/// Errors produced by `chime-voice`.
#[derive(Debug, Error)]
pub enum VoiceError {
    /// Model directory or required pack file is missing or invalid.
    #[error("invalid voice model pack: {0}")]
    InvalidPack(String),
    /// Failed to parse JSON metadata or tokenizer tables.
    #[error("voice metadata parse error: {0}")]
    Parse(String),
    /// MLX Metal tensor or operator failure.
    #[error("MLX voice inference error: {0}")]
    Mlx(String),
    /// Failure reported by a non-MLX compute backend (candle, reference).
    #[error("{backend} voice inference error: {message}")]
    Backend {
        /// Backend identifier.
        backend: &'static str,
        /// Runtime message.
        message: String,
    },
    /// Subprocess or socket I/O failure.
    #[error("voice worker I/O error: {0}")]
    Io(#[from] io::Error),
    /// Protocol framing or unexpected worker state error.
    #[error("voice worker protocol error: {0}")]
    Protocol(String),
}

impl From<chime_nn::NnError> for VoiceError {
    fn from(err: chime_nn::NnError) -> Self {
        match err {
            chime_nn::NnError::MissingTensor(k) => {
                Self::InvalidPack(format!("missing tensor `{k}` in model.safetensors"))
            }
            chime_nn::NnError::Backend { backend, message } => Self::Backend { backend, message },
            other => Self::Parse(other.to_string()),
        }
    }
}

#[cfg(chime_mlx)]
impl From<chime_mlx::MlxError> for VoiceError {
    fn from(err: chime_mlx::MlxError) -> Self {
        match err {
            chime_mlx::MlxError::MissingTensor(k) => {
                Self::InvalidPack(format!("missing tensor `{k}` in model.safetensors"))
            }
            other => Self::Mlx(other.to_string()),
        }
    }
}
