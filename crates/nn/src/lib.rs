//! Tensor-free foundation shared by every Chime compute backend (`chime-mlx`, `chime-candle`).
//!
//! This crate must never depend on a tensor library: it is the single place where backend-neutral
//! vocabulary lives (the [`Backend`] marker trait, [`BackendKind`], [`QuantConfig`], [`NnError`],
//! byte-level BPE) so that `chime-neural`, `chime-voice` and `chime-rewrite` can be generic over a
//! backend without pulling any backend into the dependency graph.

#![forbid(unsafe_code)]

mod backend;
pub mod bpe;
mod error;
mod quant;
pub mod st_header;

pub use backend::{Backend, BackendKind, ComputeDevice};
pub use bpe::{ByteLevelBpe, build_gpt2_byte_encoder, pretokenize_qwen3};
pub use error::NnError;
pub use quant::QuantConfig;
