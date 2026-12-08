//! Portable candle tensor kit shared by the neural, voice and rewrite engines: the analogue of
//! `chime-mlx` for the candle backend.
//!
//! The kit owns the quantized `Linear` / `Embedding` types, KV arenas, norms, `RoPE`, attention,
//! multi-LoRA stacking and the Qwen3 block, and exposes them with the same names as their
//! `chime-mlx` counterparts so engine files read the same on both backends. It knows no domain
//! types and none of the seam traits (`NeuralBackend`, `VoiceBackend`, `RewriteBackend`): the
//! engines live in the domain crates under `src/candle/` and use this crate for tensors. The only
//! seam-facing item is the `CandleBackend` marker, and the one policy of the product that is
//! written down here because it must be in one place: `tf32`, which of the engines ask for TF32
//! on the neural accelerators (the two that compute in `f32`).
//!
//! This is the landing skeleton: `CandleBackend` and one empty, documented module per kit area,
//! so that each workstream adds file contents without editing `lib.rs` or any file it does not own.
//!
//! # The candle fork
//!
//! The kit uses APIs that the crates.io release of candle does not have (`candle_nn::affine`, the
//! ragged attention, `rope_rows`, ...). The repository vendors the fork that has them in
//! `vendor/candle` and patches crates.io with it (`[patch.crates-io]` of the root `Cargo.toml`), so
//! every checkout compiles the kit, and the default (MLX) build compiles it too wherever it
//! compiles the whole workspace (`README.md` of this crate, `vendor/candle/PROVENANCE.md`).

pub mod attn;
mod backend;
pub mod bidir;
pub mod block;
pub mod conv;
pub mod device;
pub mod eagle;
pub mod embedding;
#[doc(hidden)]
pub mod hostile;
pub mod kv;
pub mod loader;
pub mod lora;
pub mod norm;
pub mod ops;
pub mod profile;
pub mod quant;
pub mod rope;
pub mod tf32;

pub use backend::CandleBackend;
