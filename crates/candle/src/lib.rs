//! Portable candle tensor kit shared by the neural, voice and rewrite engines: the analogue of
//! `chime-mlx` for the candle backend.
//!
//! The kit owns the quantized `Linear` / `Embedding` types, KV arenas, norms, `RoPE`, attention,
//! multi-LoRA stacking and the Qwen3 block, and exposes them with the same names as their
//! `chime-mlx` counterparts so engine files read the same on both backends. It knows no domain
//! types and none of the seam traits (`NeuralBackend`, `VoiceBackend`, `RewriteBackend`): the
//! engines live in the domain crates under `src/candle/` and use this crate for tensors. The only
//! seam-facing item is the [`CandleBackend`] marker.
//!
//! This is the landing skeleton: [`CandleBackend`] and one empty, documented module per kit area,
//! so that each workstream adds file contents without editing `lib.rs` or any file it does not own.

pub mod attn;
mod backend;
pub mod bidir;
pub mod block;
pub mod conv;
pub mod device;
pub mod eagle;
pub mod embedding;
pub mod kv;
pub mod loader;
pub mod lora;
pub mod norm;
pub mod ops;
pub mod quant;
pub mod rope;

pub use backend::CandleBackend;
// Referenced until the first kit module uses `candle-nn`: the dependency is declared now so
// that the `metal` and `accelerate` features of the Apple target table resolve from the start.
use candle_nn as _;
