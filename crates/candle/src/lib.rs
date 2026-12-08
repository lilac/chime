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
//! # Without the candle fork this crate is empty
//!
//! The kit uses APIs that the crates.io release of candle does not have (`candle_nn::affine`, the
//! ragged attention, `rope_rows`, ...), so it compiles only against the fork that the repository's
//! local cargo configuration patches in (`tools/ci/fork-config.sh`, `README.md` of this crate).
//! The build script decides, from the `Cargo.lock`, whether that is the case and sets
//! `cfg(chime_fork)`; where it is not, every module below is left out, so that the workspace-wide
//! commands of the default (MLX) build still work on a checkout that has no fork. The engine crates
//! need the kit only with their `candle` feature, which turns on this crate's `engine` feature:
//! that one is a `compile_error!` without the fork, with the steps to take.

// An engine crate asked for the kit (its `candle` feature turns `engine` on) in a checkout that
// does not consume the fork: say what to do instead of failing at the unresolved imports of the
// engines.
#[cfg(all(feature = "engine", not(chime_fork)))]
compile_error!(
    "candle backend: the kit (chime-candle) needs the candle fork (candle_nn::affine, the ragged \
     attention, rope_rows, ...: not in the crates.io release of candle), and this checkout does \
     not consume it. Point it at a checkout of the fork once: tools/ci/fork-config.sh \
     <path-to-candle-fork> (it writes the untracked .cargo/config.local.toml; \
     crates/candle/README.md has the details), and never `git checkout Cargo.lock` while cargo \
     runs (the lock tells this crate whether the fork is consumed)."
);

#[cfg(chime_fork)]
pub mod attn;
#[cfg(chime_fork)]
mod backend;
#[cfg(chime_fork)]
pub mod bidir;
#[cfg(chime_fork)]
pub mod block;
#[cfg(chime_fork)]
pub mod conv;
#[cfg(chime_fork)]
pub mod device;
#[cfg(chime_fork)]
pub mod eagle;
#[cfg(chime_fork)]
pub mod embedding;
#[cfg(chime_fork)]
#[doc(hidden)]
pub mod hostile;
#[cfg(chime_fork)]
pub mod kv;
#[cfg(chime_fork)]
pub mod loader;
#[cfg(chime_fork)]
pub mod lora;
#[cfg(chime_fork)]
pub mod norm;
#[cfg(chime_fork)]
pub mod ops;
#[cfg(chime_fork)]
pub mod profile;
#[cfg(chime_fork)]
pub mod quant;
#[cfg(chime_fork)]
pub mod rope;
#[cfg(chime_fork)]
pub mod tf32;

#[cfg(chime_fork)]
pub use backend::CandleBackend;
// Referenced although the modules above use them (or are left out, see the module
// documentation) so that the dependencies stay declared, and cargo does not report them as
// unused, in both cases; the `metal` and `accelerate` features of the Apple target table
// resolve from the start.
use candle_nn as _;
use chime_nn as _;
