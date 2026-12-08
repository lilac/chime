//! Candle implementation of the rewrite backend seam: `impl RewriteBackend for CandleBackend`.
//!
//! Ownership: WS-R for this file and `lm`, `layer`, `kv`, `sample` and `tests`. The engine is the
//! Qwen3 Instruct decoder of `mlx_lm.rs` rebuilt from the parts of the `chime-candle` kit (affine
//! `Linear` / `Embedding`, norms, `RoPE`, `KvArena`, grouped-query attention): `lm` loads the pack
//! and runs a step, `layer` is one decoder layer (the arithmetic of the kit's `Qwen3Block` with the
//! rewrite adapter applied in a form candle's Metal kernels run fast), `kv` and `sample` are the
//! per-request cache and the next-token selection. One request owns one preallocated KV arena that
//! appends in place (no concatenation per token), and a token costs one forward over all layers
//! with a single host readback, the sampled token.
//!
//! # Numerics
//!
//! The MLX engine runs the 4-bit base in `bf16` and promotes the whole network to `f32` as soon as
//! the rewrite `LoRA` is mounted (`bf16 @ f16` promotes), so the two variants of the product are
//! two numeric regimes. The candle engine keeps every activation in `f32` for both, with the
//! weights, scales and biases staying packed 4-bit / `bf16` on the device: `f32` is the regime of
//! the `LoRA` variant (the one the app ships) and, for the plain base, the more accurate of the
//! two, so it follows the greedy path of the `bf16` engine wherever that engine is not within its
//! own rounding noise of a tie (see `tests.rs` for the measured agreement).
//!
//! On a GPU with the neural accelerators the products of the prefill run at the precision of TF32
//! (the model asks for it when it loads, the policy is `chime_candle::tf32`; `lm.rs` has the
//! numbers): the greedy tokens of the gates (the dumped prompts) are those of the `f32` run; a
//! prompt that has a near tie can take another token with TF32 (`chime_candle::tf32` says how often
//! in a wider sample).

mod ahead;
mod kv;
mod layer;
mod lm;
mod sample;
#[cfg(test)]
mod tests;

use chime_candle::{CandleBackend, device};

use crate::{RewriteBackend, RewriteError};

impl RewriteBackend for CandleBackend {
    type Lm = lm::CandleChatLm;
}

/// A runtime failure of the candle device or of a kit operation.
fn backend_error(err: device::Error) -> RewriteError {
    device::nn_error(err).into()
}

/// A pack that cannot be loaded as the configured model: a missing tensor, a shape that disagrees
/// with `config.json` or an unusable quantization.
#[allow(clippy::needless_pass_by_value)] // used as `.map_err(pack_error)`
fn pack_error(err: device::Error) -> RewriteError {
    RewriteError::InvalidPack(err.to_string())
}
