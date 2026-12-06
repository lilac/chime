//! Next-token selection for the candle decoder (ownership: WS-R).
//!
//! Greedy decoding (`temperature <= 1e-5`) runs on the device: only the index of the maximum
//! crosses back, one `u32`, and ties go to the lowest index like MLX's `argmax` (the candle
//! reductions order equal values by index on the CPU and on Metal, see the tests). Any other
//! temperature reads the logits back as `f32` and hands them to the shared host sampler
//! [`sample_from_host_logits`], so every backend draws the same token from the same logits and the
//! same RNG state.

use chime_candle::device::{Tensor, argmax_last_dim};

use super::{ahead::CandleLogits, backend_error};
use crate::{RewriteError, SamplingConfig, sample_from_host_logits};

/// At or below this temperature decoding is greedy (the cutoff of the MLX engine).
const GREEDY_TEMPERATURE: f32 = 1e-5;

/// Picks the next token from the last-position `logits` `[vocab]`.
///
/// # Errors
///
/// Returns [`RewriteError::Backend`] when the device fails or the logits are empty.
pub(super) fn next_token(
    logits: &Tensor,
    sampling: &SamplingConfig,
    rng_state: &mut u64,
) -> Result<u32, RewriteError> {
    if sampling.temperature <= GREEDY_TEMPERATURE {
        return greedy(logits);
    }
    let host = host_logits(logits)?;
    if host.is_empty() {
        return Err(RewriteError::Backend {
            backend: "candle",
            message: "empty logits".into(),
        });
    }
    Ok(sample_from_host_logits(&host, sampling, rng_state))
}

/// Picks the next token from the logits of a step: greedy takes the `argmax` that the step ran
/// ahead with or computes it (the value read is kept on the logits for `forward_tokens`, see
/// `ahead.rs`), anything else is [`next_token`] on the tensor.
///
/// # Errors
///
/// Returns [`RewriteError::Backend`] when the device fails or the logits are empty.
pub(super) fn next_token_of(
    logits: &CandleLogits,
    sampling: &SamplingConfig,
    rng_state: &mut u64,
) -> Result<u32, RewriteError> {
    if sampling.temperature <= GREEDY_TEMPERATURE {
        return logits.slot().greedy_token(logits.tensor());
    }
    logits.slot().mark_sampled();
    next_token(logits.tensor(), sampling, rng_state)
}

/// Index of the largest logit, computed on the device (lowest index among equal maxima).
fn greedy(logits: &Tensor) -> Result<u32, RewriteError> {
    let vocab = logits.elem_count();
    logits
        .reshape((1, vocab))
        .and_then(|l| argmax_last_dim(&l))
        .and_then(|index| index.to_vec1::<u32>())
        .map_err(backend_error)?
        .first()
        .copied()
        .ok_or_else(|| RewriteError::Backend {
            backend: "candle",
            message: "empty logits".into(),
        })
}

/// The logits as host `f32` (converted on the device first when they are not `f32`).
pub(super) fn host_logits(logits: &Tensor) -> Result<Vec<f32>, RewriteError> {
    logits
        .to_dtype(chime_candle::device::DType::F32)
        .and_then(|l| l.flatten_all())
        .and_then(|l| l.to_vec1::<f32>())
        .map_err(backend_error)
}
