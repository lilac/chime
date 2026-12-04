//! Next-token selection for the candle decoder (ownership: WS-R).
//!
//! Greedy decoding (`temperature <= 1e-5`) runs on the device: only the index of the maximum
//! crosses back, one `u32`, and ties go to the lowest index like MLX's `argmax` (the candle
//! reductions order equal values by index on the CPU and on Metal, see the tests). Any other
//! temperature reads the logits back as `f32` and hands them to the shared host sampler
//! [`sample_from_host_logits`], so every backend draws the same token from the same logits and the
//! same RNG state.

use chime_candle::device::{D, Tensor};

use super::backend_error;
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

/// Index of the largest logit, computed on the device (lowest index among equal maxima).
fn greedy(logits: &Tensor) -> Result<u32, RewriteError> {
    logits
        .argmax(D::Minus1)
        .and_then(|index| index.to_scalar::<u32>())
        .map_err(backend_error)
}

/// The logits as host `f32` (converted on the device first when they are not `f32`).
pub(super) fn host_logits(logits: &Tensor) -> Result<Vec<f32>, RewriteError> {
    logits
        .to_dtype(chime_candle::device::DType::F32)
        .and_then(|l| l.flatten_all())
        .and_then(|l| l.to_vec1::<f32>())
        .map_err(backend_error)
}
