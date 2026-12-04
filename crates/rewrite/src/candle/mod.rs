//! Candle implementation of the rewrite backend seam: `impl RewriteBackend for CandleBackend`.
//!
//! Ownership: WS-R for this file and `lm`, `kv`, `sample` and `tests`. The seam landing ships a
//! compiling skeleton whose entry points return a descriptive error, so that `--features candle`
//! builds, and a candle-only worker fails loudly instead of silently falling back to another
//! engine, from day one. Replace the bodies; do not change the trait signatures (`crate::backend`)
//! without a seam-owner review.
//!
//! Every file below is declared here so that no workstream edits a file it does not own: the
//! placeholder types live in the file of the workstream that will replace them.

mod kv;
mod lm;
mod sample;
#[cfg(test)]
mod tests;

use chime_candle::CandleBackend;

use crate::{RewriteBackend, RewriteError};

impl RewriteBackend for CandleBackend {
    type Lm = lm::CandleChatLm;
}

/// The error every skeleton entry point returns until its owner lands the real implementation.
fn not_implemented<T>(what: &str) -> Result<T, RewriteError> {
    Err(RewriteError::Backend {
        backend: "candle",
        message: format!("{what}: the candle rewrite engine is not implemented yet"),
    })
}
