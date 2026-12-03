//! Candle prefix cache and per-beam KV handle (ownership: WS-N). Landing skeleton: empty
//! placeholders.
//!
//! To come: the persistent prefix KV plus the exact next-token log-probabilities, and a
//! reference-counted beam KV handle whose `Clone` is a refcount bump, never a device copy.

use crate::PrefixCache;

/// Candle prefix cache.
#[derive(Debug, Default)]
pub struct CandlePrefixCache;

/// Candle per-beam KV handle.
#[derive(Debug, Clone)]
pub struct CandleBeamKv;

impl PrefixCache for CandlePrefixCache {
    type BeamKv = CandleBeamKv;

    fn next_token_log_probs(&self) -> &[f32] {
        &[]
    }

    fn to_beam_kv(&self) -> CandleBeamKv {
        CandleBeamKv
    }
}
