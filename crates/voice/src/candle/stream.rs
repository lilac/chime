//! Candle per-utterance audio-window cache (ownership: WS-V2). Landing skeleton: an empty
//! placeholder.
//!
//! To come: the cache of finalized 8-second `AuT` windows (`[n_full * 104, d_text]` features and
//! the utterance peak loudness they were computed under), invalidated when `mel_max` shifts by
//! more than `0.25` log10 units.

use crate::AudioCache;

/// Candle per-utterance audio-window cache.
#[derive(Debug, Default)]
pub struct CandleAudioCache;

impl AudioCache for CandleAudioCache {
    fn reset(&mut self) {}
}
