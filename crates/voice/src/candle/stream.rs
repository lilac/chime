//! Candle per-utterance audio-window cache (ownership: WS-V2).
//!
//! [`CandleAudioCache`] is the device half of the streaming cache `AsrStreamCache` of the shared
//! engine: the finalized 8-second windows of the audio tower (`[n_full * 104, d_text]` features and
//! the `mel_max` they were stored under), held by the tower's [`AudioWindowCache`] with the
//! loudness rule of the reference device (`MlxAsrDevice::encode_audio_cached_impl`): the cache is
//! dropped when it holds more windows than the mel has completed or when `|mel_max -
//! cached_mel_max| > 0.05` log10 units, and `cached_mel_max` is refreshed only when windows are
//! cached or extended, not on cache hits. The rule is implemented once, tensor-free, in
//! `audio_tower::CacheState` and is replayed against the dumps of the real engine by the tests
//! there.
//!
//! The streaming goldens `golden/voice/real_engine/streaming_{0.6b,pro}_zh_long_15s.json` bracket
//! the threshold (`previews[i].audio_cache` is the state before a call, `stream_call.cache_after`
//! the state after it). `previews[32]` shifts by 0.0588 and rebuilds the cache, so `previews[33]`
//! starts from the new `cached_mel_max` of 1.43862 (a `0.25` threshold would have kept the old
//! 1.37977 there). `previews[49..=58]` and the final flush (`final.stream_call`) shift by 0.0348
//! and keep the cache, so their `cached_mel_max` stays at 1.43862 although their own `mel_max` is
//! 1.47338.
//!
//! # Cancellation
//!
//! A cancelled preview may already have updated this cache (the shared engine checks the
//! cancellation token between the mel, the audio tower and the decoder, so a preview that is
//! cancelled during its decode has cached its finalized windows): the reference device gives the
//! same non-guarantee, and the cache stays valid either way, because a window is only ever stored
//! under the loudness it was encoded with and is re-encoded when the loudness moves.

use super::audio_tower::AudioWindowCache;
use crate::AudioCache;

/// Candle per-utterance audio-window cache.
#[derive(Debug, Default)]
pub struct CandleAudioCache {
    windows: AudioWindowCache,
}

impl CandleAudioCache {
    /// The tower's window cache, for `encode_cached`.
    pub(super) fn windows_mut(&mut self) -> &mut AudioWindowCache {
        &mut self.windows
    }

    /// How many windows are cached and under which loudness (tests, provenance).
    #[cfg(test)]
    pub(super) fn state(&self) -> super::audio_tower::CacheState {
        self.windows.state()
    }
}

impl AudioCache for CandleAudioCache {
    fn reset(&mut self) {
        self.windows.reset();
    }
}
