//! Test-only probe of the candle ASR device (ownership: WS-V2): a thread-local recorder of the
//! events the real engine's dumps contain (`spec_verify`, `stream_call`, `audio_cache` of
//! `golden/voice/real_engine/{deliver,streaming}_*.json`), so that the tests can replay a dump
//! step by step instead of judging only its end result. Compiled for tests only; with no recorder
//! started every `record` call is a cheap thread-local check.

use std::cell::RefCell;

/// One verification pass (`spec_verify` of the dumps).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct VerifyEvent {
    /// The token verified as the anchor of the pass.
    pub(super) anchor: i32,
    /// The drafted tokens.
    pub(super) draft: Vec<i32>,
    /// How many of them matched the model's own choice.
    pub(super) accepted: usize,
    /// Whether all of them matched.
    pub(super) matched_all: bool,
    /// The token the pass continues from.
    pub(super) next_tok: i32,
    /// Committed tokens after the pass.
    pub(super) out_len: usize,
}

/// One decode call (`stream_call` of the dumps).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) struct DecodeEvent {
    /// Rows of the prompt (prefix, audio, suffix, forced prefix).
    pub(super) prompt_len: usize,
    /// Length of the forced prefix.
    pub(super) forced_len: usize,
    /// Length of the verification draft.
    pub(super) verify_draft_len: usize,
    /// The token budget beyond the forced prefix.
    pub(super) max_tokens: usize,
    /// The emitted ids.
    pub(super) ids: Vec<i32>,
    /// A repetition loop was trimmed.
    pub(super) hit_loop: bool,
    /// The call was cancelled.
    pub(super) cancelled: bool,
}

/// One `encode_audio_cached` call (`audio_cache` of the dumps).
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct CacheEvent {
    /// Mel frames of the call.
    pub(super) feat_len: usize,
    /// The peak loudness of the call.
    pub(super) mel_max: f32,
    /// Finalized windows cached before the call.
    pub(super) windows_before: usize,
    /// The loudness the cached windows were stored under, before the call.
    pub(super) mel_max_before: f32,
    /// Finalized windows cached after the call.
    pub(super) windows_after: usize,
    /// The loudness after the call.
    pub(super) mel_max_after: f32,
}

/// Everything recorded since [`start`].
#[derive(Debug, Default)]
pub(super) struct Probe {
    /// Verification passes, in order.
    pub(super) verify: Vec<VerifyEvent>,
    /// Decode calls, in order.
    pub(super) decode: Vec<DecodeEvent>,
    /// Audio-cache calls, in order.
    pub(super) cache: Vec<CacheEvent>,
}

thread_local! {
    static PROBE: RefCell<Option<Probe>> = const { RefCell::new(None) };
}

/// Starts recording on this thread (discarding anything recorded before).
pub(super) fn start() {
    PROBE.with(|p| *p.borrow_mut() = Some(Probe::default()));
}

/// Stops recording and returns what was recorded.
pub(super) fn finish() -> Probe {
    PROBE.with(|p| p.borrow_mut().take()).unwrap_or_default()
}

/// Records an event when a recorder is running on this thread.
pub(super) fn record(f: impl FnOnce(&mut Probe)) {
    PROBE.with(|p| {
        if let Some(probe) = p.borrow_mut().as_mut() {
            f(probe);
        }
    });
}
