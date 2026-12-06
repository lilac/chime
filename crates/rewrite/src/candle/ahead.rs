//! Greedy decoding that runs a step ahead of the host (ownership: WS-O7B): [`CandleLogits`], the
//! logits that `forward_tokens` returns, and the protocol between `forward_tokens` and
//! `sample_next` that lets the device work on step `t + 1` while the host still handles token `t`.
//!
//! # The loop of the seam, and what it cannot overlap
//!
//! The generation loop of `model.rs` is the same for every backend: `sample_next(logits)` reads
//! the next token, the loop appends its text, calls the callback, and only then
//! `forward_tokens(&[token])` encodes the next step. On a GPU the device idles from the end of
//! step `t` until the host has the token, has done its work and has encoded the first kernels of
//! step `t + 1`, and the host cannot encode while it waits for the device.
//!
//! # Launching the step before the token is known
//!
//! When the host samples greedily, the token that `sample_next` is going to return is the
//! `argmax` of the logits, which the device can compute without the host: `forward_tokens`
//! therefore encodes, after the step it was asked for, the `argmax` of its logits (a read of it is
//! started at once, without waiting) and the NEXT step, which embeds that `argmax` where the device
//! left it. The step is "ahead": its logits are the answer of the next `forward_tokens` call, which
//! returns them at once if the host's token is the one that the step consumed, and launches the
//! step after that. The host learns token `t` after step `t + 1` has been committed, the lag
//! of the contract of `PendingVec` in the fork.
//!
//! * **Only for greedy sampling, and only once it is known.** `forward_tokens` does not see the
//!   sampling configuration. `sample_next` records on the logits that it was called greedily (or
//!   sampled), `forward_tokens` looks at that record of the logits of the previous call: the first
//!   decode step after a prefill is computed the usual way (the first token is what the user waits
//!   for: its time does not change), every later one runs ahead. A sampled request never launches
//!   anything.
//! * **Only on a GPU.** On the CPU the step would run at once, nothing would overlap, and the step
//!   beyond the end of a generation would be a whole step of waste: there the loop is the same
//!   without the step ahead (the tests of the protocol ask for it on the CPU with
//!   `CandleKv::force_ahead`).
//! * **Equal by construction.** A step ahead is used only if the host's token IS the token that it
//!   consumed: `sample_next` stores the value it read from the very `argmax` tensor that the step
//!   embedded, and `forward_tokens` compares it with its argument. Any other token (a caller that
//!   does not feed back what it sampled, several tokens) discards the step: the cache is rewound to
//!   before it (host bookkeeping, the keys and values of the step are overwritten by the next one)
//!   and the step is computed from scratch. The logits are the same bits either way: the embedding
//!   lookup of a device id is the one of a host id, and the layers do not know the difference.
//! * **The extra step.** When the generation ends (an end of sequence, the budget, a repetition
//!   loop, a cancelled callback), one step ahead is on the device and nobody will read it: the
//!   request's cache is dropped with it. Its work finishes on its own, before whatever the next
//!   request encodes on the same queue.

use std::{
    ops::Deref,
    sync::{
        Arc, Mutex, OnceLock, PoisonError,
        atomic::{AtomicU8, Ordering},
    },
};

use chime_candle::device::{PendingVec, Tensor, argmax_last_dim};

use super::backend_error;
use crate::RewriteError;

/// What the host did with a [`CandleLogits`]: not (yet) sampled.
#[allow(dead_code)] // the value of a fresh slot (`Default`), named for the documentation of `Slot::mode`
const UNKNOWN: u8 = 0;
/// `sample_next` took the largest logit.
const GREEDY: u8 = 1;
/// `sample_next` drew from the distribution.
const SAMPLED: u8 = 2;

/// The switch of the step ahead: 0 not read yet, 1 on, 2 off.
static SWITCH: AtomicU8 = AtomicU8::new(0);

/// Whether a greedy decode launches the step after the next one ahead of the host (the default):
/// `CHIME_CANDLE_REWRITE_AHEAD=0` / `off` / `false` / `none` in the environment turns it off, so
/// does [`set_enabled`] (tests and benchmarks that alternate the two decodes in one process).
pub(super) fn enabled() -> bool {
    match SWITCH.load(Ordering::Relaxed) {
        1 => true,
        2 => false,
        _ => {
            let on = std::env::var("CHIME_CANDLE_REWRITE_AHEAD").map_or(true, |v| {
                !matches!(
                    v.trim().to_ascii_lowercase().as_str(),
                    "0" | "off" | "false" | "none"
                )
            });
            SWITCH.store(if on { 1 } else { 2 }, Ordering::Relaxed);
            on
        }
    }
}

/// Turns the step ahead on or off for the whole process.
#[cfg(test)]
pub(super) fn set_enabled(on: bool) {
    SWITCH.store(if on { 1 } else { 2 }, Ordering::Relaxed);
}

/// What `forward_tokens` and `sample_next` share about one set of logits.
#[derive(Debug, Default)]
pub(super) struct Slot {
    /// The `argmax` of the logits, `u32 [1]` on the device (made once, by whoever needs it first).
    token: Mutex<Option<Tensor>>,
    /// The read of [`Self::token`] that was started when the step was launched in greedy mode.
    pending: Mutex<Option<PendingVec<u32>>>,
    /// The value of the token, once the host has it.
    value: OnceLock<u32>,
    /// [`UNKNOWN`], [`GREEDY`] or [`SAMPLED`].
    mode: AtomicU8,
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Slot {
    /// The `argmax` of `logits` `[vocab]` on the device (computed on first use).
    pub(super) fn device_token(&self, logits: &Tensor) -> Result<Tensor, RewriteError> {
        let mut token = lock(&self.token);
        if let Some(t) = token.as_ref() {
            return Ok(t.clone());
        }
        let vocab = logits.elem_count();
        let t = logits
            .reshape((1, vocab))
            .and_then(|l| argmax_last_dim(&l))
            .and_then(|i| i.reshape(1))
            .map_err(backend_error)?;
        *token = Some(t.clone());
        Ok(t)
    }

    /// Starts the read of the token (without waiting), when it was not started already.
    pub(super) fn start_read(&self, logits: &Tensor) -> Result<(), RewriteError> {
        let token = self.device_token(logits)?;
        let mut pending = lock(&self.pending);
        if pending.is_none() && self.value.get().is_none() {
            *pending = Some(token.to_vec1_async::<u32>().map_err(backend_error)?);
        }
        Ok(())
    }

    /// The greedy token of `logits`: the value read before, else the read that was started when the
    /// step was launched, else the `argmax` computed and read now. Marks the logits as sampled
    /// greedily.
    pub(super) fn greedy_token(&self, logits: &Tensor) -> Result<u32, RewriteError> {
        self.mode.store(GREEDY, Ordering::Release);
        if let Some(&v) = self.value.get() {
            return Ok(v);
        }
        let pending = lock(&self.pending).take();
        let token = match pending {
            Some(p) => p.wait(),
            None => self
                .device_token(logits)?
                .to_vec1_async::<u32>()
                .and_then(PendingVec::wait),
        }
        .map_err(backend_error)?
        .first()
        .copied()
        .ok_or_else(|| RewriteError::Backend {
            backend: "candle",
            message: "the argmax of the logits is empty".into(),
        })?;
        Ok(*self.value.get_or_init(|| token))
    }

    /// Marks the logits as sampled from the distribution (no step is launched ahead for them).
    pub(super) fn mark_sampled(&self) {
        self.mode.store(SAMPLED, Ordering::Release);
    }

    /// Whether the host took the largest logit of these logits.
    pub(super) fn was_greedy(&self) -> bool {
        self.mode.load(Ordering::Acquire) == GREEDY
    }

    /// The token the host read, if it did.
    pub(super) fn value(&self) -> Option<u32> {
        self.value.get().copied()
    }
}

/// The last-position logits `[vocab_size]` of a step on the device, with the record that lets the
/// next step run ahead (see the module documentation). Dereferences to the tensor.
#[derive(Debug, Clone)]
pub struct CandleLogits {
    logits: Tensor,
    slot: Arc<Slot>,
}

impl CandleLogits {
    pub(super) fn new(logits: Tensor) -> Self {
        Self {
            logits,
            slot: Arc::new(Slot::default()),
        }
    }

    pub(super) fn slot(&self) -> &Arc<Slot> {
        &self.slot
    }

    pub(super) const fn tensor(&self) -> &Tensor {
        &self.logits
    }
}

impl Deref for CandleLogits {
    type Target = Tensor;

    fn deref(&self) -> &Tensor {
        &self.logits
    }
}

/// A step that was launched before the host asked for it.
#[derive(Debug)]
pub(super) struct Ahead {
    /// The logits whose `argmax` the step consumed.
    pub(super) source: Arc<Slot>,
    /// The step's own logits.
    pub(super) logits: CandleLogits,
    /// The number of cached positions before the step (to rewind to when the step is not wanted).
    pub(super) base: usize,
}
