//! The tests' hook on the polls of the cancellation flag (`decoder::cancelled`): counts the polls
//! that this thread makes and raises a flag at the one that a test names (the polls of a decode
//! all happen on the thread that calls it), so that a cancellation is tested at every step index of
//! a decode and not at the moment when a sleeping thread happens to wake up.

use std::{
    cell::RefCell,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

struct Hook {
    /// The poll (counted from 0) before which `generation` is raised, if any.
    raise_at: Option<usize>,
    polls: usize,
    generation: Arc<AtomicU64>,
}

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Counts the polls of this thread from now on and, at poll number `raise_at`, stores 2 into
/// `generation` before the poll reads it (a `PreviewCancel` that expects 1 is then cancelled).
/// Removed when the guard is dropped.
pub(super) fn install(raise_at: Option<usize>, generation: &Arc<AtomicU64>) -> Guard {
    HOOK.with(|hook| {
        *hook.borrow_mut() = Some(Hook {
            raise_at,
            polls: 0,
            generation: Arc::clone(generation),
        });
    });
    Guard
}

/// The polls that this thread has made since [`install`].
pub(super) fn polls() -> usize {
    HOOK.with(|hook| hook.borrow().as_ref().map_or(0, |h| h.polls))
}

/// The hook of this thread, until it is dropped.
pub(super) struct Guard;

impl Drop for Guard {
    fn drop(&mut self) {
        HOOK.with(|hook| *hook.borrow_mut() = None);
    }
}

/// Called by every poll of the loops.
pub(super) fn before_poll() {
    HOOK.with(|hook| {
        if let Some(h) = hook.borrow_mut().as_mut() {
            if h.raise_at == Some(h.polls) {
                h.generation.store(2, Ordering::Release);
            }
            h.polls += 1;
        }
    });
}
