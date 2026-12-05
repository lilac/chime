//! Who still needs which position of a KV arena.
//!
//! An arena lineage (a [`crate::kv::KvArena`] and the storages it grew into) hands out positions
//! of one device tensor. [`Positions`] counts the **holders** of every position, so that a position
//! is free exactly when nobody can read it any more, whatever else is alive:
//!
//! * the owner's cached prefix (`0..offset` of every [`crate::kv::KvArena`], clones included),
//! * a [`Lease`] on a run of positions (the prefix a beam handle was made from, the copy of a
//!   foreign context a step imported),
//! * a chain node (one position of the suffix of a beam, see `kv::ChainNode`),
//! * a [`Reservation`] (the positions of a step that has not decided yet whether it keeps its
//!   children).
//!
//! Every holder is an RAII value whose `Drop` releases its positions, so a hypothesis that the
//! beam search forgets gives its position back at once, *while other handles of the same arena are
//! alive*, and nothing is ever copied to get it back. [`Positions::alloc`] finds the lowest run of
//! free positions (first fit) for the rows of the next step, above a reserve that the owner keeps
//! for its own growth; only when none is left does the arena grow.
//!
//! The count of a position is a plain `u32` per position below the highest held one
//! (`window()`), so that the cost of the bookkeeping follows the live context, not the history of
//! the arena.

use std::{
    fmt,
    sync::{Arc, Mutex, MutexGuard, PoisonError, Weak},
};

/// Positions above the end of the owner's prefix that [`Positions::alloc`] leaves free as long as
/// room exists elsewhere: the owner's next appends (a longer left context) then land where no beam
/// has a position, and extend the prefix in place instead of moving to a fresh arena.
pub(super) const OWNER_RESERVE: usize = 16;

#[derive(Default)]
struct Counts {
    /// `refs[p]` holders of position `p`. No trailing zero: positions beyond the vector are free.
    refs: Vec<u32>,
    /// Every position below it is held (a search hint: it never exceeds the first free position).
    packed: usize,
    /// End of the owner's prefix as last published; beams look for room from there plus the
    /// reserve.
    owner_end: usize,
}

impl Counts {
    fn retain(&mut self, lo: usize, hi: usize) {
        if lo >= hi {
            return;
        }
        if self.refs.len() < hi {
            self.refs.resize(hi, 0);
        }
        for r in &mut self.refs[lo..hi] {
            *r = r.saturating_add(1);
        }
    }

    fn release(&mut self, lo: usize, hi: usize) {
        // A holder that gives back a position nobody holds is a bug (a double release); tests and
        // debug builds fail on it, a release build saturates because a destructor must not panic.
        debug_assert!(
            lo >= hi || hi <= self.refs.len(),
            "positions {lo}..{hi} released, the window is {}",
            self.refs.len()
        );
        let hi = hi.min(self.refs.len());
        if lo >= hi {
            return;
        }
        for r in &mut self.refs[lo..hi] {
            debug_assert!(
                *r > 0,
                "a position was released more often than it was held"
            );
            *r = r.saturating_sub(1);
        }
        while self.refs.last() == Some(&0) {
            self.refs.pop();
        }
        if self.refs.capacity() > 4096 && self.refs.len() < self.refs.capacity() / 4 {
            self.refs.shrink_to(self.refs.len() * 2);
        }
        self.packed = self.packed.min(lo).min(self.refs.len());
    }

    /// The start of the lowest run of `n` free positions at or above `from` that ends within
    /// `cap`.
    fn find_run(&mut self, n: usize, from: usize, cap: usize) -> Option<usize> {
        while self.packed < self.refs.len() && self.refs[self.packed] != 0 {
            self.packed += 1;
        }
        let mut start = from.max(self.packed);
        let mut at = start;
        while start.checked_add(n)? <= cap {
            // Positions beyond the vector are free, so a run that reaches its end is complete.
            if at - start >= n || at >= self.refs.len() {
                return Some(start);
            }
            if self.refs[at] == 0 {
                at += 1;
            } else {
                start = at + 1;
                at = start;
            }
        }
        None
    }
}

/// The holders of the positions of one arena lineage (see the [module docs](self)). Shared by an
/// arena, the storages it grew into, its handles and its steps; every operation takes the one lock
/// for a few dozen nanoseconds.
#[derive(Default)]
pub(super) struct Positions {
    counts: Mutex<Counts>,
    /// The newest lease of the owner's prefix: `to_beam_kv` called again for the same prefix hands
    /// it out again instead of counting the prefix once more.
    root: Mutex<Weak<Lease>>,
}

impl fmt::Debug for Positions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Positions")
            .field("window", &self.window())
            .field("held", &self.held())
            .finish()
    }
}

impl Positions {
    fn counts(&self) -> MutexGuard<'_, Counts> {
        // A panic while the lock was held leaves the counts consistent (every update is a single
        // pass over a slice): carry on.
        self.counts.lock().unwrap_or_else(PoisonError::into_inner)
    }

    /// One past the highest held position: positions at or above it are free, and every position
    /// anyone can read is below it. This is the attention window of a step.
    pub(super) fn window(&self) -> usize {
        self.counts().refs.len()
    }

    /// Number of positions with at least one holder.
    pub(super) fn held(&self) -> usize {
        self.counts().refs.iter().filter(|&&r| r > 0).count()
    }

    /// The holders of every position below the window (for tests).
    #[cfg(test)]
    pub(super) fn snapshot(&self) -> Vec<u32> {
        self.counts().refs.clone()
    }

    /// Adds a holder to every position of `lo..hi`.
    pub(super) fn retain(&self, lo: usize, hi: usize) {
        self.counts().retain(lo, hi);
    }

    /// Removes a holder from every position of `lo..hi`.
    pub(super) fn release(&self, lo: usize, hi: usize) {
        self.counts().release(lo, hi);
    }

    /// Whether nobody holds any position of `lo..hi`.
    pub(super) fn is_free(&self, lo: usize, hi: usize) -> bool {
        let c = self.counts();
        c.refs
            .get(lo..hi.min(c.refs.len()))
            .is_none_or(|run| run.iter().all(|&r| r == 0))
    }

    /// Publishes where the owner's prefix ends now (where its next appends go).
    pub(super) fn set_owner_end(&self, end: usize) {
        self.counts().owner_end = end;
    }

    /// Holds `n` consecutive free positions that end within `cap` and returns the first: the
    /// lowest such run above the owner's reserve, else the lowest anywhere, `None` when the
    /// arena has to grow.
    pub(super) fn alloc(&self, n: usize, cap: usize) -> Option<usize> {
        let mut c = self.counts();
        let above_reserve = c.owner_end.saturating_add(OWNER_RESERVE);
        let start = c
            .find_run(n, above_reserve, cap)
            .or_else(|| c.find_run(n, 0, cap))?;
        c.retain(start, start + n);
        Some(start)
    }

    /// The lease of the owner's prefix `0..hi` (`None` for an empty prefix): the newest one while
    /// it is alive, else a new one.
    pub(super) fn root_lease(self: &Arc<Self>, hi: usize) -> Option<Arc<Lease>> {
        if hi == 0 {
            return None;
        }
        let mut root = self.root.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(lease) = root.upgrade()
            && lease.hi == hi
        {
            return Some(lease);
        }
        self.retain(0, hi);
        let lease = Lease::adopt(self, 0, hi);
        *root = Arc::downgrade(&lease);
        Some(lease)
    }
}

/// A hold on the positions `lo..hi` that ends with the last clone of the `Arc`.
#[derive(Debug)]
pub(super) struct Lease {
    positions: Arc<Positions>,
    lo: usize,
    hi: usize,
}

impl Lease {
    /// A lease that takes over one hold on every position of `lo..hi`, which the caller has
    /// already added (the lease releases it when dropped).
    pub(super) fn adopt(positions: &Arc<Positions>, lo: usize, hi: usize) -> Arc<Self> {
        Arc::new(Self {
            positions: Arc::clone(positions),
            lo,
            hi,
        })
    }
}

impl Drop for Lease {
    fn drop(&mut self) {
        self.positions.release(self.lo, self.hi);
    }
}

/// The positions `lo..hi` held for a step in flight: released when the step ends without keeping
/// its children (or is dropped), handed over to the children's leases and chain nodes otherwise.
#[derive(Debug)]
pub(super) struct Reservation {
    positions: Arc<Positions>,
    lo: usize,
    hi: usize,
    armed: bool,
}

impl Reservation {
    /// A reservation of positions that the caller has already added a hold on.
    pub(super) fn new(positions: &Arc<Positions>, lo: usize, hi: usize) -> Self {
        Self {
            positions: Arc::clone(positions),
            lo,
            hi,
            armed: true,
        }
    }

    /// The holds now belong to someone else: dropping the reservation releases nothing.
    pub(super) const fn hand_over(&mut self) {
        self.armed = false;
    }
}

impl Drop for Reservation {
    fn drop(&mut self) {
        if self.armed {
            self.positions.release(self.lo, self.hi);
        }
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    fn positions() -> Arc<Positions> {
        Arc::new(Positions::default())
    }

    #[test]
    fn a_run_is_the_lowest_free_one_above_the_owner_reserve() {
        let p = positions();
        p.set_owner_end(4);
        p.retain(0, 4); // the owner's prefix
        let base = 4 + OWNER_RESERVE;
        // above the reserve
        assert_eq!(p.alloc(8, 1000), Some(base));
        assert_eq!(p.alloc(8, 1000), Some(base + 8));
        assert_eq!(p.window(), base + 16);
        // a hole above the reserve is reused, the lowest one first
        p.release(base, base + 4);
        assert_eq!(p.alloc(4, 1000), Some(base));
        p.release(base + 8, base + 16);
        assert_eq!(
            p.window(),
            base + 8,
            "the window shrinks with the highest holder"
        );
        // a run of 5 does not fit the hole of 4 positions (the rest of that run is still held):
        // it goes above everything
        p.release(base, base + 4);
        assert_eq!(p.alloc(5, 1000), Some(base + 8));
        assert_eq!(p.alloc(5, 1000), Some(base + 13));
    }

    #[test]
    fn the_reserve_is_given_up_before_the_arena_grows() {
        let p = positions();
        p.set_owner_end(4);
        p.retain(0, 4);
        // the arena of 24 positions has no room above the reserve: take the one below it
        assert_eq!(p.alloc(8, 24), Some(4));
        assert_eq!(p.alloc(8, 24), Some(12));
        // 4 positions left, 5 do not fit: the caller grows the arena
        assert_eq!(p.alloc(5, 24), None);
        assert_eq!(p.alloc(4, 24), Some(20));
        assert_eq!(p.alloc(1, 24), None);
        assert_eq!(p.window(), 24);
        assert_eq!(p.held(), 24);
    }

    #[test]
    fn counts_add_up_and_release_in_any_order() {
        let p = positions();
        p.retain(2, 6);
        p.retain(4, 8);
        assert_eq!(p.held(), 6);
        assert!(p.is_free(0, 2) && p.is_free(8, 100));
        assert!(!p.is_free(0, 3) && !p.is_free(7, 9));
        p.release(2, 6);
        assert_eq!((p.held(), p.window()), (4, 8));
        assert!(p.is_free(2, 4) && !p.is_free(4, 5));
        p.release(4, 8);
        assert_eq!((p.held(), p.window()), (0, 0));
        // empty and reversed ranges change nothing
        p.retain(5, 5);
        p.retain(7, 3);
        p.release(7, 3);
        assert_eq!(p.window(), 0);
        assert!(p.is_free(9, 3));
    }

    #[test]
    fn leases_reservations_and_the_root_lease_release_what_they_hold() {
        let p = positions();
        let first = p.root_lease(10).unwrap();
        assert_eq!((p.held(), first.lo, first.hi), (10, 0, 10));
        // the same prefix again: the same lease, nothing counted twice
        let again = p.root_lease(10).unwrap();
        assert!(Arc::ptr_eq(&first, &again));
        assert_eq!(p.held(), 10);
        // another prefix while the first is alive: a second hold on 0..6, none on the rest
        let shorter = p.root_lease(6).unwrap();
        drop((first, again));
        assert_eq!(p.held(), 6);
        assert!(p.root_lease(0).is_none());
        drop(shorter);
        assert_eq!(p.window(), 0);

        let start = p.alloc(3, 100).unwrap();
        let mut reservation = Reservation::new(&p, start, start + 3);
        assert_eq!(p.held(), 3);
        drop(reservation);
        assert_eq!(
            p.held(),
            0,
            "a reservation that was not handed over releases"
        );
        let start = p.alloc(3, 100).unwrap();
        reservation = Reservation::new(&p, start, start + 3);
        let lease = Lease::adopt(&p, start, start + 3);
        reservation.hand_over();
        drop(reservation);
        assert_eq!(p.held(), 3, "handed over: the lease holds them");
        drop(lease);
        assert_eq!(p.held(), 0);
    }

    #[test]
    fn a_long_window_shrinks_its_memory_when_it_empties() {
        let p = positions();
        p.retain(0, 100_000);
        assert_eq!(p.window(), 100_000);
        p.release(0, 100_000);
        assert_eq!(p.window(), 0);
        assert!(p.counts().refs.capacity() < 100_000);
        assert_eq!(p.alloc(1, usize::MAX), Some(OWNER_RESERVE));
    }

    #[test]
    fn find_run_never_overflows() {
        let p = positions();
        assert_eq!(p.alloc(usize::MAX, 10), None);
        assert_eq!(p.alloc(usize::MAX - 5, 10), None);
        p.set_owner_end(usize::MAX);
        assert_eq!(p.alloc(3, 10), Some(0));
        assert_eq!(p.alloc(0, 10), Some(3));
    }
}
