//! Lock-free runtime diagnostic counters for keyboard delivery, anti-jitter freeze windows,
//! commit-time Route A flushing, and Tier-2 display verification (`clade:RFC-64` M0.7).

use std::sync::atomic::{AtomicU64, Ordering};

use serde::{Deserialize, Serialize};

/// Serializable point-in-time snapshot of [`RuntimeCounters`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct RuntimeCountersSnapshot {
    /// Number of times `apply_anti_jitter_freeze_window` actually locked Top-5 slots and prevented
    /// a newly ranked Top-1 candidate from taking Slot #1.
    pub freeze_window_triggered: u64,
    /// Number of times a Route A or Tier-2 update was exempted from freezing because the user had
    /// not touched the candidate bar.
    pub freeze_window_exempted: u64,
    /// Number of Space/punctuation commits where a same-generation Route A job was still pending
    /// but the legacy `<= 80 ms` elapsed rule skipped flushing and committed the Stage-1
    /// placeholder directly.
    pub commit_stage1_under_80ms_rule: u64,
    /// Number of commits that flushed a pending Route A job and applied its neural candidates.
    pub commit_route_a_flushed: u64,
    /// Number of commits that attempted to flush a pending Route A job but timed out and fell back
    /// to the displayed Stage-1 candidate.
    pub commit_route_a_timeout: u64,
    /// Number of commits where Route A had already been applied before commit.
    pub commit_route_a_ready: u64,
    /// Number of commits where no Route A job was pending (e.g. pure Stage-1/English/numeric).
    pub commit_stage1_only: u64,
    /// Number of asynchronous Tier-1 Route A results applied to an active session.
    pub route_a_delivered: u64,
    /// Number of times Tier-2 reranking changed the Top-1 candidate on the worker thread.
    pub tier2_changed_top1: u64,
    /// Number of Tier-2 updates actually applied to the session's visible candidate list.
    pub tier2_displayed: u64,
    /// Number of Tier-2 updates dropped because the session generation had already moved on or the
    /// user had interacted with the candidate bar.
    pub tier2_dropped_stale: u64,
    /// Number of Tier-2 updates whose new Top-1 was blocked by the anti-jitter freeze window.
    pub tier2_dropped_frozen: u64,
}

/// Lock-free runtime counter bank owned by [`crate::ChimeEngine`].
#[derive(Debug, Default)]
pub struct RuntimeCounters {
    freeze_window_triggered: AtomicU64,
    freeze_window_exempted: AtomicU64,
    commit_stage1_under_80ms_rule: AtomicU64,
    commit_route_a_flushed: AtomicU64,
    commit_route_a_timeout: AtomicU64,
    commit_route_a_ready: AtomicU64,
    commit_stage1_only: AtomicU64,
    route_a_delivered: AtomicU64,
    tier2_displayed: AtomicU64,
    tier2_dropped_stale: AtomicU64,
    tier2_dropped_frozen: AtomicU64,
}

impl RuntimeCounters {
    /// Increments `freeze_window_triggered`.
    pub fn inc_freeze_triggered(&self) {
        self.freeze_window_triggered.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `freeze_window_exempted`.
    pub fn inc_freeze_exempted(&self) {
        self.freeze_window_exempted.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `commit_stage1_under_80ms_rule`.
    pub fn inc_commit_stage1_under_80ms(&self) {
        self.commit_stage1_under_80ms_rule
            .fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `commit_route_a_flushed`.
    pub fn inc_commit_route_a_flushed(&self) {
        self.commit_route_a_flushed.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `commit_route_a_timeout`.
    pub fn inc_commit_route_a_timeout(&self) {
        self.commit_route_a_timeout.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `commit_route_a_ready`.
    pub fn inc_commit_route_a_ready(&self) {
        self.commit_route_a_ready.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `commit_stage1_only`.
    pub fn inc_commit_stage1_only(&self) {
        self.commit_stage1_only.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `route_a_delivered`.
    pub fn inc_route_a_delivered(&self) {
        self.route_a_delivered.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `tier2_displayed`.
    pub fn inc_tier2_displayed(&self) {
        self.tier2_displayed.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `tier2_dropped_stale`.
    pub fn inc_tier2_dropped_stale(&self) {
        self.tier2_dropped_stale.fetch_add(1, Ordering::Relaxed);
    }

    /// Increments `tier2_dropped_frozen`.
    pub fn inc_tier2_dropped_frozen(&self) {
        self.tier2_dropped_frozen.fetch_add(1, Ordering::Relaxed);
    }

    /// Captures a snapshot, combining engine-side counts with the worker's `tier2_changed_top1`.
    #[must_use]
    pub fn snapshot(&self, tier2_changed_top1: u64) -> RuntimeCountersSnapshot {
        RuntimeCountersSnapshot {
            freeze_window_triggered: self.freeze_window_triggered.load(Ordering::Relaxed),
            freeze_window_exempted: self.freeze_window_exempted.load(Ordering::Relaxed),
            commit_stage1_under_80ms_rule: self
                .commit_stage1_under_80ms_rule
                .load(Ordering::Relaxed),
            commit_route_a_flushed: self.commit_route_a_flushed.load(Ordering::Relaxed),
            commit_route_a_timeout: self.commit_route_a_timeout.load(Ordering::Relaxed),
            commit_route_a_ready: self.commit_route_a_ready.load(Ordering::Relaxed),
            commit_stage1_only: self.commit_stage1_only.load(Ordering::Relaxed),
            route_a_delivered: self.route_a_delivered.load(Ordering::Relaxed),
            tier2_changed_top1,
            tier2_displayed: self.tier2_displayed.load(Ordering::Relaxed),
            tier2_dropped_stale: self.tier2_dropped_stale.load(Ordering::Relaxed),
            tier2_dropped_frozen: self.tier2_dropped_frozen.load(Ordering::Relaxed),
        }
    }

    /// Resets all engine-side counters to zero.
    pub fn reset(&self) {
        self.freeze_window_triggered.store(0, Ordering::Relaxed);
        self.freeze_window_exempted.store(0, Ordering::Relaxed);
        self.commit_stage1_under_80ms_rule
            .store(0, Ordering::Relaxed);
        self.commit_route_a_flushed.store(0, Ordering::Relaxed);
        self.commit_route_a_timeout.store(0, Ordering::Relaxed);
        self.commit_route_a_ready.store(0, Ordering::Relaxed);
        self.commit_stage1_only.store(0, Ordering::Relaxed);
        self.route_a_delivered.store(0, Ordering::Relaxed);
        self.tier2_displayed.store(0, Ordering::Relaxed);
        self.tier2_dropped_stale.store(0, Ordering::Relaxed);
        self.tier2_dropped_frozen.store(0, Ordering::Relaxed);
    }
}
