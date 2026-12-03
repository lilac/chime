//! KV caches (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `KvArena` (per-layer preallocated K/V, `append_rows`, `truncate`, `offset`)
//! and `BeamKvHandle` (reference-counted views whose `Clone` is a refcount bump). Beams of
//! different lengths are representable without a concatenation per step.
