//! Candle per-request KV cache (ownership: WS-R).
//!
//! One request owns one [`KvArena`] of the kit: a single preallocated
//! `[2 * layers, n_kv, capacity, head_dim]` device buffer in which every layer appends its new keys
//! and values in place (the fork's `kv_append_rows`), so a token costs two small dispatches per
//! layer and never a concatenation of the cache (`ChunkedKvCache::update_and_fetch` of the MLX
//! engine). The arena is created at the first forward, when the prompt length is known, and grows
//! by doubling (one copy of the cached prefix) if a long generation outgrows it.

use std::sync::Arc;

use chime_candle::{
    device::{Device, Result},
    kv::{KvArena, KvShape},
};

use super::ahead::{Ahead, Slot};

/// Positions reserved beyond the prompt when the arena is created (224 KiB each with the 28 layers
/// of Qwen3-1.7B in `f32`): most rewrites are a few dozen tokens, so growth is the exception.
const HEADROOM: usize = 128;

/// Candle per-request KV cache.
#[derive(Debug, Default)]
pub struct CandleKv {
    arena: Option<KvArena>,
    /// What the host did with the logits of the last `forward_tokens` (see `ahead.rs`).
    pub(super) last: Option<Arc<Slot>>,
    /// The step that was launched ahead of the host, which its keys and values are in `arena` for.
    pub(super) ahead: Option<Ahead>,
    /// Test support: the step runs ahead on a device that has no overlap to gain from it (the
    /// CPU), so that the protocol of `ahead.rs` is tested where no GPU exists.
    #[cfg(test)]
    pub(super) force_ahead: bool,
}

impl CandleKv {
    /// Number of cached positions the host knows of (the `RoPE` offset of the next token): the
    /// step that runs ahead of it is not counted.
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.arena
            .as_ref()
            .map_or(0, KvArena::offset)
            .saturating_sub(usize::from(self.ahead.is_some()))
    }

    /// Number of positions cached on the device (the step that runs ahead included).
    pub(super) fn offset(&self) -> usize {
        self.arena.as_ref().map_or(0, KvArena::offset)
    }

    /// Rewinds the cache to `keep` positions (host bookkeeping: the positions beyond are
    /// overwritten by the next step).
    ///
    /// # Errors
    ///
    /// Never fails today (the kit's `truncate` keeps its `Result`).
    pub(super) fn rewind(&mut self, keep: usize) -> Result<()> {
        match &mut self.arena {
            Some(arena) => arena.truncate(keep),
            None => Ok(()),
        }
    }

    /// Whether nothing is cached yet.
    #[cfg(test)]
    pub(super) fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The arena, created for `shape` on `device` with room for `first_chunk` plus [`HEADROOM`]
    /// positions when this is the first call.
    ///
    /// # Errors
    ///
    /// Fails when the device cannot allocate the arena.
    pub(super) fn arena_mut(
        &mut self,
        shape: KvShape,
        first_chunk: usize,
        device: &Device,
    ) -> Result<&mut KvArena> {
        match &mut self.arena {
            Some(arena) => Ok(arena),
            empty => Ok(empty.insert(KvArena::new(shape, first_chunk + HEADROOM, device)?)),
        }
    }
}
