//! KV storage for the candle engines: a preallocated arena per sequence, cheap beam handles, and
//! the ragged step that advances many beams in one pass (the analogue of
//! `chime_mlx::ChunkedKvCache`, `MlxPrefixCache` KV and `MlxBeamKv`).
//!
//! # Why not the MLX layout
//!
//! The real engine builds, for every beam step, per-layer `[B, n_kv, max_len + 1, head_dim]` copies
//! of all parents (`concatenate`, zero-padded to the longest parent) and slices child caches out of
//! them: `concatenate_gpu` + `copy_gpu_inplace` are ~28% / ~18% of `step_beams_gather_lps_inner`
//! (PLAN 5c). This module never concatenates and never copies a parent:
//!
//! * **One arena per prefix.** [`KvArena`] owns one `[2 * layers, n_kv, capacity, head_dim]` device
//!   tensor (all layers and both K and V in one buffer; one allocation, one-dispatch copies). A
//!   position is **never overwritten while anyone can still see it** (see "Who holds which
//!   position" below). Appending is one `kv_append_rows` dispatch per layer and tensor (the fork's
//!   in-place kernel; no `concatenate`, no growth copy per step).
//! * **Beams are handles.** A [`BeamKvHandle`] is `(arena, visible prefix range, persistent chain
//!   of the positions it owns)`: cloning it is three reference-count bumps, creating a child is one
//!   chain node; **forking a beam copies nothing**, siblings share the parent's prefix *and*
//!   suffix. Handles are immutable values: a step never mutates its parents, children stay valid
//!   after their parents are dropped.
//! * **A step is a tree-attention pass.** [`RaggedStep`] advances the `B` rows of a step over the
//!   shared arena and tells the attention which arena positions each row sees (a plan built once
//!   per step, see `attn::RaggedPlan`): ragged lengths need no padding, and the `B` new key/value
//!   rows are written in one append per layer. Candidate scoring uses the same pass with an
//!   explicit tree (`RowParent::Row`), so `N` candidate tokens are `N` rows, not a padded `[B,
//!   L_max]` rectangle.
//! * **The attention reads only what a row sees.** The plan lists, per row, the shared prefix run
//!   and the row's own positions, in any order and anywhere in the arena; the fork's ragged decode
//!   kernel reads exactly those (the dense `[rows, window]` mask of the composed attention is only
//!   built when the composed code runs), so the cost of a step follows the length of its rows, not
//!   the size of the arena, and nothing is ever copied: this is the zero-copy "tree" design of the
//!   decode-step spike with the purpose-built kernel that the spike's bound asks for. Through
//!   [`RaggedStep::layer`] the whole attention of a layer (q / k norm, rotation, cache write and
//!   attention) is one dispatch.
//!
//! One step at a time: a [`RaggedStep`] or a [`CachedStep`] claims the arena from planning to
//! `finish` / `commit` / drop, because every step allocates its positions from the same free
//! list. A second ragged step planned meanwhile is an error (not a silent overlap); the owner's
//! `begin` moves to a copy-on-write storage instead.
//!
//! The representation is private behind the handle types so that a paged / block-table layout can
//! replace it without touching the engines.
//!
//! # Who holds which position
//!
//! Every position of an arena has **holders**, counted exactly (`kv_positions.rs`): the owner's
//! cached prefix (`0..offset()`, once per [`KvArena`] and clone), the lease that a handle keeps on
//! the prefix range it was made from (shared by all its descendants), and the chain node of every
//! position a beam wrote. Each holder is a value with a destructor, so a position is free again
//! when the last handle that can read it is dropped, **while other handles of the same arena are
//! alive** and without copying anything. The replay cache of a beam search keeps the handles of
//! the last decode alive while the next one runs, so "no handle is alive" never happens; the arena
//! nevertheless stays as large as the hypotheses that are alive, not as the history of all the
//! decodes.
//!
//! The rows of a step get the lowest run of consecutive free positions above a reserve
//! (a reserve of 16 positions above the end of the owner's prefix, which the owner keeps for its
//! own growth), else the lowest anywhere, and the arena grows only when there is none.
//! [`KvArena::window`] (one past the highest held position, the `kv_len` of the plan of a step)
//! therefore follows the live context; only the composed attention, which reads a dense mask over
//! the whole window, pays for it.
//!
//! # Copy-on-write
//!
//! Handles keep the arena alive through a reference count. The owner ([`KvArena`], i.e. the
//! prefix cache) writes in place whenever nobody can see the positions it writes: extending the
//! prefix, truncating (always in place: nothing is copied) and appending over the rewound tail
//! are in place unless a handle or a clone still sees one of the positions to write; then the
//! owner moves to a fresh storage holding a copy of its prefix and the handles keep the old one.
//! Handles of different arenas can be mixed in one step (a parent of a foreign arena is imported
//! into the step's arena once; an empty one has nothing to import), so a step is always correct,
//! never a silent `continue`.
//!
//! # Empty prefixes and steps
//!
//! A prefix of no token is a valid root (`ensure_prefix_cached([])`): a step from it sees only its
//! own token, in the arena of the root or mixed with other lineages. A step of no token
//! (`begin(0)`) appends and attends nothing. Neither case panics on any device: the kernels that
//! panic on Metal when they run on zero positions (a gather, a cast) are never given any, see the
//! empty-tensor notes of [`crate::device`].
//!
//! # Growth
//!
//! A step that finds no run of free positions grows the arena into a new, larger storage that
//! holds a copy of every position below the window; the old storage forwards to it, so every
//! existing handle keeps working at the same positions and the owner adopts the new storage
//! before its next mutation. With the positions of dead beams reclaimed one by one, a session
//! reaches its size in the first decodes and stays there.
//!
//! # No host synchronization
//!
//! Nothing in this module reads a device tensor back: planning is host bookkeeping plus one small
//! upload per step (positions, the append offset and the key plan).

use std::{
    fmt,
    sync::{
        Arc, OnceLock,
        atomic::{AtomicBool, Ordering},
    },
};

use candle_nn::{attention::RaggedKeys, kv_cache::kv_append_rows};

use crate::{
    attn::{LayerAttend, Mask, RaggedPlan, RawQkv, RowKeys, sdpa, sdpa_ragged},
    device::{DType, Device, Error, Result, Tensor},
    ops::{fused_attention, qk_rope_append},
};

#[path = "kv_positions.rs"]
mod positions;

use positions::{Lease, Positions, Reservation};

/// Extra positions a grown arena gets beyond what the growing step needs.
const GROW_HEADROOM: usize = 64;

/// Largest KV arena the kit allocates, in bytes (`2 * layers * n_kv * capacity * head_dim` elements
/// of the arena dtype). Real arenas are far smaller (a 28-layer, 8-head, 128-dim F16 arena of 8192
/// positions is 0.9 GiB); a request above the limit is an error, because the CPU allocator aborts
/// the whole process on a request of terabytes instead of returning one.
pub const MAX_ARENA_BYTES: u64 = 16 << 30;

/// Most rows one [`RaggedStep`] may have (beam rows, or the rows of all candidates of a pass).
pub const MAX_STEP_ROWS: usize = crate::device::MAX_ROWS;

/// Bytes of one position of an arena of `shape` (keys and values of every layer); saturates.
fn bytes_per_position(shape: &KvShape) -> u64 {
    let n = |v: usize| u64::try_from(v).unwrap_or(u64::MAX);
    n(shape.layers)
        .saturating_mul(2)
        .saturating_mul(n(shape.n_kv))
        .saturating_mul(n(shape.head_dim))
        .saturating_mul(n(shape.dtype.size_in_bytes()))
}

/// The largest capacity, in positions, an arena of `shape` may have: within [`MAX_ARENA_BYTES`]
/// and addressable by the 32-bit positions the kernels use. Zero for a geometry whose single
/// position is already beyond the limit.
fn max_capacity(shape: &KvShape) -> usize {
    let by_bytes = MAX_ARENA_BYTES / bytes_per_position(shape).max(1);
    usize::try_from(by_bytes.min(u64::from(u32::MAX))).unwrap_or(usize::MAX)
}

/// The error of a request for `needed` positions where `max` is the limit.
fn limit_error(shape: &KvShape, needed: usize, max: usize) -> Error {
    Error::Msg(format!(
        "kv arena: {needed} positions of {shape:?} exceed the limit of {max} positions \
         ({MAX_ARENA_BYTES} bytes and 32-bit positions)"
    ))
}

/// The capacity an arena of `shape` holding room for `current` positions grows to when a step
/// needs `needed`: double, with headroom, never above the limit.
fn grown_capacity(shape: &KvShape, current: usize, needed: usize) -> Result<usize> {
    let max = max_capacity(shape);
    if needed > max {
        return Err(limit_error(shape, needed, max));
    }
    Ok(current
        .saturating_mul(2)
        .max(needed.saturating_add(GROW_HEADROOM))
        .min(max))
}

/// Geometry of a KV arena.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvShape {
    /// Number of transformer layers sharing the arena.
    pub layers: usize,
    /// Number of key/value heads.
    pub n_kv: usize,
    /// Head dimension.
    pub head_dim: usize,
    /// Element type of the cached keys and values (the activation dtype).
    pub dtype: DType,
}

/// The device storage behind arenas and handles. Shared through `Arc`; the tensors are mutated
/// in place by `kv_append_rows` (only at positions nobody can see yet), everything else is
/// immutable or atomic.
struct ArenaStorage {
    shape: KvShape,
    cap: usize,
    device: Device,
    /// `[2 * layers, n_kv, cap, head_dim]`: index `2 * l` holds the keys of layer `l`, `2 * l + 1`
    /// its values (so that one dispatch copies every layer).
    data: Tensor,
    /// `[1, n_kv, cap, head_dim]` views of the keys of every layer.
    keys: Vec<Tensor>,
    /// The same for the values.
    values: Vec<Tensor>,
    /// Who still needs which position (see `kv_positions.rs`); shared by a storage and the
    /// storages it grew into, which are one lineage as far as positions go.
    positions: Arc<Positions>,
    /// Set while a step is in flight (see [`Claim`]); shared like `positions`.
    claimed: Arc<AtomicBool>,
    /// Set when a step needed more room: the storage that holds a copy of every position below
    /// the window and carries on (the positions of this storage stay valid in it).
    grown: OnceLock<Arc<ArenaStorage>>,
}

impl fmt::Debug for ArenaStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ArenaStorage")
            .field("shape", &self.shape)
            .field("cap", &self.cap)
            .field("positions", &self.positions)
            .field("grown", &self.grown.get().is_some())
            .finish_non_exhaustive()
    }
}

impl ArenaStorage {
    /// A zero-initialized storage of `cap` positions.
    fn new(shape: KvShape, cap: usize, device: &Device) -> Result<Arc<Self>> {
        Self::build(shape, cap, device).map(Arc::new)
    }

    fn build(shape: KvShape, cap: usize, device: &Device) -> Result<Self> {
        if shape.layers == 0 || shape.n_kv == 0 || shape.head_dim == 0 || cap == 0 {
            return Err(Error::Msg(format!(
                "kv arena: empty geometry {shape:?} x {cap}"
            )));
        }
        let max = max_capacity(&shape);
        if cap > max {
            return Err(limit_error(&shape, cap, max));
        }
        // `cap <= max` bounds the whole product by `MAX_ARENA_BYTES`; the tensor count of the
        // fused buffer is the one factor not yet checked against `usize`.
        let tensors = shape
            .layers
            .checked_mul(2)
            .ok_or_else(|| limit_error(&shape, cap, max))?;
        let data = Tensor::zeros(
            (tensors, shape.n_kv, cap, shape.head_dim),
            shape.dtype,
            device,
        )?;
        let view = |i: usize| data.narrow(0, i, 1);
        let keys = (0..shape.layers)
            .map(|l| view(2 * l))
            .collect::<Result<Vec<_>>>()?;
        let values = (0..shape.layers)
            .map(|l| view(2 * l + 1))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            shape,
            cap,
            device: device.clone(),
            data,
            keys,
            values,
            positions: Arc::new(Positions::default()),
            claimed: Arc::new(AtomicBool::new(false)),
            grown: OnceLock::new(),
        })
    }

    /// The storage that carries on after growth (follows the forwarding pointers).
    fn resolve(self: &Arc<Self>) -> Arc<Self> {
        let mut cur = Arc::clone(self);
        while let Some(next) = cur.grown.get() {
            cur = Arc::clone(next);
        }
        cur
    }

    /// Copies positions `0..len` of every layer of `src` to the same positions of `self` (one
    /// dispatch for all layers and both tensors).
    fn copy_prefix_from(&self, src: &Self, len: usize) -> Result<()> {
        if len == 0 {
            // Nothing to copy. Defensive and not observable by a test: the fork's
            // `kv_append_rows` also accepts no row.
            return Ok(());
        }
        if src.shape != self.shape || len > self.cap || len > src.cap {
            return Err(Error::Msg(format!(
                "kv arena: cannot copy {len} positions between {:?}x{} and {:?}x{}",
                src.shape, src.cap, self.shape, self.cap
            )));
        }
        let zeros = Tensor::zeros(2 * self.shape.layers, DType::U32, &self.device)?;
        kv_append_rows(&self.data, &src.data.narrow(2, 0, len)?, &zeros)
    }

    /// A new storage of at least `cap` positions holding a copy of positions `0..len` of `self`.
    /// A grown successor (`successor`) continues the lineage and shares its position accounting
    /// and its in-flight flag; a copy-on-write fork of the owner starts an independent lineage
    /// (nobody holds a position of it yet).
    fn fork(&self, len: usize, cap: usize, successor: bool) -> Result<Arc<Self>> {
        let mut new = Self::build(self.shape, cap.max(len).max(1), &self.device)?;
        if successor {
            new.claimed = Arc::clone(&self.claimed);
            new.positions = Arc::clone(&self.positions);
        }
        new.copy_prefix_from(self, len)?;
        Ok(Arc::new(new))
    }

    /// Returns `self` or, when `needed` positions do not fit, the grown successor (created and
    /// registered as the forwarding target on first use). The successor holds a copy of every
    /// position below the window, at the same positions, so every existing handle keeps working.
    fn with_room(self: &Arc<Self>, needed: usize) -> Result<Arc<Self>> {
        let cur = self.resolve();
        if needed <= cur.cap {
            return Ok(cur);
        }
        let cap = grown_capacity(&cur.shape, cur.cap, needed)?;
        let new = cur.fork(cur.positions.window(), cap, true)?;
        // Single-threaded owner: nobody else can have set it since `resolve`.
        let _ = cur.grown.set(Arc::clone(&new));
        Ok(cur.grown.get().map_or(new, Arc::clone))
    }

    /// Holds `n` consecutive free positions (growing the lineage when it has none): the storage to
    /// use, which may be a grown successor of `self`, and the first position.
    fn allocate(self: &Arc<Self>, n: usize) -> Result<(Arc<Self>, usize)> {
        let mut cur = self.resolve();
        if let Some(start) = cur.positions.alloc(n, cur.cap) {
            return Ok((cur, start));
        }
        let needed = cur
            .positions
            .window()
            .checked_add(n)
            .ok_or_else(|| Error::Msg("kv arena: the positions overflow".into()))?;
        cur = cur.with_room(needed)?;
        // Room for `window + n` positions: a run at the end of the window always fits.
        let start = cur
            .positions
            .alloc(n, cur.cap)
            .ok_or_else(|| Error::Msg("kv arena: no room for the step after growing".into()))?;
        Ok((cur, start))
    }

    fn check_layer(&self, layer: usize) -> Result<()> {
        if layer >= self.shape.layers {
            return Err(Error::Msg(format!(
                "kv arena: layer {layer} of {}",
                self.shape.layers
            )));
        }
        Ok(())
    }

    /// Checks the `[1, n_kv, rows, head_dim]` shape of new keys or values.
    fn check_new(&self, t: &Tensor, rows: usize, what: &str) -> Result<()> {
        if t.dims() != [1, self.shape.n_kv, rows, self.shape.head_dim]
            || t.dtype() != self.shape.dtype
        {
            return Err(Error::Msg(format!(
                "kv arena: new {what} {:?} {:?}, expected [1, {}, {rows}, {}] {:?}",
                t.shape(),
                t.dtype(),
                self.shape.n_kv,
                self.shape.head_dim,
                self.shape.dtype
            )));
        }
        Ok(())
    }

    /// Appends `k`, `v` (`[1, n_kv, rows, head_dim]`) of `layer` at the position in `offsets`.
    fn append(
        &self,
        layer: usize,
        offsets: &Tensor,
        rows: usize,
        k: &Tensor,
        v: &Tensor,
    ) -> Result<()> {
        self.check_layer(layer)?;
        self.check_new(k, rows, "keys")?;
        self.check_new(v, rows, "values")?;
        if rows == 0 {
            // A step of no tokens writes nothing. Defensive and not observable by a test: the
            // fork's `kv_append_rows` also accepts no row.
            return Ok(());
        }
        kv_append_rows(&self.keys[layer], k, offsets)?;
        kv_append_rows(&self.values[layer], v, offsets)
    }
}

/// The claim of the step in flight on an arena lineage (RAII): every step allocates its positions
/// from the one free list, and the owner appends at the end of its prefix, so two steps in flight
/// would overwrite each other. Released when the step is finished, committed or dropped.
#[derive(Debug)]
struct Claim(Arc<AtomicBool>);

impl Claim {
    /// Claims the lineage of `storage`; `None` when a step is already in flight on it.
    fn try_new(storage: &ArenaStorage) -> Option<Self> {
        storage
            .claimed
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .ok()
            .map(|_| Self(Arc::clone(&storage.claimed)))
    }

    fn busy() -> Error {
        Error::Msg(
            "kv arena: another step is in flight on this arena: finish, commit or drop it first"
                .into(),
        )
    }
}

impl Drop for Claim {
    fn drop(&mut self) {
        self.0.store(false, Ordering::SeqCst);
    }
}

/// The owner-side KV cache of one sequence: the prefix cache of the Pinyin model, the cache of a
/// voice or rewrite decode stream, the cache of the EAGLE draft head.
///
/// Positions `0..offset()` are the cached tokens. A model step is
/// [`begin`](Self::begin) (reserve room, upload the append offset once), one
/// [`CachedStep::attend`] per layer (append the new rows, attend over the cache), then
/// [`commit`](Self::commit).
///
/// `Clone` shares the storage and holds the cached positions once more; the two clones diverge
/// through copy-on-write on the first append that would overwrite a position the other one still
/// sees, so a clone is a cheap snapshot.
#[derive(Debug)]
pub struct KvArena {
    shape: KvShape,
    storage: Arc<ArenaStorage>,
    offset: usize,
}

impl Clone for KvArena {
    fn clone(&self) -> Self {
        self.storage.positions.retain(0, self.offset);
        Self {
            shape: self.shape,
            storage: Arc::clone(&self.storage),
            offset: self.offset,
        }
    }
}

impl Drop for KvArena {
    fn drop(&mut self) {
        self.storage.positions.release(0, self.offset);
    }
}

impl KvArena {
    /// Creates an arena for `capacity` positions on `device`, zero-initialized.
    ///
    /// It grows (copying what is held once, doubling) when a step needs more room, so `capacity`
    /// is a hint; size it for the expected prompt plus the hypotheses that are alive at once
    /// (`prompt + 192` is a good default for the Pinyin engine).
    ///
    /// # Errors
    ///
    /// Fails on an empty shape, when the arena would exceed [`MAX_ARENA_BYTES`] (or the 32-bit
    /// positions of the kernels), or when the device cannot allocate it.
    pub fn new(shape: KvShape, capacity: usize, device: &Device) -> Result<Self> {
        Ok(Self {
            shape,
            storage: ArenaStorage::new(shape, capacity, device)?,
            offset: 0,
        })
    }

    /// One past the highest position anyone can still read: the cached prefix, the positions of
    /// the beams that are alive and the room between them. This is the attention window of a
    /// step (the `kv_len` of its plan): it follows the live context, not the history of the
    /// arena.
    #[must_use]
    pub fn window(&self) -> usize {
        self.storage.positions.window()
    }

    /// Number of positions somebody still holds (the cached prefix, live beams, leases).
    #[must_use]
    pub fn live_positions(&self) -> usize {
        self.storage.positions.held()
    }

    /// The geometry of the arena.
    #[must_use]
    pub const fn shape(&self) -> KvShape {
        self.shape
    }

    /// The device the arena lives on.
    #[must_use]
    pub fn device(&self) -> &Device {
        &self.storage.device
    }

    /// Number of cached positions (`ChunkedKvCache::offset`).
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of positions the current storage can hold without growing.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.storage.resolve().cap
    }

    /// Whether no position is cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Rewinds the cache to its first `keep` positions (speculative rollback, prefix-cache
    /// reuse). A `keep` at or beyond `offset()` is a no-op. Always in place and free: the
    /// positions beyond `keep` that a handle or a clone still sees stay as they are, and the next
    /// append moves to a fresh storage only if it would overwrite one of them (see the module
    /// docs).
    ///
    /// # Errors
    ///
    /// Never fails today; the `Result` is kept for the storages that may have to move.
    #[allow(clippy::unnecessary_wraps)]
    pub fn truncate(&mut self, keep: usize) -> Result<()> {
        if keep >= self.offset {
            return Ok(());
        }
        self.adopt_grown();
        self.storage.positions.release(keep, self.offset);
        self.offset = keep;
        self.storage.positions.set_owner_end(keep);
        Ok(())
    }

    /// Forgets every cached position (`truncate(0)`).
    ///
    /// # Errors
    ///
    /// As [`Self::truncate`].
    pub fn reset(&mut self) -> Result<()> {
        self.truncate(0)
    }

    /// Starts a step that will append `new_tokens` positions at `offset()` (possibly none): makes
    /// room (growing, or copy-on-write when a handle or a clone still sees the positions the
    /// step would overwrite) and uploads the append offset once. Nothing is committed until
    /// [`Self::commit`].
    ///
    /// # Errors
    ///
    /// Fails when the arena would exceed its size limit (see [`MAX_ARENA_BYTES`]; this includes a
    /// count of tokens that overflows `usize`), when the storage cannot be grown or allocated, or
    /// when another step is in flight on this arena (commit or drop it first). An error leaves
    /// the arena as it was.
    pub fn begin(&mut self, new_tokens: usize) -> Result<CachedStep> {
        let needed = self
            .offset
            .checked_add(new_tokens)
            .filter(|&n| n <= max_capacity(&self.shape))
            .ok_or_else(|| {
                limit_error(
                    &self.shape,
                    self.offset.saturating_add(new_tokens),
                    max_capacity(&self.shape),
                )
            })?;
        // One step at a time: claim the lineage first, so that an error leaves everything as it
        // was.
        let mut claim = Claim::try_new(&self.storage).ok_or_else(Claim::busy)?;
        self.adopt_grown();
        if self.storage.positions.is_free(self.offset, needed) {
            // Nobody sees the positions of the step: they are appended in place, in a larger
            // storage of the same lineage when the arena is full.
            if needed > self.storage.cap {
                self.storage = self.storage.with_room(needed)?;
            }
        } else {
            // A handle or a clone still sees a position the step would overwrite (a beam of the
            // last search, the tail of a rewound prefix): the owner moves to a fresh storage
            // holding a copy of its prefix, and the handles keep the old one.
            let cap = if needed > self.storage.cap {
                grown_capacity(&self.shape, self.storage.cap, needed)?
            } else {
                self.storage.cap
            };
            let fresh = self.storage.fork(self.offset, cap, false)?;
            fresh.positions.retain(0, self.offset);
            fresh.positions.set_owner_end(self.offset);
            self.storage.positions.release(0, self.offset);
            self.storage = fresh;
            // the fresh lineage has a flag of its own (never busy)
            claim = Claim::try_new(&self.storage).ok_or_else(Claim::busy)?;
        }
        let start = u32::try_from(self.offset)
            .map_err(|_| Error::Msg("kv arena: offset overflow".into()))?;
        Ok(CachedStep {
            storage: Arc::clone(&self.storage),
            start: self.offset,
            len: new_tokens,
            offsets: Tensor::from_vec(vec![start], 1, &self.storage.device)?,
            decode_keys: Arc::new(OnceLock::new()),
            _claim: Arc::new(claim),
        })
    }

    /// Commits a step: `offset()` advances by the step's token count.
    ///
    /// # Errors
    ///
    /// Fails when `step` was not begun on this arena at the current offset.
    #[allow(clippy::needless_pass_by_value)] // a step is committed exactly once
    pub fn commit(&mut self, step: CachedStep) -> Result<()> {
        if !Arc::ptr_eq(&step.storage, &self.storage) || step.start != self.offset {
            return Err(Error::Msg(
                "kv arena: the step was not begun on this arena at its current offset".into(),
            ));
        }
        let end = self
            .offset
            .checked_add(step.len)
            .ok_or_else(|| Error::Msg("kv arena: the cached positions overflow".into()))?;
        // The step wrote positions nobody could see (`begin` checked): they are the owner's now.
        self.storage.positions.retain(self.offset, end);
        self.offset = end;
        self.storage.positions.set_owner_end(end);
        Ok(())
    }

    /// The cached keys and values of `layer`, `[1, n_kv, offset(), head_dim]` strided views of the
    /// arena (no copy).
    ///
    /// # Errors
    ///
    /// Fails when `layer` is out of range.
    pub fn views(&self, layer: usize) -> Result<(Tensor, Tensor)> {
        self.storage.check_layer(layer)?;
        Ok((
            self.storage.keys[layer].narrow(2, 0, self.offset)?,
            self.storage.values[layer].narrow(2, 0, self.offset)?,
        ))
    }

    /// Test support: writes `value` (a NaN, for instance) into every position of every layer from
    /// [`Self::offset`] to the end of the storage, the keys and the values, so that a kernel that
    /// reads a position that no step has written yet (a window that is too long, a block that
    /// reads past the end of its keys) shows it in its output. A decode that appends every
    /// position before it reads it, which the engines do, is not affected.
    ///
    /// # Errors
    ///
    /// Fails when a handle or a clone still sees one of the positions (they are not the owner's to
    /// overwrite), or on a device error.
    ///
    /// Public (and hidden from the documentation) and not `cfg(test)` because the pipeline tests of
    /// `chime-voice`, another crate, poison the arena of a decoder that they run (a `cfg(test)` of
    /// this crate is not set when it is a dependency); a `test-support` feature would have to be
    /// switched on by a dev-dependency of the voice crate on this one, an edit of a manifest that
    /// the MLX build reads as well, for a function of eleven lines that no engine calls.
    #[doc(hidden)]
    pub fn poison_unwritten(&mut self, value: f32) -> Result<()> {
        self.adopt_grown();
        let (from, cap) = (self.offset, self.storage.cap);
        if from >= cap {
            return Ok(());
        }
        if !self.storage.positions.is_free(from, cap - from) {
            return Err(Error::Msg(
                "kv arena: a handle or a clone still sees the positions to poison".into(),
            ));
        }
        let shape = self.shape;
        let slices = 2 * shape.layers;
        let device = &self.storage.device;
        let rows = Tensor::full(
            value,
            (slices, shape.n_kv, cap - from, shape.head_dim),
            device,
        )?
        .to_dtype(shape.dtype)?;
        let start = u32::try_from(from)
            .map_err(|_| Error::Msg("kv arena: the offset does not fit 32 bits".into()))?;
        let offsets = Tensor::from_vec(vec![start; slices], slices, device)?;
        kv_append_rows(&self.storage.data, &rows, &offsets)
    }

    /// A root [`BeamKvHandle`] sharing the cached prefix (`MlxPrefixCache::to_beam_kv`): O(1), no
    /// device work. The handle sees positions `0..offset()` as they are now; later appends of the
    /// owner never change what it sees.
    #[must_use]
    pub fn to_beam_kv(&self) -> BeamKvHandle {
        let store = self.storage.resolve();
        // The handle (and every child of it) holds the prefix as long as it lives, so that a
        // rewind or an append of the owner never changes what it sees.
        let lease = store.positions.root_lease(self.offset);
        BeamKvHandle {
            store,
            lo: 0,
            hi: self.offset,
            lease,
            chain: None,
        }
    }

    /// Moves to the storage the beams grew this one into (it holds a copy of everything below
    /// the window, so the cached prefix is intact) before the owner mutates anything: the owner
    /// must never modify a storage that has a successor, or the successor would go stale.
    fn adopt_grown(&mut self) {
        let newest = self.storage.resolve();
        if !Arc::ptr_eq(&newest, &self.storage) {
            self.storage = newest;
        }
    }
}

/// One in-flight append of `len()` positions at `start()` of a [`KvArena`].
///
/// Holds the storage and the append offset on the device; passed to every layer of the step.
#[derive(Debug, Clone)]
pub struct CachedStep {
    storage: Arc<ArenaStorage>,
    start: usize,
    len: usize,
    offsets: Tensor,
    /// The key plan of the one-dispatch attention of a decode row
    /// ([`fused_attention::decode_keys`]), uploaded by the first layer that takes that path and
    /// shared by the others (every layer of a step has the same keys); never built for a step that
    /// does not take it.
    decode_keys: Arc<OnceLock<std::result::Result<RaggedKeys, String>>>,
    /// Keeps the arena claimed until the last clone of the step is gone.
    _claim: Arc<Claim>,
}

impl CachedStep {
    /// First position written by the step (= the cache offset before it).
    #[must_use]
    pub const fn start(&self) -> usize {
        self.start
    }

    /// Number of positions the step appends.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Whether the step appends nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Writes `k` and `v` (`[1, n_kv, len(), head_dim]`, any strides with a unit last stride) into
    /// the positions `start()..start() + len()` of `layer` (`kv_append_rows`, one dispatch each).
    ///
    /// # Errors
    ///
    /// Fails on a shape or dtype mismatch or an out-of-range layer.
    pub fn append_rows(&self, layer: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        self.storage.append(layer, &self.offsets, self.len, k, v)
    }

    /// Appends the new `k` / `v` of `layer` and attends over the whole cache
    /// `0..start() + len()`: `q[1, n_heads, len(), head_dim]`, result the same shape. Causal
    /// (lower-right aligned) for `len() > 1`, unmasked for a single token (MLX's rule); a step of
    /// no token returns the empty output.
    ///
    /// # Errors
    ///
    /// As [`Self::append_rows`], plus attention shape errors.
    pub fn attend(
        &self,
        layer: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        self.append_rows(layer, k, v)?;
        let kv_len = self.start + self.len;
        let keys = self.storage.keys[layer].narrow(2, 0, kv_len)?;
        let values = self.storage.values[layer].narrow(2, 0, kv_len)?;
        let mask = if self.len > 1 {
            Mask::Causal
        } else {
            Mask::None
        };
        sdpa(q, &keys, &values, scale, mask)
    }

    /// The plan of the keys of the decode row of this step (the positions `0..=start()`), built on
    /// first use.
    fn decode_plan(&self) -> Result<&RaggedKeys> {
        self.decode_keys
            .get_or_init(|| {
                fused_attention::decode_keys(self.start, &self.storage.device)
                    .map_err(|e| e.to_string())
            })
            .as_ref()
            .map_err(|e| Error::Msg(format!("decode attention plan: {e}")))
    }
}

/// One layer of a [`CachedStep`] as the `attend` of a [`crate::block::Qwen3Block`]
/// (`block.forward_layer(&h, &ctx, step.layer(l, scale))`): the closure form
/// `|q, k, v| step.attend(l, q, k, v, scale)` does the same, but this handle also offers the fused
/// q / k norm + rope + cache write ([`crate::ops::qk_rope_append`]) and, to the engines that decode
/// one sequence, the whole attention of a step of one token in one dispatch
/// ([`LayerAttend::attend_decode`]).
#[derive(Debug, Clone, Copy)]
pub struct CachedLayer<'a> {
    step: &'a CachedStep,
    layer: usize,
    scale: f32,
}

impl CachedStep {
    /// The handle of `layer` of this step, attending with `scale`.
    #[must_use]
    pub const fn layer(&self, layer: usize, scale: f32) -> CachedLayer<'_> {
        CachedLayer {
            step: self,
            layer,
            scale,
        }
    }
}

impl LayerAttend for CachedLayer<'_> {
    fn attend(self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        self.step.attend(self.layer, q, k, v, self.scale)
    }

    fn fuses(&self) -> bool {
        qk_rope_append::enabled() && self.step.storage.device.is_metal()
    }

    /// The decode step of a single sequence (a step of one token) in one dispatch per layer: see
    /// `fused_attention::apply_decode`. The kernel appends the new key and value at the slot
    /// `start()` of the step, which is where [`CachedStep::append_rows`] writes them, and attends
    /// `0..=start()`: the same cache, the same bookkeeping, one dispatch instead of two.
    fn attend_decode(&self, raw: &RawQkv<'_>) -> Result<Option<Tensor>> {
        let step = self.step;
        step.storage.check_layer(self.layer)?;
        fused_attention::apply_decode(
            raw,
            step.len,
            (
                &step.storage.keys[self.layer],
                &step.storage.values[self.layer],
                &step.offsets,
            ),
            step.start,
            || step.decode_plan(),
            self.scale,
        )
    }

    fn attend_raw(&self, raw: &RawQkv<'_>) -> Result<Option<Tensor>> {
        let step = self.step;
        step.storage.check_layer(self.layer)?;
        if raw.q.dim(0)? != 1 || raw.q.dim(1)? != step.len {
            return Ok(None);
        }
        let (keys, values) = (
            &step.storage.keys[self.layer],
            &step.storage.values[self.layer],
        );
        let Some(q) = qk_rope_append::apply(raw, keys, values, &step.offsets)? else {
            return Ok(None);
        };
        let kv_len = step.start + step.len;
        let mask = if step.len > 1 {
            Mask::Causal
        } else {
            Mask::None
        };
        sdpa(
            &q,
            &keys.narrow(2, 0, kv_len)?,
            &values.narrow(2, 0, kv_len)?,
            self.scale,
            mask,
        )
        .map(Some)
    }
}

/// One own position of a beam in the arena (persistent singly linked list, newest first). The
/// node **holds** its position: it is free again when the last handle whose chain contains the
/// node is gone, whatever else of the arena is alive.
#[derive(Debug)]
struct ChainNode {
    parent: Option<Arc<ChainNode>>,
    pos: u32,
    /// Number of nodes up to and including this one.
    depth: u32,
    positions: Arc<Positions>,
}

impl Drop for ChainNode {
    fn drop(&mut self) {
        let pos = self.pos as usize;
        self.positions.release(pos, pos + 1);
        // Unlink the ancestors that nobody else holds one at a time: a chain of a million nodes
        // must not drop recursively.
        let mut next = self.parent.take();
        while let Some(node) = next {
            match Arc::try_unwrap(node) {
                Ok(mut owned) => next = owned.parent.take(),
                Err(_shared) => break,
            }
        }
    }
}

/// The arena positions of a chain, oldest first.
fn chain_positions(chain: Option<&Arc<ChainNode>>) -> Vec<u32> {
    let mut out = Vec::with_capacity(chain.map_or(0, |c| c.depth as usize));
    let mut cur = chain;
    while let Some(node) = cur {
        out.push(node.pos);
        cur = node.parent.as_ref();
    }
    out.reverse();
    out
}

fn chain_depth(chain: Option<&Arc<ChainNode>>) -> usize {
    chain.map_or(0, |c| c.depth as usize)
}

/// A beam's KV state: an immutable, cheaply clonable value (`MlxBeamKv`).
///
/// `Clone` is two reference-count bumps (the arena and the chain), never a device copy, so the
/// 6 clone sites of the beam search cost nanoseconds. See the [module docs](self).
#[derive(Clone)]
pub struct BeamKvHandle {
    store: Arc<ArenaStorage>,
    /// The beam sees the arena positions `lo..hi` ...
    lo: usize,
    hi: usize,
    /// ... which it keeps alive through this lease (`None` for an empty range) ...
    lease: Option<Arc<Lease>>,
    /// ... plus the positions of its own suffix, each held by its node.
    chain: Option<Arc<ChainNode>>,
}

impl fmt::Debug for BeamKvHandle {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BeamKvHandle")
            .field("seq_len", &self.seq_len())
            .field("prefix", &(self.lo..self.hi))
            .field("suffix", &chain_depth(self.chain.as_ref()))
            .finish_non_exhaustive()
    }
}

impl BeamKvHandle {
    /// Number of tokens of context the handle represents (`MlxBeamKv::seq_len`): the shared
    /// prefix plus the beam's own suffix. This is the `RoPE` position of the token the handle's
    /// next step computes.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        (self.hi - self.lo) + chain_depth(self.chain.as_ref())
    }

    /// Whether `self` and `other` live in the same arena (so one step can advance them together
    /// without importing anything).
    #[must_use]
    pub fn same_arena(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.store.resolve(), &other.store.resolve())
    }

    /// The keys and values of `layer` in logical order, `[1, n_kv, seq_len, head_dim]` each (a
    /// gathering copy; empty tensors for a handle of no token). For tests, exports and debugging
    /// (the host KV taps of the conformance suites); the hot path never calls it.
    ///
    /// # Errors
    ///
    /// Fails when `layer` is out of range or on a device error.
    pub fn gather_layer(&self, layer: usize) -> Result<(Tensor, Tensor)> {
        let store = self.store.resolve();
        store.check_layer(layer)?;
        if self.seq_len() == 0 {
            // Nothing to gather (a zero-length gather panics on Metal).
            let empty = || {
                Tensor::zeros(
                    (1, store.shape.n_kv, 0, store.shape.head_dim),
                    store.shape.dtype,
                    &store.device,
                )
            };
            return Ok((empty()?, empty()?));
        }
        let mut idx: Vec<u32> = (self.lo..self.hi).map(to_word).collect::<Result<_>>()?;
        idx.extend(chain_positions(self.chain.as_ref()));
        let idx = Tensor::from_vec(idx, self.seq_len(), &store.device)?;
        Ok((
            store.keys[layer].index_select(&idx, 2)?,
            store.values[layer].index_select(&idx, 2)?,
        ))
    }
}

/// Where the query row of a ragged step gets its context from.
#[derive(Debug, Clone, Copy)]
pub enum RowParent<'a> {
    /// The row extends an existing beam state (its token is the next one after the handle).
    Handle(&'a BeamKvHandle),
    /// The row extends an earlier row **of the same step** (`Row(r)`, `r` < the row's own
    /// index): the context is that row's context plus the token of row `r`. This is the causal
    /// chain of a candidate scored in one pass.
    Row(usize),
}

/// Where the prefix range of a child comes from.
#[derive(Debug, Clone)]
enum KidLease {
    /// The lease its parent handle holds (`None` for an empty prefix).
    Held(Option<Arc<Lease>>),
    /// The copy of foreign context number `n` of the step.
    Import(usize),
}

/// The parent chain of a child.
#[derive(Debug, Clone)]
enum KidParent {
    /// The chain of the parent handle.
    Chain(Option<Arc<ChainNode>>),
    /// The node of an earlier row of the same step.
    Row(usize),
}

/// What the child handle of a row of a ragged step is made of; the handle itself is only built
/// when the step keeps its children, because that is when the positions change hands.
#[derive(Debug, Clone)]
struct Kid {
    /// The prefix range the row sees (before its own position).
    lo: usize,
    hi: usize,
    lease: KidLease,
    parent: KidParent,
    /// The arena position of the row.
    pos: u32,
    /// Number of nodes of the row's chain, its own included.
    depth: u32,
}

/// One forward pass over `rows` query rows that each extend a [`BeamKvHandle`] or an earlier row:
/// the beam step and the candidate-scoring pass.
///
/// Built once per model step ([`Self::new`] and friends: host bookkeeping and one small upload),
/// then one [`Self::attend`] per layer, then [`Self::finish`].
#[derive(Debug)]
pub struct RaggedStep {
    /// Released when the step is finished or dropped.
    _claim: Claim,
    storage: Arc<ArenaStorage>,
    /// First arena position of the step's rows.
    start: usize,
    offsets: Tensor,
    /// `RoPE` position of every row.
    positions: Vec<usize>,
    plan: RaggedPlan,
    /// The positions held for the step (the imported contexts, then the rows): released unless
    /// the step keeps its children.
    reserved: Reservation,
    imports: Vec<Import>,
    kids: Vec<Kid>,
}

impl RaggedStep {
    /// Plans a step whose rows extend `parents` (arbitrary mix of handles and earlier rows).
    ///
    /// All new keys and values go to consecutive free positions of the step's arena (the arena
    /// of the first handle; handles of other arenas are imported, a full arena grows; a handle of
    /// no token has nothing to import): the lowest free run, which is often a hole that the beams
    /// of an earlier step left. The positions are held for the step and given back when it ends,
    /// unless [`Self::finish`] keeps the children: then every child holds its own.
    ///
    /// # Errors
    ///
    /// Fails on an empty list, on more than [`MAX_STEP_ROWS`] rows, on a `Row` that does not refer
    /// to an earlier row, when the arena cannot be grown (its size limit is [`MAX_ARENA_BYTES`])
    /// or the plan cannot be uploaded, or when another step is in flight on the arena of the
    /// first handle (finish or drop it first).
    pub fn new(parents: &[RowParent<'_>]) -> Result<Self> {
        let rows = parents.len();
        if rows > MAX_STEP_ROWS {
            return Err(Error::Msg(format!(
                "ragged step: {rows} rows, at most {MAX_STEP_ROWS} are accepted"
            )));
        }
        let first = parents
            .iter()
            .find_map(|p| match p {
                RowParent::Handle(h) => Some(*h),
                RowParent::Row(_) => None,
            })
            .ok_or_else(|| Error::Msg("ragged step: needs at least one handle".into()))?;
        let primary = first.store.resolve();
        // One step at a time: claim the lineage before anything is allocated or grown (a grown
        // successor shares the flag).
        let claim = Claim::try_new(&primary).ok_or_else(Claim::busy)?;
        let (mut imports, row_import) = classify_parents(parents, &primary)?;
        if imports
            .iter()
            .any(|i| !i.handle.store.device.same_device(&primary.device))
        {
            return Err(Error::Msg(
                "ragged step: parents live on different devices".into(),
            ));
        }
        // Hold room for the foreign parents (copied in) and the rows: one run of consecutive
        // positions, the arena growing when it has none.
        let total = imports
            .iter()
            .try_fold(rows, |n, i| n.checked_add(i.handle.seq_len()))
            .ok_or_else(|| Error::Msg("ragged step: the positions overflow".into()))?;
        let (primary, base) = primary.allocate(total)?;
        let reserved = Reservation::new(&primary.positions, base, base + total);
        let start = import_foreign(&primary, &mut imports, base)?;
        let (keys, positions, kids) = resolve_rows(parents, &imports, &row_import, start)?;
        // The window covers every position a row reads and the rows' own.
        let plan = RaggedPlan::new(
            keys,
            primary.positions.window(),
            primary.shape.dtype,
            &primary.device,
        )?;
        Ok(Self {
            _claim: claim,
            offsets: Tensor::from_vec(vec![to_word(start)?], 1, &primary.device)?,
            storage: primary,
            start,
            positions,
            plan,
            reserved,
            imports,
            kids,
        })
    }

    /// The beam step: row `b` extends `parents[b]`. `parents` may repeat a handle (siblings) and
    /// may have different lengths.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn beams(parents: &[&BeamKvHandle]) -> Result<Self> {
        let parents: Vec<RowParent<'_>> = parents.iter().map(|&p| RowParent::Handle(p)).collect();
        Self::new(&parents)
    }

    /// The candidate pass: candidate `i` contributes `steps[i]` consecutive rows, the first
    /// extending `root`, each next one the previous (a causal chain over the shared prompt).
    /// Rows are candidate-major. Never keep the children of such a step.
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn candidates(root: &BeamKvHandle, steps: &[usize]) -> Result<Self> {
        let total = steps
            .iter()
            .try_fold(0usize, |t, &n| t.checked_add(n))
            .filter(|&t| t <= MAX_STEP_ROWS)
            .ok_or_else(|| {
                Error::Msg(format!(
                    "ragged step: the candidates need more than {MAX_STEP_ROWS} rows"
                ))
            })?;
        let mut parents = Vec::with_capacity(total);
        for &n in steps {
            for j in 0..n {
                parents.push(if j == 0 {
                    RowParent::Handle(root)
                } else {
                    RowParent::Row(parents.len() - 1)
                });
            }
        }
        Self::new(&parents)
    }

    /// Number of query rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
        self.plan_rows()
    }

    const fn plan_rows(&self) -> usize {
        self.positions.len()
    }

    /// The logical (`RoPE`) position of every row: the `seq_len` of its context. Feed this to
    /// `RopeTables::positions`.
    #[must_use]
    pub fn positions(&self) -> &[usize] {
        &self.positions
    }

    /// The visibility plan of the step.
    #[must_use]
    pub const fn plan(&self) -> &RaggedPlan {
        &self.plan
    }

    /// Writes the new `k` / `v` rows of `layer` (`[rows, n_kv, 1, head_dim]`) to the step's
    /// positions (one `kv_append_rows` per tensor).
    ///
    /// # Errors
    ///
    /// Fails on a shape or dtype mismatch or an out-of-range layer.
    pub fn append_rows(&self, layer: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        let rows = self.rows();
        // [rows, n_kv, 1, d] -> [1, n_kv, rows, d]: a strided view, `kv_append_rows` reads strides.
        let fold = |t: &Tensor| -> Result<Tensor> {
            if t.dim(0)? != rows || t.dim(2)? != 1 {
                return Err(Error::Msg(format!(
                    "ragged step: new keys/values {:?} for {rows} rows",
                    t.shape()
                )));
            }
            t.transpose(0, 2)
        };
        self.storage
            .append(layer, &self.offsets, rows, &fold(k)?, &fold(v)?)
    }

    /// Appends the new `k` / `v` of `layer` and attends: `q[rows, n_heads, 1, head_dim]`,
    /// `k` / `v` `[rows, n_kv, 1, head_dim]`, result `[rows, n_heads, 1, head_dim]`. This is the
    /// `attend` closure of `Qwen3Block::forward` for beam steps and candidate passes.
    ///
    /// # Errors
    ///
    /// As [`Self::append_rows`], plus attention shape errors.
    pub fn attend(
        &self,
        layer: usize,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        scale: f32,
    ) -> Result<Tensor> {
        self.append_rows(layer, k, v)?;
        sdpa_ragged(
            q,
            &self.storage.keys[layer],
            &self.storage.values[layer],
            &self.plan,
            scale,
        )
    }

    /// Ends the step. With `keep_children` one child handle per row is returned
    /// (`seq_len = parent.seq_len + 1`): each holds the position of its row, which is given back
    /// when the last handle that has it in its chain is dropped; without, the positions of the
    /// step are given back at once (the next step reuses them) and the result is empty. Dropping
    /// a step without finishing it is harmless.
    ///
    /// # Errors
    ///
    /// Never fails today; the `Result` is kept for the storages that may have to move.
    #[allow(clippy::unnecessary_wraps)]
    pub fn finish(self, keep_children: bool) -> Result<Vec<BeamKvHandle>> {
        if !keep_children {
            return Ok(Vec::new());
        }
        let Self {
            storage,
            mut reserved,
            imports,
            kids,
            ..
        } = self;
        // The positions of the step now belong to the leases and chain nodes made below.
        reserved.hand_over();
        let positions = &storage.positions;
        let leases: Vec<Option<Arc<Lease>>> = imports
            .iter()
            .map(|i| {
                let len = i.handle.seq_len();
                (len > 0).then(|| Lease::adopt(positions, i.dest, i.dest + len))
            })
            .collect();
        let mut nodes: Vec<Arc<ChainNode>> = Vec::with_capacity(kids.len());
        let mut children = Vec::with_capacity(kids.len());
        for kid in kids {
            let parent = match kid.parent {
                KidParent::Chain(chain) => chain,
                KidParent::Row(q) => nodes.get(q).map(Arc::clone),
            };
            let node = Arc::new(ChainNode {
                parent,
                pos: kid.pos,
                depth: kid.depth,
                positions: Arc::clone(positions),
            });
            let lease = match kid.lease {
                KidLease::Held(lease) => lease,
                KidLease::Import(i) => leases.get(i).and_then(Clone::clone),
            };
            children.push(BeamKvHandle {
                store: Arc::clone(&storage),
                lo: kid.lo,
                hi: kid.hi,
                lease,
                chain: Some(Arc::clone(&node)),
            });
            nodes.push(node);
        }
        Ok(children)
    }
}

/// One layer of a [`RaggedStep`] as the `attend` of a [`crate::block::Qwen3Block`]
/// (`block.forward_layer(&h, &ctx, step.layer(l, scale))`): the closure form
/// `|q, k, v| step.attend(l, q, k, v, scale)` does the same, but this handle also offers the fused
/// q / k norm + rope + cache write ([`crate::ops::qk_rope_append`]) in front of the attention.
#[derive(Debug, Clone, Copy)]
pub struct RaggedLayer<'a> {
    step: &'a RaggedStep,
    layer: usize,
    scale: f32,
}

impl RaggedStep {
    /// The handle of `layer` of this step, attending with `scale`.
    #[must_use]
    pub const fn layer(&self, layer: usize, scale: f32) -> RaggedLayer<'_> {
        RaggedLayer {
            step: self,
            layer,
            scale,
        }
    }
}

impl LayerAttend for RaggedLayer<'_> {
    fn attend(self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        self.step.attend(self.layer, q, k, v, self.scale)
    }

    fn fuses(&self) -> bool {
        qk_rope_append::enabled() && self.step.storage.device.is_metal()
    }

    fn attend_raw(&self, raw: &RawQkv<'_>) -> Result<Option<Tensor>> {
        let step = self.step;
        step.storage.check_layer(self.layer)?;
        if raw.q.dim(0)? != step.rows() || raw.q.dim(1)? != 1 {
            return Ok(None);
        }
        let (keys, values) = (
            &step.storage.keys[self.layer],
            &step.storage.values[self.layer],
        );
        // One dispatch for the whole attention when the rows extend existing sequences ...
        if let Some(plan_keys) = step.plan.keys()
            && let Some(attn) = fused_attention::apply(
                raw,
                (keys, values, &step.offsets),
                step.start,
                plan_keys,
                self.scale,
            )?
        {
            return Ok(Some(attn));
        }
        // ... else the norm + rope + cache write, then the ragged attention.
        let Some(q) = qk_rope_append::apply(raw, keys, values, &step.offsets)? else {
            return Ok(None);
        };
        sdpa_ragged(&q, keys, values, &step.plan, self.scale).map(Some)
    }
}

/// A position as a device word.
fn to_word(pos: usize) -> Result<u32> {
    u32::try_from(pos).map_err(|_| Error::Msg("kv: position overflow".into()))
}

/// Splits the parents of a step into those living in the step's arena and the distinct foreign
/// ones (to be imported once each); returns the imports and, per row, the import it uses.
fn classify_parents(
    parents: &[RowParent<'_>],
    primary: &Arc<ArenaStorage>,
) -> Result<(Vec<Import>, Vec<Option<usize>>)> {
    let mut imports: Vec<Import> = Vec::new();
    let mut row_import = vec![None; parents.len()];
    for (r, p) in parents.iter().enumerate() {
        match p {
            RowParent::Handle(h) if !Arc::ptr_eq(&h.store.resolve(), primary) => {
                let key = (
                    std::ptr::from_ref::<ArenaStorage>(h.store.resolve().as_ref()) as usize,
                    h.lo,
                    h.hi,
                    h.chain.as_ref().map(|c| Arc::as_ptr(c) as usize),
                );
                let idx = imports
                    .iter()
                    .position(|i| i.key == key)
                    .unwrap_or_else(|| {
                        imports.push(Import {
                            key,
                            handle: (*h).clone(),
                            dest: 0,
                        });
                        imports.len() - 1
                    });
                row_import[r] = Some(idx);
            }
            RowParent::Row(q) if *q >= r => {
                return Err(Error::Msg(format!(
                    "ragged step: row {r} extends row {q}, which is not an earlier row"
                )));
            }
            RowParent::Handle(_) | RowParent::Row(_) => {}
        }
    }
    Ok((imports, row_import))
}

/// Copies every foreign parent into `primary` at the consecutive positions that the step holds
/// from `base` (gathering its visible positions in logical order, one gather and one append
/// each), records where, and returns the first position after the copies: the first row.
fn import_foreign(
    primary: &Arc<ArenaStorage>,
    imports: &mut [Import],
    base: usize,
) -> Result<usize> {
    let mut cursor = base;
    let words = 2 * primary.shape.layers;
    for imp in imports {
        imp.dest = cursor;
        let len = imp.handle.seq_len();
        if len == 0 {
            // An empty parent has nothing to copy: its context is the empty range at `cursor` (a
            // zero-length gather panics on Metal).
            continue;
        }
        let mut idx: Vec<u32> = (imp.handle.lo..imp.handle.hi)
            .map(to_word)
            .collect::<Result<_>>()?;
        idx.extend(chain_positions(imp.handle.chain.as_ref()));
        let src = imp.handle.store.resolve();
        let gathered = src
            .data
            .index_select(&Tensor::from_vec(idx, len, &src.device)?, 2)?;
        let offsets = Tensor::from_vec(vec![to_word(cursor)?; words], words, &primary.device)?;
        kv_append_rows(&primary.data, &gathered, &offsets)?;
        cursor += len;
    }
    Ok(cursor)
}

/// Resolves the context of every row: its keys, its `RoPE` position and what its child handle is
/// made of (the row's own position is `start + r`).
fn resolve_rows(
    parents: &[RowParent<'_>],
    imports: &[Import],
    row_import: &[Option<usize>],
    start: usize,
) -> Result<(Vec<RowKeys>, Vec<usize>, Vec<Kid>)> {
    let mut kids: Vec<Kid> = Vec::with_capacity(parents.len());
    let mut positions = Vec::with_capacity(parents.len());
    let mut keys: Vec<RowKeys> = Vec::with_capacity(parents.len());
    for (r, p) in parents.iter().enumerate() {
        // The context the row extends: its prefix range, the hold on it, the positions and the
        // number of the nodes of its own suffix, and where the child's chain continues.
        let (lo, hi, lease, mut extra, depth, parent) = match p {
            RowParent::Handle(h) => match row_import[r] {
                Some(i) => (
                    imports[i].dest,
                    imports[i].dest + imports[i].handle.seq_len(),
                    KidLease::Import(i),
                    Vec::new(),
                    0,
                    KidParent::Chain(None),
                ),
                None => (
                    h.lo,
                    h.hi,
                    KidLease::Held(h.lease.clone()),
                    chain_positions(h.chain.as_ref()),
                    chain_depth(h.chain.as_ref()),
                    KidParent::Chain(h.chain.clone()),
                ),
            },
            RowParent::Row(q) => {
                // `classify_parents` checked `q < r`
                let k = &kids[*q];
                (
                    k.lo,
                    k.hi,
                    k.lease.clone(),
                    keys[*q].extra.clone(),
                    k.depth as usize,
                    KidParent::Row(*q),
                )
            }
        };
        let own = to_word(start + r)?;
        extra.push(own);
        keys.push(RowKeys {
            prefix: lo..hi,
            extra,
        });
        positions.push((hi - lo) + depth);
        kids.push(Kid {
            lo,
            hi,
            lease,
            parent,
            pos: own,
            depth: to_word(depth + 1)?,
        });
    }
    Ok((keys, positions, kids))
}

/// A foreign parent copied into the step's arena.
#[derive(Debug)]
struct Import {
    /// Identity of the foreign context (storage address, prefix range, chain address).
    key: (usize, usize, usize, Option<usize>),
    handle: BeamKvHandle,
    /// First arena position of the copy (set once the room exists).
    dest: usize,
}

#[cfg(test)]
#[path = "kv_decode_tests.rs"]
mod decode_tests;

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::similar_names
)]
mod tests {
    use super::*;
    use crate::device::testing::{attention_reference, devices, diff, noise, tensor, to_f32};

    const LAYERS: usize = 2;
    const N_KV: usize = 2;
    const HQ: usize = 4;
    const HD: usize = 64;

    fn shape() -> KvShape {
        KvShape {
            layers: LAYERS,
            n_kv: N_KV,
            head_dim: HD,
            dtype: DType::F16,
        }
    }

    #[test]
    fn the_size_limits_follow_the_geometry() {
        let s = shape();
        // keys and values of 2 layers, 2 heads, 64 dims, 2 bytes
        assert_eq!(bytes_per_position(&s), 2 * 2 * 2 * 64 * 2);
        let max = max_capacity(&s);
        assert_eq!(max as u64, MAX_ARENA_BYTES / 1024);
        // a one-byte-per-position geometry is limited by the 32-bit positions, not by the bytes
        let tiny = KvShape {
            layers: 1,
            n_kv: 1,
            head_dim: 1,
            dtype: DType::U8,
        };
        assert_eq!(max_capacity(&tiny), u32::MAX as usize);
        // a position beyond the limit, or a geometry whose size overflows, allows nothing
        for fat in [
            KvShape {
                layers: usize::MAX,
                ..s
            },
            KvShape {
                n_kv: usize::MAX / 3,
                head_dim: 5,
                ..s
            },
            KvShape {
                layers: 1 << 16,
                n_kv: 1 << 12,
                head_dim: 1 << 10,
                dtype: DType::F32,
            },
        ] {
            assert_eq!(max_capacity(&fat), 0, "{fat:?}");
            assert!(grown_capacity(&fat, 0, 1).is_err());
        }
        // growth doubles with headroom and is clamped to the limit; beyond it, an error
        assert_eq!(grown_capacity(&s, 8, 9).unwrap(), 73);
        assert_eq!(grown_capacity(&s, 100, 101).unwrap(), 200);
        assert_eq!(grown_capacity(&s, max / 2, max / 2 + 1).unwrap(), max);
        assert_eq!(grown_capacity(&s, max - 3, max).unwrap(), max);
        assert!(grown_capacity(&s, 8, max + 1).is_err());
        assert!(grown_capacity(&s, usize::MAX, usize::MAX).is_err());
        assert_eq!(grown_capacity(&s, usize::MAX, 9).unwrap(), max);
    }

    fn scale() -> f32 {
        1.0 / (HD as f32).sqrt()
    }

    /// The (f16-rounded) key (`which` 0) or value (`which` 1) of token `tok` in `layer`:
    /// `[N_KV * HD]`.
    fn tok_data(tok: usize, layer: usize, which: u64) -> Vec<f32> {
        let raw = noise(
            N_KV * HD,
            tok as u64 * 131 + layer as u64 * 7 + which * 3 + 1,
            1.5,
        );
        to_f32(&tensor(&raw, &[N_KV * HD], DType::F16, &Device::Cpu).unwrap()).unwrap()
    }

    /// The new keys or values of one token per row, `[rows, N_KV, 1, HD]`.
    fn rows_tensor(toks: &[usize], layer: usize, which: u64, device: &Device) -> Tensor {
        let data: Vec<f32> = toks
            .iter()
            .flat_map(|&t| tok_data(t, layer, which))
            .collect();
        tensor(&data, &[toks.len(), N_KV, 1, HD], DType::F16, device).unwrap()
    }

    /// The same tokens as one chunk, `[1, N_KV, T, HD]`.
    fn block_tensor(toks: &[usize], layer: usize, which: u64, device: &Device) -> Tensor {
        let mut data = vec![0f32; N_KV * toks.len() * HD];
        for (t, &tok) in toks.iter().enumerate() {
            let d = tok_data(tok, layer, which);
            for h in 0..N_KV {
                data[(h * toks.len() + t) * HD..][..HD].copy_from_slice(&d[h * HD..(h + 1) * HD]);
            }
        }
        tensor(&data, &[1, N_KV, toks.len(), HD], DType::F16, device).unwrap()
    }

    /// Queries `[rows, HQ, 1, HD]` (or `[1, HQ, rows, HD]` when `folded`).
    fn queries(rows: usize, seed: u64, folded: bool, device: &Device) -> Tensor {
        let shape: [usize; 4] = if folded {
            [1, HQ, rows, HD]
        } else {
            [rows, HQ, 1, HD]
        };
        tensor(
            &noise(rows * HQ * HD, seed, 1.5),
            &shape,
            DType::F16,
            device,
        )
        .unwrap()
    }

    /// Reference output of one query row (`q` `[HQ * HD]`) attending the tokens `ctx`.
    fn ref_row(q: &[f32], ctx: &[usize], layer: usize) -> Vec<f32> {
        let len = ctx.len();
        let (mut k, mut v) = (vec![0f32; N_KV * len * HD], vec![0f32; N_KV * len * HD]);
        for (t, &tok) in ctx.iter().enumerate() {
            let (kd, vd) = (tok_data(tok, layer, 0), tok_data(tok, layer, 1));
            for h in 0..N_KV {
                k[(h * len + t) * HD..][..HD].copy_from_slice(&kd[h * HD..(h + 1) * HD]);
                v[(h * len + t) * HD..][..HD].copy_from_slice(&vd[h * HD..(h + 1) * HD]);
            }
        }
        attention_reference(q, &k, &v, (1, HQ, N_KV, 1, len), scale(), &|_, _, _| true)
    }

    /// Reference output of a chunk of causal queries: query `i` of `toks` attends `past ++
    /// toks[..=i]`.
    fn ref_chunk(q: &[f32], past: &[usize], toks: &[usize], layer: usize) -> Vec<f32> {
        // q is [1, HQ, T, HD]
        let t = toks.len();
        let mut out = vec![0f32; HQ * t * HD];
        for i in 0..t {
            let ctx: Vec<usize> = past.iter().chain(&toks[..=i]).copied().collect();
            let mut qi = vec![0f32; HQ * HD];
            for h in 0..HQ {
                qi[h * HD..(h + 1) * HD].copy_from_slice(&q[(h * t + i) * HD..][..HD]);
            }
            let o = ref_row(&qi, &ctx, layer);
            for h in 0..HQ {
                out[(h * t + i) * HD..][..HD].copy_from_slice(&o[h * HD..(h + 1) * HD]);
            }
        }
        out
    }

    /// Appends `toks` to `arena` through `CachedStep::attend` and checks the attention output of
    /// every layer against the reference. Returns nothing; the arena is committed.
    fn append_and_check(
        arena: &mut KvArena,
        past: &[usize],
        toks: &[usize],
        seed: u64,
        device: &Device,
    ) {
        let step = arena.begin(toks.len()).unwrap();
        assert_eq!(
            (step.start(), step.len(), step.is_empty()),
            (arena.offset(), toks.len(), toks.is_empty())
        );
        for l in 0..LAYERS {
            let q = queries(toks.len(), seed + l as u64, true, device);
            let k = block_tensor(toks, l, 0, device);
            let v = block_tensor(toks, l, 1, device);
            let out = step.attend(l, &q, &k, &v, scale()).unwrap();
            assert_eq!(out.dims(), &[1, HQ, toks.len(), HD]);
            let want = ref_chunk(&to_f32(&q).unwrap(), past, toks, l);
            let (max, rms) = diff(&to_f32(&out).unwrap(), &want);
            assert!(
                max < 0.012 && rms < 0.004,
                "layer {l} chunk {toks:?}: max {max} rms {rms}"
            );
        }
        arena.commit(step).unwrap();
    }

    /// The cached tokens of `arena` equal `toks` (exact comparison of keys and values).
    fn assert_cached(arena: &KvArena, toks: &[usize]) {
        assert_eq!(arena.offset(), toks.len());
        for l in 0..LAYERS {
            let (k, v) = arena.views(l).unwrap();
            assert_eq!(k.dims(), &[1, N_KV, toks.len(), HD]);
            let dev = k.device().clone();
            assert_eq!(
                to_f32(&k).unwrap(),
                to_f32(&block_tensor(toks, l, 0, &dev)).unwrap(),
                "keys of layer {l}"
            );
            assert_eq!(
                to_f32(&v).unwrap(),
                to_f32(&block_tensor(toks, l, 1, &dev)).unwrap(),
                "values of layer {l}"
            );
        }
    }

    #[test]
    fn owner_arena_prefills_decodes_truncates_and_grows() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 4, &device).unwrap();
            assert!(arena.is_empty() && arena.views(2).is_err());
            assert_eq!((arena.shape(), arena.capacity()), (shape(), 4));
            // prefill larger than the capacity grows the arena (copy of an empty prefix)
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4], 1, &device);
            assert!(arena.capacity() >= 5);
            assert_cached(&arena, &[0, 1, 2, 3, 4]);
            // a decode step
            append_and_check(&mut arena, &[0, 1, 2, 3, 4], &[5], 2, &device);
            assert_cached(&arena, &[0, 1, 2, 3, 4, 5]);
            // growth with a non-empty prefix keeps the cached tokens
            let cap = arena.capacity();
            let many: Vec<usize> = (6..6 + cap + 3).collect();
            let past: Vec<usize> = (0..6).collect();
            append_and_check(&mut arena, &past, &many, 3, &device);
            assert!(arena.capacity() > cap);
            let all: Vec<usize> = (0..6 + many.len()).collect();
            assert_cached(&arena, &all);
            // truncate in place, then overwrite
            arena.truncate(3).unwrap();
            arena.truncate(100).unwrap(); // beyond the end: no-op
            assert_cached(&arena, &[0, 1, 2]);
            append_and_check(&mut arena, &[0, 1, 2], &[100, 101], 4, &device);
            assert_cached(&arena, &[0, 1, 2, 100, 101]);
            arena.reset().unwrap();
            assert!(arena.is_empty());
            append_and_check(&mut arena, &[], &[7], 5, &device);
            assert_cached(&arena, &[7]);
        }
    }

    #[test]
    fn a_step_must_be_committed_on_its_own_arena() {
        let device = Device::Cpu;
        let mut a = KvArena::new(shape(), 8, &device).unwrap();
        let mut b = KvArena::new(shape(), 8, &device).unwrap();
        let step = a.begin(2).unwrap();
        assert!(b.commit(step).is_err());
        let s1 = a.begin(1).unwrap();
        assert!(a.begin(1).is_err(), "a second step while one is in flight");
        a.commit(s1).unwrap();
        let s2 = a.begin(1).unwrap();
        drop(s2); // a dropped step releases the arena
        let s3 = a.begin(1).unwrap();
        a.commit(s3).unwrap();
        assert_eq!(a.offset(), 2);
        assert!(
            KvArena::new(
                KvShape {
                    layers: 0,
                    ..shape()
                },
                4,
                &device
            )
            .is_err()
        );
        assert!(KvArena::new(shape(), 0, &device).is_err());
    }

    #[test]
    fn handles_are_immutable_snapshots_of_the_prefix() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 16, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4, 5], 1, &device);
            let root = arena.to_beam_kv();
            assert_eq!(root.seq_len(), 6);
            // the owner rewinds and writes other tokens at the same positions
            arena.truncate(2).unwrap();
            append_and_check(&mut arena, &[0, 1], &[50, 51, 52], 2, &device);
            assert_cached(&arena, &[0, 1, 50, 51, 52]);
            // the handle still sees the original prefix: a beam step from it matches the reference
            let step = RaggedStep::beams(&[&root]).unwrap();
            assert_eq!(step.positions(), &[6]);
            for l in 0..LAYERS {
                let q = queries(1, 9 + l as u64, false, &device);
                let out = step
                    .attend(
                        l,
                        &q,
                        &rows_tensor(&[90], l, 0, &device),
                        &rows_tensor(&[90], l, 1, &device),
                        scale(),
                    )
                    .unwrap();
                let want = ref_row(&to_f32(&q).unwrap(), &[0, 1, 2, 3, 4, 5, 90], l);
                let (max, _) = diff(&to_f32(&out).unwrap(), &want);
                assert!(max < 0.012, "snapshot layer {l}: {max}");
            }
            // and the owner extends in place when no handle sees the positions it writes
            let mut owner = KvArena::new(shape(), 16, &device).unwrap();
            append_and_check(&mut owner, &[], &[0, 1, 2], 3, &device);
            let healed = owner.to_beam_kv();
            append_and_check(&mut owner, &[0, 1, 2], &[3], 4, &device);
            let full = owner.to_beam_kv();
            assert_eq!((healed.seq_len(), full.seq_len()), (3, 4));
            assert!(healed.same_arena(&full), "extension keeps one arena");
        }
    }

    /// Runs one ragged step: the new token of row `r` is `new[r]`; checks every layer against the
    /// reference where row `r` attends `ctxs[r] ++ [new[r]]`.
    fn check_step(
        step: &RaggedStep,
        ctxs: &[Vec<usize>],
        new: &[usize],
        seed: u64,
        device: &Device,
    ) {
        assert_eq!(step.rows(), new.len());
        assert_eq!(
            step.positions(),
            ctxs.iter().map(Vec::len).collect::<Vec<_>>()
        );
        for l in 0..LAYERS {
            let q = queries(new.len(), seed + l as u64, false, device);
            let out = step
                .attend(
                    l,
                    &q,
                    &rows_tensor(new, l, 0, device),
                    &rows_tensor(new, l, 1, device),
                    scale(),
                )
                .unwrap();
            assert_eq!(out.dims(), &[new.len(), HQ, 1, HD]);
            let qh = to_f32(&q).unwrap();
            let got = to_f32(&out).unwrap();
            for (r, ctx) in ctxs.iter().enumerate() {
                let mut full = ctx.clone();
                full.push(new[r]);
                let want = ref_row(&qh[r * HQ * HD..(r + 1) * HQ * HD], &full, l);
                let (max, rms) = diff(&got[r * HQ * HD..(r + 1) * HQ * HD], &want);
                assert!(
                    max < 0.012 && rms < 0.004,
                    "layer {l} row {r}: max {max} rms {rms}"
                );
            }
        }
    }

    #[test]
    fn beam_steps_share_prefixes_and_handle_ragged_parents() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 10, &device).unwrap(); // small: forces growth
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4, 5], 1, &device);
            let root = arena.to_beam_kv();
            let prefix: Vec<usize> = (0..6).collect();

            // step 1: siblings of one parent (B = 3), new tokens 10, 11, 12
            let s1 = RaggedStep::beams(&[&root, &root, &root]).unwrap();
            check_step(
                &s1,
                &[prefix.clone(), prefix.clone(), prefix.clone()],
                &[10, 11, 12],
                100,
                &device,
            );
            let kids = s1.finish(true).unwrap();
            assert_eq!(
                kids.iter().map(BeamKvHandle::seq_len).collect::<Vec<_>>(),
                [7, 7, 7]
            );
            assert!(kids[0].same_arena(&root));

            // the children's contexts gather to prefix ++ own token, in logical order
            for (i, kid) in kids.iter().enumerate() {
                let toks: Vec<usize> = (0..6).chain([10 + i]).collect();
                for l in 0..LAYERS {
                    let (k, v) = kid.gather_layer(l).unwrap();
                    assert_eq!(k.dims(), &[1, N_KV, 7, HD]);
                    assert_eq!(
                        to_f32(&k).unwrap(),
                        to_f32(&block_tensor(&toks, l, 0, &device)).unwrap()
                    );
                    assert_eq!(
                        to_f32(&v).unwrap(),
                        to_f32(&block_tensor(&toks, l, 1, &device)).unwrap()
                    );
                }
            }
            assert!(kids[0].gather_layer(LAYERS).is_err());

            // step 2: ragged parents (root of length 6, children of length 7), repeated parents
            let with =
                |extra: usize| -> Vec<usize> { prefix.iter().copied().chain([extra]).collect() };
            let s2 = RaggedStep::beams(&[&kids[2], &root, &kids[0], &kids[2]]).unwrap();
            check_step(
                &s2,
                &[with(12), prefix.clone(), with(10), with(12)],
                &[20, 21, 22, 23],
                200,
                &device,
            );
            let grand = s2.finish(true).unwrap();
            assert_eq!(
                grand.iter().map(BeamKvHandle::seq_len).collect::<Vec<_>>(),
                [8, 7, 8, 8]
            );

            // parents are never mutated: stepping from a parent again gives the same answer
            let s3 = RaggedStep::beams(&[&kids[0], &grand[0], &grand[1]]).unwrap();
            check_step(
                &s3,
                &[
                    with(10),
                    vec![0, 1, 2, 3, 4, 5, 12, 20],
                    vec![0, 1, 2, 3, 4, 5, 21],
                ],
                &[30, 31, 32],
                300,
                &device,
            );
            // a step that is not kept claims nothing: the next step reuses its positions
            drop(s3);
            let s4 = RaggedStep::beams(&[&grand[3], &grand[2]]).unwrap();
            check_step(
                &s4,
                &[
                    vec![0, 1, 2, 3, 4, 5, 12, 23],
                    vec![0, 1, 2, 3, 4, 5, 10, 22],
                ],
                &[40, 41],
                400,
                &device,
            );
            assert!(s4.finish(false).unwrap().is_empty());
            let s5 = RaggedStep::beams(&[&grand[3]]).unwrap();
            check_step(&s5, &[vec![0, 1, 2, 3, 4, 5, 12, 23]], &[42], 500, &device);
            drop(s5);

            // children outlive the owner and their parents
            let (g0, k2) = (grand[0].clone(), kids[2].clone());
            drop((grand, kids, root, arena));
            let s6 = RaggedStep::beams(&[&g0, &k2]).unwrap();
            check_step(
                &s6,
                &[vec![0, 1, 2, 3, 4, 5, 12, 20], with(12)],
                &[60, 61],
                600,
                &device,
            );
        }
    }

    #[test]
    fn only_one_step_is_in_flight_per_arena() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 8, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2], 1, &device);
            let root = arena.to_beam_kv();
            let first = RaggedStep::beams(&[&root]).unwrap();
            // a second ragged step, a candidate pass and the owner's append are refused meanwhile
            assert!(RaggedStep::beams(&[&root, &root]).is_err());
            assert!(RaggedStep::candidates(&root, &[2]).is_err());
            assert!(arena.begin(1).is_err());
            drop(first);
            // released by a drop, by finish with and without the children, and by a failed plan
            let s = RaggedStep::beams(&[&root]).unwrap();
            assert!(s.finish(false).unwrap().is_empty());
            assert!(RaggedStep::new(&[RowParent::Row(0)]).is_err());
            let s = RaggedStep::beams(&[&root]).unwrap();
            let kids = s.finish(true).unwrap();
            // the grown arena is the same lineage: a step that grows it holds the claim of both
            let many: Vec<&BeamKvHandle> = vec![&kids[0]; 20];
            let grower = RaggedStep::beams(&many).unwrap();
            assert!(
                RaggedStep::beams(&[&root]).is_err(),
                "still one lineage after growth"
            );
            assert!(root.same_arena(&kids[0]));
            drop(grower);
            assert!(RaggedStep::beams(&[&root]).is_ok());
        }
    }

    #[test]
    fn an_empty_prefix_is_a_valid_root() {
        // `ensure_prefix_cached([])` leaves the cache empty: a step from it sees only its own
        // token.
        for device in devices() {
            let arena = KvArena::new(shape(), 8, &device).unwrap();
            let root = arena.to_beam_kv();
            assert_eq!(root.seq_len(), 0);
            let step = RaggedStep::beams(&[&root, &root]).unwrap();
            check_step(&step, &[vec![], vec![]], &[5, 6], 21, &device);
            let kids = step.finish(true).unwrap();
            assert_eq!(
                kids.iter().map(BeamKvHandle::seq_len).collect::<Vec<_>>(),
                [1, 1]
            );
            let next = RaggedStep::beams(&[&kids[1], &root]).unwrap();
            check_step(&next, &[vec![6], vec![]], &[7, 8], 22, &device);
        }
    }

    #[test]
    fn an_empty_parent_of_another_arena_is_imported_without_a_copy() {
        // A foreign parent of no token has nothing to gather (a zero-length gather panics on Metal
        // and poisons the device for the process): its row sees only its own token.
        for device in devices() {
            let a = KvArena::new(shape(), 4, &device).unwrap(); // no token
            let mut b = KvArena::new(shape(), 16, &device).unwrap();
            append_and_check(&mut b, &[], &[40, 41, 42], 1, &device);
            let (ra, rb) = (a.to_beam_kv(), b.to_beam_kv());
            assert!(!ra.same_arena(&rb));
            let p: Vec<usize> = vec![40, 41, 42];

            // the empty foreign parent after, before and around non-empty ones
            let s1 = RaggedStep::beams(&[&rb, &ra]).unwrap();
            check_step(&s1, &[p.clone(), vec![]], &[60, 61], 2, &device);
            let kids1 = s1.finish(true).unwrap();
            let s2 = RaggedStep::beams(&[&ra, &rb]).unwrap();
            check_step(&s2, &[vec![], p.clone()], &[62, 63], 3, &device);
            let kids2 = s2.finish(true).unwrap();
            let s3 = RaggedStep::beams(&[&ra, &rb, &ra]).unwrap();
            check_step(&s3, &[vec![], p.clone(), vec![]], &[64, 65, 66], 4, &device);
            drop(s3);

            // the children of both lineages (and the empty roots) keep working as parents
            let s4 = RaggedStep::beams(&[&kids1[1], &kids2[0], &ra, &kids1[0], &rb]).unwrap();
            let with = |extra: usize| -> Vec<usize> { p.iter().copied().chain([extra]).collect() };
            check_step(
                &s4,
                &[vec![61], vec![62], vec![], with(60), p.clone()],
                &[70, 71, 72, 73, 74],
                5,
                &device,
            );
            let kids4 = s4.finish(true).unwrap();
            assert_eq!(
                kids4.iter().map(BeamKvHandle::seq_len).collect::<Vec<_>>(),
                [2, 2, 1, 5, 4]
            );
            // and the gathered contexts are exact (the child of an empty parent holds only its
            // own token)
            for (kid, toks) in kids4.iter().zip([
                vec![61usize, 70],
                vec![62, 71],
                vec![72],
                with(60).into_iter().chain([73]).collect(),
                with(74),
            ]) {
                for l in 0..LAYERS {
                    let (k, v) = kid.gather_layer(l).unwrap();
                    assert_eq!(
                        to_f32(&k).unwrap(),
                        to_f32(&block_tensor(&toks, l, 0, &device)).unwrap()
                    );
                    assert_eq!(
                        to_f32(&v).unwrap(),
                        to_f32(&block_tensor(&toks, l, 1, &device)).unwrap()
                    );
                }
            }
        }
    }

    #[test]
    fn gather_of_an_empty_handle_is_empty_and_a_step_of_no_tokens_changes_nothing() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 8, &device).unwrap();
            let empty = arena.to_beam_kv();
            for l in 0..LAYERS {
                let (k, v) = empty.gather_layer(l).unwrap();
                assert_eq!(k.dims(), &[1, N_KV, 0, HD]);
                assert_eq!((v.dims(), k.dtype()), (&[1, N_KV, 0, HD][..], DType::F16));
                assert_eq!(to_f32(&k).unwrap().len(), 0);
            }
            assert!(empty.gather_layer(LAYERS).is_err());

            // a step of no tokens (an empty prefill) appends nothing and attends nothing
            let attend_nothing = |step: &CachedStep| {
                for l in 0..LAYERS {
                    let q = queries(0, 1, true, &device);
                    let kv = block_tensor(&[], l, 0, &device);
                    let out = step.attend(l, &q, &kv, &kv, scale()).unwrap();
                    assert_eq!(out.dims(), &[1, HQ, 0, HD]);
                }
            };
            let step = arena.begin(0).unwrap();
            attend_nothing(&step);
            arena.commit(step).unwrap();
            assert!(arena.is_empty());
            // ... also on a filled arena, which stays as it was
            append_and_check(&mut arena, &[], &[0, 1, 2], 2, &device);
            let step = arena.begin(0).unwrap();
            attend_nothing(&step);
            arena.commit(step).unwrap();
            assert_cached(&arena, &[0, 1, 2]);
        }
    }

    /// A small deterministic generator (an LCG) for the randomized test.
    struct Lcg(u64);

    impl Lcg {
        /// A number in `0..bound`.
        fn below(&mut self, bound: usize) -> usize {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            ((self.0 >> 33) as usize) % bound
        }
    }

    #[test]
    fn randomized_steps_over_mixed_lineages_and_empty_roots_match_the_reference() {
        // Roots in four arenas (two of them empty, one that has to grow while it is filled), and
        // random steps whose rows extend random members of a pool of handles from all of them:
        // every step mixes lineages and, often, empty parents.
        for device in devices() {
            let mut rng = Lcg(0x5eed);
            let prompts: [Vec<usize>; 4] = [vec![], vec![0, 1, 2], vec![], (10..19).collect()];
            let mut pool: Vec<(BeamKvHandle, Vec<usize>)> = Vec::new();
            let mut owners = Vec::new();
            for (i, prompt) in prompts.iter().enumerate() {
                let mut arena = KvArena::new(shape(), if i == 3 { 4 } else { 8 }, &device).unwrap();
                if !prompt.is_empty() {
                    append_and_check(&mut arena, &[], prompt, 1 + i as u64, &device);
                }
                pool.push((arena.to_beam_kv(), prompt.clone()));
                owners.push(arena);
            }
            let mut next_tok = 100;
            for round in 0..30u64 {
                let rows = 1 + rng.below(6);
                let picks: Vec<usize> = (0..rows).map(|_| rng.below(pool.len())).collect();
                let parents: Vec<&BeamKvHandle> = picks.iter().map(|&i| &pool[i].0).collect();
                let ctxs: Vec<Vec<usize>> = picks.iter().map(|&i| pool[i].1.clone()).collect();
                let new: Vec<usize> = (next_tok..next_tok + rows).collect();
                next_tok += rows;
                let step = RaggedStep::beams(&parents).unwrap();
                check_step(&step, &ctxs, &new, 1000 + round, &device);
                if rng.below(3) != 0 {
                    for ((kid, mut ctx), tok) in
                        step.finish(true).unwrap().into_iter().zip(ctxs).zip(new)
                    {
                        ctx.push(tok);
                        if pool.len() >= 14 {
                            // forget a random descendant, never one of the four roots
                            let victim = 4 + rng.below(pool.len() - 4);
                            pool.swap_remove(victim);
                        }
                        pool.push((kid, ctx));
                    }
                }
            }
        }
    }

    #[test]
    fn candidates_are_causal_chains_over_the_shared_prompt() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 32, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4], 1, &device);
            let root = arena.to_beam_kv();
            let steps = [3usize, 1, 2];
            let step = RaggedStep::candidates(&root, &steps).unwrap();
            assert_eq!(step.rows(), 6);
            assert_eq!(step.positions(), &[5, 6, 7, 5, 5, 6]);
            // candidate 0 = tokens 10 11 12, candidate 1 = 20, candidate 2 = 30 31
            let toks = [10usize, 11, 12, 20, 30, 31];
            let ctxs: Vec<Vec<usize>> = vec![
                vec![0, 1, 2, 3, 4],
                vec![0, 1, 2, 3, 4, 10],
                vec![0, 1, 2, 3, 4, 10, 11],
                vec![0, 1, 2, 3, 4],
                vec![0, 1, 2, 3, 4],
                vec![0, 1, 2, 3, 4, 30],
            ];
            check_step(&step, &ctxs, &toks, 7, &device);
            assert!(step.finish(false).unwrap().is_empty());
            // the arena is unchanged by the pass
            let again = RaggedStep::candidates(&root, &[2]).unwrap();
            check_step(
                &again,
                &[vec![0, 1, 2, 3, 4], vec![0, 1, 2, 3, 4, 77]],
                &[77, 78],
                8,
                &device,
            );
            assert!(RaggedStep::new(&[]).is_err());
            assert!(RaggedStep::new(&[RowParent::Row(0)]).is_err());
            assert!(RaggedStep::new(&[RowParent::Handle(&root), RowParent::Row(1)]).is_err());
        }
    }

    #[test]
    fn parents_of_different_arenas_are_imported() {
        for device in devices() {
            // two prompts in two arenas (as after a copy-on-write of the prefix cache)
            let mut a = KvArena::new(shape(), 16, &device).unwrap();
            append_and_check(&mut a, &[], &[0, 1, 2, 3], 1, &device);
            let mut b = KvArena::new(shape(), 16, &device).unwrap();
            append_and_check(&mut b, &[], &[40, 41, 42], 2, &device);
            let (ra, rb) = (a.to_beam_kv(), b.to_beam_kv());
            assert!(!ra.same_arena(&rb));
            // a child in each arena, then a mixed step
            let ca = {
                let s = RaggedStep::beams(&[&ra]).unwrap();
                check_step(&s, &[vec![0, 1, 2, 3]], &[10], 3, &device);
                s.finish(true).unwrap().remove(0)
            };
            let cb = {
                let s = RaggedStep::beams(&[&rb]).unwrap();
                check_step(&s, &[vec![40, 41, 42]], &[50], 4, &device);
                s.finish(true).unwrap().remove(0)
            };
            let mixed = RaggedStep::beams(&[&ca, &cb, &ca, &ra]).unwrap();
            check_step(
                &mixed,
                &[
                    vec![0, 1, 2, 3, 10],
                    vec![40, 41, 42, 50],
                    vec![0, 1, 2, 3, 10],
                    vec![0, 1, 2, 3],
                ],
                &[60, 61, 62, 63],
                5,
                &device,
            );
            let kids = mixed.finish(true).unwrap();
            // the imported contexts keep working as parents
            let next = RaggedStep::beams(&[&kids[1], &kids[0], &kids[3]]).unwrap();
            check_step(
                &next,
                &[
                    vec![40, 41, 42, 50, 61],
                    vec![0, 1, 2, 3, 10, 60],
                    vec![0, 1, 2, 3, 63],
                ],
                &[70, 71, 72],
                6,
                &device,
            );
        }
    }

    #[test]
    fn a_full_arena_grows_and_old_handles_follow_it() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 8, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4, 5], 1, &device);
            let root = arena.to_beam_kv();
            let start_cap = arena.capacity();
            let mut parents = vec![root.clone()];
            let mut ctxs = vec![vec![0usize, 1, 2, 3, 4, 5]];
            let mut next_tok = 100;
            // beams double each step until the arena of 8 positions has to grow several times
            for round in 0..4 {
                let refs: Vec<&BeamKvHandle> = parents.iter().chain(parents.iter()).collect();
                let all_ctx: Vec<Vec<usize>> = ctxs.iter().chain(ctxs.iter()).cloned().collect();
                let new: Vec<usize> = (0..refs.len()).map(|i| next_tok + i).collect();
                next_tok += refs.len();
                let step = RaggedStep::beams(&refs).unwrap();
                check_step(&step, &all_ctx, &new, 10 + round, &device);
                let kids = step.finish(true).unwrap();
                ctxs = all_ctx
                    .iter()
                    .zip(&new)
                    .map(|(c, &n)| c.iter().copied().chain([n]).collect())
                    .collect();
                parents = kids;
            }
            // the root (created before every growth) still works after them
            let s = RaggedStep::beams(&[&root, &parents[0], &parents[5]]).unwrap();
            check_step(
                &s,
                &[vec![0, 1, 2, 3, 4, 5], ctxs[0].clone(), ctxs[5].clone()],
                &[900, 901, 902],
                99,
                &device,
            );
            drop(s);
            // the beams grew the arena: the owner follows it, and as the beams' positions are
            // still held by their handles its next append copies instead of overwriting them
            assert!(arena.capacity() > start_cap);
            append_and_check(&mut arena, &[0, 1, 2, 3, 4, 5], &[7], 55, &device);
            assert!(
                !parents[0].same_arena(&arena.to_beam_kv()),
                "the owner moved to a fresh storage"
            );
            let s = RaggedStep::beams(&[&parents[1]]).unwrap();
            check_step(&s, &[ctxs[1].clone()], &[903], 98, &device);
        }
    }

    #[test]
    fn repeated_decodes_reuse_the_arena_when_no_handle_is_alive() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 24, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3], 1, &device);
            let cap = arena.capacity();
            for round in 0..30u64 {
                let root = arena.to_beam_kv();
                let s = RaggedStep::beams(&[&root, &root, &root, &root]).unwrap();
                let kids = s.finish(true).unwrap();
                let s = RaggedStep::beams(&[&kids[0], &kids[3]]).unwrap();
                let _ = s.finish(true).unwrap();
                assert_eq!(
                    arena.capacity(),
                    cap,
                    "round {round}: the arena must not grow"
                );
            }
            // with the children kept alive their positions are held, so the arena has to grow
            let keep = arena.to_beam_kv();
            let (mut kept, mut kept_tok) = (Vec::new(), Vec::new());
            for round in 0..8usize {
                let s = RaggedStep::beams(&[&keep, &keep, &keep, &keep]).unwrap();
                let new: Vec<usize> = (0..4).map(|i| 200 + round * 4 + i).collect();
                check_step(
                    &s,
                    &vec![vec![0, 1, 2, 3]; 4],
                    &new,
                    20 + round as u64,
                    &device,
                );
                kept.extend(s.finish(true).unwrap());
                kept_tok.extend(new);
            }
            assert!(
                arena.capacity() > cap,
                "32 claimed rows do not fit the arena of {cap}"
            );
            assert!(keep.same_arena(&kept[31]));
            let s = RaggedStep::beams(&[&kept[0], &kept[31]]).unwrap();
            check_step(
                &s,
                &[
                    vec![0, 1, 2, 3, kept_tok[0]],
                    vec![0, 1, 2, 3, kept_tok[31]],
                ],
                &[1, 2],
                3,
                &device,
            );
        }
    }

    #[test]
    fn growth_during_decodes_does_not_leak_positions_across_rounds() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 8, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3], 1, &device);
            let mut caps = Vec::new();
            for round in 0..12u64 {
                let root = arena.to_beam_kv();
                let rows: Vec<&BeamKvHandle> = vec![&root; 12];
                let step = RaggedStep::beams(&rows).unwrap();
                let new: Vec<usize> = (0..12).map(|i| 300 + i).collect();
                check_step(
                    &step,
                    &vec![vec![0, 1, 2, 3]; 12],
                    &new,
                    40 + round,
                    &device,
                );
                let kids = step.finish(true).unwrap();
                // a second step on the grown arena, then everything is dropped
                let s2 = RaggedStep::beams(&[&kids[0], &kids[11]]).unwrap();
                check_step(
                    &s2,
                    &[vec![0, 1, 2, 3, 300], vec![0, 1, 2, 3, 311]],
                    &[400, 401],
                    70 + round,
                    &device,
                );
                let _ = s2.finish(true).unwrap();
                caps.push(arena.capacity());
            }
            assert!(
                caps[0] > 8,
                "the first round had to grow the arena: {caps:?}"
            );
            assert!(
                caps.iter().all(|&c| c == caps[0]),
                "later rounds reuse the grown arena: {caps:?}"
            );
            // the owner can keep going on the grown arena (it adopts it)
            append_and_check(&mut arena, &[0, 1, 2, 3], &[9], 5, &device);
            assert_cached(&arena, &[0, 1, 2, 3, 9]);
            assert_eq!(arena.capacity(), caps[0]);
        }
    }

    /// The handle gathers exactly the keys and values of `toks`, in this order, in every layer.
    fn assert_gathers(handle: &BeamKvHandle, toks: &[usize], device: &Device) {
        assert_eq!(handle.seq_len(), toks.len());
        let same = |got: &Tensor, want: &Tensor, what: &str, l: usize| {
            // exact: the arena stores the very values that were appended
            let (got, want) = (to_f32(got).unwrap(), to_f32(want).unwrap());
            let differ = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a.to_bits() != b.to_bits());
            assert!(
                differ.is_none(),
                "{what} of layer {l} of {toks:?}: first difference at {differ:?}"
            );
        };
        for l in 0..LAYERS {
            let (k, v) = handle.gather_layer(l).unwrap();
            assert_eq!(k.dims(), &[1, N_KV, toks.len(), HD]);
            same(&k, &block_tensor(toks, l, 0, device), "keys", l);
            same(&v, &block_tensor(toks, l, 1, device), "values", l);
        }
    }

    /// The positions the accounting holds are exactly those that the owners and the handles can
    /// still read (per lineage): none leaked, none given back too early.
    fn assert_accounted(owners: &[&KvArena], handles: &[&BeamKvHandle]) {
        use std::collections::BTreeSet;
        let mut lineages: Vec<(Arc<Positions>, BTreeSet<usize>)> = Vec::new();
        let mut index = |p: &Arc<Positions>| -> usize {
            lineages
                .iter()
                .position(|(q, _)| Arc::ptr_eq(p, q))
                .unwrap_or_else(|| {
                    lineages.push((Arc::clone(p), BTreeSet::new()));
                    lineages.len() - 1
                })
        };
        let mut wanted: Vec<(usize, usize, Vec<u32>)> = Vec::new();
        for o in owners {
            wanted.push((
                index(&o.storage.positions),
                0,
                (0..o.offset).map(|p| p as u32).collect(),
            ));
        }
        for h in handles {
            let mut own: Vec<u32> = (h.lo..h.hi).map(|p| p as u32).collect();
            own.extend(chain_positions(h.chain.as_ref()));
            wanted.push((index(&h.store.positions), 0, own));
        }
        for (i, _, positions) in wanted {
            lineages[i]
                .1
                .extend(positions.into_iter().map(|p| p as usize));
        }
        for (positions, want) in &lineages {
            let got: BTreeSet<usize> = positions
                .snapshot()
                .iter()
                .enumerate()
                .filter(|(_, r)| **r > 0)
                .map(|(p, _)| p)
                .collect();
            assert_eq!(&got, want, "held positions of a lineage");
        }
    }

    #[test]
    fn dead_beams_give_their_positions_back_while_a_replay_cache_keeps_the_arena_alive() {
        // The decodes of one session on one prefix: the beams of every decode are dropped, but
        // the cache of the beam search holds handles of the last decode while the next one runs,
        // so the arena always has live handles. The old rule (positions come back when no handle
        // is alive) never reclaimed anything here and the window grew with every decode.
        for device in devices() {
            let mut arena = KvArena::new(shape(), 160, &device).unwrap();
            let prompt: Vec<usize> = (0..5).collect();
            append_and_check(&mut arena, &[], &prompt, 1, &device);
            let capacity = arena.capacity();
            let mut cache: Vec<(BeamKvHandle, Vec<usize>)> = Vec::new();
            let mut next_tok = 100;
            let mut widest = 0;
            for round in 0..40u64 {
                let root = arena.to_beam_kv();
                let mut beams: Vec<(BeamKvHandle, Vec<usize>)> = vec![(root, prompt.clone())];
                let mut saved: Vec<(BeamKvHandle, Vec<usize>)> = Vec::new();
                for depth in 0..4u64 {
                    let rows = 6;
                    let parents: Vec<&BeamKvHandle> =
                        (0..rows).map(|i| &beams[i % beams.len()].0).collect();
                    let ctxs: Vec<Vec<usize>> = (0..rows)
                        .map(|i| beams[i % beams.len()].1.clone())
                        .collect();
                    let new: Vec<usize> = (next_tok..next_tok + rows).collect();
                    next_tok += rows;
                    let step = RaggedStep::beams(&parents).unwrap();
                    check_step(&step, &ctxs, &new, 100 * round + depth, &device);
                    let kids = step.finish(true).unwrap();
                    let mut next_beams = Vec::new();
                    for (i, (kid, (mut ctx, tok))) in
                        kids.into_iter().zip(ctxs.into_iter().zip(new)).enumerate()
                    {
                        ctx.push(tok);
                        if i % 2 == 0 {
                            next_beams.push((kid.clone(), ctx.clone()));
                        }
                        if i % 3 == 0 {
                            saved.push((kid, ctx));
                        }
                    }
                    beams = next_beams;
                }
                // the previous cache dies only now, after this decode ran with it alive
                drop(beams);
                cache = saved;
                widest = widest.max(arena.window());
                let handles: Vec<&BeamKvHandle> = cache.iter().map(|c| &c.0).collect();
                assert_accounted(&[&arena], &handles);
            }
            assert_eq!(arena.capacity(), capacity, "the arena must not grow");
            assert!(
                widest <= 5 + positions::OWNER_RESERVE + 60,
                "the window reached {widest} positions"
            );
            for (handle, ctx) in &cache {
                assert_gathers(handle, ctx, &device);
            }
            drop(cache);
            assert_eq!(
                (arena.live_positions(), arena.window()),
                (prompt.len(), prompt.len())
            );
        }
    }

    #[test]
    fn the_owner_extends_its_prefix_in_place_while_beams_of_the_last_search_are_alive() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 200, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2], 1, &device);
            let root = arena.to_beam_kv();
            let step = RaggedStep::beams(&[&root, &root, &root]).unwrap();
            check_step(&step, &vec![vec![0, 1, 2]; 3], &[10, 11, 12], 2, &device);
            let kids = step.finish(true).unwrap();
            let storage = Arc::as_ptr(&arena.storage);
            // the beams hold positions above the owner's reserve: the owner appends below them
            append_and_check(&mut arena, &[0, 1, 2], &[3, 4], 3, &device);
            assert_eq!(Arc::as_ptr(&arena.storage), storage, "appended in place");
            assert!(kids[0].same_arena(&arena.to_beam_kv()));
            // the old handles still see the old prefix, the new root the longer one
            assert_gathers(&root, &[0, 1, 2], &device);
            assert_gathers(&kids[1], &[0, 1, 2, 11], &device);
            assert_gathers(&arena.to_beam_kv(), &[0, 1, 2, 3, 4], &device);
            let next = RaggedStep::beams(&[&kids[2], &arena.to_beam_kv()]).unwrap();
            check_step(
                &next,
                &[vec![0, 1, 2, 12], vec![0, 1, 2, 3, 4]],
                &[20, 21],
                4,
                &device,
            );
            let all: Vec<BeamKvHandle> = next.finish(true).unwrap();
            let mut handles: Vec<&BeamKvHandle> = kids.iter().chain(&all).collect();
            handles.push(&root);
            assert_accounted(&[&arena], &handles);
        }
    }

    #[test]
    fn a_rewind_is_in_place_unless_a_handle_still_sees_what_it_overwrites() {
        for device in devices() {
            let mut arena = KvArena::new(shape(), 32, &device).unwrap();
            append_and_check(&mut arena, &[], &[0, 1, 2, 3, 4, 5], 1, &device);
            // nobody holds the prefix: rewinding and appending stays in the same storage
            let storage = Arc::as_ptr(&arena.storage);
            arena.truncate(2).unwrap();
            append_and_check(&mut arena, &[0, 1], &[50, 51], 2, &device);
            assert_eq!(Arc::as_ptr(&arena.storage), storage);
            assert_cached(&arena, &[0, 1, 50, 51]);
            // a root that sees positions 2.. : the append that would overwrite them forks, the
            // append beyond them does not
            let root = arena.to_beam_kv();
            arena.truncate(4).unwrap();
            append_and_check(&mut arena, &[0, 1, 50, 51], &[60], 3, &device);
            assert_eq!(
                Arc::as_ptr(&arena.storage),
                storage,
                "positions 4.. are nobody's"
            );
            assert!(root.same_arena(&arena.to_beam_kv()));
            arena.truncate(3).unwrap();
            append_and_check(&mut arena, &[0, 1, 50], &[70, 71], 4, &device);
            assert_ne!(
                Arc::as_ptr(&arena.storage),
                storage,
                "position 3 is the root's"
            );
            assert!(!root.same_arena(&arena.to_beam_kv()));
            assert_cached(&arena, &[0, 1, 50, 70, 71]);
            assert_gathers(&root, &[0, 1, 50, 51], &device);
            // the root is gone: the next rewind of the new storage is in place again
            drop(root);
            let fresh = Arc::as_ptr(&arena.storage);
            arena.truncate(1).unwrap();
            append_and_check(&mut arena, &[0], &[80], 5, &device);
            assert_eq!(Arc::as_ptr(&arena.storage), fresh);
            assert_cached(&arena, &[0, 80]);
        }
    }

    #[test]
    fn clones_of_the_owner_hold_their_own_prefix() {
        for device in devices() {
            let mut a = KvArena::new(shape(), 32, &device).unwrap();
            append_and_check(&mut a, &[], &[0, 1, 2, 3], 1, &device);
            let mut b = a.clone();
            // the clone extends past the original: in place (nobody sees beyond 4), the original
            // keeps its four positions
            append_and_check(&mut b, &[0, 1, 2, 3], &[4], 2, &device);
            assert_cached(&a, &[0, 1, 2, 3]);
            assert_cached(&b, &[0, 1, 2, 3, 4]);
            assert_accounted(&[&a, &b], &[]);
            // the original now appends over position 4, which the clone sees: it forks
            append_and_check(&mut a, &[0, 1, 2, 3], &[9], 3, &device);
            assert_cached(&a, &[0, 1, 2, 3, 9]);
            assert_cached(&b, &[0, 1, 2, 3, 4]);
            assert_accounted(&[&a, &b], &[]);
            // rewinding one does not touch the other
            b.truncate(2).unwrap();
            assert_cached(&a, &[0, 1, 2, 3, 9]);
            assert_cached(&b, &[0, 1]);
            drop(a);
            assert_cached(&b, &[0, 1]);
            drop(b);
        }
    }

    #[test]
    fn imported_contexts_and_every_lineage_are_released_with_their_handles() {
        for device in devices() {
            let mut a = KvArena::new(shape(), 24, &device).unwrap();
            append_and_check(&mut a, &[], &[0, 1, 2], 1, &device);
            let mut b = KvArena::new(shape(), 24, &device).unwrap();
            append_and_check(&mut b, &[], &[40, 41], 2, &device);
            let (ra, rb) = (a.to_beam_kv(), b.to_beam_kv());
            let lineage_a = Arc::clone(&a.storage.positions);
            let lineage_b = Arc::clone(&b.storage.positions);
            // a step of arena a with the root of b: b's context is copied into a
            let s = RaggedStep::beams(&[&ra, &rb, &rb]).unwrap();
            check_step(
                &s,
                &[vec![0, 1, 2], vec![40, 41], vec![40, 41]],
                &[10, 11, 12],
                3,
                &device,
            );
            let kids = s.finish(true).unwrap();
            assert!(kids[0].same_arena(&kids[1]) && kids[1].same_arena(&kids[2]));
            // a copy of b's context (2 positions) and the three rows, besides a's prefix
            assert_eq!(lineage_a.held(), 3 + 2 + 3);
            assert_accounted(&[&a, &b], &[&ra, &rb, &kids[0], &kids[1], &kids[2]]);
            // the copy is shared by the two children of b: it goes with the last of them
            let [k0, k1, k2]: [BeamKvHandle; 3] = kids.try_into().unwrap();
            drop(k1);
            assert_eq!(lineage_a.held(), 3 + 2 + 2);
            drop(k2);
            assert_eq!(lineage_a.held(), 3 + 1);
            let grandchild = {
                let s = RaggedStep::beams(&[&k0]).unwrap();
                check_step(&s, &[vec![0, 1, 2, 10]], &[20], 4, &device);
                s.finish(true).unwrap().remove(0)
            };
            drop(k0);
            assert_eq!(
                lineage_a.held(),
                3 + 2,
                "the parent's row lives in its child's chain"
            );
            assert_gathers(&grandchild, &[0, 1, 2, 10, 20], &device);
            drop(grandchild);
            drop((ra, rb));
            assert_eq!(lineage_a.held(), 3, "only the owner's prefix is left");
            drop((a, b));
            assert_eq!((lineage_a.held(), lineage_b.held()), (0, 0));
            assert_eq!((lineage_a.window(), lineage_b.window()), (0, 0));
        }
    }

    #[test]
    fn a_chain_of_a_million_beams_is_dropped_without_recursion() {
        let positions = Arc::new(Positions::default());
        let n = 1_000_000usize;
        positions.retain(0, n);
        let mut chain: Option<Arc<ChainNode>> = None;
        for i in 0..n {
            chain = Some(Arc::new(ChainNode {
                parent: chain,
                pos: u32::try_from(i).unwrap(),
                depth: u32::try_from(i + 1).unwrap(),
                positions: Arc::clone(&positions),
            }));
        }
        // a branch that shares the first half keeps it alive
        let mut half = chain.as_ref().map(Arc::clone);
        for _ in 0..n / 2 {
            half = half.and_then(|c| c.parent.clone());
        }
        drop(chain);
        assert_eq!(positions.held(), n / 2);
        drop(half);
        assert_eq!((positions.held(), positions.window()), (0, 0));
    }

    #[test]
    fn handles_may_be_dropped_on_another_thread_while_the_owner_steps() {
        let device = Device::Cpu;
        let mut arena = KvArena::new(shape(), 64, &device).unwrap();
        append_and_check(&mut arena, &[], &[0, 1, 2, 3], 1, &device);
        let lineage = Arc::clone(&arena.storage.positions);
        let (tx, rx) = std::sync::mpsc::channel::<Vec<BeamKvHandle>>();
        let dropper = std::thread::spawn(move || {
            let mut n = 0;
            while let Ok(batch) = rx.recv() {
                n += batch.len();
                drop(batch);
            }
            n
        });
        let mut next_tok = 100;
        for round in 0..60u64 {
            let root = arena.to_beam_kv();
            let rows = 1 + usize::try_from(round % 5).unwrap();
            let parents: Vec<&BeamKvHandle> = vec![&root; rows];
            let new: Vec<usize> = (next_tok..next_tok + rows).collect();
            next_tok += rows;
            let step = RaggedStep::beams(&parents).unwrap();
            check_step(&step, &vec![vec![0, 1, 2, 3]; rows], &new, round, &device);
            let kids = step.finish(true).unwrap();
            tx.send(kids).unwrap();
        }
        drop(tx);
        assert_eq!(
            dropper.join().unwrap(),
            (1..=5).cycle().take(60).sum::<usize>()
        );
        assert_eq!((lineage.held(), lineage.window()), (4, 4));
    }

    // The cases the randomized test counts (indices into its `seen`).
    const KEPT: usize = 0;
    const DROPPED: usize = 1;
    const IMPORTED: usize = 2;
    const FORKED: usize = 3;
    const GREW: usize = 4;
    const IN_PLACE: usize = 5;
    const CANDIDATES: usize = 6;

    #[test]
    fn randomized_operations_never_lose_or_leak_a_position() {
        // Beams that keep and drop children, owners that append, rewind and clone, a second arena
        // whose handles are mixed in, handles dropped in any order: after every operation the
        // positions that are held are exactly the positions that something can still read, and
        // every handle still gathers the tokens of its model.
        for device in devices() {
            for seed in 1..=3u64 {
                let mut rng = Lcg(0x9e37 * seed);
                let mut next_tok = 1000usize;
                let mut owners: Vec<(KvArena, Vec<usize>)> = Vec::new();
                for (i, n) in [3usize, 2].into_iter().enumerate() {
                    let mut arena = KvArena::new(shape(), 8 + 4 * i, &device).unwrap();
                    let toks: Vec<usize> = (next_tok..next_tok + n).collect();
                    next_tok += n;
                    append_and_check(&mut arena, &[], &toks, seed + i as u64, &device);
                    owners.push((arena, toks));
                }
                let mut pool: Vec<(BeamKvHandle, Vec<usize>)> = Vec::new();
                let mut lineages: Vec<Arc<Positions>> = Vec::new();
                // how often each interesting thing happened (the test must reach them all)
                let mut seen = [0usize; 7];
                for op in 0..160u64 {
                    let capacities: Vec<usize> = owners.iter().map(|o| o.0.capacity()).collect();
                    match rng.below(100) {
                        0..=34 if !pool.is_empty() => {
                            // a beam step over random parents of any lineage
                            let rows = 1 + rng.below(6);
                            let picks: Vec<usize> =
                                (0..rows).map(|_| rng.below(pool.len())).collect();
                            let parents: Vec<&BeamKvHandle> =
                                picks.iter().map(|&i| &pool[i].0).collect();
                            let ctxs: Vec<Vec<usize>> =
                                picks.iter().map(|&i| pool[i].1.clone()).collect();
                            let new: Vec<usize> = (next_tok..next_tok + rows).collect();
                            next_tok += rows;
                            let step = RaggedStep::beams(&parents).unwrap();
                            check_step(&step, &ctxs, &new, 7 * op, &device);
                            seen[IMPORTED] += usize::from(!step.imports.is_empty());
                            if rng.below(4) != 0 {
                                seen[KEPT] += 1;
                                for ((kid, mut ctx), tok) in
                                    step.finish(true).unwrap().into_iter().zip(ctxs).zip(new)
                                {
                                    ctx.push(tok);
                                    pool.push((kid, ctx));
                                }
                            } else {
                                seen[DROPPED] += 1;
                                drop(step);
                            }
                        }
                        35..=49 if !pool.is_empty() => {
                            for _ in 0..=rng.below(3) {
                                if !pool.is_empty() {
                                    let victim = rng.below(pool.len());
                                    pool.swap_remove(victim);
                                }
                            }
                        }
                        50..=61 => {
                            // an owner (or a clone) appends 1..4 new tokens
                            let o = rng.below(owners.len());
                            let n = 1 + rng.below(4);
                            let toks: Vec<usize> = (next_tok..next_tok + n).collect();
                            next_tok += n;
                            let (arena, cached) = &mut owners[o];
                            let before = Arc::as_ptr(&arena.storage);
                            append_and_check(arena, cached, &toks, 11 * op, &device);
                            cached.extend(toks);
                            if Arc::as_ptr(&arena.storage) == before {
                                seen[IN_PLACE] += 1;
                            } else {
                                seen[FORKED] += 1;
                            }
                        }
                        62..=71 => {
                            // an owner rewinds
                            let o = rng.below(owners.len());
                            let (arena, cached) = &mut owners[o];
                            let keep = rng.below(cached.len() + 1);
                            arena.truncate(keep).unwrap();
                            cached.truncate(keep);
                            assert_cached(arena, cached);
                        }
                        72..=81 => {
                            // a new root from an owner
                            let o = rng.below(owners.len());
                            let (arena, cached) = &owners[o];
                            pool.push((arena.to_beam_kv(), cached.clone()));
                        }
                        82..=85 if owners.len() < 5 => {
                            let o = rng.below(owners.len());
                            let copy = (owners[o].0.clone(), owners[o].1.clone());
                            owners.push(copy);
                        }
                        86..=89 if owners.len() > 2 => {
                            let o = 2 + rng.below(owners.len() - 2);
                            owners.swap_remove(o);
                        }
                        90..=94 if !pool.is_empty() => {
                            // a candidate pass over one handle, never kept
                            let (root, ctx) = &pool[rng.below(pool.len())];
                            let steps = [1 + rng.below(3), 1 + rng.below(2)];
                            let step = RaggedStep::candidates(root, &steps).unwrap();
                            let toks: Vec<usize> =
                                (next_tok..next_tok + steps[0] + steps[1]).collect();
                            next_tok += toks.len();
                            let mut ctxs = Vec::new();
                            let mut at = 0;
                            for &n in &steps {
                                for j in 0..n {
                                    let mut c = ctx.clone();
                                    c.extend(&toks[at..at + j]);
                                    ctxs.push(c);
                                }
                                at += n;
                            }
                            check_step(&step, &ctxs, &toks, 13 * op, &device);
                            seen[CANDIDATES] += 1;
                            assert!(step.finish(false).unwrap().is_empty());
                        }
                        _ => {
                            // the contents of a few handles and of every owner
                            for _ in 0..3 {
                                if !pool.is_empty() {
                                    let (handle, ctx) = &pool[rng.below(pool.len())];
                                    assert_gathers(handle, ctx, &device);
                                }
                            }
                            for (arena, cached) in &owners {
                                assert_cached(arena, cached);
                            }
                        }
                    }
                    if pool.len() > 28 {
                        pool.swap_remove(rng.below(pool.len()));
                    }
                    // an arena that got bigger without moving: the beams (or the owner) grew it
                    if owners.len() == capacities.len() {
                        seen[GREW] += owners
                            .iter()
                            .zip(&capacities)
                            .filter(|(o, c)| o.0.capacity() > **c)
                            .count();
                    }
                    let arenas: Vec<&KvArena> = owners.iter().map(|o| &o.0).collect();
                    let handles: Vec<&BeamKvHandle> = pool.iter().map(|p| &p.0).collect();
                    assert_accounted(&arenas, &handles);
                    for arena in &arenas {
                        assert!(arena.window() <= arena.capacity().max(arena.window()));
                        if !lineages
                            .iter()
                            .any(|l| Arc::ptr_eq(l, &arena.storage.positions))
                        {
                            lineages.push(Arc::clone(&arena.storage.positions));
                        }
                    }
                    for h in &handles {
                        if !lineages.iter().any(|l| Arc::ptr_eq(l, &h.store.positions)) {
                            lineages.push(Arc::clone(&h.store.positions));
                        }
                    }
                }
                for (handle, ctx) in &pool {
                    assert_gathers(handle, ctx, &device);
                }
                eprintln!(
                    "randomized reclamation seed {seed} on {device:?}: {seen:?} (kept, dropped, \
                     imported, forked, grew, in place, candidates)"
                );
                assert!(
                    seen.iter().all(|&n| n > 0),
                    "seed {seed}: an interesting case was never reached: {seen:?}"
                );
                drop((pool, owners));
                for (i, lineage) in lineages.iter().enumerate() {
                    assert_eq!(
                        (lineage.held(), lineage.window()),
                        (0, 0),
                        "seed {seed}: lineage {i} leaked"
                    );
                }
            }
        }
    }

    #[test]
    fn cloning_a_handle_is_a_reference_count_bump() {
        let device = Device::Cpu;
        let mut arena = KvArena::new(shape(), 64, &device).unwrap();
        let toks: Vec<usize> = (0..20).collect();
        append_and_check(&mut arena, &[], &toks, 1, &device);
        let root = arena.to_beam_kv();
        let s = RaggedStep::beams(&[&root]).unwrap();
        let kid = s.finish(true).unwrap().remove(0);
        let start = std::time::Instant::now();
        let n = 10_000;
        for _ in 0..n {
            let c = std::hint::black_box(kid.clone());
            drop(c);
        }
        let per_clone = start.elapsed() / n;
        eprintln!("BeamKvHandle::clone of a 21-token context: {per_clone:?}");
        assert!(
            per_clone < std::time::Duration::from_micros(10),
            "clone took {per_clone:?}"
        );
        assert!(format!("{kid:?}").contains("seq_len"));
    }
}
