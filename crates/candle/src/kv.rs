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
//! * **One arena per prefix.** [`KvArena`] owns one `[layers, 2, n_kv, capacity, head_dim]` device
//!   tensor (all layers and both K and V in one buffer; one allocation, one-dispatch copies).
//!   Positions are **append-only**: a position, once written, is never overwritten while anyone can
//!   still see it. Appending is one `kv_append_rows` dispatch per layer and tensor (the fork's
//!   in-place kernel; no `concatenate`, no growth copy per step).
//! * **Beams are handles.** A [`BeamKvHandle`] is `(arena, visible prefix range, persistent chain
//!   of the positions it owns)`: cloning it is two reference-count bumps, creating a child is one
//!   chain node; **forking a beam copies nothing**, siblings share the parent's prefix *and*
//!   suffix. Handles are immutable values: a step never mutates its parents, children stay valid
//!   after their parents are dropped.
//! * **A step is a tree-attention pass.** [`RaggedStep`] folds the `B` rows of a step into the
//!   query dimension of one batch row over the shared arena and tells the attention which arena
//!   positions each row sees (a plan built once per step, see `attn::RaggedPlan`): ragged lengths
//!   need no padding, and the `B` new key/value rows are written in one append per layer. Candidate
//!   scoring uses the same pass with an explicit tree (`RowParent::Row`), so `N` candidate tokens
//!   are `N` rows, not a padded `[B, L_max]` rectangle.
//!
//! The representation is private behind the handle types so that a paged / block-table layout and a
//! fused ragged flash-decode kernel (WS-O) can replace it without touching the engines.
//!
//! # Copy-on-write
//!
//! Handles keep the arena alive through a reference count. The owner ([`KvArena`], i.e. the prefix
//! cache) appends in place only while nobody else could be reading the positions it writes:
//! extending at the end of the prefix is in place as long as no handle has allocated positions
//! beyond it; truncating (`keep < offset`) is in place only while the arena is unshared;
//! otherwise the owner moves to a fresh arena holding a copy of the kept prefix and the handles
//! keep the old one. Handles of different arenas can be mixed in one step (a parent of a foreign
//! arena is imported into the step's arena once), so a step is always correct, never a silent
//! `continue`.
//!
//! # No host synchronization
//!
//! Nothing in this module reads a device tensor back: planning is host bookkeeping plus one small
//! upload per step (positions, the append offset and the visibility mask).

use crate::{
    attn::{RaggedPlan, sdpa_ragged},
    device::{DType, Device, Result, Tensor, not_implemented},
};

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

/// The owner-side KV cache of one sequence: the prefix cache of the Pinyin model, the cache of a
/// voice or rewrite decode stream, the cache of the EAGLE draft head.
///
/// Positions `0..offset()` are the cached tokens. A model step is
/// [`begin`](Self::begin) (reserve room, upload the append offset once), one
/// [`CachedStep::attend`] per layer (append the new rows, attend over the cache), then
/// [`commit`](Self::commit).
///
/// `Clone` shares the storage; the two clones diverge through copy-on-write on their first
/// divergent append, so a clone is a cheap snapshot.
#[derive(Debug, Clone)]
pub struct KvArena {
    shape: KvShape,
    offset: usize,
    capacity: usize,
    device: Device,
}

impl KvArena {
    /// Creates an arena for `capacity` positions on `device`, zero-initialized.
    ///
    /// It grows (copying the cached prefix once, doubling) when a step needs more room, so
    /// `capacity` is a hint; size it for the expected prompt plus the beam tail
    /// (`prompt + 192` is a good default for the Pinyin engine).
    ///
    /// # Errors
    ///
    /// Fails on an empty shape or when the device cannot allocate the arena.
    pub fn new(shape: KvShape, capacity: usize, device: &Device) -> Result<Self> {
        let _ = (shape, capacity, device);
        not_implemented("kv::KvArena::new")
    }

    /// The geometry of the arena.
    #[must_use]
    pub const fn shape(&self) -> KvShape {
        self.shape
    }

    /// The device the arena lives on.
    #[must_use]
    pub const fn device(&self) -> &Device {
        &self.device
    }

    /// Number of cached positions (`ChunkedKvCache::offset`).
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Number of positions the current storage can hold without growing.
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Whether no position is cached.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.offset == 0
    }

    /// Rewinds the cache to its first `keep` positions (speculative rollback, prefix-cache
    /// reuse). A `keep` at or beyond `offset()` is a no-op. In place when the arena is unshared;
    /// when handles or clones still reference positions at or beyond `keep` the arena moves to a
    /// fresh storage holding a copy of the kept positions (see the module docs).
    ///
    /// # Errors
    ///
    /// Fails when the copy-on-write storage cannot be allocated.
    pub fn truncate(&mut self, keep: usize) -> Result<()> {
        let _ = keep;
        not_implemented("kv::KvArena::truncate")
    }

    /// Forgets every cached position (`truncate(0)`).
    ///
    /// # Errors
    ///
    /// As [`Self::truncate`].
    pub fn reset(&mut self) -> Result<()> {
        self.truncate(0)
    }

    /// Starts a step that will append `new_tokens` positions at `offset()`: makes room (growing or
    /// copy-on-write when needed) and uploads the append offset once. Nothing is committed until
    /// [`Self::commit`].
    ///
    /// # Errors
    ///
    /// Fails when the storage cannot be grown or allocated.
    pub fn begin(&mut self, new_tokens: usize) -> Result<CachedStep> {
        let _ = new_tokens;
        not_implemented("kv::KvArena::begin")
    }

    /// Commits a step: `offset()` advances by the step's token count.
    ///
    /// # Errors
    ///
    /// Fails when `step` was not begun on this arena at the current offset.
    #[allow(clippy::needless_pass_by_value)] // consumed by the real body
    pub fn commit(&mut self, step: CachedStep) -> Result<()> {
        let _ = step;
        not_implemented("kv::KvArena::commit")
    }

    /// The cached keys and values of `layer`, `[1, n_kv, offset(), head_dim]` strided views of the
    /// arena (no copy).
    ///
    /// # Errors
    ///
    /// Fails when `layer` is out of range.
    pub fn views(&self, layer: usize) -> Result<(Tensor, Tensor)> {
        let _ = layer;
        not_implemented("kv::KvArena::views")
    }

    /// A root [`BeamKvHandle`] sharing the cached prefix (`MlxPrefixCache::to_beam_kv`): O(1), no
    /// device work. The handle sees positions `0..offset()` as they are now; later appends of the
    /// owner never change what it sees.
    #[must_use]
    pub fn to_beam_kv(&self) -> BeamKvHandle {
        BeamKvHandle { hi: self.offset }
    }
}

/// One in-flight append of `len()` positions at `start()` of a [`KvArena`].
///
/// Holds the storage and the append offset on the device; passed to every layer of the step.
#[derive(Debug, Clone)]
pub struct CachedStep {
    start: usize,
    len: usize,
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
        let _ = (layer, k, v);
        not_implemented("kv::CachedStep::append_rows")
    }

    /// Appends the new `k` / `v` of `layer` and attends over the whole cache
    /// `0..start() + len()`: `q[1, n_heads, len(), head_dim]`, result the same shape. Causal
    /// (lower-right aligned) for `len() > 1`, unmasked for a single token (MLX's rule).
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
        let _ = (layer, q, k, v, scale);
        not_implemented("kv::CachedStep::attend")
    }
}

/// A beam's KV state: an immutable, cheaply clonable value (`MlxBeamKv`).
///
/// `Clone` is two reference-count bumps (the arena and the chain), never a device copy, so the
/// 6 clone sites of the beam search cost nanoseconds. See the [module docs](self).
#[derive(Debug, Clone)]
pub struct BeamKvHandle {
    hi: usize,
}

impl BeamKvHandle {
    /// Number of tokens of context the handle represents (`MlxBeamKv::seq_len`): the shared
    /// prefix plus the beam's own suffix. This is the `RoPE` position of the token the handle's
    /// next step computes.
    #[must_use]
    pub const fn seq_len(&self) -> usize {
        self.hi
    }

    /// Whether `self` and `other` live in the same arena (so one step can advance them together
    /// without importing anything).
    #[must_use]
    pub fn same_arena(&self, other: &Self) -> bool {
        let _ = other;
        false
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

/// One forward pass over `rows` query rows that each extend a [`BeamKvHandle`] or an earlier row:
/// the beam step and the candidate-scoring pass.
///
/// Built once per model step ([`Self::new`] and friends: host bookkeeping and one small upload),
/// then one [`Self::attend`] per layer, then [`Self::finish`].
#[derive(Debug)]
pub struct RaggedStep {
    rows: usize,
    plan: Option<RaggedPlan>,
}

impl RaggedStep {
    /// Plans a step whose rows extend `parents` (arbitrary mix of handles and earlier rows).
    ///
    /// All new keys and values go to consecutive free positions of the step's arena (the arena
    /// of the first handle; handles of other arenas are imported, a full arena grows). Nothing is
    /// claimed until [`Self::finish`] keeps the children.
    ///
    /// # Errors
    ///
    /// Fails on an empty list, on a `Row` that does not refer to an earlier row, or when the
    /// arena cannot be grown or the plan cannot be uploaded.
    pub fn new(parents: &[RowParent<'_>]) -> Result<Self> {
        let _ = parents;
        not_implemented("kv::RaggedStep::new")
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
        let mut parents = Vec::with_capacity(steps.iter().sum());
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
        self.rows
    }

    /// The logical (`RoPE`) position of every row: the `seq_len` of its context. Feed this to
    /// `RopeTables::positions`.
    #[must_use]
    pub fn positions(&self) -> &[usize] {
        &[]
    }

    /// The visibility plan of the step.
    #[must_use]
    pub const fn plan(&self) -> Option<&RaggedPlan> {
        self.plan.as_ref()
    }

    /// Writes the new `k` / `v` rows of `layer` (`[rows, n_kv, 1, head_dim]`) to the step's
    /// positions (one `kv_append_rows` per tensor).
    ///
    /// # Errors
    ///
    /// Fails on a shape or dtype mismatch or an out-of-range layer.
    pub fn append_rows(&self, layer: usize, k: &Tensor, v: &Tensor) -> Result<()> {
        let _ = (layer, k, v);
        not_implemented("kv::RaggedStep::append_rows")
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
        let _ = (layer, q, k, v, scale, sdpa_ragged);
        not_implemented("kv::RaggedStep::attend")
    }

    /// Ends the step. With `keep_children` the new positions are claimed and one child handle per
    /// row is returned (`seq_len = parent.seq_len + 1`); without, nothing is claimed (the
    /// positions are reused by the next step) and the result is empty. Dropping a step without
    /// finishing it is harmless.
    ///
    /// # Errors
    ///
    /// Fails when the arena cannot be updated.
    pub fn finish(self, keep_children: bool) -> Result<Vec<BeamKvHandle>> {
        let _ = keep_children;
        not_implemented("kv::RaggedStep::finish")
    }
}
