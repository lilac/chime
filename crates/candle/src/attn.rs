//! Scaled dot-product attention with grouped-query heads (the analogue of
//! `mlx_rs::fast::scaled_dot_product_attention`), including the **ragged / shared-prefix**
//! variant the beam search needs.
//!
//! # Layout and numerics
//!
//! `q` is `[batch, n_heads, q_len, head_dim]`, `k` and `v` are
//! `[batch, n_kv_heads, kv_len, head_dim]`. Grouped-query attention is handled **inside the
//! kernel** (query head `h` reads kv head `h / (n_heads / n_kv_heads)`): there is no `repeat_kv`
//! copy. `k` and `v` may be arbitrary strided views with a unit last stride, in particular
//! `narrow`ed views of a preallocated KV arena (rows after `kv_len` are never read). The softmax
//! is computed in F32 whatever the activation dtype, and the result has the dtype of `q`.
//!
//! On Metal the fork's fused `candle_nn::ops::sdpa` runs (vector kernels for up to 8 query rows,
//! a tiled kernel above; both honour an additive mask, **also for `q_len == 1`**, which upstream
//! candle gets wrong: the kit carries a mask-honouring test). On the CPU, and for head sizes
//! the Metal kernels do not support, a composed implementation ([`sdpa_composed`], also the
//! correctness reference of any fused kernel) computes the same function.
//!
//! # Ragged beams with a shared prefix
//!
//! The rows of a beam step have different lengths, and all of them extend the same prompt, so
//! giving each row its own padded copy of the keys would cost a copy per step (what the real
//! engine's `concatenate_gpu` spends 28% of a step on). The ragged variant instead folds the
//! beams into the **query** dimension of one batch row over one shared KV arena:
//! `q [rows, n_heads, 1, head_dim]` attends the arena `[1, n_kv_heads, kv_len, head_dim]` and a
//! [`RaggedPlan`] says which arena positions each row may see (the shared prefix range plus the
//! positions of its own suffix). Nothing is copied or padded; a fused flash-decode kernel (WS-O)
//! can read the same plan through index lists instead of a dense mask.

use std::ops::Range;

use crate::device::{DType, Device, Result, Tensor, not_implemented};

/// Which keys a query may see.
#[derive(Debug, Clone, Copy)]
pub enum Mask<'a> {
    /// Every query sees every key (bidirectional encoders, single-query decode steps).
    None,
    /// Lower-right-aligned causal mask: with `q_len` queries over `kv_len >= q_len` keys, query
    /// `i` sees keys `0..=kv_len - q_len + i`, so the last query sees all keys (a prefill with a
    /// cached past of `kv_len - q_len` keys).
    Causal,
    /// An additive mask broadcastable to `[batch, n_heads, q_len, kv_len]` (typically
    /// `[batch, 1, q_len, kv_len]` or `[batch, 1, 1, kv_len]`): added to the scaled scores, `-inf`
    /// removes a key. Any float dtype (converted to the dtype of `q`). A query that sees no key
    /// gets a zero output.
    Additive(&'a Tensor),
}

/// `softmax(scale * q k^T + mask) v` with grouped-query heads; see the [module docs](self) for
/// shapes and numerics.
///
/// # Errors
///
/// Fails when the shapes are inconsistent (`n_heads` not a multiple of `n_kv_heads`, different
/// head sizes, a mask that does not broadcast), on a dtype or device mismatch, or when an
/// additive mask or a causal mask is requested with `q_len > kv_len`.
pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, mask: Mask<'_>) -> Result<Tensor> {
    let _ = (q, k, v, scale, mask);
    not_implemented("attn::sdpa")
}

/// The composed (matmul + softmax) implementation of [`sdpa`]: runs on every device and is the
/// reference the fused kernels are tested against. Same contract as [`sdpa`]; slower on Metal.
///
/// # Errors
///
/// As [`sdpa`].
pub fn sdpa_composed(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    mask: Mask<'_>,
) -> Result<Tensor> {
    let _ = (q, k, v, scale, mask);
    not_implemented("attn::sdpa_composed")
}

/// The keys one row of a ragged step may see, as positions of the shared arena.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowKeys {
    /// A contiguous run of arena positions (the shared prompt prefix of the row).
    pub prefix: Range<usize>,
    /// Further arena positions (the row's own suffix, including the token it is computing).
    pub extra: Vec<u32>,
}

impl RowKeys {
    /// Number of keys the row sees (its logical sequence length).
    #[must_use]
    pub fn len(&self) -> usize {
        self.prefix.len() + self.extra.len()
    }

    /// Whether the row sees no key at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The visibility of a ragged step: one [`RowKeys`] per query row over an arena of `kv_len`
/// positions, plus the dense additive mask `[1, 1, rows, kv_len]` that the composed attention
/// reads. Built **once per model step** (one small upload) and shared by all layers.
#[derive(Debug, Clone)]
pub struct RaggedPlan {
    rows: Vec<RowKeys>,
    kv_len: usize,
    mask: Tensor,
}

impl RaggedPlan {
    /// Builds the plan for `rows` query rows over the first `kv_len` arena positions, with the
    /// mask in `dtype` (the activation dtype) on `device`.
    ///
    /// # Errors
    ///
    /// Fails when a row sees a position `>= kv_len`, when a row sees no key, or on a device error.
    pub fn new(rows: Vec<RowKeys>, kv_len: usize, dtype: DType, device: &Device) -> Result<Self> {
        let _ = (rows, kv_len, dtype, device);
        not_implemented("attn::RaggedPlan::new")
    }

    /// Number of query rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.rows.len()
    }

    /// Number of arena positions the plan covers (the `kv_len` handed to the kernel).
    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// The keys of every row.
    #[must_use]
    pub fn row_keys(&self) -> &[RowKeys] {
        &self.rows
    }

    /// The dense additive mask `[1, 1, rows, kv_len]` (0 for a visible key, `-inf` otherwise).
    #[must_use]
    pub const fn mask(&self) -> &Tensor {
        &self.mask
    }
}

/// Attention of `q[rows, n_heads, 1, head_dim]` (one new token per row) over the shared arena
/// `k`, `v` `[1, n_kv_heads, >= plan.kv_len(), head_dim]`, each row restricted to the keys of its
/// [`RowKeys`]. Returns `[rows, n_heads, 1, head_dim]`.
///
/// Equal, up to rounding, to running [`sdpa`] once per row over that row's keys gathered into a
/// contiguous cache; but no key is copied.
///
/// # Errors
///
/// Fails when the shapes are inconsistent, when `plan` has not `q.dim(0)` rows or covers more
/// positions than `k` has, or on a dtype or device mismatch.
pub fn sdpa_ragged(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    plan: &RaggedPlan,
    scale: f32,
) -> Result<Tensor> {
    let _ = (q, k, v, plan, scale);
    not_implemented("attn::sdpa_ragged")
}
