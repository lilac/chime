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
//! candle gets wrong: the kit carries a mask-honouring test). On the CPU the same function runs
//! the fork's CPU kernel (any head size; a key that a tree mask removes from every query of a
//! task is not read), which is faster than the matrix products of the composed implementation at
//! every size on Apple silicon and on aarch64 Linux; on any other CPU, where that was not
//! measured, the composed implementation runs from 256 queries (see [`cpu_composed_from`]). For
//! head sizes the Metal kernels do not support, a composed implementation ([`sdpa_composed`], also
//! the correctness reference of any fused kernel) computes the same function.
//!
//! # Ragged beams with a shared prefix
//!
//! The rows of a beam step have different lengths, and all of them extend the same prompt, so
//! giving each row its own padded copy of the keys would cost a copy per step (what the real
//! engine's `concatenate_gpu` spends 28% of a step on). The ragged variant instead attends one
//! shared KV arena: `q [rows, n_heads, 1, head_dim]` against the arena
//! `[1, n_kv_heads, kv_len, head_dim]`, and a [`RaggedPlan`] says which arena positions each row
//! may see (the shared prefix range plus the positions of its own suffix). Nothing is copied or
//! padded. On Metal the arena is broadcast over the rows with a stride of zero (every row a batch
//! entry with a single query, its own row of the mask); on the CPU the rows are folded into the
//! query axis of one batch row. On Metal the fork's ragged decode kernel
//! ([`crate::ops::ragged_sdpa`]) reads the same plan through per-row key lists instead: no dense
//! mask is built or uploaded and the cost of a row follows its own length, not the size of the
//! arena window.
//!
//! # Layer handles and the fused paths
//!
//! A block hands its q, k and v to a [`LayerAttend`]: a closure `|q, k, v| ...` (rotated queries
//! and keys, the universal form) or the layer handle of a KV owner
//! ([`crate::kv::CachedStep::layer`], [`crate::kv::RaggedStep::layer`]), which is offered the
//! projections *before* the q / k norms and the rotation ([`RawQkv`]) and fuses them with the
//! cache write and, for a beam step and for the decode step of a single sequence, the attention
//! ([`crate::ops`]). The decode step is offered first ([`LayerAttend::attend_decode`], only by the
//! engines that decode one sequence): one dispatch for the whole attention of a layer.

use std::{ops::Range, sync::OnceLock};

use candle_nn::{attention::RaggedKeys, ops};

use crate::{
    device::{DType, Device, Error, Result, Tensor, is_empty},
    ops::ragged_sdpa,
    rope::{RopeTables, RowPositions},
};

/// Largest dense mask a [`RaggedPlan`] builds, in bytes (`rows * kv_len` elements of the
/// activation dtype). Real plans are kilobytes to a few megabytes (tens to hundreds of rows over
/// a few thousand positions); a request above the limit is an error, because the CPU allocator
/// aborts the process on a request of terabytes.
pub const MAX_MASK_BYTES: usize = 1 << 30;

/// `(cells, bytes)` of the dense mask of `rows` rows over `kv_len` positions in elements of `elem`
/// bytes, an error beyond [`MAX_MASK_BYTES`] (or when the size overflows).
fn mask_size(rows: usize, kv_len: usize, elem: usize) -> Result<(usize, usize)> {
    let cells = rows.checked_mul(kv_len);
    let size = cells.and_then(|c| c.checked_mul(elem));
    cells
        .zip(size)
        .filter(|&(_, size)| size <= MAX_MASK_BYTES)
        .ok_or_else(|| {
            Error::Msg(format!(
                "ragged mask: {rows} rows over {kv_len} positions exceed the limit of \
                 {MAX_MASK_BYTES} bytes"
            ))
        })
}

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
    /// gets a zero output (also when there is no key at all, `kv_len == 0`).
    Additive(&'a Tensor),
}

/// `softmax(scale * q k^T + mask) v` with grouped-query heads; see the [module docs](self) for
/// shapes and numerics.
///
/// No query (`q_len == 0`, or an empty batch) gives the empty `[batch, n_heads, 0, head_dim]`;
/// queries over no key (`kv_len == 0`) see nothing and get zeros (as with a fully masked row).
/// Neither case panics, on any device (see the empty-tensor notes of [`crate::device`]).
///
/// # Errors
///
/// Fails when the shapes are inconsistent (`n_heads` not a multiple of `n_kv_heads`, different
/// head sizes, a mask that does not broadcast), on a dtype or device mismatch, or when a causal
/// mask is requested with `q_len > kv_len`.
pub fn sdpa(q: &Tensor, k: &Tensor, v: &Tensor, scale: f32, mask: Mask<'_>) -> Result<Tensor> {
    let dims = check_shapes(q, k, v)?;
    if !fused_supported(q, &dims, &mask) {
        return sdpa_composed(q, k, v, scale, mask);
    }
    let (additive, causal) = match mask {
        Mask::None => (None, false),
        // A single query sees every key anyway: skip the mask logic of the kernel.
        Mask::Causal => (None, dims.q_len > 1),
        Mask::Additive(m) => (Some(m), false),
    };
    ops::sdpa(q, k, v, additive, causal, scale, 1.0)
}

/// The q, k and v projections of one layer as the block computed them, **before** the per-head
/// norms and the rotary embedding: what a KV owner needs to run the fused q / k norm + rope + KV
/// append of [`crate::ops::qk_rope_append`] instead of the composed code.
#[derive(Debug, Clone, Copy)]
pub struct RawQkv<'a> {
    /// Queries `[batch, seq, n_heads, head_dim]` (a strided view of the fused projection, with
    /// the adapters applied).
    pub q: &'a Tensor,
    /// Keys `[batch, seq, n_kv_heads, head_dim]`.
    pub k: &'a Tensor,
    /// Values `[batch, seq, n_kv_heads, head_dim]`.
    pub v: &'a Tensor,
    /// The `[head_dim]` weights of the q and k norms, `None` for a layer without them.
    pub q_norm: Option<&'a Tensor>,
    /// See [`Self::q_norm`].
    pub k_norm: Option<&'a Tensor>,
    /// Epsilon of the norms.
    pub eps: f32,
    /// The rotary tables of the model.
    pub rope: &'a RopeTables,
    /// The start position of every batch row.
    pub positions: &'a RowPositions,
}

/// What a [`crate::block::Qwen3Block`] asks of the owner of the KV cache for one layer of a step:
/// append the new keys and values and attend.
///
/// The universal form is [`Self::attend`]: the block hands over the rotated queries, the rotated
/// keys and the values (a closure `|q, k, v| ...` is a `LayerAttend`). A KV owner that can do
/// better also implements [`Self::attend_raw`]: the block then offers the projections *before*
/// the norms and the rotation, and the owner fuses norm, rotation, cache write (and attention)
/// into fewer dispatches. The layer handles of [`crate::kv::CachedStep::layer`] and
/// [`crate::kv::RaggedStep::layer`] do.
pub trait LayerAttend {
    /// The attention over the cache with the rotated `q` `[batch, n_heads, seq, head_dim]` and
    /// the rotated new keys and values `[batch, n_kv_heads, seq, head_dim]` (strided views are
    /// fine): appends `k`, `v` to the cache and returns `[batch, n_heads, seq, head_dim]`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch or when the cache cannot take the rows.
    fn attend(self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor>;

    /// The fused form of [`Self::attend`]: from the raw projections, returns the attention
    /// output, or `None` when the owner cannot fuse this layer (nothing has been done then and
    /// the block calls [`Self::attend`]).
    ///
    /// # Errors
    ///
    /// As [`Self::attend`].
    fn attend_raw(&self, raw: &RawQkv<'_>) -> Result<Option<Tensor>> {
        let _ = raw;
        Ok(None)
    }

    /// The attention of a **decode step of a single sequence** (one row of one token) in one
    /// dispatch: from the raw projections, the q / k norm, the rotation, the cache write and the
    /// attention over the whole cache (`ops::fused_attention::apply_decode`); `None`
    /// when the owner does not take this step (a beam step, a step of several tokens, another
    /// device or dtype, the switch `CHIME_CANDLE_FUSED_DECODE_ATTN=0`: the single predicate is
    /// [`crate::ops::fused_attention::decode_exclusion`]); nothing has been done then and the
    /// caller goes on with [`Self::attend_raw`] or [`Self::attend`].
    ///
    /// Only the engines that decode one sequence token by token ask for it
    /// ([`crate::ops::FusionPolicy::one_row`]): the Pinyin engine, whose steps have one row only
    /// when one beam is alive, and its prefix updates of one token never do, so its numbers do not
    /// depend on it.
    ///
    /// # Errors
    ///
    /// As [`Self::attend`].
    fn attend_decode(&self, raw: &RawQkv<'_>) -> Result<Option<Tensor>> {
        let _ = raw;
        Ok(None)
    }

    /// Whether [`Self::attend_raw`] and [`Self::attend_decode`] may do something: lets the block
    /// skip building the raw projections for the owners that never fuse (closures). Cheap; the
    /// answer `true` does not promise that either of them handles the layer.
    fn fuses(&self) -> bool {
        false
    }
}

impl<F> LayerAttend for F
where
    F: FnOnce(&Tensor, &Tensor, &Tensor) -> Result<Tensor>,
{
    fn attend(self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        self(q, k, v)
    }
}

/// The dimensions of a validated `q`, `k`, `v` triple.
#[derive(Debug, Clone, Copy)]
struct Dims {
    batch: usize,
    n_heads: usize,
    n_kv_heads: usize,
    q_len: usize,
    kv_len: usize,
    head_dim: usize,
}

/// Checks that `q`, `k`, `v` are a consistent attention problem.
fn check_shapes(q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Dims> {
    let (batch, n_heads, q_len, head_dim) = q.dims4()?;
    let (kb, n_kv_heads, kv_len, kd) = k.dims4()?;
    let (vb, vh, vl, vd) = v.dims4()?;
    if kb != batch
        || vb != batch
        || vh != n_kv_heads
        || vl != kv_len
        || kd != head_dim
        || vd != head_dim
    {
        return Err(Error::Msg(format!(
            "attention: inconsistent shapes q {:?}, k {:?}, v {:?}",
            q.shape(),
            k.shape(),
            v.shape()
        )));
    }
    if n_kv_heads == 0 || n_heads % n_kv_heads != 0 {
        return Err(Error::Msg(format!(
            "attention: {n_heads} query heads is not a multiple of {n_kv_heads} key/value heads"
        )));
    }
    if q.dtype() != k.dtype() || q.dtype() != v.dtype() {
        return Err(Error::Msg(format!(
            "attention: dtype mismatch q {:?} k {:?} v {:?}",
            q.dtype(),
            k.dtype(),
            v.dtype()
        )));
    }
    Ok(Dims {
        batch,
        n_heads,
        n_kv_heads,
        q_len,
        kv_len,
        head_dim,
    })
}

/// Head sizes the Metal attention kernels support.
const FUSED_HEAD_DIMS: [usize; 8] = [32, 64, 72, 80, 96, 128, 256, 512];

/// Whether the fork's fused attention can run this problem (otherwise the composed code does).
fn fused_supported(q: &Tensor, d: &Dims, mask: &Mask<'_>) -> bool {
    if q.device().is_cpu() {
        return cpu_supported(q, d, mask) && !composed_beats_fused(d.q_len);
    }
    if !q.device().is_metal()
        || !FUSED_HEAD_DIMS.contains(&d.head_dim)
        // The fork's fused kernel also accepts a query of no row and answers the same empty
        // tensor, so this test is defensive and no test can observe it. `kv_len == 0` is not
        // defensive: the kernel refuses no key with an error where the kit answers zeros, and a
        // test fails on Metal without it.
        || is_empty(q)
        || d.kv_len == 0
        || !matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32)
    {
        return false;
    }
    // The f32 tiles of head sizes 256 and 512 do not fit the threadgroup memory: vector kernels
    // only (up to 8 queries).
    if q.dtype() == DType::F32 && d.head_dim >= 256 && (d.q_len > 8 || d.q_len > d.kv_len) {
        return false;
    }
    match mask {
        Mask::None => true,
        Mask::Causal => d.q_len <= d.kv_len,
        Mask::Additive(m) => {
            let md = m.dims();
            d.q_len <= d.kv_len
                && md.len() == 4
                && (md[0] == 1 || md[0] == d.batch)
                && (md[1] == 1 || md[1] == d.n_heads)
                && (md[2] == 1 || md[2] == d.q_len)
                && md[3] == d.kv_len
                && (md[3] == 1 || m.stride()[3] == 1)
                && m.device().same_device(q.device())
        }
    }
}

/// What the matrix products of the composed attention run on: the unit of the platform for them
/// decides whether the composed code can beat the fork's CPU kernel at some size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Matmul {
    /// Accelerate on Apple silicon (the kit always enables it on Apple targets): the matrix units
    /// of the CPU.
    AppleSilicon,
    /// The `gemm` crate on aarch64 (Linux): NEON.
    GemmAarch64,
    /// Every other CPU (`x86_64` with the `gemm` crate, or with Accelerate on an Intel Mac): not
    /// measured.
    Unmeasured,
}

impl Matmul {
    /// The one of the platform this is compiled for.
    #[must_use]
    pub const fn current() -> Self {
        if cfg!(all(target_vendor = "apple", target_arch = "aarch64")) {
            Self::AppleSilicon
        } else if cfg!(target_arch = "aarch64") {
            Self::GemmAarch64
        } else {
            Self::Unmeasured
        }
    }
}

/// The number of queries from which the composed attention (a matrix product, a softmax, a matrix
/// product) is used instead of the fork's CPU kernel (`candle_nn::ops::sdpa`), for `f32`, `f16`
/// and `bf16` activations; `None`: the kernel runs at every size. The same for every mask.
///
/// The kernel is tiled from 64 queries per call and, for a call of a few milliseconds, spread over
/// every core of the rayon pool where that has more threads than the barrier pool (an Apple CPU:
/// 18 cores against 6). Measured with `cpu_bench attn-large`, which is also the gate that times
/// it again (`f32`, the two routes alternating in one process, p10, in the quiet windows of a
/// shared machine; the sessions and their loads are in the commit message):
///
/// * [`Matmul::AppleSilicon`] (an M5 Max: 6 performance cores in the barrier pool, 12 efficiency
///   cores more in rayon's): the kernel is faster than the matrix products of Accelerate at every
///   size. A bidirectional input (the edit tagger) 1.3 to 1.4 times at 128 queries, 1.4 to 1.7 at
///   256, 1.5 to 1.9 at 512; a causal prefill of 128 to 512 queries 2.0 to 2.7 times; the windows
///   of the audio tower 1.5 to 2.6 times; the Pinyin model's prefill and beam rows (`f16`) 2.7 to
///   4.4 times. On the 6 threads of the barrier pool alone (inside `Device::with_context`, or with
///   `CANDLE_NUM_THREADS` fixed: the wide plan is off) it is as fast as Accelerate at 256 and 512
///   queries of a bidirectional input (1.0 to 1.1 times) and faster elsewhere; on one thread
///   Accelerate is 1.7 to 3.4 times faster from 128 queries on;
/// * [`Matmul::GemmAarch64`] (aarch64 Linux, 6 cores): the kernel is faster at every size, 1.7
///   times at 47 queries, 1.8 to 2.8 times for the tagger at 128 to 512, 4.0 to 8.9 times with a
///   causal mask, 3.7 to 5.9 times for the windows of the audio tower (`f16`: 2.2 to 8.2 times);
/// * [`Matmul::Unmeasured`] has no measurement of the tiled kernel against its matrix products (the
///   earlier kernel was slower than `gemm` from 256 queries on aarch64 Linux): the composed code
///   from 256 queries, as a precaution.
///
/// `CHIME_CANDLE_CPU_ATTENTION=fused` or `composed` (read once) forces one route for every problem
/// that the kernel supports, for an A/B comparison; anything else keeps the rule.
#[must_use]
pub const fn cpu_composed_from(matmul: Matmul) -> Option<usize> {
    match matmul {
        Matmul::AppleSilicon | Matmul::GemmAarch64 => None,
        Matmul::Unmeasured => Some(256),
    }
}

/// Whether the composed code is used instead of the fork's CPU kernel for `q_len` queries
/// ([`cpu_composed_from`], or the route that `CHIME_CANDLE_CPU_ATTENTION` forces); the same for
/// every float type, the composed route converts to `f32` as well.
fn composed_beats_fused(q_len: usize) -> bool {
    static FORCED: OnceLock<Option<bool>> = OnceLock::new();
    let forced = FORCED.get_or_init(|| {
        match std::env::var("CHIME_CANDLE_CPU_ATTENTION")
            .map(|v| v.trim().to_ascii_lowercase())
            .as_deref()
        {
            Ok("composed") => Some(true),
            Ok("fused") => Some(false),
            _ => None,
        }
    });
    forced.unwrap_or_else(|| route_to_composed(q_len, Matmul::current()))
}

/// The rule of [`cpu_composed_from`] for the given platform.
fn route_to_composed(q_len: usize, matmul: Matmul) -> bool {
    cpu_composed_from(matmul).is_some_and(|from| q_len >= from)
}

/// Whether the fork's CPU attention kernel (`candle_nn::ops::sdpa` on the CPU) can run this
/// problem: any head size, a float dtype, and the mask shapes of the Metal kernels.
fn cpu_supported(q: &Tensor, d: &Dims, mask: &Mask<'_>) -> bool {
    if is_empty(q) || d.kv_len == 0 || !matches!(q.dtype(), DType::F16 | DType::BF16 | DType::F32) {
        return false;
    }
    match mask {
        Mask::None => true,
        Mask::Causal => d.q_len <= d.kv_len,
        Mask::Additive(m) => {
            let md = m.dims();
            d.q_len <= d.kv_len
                && md.len() == 4
                && (md[0] == 1 || md[0] == d.batch)
                && (md[1] == 1 || md[1] == d.n_heads)
                && (md[2] == 1 || md[2] == d.q_len)
                && md[3] == d.kv_len
                && (md[3] == 1 || m.stride()[3] == 1)
                && m.device().is_cpu()
        }
    }
}

/// Checks that `mask` fits the problem `d`: a causal mask needs `q_len <= kv_len`, an additive one
/// must broadcast to `[batch, n_heads, q_len, kv_len]`.
fn check_mask(mask: &Mask<'_>, d: &Dims) -> Result<()> {
    match mask {
        Mask::Causal if d.q_len > d.kv_len => Err(Error::Msg(format!(
            "attention: a causal mask needs at most as many queries ({}) as keys ({})",
            d.q_len, d.kv_len
        ))),
        Mask::None | Mask::Causal => Ok(()),
        Mask::Additive(m) => {
            let md = m.dims();
            if md.len() == 4
                && md[3] == d.kv_len
                && [1, d.q_len].contains(&md[2])
                && [1, d.batch].contains(&md[0])
                && [1, d.n_heads].contains(&md[1])
            {
                Ok(())
            } else {
                Err(Error::Msg(format!(
                    "attention: mask {md:?} does not broadcast to [{}, {}, {}, {}]",
                    d.batch, d.n_heads, d.q_len, d.kv_len
                )))
            }
        }
    }
}

/// The composed (matmul + softmax) implementation of [`sdpa`]: runs on every device and is the
/// reference the fused kernels are tested against. Same contract as [`sdpa`]; slower on Metal.
///
/// # Errors
///
/// As [`sdpa`].
#[allow(clippy::many_single_char_names)] // the conventional names of attention dimensions
pub fn sdpa_composed(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    scale: f32,
    mask: Mask<'_>,
) -> Result<Tensor> {
    let d = check_shapes(q, k, v)?;
    check_mask(&mask, &d)?;
    if is_empty(q) || d.kv_len == 0 {
        // No query: the empty output. No key: every query sees nothing, so the output is zero (the
        // softmax over no key is undefined, and a zero-length dispatch panics on Metal).
        return Tensor::zeros(q.shape(), q.dtype(), q.device());
    }
    let (b, hkv, g) = (d.batch, d.n_kv_heads, d.n_heads / d.n_kv_heads);
    let (tq, tk) = (d.q_len, d.kv_len);
    // Heads that share a key/value head are stacked along the query axis: [b, hkv, g * tq, hd].
    let qf = q
        .to_dtype(DType::F32)?
        .contiguous()?
        .reshape((b, hkv, g * tq, d.head_dim))?;
    let kf = k.to_dtype(DType::F32)?.contiguous()?;
    let vf = v.to_dtype(DType::F32)?.contiguous()?;
    let scores = qf
        .matmul(&kf.transpose(2, 3)?)?
        .affine(f64::from(scale), 0.0)?
        .reshape((b, hkv, g, tq, tk))?;
    let (scores, may_be_empty) = match mask {
        Mask::None => (scores, false),
        Mask::Causal => {
            let mut m = vec![0f32; tq * tk];
            for i in 0..tq {
                for j in (i + tk - tq + 1)..tk {
                    m[i * tk + j] = f32::NEG_INFINITY;
                }
            }
            let m = Tensor::from_vec(m, (1, 1, 1, tq, tk), q.device())?;
            (scores.broadcast_add(&m)?, false)
        }
        Mask::Additive(m) => {
            // `check_mask` verified that the dimensions broadcast.
            let md = m.dims();
            let m = m.to_dtype(DType::F32)?;
            let m = if md[1] == 1 {
                m.reshape((md[0], 1, 1, md[2], tk))?
            } else {
                m.reshape((md[0], hkv, g, md[2], tk))?
            };
            (scores.broadcast_add(&m)?, true)
        }
    };
    let mut probs = ops::softmax_last_dim(&scores.contiguous()?)?;
    if may_be_empty {
        // A query that sees no key softmaxes over only -inf (NaN): its output is zero.
        let finite = probs.eq(&probs)?;
        probs = finite.where_cond(&probs, &probs.zeros_like()?)?;
    }
    probs
        .reshape((b, hkv, g * tq, tk))?
        .matmul(&vf)?
        .reshape((b, d.n_heads, tq, d.head_dim))?
        .to_dtype(q.dtype())
}

/// The keys one row of a ragged step may see, as positions of the shared arena (every position at
/// most once).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowKeys {
    /// A contiguous run of arena positions (the shared prompt prefix of the row).
    pub prefix: Range<usize>,
    /// Further arena positions (the row's own suffix, including the token it is computing).
    pub extra: Vec<u32>,
}

impl RowKeys {
    /// Number of keys the row sees (its logical sequence length; saturates at `usize::MAX` for a
    /// range that long).
    #[must_use]
    pub fn len(&self) -> usize {
        self.prefix.len().saturating_add(self.extra.len())
    }

    /// Whether the row sees no key at all.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// The visibility of a ragged step: one [`RowKeys`] per query row over an arena of `kv_len`
/// positions, in the two forms the attention implementations read: the compact per-row key lists
/// of the fused Metal kernel and the dense additive mask `[1, 1, rows, kv_len]` of the composed
/// attention. Built **once per model step** (one small upload) and shared by all layers.
///
/// A plan carries the compact form when it was built for the fused kernel (Metal device and
/// [`ragged_sdpa::enabled`]); the dense mask of such a plan is only built if the composed
/// attention asks for it ([`Self::try_mask`]).
#[derive(Debug, Clone)]
pub struct RaggedPlan {
    rows: Vec<RowKeys>,
    kv_len: usize,
    dtype: DType,
    device: Device,
    /// The dense mask: built eagerly for plans without compact keys, on first use otherwise.
    mask: OnceLock<std::result::Result<Tensor, String>>,
    keys: Option<RaggedKeys>,
}

impl RaggedPlan {
    /// Builds the plan for `rows` query rows over the first `kv_len` arena positions, with the
    /// mask in `dtype` (the activation dtype) on `device`. Uses the fused kernel's compact form
    /// when [`ragged_sdpa::enabled`] and the device is Metal.
    ///
    /// # Errors
    ///
    /// Fails when a row sees a position `>= kv_len`, when a row sees no key, when `dtype` is not a
    /// float type, when a dense mask would exceed [`MAX_MASK_BYTES`] (or its size overflows), or on
    /// a device error.
    pub fn new(rows: Vec<RowKeys>, kv_len: usize, dtype: DType, device: &Device) -> Result<Self> {
        let fused = ragged_sdpa::enabled();
        Self::with_fused(rows, kv_len, dtype, device, fused)
    }

    /// [`Self::new`] with an explicit choice of the compact form (`fused`: build the key lists of
    /// the fused kernel instead of the dense mask; ignored off Metal).
    ///
    /// # Errors
    ///
    /// As [`Self::new`].
    pub fn with_fused(
        rows: Vec<RowKeys>,
        kv_len: usize,
        dtype: DType,
        device: &Device,
        fused: bool,
    ) -> Result<Self> {
        if !matches!(dtype, DType::F16 | DType::BF16 | DType::F32) {
            return Err(Error::Msg(format!(
                "ragged mask: unsupported dtype {dtype:?}"
            )));
        }
        // The dense mask is not built for the fused form, but a plan is bounded all the same.
        mask_size(rows.len(), kv_len, dtype.size_in_bytes())?;
        for (r, keys) in rows.iter().enumerate() {
            if keys.is_empty() {
                return Err(Error::Msg(format!("ragged mask: row {r} sees no key")));
            }
            let past_end = keys
                .prefix
                .clone()
                .last()
                .into_iter()
                .chain(keys.extra.iter().map(|&p| p as usize))
                .find(|&p| p >= kv_len);
            if let Some(pos) = past_end {
                return Err(Error::Msg(format!(
                    "ragged mask: row {r} sees position {pos} of {kv_len}"
                )));
            }
        }
        let keys = if fused && device.is_metal() && !rows.is_empty() {
            Some(ragged_sdpa::keys_for(&rows, device)?)
        } else {
            None
        };
        let plan = Self {
            rows,
            kv_len,
            dtype,
            device: device.clone(),
            mask: OnceLock::new(),
            keys,
        };
        if plan.keys.is_none() {
            plan.try_mask()?;
        }
        Ok(plan)
    }

    /// The dense additive mask `[1, 1, rows, kv_len]` (0 for a visible key, `-inf` otherwise),
    /// built on first use.
    fn build_mask(&self) -> Result<Tensor> {
        // `-inf` of the activation dtype as little-endian bytes; visible keys are zero bytes.
        let neg_inf: &[u8] = match self.dtype {
            DType::F16 => &[0x00, 0xfc],
            DType::BF16 => &[0x80, 0xff],
            _ => &[0x00, 0x00, 0x80, 0xff],
        };
        let (kv_len, elem) = (self.kv_len, neg_inf.len());
        let (cells, size) = mask_size(self.rows.len(), kv_len, elem)?;
        let mut bytes = Vec::with_capacity(size);
        for _ in 0..cells {
            bytes.extend_from_slice(neg_inf);
        }
        for (r, keys) in self.rows.iter().enumerate() {
            let base = r * kv_len;
            let mut show = |pos: usize| {
                bytes[(base + pos) * elem..(base + pos + 1) * elem].fill(0);
            };
            keys.prefix.clone().for_each(&mut show);
            keys.extra.iter().for_each(|&pos| show(pos as usize));
        }
        Tensor::from_raw_buffer(
            &bytes,
            self.dtype,
            &[1, 1, self.rows.len(), kv_len],
            &self.device,
        )
    }

    /// The dense additive mask `[1, 1, rows, kv_len]` (0 for a visible key, `-inf` otherwise).
    ///
    /// # Errors
    ///
    /// Fails when the mask of a plan that was built without it cannot be uploaded.
    pub fn try_mask(&self) -> Result<&Tensor> {
        self.mask
            .get_or_init(|| self.build_mask().map_err(|e| e.to_string()))
            .as_ref()
            .map_err(|e| Error::Msg(format!("ragged mask: {e}")))
    }

    /// Number of query rows.
    #[must_use]
    pub const fn rows(&self) -> usize {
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

    /// The dense additive mask `[1, 1, rows, kv_len]` (0 for a visible key, `-inf` otherwise),
    /// see [`Self::try_mask`].
    ///
    /// # Panics
    ///
    /// Panics when the mask of a plan that was built for the fused kernel is requested and
    /// cannot be uploaded; use [`Self::try_mask`] to handle that error.
    #[must_use]
    #[allow(clippy::expect_used)] // an upload failure is a device failure; `try_mask` is the fallible form
    pub fn mask(&self) -> &Tensor {
        self.try_mask()
            .expect("the dense ragged mask cannot be uploaded")
    }

    /// The compact per-row key lists of the fused kernel, `None` for a plan built without them.
    #[must_use]
    pub const fn keys(&self) -> Option<&RaggedKeys> {
        self.keys.as_ref()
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
    let (rows, _heads, one, _hd) = q.dims4()?;
    let (kb, _, cap, _) = k.dims4()?;
    if one != 1 || rows != plan.rows() || kb != 1 || cap < plan.kv_len() {
        return Err(Error::Msg(format!(
            "ragged attention: q {:?} and k {:?} do not fit a plan of {} rows over {} positions",
            q.shape(),
            k.shape(),
            plan.rows(),
            plan.kv_len()
        )));
    }
    if rows == 0 {
        // No row (a plan never has a row without a key): nothing to attend. Defensive and not
        // observable by a test: `sdpa` of no query below answers the same empty tensor.
        return Tensor::zeros(q.shape(), q.dtype(), q.device());
    }
    let k = k.narrow(2, 0, plan.kv_len())?;
    let v = v.narrow(2, 0, plan.kv_len())?;
    if let Some(keys) = plan.keys()
        && ragged_sdpa::supported(q, &k, keys)
    {
        return ragged_sdpa::apply(q, &k, &v, keys, scale);
    }
    if q.device().is_metal() {
        // The fused kernels read strides: the arena is *broadcast* over the rows (stride 0 on the
        // batch axis) and each row gets its own mask row, so a row is a batch entry with one
        // query. The result is already `[rows, n_heads, 1, head_dim]`: no folding, no re-layout
        // copy, and every row is an independent threadgroup (the tiled kernel of the folded form
        // would launch one per head only).
        let (_, n_kv_heads, kv_len, head_dim) = k.dims4()?;
        let shape = (rows, n_kv_heads, kv_len, head_dim);
        let mask = plan.try_mask()?.reshape((rows, 1, 1, kv_len))?;
        return sdpa(
            q,
            &k.broadcast_as(shape)?,
            &v.broadcast_as(shape)?,
            scale,
            Mask::Additive(&mask),
        );
    }
    // Elsewhere (the composed implementation copies its operands) fold the rows into the query
    // axis of the single batch row instead: [rows, h, 1, d] -> [1, h, rows, d].
    let out = sdpa(
        &q.transpose(0, 2)?,
        &k,
        &v,
        scale,
        Mask::Additive(plan.try_mask()?),
    )?;
    out.transpose(0, 2)?.contiguous()
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::type_complexity,
    clippy::needless_range_loop
)]
mod tests {
    use super::*;
    use crate::device::testing::{
        attention_reference as reference, devices, diff, noise, tensor, to_f32,
    };

    struct Case {
        b: usize,
        hq: usize,
        hkv: usize,
        tq: usize,
        tk: usize,
        d: usize,
    }

    fn make(c: &Case, seed: u64, dtype: DType, device: &Device) -> (Tensor, Tensor, Tensor) {
        let q = tensor(
            &noise(c.b * c.hq * c.tq * c.d, seed, 1.5),
            &[c.b, c.hq, c.tq, c.d],
            dtype,
            device,
        )
        .unwrap();
        let k = tensor(
            &noise(c.b * c.hkv * c.tk * c.d, seed + 1, 1.5),
            &[c.b, c.hkv, c.tk, c.d],
            dtype,
            device,
        )
        .unwrap();
        let v = tensor(
            &noise(c.b * c.hkv * c.tk * c.d, seed + 2, 1.5),
            &[c.b, c.hkv, c.tk, c.d],
            dtype,
            device,
        )
        .unwrap();
        (q, k, v)
    }

    #[test]
    fn plain_attention_matches_the_reference_for_every_mask_kind() {
        let cases = [
            Case {
                b: 1,
                hq: 16,
                hkv: 8,
                tq: 3,
                tk: 10,
                d: 128,
            }, // causal lower-right (ops_unit)
            Case {
                b: 1,
                hq: 16,
                hkv: 8,
                tq: 1,
                tk: 12,
                d: 128,
            }, // decode
            Case {
                b: 1,
                hq: 16,
                hkv: 8,
                tq: 4,
                tk: 4,
                d: 128,
            }, // bidirectional
            Case {
                b: 2,
                hq: 14,
                hkv: 14,
                tq: 9,
                tk: 9,
                d: 64,
            }, // MHA, audio-style, tiled kernel
            Case {
                b: 1,
                hq: 16,
                hkv: 8,
                tq: 37,
                tk: 61,
                d: 128,
            }, // prefill with a past
        ];
        for device in devices() {
            for (ci, c) in cases.iter().enumerate() {
                let (q, k, v) = make(c, 10 + ci as u64, DType::F16, &device);
                let (qh, kh, vh) = (
                    to_f32(&q).unwrap(),
                    to_f32(&k).unwrap(),
                    to_f32(&v).unwrap(),
                );
                let dims = (c.b, c.hq, c.hkv, c.tq, c.tk);
                let scale = 1.0 / (c.d as f32).sqrt();
                let past = c.tk - c.tq;
                for (name, mask_kind) in [("none", 0), ("causal", 1), ("additive", 2)] {
                    if mask_kind == 1 && c.tq > c.tk {
                        continue;
                    }
                    // an additive mask hiding every third key (never all keys of a query)
                    let hide = |j: usize| j % 3 == 1 && j + 1 < c.tk;
                    let mut mv = vec![0f32; c.b * c.tq * c.tk];
                    for bi in 0..c.b {
                        for i in 0..c.tq {
                            for j in 0..c.tk {
                                if hide(j) {
                                    mv[(bi * c.tq + i) * c.tk + j] = f32::NEG_INFINITY;
                                }
                            }
                        }
                    }
                    let mask_t = tensor(&mv, &[c.b, 1, c.tq, c.tk], DType::F16, &device).unwrap();
                    let visible: Box<dyn Fn(usize, usize, usize) -> bool> = match mask_kind {
                        0 => Box::new(|_, _, _| true),
                        1 => Box::new(move |_, i, j| j <= i + past),
                        _ => Box::new(move |_, _, j| !hide(j)),
                    };
                    let want = reference(&qh, &kh, &vh, dims, scale, &*visible);
                    let m = match mask_kind {
                        0 => Mask::None,
                        1 => Mask::Causal,
                        _ => Mask::Additive(&mask_t),
                    };
                    for (impl_name, got) in [
                        ("sdpa", sdpa(&q, &k, &v, scale, m).unwrap()),
                        ("composed", sdpa_composed(&q, &k, &v, scale, m).unwrap()),
                    ] {
                        assert_eq!((got.dims(), got.dtype()), (q.dims(), DType::F16));
                        let (max, rms) = diff(&to_f32(&got).unwrap(), &want);
                        assert!(
                            max < 0.01 && rms < 0.003,
                            "{impl_name} case {ci} mask {name} on {}: max {max} rms {rms}",
                            crate::device::name(&device)
                        );
                    }
                }
            }
        }
    }

    /// The rule of the CPU route, by platform and number of queries: the fork's kernel everywhere
    /// it was measured (Apple silicon, aarch64 Linux), and on any other CPU the composed code from
    /// 256 queries (a precaution: not measured). The same for every mask and float type.
    #[test]
    fn the_cpu_route_is_pinned_by_the_platform_and_the_number_of_queries() {
        use Matmul::{AppleSilicon, GemmAarch64, Unmeasured};
        assert_eq!(cpu_composed_from(AppleSilicon), None);
        assert_eq!(cpu_composed_from(GemmAarch64), None);
        assert_eq!(cpu_composed_from(Unmeasured), Some(256));
        for matmul in [AppleSilicon, GemmAarch64, Unmeasured] {
            for q_len in [1usize, 2, 12, 40, 47, 63, 64, 104, 128, 225, 255] {
                assert!(
                    !route_to_composed(q_len, matmul),
                    "{q_len} queries ({matmul:?}) must stay on the kernel"
                );
            }
            for q_len in [256usize, 257, 300, 512, 4096] {
                assert_eq!(
                    route_to_composed(q_len, matmul),
                    cpu_composed_from(matmul).is_some(),
                    "{q_len} queries ({matmul:?})"
                );
            }
        }
        // the platform of this build is one of the three, and is the one that the rule asks
        let current = Matmul::current();
        assert_eq!(
            current == Matmul::AppleSilicon,
            cfg!(all(target_vendor = "apple", target_arch = "aarch64"))
        );
        assert_eq!(
            current == Matmul::GemmAarch64,
            cfg!(all(not(target_vendor = "apple"), target_arch = "aarch64"))
        );
    }

    /// `sdpa` on the CPU takes the route of the rule: where the rule says composed, the same bits
    /// as `sdpa_composed`, elsewhere the fork's kernel (other bits: another order of summation).
    #[test]
    fn sdpa_on_the_cpu_takes_the_route_of_the_rule() {
        if std::env::var_os("CHIME_CANDLE_CPU_ATTENTION").is_some() {
            return; // a forced route: `tests/cpu_attention_route.rs`
        }
        let cpu = Device::Cpu;
        let matmul = Matmul::current();
        for (q_len, causal) in [(255usize, false), (256, false), (300, false), (300, true)] {
            let case = Case {
                b: 1,
                hq: 4,
                hkv: 2,
                tq: q_len,
                tk: q_len,
                d: 64,
            };
            let (q, k, v) = make(&case, 21, DType::F32, &cpu);
            let scale = 0.125;
            let mask = if causal { Mask::Causal } else { Mask::None };
            let routed = to_f32(&sdpa(&q, &k, &v, scale, mask).unwrap()).unwrap();
            let by_composed = to_f32(&sdpa_composed(&q, &k, &v, scale, mask).unwrap()).unwrap();
            let again = to_f32(&sdpa_composed(&q, &k, &v, scale, mask).unwrap()).unwrap();
            assert_eq!(
                by_composed, again,
                "the composed code is not deterministic here"
            );
            let composed = route_to_composed(q_len, matmul);
            assert_eq!(
                routed == by_composed,
                composed,
                "{q_len} queries (causal: {causal})"
            );
            // and the two agree to rounding
            let (max, _) = diff(&routed, &by_composed);
            assert!(max < 1e-4, "{q_len} queries: {max}");
        }
    }

    #[test]
    fn a_single_query_honours_the_additive_mask() {
        // Upstream candle ignores the mask when q_len == 1 (PLAN section 5 item 4).
        for device in devices() {
            let c = Case {
                b: 2,
                hq: 16,
                hkv: 8,
                tq: 1,
                tk: 11,
                d: 128,
            };
            let (q, k, v) = make(&c, 77, DType::F16, &device);
            // batch row 0 loses its last 4 keys, row 1 sees everything
            let mut mv = vec![0f32; 2 * 11];
            for j in 7..11 {
                mv[j] = f32::NEG_INFINITY;
            }
            let mask = tensor(&mv, &[2, 1, 1, 11], DType::F16, &device).unwrap();
            let masked = to_f32(&sdpa(&q, &k, &v, 0.088, Mask::Additive(&mask)).unwrap()).unwrap();
            let open = to_f32(&sdpa(&q, &k, &v, 0.088, Mask::None).unwrap()).unwrap();
            let row = 16 * 128;
            // row 1 is unaffected, row 0 differs a lot
            let (max_same, _) = diff(&masked[row..], &open[row..]);
            let (max_diff, _) = diff(&masked[..row], &open[..row]);
            assert!(max_same < 1e-3, "unmasked row changed: {max_same}");
            assert!(max_diff > 0.05, "the mask was ignored: {max_diff}");
            // and equals attention over the first 7 keys only
            let k7 = k.narrow(2, 0, 7).unwrap();
            let v7 = v.narrow(2, 0, 7).unwrap();
            let q0 = q.narrow(0, 0, 1).unwrap();
            let want = to_f32(
                &sdpa(
                    &q0,
                    &k7.narrow(0, 0, 1).unwrap(),
                    &v7.narrow(0, 0, 1).unwrap(),
                    0.088,
                    Mask::None,
                )
                .unwrap(),
            )
            .unwrap();
            let (max, _) = diff(&masked[..row], &want);
            assert!(
                max < 5e-3,
                "masked decode != attention over the visible keys: {max}"
            );
        }
    }

    #[test]
    fn strided_views_of_a_longer_cache_are_accepted() {
        for device in devices() {
            let c = Case {
                b: 1,
                hq: 16,
                hkv: 8,
                tq: 5,
                tk: 40,
                d: 128,
            };
            let (q, k, v) = make(&c, 5, DType::F16, &device);
            let n = 23;
            let (kn, vn) = (k.narrow(2, 0, n).unwrap(), v.narrow(2, 0, n).unwrap());
            assert!(!kn.is_contiguous());
            let got = to_f32(&sdpa(&q, &kn, &vn, 0.09, Mask::Causal).unwrap()).unwrap();
            let want = to_f32(
                &sdpa(
                    &q,
                    &kn.contiguous().unwrap(),
                    &vn.contiguous().unwrap(),
                    0.09,
                    Mask::Causal,
                )
                .unwrap(),
            )
            .unwrap();
            let (max, _) = diff(&got, &want);
            assert!(max < 1e-3, "{max}");
        }
    }

    #[test]
    fn fully_masked_queries_give_zeros_and_bad_shapes_are_errors() {
        for device in devices() {
            let c = Case {
                b: 1,
                hq: 4,
                hkv: 2,
                tq: 2,
                tk: 6,
                d: 64,
            };
            let (q, k, v) = make(&c, 3, DType::F16, &device);
            let mut mv = vec![0f32; 2 * 6];
            for j in 0..6 {
                mv[j] = f32::NEG_INFINITY; // query 0 sees nothing
            }
            let mask = tensor(&mv, &[1, 1, 2, 6], DType::F16, &device).unwrap();
            for out in [
                sdpa(&q, &k, &v, 0.125, Mask::Additive(&mask)).unwrap(),
                sdpa_composed(&q, &k, &v, 0.125, Mask::Additive(&mask)).unwrap(),
            ] {
                let o = to_f32(&out).unwrap();
                for h in 0..4 {
                    assert!(
                        o[(h * 2) * 64..(h * 2 + 1) * 64].iter().all(|&x| x == 0.0),
                        "head {h} query 0 is not zero"
                    );
                    assert!(
                        o[(h * 2 + 1) * 64..(h * 2 + 2) * 64]
                            .iter()
                            .any(|&x| x != 0.0)
                    );
                }
            }
            // more queries than keys with a causal mask, GQA mismatch, dtype mismatch
            let (q2, k2, v2) = make(
                &Case {
                    b: 1,
                    hq: 4,
                    hkv: 2,
                    tq: 5,
                    tk: 3,
                    d: 64,
                },
                9,
                DType::F16,
                &device,
            );
            assert!(sdpa(&q2, &k2, &v2, 0.125, Mask::Causal).is_err());
            let (q3, k3, v3) = make(
                &Case {
                    b: 1,
                    hq: 5,
                    hkv: 2,
                    tq: 1,
                    tk: 3,
                    d: 64,
                },
                9,
                DType::F16,
                &device,
            );
            assert!(sdpa(&q3, &k3, &v3, 0.125, Mask::None).is_err());
            let kf = k.to_dtype(DType::F32).unwrap();
            assert!(sdpa(&q, &kf, &v, 0.125, Mask::None).is_err());
        }
    }

    /// No query gives the empty output and no key gives zeros, without a kernel: a zero-length
    /// dispatch panics on Metal (and poisons the device for the process).
    #[test]
    fn no_query_gives_the_empty_output_and_no_key_gives_zeros() {
        for device in devices() {
            for dtype in [DType::F16, DType::F32] {
                for d in [64usize, 128] {
                    let case = |b, tq, tk| Case {
                        b,
                        hq: 4,
                        hkv: 2,
                        tq,
                        tk,
                        d,
                    };
                    for run in [sdpa, sdpa_composed] {
                        // no query, no key, nothing, an empty batch
                        for (b, tq, tk) in [(1, 0, 5), (1, 0, 0), (0, 3, 5)] {
                            let (q, k, v) = make(&case(b, tq, tk), 5, dtype, &device);
                            for mask in [Mask::None, Mask::Causal] {
                                let out = run(&q, &k, &v, 0.125, mask).unwrap();
                                assert_eq!(
                                    (out.dims(), out.dtype()),
                                    (&[b, 4, tq, d][..], dtype),
                                    "{b}x{tq}x{tk} {dtype:?} d={d}"
                                );
                            }
                        }
                        // queries over no key see nothing: zeros, whatever the (empty) mask says
                        let (q, k, v) = make(&case(1, 3, 0), 6, dtype, &device);
                        let out = run(&q, &k, &v, 0.125, Mask::None).unwrap();
                        assert_eq!(out.dims(), &[1, 4, 3, d]);
                        assert!(to_f32(&out).unwrap().iter().all(|&x| x == 0.0));
                        let mask = tensor(&[], &[1, 1, 3, 0], dtype, &device).unwrap();
                        let out = run(&q, &k, &v, 0.125, Mask::Additive(&mask)).unwrap();
                        assert!(to_f32(&out).unwrap().iter().all(|&x| x == 0.0));
                        // a causal mask still needs as many keys as queries; a mask that does
                        // not broadcast is still an error
                        assert!(run(&q, &k, &v, 0.125, Mask::Causal).is_err());
                        let bad = tensor(&[0.0; 6], &[1, 1, 3, 2], dtype, &device).unwrap();
                        assert!(run(&q, &k, &v, 0.125, Mask::Additive(&bad)).is_err());
                    }
                }
            }
            // ragged attention of no row, over an arena with and without positions
            let k = tensor(
                &noise(2 * 8 * 64, 2, 1.0),
                &[1, 2, 8, 64],
                DType::F16,
                &device,
            )
            .unwrap();
            let q = tensor(&[], &[0, 4, 1, 64], DType::F16, &device).unwrap();
            for kv_len in [4, 0] {
                let plan = RaggedPlan::new(vec![], kv_len, DType::F16, &device).unwrap();
                let out = sdpa_ragged(&q, &k, &k, &plan, 0.125).unwrap();
                assert_eq!(out.dims(), &[0, 4, 1, 64]);
            }
            // and the device still computes
            let (q, k, v) = make(
                &Case {
                    b: 1,
                    hq: 4,
                    hkv: 2,
                    tq: 2,
                    tk: 5,
                    d: 64,
                },
                7,
                DType::F16,
                &device,
            );
            assert!(
                to_f32(&sdpa(&q, &k, &v, 0.125, Mask::None).unwrap())
                    .unwrap()
                    .iter()
                    .any(|&x| x != 0.0)
            );
        }
    }

    /// Visible keys of a ragged row: a shared prefix range and a few scattered positions.
    fn ragged_rows(rows: usize, prefix: usize, kv_len: usize) -> Vec<RowKeys> {
        (0..rows)
            .map(|r| {
                let own = kv_len - rows + r; // the row's own new position, last of its extras
                let mut extra: Vec<u32> = (0..r % 5)
                    .map(|i| (prefix + (r * 7 + i * 3) % (kv_len - rows - prefix).max(1)) as u32)
                    .collect();
                extra.sort_unstable();
                extra.dedup();
                extra.push(own as u32);
                RowKeys {
                    prefix: 0..prefix,
                    extra,
                }
            })
            .collect()
    }

    #[test]
    fn ragged_attention_equals_per_row_attention_over_the_visible_keys() {
        for device in devices() {
            for (rows, prefix, extra_room) in [
                (1usize, 9usize, 12usize),
                (3, 20, 30),
                (8, 24, 40),
                (12, 17, 60),
                (18, 25, 90),
                (1, 280, 20), // one long row: the composed attention, the dense mask built lazily
            ] {
                let kv_len = prefix + extra_room + rows;
                let cap = kv_len + 7; // the arena is longer than the plan
                let (hq, hkv, d) = (16usize, 8usize, 128usize);
                let q = tensor(
                    &noise(rows * hq * d, 31, 1.5),
                    &[rows, hq, 1, d],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let k = tensor(
                    &noise(hkv * cap * d, 32, 1.5),
                    &[1, hkv, cap, d],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let v = tensor(
                    &noise(hkv * cap * d, 33, 1.5),
                    &[1, hkv, cap, d],
                    DType::F16,
                    &device,
                )
                .unwrap();
                let plan_rows = ragged_rows(rows, prefix, kv_len);
                // the composed attention with the dense mask, then the fused kernel's key lists
                for fused in [false, true] {
                    let plan = RaggedPlan::with_fused(
                        plan_rows.clone(),
                        kv_len,
                        DType::F16,
                        &device,
                        fused,
                    )
                    .unwrap();
                    assert_eq!(
                        (plan.rows(), plan.kv_len(), plan.mask().dims()),
                        (rows, kv_len, &[1, 1, rows, kv_len][..])
                    );
                    assert_eq!(plan.keys().is_some(), fused && device.is_metal());
                    let got = sdpa_ragged(&q, &k, &v, &plan, 0.0884).unwrap();
                    assert_eq!(
                        (got.dims(), got.dtype()),
                        (&[rows, hq, 1, d][..], DType::F16)
                    );
                    // reference: row r attends exactly its visible keys
                    let (qh, kh, vh) = (
                        to_f32(&q).unwrap(),
                        to_f32(&k).unwrap(),
                        to_f32(&v).unwrap(),
                    );
                    let mut want = Vec::new();
                    for (r, keys) in plan_rows.iter().enumerate() {
                        let mut vis = vec![false; cap];
                        for p in keys.prefix.clone() {
                            vis[p] = true;
                        }
                        for &p in &keys.extra {
                            vis[p as usize] = true;
                        }
                        let qr = &qh[r * hq * d..(r + 1) * hq * d];
                        want.extend(reference(
                            qr,
                            &kh,
                            &vh,
                            (1, hq, hkv, 1, cap),
                            0.0884,
                            &|_, _, j| vis[j],
                        ));
                    }
                    let (max, rms) = diff(&to_f32(&got).unwrap(), &want);
                    assert!(
                        max < 0.01 && rms < 0.003,
                        "{rows} rows on {} (fused {fused}): max {max} rms {rms}",
                        crate::device::name(&device)
                    );
                }
            }
        }
    }

    #[test]
    fn a_fused_plan_builds_the_dense_mask_when_the_composed_code_asks_for_it() {
        for device in devices() {
            let rows = vec![
                RowKeys {
                    prefix: 0..3,
                    extra: vec![5],
                },
                RowKeys {
                    prefix: 1..2,
                    extra: vec![4, 6],
                },
            ];
            let eager =
                RaggedPlan::with_fused(rows.clone(), 7, DType::F16, &device, false).unwrap();
            let lazy = RaggedPlan::with_fused(rows, 7, DType::F16, &device, true).unwrap();
            assert_eq!(
                to_f32(eager.try_mask().unwrap()).unwrap(),
                to_f32(lazy.try_mask().unwrap()).unwrap()
            );
            assert_eq!(lazy.mask().dims(), &[1, 1, 2, 7]);
        }
    }

    #[test]
    fn ragged_plans_validate_their_rows() {
        let dev = Device::Cpu;
        let ok = RowKeys {
            prefix: 0..2,
            extra: vec![3],
        };
        assert_eq!(ok.len(), 3);
        assert!(RaggedPlan::new(vec![ok.clone()], 4, DType::F16, &dev).is_ok());
        assert!(
            RaggedPlan::new(vec![ok.clone()], 3, DType::F16, &dev).is_err(),
            "position 3 of 3"
        );
        let empty = RowKeys {
            prefix: 0..0,
            extra: vec![],
        };
        assert!(empty.is_empty());
        assert!(RaggedPlan::new(vec![empty], 4, DType::F16, &dev).is_err());
        assert!(RaggedPlan::new(vec![ok.clone()], 4, DType::U8, &dev).is_err());
        for dt in [DType::F16, DType::BF16, DType::F32] {
            let p = RaggedPlan::new(vec![ok.clone()], 5, dt, &dev).unwrap();
            let m = to_f32(p.mask()).unwrap();
            assert_eq!(
                m.iter().map(|v| *v == 0.0).collect::<Vec<_>>(),
                [true, true, false, true, false],
                "{dt:?}"
            );
            assert!(m[2].is_infinite() && m[2] < 0.0);
        }
        // wrong number of rows or short arena
        let plan = RaggedPlan::new(vec![ok.clone(), ok], 4, DType::F16, &dev).unwrap();
        let q = tensor(&noise(4 * 64, 1, 1.0), &[1, 4, 1, 64], DType::F16, &dev).unwrap();
        let k = tensor(&noise(2 * 4 * 64, 2, 1.0), &[1, 2, 4, 64], DType::F16, &dev).unwrap();
        assert!(
            sdpa_ragged(&q, &k, &k, &plan, 0.125).is_err(),
            "1 query row for a 2-row plan"
        );
    }
}
