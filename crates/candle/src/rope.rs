//! Rotary position embeddings (the analogue of `mlx_rs::fast::{rope, rope_dynamic}`).
//!
//! Non-traditional layout ("rotate half": element `i` is paired with `i + head_dim / 2`), base
//! `theta` (1e6 in all Chime models), scale 1. The sine and cosine tables are built once in F32
//! and the rotation is computed in F32 and rounded once to the activation dtype, which is what the
//! MLX kernel does and the most accurate choice for F16 activations.
//!
//! # Per-row positions
//!
//! Ragged beams have different lengths, so the kernel takes **one start position per batch row**
//! ([`RowPositions`], an on-device tensor): token `t` of row `b` is rotated by position
//! `start[b] + t`. No table rows are gathered per beam and nothing is padded. A
//! [`RowPositions`] is built once per model step and shared by the 12 to 28 layers and by q and k.

use crate::device::{Device, Result, Tensor, not_implemented};

/// The F32 cosine and sine tables of one `(head_dim, theta)` pair, `[max_pos, head_dim / 2]`.
#[derive(Debug, Clone)]
pub struct RopeTables {
    cos: Tensor,
    sin: Tensor,
    head_dim: usize,
}

impl RopeTables {
    /// Builds the tables for positions `0..max_pos` on `device`:
    /// `angle(p, i) = p * theta^(-2i / head_dim)`.
    ///
    /// # Errors
    ///
    /// Fails when `head_dim` is odd or zero, or on a device error.
    pub fn new(head_dim: usize, theta: f32, max_pos: usize, device: &Device) -> Result<Self> {
        let _ = (head_dim, theta, max_pos, device);
        not_implemented("rope::RopeTables::new")
    }

    /// Number of positions the tables cover; a rotation at a position `>= max_positions()` is an
    /// error ([`rope_rows`] checks the host copy of the positions, the kernel itself would write
    /// NaNs).
    #[must_use]
    pub fn max_positions(&self) -> usize {
        self.cos.dims().first().copied().unwrap_or(0)
    }

    /// The head dimension the tables rotate.
    #[must_use]
    pub const fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// Start positions of `starts.len()` batch rows, uploaded once (see [`RowPositions`]).
    ///
    /// # Errors
    ///
    /// Fails when a start is beyond the tables or on a device error.
    pub fn positions(&self, starts: &[usize]) -> Result<RowPositions> {
        let _ = (starts, &self.sin);
        not_implemented("rope::RopeTables::positions")
    }

    /// The same start position `start` for `rows` batch rows (a single sequence: `rows == 1`).
    ///
    /// # Errors
    ///
    /// As [`Self::positions`].
    pub fn offset(&self, start: usize, rows: usize) -> Result<RowPositions> {
        self.positions(&vec![start; rows])
    }

    /// Moves the tables to `device` (a cheap clone when they are already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let _ = device;
        not_implemented("rope::RopeTables::to_device")
    }
}

/// The start position of every batch row of a model step, on the device of the tables.
///
/// Created by [`RopeTables::positions`] / [`RopeTables::offset`] once per step. The host copy is
/// kept so that the range check of [`rope_rows`] needs no read back.
#[derive(Debug, Clone)]
pub struct RowPositions {
    host: Vec<usize>,
    device: Tensor,
}

impl RowPositions {
    /// The start positions on the host.
    #[must_use]
    pub fn starts(&self) -> &[usize] {
        &self.host
    }

    /// Number of batch rows.
    #[must_use]
    pub fn rows(&self) -> usize {
        self.host.len()
    }

    /// The `[rows]` `U32` tensor the kernel reads.
    #[must_use]
    pub const fn tensor(&self) -> &Tensor {
        &self.device
    }
}

/// Rotates `x[batch, heads, seq, head_dim]` with the positions `pos.starts()[b] + t` of row `b`,
/// token `t` (one fused dispatch on CPU and Metal). `x` is made contiguous when it is not.
///
/// # Errors
///
/// Fails when `pos` has not `x.dim(0)` rows, when `head_dim` differs from the tables, when a
/// position `start + seq - 1` is beyond the tables, or on a dtype or device mismatch.
pub fn rope_rows(x: &Tensor, pos: &RowPositions, tables: &RopeTables) -> Result<Tensor> {
    let _ = (x, pos, tables);
    not_implemented("rope::rope_rows")
}

/// Rotates `x[batch, heads, seq, head_dim]` with the positions `offset + t` for every row
/// (`mlx_rs::fast::rope` with a scalar offset). Builds its [`RowPositions`] internally: inside a
/// layer loop build one with [`RopeTables::offset`] and call [`rope_rows`] instead.
///
/// # Errors
///
/// As [`rope_rows`].
pub fn rope(x: &Tensor, tables: &RopeTables, offset: usize) -> Result<Tensor> {
    let rows = x.dims().first().copied().unwrap_or(0);
    let pos = tables.offset(offset, rows)?;
    rope_rows(x, &pos, tables)
}
