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

use candle_nn::rotary_emb;

use crate::device::{DType, Device, Error, MAX_ROWS, Result, Tensor};

/// Largest head dimension [`RopeTables::new`] accepts (Chime models use 128).
pub const MAX_HEAD_DIM: usize = 1 << 12;

/// Largest pair of tables, in bytes (`2 * max_pos * head_dim / 2` F32 values): Chime tables are
/// below 50 MB (128 dimensions over 40960 positions). A larger request is an error, because the
/// CPU allocator aborts the process on a request of terabytes.
pub const MAX_TABLE_BYTES: usize = 1 << 30;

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
    /// Fails when `head_dim` is odd, zero or above [`MAX_HEAD_DIM`], when `theta` is not a
    /// positive finite number, when there is no position or more than the 32-bit positions of the
    /// kernels, when the tables would exceed [`MAX_TABLE_BYTES`] (or their size overflows), or on
    /// a device error.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)] // table values
    pub fn new(head_dim: usize, theta: f32, max_pos: usize, device: &Device) -> Result<Self> {
        if head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(Error::Msg(format!(
                "rope: head dimension {head_dim} is not even"
            )));
        }
        if head_dim > MAX_HEAD_DIM {
            return Err(Error::Msg(format!(
                "rope: head dimension {head_dim} is above the limit of {MAX_HEAD_DIM}"
            )));
        }
        if !theta.is_finite() || theta <= 0.0 {
            return Err(Error::Msg(format!(
                "rope: theta {theta} is not a positive finite number"
            )));
        }
        if max_pos == 0 {
            return Err(Error::Msg("rope: no positions".into()));
        }
        let half = head_dim / 2;
        // Two F32 tables of `max_pos * half` values; positions are 32-bit words on the device.
        let table_bytes = max_pos
            .checked_mul(half)
            .and_then(|n| n.checked_mul(2 * std::mem::size_of::<f32>()))
            .filter(|&bytes| bytes <= MAX_TABLE_BYTES && u32::try_from(max_pos).is_ok());
        let Some(table_bytes) = table_bytes else {
            return Err(Error::Msg(format!(
                "rope: {max_pos} positions of {head_dim} dimensions exceed the limit of \
                 {MAX_TABLE_BYTES} bytes"
            )));
        };
        let table_len = table_bytes / (2 * std::mem::size_of::<f32>());
        let inv_freq: Vec<f64> = (0..half)
            .map(|i| f64::from(theta).powf(-2.0 * i as f64 / head_dim as f64))
            .collect();
        let mut cos = Vec::with_capacity(table_len);
        let mut sin = Vec::with_capacity(table_len);
        for p in 0..max_pos {
            for f in &inv_freq {
                let angle = p as f64 * f;
                cos.push(angle.cos() as f32);
                sin.push(angle.sin() as f32);
            }
        }
        Ok(Self {
            cos: Tensor::from_vec(cos, (max_pos, half), device)?,
            sin: Tensor::from_vec(sin, (max_pos, half), device)?,
            head_dim,
        })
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

    /// The F32 cosine and sine tables `[max_pos, head_dim / 2]` (for the fused kernels of
    /// `ops`, which read them directly).
    pub(crate) const fn tables(&self) -> (&Tensor, &Tensor) {
        (&self.cos, &self.sin)
    }

    /// Start positions of `starts.len()` batch rows, uploaded once (see [`RowPositions`]).
    ///
    /// # Errors
    ///
    /// Fails when a start is beyond the tables or on a device error.
    pub fn positions(&self, starts: &[usize]) -> Result<RowPositions> {
        let max = self.max_positions();
        let mut words = Vec::with_capacity(starts.len());
        for &s in starts {
            if s >= max {
                return Err(Error::Msg(format!(
                    "rope: start position {s} is beyond the {max} positions of the tables"
                )));
            }
            words.push(u32::try_from(s).map_err(|_| Error::Msg("rope: position overflow".into()))?);
        }
        Ok(RowPositions {
            host: starts.to_vec(),
            device: Tensor::from_vec(words, starts.len(), self.cos.device())?,
        })
    }

    /// The same start position `start` for `rows` batch rows (a single sequence: `rows == 1`).
    ///
    /// # Errors
    ///
    /// As [`Self::positions`], and when `rows` is above 2^20 (a count that large is a mistake,
    /// and it would be allocated).
    pub fn offset(&self, start: usize, rows: usize) -> Result<RowPositions> {
        if rows > MAX_ROWS {
            return Err(Error::Msg(format!(
                "rope: {rows} batch rows, at most {MAX_ROWS} are accepted"
            )));
        }
        self.positions(&vec![start; rows])
    }

    /// Moves the tables to `device` (a cheap clone when they are already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            cos: self.cos.to_device(device)?,
            sin: self.sin.to_device(device)?,
            head_dim: self.head_dim,
        })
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
    let (rows, _heads, seq, head_dim) = x.dims4()?;
    if head_dim != tables.head_dim {
        return Err(Error::Msg(format!(
            "rope: head dimension {head_dim} differs from the tables' {}",
            tables.head_dim
        )));
    }
    if pos.rows() != rows {
        return Err(Error::Msg(format!(
            "rope: {} start positions for {rows} batch rows",
            pos.rows()
        )));
    }
    let last = pos.host.iter().max().map_or(0, |&s| s.saturating_add(seq));
    if last > tables.max_positions() {
        return Err(Error::Msg(format!(
            "rope: position {} is beyond the {} positions of the tables",
            last.saturating_sub(1),
            tables.max_positions()
        )));
    }
    if !x.device().same_device(tables.cos.device()) {
        return Err(Error::Msg(
            "rope: activations and tables are on different devices".into(),
        ));
    }
    // The tables are F32: the rotation is computed in F32 and rounded once to the dtype of `x`.
    debug_assert_eq!(tables.cos.dtype(), DType::F32);
    rotary_emb::rope_rows(&x.contiguous()?, &pos.device, &tables.cos, &tables.sin)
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

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop
)]
mod tests {
    use super::*;
    use crate::device::testing::{devices, diff, noise, tensor, to_f32};

    /// f64 reference: rotate-half rope of `x[b, h, t, d]` with `pos[b] + t`.
    fn reference(x: &[f32], dims: [usize; 4], starts: &[usize], theta: f64) -> Vec<f32> {
        let [b, h, t, d] = dims;
        let mut out = vec![0f32; x.len()];
        for bi in 0..b {
            for hi in 0..h {
                for ti in 0..t {
                    let base = ((bi * h + hi) * t + ti) * d;
                    let p = (starts[bi] + ti) as f64;
                    for i in 0..d / 2 {
                        let a = p * theta.powf(-2.0 * i as f64 / d as f64);
                        let (s, c) = a.sin_cos();
                        let (x1, x2) = (f64::from(x[base + i]), f64::from(x[base + i + d / 2]));
                        out[base + i] = (x1 * c - x2 * s) as f32;
                        out[base + i + d / 2] = (x1 * s + x2 * c) as f32;
                    }
                }
            }
        }
        out
    }

    #[test]
    fn rows_rotate_by_their_own_start_position() {
        for device in devices() {
            let tables = RopeTables::new(128, 1e6, 64, &device).unwrap();
            assert_eq!((tables.max_positions(), tables.head_dim()), (64, 128));
            let dims = [4usize, 16, 3, 128];
            let xv = noise(dims.iter().product(), 1, 2.0);
            let x = tensor(&xv, &dims, DType::F16, &device).unwrap();
            let starts = [3usize, 17, 0, 5];
            let pos = tables.positions(&starts).unwrap();
            assert_eq!((pos.rows(), pos.starts()), (4, &starts[..]));
            let y = rope_rows(&x, &pos, &tables).unwrap();
            assert_eq!((y.dims(), y.dtype()), (&dims[..], DType::F16));
            let want = reference(&to_f32(&x).unwrap(), dims, &starts, 1e6);
            let (max, rms) = diff(&to_f32(&y).unwrap(), &want);
            assert!(
                max < 4e-3 && rms < 1e-3,
                "per-row rope: max {max} rms {rms}"
            );
            // the scalar form is the per-row form with equal starts
            let z = rope(&x, &tables, 17).unwrap();
            let want = reference(&to_f32(&x).unwrap(), dims, &[17; 4], 1e6);
            let (max, _) = diff(&to_f32(&z).unwrap(), &want);
            assert!(max < 4e-3, "scalar rope: {max}");
            // non-contiguous input (a transposed view) is accepted
            let xt = tensor(
                &noise(dims[0] * dims[2] * dims[1] * 128, 2, 2.0),
                &[dims[0], dims[2], dims[1], 128],
                DType::F16,
                &device,
            )
            .unwrap()
            .transpose(1, 2)
            .unwrap();
            let yt = rope_rows(&xt, &pos, &tables).unwrap();
            let want = reference(
                &to_f32(&xt.contiguous().unwrap()).unwrap(),
                dims,
                &starts,
                1e6,
            );
            let (max, _) = diff(&to_f32(&yt).unwrap(), &want);
            assert!(max < 4e-3, "strided input: {max}");
        }
    }

    #[test]
    fn positions_beyond_the_tables_and_bad_shapes_are_errors() {
        for device in devices() {
            let tables = RopeTables::new(64, 1e4, 16, &device).unwrap();
            assert!(tables.positions(&[16]).is_err());
            let x = tensor(
                &noise(2 * 2 * 4 * 64, 3, 1.0),
                &[2, 2, 4, 64],
                DType::F16,
                &device,
            )
            .unwrap();
            // start 14 + 4 tokens reaches position 17
            assert!(rope_rows(&x, &tables.positions(&[0, 14]).unwrap(), &tables).is_err());
            assert!(rope_rows(&x, &tables.positions(&[0]).unwrap(), &tables).is_err());
            let wrong = RopeTables::new(128, 1e4, 16, &device).unwrap();
            assert!(rope_rows(&x, &tables.positions(&[0, 0]).unwrap(), &wrong).is_err());
            assert!(RopeTables::new(63, 1e4, 16, &device).is_err());
            assert!(RopeTables::new(64, 1e4, 0, &device).is_err());
            // the last valid position works
            assert!(rope_rows(&x, &tables.positions(&[0, 12]).unwrap(), &tables).is_ok());
        }
    }

    #[test]
    fn tables_move_between_devices() {
        let devs = devices();
        let Some(gpu) = devs.get(1) else {
            return;
        };
        let cpu = RopeTables::new(64, 1e6, 32, &Device::Cpu).unwrap();
        let moved = cpu.to_device(gpu).unwrap();
        let x = tensor(&noise(2 * 64, 4, 1.0), &[1, 2, 1, 64], DType::F16, gpu).unwrap();
        let a = rope(&x, &moved, 9).unwrap();
        let b = rope(&x.to_device(&Device::Cpu).unwrap(), &cpu, 9).unwrap();
        let (max, _) = diff(&to_f32(&a).unwrap(), &to_f32(&b).unwrap());
        assert!(max < 4e-3, "{max}");
    }
}
