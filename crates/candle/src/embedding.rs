//! Token embedding table with tied `lm_head` (the analogue of `chime_mlx::Embedding`).
//!
//! The Chime packs store the embedding 8-bit (Pinyin, rewrite) or 6-bit (voice Pro) affine
//! quantized and tie it to the output head. All lookups dequantize **only the requested rows**
//! (`AffineQTensor::gather_dequantize`), and the self-normalizing (SNLM) head multiplies by **only
//! the candidate rows** ([`Embedding::rows_dot`]) instead of projecting the whole vocabulary.
//!
//! # Host round trips
//!
//! The fork checks row numbers on the host. Index tensors built by the methods taking `&[u32]`
//! live on the CPU, which is checked and uploaded without waiting for the GPU. The methods that
//! take a `&Tensor` of ids accept device tensors too, but a GPU tensor is read back (a round trip
//! of about 0.16 ms on an M5 Max): pass host slices inside a step.

use candle_nn::ops::log_softmax;

use crate::{
    device::{D, DType, Device, Error, Result, Tensor, cast, is_empty},
    loader::{RawTensors, take},
    quant::{AffineQTensor, Linear, QuantSpec, affine_from_tensors, take_quant_tensors},
};

/// A token embedding table, dense or affine-quantized, usable as a tied output head.
#[derive(Debug, Clone)]
pub enum Embedding {
    /// An unquantized table `[vocab, dim]` (F16, BF16 or F32).
    Dense {
        /// The table `[vocab, dim]`.
        weight: Tensor,
    },
    /// An affine-quantized table `[vocab, dim]` (8-bit g64 in the Pinyin pack).
    Affine {
        /// The quantized table.
        w: AffineQTensor,
    },
}

impl Embedding {
    /// Loads the table at `{prefix}.weight` (+ `.scales` / `.biases` when `q` is `Some` and both
    /// exist), removing the consumed tensors from `raw`. Without quantization tensors the table is
    /// dense.
    ///
    /// # Errors
    ///
    /// Fails when `{prefix}.weight` is missing, on a spec that disagrees with the tensor shapes, or
    /// on inconsistent tensors.
    pub fn load(raw: &mut RawTensors, prefix: &str, q: Option<QuantSpec>) -> Result<Self> {
        let weight = take(raw, &format!("{prefix}.weight"))?;
        if let Some(spec) = q
            && let Some((scales, biases)) = take_quant_tensors(raw, prefix)
        {
            return Ok(Self::Affine {
                w: affine_from_tensors(prefix, weight, scales, biases, spec)?,
            });
        }
        if weight.dtype() == DType::U32 {
            return Err(Error::Msg(format!(
                "`{prefix}.weight` is a packed U32 table but `{prefix}.scales` / \
                 `{prefix}.biases` or the quantization spec are missing"
            )));
        }
        weight
            .dims2()
            .map_err(|e| Error::Msg(format!("`{prefix}.weight`: {e}")))?;
        Ok(Self::Dense { weight })
    }

    /// Number of rows (the vocabulary size).
    #[must_use]
    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Dense { weight } => weight.dims().first().copied().unwrap_or(0),
            Self::Affine { w } => w.dims().0,
        }
    }

    /// Row width (the model dimension).
    #[must_use]
    pub fn dim(&self) -> usize {
        match self {
            Self::Dense { weight } => weight.dims().get(1).copied().unwrap_or(0),
            Self::Affine { w } => w.dims().1,
        }
    }

    /// Embeds `ids` (`[...]`, `U8`, `U32` or non-negative `I64`, any device) into `[..., dim]`.
    /// The dtype is the dtype of the scales (F16 in the packs) for a quantized table and the
    /// table's dtype for a dense one. An id outside the table is an error (see
    /// [`Self::lookup_slice`] for the clamping variant).
    ///
    /// # Errors
    ///
    /// Fails on an id outside the table, a wrong id dtype, or a device mismatch.
    pub fn lookup_ids(&self, ids: &Tensor) -> Result<Tensor> {
        match self {
            Self::Affine { w } => w.gather_dequantize(ids),
            Self::Dense { weight } => {
                let mut out_dims = ids.dims().to_vec();
                out_dims.push(weight.dim(1)?);
                if is_empty(ids) {
                    // No id: no gather (a zero-length gather panics on Metal).
                    return Tensor::zeros(out_dims, weight.dtype(), weight.device());
                }
                let flat = ids.flatten_all()?;
                if flat.device().is_cpu() {
                    // Dense tables do not occur in the Chime packs; ids on the CPU are checked,
                    // ids on a GPU are not (they would need a read back).
                    let vocab = weight.dim(0)?;
                    let max = flat
                        .to_dtype(DType::I64)?
                        .max(0)
                        .and_then(|m| m.to_scalar::<i64>());
                    if let Ok(max) = max
                        && usize::try_from(max).map_or(true, |m| m >= vocab)
                    {
                        return Err(Error::Msg(format!(
                            "embedding id {max} is outside the table of {vocab} rows"
                        )));
                    }
                }
                weight
                    .index_select(&flat.to_device(weight.device())?, 0)?
                    .reshape(out_dims)
            }
        }
    }

    /// Embeds a host slice of token ids into `[ids.len(), dim]`. Ids beyond the table are clamped
    /// to the last row (the MLX engine clamps token ids to `[0, vocab - 1]` the same way before
    /// every lookup). The id tensor is built on the CPU, so nothing waits for the GPU.
    ///
    /// # Errors
    ///
    /// Fails on a device error.
    pub fn lookup_slice(&self, ids: &[u32]) -> Result<Tensor> {
        self.lookup_ids(&self.host_ids(ids)?)
    }

    /// Embeds `batch_size * step_len` tokens (row-major `[batch, step]`) into
    /// `[batch_size, step_len, dim]`; ids are clamped like [`Self::lookup_slice`].
    ///
    /// # Errors
    ///
    /// Fails when `tokens.len() != batch_size * step_len` or on a device error.
    pub fn lookup_batch(
        &self,
        tokens: &[u32],
        batch_size: usize,
        step_len: usize,
    ) -> Result<Tensor> {
        if batch_size.checked_mul(step_len) != Some(tokens.len()) {
            return Err(Error::Msg(format!(
                "lookup_batch: {} tokens for a [{batch_size}, {step_len}] batch",
                tokens.len()
            )));
        }
        self.lookup_slice(tokens)?
            .reshape((batch_size, step_len, self.dim()))
    }

    /// Projects `hidden[..., dim]` through the tied table into vocabulary logits
    /// `[..., vocab]` (`x @ E^T`), in the dtype of `hidden`, F32 accumulation.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        match self {
            Self::Affine { w } => w.matmul_t(hidden),
            Self::Dense { .. } => self.to_tied_linear().forward(hidden),
        }
    }

    /// Exact next-token log-probabilities: `log_softmax(project_logits(hidden))` over the whole
    /// vocabulary, **computed in F32** (the logits are cast first), returned as F32
    /// `[..., vocab]` (an empty tensor for no row). This is the head of the prefix cache, of
    /// candidate scoring and of the exact (non-SNLM) beam step; the SNLM step uses
    /// [`Self::rows_dot`] instead.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn log_probs(&self, hidden: &Tensor) -> Result<Tensor> {
        let logits = cast(&self.project_logits(hidden)?, DType::F32)?;
        if is_empty(&logits) {
            // No row to normalize: `log_softmax` of nothing is an error on the CPU and a panic on
            // Metal.
            return Ok(logits);
        }
        log_softmax(&logits, D::Minus1)
    }

    /// The scores of a few candidate rows: `h[..., dim] . E[ids]^T` -> `[..., ids.len()]` in the
    /// dtype of `h`, F32 accumulation. Only the `ids.len()` selected rows are read and
    /// multiplied (the self-normalizing head: `rows_dot(h, allowed) - snlm_log_z`); duplicate and
    /// unsorted ids are fine, ids beyond the table are clamped to the last row like
    /// [`Self::lookup_slice`]. No id gives `[..., 0]`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn rows_dot(&self, h: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let rows = self.host_ids(ids)?;
        match self {
            Self::Affine { w } => w.matmul_t_rows(h, &rows),
            Self::Dense { weight } => {
                if ids.is_empty() {
                    // No candidate row: no gather (a zero-length gather panics on Metal).
                    return self.no_rows(h);
                }
                let selected = weight.index_select(&rows.to_device(weight.device())?, 0)?;
                Linear::Dense {
                    weight_t: selected.t()?,
                    bias: None,
                }
                .forward(h)
            }
        }
    }

    /// The `[..., 0]` scores of `h[..., dim]` over no candidate row.
    fn no_rows(&self, h: &Tensor) -> Result<Tensor> {
        let mut dims = h.dims().to_vec();
        match dims.last_mut() {
            Some(last) if *last == self.dim() => *last = 0,
            _ => {
                return Err(Error::Msg(format!(
                    "rows_dot: hidden states {:?} do not match the table width {}",
                    h.shape(),
                    self.dim()
                )));
            }
        }
        Tensor::zeros(dims, h.dtype(), h.device())
    }

    /// `ids` clamped to the table and uploaded as a CPU `U32` tensor.
    fn host_ids(&self, ids: &[u32]) -> Result<Tensor> {
        let last = u32::try_from(self.vocab_size().saturating_sub(1)).unwrap_or(u32::MAX);
        let clamped: Vec<u32> = ids.iter().map(|&i| i.min(last)).collect();
        Tensor::from_vec(clamped, ids.len(), &Device::Cpu)
    }

    /// The table as a bias-free [`Linear`] (`dim` -> `vocab`) that shares the buffers (no copy):
    /// the tied `lm_head`.
    #[must_use]
    pub fn to_tied_linear(&self) -> Linear {
        match self {
            Self::Dense { weight } => Linear::Dense {
                weight_t: weight.t().unwrap_or_else(|_| weight.clone()),
                bias: None,
            },
            Self::Affine { w } => Linear::Affine {
                w: w.clone(),
                bias: None,
            },
        }
    }

    /// The dtype of a looked-up row (see [`Self::lookup_ids`]).
    #[must_use]
    pub fn row_dtype(&self) -> DType {
        match self {
            Self::Dense { weight } => weight.dtype(),
            Self::Affine { w } => w.scale_dtype(),
        }
    }

    /// Moves the table to `device` (a cheap clone when it is already there).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(match self {
            Self::Dense { weight } => Self::Dense {
                weight: weight.to_device(device)?,
            },
            Self::Affine { w } => Self::Affine {
                w: w.to_device(device)?,
            },
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
mod tests {
    use super::*;
    use crate::device::testing::{devices, diff, noise, tensor, to_f32};

    const VOCAB: usize = 300;
    const DIM: usize = 128;

    fn table(device: &Device, quantized: bool) -> Embedding {
        let w = tensor(
            &noise(VOCAB * DIM, 9, 0.7),
            &[VOCAB, DIM],
            DType::F16,
            &Device::Cpu,
        )
        .unwrap();
        let mut raw = RawTensors::new();
        if quantized {
            let q = AffineQTensor::quantize(&w, 8, 64).unwrap();
            raw.insert("e.weight".into(), q.weight().to_device(device).unwrap());
            raw.insert("e.scales".into(), q.scales().to_device(device).unwrap());
            raw.insert("e.biases".into(), q.biases().to_device(device).unwrap());
            Embedding::load(&mut raw, "e", Some(QuantSpec::new(8, 64))).unwrap()
        } else {
            raw.insert("e.weight".into(), w.to_device(device).unwrap());
            Embedding::load(&mut raw, "e", None).unwrap()
        }
    }

    /// The table as an f32 host matrix `[vocab * dim]`.
    fn dense(e: &Embedding) -> Vec<f32> {
        match e {
            Embedding::Affine { w } => to_f32(&w.dequantize(DType::F16).unwrap()).unwrap(),
            Embedding::Dense { weight } => to_f32(weight).unwrap(),
        }
    }

    #[test]
    fn lookup_returns_the_dequantized_rows() {
        for device in devices() {
            for quantized in [true, false] {
                let e = table(&device, quantized);
                assert_eq!(
                    (e.vocab_size(), e.dim(), e.row_dtype()),
                    (VOCAB, DIM, DType::F16)
                );
                let all = dense(&e);
                let ids = [0u32, 5, 299, 17, 5];
                let got = to_f32(&e.lookup_slice(&ids).unwrap()).unwrap();
                let want: Vec<f32> = ids
                    .iter()
                    .flat_map(|&i| all[i as usize * DIM..(i as usize + 1) * DIM].to_vec())
                    .collect();
                assert_eq!(
                    got, want,
                    "quantized={quantized}: rows are exactly the dequantized rows"
                );
                // ids beyond the table are clamped to the last row
                let clamped =
                    to_f32(&e.lookup_slice(&[VOCAB as u32 + 10, u32::MAX]).unwrap()).unwrap();
                let last = &all[(VOCAB - 1) * DIM..];
                assert_eq!(&clamped[..DIM], last);
                assert_eq!(&clamped[DIM..], last);
                // shapes
                let b = e.lookup_batch(&[1, 2, 3, 4, 5, 6], 2, 3).unwrap();
                assert_eq!(b.dims(), &[2, 3, DIM]);
                assert!(e.lookup_batch(&[1, 2, 3], 2, 3).is_err());
                // a tensor of ids of any rank
                let idt = Tensor::from_vec(vec![1u32, 2, 3, 4], (2, 2), &Device::Cpu).unwrap();
                assert_eq!(e.lookup_ids(&idt).unwrap().dims(), &[2, 2, DIM]);
                // an id outside the table is an error for the tensor variant
                let bad = Tensor::from_vec(vec![VOCAB as u32], 1, &Device::Cpu).unwrap();
                assert!(e.lookup_ids(&bad).is_err());
            }
        }
    }

    #[test]
    fn projections_match_the_dense_reference() {
        for device in devices() {
            for quantized in [true, false] {
                let e = table(&device, quantized);
                let all = dense(&e);
                let m = 3;
                let h = tensor(&noise(m * DIM, 4, 1.0), &[m, DIM], DType::F16, &device).unwrap();
                let hf = to_f32(&h).unwrap();
                let mut logits = vec![0f32; m * VOCAB];
                for r in 0..m {
                    for v in 0..VOCAB {
                        logits[r * VOCAB + v] =
                            (0..DIM).map(|d| hf[r * DIM + d] * all[v * DIM + d]).sum();
                    }
                }
                let got = e.project_logits(&h).unwrap();
                assert_eq!((got.dims(), got.dtype()), (&[m, VOCAB][..], DType::F16));
                let (max, _) = diff(&to_f32(&got).unwrap(), &logits);
                assert!(max < 0.08, "project_logits q={quantized}: {max}");
                // rows_dot picks columns of the full projection (duplicates, unsorted, clamped)
                let ids = [7u32, 299, 7, 0, 1000];
                let rows = e.rows_dot(&h, &ids).unwrap();
                assert_eq!(rows.dims(), &[m, ids.len()]);
                let want: Vec<f32> = (0..m)
                    .flat_map(|r| ids.iter().map(move |&i| (r, (i as usize).min(VOCAB - 1))))
                    .map(|(r, v)| logits[r * VOCAB + v])
                    .collect();
                let (max, _) = diff(&to_f32(&rows).unwrap(), &want);
                assert!(max < 0.08, "rows_dot q={quantized}: {max}");
                // log_probs: normalized, F32, equal to the reference log-softmax
                let lp = e.log_probs(&h).unwrap();
                assert_eq!(lp.dtype(), DType::F32);
                let lpv = to_f32(&lp).unwrap();
                for r in 0..m {
                    let row = &lpv[r * VOCAB..(r + 1) * VOCAB];
                    let total: f32 = row.iter().map(|v| v.exp()).sum();
                    assert!((total - 1.0).abs() < 1e-3, "row {r} sums to {total}");
                    let mx = logits[r * VOCAB..(r + 1) * VOCAB]
                        .iter()
                        .copied()
                        .fold(f32::MIN, f32::max);
                    let lse = mx
                        + logits[r * VOCAB..(r + 1) * VOCAB]
                            .iter()
                            .map(|v| (v - mx).exp())
                            .sum::<f32>()
                            .ln();
                    let want: Vec<f32> = logits[r * VOCAB..(r + 1) * VOCAB]
                        .iter()
                        .map(|v| v - lse)
                        .collect();
                    let (max, _) = diff(row, &want);
                    assert!(max < 0.08, "log_probs q={quantized}: {max}");
                }
                // the tied head is the same projection
                let tied = e.to_tied_linear().forward(&h).unwrap();
                let (max, _) = diff(&to_f32(&tied).unwrap(), &to_f32(&got).unwrap());
                assert!(max < 1e-3, "tied head {max}");
            }
        }
    }

    /// No row and no id are legal inputs: the result is empty on every device (a zero-length
    /// gather, cast or reduction panics on Metal and poisons the device for the process).
    #[test]
    fn heads_and_lookups_of_nothing_are_empty_on_every_device() {
        for device in devices() {
            for quantized in [true, false] {
                let e = table(&device, quantized);
                let none = tensor(&[], &[0, DIM], DType::F16, &device).unwrap();
                // lookups of no id, from host ids and from an id tensor of any rank
                assert_eq!(e.lookup_slice(&[]).unwrap().dims(), &[0, DIM]);
                assert_eq!(e.lookup_batch(&[], 2, 0).unwrap().dims(), &[2, 0, DIM]);
                let ids = Tensor::from_vec(Vec::<u32>::new(), (2, 0), &device).unwrap();
                assert_eq!(e.lookup_ids(&ids).unwrap().dims(), &[2, 0, DIM]);
                // the heads over no row
                assert_eq!(e.project_logits(&none).unwrap().dims(), &[0, VOCAB]);
                let lp = e.log_probs(&none).unwrap();
                assert_eq!((lp.dims(), lp.dtype()), (&[0, VOCAB][..], DType::F32));
                assert_eq!(e.rows_dot(&none, &[1, 2]).unwrap().dims(), &[0, 2]);
                // the SNLM head over no candidate id, and a width that does not fit the table
                let h = tensor(&noise(2 * DIM, 4, 1.0), &[2, DIM], DType::F16, &device).unwrap();
                let rows = e.rows_dot(&h, &[]).unwrap();
                assert_eq!((rows.dims(), rows.dtype()), (&[2, 0][..], DType::F16));
                let narrow = tensor(&noise(2 * 7, 4, 1.0), &[2, 7], DType::F16, &device).unwrap();
                assert!(e.rows_dot(&narrow, &[]).is_err(), "quantized={quantized}");
                // and the device is still usable
                assert_eq!(e.log_probs(&h).unwrap().dims(), &[2, VOCAB]);
            }
        }
    }

    #[test]
    fn packed_table_without_spec_is_rejected_and_tables_move() {
        let e = table(&Device::Cpu, true);
        let Embedding::Affine { w } = &e else {
            panic!()
        };
        let mut raw = RawTensors::from([("e.weight".to_string(), w.weight().clone())]);
        assert!(Embedding::load(&mut raw, "e", None).is_err());
        assert!(Embedding::load(&mut RawTensors::new(), "e", None).is_err());
        let devs = devices();
        if let Some(gpu) = devs.get(1) {
            let moved = e.to_device(gpu).unwrap();
            let a = to_f32(&moved.lookup_slice(&[3, 4]).unwrap()).unwrap();
            let b = to_f32(&e.lookup_slice(&[3, 4]).unwrap()).unwrap();
            assert_eq!(a, b);
        }
    }
}
