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

use crate::{
    device::{DType, Device, Result, Tensor, not_implemented},
    loader::RawTensors,
    quant::{AffineQTensor, Linear, QuantSpec},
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
        let _ = (raw, prefix, q);
        not_implemented("embedding::Embedding::load")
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
        let _ = ids;
        not_implemented("embedding::Embedding::lookup_ids")
    }

    /// Embeds a host slice of token ids into `[ids.len(), dim]`. Ids beyond the table are clamped
    /// to the last row (the MLX engine clamps token ids to `[0, vocab - 1]` the same way before
    /// every lookup). The id tensor is built on the CPU, so nothing waits for the GPU.
    ///
    /// # Errors
    ///
    /// Fails on a device error.
    pub fn lookup_slice(&self, ids: &[u32]) -> Result<Tensor> {
        let _ = ids;
        not_implemented("embedding::Embedding::lookup_slice")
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
        let _ = (tokens, batch_size, step_len);
        not_implemented("embedding::Embedding::lookup_batch")
    }

    /// Projects `hidden[..., dim]` through the tied table into vocabulary logits
    /// `[..., vocab]` (`x @ E^T`), in the dtype of `hidden`, F32 accumulation.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn project_logits(&self, hidden: &Tensor) -> Result<Tensor> {
        let _ = hidden;
        not_implemented("embedding::Embedding::project_logits")
    }

    /// Exact next-token log-probabilities: `log_softmax(project_logits(hidden))` over the whole
    /// vocabulary, **computed in F32** (the logits are cast first), returned as F32
    /// `[..., vocab]`. This is the head of the prefix cache, of candidate scoring and of the
    /// exact (non-SNLM) beam step; the SNLM step uses [`Self::rows_dot`] instead.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn log_probs(&self, hidden: &Tensor) -> Result<Tensor> {
        let _ = hidden;
        not_implemented("embedding::Embedding::log_probs")
    }

    /// The scores of a few candidate rows: `h[..., dim] . E[ids]^T` -> `[..., ids.len()]` in the
    /// dtype of `h`, F32 accumulation. Only the `ids.len()` selected rows are read and
    /// multiplied (the self-normalizing head: `rows_dot(h, allowed) - snlm_log_z`); duplicate and
    /// unsorted ids are fine, ids beyond the table are clamped to the last row like
    /// [`Self::lookup_slice`].
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn rows_dot(&self, h: &Tensor, ids: &[u32]) -> Result<Tensor> {
        let _ = (h, ids);
        not_implemented("embedding::Embedding::rows_dot")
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
        let _ = device;
        not_implemented("embedding::Embedding::to_device")
    }
}
