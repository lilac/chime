//! Dense & affine-quantized MLX linear projections with lazy `QKV`/`GateUp` fusion and `LoRA`
//! overlay support.

use std::{collections::HashMap, hash::BuildHasher};

use chime_nn::QuantConfig;
use mlx_rs::{
    Array,
    ops::{QuantizedMatmulOptions, concatenate, quantized_matmul},
};

use crate::{MlxError, map_mlx_err, take_tensor, transpose_2d};

/// Pre-transposed FP16 low-rank adapter overlay (`delta = (x @ a_t) @ b_t_scaled`) stacked
/// dynamically on top of an immutable dense or quantized [`Linear`] projection.
#[derive(Debug, Clone)]
pub struct LoraOverlay {
    /// Transposed down-projection `[in_dim, rank]` in FP16.
    pub a_t: Array,
    /// Transposed & pre-scaled up-projection `[rank, out_dim]` in FP16 (`scale * B^T`).
    pub b_t_scaled: Array,
}

/// Dense FP16/BF16 or affine-quantized MLX linear projection (`x @ W^T`).
#[derive(Debug, Clone)]
pub enum Linear {
    /// Unquantized weight stored pre-transposed as `[in_dim, out_dim]`.
    Dense {
        /// Pre-transposed weight matrix `[in_dim, out_dim]`.
        weight_t: Array,
    },
    /// MLX affine-quantized packed weights (`weight`, `scales`, `biases`).
    Quantized {
        /// Packed quantized weights `[out_dim, in_dim / pack]`.
        weight: Array,
        /// Per-group affine scales.
        scales: Array,
        /// Per-group affine biases.
        biases: Array,
        /// Quantization group size (typically `64`).
        group_size: i32,
        /// Quantization bit-width (`3`, `4`, `6`, or `8`).
        bits: i32,
    },
}

impl Linear {
    /// Loads a dense or quantized projection at `{prefix}.weight` (+ optional `.scales`/`.biases`).
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] if required tensors are missing or transpose fails.
    pub fn load<S: BuildHasher>(
        raw: &mut HashMap<String, Array, S>,
        prefix: &str,
        qcfg: Option<QuantConfig>,
    ) -> Result<Self, MlxError> {
        let weight = take_tensor(raw, &format!("{prefix}.weight"))?;
        if let Some(qc) = qcfg
            && let Some(scales) = raw.remove(&format!("{prefix}.scales"))
            && let Some(biases) = raw.remove(&format!("{prefix}.biases"))
        {
            Ok(Self::Quantized {
                weight,
                scales,
                biases,
                group_size: qc.group_size,
                bits: qc.bits,
            })
        } else {
            Ok(Self::Dense {
                weight_t: transpose_2d(&weight)?,
            })
        }
    }

    /// Lazily concatenates multiple projections sharing the same input along the output axis
    /// (e.g. `q_proj + k_proj + v_proj -> qkv_proj` or `gate_proj + up_proj -> gate_up_proj`).
    ///
    /// Does NOT issue a per-layer Metal `eval()` barrier: callers should collect all fused arrays
    /// via [`Self::collect_arrays`] and invoke [`crate::eval_batch`] once after loading all layers.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError`] on empty input, mixed dense/quantized parts, or Metal concat errors.
    pub fn concat_outputs_lazy(parts: &[&Self]) -> Result<Self, MlxError> {
        let Some(first) = parts.first() else {
            return Err(MlxError::Mlx("cannot fuse empty Linear list".into()));
        };
        match first {
            Self::Quantized {
                group_size, bits, ..
            } => {
                let mut ws = Vec::with_capacity(parts.len());
                let mut ss = Vec::with_capacity(parts.len());
                let mut bs = Vec::with_capacity(parts.len());
                for p in parts {
                    let Self::Quantized {
                        weight,
                        scales,
                        biases,
                        group_size: pg,
                        bits: pb,
                    } = p
                    else {
                        return Err(MlxError::Mlx(
                            "cannot fuse mixed quantized and dense Linear projections".into(),
                        ));
                    };
                    if *pg != *group_size || *pb != *bits {
                        return Err(MlxError::Mlx(
                            "cannot fuse quantized Linear projections with mismatched quant config"
                                .into(),
                        ));
                    }
                    ws.push(weight);
                    ss.push(scales);
                    bs.push(biases);
                }
                Ok(Self::Quantized {
                    weight: concatenate(&ws, 0).map_err(map_mlx_err)?,
                    scales: concatenate(&ss, 0).map_err(map_mlx_err)?,
                    biases: concatenate(&bs, 0).map_err(map_mlx_err)?,
                    group_size: *group_size,
                    bits: *bits,
                })
            }
            Self::Dense { .. } => {
                let mut wts = Vec::with_capacity(parts.len());
                for p in parts {
                    let Self::Dense { weight_t } = p else {
                        return Err(MlxError::Mlx(
                            "cannot fuse mixed dense and quantized Linear projections".into(),
                        ));
                    };
                    wts.push(weight_t);
                }
                Ok(Self::Dense {
                    weight_t: concatenate(&wts, 1).map_err(map_mlx_err)?,
                })
            }
        }
    }

    /// Appends references to this projection's backing arrays for single-barrier
    /// [`crate::eval_batch`].
    pub fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        match self {
            Self::Dense { weight_t } => out.push(weight_t),
            Self::Quantized {
                weight,
                scales,
                biases,
                ..
            } => {
                out.push(weight);
                out.push(scales);
                out.push(biases);
            }
        }
    }

    /// Runs `x @ W^T` (dense `matmul` or fused `quantized_matmul`).
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if Metal execution fails.
    pub fn forward(&self, x: &Array) -> Result<Array, MlxError> {
        match self {
            Self::Dense { weight_t } => x.matmul(weight_t).map_err(map_mlx_err),
            Self::Quantized {
                weight,
                scales,
                biases,
                group_size,
                bits,
            } => quantized_matmul(
                x,
                weight,
                scales,
                Some(biases),
                QuantizedMatmulOptions {
                    transpose: true,
                    group_size: Some(*group_size),
                    bits: Some(*bits),
                    ..Default::default()
                },
            )
            .map_err(map_mlx_err),
        }
    }

    /// Applies static FP16 [`LoraOverlay`] deltas to an existing projection output `out`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if any `LoRA` matmul or residual add fails.
    pub fn apply_loras(
        mut out: Array,
        x: &Array,
        loras: &[LoraOverlay],
    ) -> Result<Array, MlxError> {
        for lora in loras {
            let low = x.matmul(&lora.a_t).map_err(map_mlx_err)?;
            let delta = low.matmul(&lora.b_t_scaled).map_err(map_mlx_err)?;
            out = out.add(&delta).map_err(map_mlx_err)?;
        }
        Ok(out)
    }

    /// Runs `x @ W^T + sum(LoRA(x)) + bias`.
    ///
    /// # Errors
    ///
    /// Returns [`MlxError::Mlx`] if Metal execution fails.
    pub fn forward_with_bias_and_loras(
        &self,
        x: &Array,
        bias: Option<&Array>,
        loras: &[LoraOverlay],
    ) -> Result<Array, MlxError> {
        let mut out = self.forward(x)?;
        if !loras.is_empty() {
            out = Self::apply_loras(out, x, loras)?;
        }
        if let Some(b) = bias {
            out.add(b).map_err(map_mlx_err)
        } else {
            Ok(out)
        }
    }
}
