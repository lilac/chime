//! Low-rank adapters on top of frozen (quantized) projections (the analogue of
//! `chime_mlx::{LoraOverlay, Linear::apply_loras}` and of the multi-LoRA stacking in
//! `mlx_backend.rs`).
//!
//! An adapter adds `scale * (x A^T) B^T` to a projection output, with `A` `[rank, in]` and `B`
//! `[out, rank]`. Two forms exist:
//!
//! * [`LoraOverlay`] + [`apply_loras`]: static overlays (voice engines mount an adapter once with
//!   its scale; the scale is a per-call argument here, 1.0 when it was folded into `B`).
//! * [`LoraStack`]: the **rank-concatenated multi-adapter form** of the neural engine. `K` mounted
//!   adapters become two small matmuls (`[in, R]` and `[R, out]`, `R = sum of ranks`) instead of
//!   `2K`, and the per-adapter scales (different on every call: the routing policy) are folded into
//!   the second matrix **once per distinct scale vector** and cached, so a scale change costs one
//!   multiplication per projection the first time and nothing afterwards, and a step with all
//!   scales zero costs nothing at all.
//!
//! The adapter matrices are cast to the activation dtype at load time (F16 in the Chime models);
//! the key spellings `lora_A` / `lora_B`, with and without a trailing `.weight`, are accepted.

use std::sync::Mutex;

use crate::{
    device::{DType, Device, Error, Result, Tensor, cast},
    loader::RawTensors,
    quant::dense_matmul,
};

/// How many distinct scale vectors a [`LoraStack`] keeps scaled copies of.
const SCALED_CACHE: usize = 8;

/// A scale below this magnitude counts as "adapter off" (same threshold as the MLX engine).
pub const SCALE_EPSILON: f32 = 1e-4;

/// One adapter's matrices for one projection, pre-transposed for `x @ a_t @ b_t`.
#[derive(Debug, Clone)]
pub struct LoraOverlay {
    /// `A^T`, `[in_features, rank]`, activation dtype.
    pub a_t: Tensor,
    /// `B^T`, `[rank, out_features]`, activation dtype.
    pub b_t: Tensor,
}

impl LoraOverlay {
    /// Builds an overlay from the stored matrices `a` `[rank, in]` and `b` `[out, rank]`:
    /// transposes them (once, at load) and casts them to `dtype`.
    ///
    /// # Errors
    ///
    /// Fails when the ranks of `a` and `b` disagree or on a device error.
    pub fn from_raw(a: &Tensor, b: &Tensor, dtype: DType) -> Result<Self> {
        let ((rank, _), (_, rank_b)) = (a.dims2()?, b.dims2()?);
        if rank != rank_b {
            return Err(Error::Msg(format!(
                "lora: A {:?} and B {:?} disagree on the rank",
                a.shape(),
                b.shape()
            )));
        }
        // `cast`: an adapter of rank 0 has empty matrices.
        Ok(Self {
            a_t: cast(&a.t()?, dtype)?.contiguous()?,
            b_t: cast(&b.t()?, dtype)?.contiguous()?,
        })
    }

    /// Takes `{prefix}.lora_A[.weight]` and `{prefix}.lora_B[.weight]` out of `raw`: `None` when
    /// the projection has no adapter tensors, an error when only one of the two exists.
    ///
    /// # Errors
    ///
    /// Fails on a lone `A` or `B`, or as [`Self::from_raw`].
    pub fn take(raw: &mut RawTensors, prefix: &str, dtype: DType) -> Result<Option<Self>> {
        let mut pick = |m: &str| {
            raw.remove(&format!("{prefix}.{m}"))
                .or_else(|| raw.remove(&format!("{prefix}.{m}.weight")))
        };
        match (pick("lora_A"), pick("lora_B")) {
            (Some(a), Some(b)) => Ok(Some(Self::from_raw(&a, &b, dtype)?)),
            (None, None) => Ok(None),
            _ => Err(Error::Msg(format!(
                "lora: `{prefix}` has only one of lora_A / lora_B"
            ))),
        }
    }

    /// The rank `r` of the adapter.
    #[must_use]
    pub fn rank(&self) -> usize {
        self.a_t.dims().get(1).copied().unwrap_or(0)
    }

    /// The input width `in_features` of the projection the adapter applies to.
    #[must_use]
    pub fn in_features(&self) -> usize {
        self.a_t.dims().first().copied().unwrap_or(0)
    }

    /// The output width `out_features` of the projection the adapter applies to.
    #[must_use]
    pub fn out_features(&self) -> usize {
        self.b_t.dims().get(1).copied().unwrap_or(0)
    }
}

/// Adds the contribution of static overlays: `out + sum_i scales[i] * (x @ a_t_i) @ b_t_i`
/// (`chime_mlx::Linear::apply_loras`, with the scale as an argument). A scale of 1.0 skips the
/// scaling dispatch; an overlay whose scale is below [`SCALE_EPSILON`] is skipped.
///
/// # Errors
///
/// Fails when `overlays` and `scales` differ in length or on a shape, dtype or device mismatch.
pub fn apply_loras(
    out: &Tensor,
    x: &Tensor,
    overlays: &[LoraOverlay],
    scales: &[f32],
) -> Result<Tensor> {
    if overlays.len() != scales.len() {
        return Err(Error::Msg(format!(
            "lora: {} overlays but {} scales",
            overlays.len(),
            scales.len()
        )));
    }
    let mut acc = out.clone();
    for (overlay, &scale) in overlays.iter().zip(scales) {
        if scale.abs() <= SCALE_EPSILON {
            continue;
        }
        let low = dense_matmul(x, &overlay.a_t)?;
        let mut delta = dense_matmul(&low, &overlay.b_t)?;
        if (scale - 1.0).abs() > f32::EPSILON {
            delta = delta.affine(f64::from(scale), 0.0)?;
        }
        acc = acc.add(&cast(&delta, out.dtype())?)?;
    }
    Ok(acc)
}

/// The overlays of `K` adapters on one projection, rank-concatenated.
#[derive(Debug)]
pub struct LoraStack {
    /// `[(adapter index, rank)]` in column order of `a_cat_t`.
    slices: Vec<(usize, usize)>,
    a_cat_t: Tensor,
    b_cat_t: Tensor,
    /// `B_cat^T` with the scale folded in, by scale vector (bit patterns), most recent last.
    scaled: Mutex<Vec<(Vec<u32>, Tensor)>>,
}

impl LoraStack {
    /// Stacks overlays; each part is `(adapter index, overlay)`: the adapter index selects the
    /// entry of the scale slice later given to [`Self::apply`] (an adapter may lack this
    /// projection, so the indices need not be consecutive).
    ///
    /// # Errors
    ///
    /// Fails on an empty list, a rank of zero, or overlays with different input or output sizes.
    pub fn new(parts: &[(usize, &LoraOverlay)]) -> Result<Self> {
        let Some((_, first)) = parts.first() else {
            return Err(Error::Msg(
                "lora: cannot stack an empty list of adapters".into(),
            ));
        };
        let (n_in, n_out) = (first.in_features(), first.out_features());
        for (idx, overlay) in parts {
            if overlay.rank() == 0
                || overlay.in_features() != n_in
                || overlay.out_features() != n_out
                || overlay.a_t.dtype() != first.a_t.dtype()
            {
                return Err(Error::Msg(format!(
                    "lora: adapter {idx} does not fit the stack (rank {}, {} -> {}, {:?}; \
                     expected {n_in} -> {n_out}, {:?})",
                    overlay.rank(),
                    overlay.in_features(),
                    overlay.out_features(),
                    overlay.a_t.dtype(),
                    first.a_t.dtype()
                )));
            }
        }
        let (a, b): (Vec<&Tensor>, Vec<&Tensor>) =
            parts.iter().map(|(_, o)| (&o.a_t, &o.b_t)).unzip();
        let (a_cat_t, b_cat_t) = if parts.len() == 1 {
            (a[0].clone(), b[0].clone())
        } else {
            (Tensor::cat(&a, 1)?, Tensor::cat(&b, 0)?)
        };
        Ok(Self {
            slices: parts.iter().map(|&(i, o)| (i, o.rank())).collect(),
            a_cat_t,
            b_cat_t,
            scaled: Mutex::new(Vec::new()),
        })
    }

    /// Moves the stack to `device` (a fresh stack: the folded-scale cache starts empty).
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        Ok(Self {
            slices: self.slices.clone(),
            a_cat_t: self.a_cat_t.to_device(device)?,
            b_cat_t: self.b_cat_t.to_device(device)?,
            scaled: Mutex::new(Vec::new()),
        })
    }

    /// Total rank `R` of the stack.
    #[must_use]
    pub fn total_rank(&self) -> usize {
        self.slices.iter().map(|&(_, r)| r).sum()
    }

    /// `(adapter index, rank)` of every stacked adapter, in column order.
    #[must_use]
    pub fn slices(&self) -> &[(usize, usize)] {
        &self.slices
    }

    /// Whether any adapter of the stack has a scale above [`SCALE_EPSILON`] in `scales`
    /// (positional by adapter index, a missing entry counts as 0).
    #[must_use]
    pub fn is_active(&self, scales: &[f32]) -> bool {
        self.slices
            .iter()
            .any(|&(a, _)| scales.get(a).copied().unwrap_or(0.0).abs() > SCALE_EPSILON)
    }

    /// `out + ((x @ A_cat^T) @ (gate * B_cat^T))` where `gate` repeats each adapter's scale over
    /// its rank columns; returns `out` untouched (no dispatch) when no scale is active. `out` and
    /// `x` have the same leading dimensions; the result has the dtype of `out`.
    ///
    /// # Errors
    ///
    /// Fails on a shape, dtype or device mismatch.
    pub fn apply(&self, out: &Tensor, x: &Tensor, scales: &[f32]) -> Result<Tensor> {
        if !self.is_active(scales) {
            return Ok(out.clone());
        }
        let scaled_b = self.scaled_b(scales)?;
        let low = dense_matmul(x, &self.a_cat_t)?;
        let delta = dense_matmul(&low, &scaled_b)?;
        out.add(&cast(&delta, out.dtype())?)
    }

    /// `B_cat^T` with every adapter's scale folded into its rank rows, cached by scale vector.
    fn scaled_b(&self, scales: &[f32]) -> Result<Tensor> {
        let key: Vec<u32> = self
            .slices
            .iter()
            .map(|&(a, _)| scales.get(a).copied().unwrap_or(0.0).to_bits())
            .collect();
        let mut cache = self
            .scaled
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some((_, t)) = cache.iter().find(|(k, _)| *k == key) {
            return Ok(t.clone());
        }
        let gate: Vec<f32> = self
            .slices
            .iter()
            .flat_map(|&(a, r)| std::iter::repeat_n(scales.get(a).copied().unwrap_or(0.0), r))
            .collect();
        let gate = cast(
            &Tensor::from_vec(gate, (self.total_rank(), 1), self.b_cat_t.device())?,
            self.b_cat_t.dtype(),
        )?;
        let folded = self.b_cat_t.broadcast_mul(&gate)?;
        if cache.len() >= SCALED_CACHE {
            cache.remove(0);
        }
        cache.push((key, folded.clone()));
        Ok(folded)
    }
}

/// One adapter's overlays for the seven projections of one decoder layer.
#[derive(Debug, Clone, Default)]
pub struct LoraAdapterLayer {
    /// `self_attn.q_proj`.
    pub q: Option<LoraOverlay>,
    /// `self_attn.k_proj`.
    pub k: Option<LoraOverlay>,
    /// `self_attn.v_proj`.
    pub v: Option<LoraOverlay>,
    /// `self_attn.o_proj`.
    pub o: Option<LoraOverlay>,
    /// `mlp.gate_proj`.
    pub gate: Option<LoraOverlay>,
    /// `mlp.up_proj`.
    pub up: Option<LoraOverlay>,
    /// `mlp.down_proj`.
    pub down: Option<LoraOverlay>,
}

impl LoraAdapterLayer {
    /// Takes the overlays of layer `layer_prefix` (`model.layers.3`) out of an adapter file.
    ///
    /// # Errors
    ///
    /// As [`LoraOverlay::take`].
    pub fn load(raw: &mut RawTensors, layer_prefix: &str, dtype: DType) -> Result<Self> {
        let mut take =
            |proj: &str| LoraOverlay::take(raw, &format!("{layer_prefix}.{proj}"), dtype);
        Ok(Self {
            q: take("self_attn.q_proj")?,
            k: take("self_attn.k_proj")?,
            v: take("self_attn.v_proj")?,
            o: take("self_attn.o_proj")?,
            gate: take("mlp.gate_proj")?,
            up: take("mlp.up_proj")?,
            down: take("mlp.down_proj")?,
        })
    }

    /// Whether the adapter has no overlay in this layer.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.q.is_none()
            && self.k.is_none()
            && self.v.is_none()
            && self.o.is_none()
            && self.gate.is_none()
            && self.up.is_none()
            && self.down.is_none()
    }
}

/// The stacked multi-adapter overlays of one decoder layer (`MlxStackedLoraLayer`); what a
/// `Qwen3Block` applies.
#[derive(Debug, Default)]
pub struct BlockLoras {
    /// Stack on `q_proj`.
    pub q: Option<LoraStack>,
    /// Stack on `k_proj`.
    pub k: Option<LoraStack>,
    /// Stack on `v_proj`.
    pub v: Option<LoraStack>,
    /// Stack on `o_proj`.
    pub o: Option<LoraStack>,
    /// Stack on the gate half of the fused gate/up projection.
    pub gate: Option<LoraStack>,
    /// Stack on the up half of the fused gate/up projection.
    pub up: Option<LoraStack>,
    /// Stack on `down_proj`.
    pub down: Option<LoraStack>,
}

impl BlockLoras {
    /// Stacks the layer overlays of the mounted adapters; the position in `adapters` is the
    /// adapter index (mount order = the order of the scale slice).
    ///
    /// # Errors
    ///
    /// As [`LoraStack::new`].
    pub fn stack(adapters: &[&LoraAdapterLayer]) -> Result<Self> {
        let build =
            |pick: fn(&LoraAdapterLayer) -> Option<&LoraOverlay>| -> Result<Option<LoraStack>> {
                let parts: Vec<(usize, &LoraOverlay)> = adapters
                    .iter()
                    .enumerate()
                    .filter_map(|(i, a)| pick(a).filter(|o| o.rank() > 0).map(|o| (i, o)))
                    .collect();
                if parts.is_empty() {
                    Ok(None)
                } else {
                    LoraStack::new(&parts).map(Some)
                }
            };
        Ok(Self {
            q: build(|a| a.q.as_ref())?,
            k: build(|a| a.k.as_ref())?,
            v: build(|a| a.v.as_ref())?,
            o: build(|a| a.o.as_ref())?,
            gate: build(|a| a.gate.as_ref())?,
            up: build(|a| a.up.as_ref())?,
            down: build(|a| a.down.as_ref())?,
        })
    }

    /// Moves every stack to `device`.
    ///
    /// # Errors
    ///
    /// Fails when a tensor cannot be moved.
    pub fn to_device(&self, device: &Device) -> Result<Self> {
        let mv = |s: &Option<LoraStack>| s.as_ref().map(|s| s.to_device(device)).transpose();
        Ok(Self {
            q: mv(&self.q)?,
            k: mv(&self.k)?,
            v: mv(&self.v)?,
            o: mv(&self.o)?,
            gate: mv(&self.gate)?,
            up: mv(&self.up)?,
            down: mv(&self.down)?,
        })
    }

    /// Whether any projection of the layer has an active adapter under `scales`.
    #[must_use]
    pub fn is_active(&self, scales: &[f32]) -> bool {
        [
            &self.q, &self.k, &self.v, &self.o, &self.gate, &self.up, &self.down,
        ]
        .into_iter()
        .flatten()
        .any(|s| s.is_active(scales))
    }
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
    use crate::device::{
        Device,
        testing::{devices, diff, noise, tensor, to_f32},
    };

    const D_IN: usize = 64;
    const D_OUT: usize = 48;

    /// Adapter matrices `A [r, in]`, `B [out, r]` as stored in a `LoRA` file.
    fn adapter(rank: usize, seed: u64, device: &Device) -> (Tensor, Tensor) {
        (
            tensor(
                &noise(rank * D_IN, seed, 0.3),
                &[rank, D_IN],
                DType::F16,
                device,
            )
            .unwrap(),
            tensor(
                &noise(D_OUT * rank, seed + 1, 0.3),
                &[D_OUT, rank],
                DType::F16,
                device,
            )
            .unwrap(),
        )
    }

    /// `sum_i s_i * (x A_i^T) B_i^T` in f64 on the host.
    fn reference(
        x: &[f32],
        rows: usize,
        mats: &[(Vec<f32>, Vec<f32>, usize)],
        scales: &[f32],
    ) -> Vec<f32> {
        let mut out = vec![0f64; rows * D_OUT];
        for ((a, b, rank), &s) in mats.iter().zip(scales) {
            for r in 0..rows {
                for j in 0..*rank {
                    let low: f64 = (0..D_IN)
                        .map(|i| f64::from(x[r * D_IN + i]) * f64::from(a[j * D_IN + i]))
                        .sum();
                    for o in 0..D_OUT {
                        out[r * D_OUT + o] += f64::from(s) * low * f64::from(b[o * rank + j]);
                    }
                }
            }
        }
        out.into_iter().map(|v| v as f32).collect()
    }

    #[test]
    fn overlays_and_stacks_add_the_scaled_low_rank_updates() {
        for device in devices() {
            let ranks = [8usize, 16, 4];
            let raw_ab: Vec<(Tensor, Tensor)> = ranks
                .iter()
                .enumerate()
                .map(|(i, &r)| adapter(r, 10 * i as u64 + 1, &device))
                .collect();
            let overlays: Vec<LoraOverlay> = raw_ab
                .iter()
                .map(|(a, b)| LoraOverlay::from_raw(a, b, DType::F16).unwrap())
                .collect();
            assert_eq!(
                overlays.iter().map(LoraOverlay::rank).collect::<Vec<_>>(),
                ranks
            );
            assert_eq!(
                (overlays[0].in_features(), overlays[0].out_features()),
                (D_IN, D_OUT)
            );
            let mats: Vec<(Vec<f32>, Vec<f32>, usize)> = raw_ab
                .iter()
                .zip(ranks)
                .map(|((a, b), r)| (to_f32(a).unwrap(), to_f32(b).unwrap(), r))
                .collect();
            let rows = 5;
            let x = tensor(
                &noise(rows * D_IN, 99, 1.0),
                &[rows, D_IN],
                DType::F16,
                &device,
            )
            .unwrap();
            let base = tensor(
                &noise(rows * D_OUT, 98, 1.0),
                &[rows, D_OUT],
                DType::F16,
                &device,
            )
            .unwrap();
            let (xh, bh) = (to_f32(&x).unwrap(), to_f32(&base).unwrap());
            let refs = |scales: &[f32]| -> Vec<f32> {
                reference(&xh, rows, &mats, scales)
                    .iter()
                    .zip(&bh)
                    .map(|(d, b)| d + b)
                    .collect()
            };
            let stack_parts: Vec<(usize, &LoraOverlay)> = overlays.iter().enumerate().collect();
            let stack = LoraStack::new(&stack_parts).unwrap();
            assert_eq!(stack.total_rank(), 28);
            assert_eq!(stack.slices(), &[(0, 8), (1, 16), (2, 4)]);
            for scales in [[0.5f32, 0.0, 1.0], [0.45, 0.45, 0.0], [1.0, 1.0, 1.0]] {
                let want = refs(&scales);
                let stat = apply_loras(&base, &x, &overlays, &scales).unwrap();
                let (max, _) = diff(&to_f32(&stat).unwrap(), &want);
                assert!(max < 0.03, "apply_loras {scales:?}: {max}");
                let stacked = stack.apply(&base, &x, &scales).unwrap();
                assert_eq!((stacked.dims(), stacked.dtype()), (base.dims(), DType::F16));
                let (max, _) = diff(&to_f32(&stacked).unwrap(), &want);
                assert!(max < 0.03, "stack {scales:?}: {max}");
            }
            // three distinct scale vectors are cached, a repeat does not add an entry
            assert_eq!(stack.scaled.lock().unwrap().len(), 3);
            stack.apply(&base, &x, &[0.5, 0.0, 1.0]).unwrap();
            assert_eq!(stack.scaled.lock().unwrap().len(), 3);
            // inactive scales return the base untouched
            assert!(!stack.is_active(&[0.0, 0.00001, 0.0]) && stack.is_active(&[0.0, 0.5]));
            let same = stack.apply(&base, &x, &[0.0, 0.0, 0.0]).unwrap();
            assert_eq!(to_f32(&same).unwrap(), bh);
            assert_eq!(
                to_f32(&apply_loras(&base, &x, &overlays, &[0.0; 3]).unwrap()).unwrap(),
                bh
            );
            // leading dimensions are preserved
            let x3 = x.reshape((1, rows, D_IN)).unwrap();
            let b3 = base.reshape((1, rows, D_OUT)).unwrap();
            let y3 = stack.apply(&b3, &x3, &[1.0, 1.0, 1.0]).unwrap();
            assert_eq!(y3.dims(), &[1, rows, D_OUT]);
            assert!(apply_loras(&base, &x, &overlays, &[1.0]).is_err());
        }
    }

    /// An adapter of rank 0 and inputs of no row are legal: no cast or matmul kernel may be
    /// dispatched on the empty tensors (that panics on Metal and poisons the device).
    #[test]
    fn adapters_of_rank_zero_and_inputs_of_no_row_are_harmless() {
        for device in devices() {
            // a rank-0 overlay stored in F32 for F16 activations: its empty matrices are cast
            let a = tensor(&[], &[0, D_IN], DType::F32, &device).unwrap();
            let b = tensor(&[], &[D_OUT, 0], DType::F32, &device).unwrap();
            let none = LoraOverlay::from_raw(&a, &b, DType::F16).unwrap();
            assert_eq!(
                (none.rank(), none.in_features(), none.out_features()),
                (0, D_IN, D_OUT)
            );
            assert!(LoraStack::new(&[(0, &none)]).is_err());
            let layer = LoraAdapterLayer {
                q: Some(none),
                ..LoraAdapterLayer::default()
            };
            assert!(BlockLoras::stack(&[&layer]).unwrap().q.is_none());

            // inputs of no row, in the dtype of the adapter and in another one
            let (a, b) = adapter(4, 5, &device);
            let overlay = LoraOverlay::from_raw(&a, &b, DType::F16).unwrap();
            let stack = LoraStack::new(&[(0, &overlay)]).unwrap();
            for dtype in [DType::F16, DType::F32] {
                let x = tensor(&[], &[0, D_IN], dtype, &device).unwrap();
                let out = tensor(&[], &[0, D_OUT], dtype, &device).unwrap();
                let statics = apply_loras(&out, &x, std::slice::from_ref(&overlay), &[0.5]);
                for y in [statics.unwrap(), stack.apply(&out, &x, &[0.5]).unwrap()] {
                    assert_eq!((y.dims(), y.dtype()), (&[0, D_OUT][..], dtype));
                }
                let (x3, out3) = (
                    tensor(&[], &[2, 0, D_IN], dtype, &device).unwrap(),
                    tensor(&[], &[2, 0, D_OUT], dtype, &device).unwrap(),
                );
                assert_eq!(
                    stack.apply(&out3, &x3, &[0.5]).unwrap().dims(),
                    &[2, 0, D_OUT]
                );
            }
            // activations and output of different dtypes: the adapter delta is cast to the output's
            let x = tensor(&[], &[0, D_IN], DType::F16, &device).unwrap();
            let out = tensor(&[], &[0, D_OUT], DType::F32, &device).unwrap();
            let statics = apply_loras(&out, &x, std::slice::from_ref(&overlay), &[0.5]);
            for y in [statics.unwrap(), stack.apply(&out, &x, &[0.5]).unwrap()] {
                assert_eq!((y.dims(), y.dtype()), (&[0, D_OUT][..], DType::F32));
            }
            // the device still computes
            let x = tensor(&noise(D_IN, 6, 1.0), &[1, D_IN], DType::F16, &device).unwrap();
            let out = tensor(&noise(D_OUT, 7, 1.0), &[1, D_OUT], DType::F16, &device).unwrap();
            assert!(to_f32(&stack.apply(&out, &x, &[0.5]).unwrap()).is_ok());
        }
    }

    #[test]
    fn a_stack_may_skip_adapters_and_the_cache_is_bounded() {
        for device in devices() {
            // adapter 0 has no overlay on this projection: the stack holds adapters 1 and 3
            let (a1, b1) = adapter(8, 5, &device);
            let (a3, b3) = adapter(4, 6, &device);
            let o1 = LoraOverlay::from_raw(&a1, &b1, DType::F16).unwrap();
            let o3 = LoraOverlay::from_raw(&a3, &b3, DType::F16).unwrap();
            let stack = LoraStack::new(&[(1, &o1), (3, &o3)]).unwrap();
            assert!(
                !stack.is_active(&[1.0, 0.0, 1.0, 0.0]),
                "adapters 0 and 2 are not in this stack"
            );
            let x = tensor(&noise(2 * D_IN, 7, 1.0), &[2, D_IN], DType::F16, &device).unwrap();
            let base = tensor(&noise(2 * D_OUT, 8, 1.0), &[2, D_OUT], DType::F16, &device).unwrap();
            let scales = [9.0f32, 0.5, 9.0, 0.25];
            let got = to_f32(&stack.apply(&base, &x, &scales).unwrap()).unwrap();
            let mats = vec![
                (to_f32(&a1).unwrap(), to_f32(&b1).unwrap(), 8),
                (to_f32(&a3).unwrap(), to_f32(&b3).unwrap(), 4),
            ];
            let want: Vec<f32> = reference(&to_f32(&x).unwrap(), 2, &mats, &[0.5, 0.25])
                .iter()
                .zip(to_f32(&base).unwrap())
                .map(|(d, b)| d + b)
                .collect();
            let (max, _) = diff(&got, &want);
            assert!(max < 0.03, "{max}");
            for i in 0..12 {
                stack
                    .apply(&base, &x, &[0.0, 0.1 + 0.01 * i as f32, 0.0, 0.2])
                    .unwrap();
            }
            assert_eq!(stack.scaled.lock().unwrap().len(), SCALED_CACHE);
        }
    }

    #[test]
    fn adapter_files_are_parsed_in_both_key_spellings() {
        let dev = Device::Cpu;
        let mut raw = RawTensors::new();
        let (a, b) = adapter(8, 1, &dev);
        raw.insert("model.layers.0.self_attn.q_proj.lora_A".into(), a);
        raw.insert("model.layers.0.self_attn.q_proj.lora_B".into(), b);
        let (a, b) = adapter(8, 3, &dev);
        raw.insert("model.layers.0.mlp.down_proj.lora_A.weight".into(), a);
        raw.insert("model.layers.0.mlp.down_proj.lora_B.weight".into(), b);
        let layer = LoraAdapterLayer::load(&mut raw, "model.layers.0", DType::F16).unwrap();
        assert!(layer.q.is_some() && layer.down.is_some());
        assert!(
            layer.k.is_none()
                && layer.v.is_none()
                && layer.o.is_none()
                && layer.gate.is_none()
                && layer.up.is_none()
        );
        assert!(!layer.is_empty() && LoraAdapterLayer::default().is_empty());
        assert!(raw.is_empty(), "every adapter tensor is consumed");
        // a lone A is an error
        let (a, _) = adapter(8, 1, &dev);
        let mut raw = RawTensors::from([("p.lora_A".to_string(), a)]);
        assert!(LoraOverlay::take(&mut raw, "p", DType::F16).is_err());
        // mismatched ranks are an error
        let (a, _) = adapter(8, 1, &dev);
        let (_, b) = adapter(4, 1, &dev);
        assert!(LoraOverlay::from_raw(&a, &b, DType::F16).is_err());
    }

    #[test]
    fn block_loras_stack_per_projection() {
        let dev = Device::Cpu;
        let make = |seed: u64, with_k: bool| {
            let mut l = LoraAdapterLayer::default();
            let (a, b) = adapter(8, seed, &dev);
            l.q = Some(LoraOverlay::from_raw(&a, &b, DType::F16).unwrap());
            if with_k {
                let (a, b) = adapter(4, seed + 10, &dev);
                l.k = Some(LoraOverlay::from_raw(&a, &b, DType::F16).unwrap());
            }
            l
        };
        let (l0, l1) = (make(1, false), make(2, true));
        let stacked = BlockLoras::stack(&[&l0, &l1]).unwrap();
        assert_eq!(stacked.q.as_ref().unwrap().slices(), &[(0, 8), (1, 8)]);
        assert_eq!(stacked.k.as_ref().unwrap().slices(), &[(1, 4)]);
        assert!(stacked.v.is_none() && stacked.down.is_none());
        assert!(
            stacked.is_active(&[0.0, 0.5])
                && !stacked.is_active(&[0.0, 0.0])
                && !stacked.is_active(&[])
        );
        assert!(BlockLoras::stack(&[]).unwrap().q.is_none());
        assert!(LoraStack::new(&[]).is_err());
    }
}
