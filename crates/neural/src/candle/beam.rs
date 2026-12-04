//! Ragged beam stepping and candidate scoring for the candle LM (ownership: WS-N).
//!
//! # Design note (what one seam call costs, and why)
//!
//! The real engine spends most of a Route-A step on the CPU: graph building and traversal (~50%),
//! Metal encoding (~42%), and per-step KV concatenation (`concatenate_gpu` ~28% and
//! `copy_gpu_inplace` ~18% of `step_beams_gather_lps_inner`, PLAN 5c). This module is shaped
//! against that profile:
//!
//! * **One host plan, one forward, one synchronization.** A call plans the step on the host
//!   (positions, visibility, one small upload), encodes the embedding gather, every layer, the
//!   final norm and the head as candle dispatches that run asynchronously, and waits exactly once,
//!   for the host readback of the `[B, M]` scores. No tensor is read back between layers, no scalar
//!   is read from the device, ids are validated and uploaded from the host.
//! * **No KV concatenation, no copy of a parent, no `repeat_kv`.** Beams are [`BeamKvHandle`]s into
//!   one arena per prefix: the `B` new key/value rows are appended in place (one `kv_append_rows`
//!   per layer and tensor) and attention reads the arena through a per-row visibility mask
//!   ([`RaggedStep`]), so parents of different lengths need no padding and siblings share their
//!   parent's prefix and suffix. Grouped-query heads are expanded inside the attention kernel.
//!   Forking a beam is two reference-count bumps.
//! * **Bounded arena.** The positions that beams claim in the arena are handed back by the kit only
//!   when no handle of the arena is alive, and the beam search keeps handles alive across decodes
//!   (its replay cache), so `prefix.rs` moves the cache to a fresh arena once beams have grown the
//!   current one (`compact`). Without it a session on one prefix grew the attention window of every
//!   step to thousands of positions (the dense visibility mask and the attention both scale with
//!   the window) and the process to several GB; with it the window of a step stays at a few
//!   hundred.
//! * **Per-row rotary positions.** One `[B]` position vector is uploaded per step and shared by
//!   every layer, q and k.
//! * **The head only touches what it needs.** The self-normalizing head multiplies by the `M`
//!   candidate rows of the tied 8-bit embedding (`rows_dot`), never by the vocabulary; the exact
//!   head (models without `snlm_log_z`, candidate scoring, the prefix cache) projects once and runs
//!   one fused `log_softmax`.
//! * **Candidate scoring is one tree pass**, not a padded `[B_cand, L_max]` rectangle: every
//!   candidate token is one row of a [`RaggedStep`] whose rows extend the previous token of the
//!   same candidate, over the shared prompt (`RowParent::Row`); nothing is padded or recomputed.
//! * **Scratch.** The per-call host vectors (positions, ids, gather indices) are sized once per
//!   call; device scratch is recycled by the fork's allocator, which keeps same-size buffers across
//!   calls instead of freeing the pool at every synchronization.
//!
//! Command buffers: candle commits a Metal command buffer every `CANDLE_METAL_COMPUTE_PER_BUFFER`
//! dispatches (50 by default, read once at device creation, no API); a 12-layer step is about 212
//! dispatches, so about 5 buffers that the GPU starts executing while the CPU still encodes the
//! next ones. PERF notes of this task measure that default against larger budgets.
//!
//! Contract notes (`design/FINAL.md` 3.4):
//!
//! * **B2** `parents.len() != step_tokens.len()`, no parents or no allowed id return `(vec![],
//!   vec![])`; ids are clamped to the vocabulary; `lps` is beam-major `[B * M]`; the children have
//!   `seq_len = parent.seq_len + 1`; parents are never mutated; with `snlm_log_z = Some(C)` the
//!   value is `h . E[allowed]^T - C` (matmul in the model dtype, widened to F32), otherwise the
//!   exact `logit - logsumexp(logits)`.
//! * **B3** candidate scoring is always exact; empty candidates score 0; each candidate starts from
//!   the cached distribution at its first token; the closure term is `closure_weight *
//!   clamp(logsumexp(closure log-probs at the last token), -9.5, 0)`.
//! * **B4** pointer identity is not used: a step of `B` identical parents is the general path.

use chime_candle::{
    attn::{Mask, sdpa},
    block::StepCtx,
    device::{DType, Tensor},
    kv::{BeamKvHandle, KvArena, RaggedStep},
    norm::rms_norm,
};

use super::{
    lm::{CandleHidden, CandleLm},
    loader::{err, fail},
    prefix::{CandleBeamKv, CandlePrefixCache},
};
use crate::{AttentionMask, NeuralError, PrefixCache};

/// Smallest log-sum-exp denominator of the closure term (`mlx_backend.rs:836`).
const CLOSURE_EPS: f32 = 1e-12;

/// The closure term `clamp(logsumexp(p), -9.5, 0)` of one candidate (`None` when no log-prob is
/// finite, which leaves the score untouched like MLX).
fn closure_term(p: &[f32]) -> Option<f32> {
    if p.is_empty() {
        return None;
    }
    let max_lp = p.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max_lp.is_finite() {
        return None;
    }
    let sum_exp: f32 = p.iter().map(|&x| (x - max_lp).exp()).sum();
    Some((max_lp + sum_exp.max(CLOSURE_EPS).ln()).clamp(-9.5, 0.0))
}

impl CandleLm {
    /// Advances `B` beams by one token each (contract B2). `keep_children` selects
    /// `step_beams_gather_lps` (child handles) or its `_no_kv` variant (none, nothing claimed in
    /// the arena).
    pub(super) fn step_beams(
        &self,
        parents: &[&CandleBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
        keep_children: bool,
    ) -> Result<(Vec<f32>, Vec<CandleBeamKv>), NeuralError> {
        let rows = parents.len();
        if rows == 0 || rows != step_tokens.len() || allowed_next_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        // The root of a cache that holds no token has no arena: give the step one of its own.
        let scratch = if parents.iter().any(|p| p.handle().is_none()) {
            Some(self.empty_root(rows)?)
        } else {
            None
        };
        let mut handles: Vec<&BeamKvHandle> = Vec::with_capacity(rows);
        for p in parents {
            match (p.handle(), scratch.as_ref()) {
                (Some(h), _) => handles.push(h),
                (None, Some(root)) => handles.push(root),
                (None, None) => return Err(fail("beam step: parent without a KV handle")),
            }
        }
        if scratch.is_some() && parents.iter().any(|p| p.handle().is_some()) {
            return Err(fail(
                "beam step: cannot mix the empty root of an unfilled cache with filled parents",
            ));
        }
        let step = RaggedStep::beams(&handles).map_err(err)?;
        let positions = self.rope.positions(step.positions()).map_err(err)?;
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &positions,
            lora_scales,
        };
        let hidden = self.embed.lookup_batch(step_tokens, rows, 1).map_err(err)?;
        let hidden = self.layers_with(hidden, &ctx, |l| step.layer(l, self.attn_scale))?;
        let normed = rms_norm(&hidden, &self.final_norm, self.cfg.rms_norm_eps)
            .and_then(|h| h.reshape((rows, self.cfg.hidden_size)))
            .map_err(err)?;
        let lps = self.gather_lps(&normed, allowed_next_ids)?;
        let children = step
            .finish(keep_children)
            .map_err(err)?
            .into_iter()
            .map(CandleBeamKv::from_handle)
            .collect();
        Ok((lps, children))
    }

    /// A zero-length root handle in a scratch arena big enough for `rows` new positions.
    fn empty_root(&self, rows: usize) -> Result<BeamKvHandle, NeuralError> {
        let arena = KvArena::new(self.kv_shape(), rows + 64, &self.device).map_err(err)?;
        Ok(arena.to_beam_kv())
    }

    /// The scores of the `allowed` ids for every row of `normed` (`[rows, hidden]`), row-major
    /// `[rows * M]` on the host: `h . E[allowed]^T - snlm_log_z` for a self-normalizing model, the
    /// exact `log_softmax` gathered at `allowed` otherwise.
    fn gather_lps(&self, normed: &Tensor, allowed: &[u32]) -> Result<Vec<f32>, NeuralError> {
        if let Some(log_z) = self.cfg.snlm_log_z {
            // Only the `M` candidate rows of the tied table are read and multiplied; the product
            // is rounded to the model dtype (like MLX's f16 matmul) and widened before `- C`.
            let mut scores = self
                .embed
                .rows_dot(normed, allowed)
                .and_then(|dots| dots.to_dtype(DType::F32))
                .and_then(|dots| dots.flatten_all())
                .and_then(|dots| dots.to_vec1::<f32>())
                .map_err(err)?;
            for s in &mut scores {
                *s -= log_z;
            }
            return Ok(scores);
        }
        let last = u32::try_from(self.cfg.vocab_size.saturating_sub(1)).unwrap_or(u32::MAX);
        let clamped: Vec<u32> = allowed.iter().map(|&i| i.min(last)).collect();
        let ids = Tensor::from_vec(clamped, allowed.len(), &self.device).map_err(err)?;
        self.exact_log_probs(normed)?
            .index_select(&ids, 1)
            .and_then(|lp| lp.flatten_all())
            .and_then(|lp| lp.to_vec1::<f32>())
            .map_err(err)
    }

    /// Batched exact joint log-likelihoods of `cands` after the cached prefix plus the optional
    /// right-boundary closure term (contract B3).
    pub(super) fn score_candidates(
        &self,
        cache: &CandlePrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        let cached = cache.next_token_log_probs();
        if cands.is_empty() || cached.is_empty() {
            return Ok(vec![0.0; cands.len()]);
        }
        let use_closure = !closure_token_ids.is_empty() && closure_weight > 0.0;
        let vocab_max = u32::try_from(self.cfg.vocab_size.saturating_sub(1)).unwrap_or(u32::MAX);
        let last_cached = cached.len() - 1;

        // Every candidate starts from the cached distribution at its first token; the candidates
        // that need the model contribute `steps` rows (each row is one input token).
        let mut results = vec![0.0_f32; cands.len()];
        let mut active: Vec<(usize, usize)> = Vec::with_capacity(cands.len());
        for (idx, cand) in cands.iter().enumerate() {
            let Some(&first) = cand.first() else {
                continue;
            };
            results[idx] = cached[(first as usize).min(last_cached)];
            let steps = if use_closure {
                cand.len()
            } else {
                cand.len() - 1
            };
            if steps > 0 {
                active.push((idx, steps));
            }
        }
        if active.is_empty() {
            return Ok(results);
        }

        // Rows are candidate-major: the input token of every row, and the ids whose log-probs we
        // want after it (the next token of the candidate, then the closure ids).
        let width = 1 + if use_closure {
            closure_token_ids.len()
        } else {
            0
        };
        let total_rows: usize = active.iter().map(|&(_, steps)| steps).sum();
        let mut tokens = Vec::with_capacity(total_rows);
        let mut targets: Vec<u32> = Vec::with_capacity(total_rows * width);
        let mut steps_per_cand = Vec::with_capacity(active.len());
        for &(idx, steps) in &active {
            let cand = &cands[idx];
            for s in 0..steps {
                tokens.push(cand[s].min(vocab_max));
                targets.push(cand.get(s + 1).map_or(0, |&t| t.min(vocab_max)));
                if use_closure {
                    targets.extend(closure_token_ids.iter().map(|&t| t.min(vocab_max)));
                }
            }
            steps_per_cand.push(steps);
        }

        let root = cache.to_beam_kv();
        let root = root
            .handle()
            .ok_or_else(|| fail("candidate scoring needs a filled prefix cache"))?;
        let step = RaggedStep::candidates(root, &steps_per_cand).map_err(err)?;
        let positions = self.rope.positions(step.positions()).map_err(err)?;
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &positions,
            lora_scales,
        };
        let hidden = self
            .embed
            .lookup_batch(&tokens, total_rows, 1)
            .map_err(err)?;
        let hidden = self.layers_with(hidden, &ctx, |l| step.layer(l, self.attn_scale))?;
        let normed = rms_norm(&hidden, &self.final_norm, self.cfg.rms_norm_eps)
            .and_then(|h| h.reshape((total_rows, self.cfg.hidden_size)))
            .map_err(err)?;
        let index = Tensor::from_vec(targets, (total_rows, width), &self.device).map_err(err)?;
        let gathered = self
            .exact_log_probs(&normed)?
            .gather(&index, 1)
            .and_then(|g| g.flatten_all())
            .and_then(|g| g.to_vec1::<f32>())
            .map_err(err)?;
        // The step claimed nothing (its children were never kept): the positions are free again.
        step.finish(false).map_err(err)?;

        let mut row = 0usize;
        for &(idx, steps) in &active {
            let len = cands[idx].len();
            for s in 0..len.saturating_sub(1) {
                results[idx] += gathered[(row + s) * width];
            }
            if use_closure {
                let base = (row + len - 1) * width + 1;
                if let Some(term) = gathered
                    .get(base..base + closure_token_ids.len())
                    .and_then(closure_term)
                {
                    results[idx] += closure_weight * term;
                }
            }
            row += steps;
        }
        Ok(results)
    }

    /// Final-normed hidden states `[1, L, hidden]` of a causal or bidirectional forward over
    /// `tokens` (no cache, no adapters: the MLX engine passes none here either).
    pub(super) fn hidden_sequence(
        &self,
        tokens: &[u32],
        mask: AttentionMask,
    ) -> Result<CandleHidden, NeuralError> {
        if tokens.is_empty() {
            return Err(fail("forward_hidden_sequence requires non-empty tokens"));
        }
        let len = tokens.len();
        let positions = self.rope.offset(0, 1).map_err(err)?;
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &positions,
            lora_scales: &[],
        };
        let mask = match mask {
            AttentionMask::Causal if len > 1 => Mask::Causal,
            AttentionMask::Causal | AttentionMask::Bidirectional => Mask::None,
        };
        let hidden = self.embed.lookup_batch(tokens, 1, len).map_err(err)?;
        let hidden = self.layers(hidden, &ctx, |_, q, k, v| {
            sdpa(q, k, v, self.attn_scale, mask)
        })?;
        let normed = rms_norm(&hidden, &self.final_norm, self.cfg.rms_norm_eps).map_err(err)?;
        Ok(CandleHidden::new(normed))
    }

    /// The tensors of the layers, run in order: the one place that loops over the blocks, shared by
    /// the prefill, the beam step, the candidate pass and the plain sequence forward (static
    /// dispatch: `attend` is a generic closure, never a trait object).
    pub(super) fn layers<A>(
        &self,
        mut hidden: Tensor,
        ctx: &StepCtx<'_>,
        attend: A,
    ) -> Result<Tensor, NeuralError>
    where
        A: Fn(usize, &Tensor, &Tensor, &Tensor) -> chime_candle::device::Result<Tensor>,
    {
        for (layer, block) in self.blocks.iter().enumerate() {
            hidden = block
                .forward(&hidden, ctx, |q, k, v| attend(layer, q, k, v))
                .map_err(err)?;
        }
        Ok(hidden)
    }

    /// [`Self::layers`] with the layer handle of a KV owner (`step.layer(l, scale)`) instead of a
    /// closure: the handle can fuse the q / k norm, the rotation, the cache write and the attention.
    pub(super) fn layers_with<A, L>(
        &self,
        mut hidden: Tensor,
        ctx: &StepCtx<'_>,
        layer_attend: A,
    ) -> Result<Tensor, NeuralError>
    where
        A: Fn(usize) -> L,
        L: chime_candle::attn::LayerAttend,
    {
        for (layer, block) in self.blocks.iter().enumerate() {
            hidden = block
                .forward_layer(&hidden, ctx, layer_attend(layer))
                .map_err(err)?;
        }
        Ok(hidden)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_closure_term_is_a_clamped_logsumexp() {
        // two equally likely closures: log(2 * e^-1) = -0.3069
        let t = closure_term(&[-1.0, -1.0]).unwrap_or(f32::NAN);
        assert!((t - (-1.0 + 2.0_f32.ln())).abs() < 1e-6, "{t}");
        // never above zero, never below -9.5
        assert!((closure_term(&[3.0, 3.0]).unwrap_or(f32::NAN) - 0.0).abs() < f32::EPSILON);
        assert!((closure_term(&[-20.0]).unwrap_or(f32::NAN) + 9.5).abs() < f32::EPSILON);
        // no finite log-prob, or none at all: the score is left alone
        assert!(closure_term(&[f32::NEG_INFINITY]).is_none());
        assert!(closure_term(&[]).is_none());
    }
}
