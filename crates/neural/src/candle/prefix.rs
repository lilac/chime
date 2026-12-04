//! Candle prefix cache and per-beam KV handle (ownership: WS-N).
//!
//! [`CandlePrefixCache`] is the persistent prefix of the sentence being typed: the cached token
//! ids, the adapter signature they were computed under, the K/V of every layer in one
//! [`KvArena`] and the exact next-token log-probabilities (`MlxPrefixCache`). Its update rule
//! (contract B1) is decided by the pure planner of `prefix_plan.rs`; this file runs the tensor
//! half: truncate the arena to the kept positions, run only the new tokens through the layers
//! (the arena appends in place, no concatenation, no copy of the old positions), and read back the
//! `log_softmax` of the last row.
//!
//! [`CandleBeamKv`] is the beam handle of the seam: an immutable [`BeamKvHandle`] (two reference
//! count bumps to clone, never a device copy) or the zero-length root of a cache that was never
//! filled. Handles are values: stepping a beam never mutates its parents, children stay valid after
//! their parents are dropped, and a root keeps seeing the prefix it was made from even when the
//! cache is later rewound and overwritten (the arena moves to a copy-on-write storage then).

use chime_candle::{
    block::StepCtx,
    device::{D, DType, Tensor},
    kv::{BeamKvHandle, KvArena},
    norm::rms_norm,
};

use super::{
    lm::CandleLm,
    loader::{err, fail},
    prefix_plan::{PrefixState, plan_prefix, token_i32},
};
use crate::{NeuralError, PrefixCache};

/// Positions an arena gets beyond the prefix it was created for: room for the rows the beams of a
/// sentence claim (`prompt + 192` is the kit's recommendation for the Pinyin engine). A longer
/// search grows the arena by doubling (one copy of what was claimed so far).
const ARENA_HEADROOM: usize = 192;

/// An arena that has grown past this many positions beyond its prefix is replaced by a fresh one
/// at the next prefix update (see [`CandleLm::compact`]): the room the beams claimed is never
/// handed back while any handle is alive, and the replay cache of the beam search keeps handles
/// alive across decodes.
const COMPACT_SLACK: usize = ARENA_HEADROOM;

/// Persistent prefix state: the K/V of the cached tokens and the next-token log-probabilities.
#[derive(Debug, Default, Clone)]
pub struct CandlePrefixCache {
    /// Token ids whose K/V are cached (`i32` like the MLX cache, so the planner is shared).
    pub(super) tokens: Vec<i32>,
    /// `round(1000 * scale)` of the adapters the K/V were computed under.
    pub(super) sig: Vec<i32>,
    /// K/V of every layer for `tokens` (`None` until the first successful prefill).
    pub(super) arena: Option<KvArena>,
    /// `log P(token | tokens)` over the whole vocabulary (empty until the first prefill).
    pub(super) lps: Vec<f32>,
}

impl CandlePrefixCache {
    /// Forgets everything (a failed update must never leave a half-written cache behind).
    pub(super) fn clear(&mut self) {
        self.tokens.clear();
        self.sig.clear();
        self.arena = None;
        self.lps.clear();
    }

    /// Number of cached tokens.
    #[must_use]
    pub fn len(&self) -> usize {
        self.tokens.len()
    }

    /// Whether nothing is cached.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

impl PrefixCache for CandlePrefixCache {
    type BeamKv = CandleBeamKv;

    fn next_token_log_probs(&self) -> &[f32] {
        &self.lps
    }

    fn to_beam_kv(&self) -> CandleBeamKv {
        CandleBeamKv {
            handle: self.arena.as_ref().map(KvArena::to_beam_kv),
        }
    }
}

/// Per-beam KV handle of the candle engine: cheap to clone (`BeamKv` cost contract B7).
#[derive(Debug, Clone)]
pub struct CandleBeamKv {
    /// `None` for the root of a cache that holds no token.
    handle: Option<BeamKvHandle>,
}

impl CandleBeamKv {
    /// A handle for a freshly created child.
    pub(super) const fn from_handle(handle: BeamKvHandle) -> Self {
        Self {
            handle: Some(handle),
        }
    }

    /// The device-side handle (`None` for an empty root).
    pub(super) const fn handle(&self) -> Option<&BeamKvHandle> {
        self.handle.as_ref()
    }

    /// Number of tokens of context the handle represents (`MlxBeamKv::seq_len`).
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.handle.as_ref().map_or(0, BeamKvHandle::seq_len)
    }
}

impl CandleLm {
    /// `MlxTransformer::ensure_prefix_cached_with_scales` (contract B1): reuses the cached prefix
    /// when the leading tokens and the rounded adapter signature match, runs only the new tokens,
    /// and stores the exact full-vocabulary `log_softmax` of the last position.
    ///
    /// On an error the cache is emptied, never left half-written.
    pub(super) fn ensure_prefix(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut CandlePrefixCache,
    ) -> Result<(), NeuralError> {
        let shape = self.kv_shape();
        if cache
            .arena
            .as_ref()
            .is_some_and(|a| a.shape() != shape || !a.device().same_device(&self.device))
        {
            // A cache of another model (shape, device): nothing in it can be reused.
            cache.clear();
        }
        let cached_layers = cache.arena.as_ref().is_some_and(|a| {
            a.offset() == cache.tokens.len() && !cache.tokens.is_empty() && !a.is_empty()
        });
        if !prefix_ids.is_empty() {
            self.compact(cache)?;
        }
        let plan = plan_prefix(
            PrefixState {
                cached_tokens: &cache.tokens,
                lora_sig: &cache.sig,
                has_all_layers: cached_layers,
                has_log_probs: !cache.lps.is_empty(),
            },
            prefix_ids,
            lora_scales,
        );
        let Some(keep) = plan.keep else {
            return Ok(());
        };
        match self.prefill(prefix_ids, keep, lora_scales, cache) {
            Ok(lps) => {
                cache.tokens.truncate(keep);
                cache
                    .tokens
                    .extend(prefix_ids[keep..].iter().map(|&t| token_i32(t)));
                cache.sig = plan.sig;
                cache.lps = lps;
                Ok(())
            }
            Err(e) => {
                cache.clear();
                Err(e)
            }
        }
    }

    /// Moves the cache to a fresh arena holding only its prefix when beams grew the current one.
    ///
    /// Beams append their K/V rows to the arena of the prefix and the kit never returns those
    /// positions while any handle of the arena is alive; the replay cache of the beam search holds
    /// handles from one decode to the next, so a long session on one prefix (the common case: the
    /// same left context for many keystrokes or queries) would grow the arena without bound, and
    /// every step attends over the whole claimed tail with a dense mask. A `1258`-query run then
    /// reached tails of 27,000 positions and 5.9 GB of device memory.
    ///
    /// The old arena stays alive for the handles that still point at it and is freed with the last
    /// of them; a step that mixes such a handle with a handle of the new arena imports the former
    /// (the kit copies the foreign context once), which is correct and happens at most once per
    /// replayed hypothesis.
    fn compact(&self, cache: &mut CandlePrefixCache) -> Result<(), NeuralError> {
        let Some(old) = cache.arena.as_ref() else {
            return Ok(());
        };
        let used = old.offset();
        if old.capacity() <= used + COMPACT_SLACK {
            return Ok(());
        }
        let mut fresh =
            KvArena::new(self.kv_shape(), used + ARENA_HEADROOM, &self.device).map_err(err)?;
        if used > 0 {
            let step = fresh.begin(used).map_err(err)?;
            for layer in 0..self.blocks.len() {
                let (k, v) = old.views(layer).map_err(err)?;
                step.append_rows(layer, &k, &v).map_err(err)?;
            }
            fresh.commit(step).map_err(err)?;
        }
        cache.arena = Some(fresh);
        Ok(())
    }

    /// Rewinds the arena of `cache` to `keep` positions (creating it when absent), runs
    /// `prefix_ids[keep..]` through the layers appending to it, and returns the log-probabilities
    /// after the last token.
    fn prefill(
        &self,
        prefix_ids: &[u32],
        keep: usize,
        lora_scales: &[f32],
        cache: &mut CandlePrefixCache,
    ) -> Result<Vec<f32>, NeuralError> {
        let delta = prefix_ids
            .get(keep..)
            .filter(|d| !d.is_empty())
            .ok_or_else(|| fail("prefix update with nothing to run"))?;
        let arena = match &mut cache.arena {
            Some(a) => a,
            slot @ None => slot.insert(
                KvArena::new(
                    self.kv_shape(),
                    prefix_ids.len() + ARENA_HEADROOM,
                    &self.device,
                )
                .map_err(err)?,
            ),
        };
        arena.truncate(keep).map_err(err)?;
        if arena.offset() != keep {
            return Err(fail(format!(
                "prefix cache holds {} positions, expected {keep}",
                arena.offset()
            )));
        }
        let step = arena.begin(delta.len()).map_err(err)?;
        let positions = self.rope.offset(keep, 1).map_err(err)?;
        let hidden = self
            .embed
            .lookup_batch(delta, 1, delta.len())
            .map_err(err)?;
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &positions,
            lora_scales,
        };
        let hidden = self.layers(hidden, &ctx, |l, q, k, v| {
            step.attend(l, q, k, v, self.attn_scale)
        })?;
        arena.commit(step).map_err(err)?;
        // Only the last row is projected through the head (the distribution after the prefix).
        let last = hidden
            .narrow(1, delta.len() - 1, 1)
            .and_then(|h| h.reshape((1, self.cfg.hidden_size)))
            .map_err(err)?;
        let normed = rms_norm(&last, &self.final_norm, self.cfg.rms_norm_eps).map_err(err)?;
        let lps = self.exact_log_probs(&normed)?;
        lps.flatten_all()
            .and_then(|t| t.to_vec1::<f32>())
            .map_err(err)
    }

    /// Exact log-probabilities `log_softmax(head(normed))` in F32, `[rows, vocab]` (the head of
    /// the prefix cache, of candidate scoring and of the non-SNLM beam step).
    pub(super) fn exact_log_probs(&self, normed: &Tensor) -> Result<Tensor, NeuralError> {
        match &self.head {
            // Tied head: the kit's `log_probs` (logits rounded to the activation dtype first, then
            // an F32 softmax: MLX's `lm_head.forward(..).as_dtype(f32)` + `log_softmax`).
            None => self.embed.log_probs(normed).map_err(err),
            Some(head) => head
                .forward(normed)
                .and_then(|logits| logits.to_dtype(DType::F32))
                .and_then(|logits| {
                    let lse = logits.log_sum_exp(D::Minus1)?.unsqueeze(D::Minus1)?;
                    logits.broadcast_sub(&lse)
                })
                .map_err(err),
        }
    }
}
