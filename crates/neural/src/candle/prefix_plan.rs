//! Prefix-reuse planner (ownership: WS-N): the bookkeeping half of
//! [`CausalLm::ensure_prefix_cached_with_scales`](crate::CausalLm::ensure_prefix_cached_with_scales).
//!
//! The tensor half (truncate the KV arena to `keep` positions, run the forward pass over
//! `target[keep..]`, store `log_softmax` of the last row) is engine code (`prefix.rs`); WHICH
//! positions to keep is pure integer logic, identical for every backend, and pinned by the
//! oracle's `prefix_cache_ops` golden (14 replayed operations, see the tests below). The frozen MLX
//! engine keeps its inline copy of these rules (`mlx_backend.rs:745-784`; duplication ledger of
//! `design/FINAL.md` 7.2): both are pinned by the same golden and by seam law L1.
//!
//! The rules (contract B1):
//!
//! * an empty target is a no-op that leaves the cache untouched;
//! * the `LoRA` signature is `round(1000 * scale)` per adapter, positional; a different signature
//!   reuses nothing and flushes the KV (`common = 0`, `keep = 0`);
//! * same signature, cache ends exactly at the target and the next-token distribution exists:
//!   no-op;
//! * if the whole target is already cached (`common == target.len()`) then `keep = common - 1`: the
//!   last token is recomputed to refresh the distribution; if `0 < common < len` and K/V exist for
//!   all layers then `keep = common`; otherwise `keep = 0`.

/// What an engine currently holds in its persistent prefix cache.
#[derive(Clone, Copy, Debug)]
pub(super) struct PrefixState<'a> {
    /// Token ids whose KV is cached.
    pub cached_tokens: &'a [i32],
    /// `round(1000 * scale)` of the adapters the cache was built under.
    pub lora_sig: &'a [i32],
    /// `true` when K/V exist for ALL layers.
    pub has_all_layers: bool,
    /// `true` when the next-token log-probabilities are populated.
    pub has_log_probs: bool,
}

/// Decision for one `ensure_prefix_cached_with_scales(target, scales)` call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct PrefixPlan {
    /// Early return: empty target, or the cache already ends exactly at `target` under the same
    /// adapter signature.
    pub hit: bool,
    /// Length of the common prefix between the cached tokens and `target` (0 on a signature
    /// change).
    pub common: usize,
    /// Positions of K/V to keep (`None` on an early return). `Some(0)` means flush everything.
    pub keep: Option<usize>,
    /// Tokens the engine must run: `target[keep..]` (`0` on an early return).
    pub delta_len: usize,
    /// Signature to store after the call (`round(1000 * scale)` per adapter).
    pub sig: Vec<i32>,
}

/// Signature of a scale vector: `round(1000 * s)` (half away from zero), exactly as the MLX path
/// computes it.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub(super) fn lora_signature(lora_scales: &[f32]) -> Vec<i32> {
    lora_scales
        .iter()
        .map(|&s| (s * 1000.0).round() as i32)
        .collect()
}

/// A token id as the signed value the cache stores (ids beyond `i32::MAX` map to 0, like MLX).
pub(super) fn token_i32(id: u32) -> i32 {
    i32::try_from(id).unwrap_or(0)
}

/// Plans one prefix-cache update (see the module docs for the split of responsibilities).
#[must_use]
pub(super) fn plan_prefix(
    state: PrefixState<'_>,
    target: &[u32],
    lora_scales: &[f32],
) -> PrefixPlan {
    if target.is_empty() {
        return PrefixPlan {
            hit: true,
            common: 0,
            keep: None,
            delta_len: 0,
            sig: state.lora_sig.to_vec(),
        };
    }
    let sig = lora_signature(lora_scales);
    let same_sig = state.lora_sig == sig.as_slice();
    let common = if same_sig {
        state
            .cached_tokens
            .iter()
            .zip(target)
            .take_while(|&(&a, &b)| a == token_i32(b))
            .count()
    } else {
        0
    };
    if same_sig
        && common == target.len()
        && common == state.cached_tokens.len()
        && state.has_log_probs
    {
        return PrefixPlan {
            hit: true,
            common,
            keep: None,
            delta_len: 0,
            sig,
        };
    }
    let keep = if common == target.len() {
        // The whole target is cached but the cache is longer or its distribution is stale:
        // recompute the LAST token so that the stored next-token distribution is the one at the
        // end of `target`.
        common.saturating_sub(1)
    } else if common > 0 && state.has_all_layers {
        common
    } else {
        0
    };
    PrefixPlan {
        hit: false,
        common,
        keep: Some(keep),
        delta_len: target.len() - keep,
        sig,
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]
mod tests {
    use serde_json::Value;

    use super::*;

    fn st<'a>(tokens: &'a [i32], sig: &'a [i32]) -> PrefixState<'a> {
        PrefixState {
            cached_tokens: tokens,
            lora_sig: sig,
            has_all_layers: !tokens.is_empty(),
            has_log_probs: !tokens.is_empty(),
        }
    }

    #[test]
    fn plans_follow_the_mlx_rules() {
        let cached = [2, 10, 11, 12];
        // exact hit under the same signature
        let p = plan_prefix(st(&cached, &[]), &[2, 10, 11, 12], &[]);
        assert!(p.hit && p.keep.is_none() && p.delta_len == 0 && p.common == 4);
        // extension keeps everything cached
        let p = plan_prefix(st(&cached, &[]), &[2, 10, 11, 12, 13], &[]);
        assert_eq!(
            (p.hit, p.keep, p.delta_len, p.common),
            (false, Some(4), 1, 4)
        );
        // a strict prefix of the cache recomputes only its last token
        let p = plan_prefix(st(&cached, &[]), &[2, 10], &[]);
        assert_eq!((p.keep, p.delta_len, p.common), (Some(1), 1, 2));
        // divergence keeps the common prefix
        let p = plan_prefix(st(&cached, &[]), &[2, 10, 99], &[]);
        assert_eq!((p.keep, p.delta_len), (Some(2), 1));
        // a single-token target that is fully "common" flushes (keep = 1 - 1)
        let p = plan_prefix(st(&cached, &[]), &[2], &[]);
        assert_eq!((p.keep, p.delta_len), (Some(0), 1));
        // a signature change flushes; `[]` and `[0, 0]` are different signatures
        let p = plan_prefix(st(&cached, &[]), &[2, 10, 11, 12], &[0.0, 0.0]);
        assert_eq!(
            (p.hit, p.common, p.keep, p.sig.clone()),
            (false, 0, Some(0), vec![0, 0])
        );
        // 0.5004 and 0.5 round to the same signature
        let p = plan_prefix(st(&cached, &[500]), &[2, 10, 11, 12], &[0.5004]);
        assert!(p.hit);
        // a cache whose distribution is missing is not a hit
        let mut s = st(&cached, &[]);
        s.has_log_probs = false;
        let p = plan_prefix(s, &[2, 10, 11, 12], &[]);
        assert_eq!((p.hit, p.keep), (false, Some(3)));
        // missing layers (a partial cache) cannot be extended
        let mut s = st(&cached, &[]);
        s.has_all_layers = false;
        let p = plan_prefix(s, &[2, 10, 11, 12, 13], &[]);
        assert_eq!(p.keep, Some(0));
        // an empty target is a no-op that keeps the stored signature
        let p = plan_prefix(st(&cached, &[500]), &[], &[1.0]);
        assert!(p.hit && p.keep.is_none() && p.sig == vec![500]);
    }

    #[test]
    fn the_signature_rounds_half_away_from_zero() {
        assert_eq!(
            lora_signature(&[0.0005, -0.0005, 0.45, 1.0]),
            [1, -1, 450, 1000]
        );
        assert_eq!(lora_signature(&[]), Vec::<i32>::new());
    }

    /// Replays the oracle's 14 `prefix_cache_ops` against the planner (needs a golden directory:
    /// `CHIME_GOLDEN_DIR` or `CHIME_REAL_GOLDEN_DIR`).
    #[test]
    fn replays_the_golden_prefix_cache_ops() {
        let Some(root) = std::env::var_os("CHIME_GOLDEN_DIR")
            .or_else(|| std::env::var_os("CHIME_REAL_GOLDEN_DIR"))
        else {
            assert!(
                !crate::test_support::require_fixtures(),
                "CHIME_REQUIRE_FIXTURES is set but no golden directory is"
            );
            eprintln!("SKIP: CHIME_GOLDEN_DIR / CHIME_REAL_GOLDEN_DIR is not set");
            return;
        };
        let path = std::path::Path::new(&root).join("prefix_cache_ops.json");
        let doc: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
        let ints = |v: &Value| -> Vec<i64> {
            v.as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_i64().unwrap())
                .collect()
        };
        let (mut tokens, mut sig): (Vec<i32>, Vec<i32>) = (vec![], vec![]);
        let (mut layers, mut lps) = (false, false);
        let mut n = 0;
        for op in doc["ops"].as_array().unwrap() {
            let name = op["name"].as_str().unwrap();
            let target: Vec<u32> = ints(&op["target_ids"])
                .iter()
                .map(|&t| u32::try_from(t).unwrap())
                .collect();
            let scales: Vec<f32> = op["lora_scales"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_f64().unwrap() as f32)
                .collect();
            let plan = plan_prefix(
                PrefixState {
                    cached_tokens: &tokens,
                    lora_sig: &sig,
                    has_all_layers: layers,
                    has_log_probs: lps,
                },
                &target,
                &scales,
            );
            assert_eq!(plan.hit, op["hit"].as_bool().unwrap(), "{name}: hit");
            assert_eq!(
                plan.common as u64,
                op["common"].as_u64().unwrap(),
                "{name}: common"
            );
            assert_eq!(
                plan.keep.map(|k| k as u64),
                op["keep"].as_u64(),
                "{name}: keep"
            );
            assert_eq!(
                plan.delta_len as u64,
                op["delta_len"].as_u64().unwrap(),
                "{name}: delta_len"
            );
            if !plan.hit {
                tokens = target.iter().map(|&t| token_i32(t)).collect();
                sig = plan.sig.clone();
                (layers, lps) = (true, true);
            }
            assert_eq!(
                tokens.len() as u64,
                op["cached_len_after"].as_u64().unwrap(),
                "{name}: cached_len_after"
            );
            assert_eq!(
                sig.iter().map(|&s| i64::from(s)).collect::<Vec<_>>(),
                ints(&op["lora_sig_after"]),
                "{name}: lora_sig_after"
            );
            assert_eq!(
                tokens.iter().map(|&t| i64::from(t)).collect::<Vec<_>>(),
                ints(&op["cached_tokens_after"]),
                "{name}: cached_tokens_after"
            );
            n += 1;
        }
        assert_eq!(n, 14);
    }
}
