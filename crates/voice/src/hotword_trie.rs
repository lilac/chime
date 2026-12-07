//! Decoding-time token-ID prefix trie for bounded hotword logit biasing (`clade:RFC-64` M3.2).
//!
//! Replaces the 6-term Pass-1 system prompt hotword cap with an acoustic-decoder prefix trie that
//! holds all ~450 personal memory and live screen terms simultaneously without touching the prompt
//! (eliminating prompt-echo hallucinations and language drift).
//!
//! Safety invariants:
//! - Enabled ONLY during final (`is_final == true`) decoding, never on streaming previews.
//! - Every bias is strictly capped by `max_bias` (default `2.0` nats).
//! - Root-level first tokens receive only a gentle nudge (`first_token_scale * max_bias`, default
//!   `0.30 * max_bias = 0.60` nats) so non-spoken distractors are never hallucinated out of thin
//!   air; stronger continuation bias applies only after the acoustic decoder has already emitted
//!   the matching prefix token(s).
//! - Single-token short ASCII tokens (`<= 2` chars) are excluded to avoid spurious insertions.

use std::collections::HashMap;

use crate::tokenizer::Qwen3Tokenizer;

/// Configuration for decoding-time hotword prefix trie logit biasing.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HotwordTrieConfig {
    /// Master switch (can be overridden via `CHIME_HOTWORD_TRIE_BIAS=0|1`).
    pub enabled: bool,
    /// Upper bound on additive logit bias (nats) for any trie continuation token.
    pub max_bias: f32,
    /// Scale factor (`0.0..=1.0`) applied to depth-0 (entry) tokens so distractors cannot fire
    /// without acoustic support.
    pub first_token_scale: f32,
    /// Maximum number of hotword entries compiled into the trie.
    pub max_terms: usize,
}

impl Default for HotwordTrieConfig {
    fn default() -> Self {
        let enabled = std::env::var("CHIME_HOTWORD_TRIE_BIAS")
            .ok()
            .is_none_or(|v| !matches!(v.trim(), "0" | "false" | "off" | "no"));
        Self {
            enabled,
            max_bias: 2.0,
            first_token_scale: 0.30,
            max_terms: 512,
        }
    }
}

#[derive(Debug, Default, Clone)]
struct TrieNode {
    children: HashMap<i32, usize>,
    depth: usize,
}

/// Compact token-ID prefix trie compiled from personal memory and screen context terms.
#[derive(Debug, Default, Clone)]
pub struct HotwordBiasTrie {
    nodes: Vec<TrieNode>,
    cfg: HotwordTrieConfig,
    term_count: usize,
}

impl HotwordBiasTrie {
    /// Builds a prefix trie from raw hotword strings using `tokenizer`.
    #[must_use]
    pub fn build(terms: &[String], tokenizer: &Qwen3Tokenizer, cfg: HotwordTrieConfig) -> Self {
        let mut trie = Self {
            nodes: vec![TrieNode::default()],
            cfg,
            term_count: 0,
        };
        if !cfg.enabled || terms.is_empty() || cfg.max_bias <= 0.0 {
            return trie;
        }
        for raw in terms.iter().take(cfg.max_terms) {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            // Skip tiny pure-ASCII tokens (<= 2 chars) to prevent false insertions.
            if trimmed.is_ascii() && trimmed.len() <= 2 {
                continue;
            }
            // Insert both exact and leading-space-prefixed variants for BPE word boundaries.
            let variants: [String; 2] = if trimmed.is_ascii() {
                [trimmed.to_string(), format!(" {trimmed}")]
            } else {
                [trimmed.to_string(), String::new()]
            };
            let mut inserted_any = false;
            for v in &variants {
                if v.is_empty() {
                    continue;
                }
                let ids = tokenizer.encode_plain(v);
                if ids.is_empty() || ids.len() > 16 {
                    continue;
                }
                // For single-token CJK/ASCII terms, require >= 2 chars to avoid noise.
                if ids.len() == 1 && trimmed.chars().count() < 2 {
                    continue;
                }
                trie.insert_ids(&ids);
                inserted_any = true;
            }
            if inserted_any {
                trie.term_count += 1;
            }
        }
        trie
    }

    fn insert_ids(&mut self, ids: &[i32]) {
        let mut cur = 0usize;
        for (idx, &tok) in ids.iter().enumerate() {
            let next = if let Some(&child) = self.nodes[cur].children.get(&tok) {
                child
            } else {
                let id = self.nodes.len();
                self.nodes.push(TrieNode {
                    children: HashMap::new(),
                    depth: idx + 1,
                });
                self.nodes[cur].children.insert(tok, id);
                id
            };
            cur = next;
        }
    }

    /// Returns `true` when the trie contains zero active entries or biasing is disabled.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !self.cfg.enabled || self.nodes.len() <= 1
    }

    /// Returns the number of terms indexed into the trie.
    #[must_use]
    pub const fn term_count(&self) -> usize {
        self.term_count
    }

    /// Creates a fresh decode-time cursor positioned at the trie root.
    #[must_use]
    pub fn new_state(&self) -> HotwordTrieState {
        HotwordTrieState {
            active_nodes: vec![0],
        }
    }

    /// Returns bounded `(token_id, additive_bias)` adjustments for the current trie cursor.
    ///
    /// Deduplicates overlapping transitions by keeping the maximum bounded bias per token ID.
    #[must_use]
    pub fn next_biases(&self, state: &HotwordTrieState) -> Vec<(i32, f32)> {
        if self.is_empty() {
            return Vec::new();
        }
        let max_b = self.cfg.max_bias;
        let entry_b = (max_b * self.cfg.first_token_scale).clamp(0.0, max_b);
        let mut merged: HashMap<i32, f32> = HashMap::new();
        for &node_idx in &state.active_nodes {
            let Some(node) = self.nodes.get(node_idx) else {
                continue;
            };
            let bonus = if node.depth == 0 {
                entry_b
            } else {
                #[allow(clippy::cast_precision_loss)]
                let scaled = max_b * (0.70 + 0.15 * (node.depth as f32));
                scaled.min(max_b)
            };
            if bonus <= 0.0 {
                continue;
            }
            for &tok in node.children.keys() {
                merged
                    .entry(tok)
                    .and_modify(|prev| *prev = prev.max(bonus))
                    .or_insert(bonus);
            }
        }
        let mut out: Vec<(i32, f32)> = merged.into_iter().collect();
        out.sort_unstable_by_key(|(tok, _)| *tok);
        out
    }

    /// Advances `state` after emitting `emitted_token`. Always retains root `0` so new hotwords
    /// can begin at any position.
    pub fn advance(&self, state: &mut HotwordTrieState, emitted_token: i32) {
        if self.is_empty() {
            return;
        }
        let mut next_nodes = Vec::with_capacity(state.active_nodes.len() + 1);
        next_nodes.push(0);
        for &node_idx in &state.active_nodes {
            if let Some(&child) = self
                .nodes
                .get(node_idx)
                .and_then(|n| n.children.get(&emitted_token))
                && !self.nodes[child].children.is_empty()
                && !next_nodes.contains(&child)
            {
                next_nodes.push(child);
            }
        }
        state.active_nodes = next_nodes;
    }
}

/// Active decoding cursor inside a [`HotwordBiasTrie`].
#[derive(Debug, Clone)]
pub struct HotwordTrieState {
    active_nodes: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn trie_caps_bias_and_boosts_continuations_without_forcing_distractors() {
        let mut trie = HotwordBiasTrie {
            nodes: vec![TrieNode::default()],
            cfg: HotwordTrieConfig {
                enabled: true,
                max_bias: 2.0,
                first_token_scale: 0.30,
                max_terms: 64,
            },
            term_count: 2,
        };
        // Hotword 1: [10, 20, 30] ("Kubernetes")
        // Distractor 2: [50, 60] ("PostgreSQL")
        trie.insert_ids(&[10, 20, 30]);
        trie.insert_ids(&[50, 60]);

        let mut st = trie.new_state();
        let root_biases = trie.next_biases(&st);
        // Entry bias is gentle (0.60), so acoustic gap > 0.60 will NEVER falsely insert distractor
        assert_eq!(root_biases, vec![(10, 0.60), (50, 0.60)]);

        // Acoustic decoder emits token 10 -> continuation token 20 gets stronger bounded boost,
        // while distractor continuation token 60 is NOT boosted.
        trie.advance(&mut st, 10);
        let step1 = trie.next_biases(&st);
        let b20 = step1.iter().find(|(t, _)| *t == 20).map(|(_, b)| *b);
        let b60 = step1.iter().find(|(t, _)| *t == 60).map(|(_, b)| *b);
        assert!(b20.is_some_and(|b| b > 1.5 && b <= 2.0));
        assert_eq!(b60, None);

        // Emit unrelated token 99 -> state resets cleanly back to root only.
        trie.advance(&mut st, 99);
        assert_eq!(trie.next_biases(&st), vec![(10, 0.60), (50, 0.60)]);
    }
}
