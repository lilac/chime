//! Dynamic `Multi-LoRA` routing policies, smart-punctuation labels, and ghost-text filters shared
//! by `chime-neural` and `chime-core`.

use std::path::PathBuf;

use serde::{Deserialize, Serialize};

/// Dynamic context and host-application routing policy for a mounted `LoRA` adapter.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LoraRouting {
    /// Always active at `base_scale` across every app and context (personal habit packs).
    #[default]
    Always,
    /// Full `base_scale` in terminals, IDEs, and bilingual code-switching; gentle `0.25x` in prose.
    Developer,
    /// Full `base_scale` when classical poetry/prose cues or multi-char verses appear; `0.30x`
    /// otherwise.
    Classical,
}

impl LoraRouting {
    /// Computes the raw pre-simplex `LoRA` multiplier given the active host app, left context, and
    /// candidate pool, using optional learned semantic domain probabilities
    /// `[p_general, p_classical, p_developer]` from `MetalLoraRouterHead` when available.
    #[must_use]
    pub fn effective_scale_with_probs(
        self,
        base_scale: f32,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
        domain_probs: Option<[f32; 3]>,
    ) -> f32 {
        let max_cand_chars = candidate_texts
            .iter()
            .map(|c| c.chars().count())
            .max()
            .unwrap_or(0);
        match self {
            Self::Always => {
                // Keep personal written-essay style gentle on 1-2 char spoken words so colloquial
                // disambiguation (`究竟有多大`) stays faithful to spoken priors!
                if max_cand_chars <= 2 && left_context.chars().count() <= 6 {
                    base_scale * 0.45
                } else {
                    base_scale
                }
            }
            Self::Developer => {
                let has_code_cue = left_context.bytes().any(|b| b.is_ascii_alphabetic())
                    || candidate_texts
                        .iter()
                        .any(|c| c.bytes().any(|b| b.is_ascii_alphabetic()));
                let structural = if has_code_cue {
                    1.0_f32
                } else if is_developer_bundle(app_bundle_id) {
                    0.25_f32
                } else {
                    0.0_f32
                };
                let learned = domain_probs.map_or(0.0_f32, |[_, _, p_dev]| {
                    ((p_dev - 0.55) / 0.35).clamp(0.0, 1.0)
                });
                base_scale * structural.max(learned)
            }
            Self::Classical => {
                // Prefer the learned `BI-12L` embedding-space semantic register router (`256 KB`
                // FP16, `< 0.05 ms` Metal); fall back to structural 5/7-char couplet symmetry only
                // when the router sidecar file is absent (e.g. headless unit tests).
                let strength = domain_probs.map_or_else(
                    || structural_couplet_fallback(left_context, candidate_texts),
                    |[_, p_cls, _]| ((p_cls - 0.45) / 0.40).clamp(0.0, 1.0),
                );
                base_scale * strength
            }
        }
    }

    /// Computes the raw pre-simplex `LoRA` multiplier without a learned semantic router.
    #[must_use]
    pub fn effective_scale(
        self,
        base_scale: f32,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
    ) -> f32 {
        self.effective_scale_with_probs(
            base_scale,
            app_bundle_id,
            left_context,
            candidate_texts,
            None,
        )
    }
}

fn is_developer_bundle(bundle_id: &str) -> bool {
    let lower = bundle_id.to_ascii_lowercase();
    [
        "vscode",
        "zed",
        "ghostty",
        "iterm",
        "terminal",
        "warp",
        "alacritty",
        "kitty",
        "wezterm",
        "xcode",
        "jetbrains",
        "cursor",
        "sublime",
        "neovide",
    ]
    .iter()
    .any(|kw| lower.contains(kw))
}

/// Minimal structural 5/7-char symmetric couplet fallback used ONLY when `lora_router_head_fp16`
/// weights are not present on disk (zero hardcoded archaic/colloquial character wordlists).
fn structural_couplet_fallback(left_context: &str, candidate_texts: &[String]) -> f32 {
    let trimmed = left_context.trim();
    if let Some(stripped) = trimmed.strip_suffix(['，', '。', '？', '！', '；']) {
        let last_clause = stripped
            .rsplit(['，', '。', '？', '！', '；', '\n'])
            .next()
            .unwrap_or(stripped);
        let cjk_len = last_clause
            .chars()
            .filter(|c| ('\u{4e00}'..='\u{9fa5}').contains(c))
            .count();
        let all_cjk = cjk_len == last_clause.chars().count();
        let has_matching_couplet_cand = candidate_texts
            .iter()
            .any(|cand| cand.chars().count() == cjk_len);
        if all_cjk && (cjk_len == 5 || cjk_len == 7) && has_matching_couplet_cand {
            return 0.75;
        }
    }
    0.0
}

/// Specification for mounting a `.safetensors` `LoRA` adapter onto native Metal 3.1 `BI-12L`.
#[derive(Debug, Clone)]
pub struct LoraMountSpec {
    /// Unique cartridge / adapter identifier (`"classics-poetry"`, `"tech-developer"`, …).
    pub id: String,
    /// Path to `lora.safetensors` (`FP16`/`F32` low-rank `lora_A` & `lora_B` tensors).
    pub path: PathBuf,
    /// Base `LoRA` scaling factor (`alpha / rank`, typically `1.0`..`2.0`).
    pub scale: f32,
    /// Dynamic app/context routing policy.
    pub routing: LoraRouting,
}

/// Seven-class Chinese punctuation labels emitted by `MetalSmartPunctHead`.
pub const SMART_PUNCT_LABELS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];

pub(crate) fn is_clean_ghost_piece(piece: &str) -> bool {
    if piece.is_empty() || piece.chars().any(char::is_control) {
        return false;
    }
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return false;
    }
    // Reject punctuation-bearing tokens so `MetalSmartPunctHead` owns punctuation cleanly and
    // EAGLE never suggests stray commas or sentence breaks!
    !trimmed.chars().any(|c| {
        matches!(
            c,
            '，' | '。'
                | '？'
                | '！'
                | '、'
                | '；'
                | '：'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '（'
                | '）'
                | '《'
                | '》'
                | ','
                | '.'
                | '?'
                | '!'
                | ';'
                | ':'
                | '"'
                | '\''
                | '('
                | ')'
                | '['
                | ']'
                | '{'
                | '}'
        )
    })
}
