//! Backend-neutral `LoRA` vocabulary: routing policy, mount specification and the simplex-bounded
//! per-adapter scale computation shared by every compute backend.
//!
//! Moved verbatim out of `mlx_backend.rs` (`LoraRouting`, `LoraMountSpec` and helpers) so the
//! candle backend and the MLX backend route adapters identically.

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
    /// candidate pool.
    #[must_use]
    pub fn effective_scale(
        self,
        base_scale: f32,
        app_bundle_id: &str,
        left_context: &str,
        candidate_texts: &[String],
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
                if has_code_cue {
                    base_scale
                } else if is_developer_bundle(app_bundle_id) {
                    base_scale * 0.25
                } else {
                    0.0
                }
            }
            Self::Classical => {
                // Smoothly gate classical Chinese adapter by archaic cues and 5/7-char poetic
                // cadence, while keeping `0.0` in everyday modern Mandarin!
                base_scale * classical_context_strength(left_context, candidate_texts)
            }
        }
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

fn classical_context_strength(left_context: &str, candidate_texts: &[String]) -> f32 {
    const HARD_CLASSICAL_CUES: &[char] = &[
        '之', '乎', '者', '也', '矣', '焉', '哉', '兮', '夫', '盖', '岂', '莫', '勿', '君', '吾',
        '汝', '尔', '樽', '阙', '霭', '婵', '娟', '潇', '湘', '沧', '浪', '阑', '珊', '琵', '琶',
        '霓', '裳', '戍', '烽', '燧', '渚', '猿', '槛', '帘',
    ];
    const MODERN_COLLOQUIAL_STOP: &[char] = &[
        '的', '了', '吗', '呢', '吧', '啊', '哦', '哈', '呀', '嘛', '咱', '啥', '挺', '特', '什',
        '么', '怎', '这', '那', '哪',
    ];

    if left_context
        .chars()
        .any(|c| HARD_CLASSICAL_CUES.contains(&c))
    {
        return 1.0;
    }
    if candidate_texts.iter().any(|c| {
        c.chars().count() >= 5
            && (c.contains('，') || c.chars().any(|ch| HARD_CLASSICAL_CUES.contains(&ch)))
    }) {
        return 1.0;
    }

    // Detect symmetric 5+5 or 7+7 regulated verse couplet cadence (e.g. `沧海月明珠有泪，` +
    // `蓝田日暖玉生烟`, `空山新雨后，` + `天气晚来秋`) even without archaic function particles!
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
        let has_colloquial = last_clause
            .chars()
            .any(|c| MODERN_COLLOQUIAL_STOP.contains(&c));
        let has_matching_couplet_cand = candidate_texts
            .iter()
            .any(|cand| cand.chars().count() == cjk_len);
        if all_cjk && (cjk_len == 5 || cjk_len == 7) && !has_colloquial && has_matching_couplet_cand
        {
            return 0.75;
        }
    }
    0.0
}

/// Specification for mounting a `.safetensors` `LoRA` adapter onto `MlxTransformer`.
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

/// Read-only view of a mounted adapter's routing metadata (tensors stay private to the backend).
#[derive(Debug, Clone, Copy)]
pub struct LoraAdapterInfo<'a> {
    /// Unique adapter ID.
    pub id: &'a str,
    /// Base `alpha / rank` scale.
    pub base_scale: f32,
    /// Dynamic routing mode.
    pub routing: LoraRouting,
}

/// Computes Simplex-bounded (`sum_k gamma_k <= 0.90`) dynamic per-adapter effective scales for
/// `(app_bundle_id, left_context, cands)`, preventing multi-adapter register drift!
///
/// This is the body of `MlxTransformer::compute_lora_scales` (`mlx_backend.rs:687-710`) moved
/// verbatim; every backend inherits it through `CausalLm::compute_lora_scales`.
#[must_use]
pub fn compute_lora_scales<'a>(
    adapters: impl Iterator<Item = LoraAdapterInfo<'a>>,
    app_bundle_id: &str,
    left_context: &str,
    candidate_texts: &[String],
) -> Vec<f32> {
    let mut raw: Vec<f32> = adapters
        .map(|a| {
            a.routing
                .effective_scale(a.base_scale, app_bundle_id, left_context, candidate_texts)
                .clamp(0.0, 0.80)
        })
        .collect();
    let total: f32 = raw.iter().copied().sum();
    if total > 0.90 {
        let norm_factor = 0.90 / total;
        for s in &mut raw {
            *s *= norm_factor;
        }
    }
    raw
}
