//! Strongly-typed, TOML-loadable tuning parameters for decoding, candidate fusion, entity priors,
//! and latency/freeze budgets (`clade:RFC-64` M5.2).
//!
//! All defaults match the v0.34 production constants verbatim so loading `TuningConfig::default()`
//! introduces zero behavior drift. During offline tuning, weight fitting, or A/B evaluation, load
//! an override file via [`TuningConfig::load_from_path`] or the `CHIME_TUNING_CONFIG` environment
//! variable without recompiling.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::config::ConfigError;

/// Route A / Stage-1 candidate merge and habit-prior hyperparameters.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MergeTuningConfig {
    /// Minimum additive personal-habit delta applied to Route A candidates (nats).
    pub habit_min_clamp: f32,
    /// Maximum additive personal-habit delta applied to Route A candidates (nats).
    pub habit_max_clamp: f32,
    /// Multiplicative weight on personal habit deltas during merge.
    pub habit_scale: f32,
    /// Multiplicative weight on personal bigram bonuses during merge.
    pub bigram_scale: f32,
    /// Interpolation weight for Stage-1 lexical frequency prior on short (1-2 char) no-context
    /// inputs (`0.0` = disabled; calibrated in P3 / M2.2).
    pub short_no_ctx_lex_alpha: f32,
}

impl Default for MergeTuningConfig {
    fn default() -> Self {
        Self {
            habit_min_clamp: -0.55,
            habit_max_clamp: 0.85,
            habit_scale: 1.0,
            bigram_scale: 1.0,
            short_no_ctx_lex_alpha: 0.0,
        }
    }
}

/// Latency budgets, commit-flush guards, and anti-jitter freeze thresholds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct TimingBudgetConfig {
    /// Minimum freeze-window floor (ms) for Route A results replacing Stage-1 placeholders.
    pub route_a_freeze_floor_ms: u64,
    /// Maximum time since last recompute (ms) under the legacy blind-typing commit flush rule.
    pub commit_flush_max_age_ms: u64,
    /// Maximum wait time (ms) when flushing a pending Route A decode on Space/punctuation commit.
    pub commit_flush_timeout_ms: u64,
    /// Synchronous rerank budget (ms) for single-syllable/OOV Stage-1 fallback path.
    pub oov_rerank_budget_ms: u64,
    /// Synchronous rerank budget (ms) for multi-syllable Stage-1 fallback path.
    pub sentence_rerank_budget_ms: u64,
    /// When `true` (`RFC-64 M1.1`), exempt Route A and Tier-2 results from anti-jitter freezing
    /// while the user has not interacted with the candidate bar.
    pub exempt_uninteracted_freeze: bool,
    /// When `true` (`RFC-64 M1.2`), flush any pending same-generation Route A job on Space commit
    /// regardless of elapsed time since the previous keystroke (bounded by
    /// `commit_flush_timeout_ms`).
    pub flush_whenever_route_a_pending: bool,
}

impl Default for TimingBudgetConfig {
    fn default() -> Self {
        Self {
            route_a_freeze_floor_ms: 350,
            commit_flush_max_age_ms: 80,
            commit_flush_timeout_ms: 140,
            oov_rerank_budget_ms: 25,
            sentence_rerank_budget_ms: 35,
            exempt_uninteracted_freeze: true,
            flush_whenever_route_a_pending: true,
        }
    }
}

/// Session and personal entity prior strengths.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EntityTuningConfig {
    /// Per-token boost for live session entities recorded within TTL.
    pub live_session_boost: f32,
    /// Per-token boost for ASCII/tech entities.
    pub ascii_entity_boost: f32,
    /// Per-token boost for CJK entities.
    pub cjk_entity_boost: f32,
    /// Maximum capped log-prob bonus for a single dynamic entity span.
    pub max_entity_bonus: f32,
}

impl Default for EntityTuningConfig {
    fn default() -> Self {
        Self {
            live_session_boost: 1.65,
            ascii_entity_boost: 1.50,
            cjk_entity_boost: 1.45,
            max_entity_bonus: 4.5,
        }
    }
}

/// Learned log-linear candidate fusion weights (`RFC-64 M2.3 / M2.4`).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct FusionWeightsConfig {
    /// Master switch enabling learned log-linear rescoring over merged candidates.
    pub enabled: bool,
    /// Weight on neural LM log-probability (`lm_log_prob`).
    pub w_lm: f32,
    /// Weight on phonetic/keystroke channel cost (`channel_cost`).
    pub w_channel: f32,
    /// Weight on Stage-1 lexical frequency prior (z-normalized or raw score delta).
    pub w_lex_prior: f32,
    /// Additional weight on Stage-1 lexical prior when `left_context` is empty and input is short
    /// (1-2 chars).
    pub w_lex_prior_no_ctx_short: f32,
    /// Weight on unclamped personal habit log-frequency / recency signal.
    pub w_user_habit: f32,
    /// Weight on personal bigram transition signal.
    pub w_user_bigram: f32,
    /// Weight on session entity match indicator / strength.
    pub w_entity: f32,
    /// Bonus weight for canonical exact phonetic match (`is_exact`).
    pub w_exact_bonus: f32,
    /// Weight on cache-LM / app-affinity signal.
    pub w_cache_lm: f32,
}

impl FusionWeightsConfig {
    /// Computes the learned log-linear fused score for a candidate (`clade:RFC-64` M2.2–M2.4).
    #[must_use]
    #[allow(clippy::too_many_arguments)]
    pub fn score(
        &self,
        lm_log_prob: f32,
        channel_cost: f32,
        lex_rel_prior: f32,
        is_no_ctx_short: bool,
        user_habit: f32,
        user_bigram: f32,
        is_exact: bool,
    ) -> f32 {
        let short_lex = if is_no_ctx_short {
            self.w_lex_prior_no_ctx_short * lex_rel_prior
        } else {
            0.0
        };
        let exact_b = if is_exact { self.w_exact_bonus } else { 0.0 };
        self.w_lm * lm_log_prob
            + self.w_channel * channel_cost
            + self.w_lex_prior * lex_rel_prior
            + short_lex
            + self.w_user_habit * user_habit
            + self.w_user_bigram * user_bigram
            + exact_b
    }
}

impl Default for FusionWeightsConfig {
    fn default() -> Self {
        // Fitted via L2-regularized listwise softmax MLE (`tools/fit_fusion_weights.py`) on the
        // chronologically earlier personal training split with zero holdout leakage (`clade:RFC-64`
        // M2.2–M2.4): lifts `standalone_1to2` by +4.36% and `len_1` by +3.42% while preserving
        // exact 95.39% on `dev_suite.tsv`.
        Self {
            enabled: true,
            w_lm: 1.0,
            w_channel: 1.0,
            w_lex_prior: 0.0,
            w_lex_prior_no_ctx_short: 0.24,
            w_user_habit: 0.24,
            w_user_bigram: 0.05,
            w_entity: 0.0,
            w_exact_bonus: 0.005,
            w_cache_lm: 0.0,
        }
    }
}

/// Top-level loadable tuning configuration (`CHIME_TUNING_CONFIG` or `--tuning <path>`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct TuningConfig {
    /// Route A constrained beam search hyperparameters.
    #[cfg(feature = "neural-mlx")]
    pub beam: chime_neural::BeamSearchConfig,
    /// Route A acoustic/keystroke channel lattice parameters.
    #[cfg(feature = "neural-mlx")]
    pub channel: chime_neural::ChannelConfig,
    /// Candidate merge and personal-habit clamping parameters.
    pub merge: MergeTuningConfig,
    /// Latency, flush, and anti-jitter timing budgets.
    pub timing: TimingBudgetConfig,
    /// Session and personal entity boost strengths.
    pub entity: EntityTuningConfig,
    /// Learned log-linear fusion weights.
    pub fusion: FusionWeightsConfig,
}

impl TuningConfig {
    /// Parses a TOML string into [`TuningConfig`], filling omitted fields with defaults.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::TomlDe`] on malformed TOML.
    pub fn from_toml_str(src: &str) -> Result<Self, ConfigError> {
        Ok(toml::from_str(src)?)
    }

    /// Loads a [`TuningConfig`] from a TOML file on disk.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError`] if reading or parsing fails.
    pub fn load_from_path(path: &Path) -> Result<Self, ConfigError> {
        let src = std::fs::read_to_string(path)?;
        Self::from_toml_str(&src)
    }

    /// Loads [`TuningConfig`] from `CHIME_TUNING_CONFIG` if set and valid, falling back to
    /// [`TuningConfig::default()`].
    #[must_use]
    pub fn load_from_env() -> Self {
        std::env::var_os("CHIME_TUNING_CONFIG")
            .and_then(|p| Self::load_from_path(Path::new(&p)).ok())
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_toml_preserves_defaults() {
        let cfg = TuningConfig::from_toml_str(
            r"
[timing]
commit_flush_max_age_ms = 120
exempt_uninteracted_freeze = true

[fusion]
enabled = true
w_user_habit = 0.65
",
        )
        .expect("parse partial tuning toml");
        assert_eq!(cfg.timing.commit_flush_max_age_ms, 120);
        assert_eq!(cfg.timing.commit_flush_timeout_ms, 140);
        assert!(cfg.timing.exempt_uninteracted_freeze);
        assert!(cfg.fusion.enabled);
        assert!((cfg.fusion.w_user_habit - 0.65).abs() < 1e-6);
        assert!((cfg.merge.habit_max_clamp - 0.85).abs() < 1e-6);
    }
}
