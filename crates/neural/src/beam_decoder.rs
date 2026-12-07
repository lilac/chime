//! Route A — First-Principles Pinyin-Constrained Autoregressive Neural Beam Search.
//!
//! Computes `Y* = argmax_Y [log P_LM(Y | C) + log P_channel(X | Y)]`
//! directly inside the 8-layer 4-bit MLX Qwen3-4B student Transformer (+ hot-mounted Multi-LoRA
//! adapters) using:
//! - Syllable-synchronous beam buckets over the Pinyin-to-Token Trie (`TokenPinyinIndex`),
//! - Lazy per-beam KV-Cache advancement (zero wasted GPU work on pruned hypotheses),
//! - Exact BPE marginalization (`logaddexp`) across distinct tokenizations of the same surface,
//! - Optional right-boundary punctuation closure in `ClosedSentence` mode.

use std::{
    cell::RefCell,
    collections::HashMap,
    sync::atomic::{AtomicU64, Ordering},
};

use chime_metal::{MetalBeamKv, MetalBi12lModel};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};
use serde::{Deserialize, Serialize};

use crate::{
    ScoringMode,
    mlx_backend::{MlxBeamKv, MlxPrefixCache, MlxTransformer},
    pinyin_trie::{ChannelConfig, TokenEdge, TokenPinyinIndex},
};

/// Backend-agnostic logical KV handle for Route A beam search (`Mlx` vs zero-copy native `Metal`).
#[derive(Debug, Clone)]
pub(crate) enum BeamKvHandle {
    Mlx(MlxBeamKv),
    Metal(MetalBeamKv),
}

impl BeamKvHandle {
    fn estimated_suffix_bytes(&self) -> usize {
        match self {
            Self::Mlx(kv) => kv.estimated_suffix_bytes(),
            Self::Metal(kv) => kv.slots.len() * std::mem::size_of::<u32>(),
        }
    }
}

/// Backend-agnostic LM engine dispatch for Route A constrained beam search (`clade:RFC-66`).
#[derive(Clone, Copy)]
pub(crate) enum BeamLmBackend<'a> {
    Mlx(&'a MlxTransformer),
    Metal(&'a RefCell<MetalBi12lModel>),
}

impl BeamLmBackend<'_> {
    fn reset_beam_pool(self) {
        if let Self::Metal(model) = self {
            model.borrow_mut().reset_beam_pool();
        }
    }

    fn free_beam_slots(self) -> usize {
        match self {
            Self::Mlx(_) => usize::MAX,
            Self::Metal(model) => model.borrow().free_beam_slots(),
        }
    }

    fn ensure_prefix_cached(
        self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        kv_cache: &mut MlxPrefixCache,
    ) -> Option<(BeamKvHandle, Vec<f32>)> {
        match self {
            Self::Mlx(mlx) => {
                mlx.ensure_prefix_cached_with_scales(prefix_ids, lora_scales, kv_cache)
                    .ok()?;
                let lps = kv_cache.next_token_log_probs();
                if lps.is_empty() {
                    return None;
                }
                Some((BeamKvHandle::Mlx(kv_cache.to_beam_kv()), lps.to_vec()))
            }
            Self::Metal(model) => {
                let mut m = model.borrow_mut();
                m.ensure_prefix_cached_with_scales(prefix_ids, lora_scales)
                    .ok()?;
                let lps = m.next_token_log_probs();
                if lps.is_empty() {
                    return None;
                }
                Some((BeamKvHandle::Metal(m.root_beam_kv()), lps.to_vec()))
            }
        }
    }

    fn step_beams_gather_lps(
        self,
        parents: &[&BeamKvHandle],
        next_tokens: &[u32],
        allowed_ids: &[u32],
        lora_scales: &[f32],
    ) -> Option<(Vec<f32>, Vec<BeamKvHandle>)> {
        match self {
            Self::Mlx(mlx) => {
                let mut p_mlx = Vec::with_capacity(parents.len());
                for p in parents {
                    let BeamKvHandle::Mlx(kv) = p else {
                        return None;
                    };
                    p_mlx.push(kv);
                }
                let (lps, kvs) = mlx
                    .step_beams_gather_lps(&p_mlx, next_tokens, allowed_ids, lora_scales)
                    .ok()?;
                Some((lps, kvs.into_iter().map(BeamKvHandle::Mlx).collect()))
            }
            Self::Metal(model) => {
                let mut p_metal = Vec::with_capacity(parents.len());
                for p in parents {
                    let BeamKvHandle::Metal(kv) = p else {
                        return None;
                    };
                    p_metal.push(kv);
                }
                let (lps, kvs) = model
                    .borrow_mut()
                    .step_beams_gather_lps_with_scales(
                        &p_metal,
                        next_tokens,
                        allowed_ids,
                        lora_scales,
                        true,
                    )
                    .ok()?;
                Some((lps, kvs.into_iter().map(BeamKvHandle::Metal).collect()))
            }
        }
    }

    fn step_beams_gather_lps_no_kv(
        self,
        parents: &[&BeamKvHandle],
        next_tokens: &[u32],
        allowed_ids: &[u32],
        lora_scales: &[f32],
    ) -> Option<Vec<f32>> {
        match self {
            Self::Mlx(mlx) => {
                let mut p_mlx = Vec::with_capacity(parents.len());
                for p in parents {
                    let BeamKvHandle::Mlx(kv) = p else {
                        return None;
                    };
                    p_mlx.push(kv);
                }
                mlx.step_beams_gather_lps_no_kv(&p_mlx, next_tokens, allowed_ids, lora_scales)
                    .ok()
            }
            Self::Metal(model) => {
                let mut p_metal = Vec::with_capacity(parents.len());
                for p in parents {
                    let BeamKvHandle::Metal(kv) = p else {
                        return None;
                    };
                    p_metal.push(kv);
                }
                let (lps, _) = model
                    .borrow_mut()
                    .step_beams_gather_lps_with_scales(
                        &p_metal,
                        next_tokens,
                        allowed_ids,
                        lora_scales,
                        false,
                    )
                    .ok()?;
                Some(lps)
            }
        }
    }
}

/// Cooperative lock-free preemption token checked between Route A beam steps and rescue passes so
/// superseded burst keystrokes abort immediately without burning CPU/GPU cycles.
#[derive(Debug, Clone, Copy)]
pub struct BeamCancelToken<'a> {
    latest_seq: &'a AtomicU64,
    expected_seq: u64,
}

impl<'a> BeamCancelToken<'a> {
    /// Creates a new cancellation token bound to `expected_seq`.
    #[must_use]
    pub const fn new(latest_seq: &'a AtomicU64, expected_seq: u64) -> Self {
        Self {
            latest_seq,
            expected_seq,
        }
    }

    /// Returns `true` as soon as a newer keystroke or commit has superseded `expected_seq`.
    #[inline]
    #[must_use]
    pub fn is_cancelled(self) -> bool {
        self.latest_seq.load(Ordering::Acquire) != self.expected_seq
    }
}

/// A dynamically injected personal or session-recent entity (colleague name, internal project
/// codename, user-coined phrase) that receives a guaranteed multi-token span edge directly inside
/// Route A neural beam search so it cannot be pruned by early-syllable beam width.
#[derive(Debug, Clone)]
pub struct DynamicEntity {
    /// Compact lowercase Pinyin reading or ASCII key without spaces (e.g. `"chenxiaolan"`,
    /// `"bidiredittagger"`, `"pr"`).
    pub pinyin: String,
    /// Target surface text with preserved casing (e.g. `"陈晓岚"`, `"BidirEditTagger"`, `"PR"`).
    pub surface: String,
    /// Pre-tokenized 36K student vocabulary IDs used to advance the Transformer KV-Cache.
    pub token_ids: Vec<u32>,
    /// Log-probability prior boost applied to the span edge (`+1.0..+9.5 nats`).
    pub bonus: f32,
    /// True when `surface` is ASCII / Latin / alphanumeric (applies Pangu spacing & preserves
    /// exact casing without CJK fallback overrides).
    pub is_ascii: bool,
}

/// Decoded candidate returned by Route A neural beam search.
#[derive(Debug, Clone)]
pub struct NeuralBeamCandidate {
    /// Decoded UTF-8 surface string (with clean mixed Chinese-English spacing).
    pub text: String,
    /// Exact Bayesian score `log P_LM(Y | C) + log P_channel(X | Y) (+ closure)`.
    pub score: f32,
    /// Pure LM log-probability component.
    pub lm_log_prob: f32,
    /// Pure phonetic/keystroke channel cost (`0.0` for exact match).
    pub channel_cost: f32,
    /// True if every syllable in the winning path matched canonically without fuzzy/typo edits.
    pub is_exact: bool,
    /// Consumed byte length in `raw_input`.
    pub consumed_bytes: usize,
}

/// Centralized hyperparameters for Route A constrained beam search (replaces scattered magic
/// constants and arbitrary sentence-length cutoffs).
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct BeamSearchConfig {
    /// Early-sentence funnel multiplier applied during the ambiguous prefix window.
    pub early_funnel_multiplier: usize,
    /// Maximum early-funnel beam width.
    pub max_early_beam: usize,
    /// Dynamic entropy gate for the early funnel: if the top `beam_width` hypotheses at an early
    /// byte position already span at least `early_funnel_tight_spread` nats (`score[0] -
    /// score[beam_width - 1] >= spread`), skip expanding extra `#beam_width..#max_early_beam`
    /// tails and use `late_prune_margin`.
    pub early_funnel_tight_spread: f32,
    /// Log-prob pruning margin at `pos = 0`.
    pub root_prune_margin: f32,
    /// Log-prob pruning margin during early funnel positions.
    pub early_prune_margin: f32,
    /// Log-prob pruning margin during steady-state positions.
    pub late_prune_margin: f32,
    /// Per-step edge log-prob floor relative to the best edge from the same parent.
    pub step_edge_margin: f32,
    /// Channel cost applied to cross-syllable adjacent-key transposition repairs when strict
    /// orthography fails.
    pub swap_channel_cost: f32,
    /// Channel cost applied to localized adjacent-key transposition repairs when the raw input was
    /// already canonically segmentable (`hucihou -> huichou`, `lelie -> leile`).
    pub canonical_swap_channel_cost: f32,
    /// Maximum canonical swap repairs evaluated per input.
    pub max_swap_repairs: usize,
    /// Maximum raw byte length treated as an open mid-sentence short phrase when left context is
    /// present.
    pub contextual_short_phrase_max_bytes: usize,
    /// Cold-start first-character surprisal allowance (nats) for perplexity-triggered rescue.
    pub rescue_cold_start_nats: f32,
    /// Per-additional-character surprisal allowance (nats) for perplexity-triggered rescue.
    /// Triggers rescue when `lm_log_prob < -(rescue_cold_start_nats + rescue_per_extra_char_nats *
    /// (chars - 1))`.
    pub rescue_per_extra_char_nats: f32,
    /// Localized single-step surprisal threshold (nats) for `pos > 0` transitions that triggers
    /// on-demand adaptive beam escalation and localized typo rescue even inside long fluent
    /// sentences (`你什么时候到红寺`, `最近一直没拦到你`, `再忙我也忽此后时间的`).
    pub spike_rescue_threshold: f32,
    /// Beam width used during on-demand adaptive beam escalation on distressed sentences.
    pub rescue_beam_width: usize,
}

impl Default for BeamSearchConfig {
    fn default() -> Self {
        Self {
            early_funnel_multiplier: 3,
            max_early_beam: 18,
            early_funnel_tight_spread: 6.5,
            root_prune_margin: 14.5,
            early_prune_margin: 12.5,
            late_prune_margin: 9.5,
            step_edge_margin: 12.5,
            swap_channel_cost: -2.60,
            canonical_swap_channel_cost: -3.60,
            max_swap_repairs: 3,
            contextual_short_phrase_max_bytes: 12,
            rescue_cold_start_nats: 8.5,
            rescue_per_extra_char_nats: 4.6,
            spike_rescue_threshold: 9.8,
            rescue_beam_width: 6,
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct SurprisalSpike {
    surprisal: f32,
    start: usize,
    end: usize,
}

#[derive(Debug, Clone)]
struct BeamHyp {
    /// Decoded UTF-8 text accumulated so far (leading BPE whitespace normalized).
    text: String,
    /// Parent beam's evaluated KV-Cache (excluding `pending_token`). `None` means `root_kv`.
    parent_kv: Option<BeamKvHandle>,
    /// The token ID just emitted to reach this byte position, queued for lazy KV advancement.
    pending_token: u32,
    /// Exact marginalized `log P_LM(text | left_context)`.
    lm_lp: f32,
    /// Cumulative acoustic channel cost (`<= 0.0`).
    channel_cost: f32,
    /// Best single-path total score (used to pick canonical continuation KV when merging BPE
    /// duplicates).
    best_path_total: f32,
    /// True if all transitions in the canonical path were exact.
    is_exact: bool,
    /// True if the immediately preceding emitted token was an ASCII/English token (used to
    /// penalize phantom English-to-English word splits when the user typed contiguous letters
    /// without pressing Space, e.g. `Cloud Fl are` vs `Cloudflare`, `Swift UI` vs `SwiftUI`).
    last_was_english: bool,
    /// Worst localized single-step surprisal spike along this path (`pos > 0`).
    spike1: SurprisalSpike,
    /// Source byte position in `raw_input` from which this hypothesis was emitted (`0` at root).
    src_pos: usize,
}

impl BeamHyp {
    #[inline]
    fn total_score(&self) -> f32 {
        self.lm_lp + self.channel_cost
    }

    #[inline]
    fn with_recorded_step(&self, surprisal: f32, start: usize, end: usize) -> SurprisalSpike {
        if surprisal >= self.spike1.surprisal {
            SurprisalSpike {
                surprisal,
                start,
                end,
            }
        } else {
            self.spike1
        }
    }
}

struct SingleDecodeOut {
    cands: Vec<NeuralBeamCandidate>,
    top_spike1: SurprisalSpike,
    saved_outgoing: Option<Vec<Vec<(usize, BeamHyp)>>>,
    saved_root_kv: Option<BeamKvHandle>,
}

/// Lossless prefix snapshot passed from the primary decode into localized rescue passes (`Step 1b`,
/// `Step 2` neighbor/swap, `Step 3` cross-syllable swap) so clean prefixes `0..resume_pos` pay ZERO
/// Metal GPU recomputation.
struct PrefixResume<'a> {
    resume_pos: usize,
    max_dst: usize,
    saved_outgoing: &'a [Vec<(usize, BeamHyp)>],
    root_kv: &'a BeamKvHandle,
}

/// Mutually exclusive prefix reuse strategy for a single Route A beam decode pass.
enum PrefixReuse<'a> {
    /// Fresh decode from byte position `0`.
    Fresh,
    /// Reuse incremental keystroke KV states from persistent [`RouteABeamCache`].
    IncrementalCache(&'a mut RouteABeamCache),
    /// Replay clean prefix transitions `0..resume_pos` from an in-flight primary decode snapshot.
    SnapshotResume(PrefixResume<'a>),
}

/// Immutable per-request decode environment shared across primary and rescue Route A beam passes.
#[allow(clippy::struct_excessive_bools)]
struct BeamDecodeEnv<'a> {
    backend: BeamLmBackend<'a>,
    pinyin_index: &'a TokenPinyinIndex,
    left_context: &'a str,
    app_bundle_id: &'a str,
    prefix_ids: &'a [u32],
    lora_scales: &'a [f32],
    closure_token_ids: &'a [u32],
    closure_weight: f32,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    mode: ScoringMode,
    allow_traditional: bool,
    is_pinyin_conditioned: bool,
    bcfg: BeamSearchConfig,
    ccfg: ChannelConfig,
    dynamic_entities: &'a [DynamicEntity],
    cancel: Option<BeamCancelToken<'a>>,
}

impl BeamDecodeEnv<'_> {
    #[inline]
    fn is_cancelled(&self) -> bool {
        self.cancel.is_some_and(BeamCancelToken::is_cancelled)
    }
}

/// Per-pass options varying between primary decode and on-demand rescue passes.
struct PassOptions<'a> {
    raw_input: &'a str,
    lower_input: &'a str,
    beam_width: usize,
    channel_cfg: ChannelConfig,
    wide_beam_window: Option<(usize, usize)>,
    capture_snapshot: bool,
    reuse: PrefixReuse<'a>,
}

impl<'a> PassOptions<'a> {
    fn rescue(
        raw_input: &'a str,
        lower_input: &'a str,
        beam_width: usize,
        channel_cfg: ChannelConfig,
    ) -> Self {
        Self {
            raw_input,
            lower_input,
            beam_width,
            channel_cfg,
            wide_beam_window: None,
            capture_snapshot: false,
            reuse: PrefixReuse::Fresh,
        }
    }
}

#[inline]
fn logaddexp(a: f32, b: f32) -> f32 {
    if a == f32::NEG_INFINITY {
        return b;
    }
    if b == f32::NEG_INFINITY {
        return a;
    }
    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

/// Appends a dynamic entity's verbatim surface (preserving CamelCase / acronyms like
/// `BidirEditTagger`, `Clade`, `PR`) with clean Pangu spacing at CJK/ASCII and ASCII/ASCII edges.
fn append_dynamic_entity_surface(prefix: &str, surface: &str, pangu_spacing: bool) -> String {
    if prefix.is_empty() {
        return surface.to_string();
    }
    let mut out = String::with_capacity(prefix.len() + surface.len() + 1);
    out.push_str(prefix);
    if pangu_spacing && let (Some(p), Some(n)) = (prefix.chars().last(), surface.chars().next()) {
        let p_cjk = ('\u{4E00}'..='\u{9FA5}').contains(&p);
        let n_cjk = ('\u{4E00}'..='\u{9FA5}').contains(&n);
        let p_alnum = p.is_ascii_alphanumeric();
        let n_alnum = n.is_ascii_alphanumeric();
        if (p_cjk && n_alnum) || (p_alnum && n_cjk) {
            out.push(' ');
        }
    }
    out.push_str(surface);
    out
}

/// Appends `tok_str` onto `prefix` with clean Pangu spacing between CJK and ASCII tokens.
fn append_token_surface(
    prefix: &str,
    tok_str: &str,
    is_english: bool,
    pangu_spacing: bool,
    raw_span_lower: &str,
    pinyin_index: &TokenPinyinIndex,
) -> String {
    let trimmed = if is_english {
        pinyin_index
            .canonical_en_case(raw_span_lower)
            .unwrap_or_else(|| tok_str.trim_start_matches(' '))
    } else {
        tok_str
    };
    if prefix.is_empty() {
        return trimmed.to_string();
    }
    let mut out = String::with_capacity(prefix.len() + trimmed.len() + 1);
    out.push_str(prefix);
    if pangu_spacing {
        let prev_ch = prefix.chars().last();
        let next_ch = trimmed.chars().next();
        if let (Some(p), Some(n)) = (prev_ch, next_ch) {
            let p_cjk = ('\u{4E00}'..='\u{9FA5}').contains(&p);
            let n_cjk = ('\u{4E00}'..='\u{9FA5}').contains(&n);
            let p_alnum = p.is_ascii_alphanumeric();
            let n_alnum = n.is_ascii_alphanumeric();
            if (p_cjk && n_alnum) || (p_alnum && n_cjk) {
                out.push(' ');
            }
        }
    }
    out.push_str(trimmed);
    out
}

pub(crate) fn has_feminine_or_neuter_cue(left_context: &str) -> bool {
    left_context.chars().any(|c| {
        matches!(
            c,
            '她' | '女'
                | '妈'
                | '姐'
                | '妹'
                | '姑'
                | '娘'
                | '妻'
                | '婆'
                | '姨'
                | '嫂'
                | '妇'
                | '母'
                | '护'
                | '闺'
                | '它'
                | '猫'
                | '狗'
        )
    })
}

/// Strips dialogue speaker tags (`女：`, `男：`, `女:`, `男:`) so speaker labels are never
/// mistaken for 3rd-person gendered antecedents in Chinese anaphora resolution.
fn strip_speaker_tags(left_context: &str) -> String {
    left_context
        .replace("女：", " ")
        .replace("男：", " ")
        .replace("女:", " ")
        .replace("男:", " ")
}

fn last_feminine_antecedent_pos(text: &str) -> Option<usize> {
    text.char_indices()
        .rev()
        .find(|&(_, c)| {
            matches!(
                c,
                '她' | '女'
                    | '妈'
                    | '姐'
                    | '妹'
                    | '姑'
                    | '娘'
                    | '妻'
                    | '婆'
                    | '姨'
                    | '嫂'
                    | '妇'
                    | '母'
                    | '闺'
            )
        })
        .map(|(i, _)| i)
}

fn last_masculine_antecedent_pos(text: &str) -> Option<usize> {
    let char_pos = text
        .char_indices()
        .rev()
        .find(|&(_, c)| {
            matches!(
                c,
                '他' | '男' | '父' | '爸' | '哥' | '弟' | '爷' | '叔' | '舅' | '夫' | '郎'
            )
        })
        .map(|(i, _)| i);
    let phrase_pos = ["孙子", "儿子", "先生", "小伙"]
        .iter()
        .filter_map(|p| text.rfind(p))
        .max();
    match (char_pos, phrase_pos) {
        (Some(a), Some(b)) => Some(a.max(b)),
        (a, b) => a.or(b),
    }
}

/// Mild Cache-LM repetition prior (Kuhn & De Mori 1990): when a decoded candidate reuses a
/// non-trivial 2-character CJK lexical bigram that already appeared in `left_context` (e.g. a
/// person/place name or domain term just mentioned earlier in the paragraph), give a small bounded
/// log-prob boost (`+0.75` per distinct bigram, capped at `+1.50`) so a 0.32B static LM does not
/// lose recently introduced entities to generic high-frequency homophones.
pub(crate) fn apply_left_context_cache_bonus(
    left_context: &str,
    cands: &mut [NeuralBeamCandidate],
) {
    if left_context.is_empty() || cands.len() < 2 {
        return;
    }
    let ctx_chars: Vec<char> = left_context.chars().collect();
    if ctx_chars.len() < 2 {
        return;
    }
    let is_cjk = |c: char| ('\u{4E00}'..='\u{9FA5}').contains(&c);
    let is_function_char = |c: char| {
        matches!(
            c,
            '的' | '地'
                | '得'
                | '了'
                | '在'
                | '是'
                | '有'
                | '和'
                | '与'
                | '为'
                | '不'
                | '也'
                | '就'
                | '都'
                | '而'
                | '及'
                | '以'
                | '于'
                | '之'
                | '一'
                | '这'
                | '那'
                | '我'
                | '你'
                | '他'
                | '她'
                | '它'
                | '们'
                | '个'
                | '中'
                | '上'
                | '下'
        )
    };
    let mut ctx_bigrams: Vec<(char, char)> = Vec::new();
    for w in ctx_chars.windows(2) {
        if is_cjk(w[0]) && is_cjk(w[1]) && !(is_function_char(w[0]) && is_function_char(w[1])) {
            ctx_bigrams.push((w[0], w[1]));
        }
    }
    if ctx_bigrams.is_empty() {
        return;
    }
    ctx_bigrams.sort_unstable();
    ctx_bigrams.dedup();

    let prev_ctx_cjk = ctx_chars.last().copied().filter(|&c| is_cjk(c));
    let mut any_boosted = false;
    for cand in cands.iter_mut() {
        if !cand.is_exact {
            continue;
        }
        let chars: Vec<char> = cand.text.chars().collect();
        if chars.is_empty() {
            continue;
        }
        let mut matched: usize = 0;
        let mut seen: Vec<(char, char)> = Vec::new();
        // Check cross-boundary CJK repetition bigram `(last_ctx_char, first_cand_char)` so
        // contextual single-char inputs (`纵向效益衡量和横向效益` + `heng -> 衡`, matching `益衡`)
        // also benefit from Cache-LM repetition!
        if let (Some(prev), Some(&first)) = (prev_ctx_cjk, chars.first())
            && is_cjk(first)
            && !(is_function_char(prev) && is_function_char(first))
        {
            let pair = (prev, first);
            if ctx_bigrams.binary_search(&pair).is_ok() {
                seen.push(pair);
                matched += 1;
            }
        }
        for w in chars.windows(2) {
            let pair = (w[0], w[1]);
            if ctx_bigrams.binary_search(&pair).is_ok() && !seen.contains(&pair) {
                seen.push(pair);
                matched += 1;
                if matched >= 2 {
                    break;
                }
            }
        }
        if matched > 0 {
            #[allow(clippy::cast_precision_loss)]
            let bonus = (matched as f32 * 1.10).min(2.00);
            cand.lm_log_prob += bonus;
            cand.score += bonus;
            any_boosted = true;
        }
    }
    if any_boosted {
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
}

/// Cross-window session entity hot-memory prior: boosts exact-pinyin candidates that reuse a
/// recently committed non-function entity (`2..=6` chars, e.g. colleague name or project codename
/// typed in another app within the last 30 minutes) without polluting the Transformer's
/// `left_context` attention window.
pub fn apply_session_entity_bonus(entities: &[String], cands: &mut [NeuralBeamCandidate]) {
    if entities.is_empty() || cands.len() < 2 {
        return;
    }
    let mut any_boost = false;
    for cand in cands.iter_mut() {
        if !cand.is_exact {
            continue;
        }
        let mut boost = 0.0_f32;
        for ent in entities {
            if ent.chars().count() >= 2 && cand.text.contains(ent.as_str()) {
                boost += 1.40;
                if boost >= 2.10 {
                    boost = 2.10;
                    break;
                }
            }
        }
        if boost > 0.0 {
            cand.lm_log_prob += boost;
            cand.score += boost;
            any_boost = true;
        }
    }
    if any_boost {
        cands.sort_by(|a, b| b.score.total_cmp(&a.score));
    }
}

pub(crate) fn apply_pronoun_symmetry(left_context: &str, cands: &mut [NeuralBeamCandidate]) {
    if cands.len() < 2 {
        return;
    }
    let cleaned = strip_speaker_tags(left_context);
    let has_fem = last_feminine_antecedent_pos(&cleaned).is_some();
    let has_masc = last_masculine_antecedent_pos(&cleaned).is_some();
    if has_fem && !has_masc {
        if cands[0].text.contains('他') {
            let swapped = cands[0].text.replace('他', "她");
            if let Some(pos) = cands.iter().position(|c| c.text == swapped)
                && cands[0].score - cands[pos].score <= 1.25
            {
                cands.swap(0, pos);
            }
        }
    } else if (has_masc && !has_fem || !has_feminine_or_neuter_cue(left_context))
        && cands[0].text.contains('她')
    {
        let swapped = cands[0].text.replace('她', "他");
        if let Some(pos) = cands.iter().position(|c| c.text == swapped)
            && cands[0].score - cands[pos].score <= 1.25
        {
            cands.swap(0, pos);
        }
    }
}

/// Advances a beam's KV-Cache through every sub-token of a multi-token English word (`Obsidian`,
/// `Kubernetes`, `TypeScript`, `VIP`, `hover`), accumulating the exact joint log-probability so
/// Route A beam search and Stage-1 exact Bayesian scoring agree bit-for-bit.
fn advance_en_multi(
    backend: BeamLmBackend<'_>,
    base_kv: &BeamKvHandle,
    mtids: &[u32],
    first_lp: f32,
    lora_scales: &[f32],
) -> Option<(BeamKvHandle, u32, f32)> {
    debug_assert!(mtids.len() >= 2);
    let mut cur_kv = base_kv.clone();
    let mut acc_lp = first_lp;
    for pair in mtids.windows(2) {
        let (lps, mut kvs) =
            backend.step_beams_gather_lps(&[&cur_kv], &[pair[0]], &[pair[1]], lora_scales)?;
        acc_lp += *lps.first()?;
        cur_kv = kvs.pop()?;
    }
    Some((cur_kv, *mtids.last()?, acc_lp))
}

/// Incremental keystroke beam cache for Route A: when the user monotonically appends keystrokes
/// (`zhejige -> zhejiged -> zhejigedo -> zhejigedou`) or hits Backspace, all outgoing beam
/// transitions emitted from the stable prefix `0..reuse_until` (including cross-boundary
/// multi-character tokens landing at `dst >= reuse_until`) are replayed with ZERO Metal GPU
/// recomputation and ZERO dropped tokens.
#[derive(Debug, Default)]
pub struct RouteABeamCache {
    left_context: String,
    app_bundle_id: String,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    full_is_canonical: bool,
    beam_width: usize,
    raw_input: String,
    /// Matched entity spans `(start, end, surface)` active when this cache snapshot was recorded.
    /// Keying on spans rather than the full dynamic entity set prevents newly matching entities
    /// later in the sentence from invalidating cached prefix steps (`clade:RFC-64` M4.4).
    dyn_spans: Vec<(usize, usize, String)>,
    /// Outgoing `(dst_byte, BeamHyp)` transitions emitted from each source byte `src in
    /// 0..raw_input.len()`, capped by [`MAX_SAVED_OUTGOING_BYTES`] (`clade:RFC-64` M4.3).
    saved_outgoing: Vec<Vec<(usize, BeamHyp)>>,
    /// Saved `root_kv` used for `parent_kv = None` hypotheses.
    saved_root_kv: Option<BeamKvHandle>,
}

/// Hard GPU memory budget (`16 MiB`) for `RouteABeamCache::saved_outgoing` suffix KV snapshots
/// (`clade:RFC-64` M4.3).
const MAX_SAVED_OUTGOING_BYTES: usize = 16 * 1024 * 1024;

impl RouteABeamCache {
    /// Clears all cached beam states and KV handles.
    pub fn clear(&mut self) {
        self.raw_input.clear();
        self.dyn_spans.clear();
        self.saved_outgoing.clear();
        self.saved_root_kv = None;
    }

    /// Trims oldest outgoing step buckets when total cached suffix KV bytes exceed
    /// [`MAX_SAVED_OUTGOING_BYTES`].
    fn enforce_byte_budget(&mut self) {
        let mut total_bytes = 0usize;
        let mut keep_from = self.saved_outgoing.len();
        for (src, bucket) in self.saved_outgoing.iter().enumerate().rev() {
            let bucket_bytes: usize = bucket
                .iter()
                .map(|(_, h)| {
                    h.parent_kv
                        .as_ref()
                        .map_or(0, BeamKvHandle::estimated_suffix_bytes)
                })
                .sum();
            if total_bytes.saturating_add(bucket_bytes) > MAX_SAVED_OUTGOING_BYTES {
                break;
            }
            total_bytes = total_bytes.saturating_add(bucket_bytes);
            keep_from = src;
        }
        for bucket in self.saved_outgoing.iter_mut().take(keep_from) {
            bucket.clear();
        }
    }
}

fn is_ppl_catastrophic(out: &SingleDecodeOut, bcfg: BeamSearchConfig) -> bool {
    out.cands.first().is_none_or(|c| {
        #[allow(clippy::cast_precision_loss)]
        let extra_chars = c.text.chars().count().saturating_sub(1) as f32;
        let threshold =
            -(bcfg.rescue_cold_start_nats + bcfg.rescue_per_extra_char_nats * extra_chars);
        c.lm_log_prob < threshold
    })
}

fn is_distressed(out: &SingleDecodeOut, bcfg: BeamSearchConfig) -> bool {
    is_ppl_catastrophic(out, bcfg) || out.top_spike1.surprisal >= bcfg.spike_rescue_threshold
}

fn merge_into_primary(
    left_context: &str,
    beam_width: usize,
    primary: &mut Vec<NeuralBeamCandidate>,
    incoming: Vec<NeuralBeamCandidate>,
) -> bool {
    let mut changed = false;
    for rc in incoming {
        if let Some(existing) = primary.iter_mut().find(|c| c.text == rc.text) {
            if rc.score > existing.score {
                *existing = rc;
                changed = true;
            }
        } else {
            primary.push(rc);
            changed = true;
        }
    }
    if changed {
        primary.sort_by(|a, b| b.score.total_cmp(&a.score));
        primary.truncate(beam_width);
        apply_pronoun_symmetry(left_context, primary);
    }
    changed
}

fn merge_rescue_out(
    env: &BeamDecodeEnv<'_>,
    beam_width: usize,
    primary_out: &mut SingleDecodeOut,
    rescue_out: SingleDecodeOut,
) {
    let prev_top_score = primary_out
        .cands
        .first()
        .map_or(f32::NEG_INFINITY, |c| c.score);
    let res_top_score = rescue_out
        .cands
        .first()
        .map_or(f32::NEG_INFINITY, |c| c.score);
    if res_top_score > prev_top_score {
        primary_out.top_spike1 = rescue_out.top_spike1;
    }
    merge_into_primary(
        env.left_context,
        beam_width,
        &mut primary_out.cands,
        rescue_out.cands,
    );
}

fn make_resume_snapshot(
    primary_out: &SingleDecodeOut,
    resume_pos: usize,
    max_dst: usize,
) -> PrefixReuse<'_> {
    if resume_pos >= 2
        && let Some(ref snap) = primary_out.saved_outgoing
        && let Some(ref rkv) = primary_out.saved_root_kv
        && snap.len() >= resume_pos
    {
        PrefixReuse::SnapshotResume(PrefixResume {
            resume_pos,
            max_dst,
            saved_outgoing: snap.as_slice(),
            root_kv: rkv,
        })
    } else {
        PrefixReuse::Fresh
    }
}

fn has_ascii_code_switch_cand(out: &SingleDecodeOut, bcfg: BeamSearchConfig) -> bool {
    !is_ppl_catastrophic(out, bcfg)
        && out
            .cands
            .first()
            .is_some_and(|c| c.text.bytes().any(|b| b.is_ascii_alphabetic()))
}

#[derive(Clone, Copy)]
struct SwapRescueSpec {
    raw_len: usize,
    out_beam: usize,
    pass_beam: usize,
    swap_cost: f32,
}

fn run_swap_repairs(
    env: &BeamDecodeEnv<'_>,
    kv_cache: &mut MlxPrefixCache,
    primary_out: &mut SingleDecodeOut,
    repairs: &[(usize, String)],
    spec: SwapRescueSpec,
) {
    for (swap_i, rep) in repairs {
        if env.is_cancelled() {
            return;
        }
        let mut opts = PassOptions::rescue(rep, rep, spec.pass_beam, env.ccfg);
        opts.reuse = make_resume_snapshot(primary_out, swap_i.saturating_sub(6), *swap_i);
        let rep_out = decode_constrained_beam_single(env, kv_cache, opts);
        if env.is_cancelled() {
            return;
        }
        let adjusted: Vec<NeuralBeamCandidate> = rep_out
            .cands
            .into_iter()
            .map(|mut rc| {
                rc.channel_cost += spec.swap_cost;
                rc.score += spec.swap_cost;
                rc.is_exact = false;
                rc.consumed_bytes = spec.raw_len;
                rc
            })
            .collect();
        merge_into_primary(
            env.left_context,
            spec.out_beam,
            &mut primary_out.cands,
            adjusted,
        );
    }
}

fn run_escalation_and_garden_path(
    env: &BeamDecodeEnv<'_>,
    kv_cache: &mut MlxPrefixCache,
    primary_out: &mut SingleDecodeOut,
    raw_input: &str,
    lower_input: &str,
    beam_width: usize,
    is_strict_canonical: bool,
) {
    let n = raw_input.len();
    let bcfg = env.bcfg;

    // 1. Adaptive Beam Escalation (all schemes: Full + Xiaohe/Ziranma/Microsoft).
    if env.is_cancelled() {
        return;
    }
    let close_race = primary_out.cands.len() < 2
        || (primary_out.cands[0].score - primary_out.cands[1].score) < 3.0;
    let needs_escalation = is_ppl_catastrophic(primary_out, bcfg)
        || (primary_out.top_spike1.surprisal >= bcfg.spike_rescue_threshold && close_race);
    if !env.is_pinyin_conditioned
        && n >= 4
        && beam_width < bcfg.rescue_beam_width
        && needs_escalation
    {
        let opts = PassOptions::rescue(raw_input, lower_input, bcfg.rescue_beam_width, env.ccfg);
        let escalated = decode_constrained_beam_single(env, kv_cache, opts);
        if env.is_cancelled() {
            return;
        }
        merge_rescue_out(env, beam_width, primary_out, escalated);
    }

    // 1b. Localized Spike-Window Garden-Path Re-Expansion.
    if env.is_cancelled() {
        return;
    }
    if !env.is_pinyin_conditioned
        && (8..=36).contains(&n)
        && beam_width >= bcfg.rescue_beam_width
        && !has_ascii_code_switch_cand(primary_out, bcfg)
        && (is_strict_canonical || env.scheme != ShuangpinScheme::Full)
        && (is_ppl_catastrophic(primary_out, bcfg) || primary_out.top_spike1.surprisal >= 10.6)
    {
        let (lo, hi) = if primary_out.top_spike1.end > primary_out.top_spike1.start {
            (
                primary_out.top_spike1.start.saturating_sub(9),
                (primary_out.top_spike1.end + 3).min(n),
            )
        } else {
            (0, (n / 2).clamp(8, 14))
        };
        let mut opts = PassOptions::rescue(raw_input, lower_input, beam_width.min(6), env.ccfg);
        opts.wide_beam_window = Some((lo, hi));
        opts.reuse = make_resume_snapshot(primary_out, lo, n);
        let escalated = decode_constrained_beam_single(env, kv_cache, opts);
        if env.is_cancelled() {
            return;
        }
        merge_rescue_out(env, beam_width, primary_out, escalated);
    }
}

/// Runs Route A syllable-synchronous Pinyin-constrained autoregressive neural beam search with
/// optional incremental keystroke KV-Cache reuse (`beam_cache`) and dynamically injected personal
/// entities (`dynamic_entities`).
#[allow(clippy::too_many_arguments)]
pub fn decode_constrained_beam(
    mlx_model: &MlxTransformer,
    kv_cache: &mut MlxPrefixCache,
    pinyin_index: &TokenPinyinIndex,
    left_context: &str,
    app_bundle_id: &str,
    prefix_ids: &[u32],
    lora_scales: &[f32],
    closure_token_ids: &[u32],
    closure_weight: f32,
    raw_input: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    mode: ScoringMode,
    beam_width: usize,
    is_pinyin_conditioned: bool,
    beam_cache: Option<&mut RouteABeamCache>,
    dynamic_entities: &[DynamicEntity],
) -> Vec<NeuralBeamCandidate> {
    decode_constrained_beam_cancellable(
        mlx_model,
        kv_cache,
        pinyin_index,
        left_context,
        app_bundle_id,
        prefix_ids,
        lora_scales,
        closure_token_ids,
        closure_weight,
        raw_input,
        scheme,
        fuzzy,
        pangu_spacing,
        mode,
        beam_width,
        is_pinyin_conditioned,
        beam_cache,
        dynamic_entities,
        None,
    )
}

/// Cancellable variant of [`decode_constrained_beam`] that checks `cancel` between every byte-step
/// Metal GPU dispatch and rescue pass so superseded burst keystrokes abort immediately.
#[allow(clippy::too_many_arguments)]
pub fn decode_constrained_beam_cancellable(
    mlx_model: &MlxTransformer,
    kv_cache: &mut MlxPrefixCache,
    pinyin_index: &TokenPinyinIndex,
    left_context: &str,
    app_bundle_id: &str,
    prefix_ids: &[u32],
    lora_scales: &[f32],
    closure_token_ids: &[u32],
    closure_weight: f32,
    raw_input: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    mode: ScoringMode,
    beam_width: usize,
    is_pinyin_conditioned: bool,
    beam_cache: Option<&mut RouteABeamCache>,
    dynamic_entities: &[DynamicEntity],
    cancel: Option<BeamCancelToken<'_>>,
) -> Vec<NeuralBeamCandidate> {
    decode_constrained_beam_with_config(
        mlx_model,
        kv_cache,
        pinyin_index,
        left_context,
        app_bundle_id,
        prefix_ids,
        lora_scales,
        closure_token_ids,
        closure_weight,
        raw_input,
        scheme,
        fuzzy,
        pangu_spacing,
        mode,
        beam_width,
        is_pinyin_conditioned,
        beam_cache,
        dynamic_entities,
        cancel,
        BeamSearchConfig::default(),
        ChannelConfig::default(),
    )
}

/// Configurable variant of [`decode_constrained_beam_cancellable`] accepting explicit
/// [`BeamSearchConfig`] and [`ChannelConfig`] parameters (loadable from TOML for tuning).
#[allow(clippy::too_many_arguments)]
pub fn decode_constrained_beam_with_config(
    mlx_model: &MlxTransformer,
    kv_cache: &mut MlxPrefixCache,
    pinyin_index: &TokenPinyinIndex,
    left_context: &str,
    app_bundle_id: &str,
    prefix_ids: &[u32],
    lora_scales: &[f32],
    closure_token_ids: &[u32],
    closure_weight: f32,
    raw_input: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    mode: ScoringMode,
    beam_width: usize,
    is_pinyin_conditioned: bool,
    beam_cache: Option<&mut RouteABeamCache>,
    dynamic_entities: &[DynamicEntity],
    cancel: Option<BeamCancelToken<'_>>,
    bcfg: BeamSearchConfig,
    ccfg: ChannelConfig,
) -> Vec<NeuralBeamCandidate> {
    decode_constrained_beam_with_backend(
        BeamLmBackend::Mlx(mlx_model),
        kv_cache,
        pinyin_index,
        left_context,
        app_bundle_id,
        prefix_ids,
        lora_scales,
        closure_token_ids,
        closure_weight,
        raw_input,
        scheme,
        fuzzy,
        pangu_spacing,
        mode,
        beam_width,
        is_pinyin_conditioned,
        beam_cache,
        dynamic_entities,
        cancel,
        bcfg,
        ccfg,
    )
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub(crate) fn decode_constrained_beam_with_backend(
    backend: BeamLmBackend<'_>,
    kv_cache: &mut MlxPrefixCache,
    pinyin_index: &TokenPinyinIndex,
    left_context: &str,
    app_bundle_id: &str,
    prefix_ids: &[u32],
    lora_scales: &[f32],
    closure_token_ids: &[u32],
    closure_weight: f32,
    raw_input: &str,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    mode: ScoringMode,
    beam_width: usize,
    is_pinyin_conditioned: bool,
    mut beam_cache: Option<&mut RouteABeamCache>,
    dynamic_entities: &[DynamicEntity],
    cancel: Option<BeamCancelToken<'_>>,
    bcfg: BeamSearchConfig,
    ccfg: ChannelConfig,
) -> Vec<NeuralBeamCandidate> {
    let n = raw_input.len();
    if n == 0 || beam_width == 0 || cancel.is_some_and(BeamCancelToken::is_cancelled) {
        return Vec::new();
    }

    // For native Metal's fixed paged KV pool: reclaim non-prefix slots in O(1) whenever this
    // decode cannot reuse an active incremental keystroke cache or when pool headroom is low.
    let can_reuse_inc = beam_cache.as_deref().is_some_and(|c| {
        scheme == ShuangpinScheme::Full
            && !c.raw_input.is_empty()
            && c.left_context == left_context
            && (raw_input.starts_with(&c.raw_input) || c.raw_input.starts_with(raw_input))
            && backend.free_beam_slots() >= 320
    });
    if !can_reuse_inc {
        if let Some(cache) = beam_cache.as_deref_mut() {
            cache.clear();
        }
        backend.reset_beam_pool();
    }

    let lower_input = raw_input.to_ascii_lowercase();
    let allow_traditional = left_context
        .chars()
        .any(|c| ('\u{4E00}'..='\u{9FA5}').contains(&c) && is_obvious_traditional_char(c));

    let env = BeamDecodeEnv {
        backend,
        pinyin_index,
        left_context,
        app_bundle_id,
        prefix_ids,
        lora_scales,
        closure_token_ids,
        closure_weight,
        scheme,
        fuzzy,
        pangu_spacing,
        mode,
        allow_traditional,
        is_pinyin_conditioned,
        bcfg,
        ccfg,
        dynamic_entities,
        cancel,
    };

    let primary_reuse = match beam_cache.filter(|_| scheme == ShuangpinScheme::Full) {
        Some(cache) => PrefixReuse::IncrementalCache(cache),
        None => PrefixReuse::Fresh,
    };
    let mut primary_out = decode_constrained_beam_single(
        &env,
        kv_cache,
        PassOptions {
            raw_input,
            lower_input: &lower_input,
            beam_width,
            channel_cfg: ccfg,
            wide_beam_window: None,
            capture_snapshot: true,
            reuse: primary_reuse,
        },
    );
    if env.is_cancelled() {
        return Vec::new();
    }

    let is_strict_canonical = scheme == ShuangpinScheme::Full
        && n >= 4
        && lower_input.bytes().all(|b| b.is_ascii_lowercase())
        && chime_phonetics::can_segment_strict_orthography(&lower_input);

    run_escalation_and_garden_path(
        &env,
        kv_cache,
        &mut primary_out,
        raw_input,
        &lower_input,
        beam_width,
        is_strict_canonical,
    );
    if env.is_cancelled() {
        return Vec::new();
    }
    run_canonical_typo_rescue(
        &env,
        kv_cache,
        &mut primary_out,
        raw_input,
        &lower_input,
        beam_width,
        is_strict_canonical,
    );
    if env.is_cancelled() {
        return Vec::new();
    }

    run_non_canonical_rescues(
        &env,
        kv_cache,
        &mut primary_out,
        raw_input,
        &lower_input,
        beam_width,
        is_strict_canonical,
    );
    if env.is_cancelled() {
        return Vec::new();
    }

    primary_out.cands
}

fn run_non_canonical_rescues(
    env: &BeamDecodeEnv<'_>,
    kv_cache: &mut MlxPrefixCache,
    primary_out: &mut SingleDecodeOut,
    raw_input: &str,
    lower_input: &str,
    beam_width: usize,
    is_strict_canonical: bool,
) {
    let n = raw_input.len();
    let bcfg = env.bcfg;

    // 3. Cross-syllable adjacent transposition recovery when strict orthography fails.
    if env.scheme == ShuangpinScheme::Full
        && n >= 4
        && !has_ascii_code_switch_cand(primary_out, bcfg)
        && lower_input.bytes().all(|b| b.is_ascii_lowercase())
        && !is_strict_canonical
    {
        let repairs = collect_valid_adjacent_swaps(lower_input, 0..n - 1, bcfg.max_swap_repairs);
        if !repairs.is_empty() {
            run_swap_repairs(
                env,
                kv_cache,
                primary_out,
                &repairs,
                SwapRescueSpec {
                    raw_len: n,
                    out_beam: beam_width,
                    pass_beam: beam_width,
                    swap_cost: bcfg.swap_channel_cost,
                },
            );
        }
    }

    // 4. Mixed Full-Pinyin + Jianpin (半简拼) Recovery.
    if env.is_cancelled() {
        return;
    }
    let has_apostrophe_initial = raw_input.contains('\'')
        && lower_input
            .split('\'')
            .any(|seg| seg.len() == 1 && seg.bytes().all(|b| b.is_ascii_lowercase()));
    let no_exact_primary = !primary_out.cands.iter().any(|c| c.is_exact);
    let has_ascii_cs = has_ascii_code_switch_cand(primary_out, bcfg);
    if env.scheme == ShuangpinScheme::Full
        && !env.is_pinyin_conditioned
        && n >= 3
        && !is_strict_canonical
        && (primary_out.cands.is_empty()
            || no_exact_primary
            || has_apostrophe_initial
            || is_ppl_catastrophic(primary_out, bcfg)
            || (!has_ascii_cs && primary_out.top_spike1.surprisal >= 9.5))
    {
        let mut opts = PassOptions::rescue(raw_input, lower_input, beam_width.min(6), env.ccfg);
        opts.channel_cfg = ChannelConfig {
            allow_mixed_jianpin: true,
            ..env.ccfg
        };
        let jp_out = decode_constrained_beam_single(env, kv_cache, opts);
        merge_into_primary(
            env.left_context,
            beam_width,
            &mut primary_out.cands,
            jp_out.cands,
        );
    }
}

fn collect_valid_adjacent_swaps(
    lower_input: &str,
    positions: impl IntoIterator<Item = usize>,
    limit: usize,
) -> Vec<(usize, String)> {
    let raw_b = lower_input.as_bytes();
    let n = raw_b.len();
    let mut repairs: Vec<(usize, String)> = Vec::new();
    for i in positions {
        if i + 1 >= n || raw_b[i] == raw_b[i + 1] || repairs.len() >= limit {
            continue;
        }
        let mut swapped = raw_b.to_vec();
        swapped.swap(i, i + 1);
        if let Ok(s) = String::from_utf8(swapped)
            && chime_phonetics::can_segment_strict_orthography(&s)
            && !repairs.iter().any(|(_, prev)| prev == &s)
        {
            repairs.push((i, s));
            if repairs.len() >= limit {
                break;
            }
        }
    }
    repairs
}

fn run_canonical_typo_rescue(
    env: &BeamDecodeEnv<'_>,
    kv_cache: &mut MlxPrefixCache,
    primary_out: &mut SingleDecodeOut,
    raw_input: &str,
    lower_input: &str,
    beam_width: usize,
    is_strict_canonical: bool,
) {
    let n = raw_input.len();
    let bcfg = env.bcfg;
    let has_ascii_cs = has_ascii_code_switch_cand(primary_out, bcfg);
    let cs_has_chinese_spike =
        has_ascii_cs && primary_out.top_spike1.surprisal >= bcfg.spike_rescue_threshold;
    if env.scheme != ShuangpinScheme::Full
        || n < 4
        || (has_ascii_cs && !cs_has_chinese_spike)
        || !lower_input.bytes().all(|b| b.is_ascii_lowercase())
        || !is_distressed(primary_out, bcfg)
    {
        return;
    }

    let neighbor_window = if primary_out.top_spike1.surprisal >= bcfg.spike_rescue_threshold
        && primary_out.top_spike1.end > primary_out.top_spike1.start
    {
        let lo = primary_out.top_spike1.start.saturating_sub(6);
        let hi = (primary_out.top_spike1.end + 2).min(n);
        Some((lo, hi))
    } else {
        None
    };

    let mut opts = PassOptions::rescue(raw_input, lower_input, beam_width.min(6), env.ccfg);
    opts.channel_cfg = ChannelConfig {
        enable_canonical_neighbor_typos: true,
        canonical_neighbor_window: neighbor_window,
        ..env.ccfg
    };
    opts.reuse = neighbor_window.map_or(PrefixReuse::Fresh, |(lo, _)| {
        make_resume_snapshot(primary_out, lo.saturating_sub(6), n)
    });
    let rescue_out = decode_constrained_beam_single(env, kv_cache, opts);
    if env.is_cancelled() {
        return;
    }
    merge_rescue_out(env, beam_width, primary_out, rescue_out);

    if !env.is_cancelled() && is_strict_canonical && is_distressed(primary_out, bcfg) {
        let (win_lo, win_hi) = neighbor_window.unwrap_or((0, n));
        let spike_lo = primary_out.top_spike1.start.max(win_lo);
        let spike_hi = primary_out.top_spike1.end.min(win_hi);
        let prioritized = (spike_lo..spike_hi.min(n - 1))
            .chain((win_lo..win_hi.min(n - 1)).filter(|&i| i < spike_lo || i >= spike_hi));
        let local_swaps = collect_valid_adjacent_swaps(lower_input, prioritized, 2);
        run_swap_repairs(
            env,
            kv_cache,
            primary_out,
            &local_swaps,
            SwapRescueSpec {
                raw_len: n,
                out_beam: beam_width,
                pass_beam: beam_width.min(6),
                swap_cost: bcfg.canonical_swap_channel_cost,
            },
        );
    }
}

#[allow(clippy::too_many_lines)]
fn decode_constrained_beam_single(
    env: &BeamDecodeEnv<'_>,
    kv_cache: &mut MlxPrefixCache,
    pass: PassOptions<'_>,
) -> SingleDecodeOut {
    let &BeamDecodeEnv {
        backend,
        pinyin_index,
        left_context,
        app_bundle_id,
        prefix_ids,
        lora_scales,
        closure_token_ids,
        closure_weight,
        scheme,
        fuzzy,
        pangu_spacing,
        mode,
        allow_traditional,
        is_pinyin_conditioned,
        bcfg,
        ccfg: _,
        dynamic_entities,
        cancel,
    } = env;
    let PassOptions {
        raw_input,
        lower_input,
        beam_width,
        channel_cfg,
        wide_beam_window,
        capture_snapshot,
        reuse,
    } = pass;
    let (beam_cache, prefix_resume) = match reuse {
        PrefixReuse::Fresh => (None, None),
        PrefixReuse::IncrementalCache(cache) => (Some(cache), None),
        PrefixReuse::SnapshotResume(pr) => (None, Some(pr)),
    };
    let empty_out = || SingleDecodeOut {
        cands: Vec::new(),
        top_spike1: SurprisalSpike::default(),
        saved_outgoing: None,
        saved_root_kv: None,
    };
    if cancel.is_some_and(BeamCancelToken::is_cancelled) {
        return empty_out();
    }
    let n = raw_input.len();

    // Exact Bayesian Left-Boundary Token Healing (`P(B | A, C) = P(AB | C) / P(A | C)`):
    // Skipped on `prefix_resume` passes because `pos = 0` is already replayed from the primary
    // pass (avoiding double `kv_cache` thrash on contextual rescue!).
    let healed_matches: Vec<(u32, String, usize, f32, bool)> = if prefix_resume.is_none()
        && !is_pinyin_conditioned
        && prefix_ids.len() >= 2
        && let Some(prev_ch) = left_context.trim_end().chars().last()
        && ('\u{4E00}'..='\u{9FA5}').contains(&prev_ch)
        && let Some(&last_tid) = prefix_ids.last()
        && pinyin_index.token_str(last_tid).chars().count() == 1
        && pinyin_index.token_str(last_tid).starts_with(prev_ch)
    {
        pinyin_index.find_healed_boundary_matches(
            prev_ch,
            raw_input,
            scheme,
            fuzzy,
            allow_traditional,
        )
    } else {
        Vec::new()
    };

    let healed_root: Option<(BeamKvHandle, Vec<f32>, f32)> = if healed_matches.is_empty() {
        None
    } else {
        let base_prefix = &prefix_ids[..prefix_ids.len() - 1];
        if let Some((h_kv, h_lps)) =
            backend.ensure_prefix_cached(base_prefix, lora_scales, kv_cache)
        {
            let last_tid = *prefix_ids.last().unwrap_or(&0) as usize;
            if let Some(&lp_prev) = h_lps.get(last_tid) {
                Some((h_kv, h_lps, lp_prev))
            } else {
                None
            }
        } else {
            None
        }
    };

    let (root_kv, root_lps_owned): (BeamKvHandle, Vec<f32>) = if let Some(ref pr) = prefix_resume {
        (pr.root_kv.clone(), Vec::new())
    } else {
        let Some((rkv, rlps)) = backend.ensure_prefix_cached(prefix_ids, lora_scales, kv_cache)
        else {
            return empty_out();
        };
        (rkv, rlps)
    };
    let root_lps: &[f32] = &root_lps_owned;
    if cancel.is_some_and(BeamCancelToken::is_cancelled) {
        return empty_out();
    }

    let mut token_edges = pinyin_index.build_token_lattice_with_config(
        raw_input,
        scheme,
        fuzzy,
        allow_traditional,
        channel_cfg,
    );
    let raw_bytes = raw_input.as_bytes();

    // Pure consonant skeleton abbreviation (`wsm -> 为什么`, `srf -> 输入+法`, `mywt -> 没有+问题`,
    // `jttq -> 今天+天气`, `cx -> 程序/出现`, `rgzn -> 人工智能`): when input is 2-6 all-consonant
    // lowercase letters (no canonical Pinyin vowels), decode autoregressively over the multi-token
    // skeleton lattice so BOTH single-token and multi-token abbreviations are scored by the neural
    // Transformer!
    let is_pure_consonant_skel = (2..=6).contains(&n)
        && scheme == ShuangpinScheme::Full
        && lower_input
            .bytes()
            .all(|b| b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
    if is_pure_consonant_skel {
        let skel_edges = pinyin_index.build_skeleton_lattice(lower_input, allow_traditional);
        let skel_has_any = skel_edges.first().is_some_and(|e| !e.is_empty());
        if skel_has_any {
            token_edges = skel_edges;
        }
    }

    // Match dynamically injected personal, live-screen, and domain entities (`陈晓岚`,
    // `BidirEditTagger`, `Clade`, `Copilot`, `锁粒度`) directly onto byte spans `(start..end)` of
    // `lower_input` (ignoring `'`), giving them guaranteed multi-token span edges inside Route A.
    let mut dyn_by_start: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n];
    if !dynamic_entities.is_empty() && scheme == ShuangpinScheme::Full {
        let mut matched_spans = 0usize;
        for (ent_idx, ent) in dynamic_entities.iter().enumerate() {
            let min_len = if ent.is_ascii { 2 } else { 4 };
            if ent.pinyin.len() < min_len || ent.token_ids.is_empty() || ent.surface.is_empty() {
                continue;
            }
            let p_bytes = ent.pinyin.as_bytes();
            let lb = lower_input.as_bytes();
            for start in 0..n {
                if raw_bytes[start] == b'\'' || lb[start] != p_bytes[0] {
                    continue;
                }
                let mut bi = start;
                let mut pi = 0usize;
                while bi < n && pi < p_bytes.len() {
                    if lb[bi] == b'\'' {
                        bi += 1;
                        continue;
                    }
                    if lb[bi] != p_bytes[pi] {
                        break;
                    }
                    bi += 1;
                    pi += 1;
                }
                if pi == p_bytes.len() {
                    // Guard short ASCII entities (`len <= 3`, e.g. `PR`, `CLI`, `Log`) so they
                    // never carve the interior of an adjacent English word or Pinyin syllable
                    // (`pr` inside `program`, `log` inside `dialog`).
                    if ent.is_ascii && ent.pinyin.len() <= 3 {
                        let left_clean = start == 0
                            || raw_bytes[start - 1] == b'\''
                            || chime_phonetics::can_segment_exact(&lower_input[..start]);
                        let right_clean = bi == n
                            || raw_bytes[bi] == b'\''
                            || chime_phonetics::can_segment_exact(&lower_input[bi..]);
                        if !left_clean || !right_clean {
                            continue;
                        }
                    }
                    dyn_by_start[start].push((bi, ent_idx));
                    matched_spans += 1;
                    if matched_spans >= 32 {
                        break;
                    }
                }
            }
            if matched_spans >= 32 {
                break;
            }
        }
    }

    // Exact backward-reachability DP (2 microseconds): skip 100% of dead-end intermediate byte
    // positions that cannot possibly reach `n`, cutting Metal GPU calls by 2x-3x with ZERO loss!
    let mut can_reach_end = vec![false; n + 1];
    can_reach_end[n] = true;
    for i in (0..n).rev() {
        if raw_bytes[i] == b'\'' {
            can_reach_end[i] = can_reach_end[i + 1];
        } else {
            can_reach_end[i] = token_edges[i].iter().any(|e| can_reach_end[e.end])
                || dyn_by_start[i].iter().any(|&(end, _)| can_reach_end[end]);
        }
    }
    // Also mark `can_reach_end[0]` reachable if any healed token lands on a reachable position!
    if !can_reach_end[0] && healed_matches.iter().any(|m| can_reach_end[m.2]) {
        can_reach_end[0] = true;
    }

    // Curated unambiguous tech/English prefix completion (`kubern -> Kubernetes`,
    // `postgre -> PostgreSQL`, `typesc -> TypeScript`, `javasc -> JavaScript`,
    // `tensorf -> TensorFlow`, `huggingf -> HuggingFace`, `chatg -> ChatGPT`)!
    if scheme == ShuangpinScheme::Full
        && n >= 5
        && lower_input.bytes().all(|b| b.is_ascii_lowercase())
        && !chime_phonetics::can_segment_exact(lower_input)
        && let Some(comp) = pinyin_index.complete_en_prefix(lower_input)
    {
        return SingleDecodeOut {
            cands: vec![NeuralBeamCandidate {
                text: comp.to_string(),
                score: -0.5,
                lm_log_prob: -0.5,
                channel_cost: 0.0,
                is_exact: true,
                consumed_bytes: n,
            }],
            top_spike1: SurprisalSpike::default(),
            saved_outgoing: None,
            saved_root_kv: None,
        };
    }

    // Fast-path single-token skeleton fallback when `!can_reach_end[0]` and input contains vowels
    // (e.g. non-canonical abbreviation like `ai` / `oa`).
    if !can_reach_end[0] && !pinyin_index.lookup_skeleton(lower_input).is_empty() {
        let mut skel_cands: Vec<NeuralBeamCandidate> = pinyin_index
            .lookup_skeleton(lower_input)
            .iter()
            .filter_map(|&tid| {
                let lp = *root_lps.get(tid as usize)?;
                let trad_pen = if !allow_traditional && pinyin_index.is_traditional_token(tid) {
                    -4.80
                } else {
                    0.0
                };
                Some(NeuralBeamCandidate {
                    text: pinyin_index.token_str(tid).to_string(),
                    score: lp + trad_pen,
                    lm_log_prob: lp,
                    channel_cost: trad_pen,
                    is_exact: true,
                    consumed_bytes: n,
                })
            })
            .collect();
        skel_cands.sort_by(|a, b| b.score.total_cmp(&a.score));
        skel_cands.truncate(beam_width);
        if !skel_cands.is_empty() {
            return SingleDecodeOut {
                cands: skel_cands,
                top_spike1: SurprisalSpike::default(),
                saved_outgoing: None,
                saved_root_kv: None,
            };
        }
    }

    let mut buckets: Vec<Vec<BeamHyp>> = vec![Vec::new(); n + 1];
    let full_is_canonical = scheme == ShuangpinScheme::Full
        && chime_phonetics::can_segment_strict_orthography(lower_input);

    // Check if we can reuse prefix outgoing transitions & KV-Caches from either an in-flight
    // `prefix_resume` (lossless rescue pass skipping `0..resume_pos`) OR persistent `beam_cache`
    // on TRUE monotonic keystroke appends / Backspace shrinks!
    let mut current_dyn_spans: Vec<(usize, usize, String)> = Vec::new();
    for (s, spans) in dyn_by_start.iter().enumerate() {
        for &(e, ent_idx) in spans {
            current_dyn_spans.push((s, e, dynamic_entities[ent_idx].surface.clone()));
        }
    }
    current_dyn_spans.sort();
    current_dyn_spans.dedup();

    let mut start_pos = 1usize;
    let mut reused_prefix = false;
    let mut next_saved_outgoing: Option<Vec<Vec<(usize, BeamHyp)>>> =
        if (beam_cache.is_some() || capture_snapshot) && n >= 8 {
            Some(vec![Vec::new(); n])
        } else {
            None
        };
    if let Some(pr) = prefix_resume
        && pr.resume_pos >= 2
        && pr.saved_outgoing.len() >= pr.resume_pos
    {
        for src in 0..pr.resume_pos {
            for &(dst, ref hyp) in &pr.saved_outgoing[src] {
                if dst >= pr.resume_pos && dst <= pr.max_dst && dst <= n {
                    buckets[dst].push(hyp.clone());
                }
            }
        }
        start_pos = pr.resume_pos;
        reused_prefix = true;
    } else if let Some(cache) = beam_cache.as_deref()
        && !cache.raw_input.is_empty()
        && cache.left_context == left_context
        && cache.app_bundle_id == app_bundle_id
        && cache.scheme == scheme
        && cache.fuzzy == fuzzy
        && cache.pangu_spacing == pangu_spacing
        && cache.full_is_canonical == full_is_canonical
        && cache.beam_width == beam_width
        && cache.saved_root_kv.is_some()
        && (raw_input.starts_with(&cache.raw_input) || cache.raw_input.starts_with(raw_input))
    {
        let common_prefix = raw_input.len().min(cache.raw_input.len());
        let mut reuse_until = common_prefix.saturating_sub(8);
        // Clamp `reuse_until` strictly before the earliest differing dynamic entity span so newly
        // matched entities late in the sentence never invalidate the earlier prefix cache!
        for span in &current_dyn_spans {
            if span.0 < reuse_until && !cache.dyn_spans.contains(span) {
                reuse_until = reuse_until.min(span.0);
            }
        }
        for span in &cache.dyn_spans {
            if span.0 < reuse_until && !current_dyn_spans.contains(span) {
                reuse_until = reuse_until.min(span.0);
            }
        }
        if common_prefix > 8 && reuse_until >= 2 && cache.saved_outgoing.len() >= reuse_until {
            let has_reusable = cache
                .saved_outgoing
                .iter()
                .take(reuse_until)
                .any(|entries| !entries.is_empty());
            if has_reusable {
                for src in 0..reuse_until {
                    for &(dst, ref hyp) in &cache.saved_outgoing[src] {
                        if dst >= reuse_until && dst <= n {
                            buckets[dst].push(hyp.clone());
                        } else if dst < reuse_until
                            && let Some(ref mut snap) = next_saved_outgoing
                        {
                            snap[src].push((dst, hyp.clone()));
                        }
                    }
                }
                start_pos = reuse_until;
                reused_prefix = true;
            }
        }
    }

    if !reused_prefix {
        // Step 0: expand `pos = 0` directly from cached `root_lps` (0 extra GPU calls!).
        let mut best_root_lp = f32::NEG_INFINITY;
        for edge in &token_edges[0] {
            if !can_reach_end[edge.end] {
                continue;
            }
            if let Some(&lp) = root_lps.get(edge.token_id as usize) {
                best_root_lp = best_root_lp.max(lp + edge.channel_cost);
            }
        }
        let root_floor = best_root_lp - bcfg.root_prune_margin;
        for edge in &token_edges[0] {
            if !can_reach_end[edge.end] {
                continue;
            }
            let Some(&lp0) = root_lps.get(edge.token_id as usize) else {
                continue;
            };
            if lp0 + edge.channel_cost < root_floor {
                continue;
            }
            let span_lower = &lower_input[0..edge.end];
            let surf = append_token_surface(
                "",
                pinyin_index.token_str(edge.token_id),
                edge.is_english,
                pangu_spacing,
                span_lower,
                pinyin_index,
            );
            if surf.is_empty() {
                continue;
            }
            let (parent_kv, pending_token, lp) = if edge.is_english
                && let Some((_, mtids)) = pinyin_index.lookup_en_multi(span_lower)
                && mtids.len() >= 2
                && let Some((mkv, last_tid, full_lp)) =
                    advance_en_multi(backend, &root_kv, mtids, lp0, lora_scales)
            {
                (Some(mkv), last_tid, full_lp)
            } else {
                (None, edge.token_id, lp0)
            };
            let tot = lp + edge.channel_cost;
            // Only flag an extreme cold-start root anomaly (`-tot > 10.5`, e.g. `loange`,
            // `siyadihuju`) as a localized spike so normal sentence-start entropy (~6-8 nats)
            // never triggers false rescue!
            let root_spike = if -tot >= 10.5 {
                SurprisalSpike {
                    surprisal: -tot - 3.5,
                    start: 0,
                    end: edge.end,
                }
            } else {
                SurprisalSpike::default()
            };
            buckets[edge.end].push(BeamHyp {
                text: surf,
                parent_kv,
                pending_token,
                lm_lp: lp,
                channel_cost: edge.channel_cost,
                best_path_total: tot,
                is_exact: edge.is_exact,
                last_was_english: edge.is_english,
                spike1: root_spike,
                src_pos: 0,
            });
        }

        // Inject dynamically matched personal/session entities starting at `pos = 0`.
        for &(end, ent_idx) in &dyn_by_start[0] {
            if !can_reach_end[end] {
                continue;
            }
            let ent = &dynamic_entities[ent_idx];
            let Some(&lp0) = root_lps.get(ent.token_ids[0] as usize) else {
                continue;
            };
            let (parent_kv, pending_token, lp) = if ent.token_ids.len() >= 2
                && let Some((mkv, last_tid, full_lp)) =
                    advance_en_multi(backend, &root_kv, &ent.token_ids, lp0, lora_scales)
            {
                (Some(mkv), last_tid, full_lp)
            } else {
                (None, ent.token_ids[0], lp0)
            };
            let tot = lp + ent.bonus;
            buckets[end].push(BeamHyp {
                text: ent.surface.clone(),
                parent_kv,
                pending_token,
                lm_lp: lp,
                channel_cost: ent.bonus,
                best_path_total: tot,
                is_exact: true,
                last_was_english: ent.is_ascii,
                spike1: SurprisalSpike::default(),
                src_pos: 0,
            });
        }

        // Inject exact Bayesian Token-Healed hypotheses (`log P(T | C_{:-1}) - log P(c_prev |
        // C_{:-1})`) directly into `buckets[end]` so BPE marginalization merges them seamlessly
        // with unhealed paths!
        if let Some((ref healed_kv, ref healed_lps, lp_prev)) = healed_root {
            for &(tid, ref suffix_text, end, chan, exact) in &healed_matches {
                if !can_reach_end[end] {
                    continue;
                }
                let Some(&lp_merged) = healed_lps.get(tid as usize) else {
                    continue;
                };
                let cond_lp = (lp_merged - lp_prev).min(0.0);
                let tot = cond_lp + chan;
                buckets[end].push(BeamHyp {
                    text: suffix_text.clone(),
                    parent_kv: Some(healed_kv.clone()),
                    pending_token: tid,
                    lm_lp: cond_lp,
                    channel_cost: chan,
                    best_path_total: tot,
                    is_exact: exact,
                    last_was_english: false,
                    spike1: SurprisalSpike::default(),
                    src_pos: 0,
                });
            }
        }
    }

    let is_single_syl_input = scheme == ShuangpinScheme::Full
        && !raw_input.contains('\'')
        && chime_phonetics::is_valid_syllable(lower_input);
    let has_left_ctx = !left_context.trim().is_empty();
    let eff_closure_weight = if is_pinyin_conditioned {
        closure_weight
    } else {
        match mode {
            // Mid-sentence contextual short phrases (`has_left_ctx && n <= 12`, e.g. `上一版`,
            // `业品位`, `主招生`, `体也`) and single syllables must not be penalized for not ending
            // a sentence!
            ScoringMode::ClosedSentence
                if !(is_single_syl_input
                    || (has_left_ctx && n <= bcfg.contextual_short_phrase_max_bytes)) =>
            {
                closure_weight
            }
            ScoringMode::ClosedSentence
            | ScoringMode::OpenContextual
            | ScoringMode::BeamPrefixGuidance => 0.0,
        }
    };

    for pos in start_pos..=n {
        if cancel.is_some_and(BeamCancelToken::is_cancelled) {
            return empty_out();
        }
        if buckets[pos].is_empty() || !can_reach_end[pos] {
            continue;
        }

        // Exact BPE Marginalization: merge distinct tokenizations spelling the exact same string!
        let mut merged_map: HashMap<String, BeamHyp> = HashMap::with_capacity(buckets[pos].len());
        for hyp in std::mem::take(&mut buckets[pos]) {
            if let Some(existing) = merged_map.get_mut(&hyp.text) {
                let new_total_prob = logaddexp(existing.total_score(), hyp.total_score());
                if hyp.best_path_total > existing.best_path_total {
                    existing.parent_kv = hyp.parent_kv;
                    existing.pending_token = hyp.pending_token;
                    existing.channel_cost = hyp.channel_cost;
                    existing.best_path_total = hyp.best_path_total;
                    existing.is_exact = hyp.is_exact;
                    existing.last_was_english = hyp.last_was_english;
                    existing.spike1 = hyp.spike1;
                    existing.src_pos = hyp.src_pos;
                }
                existing.lm_lp = new_total_prob - existing.channel_cost;
            } else {
                merged_map.insert(hyp.text.clone(), hyp);
            }
        }
        let mut active: Vec<BeamHyp> = merged_map.into_values().collect();
        active.sort_by(|a, b| {
            b.total_score()
                .total_cmp(&a.total_score())
                .then_with(|| a.text.cmp(&b.text))
        });
        // Dynamic entropy-gated early funnel: widen to `max_early_beam` inside an explicit rescue
        // `wide_beam_window` OR when early positions (`pos <= early_limit`) genuinely exhibit tight
        // ambiguity across the top `beam_width` hypotheses (`score[0] - score[beam_width-1] <
        // early_funnel_tight_spread`). Clear openings stay at `beam_width` with
        // `late_prune_margin`, cutting wasted GPU work on unambiguous prefixes.
        let early_limit = (n / 4).clamp(6, 8);
        let in_wide_window = wide_beam_window.is_some_and(|(lo, hi)| pos >= lo && pos <= hi);
        let early_ambiguous = in_wide_window
            || (pos <= early_limit
                && active.len() > beam_width
                && (active[0].total_score() - active[beam_width - 1].total_score())
                    < bcfg.early_funnel_tight_spread);
        let in_early_funnel = !is_pinyin_conditioned && pos < n && early_ambiguous;
        let pos_beam_cap = if in_early_funnel {
            (beam_width * bcfg.early_funnel_multiplier).min(bcfg.max_early_beam.max(beam_width))
        } else {
            beam_width
        };
        active.truncate(pos_beam_cap);
        if pos < n && active.len() > 2 {
            let best_active = active[0].total_score();
            let prune_margin = if in_early_funnel {
                bcfg.early_prune_margin
            } else {
                bcfg.late_prune_margin
            };
            active.retain(|h| h.total_score() >= best_active - prune_margin);
        }

        if let Some(ref mut snap) = next_saved_outgoing {
            for hyp in &active {
                if hyp.src_pos < snap.len() {
                    snap[hyp.src_pos].push((pos, hyp.clone()));
                }
            }
        }

        if pos == n {
            if cancel.is_some_and(BeamCancelToken::is_cancelled) {
                return empty_out();
            }
            let need_closure =
                eff_closure_weight > 0.0 && !closure_token_ids.is_empty() && !active.is_empty();
            if need_closure {
                apply_closure_bonus(
                    backend,
                    &root_kv,
                    &mut active,
                    closure_token_ids,
                    eff_closure_weight,
                    lora_scales,
                );
                active.sort_by(|a, b| {
                    b.total_score()
                        .total_cmp(&a.total_score())
                        .then_with(|| a.text.cmp(&b.text))
                });
            }
            if let (Some(cache), Some(snap)) = (beam_cache, next_saved_outgoing.as_ref())
                && (full_is_canonical
                    || !cache.full_is_canonical
                    || !raw_input.starts_with(&cache.raw_input))
            {
                cache.left_context.clear();
                cache.left_context.push_str(left_context);
                cache.app_bundle_id.clear();
                cache.app_bundle_id.push_str(app_bundle_id);
                cache.scheme = scheme;
                cache.fuzzy = fuzzy;
                cache.pangu_spacing = pangu_spacing;
                cache.full_is_canonical = full_is_canonical;
                cache.beam_width = beam_width;
                cache.raw_input.clear();
                cache.raw_input.push_str(raw_input);
                cache.dyn_spans = current_dyn_spans;
                cache.saved_outgoing = snap.clone();
                cache.saved_root_kv = Some(root_kv.clone());
                cache.enforce_byte_budget();
            }
            let top_spike1 = active
                .first()
                .map_or(SurprisalSpike::default(), |h| h.spike1);
            let mut out: Vec<NeuralBeamCandidate> = active
                .into_iter()
                .map(|h| NeuralBeamCandidate {
                    score: h.total_score(),
                    text: h.text,
                    lm_log_prob: h.lm_lp,
                    channel_cost: h.channel_cost,
                    is_exact: h.is_exact,
                    consumed_bytes: n,
                })
                .collect();
            apply_left_context_cache_bonus(left_context, &mut out);
            apply_pronoun_symmetry(left_context, &mut out);
            return SingleDecodeOut {
                cands: out,
                top_spike1,
                saved_outgoing: if capture_snapshot {
                    next_saved_outgoing
                } else {
                    None
                },
                saved_root_kv: if capture_snapshot {
                    Some(root_kv)
                } else {
                    None
                },
            };
        }

        if raw_bytes[pos] == b'\'' {
            for mut hyp in active {
                hyp.src_pos = pos;
                buckets[pos + 1].push(hyp);
            }
            continue;
        }

        let next_edges: &[TokenEdge] = &token_edges[pos];
        let next_dyn: &[(usize, usize)] = &dyn_by_start[pos];
        if next_edges.is_empty() && next_dyn.is_empty() {
            continue;
        }

        let mut allowed_ids: Vec<u32> = next_edges
            .iter()
            .filter(|e| can_reach_end[e.end])
            .map(|e| e.token_id)
            .chain(
                next_dyn
                    .iter()
                    .filter(|&&(end, _)| can_reach_end[end])
                    .map(|&(_, ent_idx)| dynamic_entities[ent_idx].token_ids[0]),
            )
            .collect();
        allowed_ids.sort_unstable();
        allowed_ids.dedup();
        if allowed_ids.is_empty() {
            continue;
        }
        let m_allowed = allowed_ids.len();
        let id_to_slot: HashMap<u32, usize> = allowed_ids
            .iter()
            .enumerate()
            .map(|(slot, &tid)| (tid, slot))
            .collect();

        // Advance ALL surviving beams at `pos` in ONE single `[B, 1]` Metal GPU forward pass
        // regardless of heterogeneous `parent_kv.seq_len`!
        let parents: Vec<&BeamKvHandle> = active
            .iter()
            .map(|h| h.parent_kv.as_ref().unwrap_or(&root_kv))
            .collect();
        let step_toks: Vec<u32> = active.iter().map(|h| h.pending_token).collect();

        let Some((lps_flat, child_kvs)) =
            backend.step_beams_gather_lps(&parents, &step_toks, &allowed_ids, lora_scales)
        else {
            continue;
        };

        for (b_idx, new_kv) in child_kvs.into_iter().enumerate() {
            let parent = &active[b_idx];
            let row_slice = &lps_flat[b_idx * m_allowed..(b_idx + 1) * m_allowed];

            let mut best_edge_delta = f32::NEG_INFINITY;
            for edge in next_edges {
                if !can_reach_end[edge.end] {
                    continue;
                }
                if let Some(&slot) = id_to_slot.get(&edge.token_id) {
                    best_edge_delta = best_edge_delta.max(row_slice[slot] + edge.channel_cost);
                }
            }
            let edge_floor = best_edge_delta - bcfg.step_edge_margin;

            for edge in next_edges {
                if !can_reach_end[edge.end] {
                    continue;
                }
                let Some(&slot) = id_to_slot.get(&edge.token_id) else {
                    continue;
                };
                let step_lp0 = row_slice[slot];
                if step_lp0 + edge.channel_cost < edge_floor {
                    continue;
                }
                let span_lower = &lower_input[pos..edge.end];
                let (next_kv, pending_token, step_lp) = if edge.is_english
                    && let Some((_, mtids)) = pinyin_index.lookup_en_multi(span_lower)
                    && mtids.len() >= 2
                    && let Some((mkv, last_tid, full_lp)) =
                        advance_en_multi(backend, &new_kv, mtids, step_lp0, lora_scales)
                {
                    (mkv, last_tid, full_lp)
                } else {
                    (new_kv.clone(), edge.token_id, step_lp0)
                };
                // Penalize phantom English-to-English word splits when the user typed contiguous
                // lowercase letters without pressing Space (`vs` + `code` vs `VSCode`, `clip` +
                // `py` vs `Clippy`, `cop` + `il` + `ot` vs `Copilot`, `Swift` + `UI` vs `SwiftUI`).
                let en_split_pen = if parent.last_was_english && edge.is_english {
                    channel_cfg.english_split_penalty
                } else {
                    0.0
                };
                let new_lm_lp = parent.lm_lp + step_lp;
                let new_chan = parent.channel_cost + edge.channel_cost + en_split_pen;
                let new_tot = new_lm_lp + new_chan;
                let text = append_token_surface(
                    &parent.text,
                    pinyin_index.token_str(edge.token_id),
                    edge.is_english,
                    pangu_spacing,
                    span_lower,
                    pinyin_index,
                );
                let step_surprisal = -(step_lp + edge.channel_cost + en_split_pen);
                let spike1 = if edge.is_english {
                    parent.spike1
                } else {
                    parent.with_recorded_step(step_surprisal, pos, edge.end)
                };
                buckets[edge.end].push(BeamHyp {
                    text,
                    parent_kv: Some(next_kv),
                    pending_token,
                    lm_lp: new_lm_lp,
                    channel_cost: new_chan,
                    best_path_total: new_tot,
                    is_exact: parent.is_exact && edge.is_exact,
                    last_was_english: edge.is_english,
                    spike1,
                    src_pos: pos,
                });
            }

            // Expand dynamically matched personal/session entities from `pos` with full multi-token
            // KV-Cache advancement so subsequent tokens condition accurately on the entity.
            for &(end, ent_idx) in next_dyn {
                if !can_reach_end[end] {
                    continue;
                }
                let ent = &dynamic_entities[ent_idx];
                let Some(&slot) = id_to_slot.get(&ent.token_ids[0]) else {
                    continue;
                };
                let step_lp0 = row_slice[slot];
                let (next_kv, pending_token, step_lp) = if ent.token_ids.len() >= 2
                    && let Some((mkv, last_tid, full_lp)) =
                        advance_en_multi(backend, &new_kv, &ent.token_ids, step_lp0, lora_scales)
                {
                    (mkv, last_tid, full_lp)
                } else {
                    (new_kv.clone(), ent.token_ids[0], step_lp0)
                };
                let new_lm_lp = parent.lm_lp + step_lp;
                let new_chan = parent.channel_cost + ent.bonus;
                let new_tot = new_lm_lp + new_chan;
                let text = append_dynamic_entity_surface(&parent.text, &ent.surface, pangu_spacing);
                buckets[end].push(BeamHyp {
                    text,
                    parent_kv: Some(next_kv),
                    pending_token,
                    lm_lp: new_lm_lp,
                    channel_cost: new_chan,
                    best_path_total: new_tot,
                    is_exact: parent.is_exact,
                    last_was_english: ent.is_ascii,
                    spike1: parent.spike1,
                    src_pos: pos,
                });
            }
        }
    }

    // Fallback for curated English/tech prefix completions (`chatg -> ChatGPT`, `kubern ->
    // Kubernetes`) when no full-span Pinyin parse reached `n`.
    if let Some(comp) = pinyin_index.complete_en_prefix(lower_input) {
        return SingleDecodeOut {
            cands: vec![NeuralBeamCandidate {
                text: comp.to_string(),
                score: -1.0,
                lm_log_prob: -1.0,
                channel_cost: 0.0,
                is_exact: true,
                consumed_bytes: n,
            }],
            top_spike1: SurprisalSpike::default(),
            saved_outgoing: None,
            saved_root_kv: None,
        };
    }

    empty_out()
}

fn is_obvious_traditional_char(c: char) -> bool {
    matches!(
        c,
        '這' | '個'
            | '來'
            | '時'
            | '說'
            | '為'
            | '會'
            | '沒'
            | '過'
            | '點'
            | '長'
            | '經'
            | '進'
            | '開'
            | '關'
            | '學'
            | '機'
            | '體'
            | '國'
            | '發'
            | '動'
            | '對'
            | '當'
            | '還'
            | '從'
            | '與'
            | '樣'
            | '們'
    )
}

fn apply_closure_bonus(
    backend: BeamLmBackend<'_>,
    root_kv: &BeamKvHandle,
    active: &mut [BeamHyp],
    closure_token_ids: &[u32],
    closure_weight: f32,
    lora_scales: &[f32],
) {
    let m = closure_token_ids.len();
    let parents: Vec<&BeamKvHandle> = active
        .iter()
        .map(|h| h.parent_kv.as_ref().unwrap_or(root_kv))
        .collect();
    let step_toks: Vec<u32> = active.iter().map(|h| h.pending_token).collect();
    let Some(lps_flat) =
        backend.step_beams_gather_lps_no_kv(&parents, &step_toks, closure_token_ids, lora_scales)
    else {
        return;
    };
    for (b_idx, hyp) in active.iter_mut().enumerate() {
        let p_slice = &lps_flat[b_idx * m..(b_idx + 1) * m];
        let max_lp = p_slice.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        if max_lp.is_finite() {
            let sum_exp: f32 = p_slice.iter().map(|&x| (x - max_lp).exp()).sum();
            let closure_lp = (max_lp + sum_exp.max(1e-12).ln()).clamp(-9.5, 0.0);
            hyp.lm_lp += closure_weight * closure_lp;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_cand(text: &str, score: f32, is_exact: bool) -> NeuralBeamCandidate {
        NeuralBeamCandidate {
            text: text.to_string(),
            score,
            lm_log_prob: score,
            channel_cost: 0.0,
            is_exact,
            consumed_bytes: 4,
        }
    }

    #[test]
    fn test_left_context_cache_bonus_promotes_repeated_entity() {
        let mut cands = vec![mk_cand("演或", -5.0, true), mk_cand("演活", -5.8, true)];
        apply_left_context_cache_bonus("她把这个角色演活了，观众觉得她真的", &mut cands);
        assert_eq!(cands[0].text, "演活");

        let mut single = vec![mk_cand("哼", -4.0, true), mk_cand("衡", -4.6, true)];
        apply_left_context_cache_bonus(
            "，可以从两个方面来衡量：，纵向效益衡量和横向效益",
            &mut single,
        );
        assert_eq!(single[0].text, "衡");
    }

    #[test]
    fn test_left_context_cache_bonus_ignores_function_bigrams_and_inexact() {
        let mut cands = vec![mk_cand("他的", -5.0, true), mk_cand("是的", -5.5, true)];
        apply_left_context_cache_bonus("这是他的书，是的", &mut cands);
        // Function-word bigrams (`是的`, `他的`) are filtered out, so order stays unchanged.
        assert_eq!(cands[0].text, "他的");

        let mut inexact = vec![mk_cand("演或", -5.0, true), mk_cand("演活", -5.5, false)];
        apply_left_context_cache_bonus("演活了", &mut inexact);
        assert_eq!(inexact[0].text, "演或");
    }

    #[test]
    fn test_pronoun_symmetry_ignores_speaker_tag_and_preserves_female_speaker_context() {
        let mut cands = vec![
            mk_cand("现在每天围着她转", -10.0, true),
            mk_cand("现在每天围着他转", -10.4, true),
        ];
        apply_pronoun_symmetry("女：哪有时间啊?给我那宝贝孙子买奶粉去，", &mut cands);
        assert_eq!(cands[0].text, "现在每天围着他转");

        let mut cands2 = vec![
            mk_cand("我一直想同她和好", -10.0, true),
            mk_cand("我一直想同他和好", -10.4, true),
        ];
        apply_pronoun_symmetry(
            "男：你跟你同屋的关系怎么样? 女：自打那次吵完架后，",
            &mut cands2,
        );
        assert_eq!(cands2[0].text, "我一直想同她和好");
    }

    #[test]
    fn test_session_entity_bonus_promotes_recently_committed_entity() {
        let mut cands = vec![
            mk_cand("中天正今天开会", -12.0, true),
            mk_cand("钟天正今天开会", -12.9, true),
        ];
        apply_session_entity_bonus(&["钟天正".to_string()], &mut cands);
        assert_eq!(cands[0].text, "钟天正今天开会");
    }
}
