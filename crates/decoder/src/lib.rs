//! Joint dual-track lattice decoder (Pinyin + Fuzzy + Typo + English Code-Switching)
//! with Beam Search, step-by-step prefix word candidates, `NeuralReranker` hook,
//! and 60ms Anti-Jitter Freeze Window.

#![forbid(unsafe_code)]

mod linguistics;

use std::collections::HashMap;

use chime_lexicon::{Lexicon, UserStore, WordEntry};
use chime_phonetics::{
    CodeSwitchSignal, FuzzyConfig, ShuangpinScheme, SyllableId, TouchKeyHint, classify_code_switch,
    expand_shuangpin_initial, expand_shuangpin_pair, generate_touch_typo_variants,
    generate_typo_variants, lookup_syllable,
};
use serde::{Deserialize, Serialize};
use smallvec::SmallVec;

pub use crate::linguistics::{
    apply_anti_jitter_freeze_window, apply_unmarked_pronoun_symmetry,
    promote_top_completion_into_bar,
};
use crate::linguistics::{
    combine_beam_kind, compute_canonical_boundary_masks, cross_boundary_compound_chars,
    expand_fuzzy_prefix_queries, extract_context_anchors, extract_greedy_syllables,
    format_corrected_english_surface, has_explicit_feminine_antecedent, has_feminine_or_neuter_cue,
    is_grammatical_affix, is_transparent_particle, matches_expected_clause_prefix,
    merge_match_kind, promote_or_synthesize_pronoun_twin, prosodic_clitic_cohesion,
    select_neural_checkpoints, starts_with_tech_acronym_plus_pinyin, syntactic_transition_penalty,
};

/// Provenance of a decoded candidate span, used for UI hints (e.g. subtle typo underline).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum MatchKind {
    /// Exact Pinyin, Shuangpin, or English match.
    Exact,
    /// Matched via enabled fuzzy Pinyin equivalence.
    Fuzzy,
    /// Matched via initial-letter abbreviation skeleton (`zgr` -> `中国人`).
    Abbreviation,
    /// Recovered via QWERTY spatial neighbor or transposition typo correction.
    TypoCorrected,
    /// Modeless English / raw code pass-through.
    CodeSwitch,
    /// Prefix verse, idiom, proverb, or English auto-completion (`tianshengwocai` ->
    /// `天生我材必有用`).
    Completion,
    /// Offline Unicode Emoji or Kaomoji suggestion (never steals `#1`, never pollutes LM context).
    Emoji,
}

/// Decoded candidate returned to the UI layer.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Candidate {
    /// Rendered surface string (with Pangu spacing applied when configured).
    pub text: String,
    /// Total log-score (higher is better).
    pub score: f32,
    /// Dominant match kind across the candidate's spans.
    pub kind: MatchKind,
    /// Byte length of the raw input consumed by this candidate (`< raw_input.len()` for partial
    /// prefix selection).
    pub consumed_bytes: usize,
}

/// Request context supplied on every keystroke decode.
#[derive(Debug, Clone)]
pub struct DecodeContext<'a> {
    /// Left surrounding text before the cursor (up to ~64 chars for prefix KV-cache / bigram).
    pub left_context: &'a str,
    /// Active `macOS` host application bundle identifier (e.g. `com.microsoft.VSCode`).
    pub app_bundle_id: &'a str,
    /// Active keyboard scheme (Full Pinyin or Shuangpin).
    pub scheme: ShuangpinScheme,
    /// Fuzzy Pinyin configuration.
    pub fuzzy: FuzzyConfig,
    /// Whether to insert Pangu half-width spaces at Chinese-English boundaries.
    pub pangu_spacing: bool,
    /// Treat leading uppercase input (`Hello`, `Mac`) as direct English input.
    pub uppercase_triggers_english: bool,
    /// Automatically recover misspelled English words in standalone and mixed-language spans.
    pub english_auto_correct: bool,
    /// Current UNIX timestamp in seconds (for user habit decay).
    pub now_epoch_secs: u64,
    /// Optional per-keystroke 2D touch-zone neighbor hints (`touch_hints.len() == raw_input.len()`
    /// when supplied by a mobile touchscreen keyboard; empty on hardware keyboards).
    pub touch_hints: &'a [TouchKeyHint],
}

impl Default for DecodeContext<'_> {
    fn default() -> Self {
        Self {
            left_context: "",
            app_bundle_id: "",
            scheme: ShuangpinScheme::Full,
            fuzzy: FuzzyConfig::default(),
            pangu_spacing: true,
            uppercase_triggers_english: true,
            english_auto_correct: true,
            now_epoch_secs: 0,
            touch_hints: &[],
        }
    }
}

/// Pluggable Stage-2 neural language model reranker (`SafetensorsReranker` or `macOS` 15 `CoreML
/// MLState`).
pub trait NeuralReranker: std::fmt::Debug + Send + Sync {
    /// Scores a batch of complete candidate surface texts given immutable `left_context` and
    /// `app_bundle_id`. Returns one additive log-likelihood score per candidate.
    fn score_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32>;

    /// Scores open mid-sentence beam prefixes (disabling right-boundary punctuation closure) to
    /// guide long-sentence beam search without early homophone collapse.
    fn score_open_prefix_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        let _ = (left_context, app_bundle_id);
        vec![0.0; candidates.len()]
    }

    /// Scores mid-sentence contextual single-syllable or OOV stepwise continuations without
    /// right-boundary punctuation closure while keeping full contextual weight.
    fn score_contextual_open_batch(
        &self,
        left_context: &str,
        app_bundle_id: &str,
        candidates: &[Candidate],
    ) -> Vec<f32> {
        self.score_open_prefix_batch(left_context, app_bundle_id, candidates)
    }

    /// Returns `true` if [`Self::score_batch`] actively reranks completed candidates during
    /// [`LatticeDecoder::decode_with_context`]. Prefix-only adapters (when Stage-2 runs
    /// asynchronously in the caller) should return `false` so incremental prefix caching stays
    /// enabled and the full 20-candidate overflow pool is preserved.
    fn supports_final_rerank(&self) -> bool {
        true
    }
}

#[derive(Debug, Clone)]
struct LatticeEdge {
    end: usize,
    surface: String,
    score: f32,
    kind: MatchKind,
    is_english: bool,
}

#[derive(Debug, Clone)]
struct BeamState {
    text: String,
    last_is_english: bool,
    score: f32,
    kind: MatchKind,
    edge_count: u8,
    max_word_chars: u8,
    has_bigram_link: bool,
}

/// Compact `Copy` DAG node for zero-allocation beam search. Strings are only materialized for the
/// top-K neural checkpoint prefixes and final terminal beams.
#[derive(Debug, Clone, Copy)]
struct BeamNode {
    parent: u32,
    edge_start: u16,
    edge_idx: u16,
    prev_content_node: u32,
    last_word_node: u32,
    last_is_english: bool,
    score: f32,
    kind: MatchKind,
    edge_count: u8,
    max_word_chars: u8,
    has_bigram_link: bool,
    char_count: u16,
    text_hash: u64,
    prev1_hash: u64,
    prev2_hash: u64,
    head2_hash: u64,
}

const FNV_OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
const FNV_PRIME: u64 = 0x0000_0100_0000_01b3;

#[inline]
const fn fnv1a_char(mut hash: u64, ch: char) -> u64 {
    let code = ch as u32;
    hash ^= (code & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash ^= ((code >> 8) & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash ^= ((code >> 16) & 0xff) as u64;
    hash = hash.wrapping_mul(FNV_PRIME);
    hash
}

#[inline]
const fn fnv1a_byte(mut hash: u64, byte: u8) -> u64 {
    hash ^= byte as u64;
    hash.wrapping_mul(FNV_PRIME)
}

#[inline]
const fn fnv1a_u32(mut hash: u64, val: u32) -> u64 {
    let bytes = val.to_le_bytes();
    hash = fnv1a_byte(hash, bytes[0]);
    hash = fnv1a_byte(hash, bytes[1]);
    hash = fnv1a_byte(hash, bytes[2]);
    fnv1a_byte(hash, bytes[3])
}

#[inline]
const fn fnv1a_u64(mut hash: u64, val: u64) -> u64 {
    let bytes = val.to_le_bytes();
    hash = fnv1a_byte(hash, bytes[0]);
    hash = fnv1a_byte(hash, bytes[1]);
    hash = fnv1a_byte(hash, bytes[2]);
    hash = fnv1a_byte(hash, bytes[3]);
    hash = fnv1a_byte(hash, bytes[4]);
    hash = fnv1a_byte(hash, bytes[5]);
    hash = fnv1a_byte(hash, bytes[6]);
    fnv1a_byte(hash, bytes[7])
}

#[inline]
fn extend_touch_hint_fp(mut hash: u64, pos: usize, hint: &TouchKeyHint) -> u64 {
    hash = fnv1a_u64(hash, u64::try_from(pos).unwrap_or(u64::MAX));
    hash = fnv1a_u32(
        hash,
        u32::try_from(hint.neighbors.len()).unwrap_or(u32::MAX),
    );
    for alt in &hint.neighbors {
        hash = fnv1a_byte(hash, alt.key.to_ascii_lowercase());
        let cost_bits = if alt.cost.is_nan() {
            u32::MAX
        } else if alt.cost == 0.0 {
            0
        } else {
            alt.cost.to_bits()
        };
        hash = fnv1a_u32(hash, cost_bits);
    }
    hash
}

/// Computes cumulative FNV-1a prefix fingerprints (`fps[k]` = fingerprint of positions `0..k`)
/// aligned to `input_len`. When `hints.len() != input_len`, every position hashes as an empty hint
/// to match [`LatticeDecoder::build_syllable_spans`].
fn compute_touch_hint_prefix_fps(hints: &[TouchKeyHint], input_len: usize) -> Vec<u64> {
    let mut fps = Vec::with_capacity(input_len + 1);
    let mut h = FNV_OFFSET_BASIS;
    fps.push(h);
    if hints.len() == input_len {
        for (pos, hint) in hints.iter().enumerate() {
            h = extend_touch_hint_fp(h, pos, hint);
            fps.push(h);
        }
    } else {
        let empty = TouchKeyHint::default();
        for pos in 0..input_len {
            h = extend_touch_hint_fp(h, pos, &empty);
            fps.push(h);
        }
    }
    fps
}

/// Session-scoped incremental lattice & beam cache for monotonic keystroke appending.
#[derive(Debug, Default, Clone)]
pub struct IncrementalDecodeCache {
    raw_input: String,
    left_context: String,
    app_bundle_id: String,
    scheme: ShuangpinScheme,
    fuzzy: FuzzyConfig,
    pangu_spacing: bool,
    english_auto_correct: bool,
    full_is_canonical: bool,
    touch_hints_prefix_fp: Vec<u64>,
    last_reuse_until: usize,
    node_count_before_pos: Vec<usize>,
    edges_by_start: Vec<Vec<LatticeEdge>>,
    nodes: Vec<BeamNode>,
    beams: Vec<Vec<u32>>,
}

impl IncrementalDecodeCache {
    /// Clears all cached lattice edges and beam states (e.g. on session commit or reset).
    pub fn clear(&mut self) {
        self.raw_input.clear();
        self.touch_hints_prefix_fp.clear();
        self.last_reuse_until = 0;
        self.node_count_before_pos.clear();
        self.edges_by_start.clear();
        self.nodes.clear();
        self.beams.clear();
    }

    /// Returns the prefix byte offset reused from cached lattice/beam state on the most recent
    /// [`LatticeDecoder::decode_incremental`] call (`0` indicates a full recomputation).
    #[must_use]
    pub const fn last_reuse_until(&self) -> usize {
        self.last_reuse_until
    }
}

/// Stage-1 + optional synchronous Stage-2 decoder over raw preedit keystrokes.
#[derive(Debug, Default)]
pub struct LatticeDecoder {
    reranker: Option<Box<dyn NeuralReranker>>,
}

impl LatticeDecoder {
    /// Creates a new lattice decoder without an attached synchronous neural reranker.
    #[must_use]
    pub fn new() -> Self {
        Self { reranker: None }
    }

    /// Attaches a synchronous Stage-2 neural reranker.
    #[must_use]
    pub fn with_reranker(mut self, reranker: Box<dyn NeuralReranker>) -> Self {
        self.reranker = Some(reranker);
        self
    }

    /// Updates or clears the attached neural reranker in place.
    pub fn set_reranker(&mut self, reranker: Option<Box<dyn NeuralReranker>>) {
        self.reranker = reranker;
    }

    /// Decodes `raw_input` into ranked full-sentence candidates followed by step-by-step prefix
    /// word candidates.
    #[must_use]
    pub fn decode(
        &self,
        raw_input: &str,
        lexicon: &Lexicon,
        user_store: &UserStore,
        ctx: &DecodeContext<'_>,
    ) -> Vec<Candidate> {
        let mut scratch = IncrementalDecodeCache::default();
        self.decode_incremental(raw_input, lexicon, user_store, ctx, &mut scratch)
    }

    /// Incrementally decodes `raw_input`, reusing prefix lattice edges and zero-copy beam nodes
    /// from `cache` when the user monotonically appends keystrokes to a long sentence.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn decode_incremental(
        &self,
        raw_input: &str,
        lexicon: &Lexicon,
        user_store: &UserStore,
        ctx: &DecodeContext<'_>,
        cache: &mut IncrementalDecodeCache,
    ) -> Vec<Candidate> {
        if raw_input.is_empty() {
            cache.clear();
            return Vec::new();
        }

        let is_ms_shuangpin_ing =
            ctx.scheme == ShuangpinScheme::Microsoft && raw_input.contains(';');
        let starts_upper_english =
            ctx.uppercase_triggers_english && raw_input.as_bytes()[0].is_ascii_uppercase();
        if !is_ms_shuangpin_ing
            && (starts_upper_english
                || classify_code_switch(raw_input) == CodeSwitchSignal::HardRawCode)
        {
            cache.clear();
            let mut out = vec![Candidate {
                text: raw_input.to_string(),
                score: 0.0,
                kind: MatchKind::CodeSwitch,
                consumed_bytes: raw_input.len(),
            }];
            if raw_input.len() >= 2 && raw_input.bytes().all(|b| b.is_ascii_alphabetic()) {
                let lower_q = raw_input.to_ascii_lowercase();
                let mut added_comp = false;
                for comp in lexicon.complete_english_prefix(&lower_q, 3) {
                    if comp.surface != raw_input
                        && (comp.is_tech_term || comp.log_prob > -4.5)
                        && !out.iter().any(|c| c.text == comp.surface)
                    {
                        out.push(Candidate {
                            text: comp.surface,
                            score: comp.log_prob,
                            kind: MatchKind::Completion,
                            consumed_bytes: raw_input.len(),
                        });
                        added_comp = true;
                    }
                }
                if ctx.english_auto_correct
                    && !added_comp
                    && (3..=18).contains(&raw_input.len())
                    && !raw_input[1..].bytes().any(|b| b.is_ascii_uppercase())
                    && !lexicon.is_known_valid_english(&lower_q)
                {
                    for (idx_c, (corr, r_score, _)) in lexicon
                        .correct_english_word(&lower_q, 2)
                        .into_iter()
                        .enumerate()
                    {
                        let surf = format_corrected_english_surface(raw_input, &corr.surface);
                        if surf != raw_input && !out.iter().any(|c| c.text == surf) {
                            let cand = Candidate {
                                text: surf,
                                score: if idx_c == 0 { 0.50 } else { r_score },
                                kind: MatchKind::TypoCorrected,
                                consumed_bytes: raw_input.len(),
                            };
                            if idx_c == 0 {
                                out.insert(0, cand);
                            } else {
                                out.push(cand);
                            }
                        }
                    }
                }
            }
            return out;
        }

        let is_dev_app = UserStore::is_developer_app(ctx.app_bundle_id);
        let n = raw_input.len();
        let lower_all = raw_input.to_ascii_lowercase();
        let full_is_canonical =
            ctx.scheme == ShuangpinScheme::Full && chime_phonetics::can_segment_exact(&lower_all);
        // When typing a long Chinese sentence (`n >= 9`), half of all keystrokes temporarily end
        // with an unfinished 1..5-byte syllable prefix (`...gongyuanz`, `...jintia`, `...zhon`)
        // right after a 100% canonical Pinyin prefix. Treating that mid-syllable state as
        // `effectively_canonical` keeps `IncrementalDecodeCache` hot across every keystroke and
        // avoids launching ~2,500 bogus typo spans + ~200 English spellchecks across bytes 0..n!
        let effectively_canonical = full_is_canonical
            || (ctx.scheme == ShuangpinScheme::Full && is_mid_syllable_canonical_long(&lower_all));

        // Reuse prefix lattice edges & beam states when monotonically appending to a cached long
        // sentence with identical context/settings and matching 2D touch-hint prefix fingerprint!
        // Another key can change admissible Shuangpin abbreviations at the very start.
        let has_final_reranker = self
            .reranker
            .as_ref()
            .is_some_and(|r| r.supports_final_rerank());
        let touch_fps = compute_touch_hint_prefix_fps(ctx.touch_hints, n);
        let cached_len = cache.raw_input.len();
        let touch_prefix_matches = cache
            .touch_hints_prefix_fp
            .get(cached_len)
            .zip(touch_fps.get(cached_len))
            .is_some_and(|(cached_fp, cur_fp)| cached_fp == cur_fp);
        let can_reuse = ctx.scheme == ShuangpinScheme::Full
            && !has_final_reranker
            && !cache.raw_input.is_empty()
            && raw_input.len() > cached_len
            && raw_input.starts_with(&cache.raw_input)
            && touch_prefix_matches
            && cache.left_context == ctx.left_context
            && cache.app_bundle_id == ctx.app_bundle_id
            && cache.scheme == ctx.scheme
            && cache.fuzzy == ctx.fuzzy
            && cache.pangu_spacing == ctx.pangu_spacing
            && cache.english_auto_correct == ctx.english_auto_correct
            && cache.full_is_canonical == effectively_canonical
            && cached_len > 18;

        let reuse_until = if can_reuse {
            cached_len.saturating_sub(18)
        } else {
            0
        };

        let mut edges_by_start = if reuse_until > 0 {
            let mut prev = std::mem::take(&mut cache.edges_by_start);
            prev.truncate(reuse_until);
            prev.resize_with(n, Vec::new);
            self.build_edges_from(
                raw_input,
                &lower_all,
                effectively_canonical,
                reuse_until,
                lexicon,
                user_store,
                ctx,
                is_dev_app,
                &mut prev,
            );
            prev
        } else {
            let mut fresh = vec![Vec::new(); n];
            self.build_edges_from(
                raw_input,
                &lower_all,
                effectively_canonical,
                0,
                lexicon,
                user_store,
                ctx,
                is_dev_app,
                &mut fresh,
            );
            fresh
        };

        let checkpoints = select_neural_checkpoints(n);
        let mut next_cp_idx = checkpoints.partition_point(|&cp| cp < reuse_until);

        let (seed_prev_content, seed_last_word) = extract_context_anchors(ctx.left_context);
        let (mut nodes, mut beams, mut node_count_before_pos) = if reuse_until > 0
            && cache.beams.len() > reuse_until
            && cache.node_count_before_pos.len() > reuse_until
        {
            let mut nodes = std::mem::take(&mut cache.nodes);
            let mut beams = std::mem::take(&mut cache.beams);
            let mut node_counts = std::mem::take(&mut cache.node_count_before_pos);
            let keep_nodes = node_counts[reuse_until].min(nodes.len());
            nodes.truncate(keep_nodes);
            beams.truncate(reuse_until + 1);
            beams.resize_with(n + 1, Vec::new);
            // Restore beam transitions created at `edge_start < reuse_until` whose span crosses
            // past `reuse_until` (e.g. a 12-byte 4-char phrase at `0..12` when `reuse_until = 2`).
            for (nid_usize, nd) in nodes.iter().enumerate().skip(1) {
                let es = usize::from(nd.edge_start);
                let ei = usize::from(nd.edge_idx);
                if es < reuse_until
                    && let Some(edge) = edges_by_start.get(es).and_then(|v| v.get(ei))
                    && edge.end > reuse_until
                    && edge.end <= n
                    && let Ok(nid) = u32::try_from(nid_usize)
                {
                    beams[edge.end].push(nid);
                }
            }
            node_counts.truncate(reuse_until + 1);
            node_counts.resize(n + 1, nodes.len());
            (nodes, beams, node_counts)
        } else {
            let mut nodes = Vec::with_capacity(n * 32 + 64);
            nodes.push(BeamNode {
                parent: u32::MAX,
                edge_start: u16::MAX,
                edge_idx: u16::MAX,
                prev_content_node: u32::MAX,
                last_word_node: u32::MAX,
                last_is_english: false,
                score: 0.0,
                kind: MatchKind::CodeSwitch,
                edge_count: 0,
                max_word_chars: 0,
                has_bigram_link: false,
                char_count: 0,
                text_hash: FNV_OFFSET_BASIS,
                prev1_hash: FNV_OFFSET_BASIS,
                prev2_hash: FNV_OFFSET_BASIS,
                head2_hash: FNV_OFFSET_BASIS,
            });
            let mut beams: Vec<Vec<u32>> = vec![Vec::new(); n + 1];
            beams[0].push(0);
            let node_counts = vec![1; n + 1];
            (nodes, beams, node_counts)
        };

        let mut prune_scratch = PruneScratch::with_capacity(40);
        for i in reuse_until..=n {
            node_count_before_pos[i] = nodes.len();
            if beams[i].is_empty() {
                continue;
            }
            if i > reuse_until {
                Self::prune_bucket_once(&mut beams[i], &nodes, 40, &mut prune_scratch);
            }
            if i == n {
                break;
            }
            if raw_input.as_bytes()[i] == b'\'' {
                let carried = beams[i].clone();
                beams[i + 1].extend_from_slice(&carried);
                continue;
            }

            // Margin-gated mid-sentence open-prefix neural beam guidance on long sentences:
            // skip GPU dispatch whenever Top-1 already leads Top-2 decisively (> 2.80 nats)!
            if let Some(&cp_target) = checkpoints.get(next_cp_idx)
                && i >= cp_target
                && !edges_by_start[i].is_empty()
            {
                let top0_score = nodes[beams[i][0] as usize].score;
                #[allow(clippy::cast_precision_loss)]
                let cur_rate = top0_score / (i.max(1) as f32);
                let has_better_span_ahead = ((i + 1)..=n.min(i + 6)).any(|j| {
                    #[allow(clippy::cast_precision_loss)]
                    let ahead_ok = !beams[j].is_empty()
                        && (!edges_by_start.get(j).is_none_or(Vec::is_empty) || j == n)
                        && (beams[j]
                            .iter()
                            .map(|&nid| nodes[nid as usize].score)
                            .fold(f32::NEG_INFINITY, f32::max)
                            / (j as f32))
                            > cur_rate + 0.05;
                    ahead_ok
                });
                if !has_better_span_ahead {
                    next_cp_idx += 1;
                    if let Some(reranker) = &self.reranker
                        && beams[i].len() >= 2
                    {
                        let take_k = beams[i].len().min(12);
                        let prefix_batch: Vec<Candidate> = beams[i][..take_k]
                            .iter()
                            .map(|&nid| {
                                let nd = nodes[nid as usize];
                                Candidate {
                                    text: materialize_node_text(
                                        nid,
                                        &nodes,
                                        &edges_by_start,
                                        ctx.pangu_spacing,
                                    ),
                                    score: nd.score,
                                    kind: nd.kind,
                                    consumed_bytes: i,
                                }
                            })
                            .collect();
                        let deltas = reranker.score_open_prefix_batch(
                            ctx.left_context,
                            ctx.app_bundle_id,
                            &prefix_batch,
                        );
                        if deltas.iter().any(|&d| d.abs() > 1e-4) {
                            let env_before = top0_score;
                            let min_delta = deltas.iter().copied().fold(0.0_f32, f32::min);
                            let mut env_after = f32::NEG_INFINITY;
                            for (&nid, delta) in beams[i][..take_k].iter().zip(deltas) {
                                let st = &mut nodes[nid as usize];
                                st.score += delta;
                                env_after = env_after.max(st.score);
                            }
                            let tail_shift = (min_delta - 0.35).min(-0.35);
                            for &nid in &beams[i][take_k..] {
                                nodes[nid as usize].score += tail_shift;
                            }
                            let drift = env_after - env_before;
                            if drift.is_finite() {
                                for &nid in &beams[i] {
                                    nodes[nid as usize].score -= drift;
                                }
                            }
                            beams[i].sort_by(|&a, &b| {
                                nodes[b as usize].score.total_cmp(&nodes[a as usize].score)
                            });
                        }
                    }
                }
            }

            let current_ids = beams[i].clone();
            let edge_start_u16 = u16::try_from(i).unwrap_or(u16::MAX);
            for (e_idx, edge) in edges_by_start[i].iter().enumerate() {
                let edge_idx_u16 = u16::try_from(e_idx).unwrap_or(u16::MAX);
                let is_utterance_end = edge.end == n;
                let edge_chars = u8::try_from(edge.surface.chars().count()).unwrap_or(u8::MAX);
                let edge_is_transparent = is_transparent_particle(&edge.surface);
                let edge_is_affix = is_grammatical_affix(&edge.surface);
                beams[edge.end].reserve(current_ids.len());
                let mut bg_cache: SmallVec<[(&str, f32); 16]> = SmallVec::new();
                let mut tg_cache: SmallVec<[(&str, &str, f32); 16]> = SmallVec::new();

                for &st_id in &current_ids {
                    let st = nodes[st_id as usize];
                    let last_word =
                        node_surface(st.last_word_node, &nodes, &edges_by_start, &seed_last_word);
                    let prev_content_word = node_surface(
                        st.prev_content_node,
                        &nodes,
                        &edges_by_start,
                        &seed_prev_content,
                    );
                    let needs_space = st.char_count > 0
                        && ctx.pangu_spacing
                        && (st.last_is_english != edge.is_english);

                    let mut h = st.text_hash;
                    let mut p1 = st.prev1_hash;
                    let mut p2 = st.prev2_hash;
                    let mut h2 = st.head2_hash;
                    let mut cc = st.char_count;
                    if needs_space {
                        p2 = p1;
                        p1 = h;
                        h = fnv1a_char(h, ' ');
                        cc = cc.saturating_add(1);
                        if cc <= 2 {
                            h2 = h;
                        }
                    }
                    for ch in edge.surface.chars() {
                        p2 = p1;
                        p1 = h;
                        h = fnv1a_char(h, ch);
                        cc = cc.saturating_add(1);
                        if cc <= 2 {
                            h2 = h;
                        }
                    }

                    let next_kind = if st.char_count == 0 {
                        edge.kind
                    } else {
                        combine_beam_kind(st.kind, edge.kind)
                    };
                    let last_is_transparent = is_transparent_particle(last_word);
                    let direct_bg = if let Some(&(_, cached)) =
                        bg_cache.iter().find(|&&(w, _)| w == last_word)
                    {
                        cached
                    } else {
                        let v = lexicon.bigram_bonus(last_word, &edge.surface)
                            + user_store.bigram_boost(last_word, &edge.surface);
                        if bg_cache.len() < 16 {
                            bg_cache.push((last_word, v));
                        }
                        v
                    };
                    let skip_bg = if last_is_transparent {
                        let v = if let Some(&(_, cached)) =
                            bg_cache.iter().find(|&&(w, _)| w == prev_content_word)
                        {
                            cached
                        } else {
                            let val = lexicon.bigram_bonus(prev_content_word, &edge.surface)
                                + user_store.bigram_boost(prev_content_word, &edge.surface);
                            if bg_cache.len() < 16 {
                                bg_cache.push((prev_content_word, val));
                            }
                            val
                        };
                        v * 0.9
                    } else {
                        0.0
                    };
                    let tg = if let Some(&(_, _, cached)) = tg_cache
                        .iter()
                        .find(|&&(p2, p1, _)| p2 == prev_content_word && p1 == last_word)
                    {
                        cached
                    } else {
                        let v = lexicon.trigram_bonus(prev_content_word, last_word, &edge.surface);
                        if tg_cache.len() < 16 {
                            tg_cache.push((prev_content_word, last_word, v));
                        }
                        v
                    };
                    let next_prev_content_node = if edge_is_transparent {
                        if last_is_transparent {
                            st.prev_content_node
                        } else {
                            st.last_word_node
                        }
                    } else if last_is_transparent {
                        st.prev_content_node
                    } else {
                        st.last_word_node
                    };

                    let clitic_bonus =
                        prosodic_clitic_cohesion(last_word, &edge.surface, st.kind, edge.kind);
                    let adjacent_en_split_pen = if st.last_is_english && edge.is_english {
                        // Never fracture one unbroken ASCII word into space-separated fragments
                        // (`Ch rome`, `act ion`, `mile stone`, `Ins ights`, GitHub #40).
                        -3.8
                    } else {
                        0.0
                    };
                    let boundary_cost = if clitic_bonus > 0.0 {
                        0.0
                    } else if edge_is_affix || is_grammatical_affix(last_word) {
                        0.08
                    } else {
                        0.40
                    };
                    let syntax_pen = syntactic_transition_penalty(
                        prev_content_word,
                        last_word,
                        &edge.surface,
                        edge.kind,
                        is_utterance_end,
                        n,
                    );

                    let linked_bigram = st.char_count > 0
                        && (direct_bg.max(skip_bg) > 0.10 || tg > 0.10 || clitic_bonus > 0.0);
                    let new_id = u32::try_from(nodes.len()).unwrap_or(u32::MAX);
                    nodes.push(BeamNode {
                        parent: st_id,
                        edge_start: edge_start_u16,
                        edge_idx: edge_idx_u16,
                        prev_content_node: next_prev_content_node,
                        last_word_node: new_id,
                        last_is_english: edge.is_english,
                        score: st.score + edge.score + direct_bg.max(skip_bg) + tg - boundary_cost
                            + clitic_bonus
                            + syntax_pen
                            + adjacent_en_split_pen,
                        kind: next_kind,
                        edge_count: st.edge_count.saturating_add(1),
                        max_word_chars: st.max_word_chars.max(edge_chars),
                        has_bigram_link: st.has_bigram_link || linked_bigram,
                        char_count: cc,
                        text_hash: h,
                        prev1_hash: p1,
                        prev2_hash: p2,
                        head2_hash: h2,
                    });
                    beams[edge.end].push(new_id);
                }
            }
        }

        let terminal_beams: Vec<BeamState> = beams[n]
            .iter()
            .map(|&nid| {
                let nd = nodes[nid as usize];
                BeamState {
                    text: materialize_node_text(nid, &nodes, &edges_by_start, ctx.pangu_spacing),
                    last_is_english: nd.last_is_english,
                    score: nd.score,
                    kind: nd.kind,
                    edge_count: nd.edge_count,
                    max_word_chars: nd.max_word_chars,
                    has_bigram_link: nd.has_bigram_link,
                }
            })
            .collect();

        let out = self.finalize_candidates(
            raw_input,
            &terminal_beams,
            &edges_by_start[0],
            lexicon,
            user_store,
            ctx,
        );

        // Persist cache for incremental appending on the next keystroke!
        if ctx.scheme == ShuangpinScheme::Full && !has_final_reranker && n >= 8 {
            cache.raw_input.clear();
            cache.raw_input.push_str(raw_input);
            cache.left_context.clear();
            cache.left_context.push_str(ctx.left_context);
            cache.app_bundle_id.clear();
            cache.app_bundle_id.push_str(ctx.app_bundle_id);
            cache.scheme = ctx.scheme;
            cache.fuzzy = ctx.fuzzy;
            cache.pangu_spacing = ctx.pangu_spacing;
            cache.english_auto_correct = ctx.english_auto_correct;
            cache.full_is_canonical = effectively_canonical;
            cache.touch_hints_prefix_fp = touch_fps;
            cache.last_reuse_until = reuse_until;
            cache.node_count_before_pos = node_count_before_pos;
            cache.edges_by_start = std::mem::take(&mut edges_by_start);
            cache.nodes = nodes;
            cache.beams = beams;
        } else {
            cache.clear();
        }

        out
    }

    #[allow(clippy::too_many_lines)]
    fn finalize_candidates(
        &self,
        raw_input: &str,
        terminal_beams: &[BeamState],
        leading_edges: &[LatticeEdge],
        lexicon: &Lexicon,
        user_store: &UserStore,
        ctx: &DecodeContext<'_>,
    ) -> Vec<Candidate> {
        let n = raw_input.len();
        let lower_all = raw_input.to_ascii_lowercase();
        let single_exact_syl = if ctx.scheme == ShuangpinScheme::Full && !raw_input.contains('\'') {
            ctx.fuzzy.lookup_exact(&lower_all)
        } else {
            None
        };
        let shuangpin_single_syls = if ctx.scheme != ShuangpinScheme::Full
            && lower_all.len() == 2
            && !raw_input.contains('\'')
        {
            let b = lower_all.as_bytes();
            expand_shuangpin_pair(ctx.scheme, b[0], b[1])
        } else {
            SmallVec::new()
        };
        let is_single_syllable_input =
            single_exact_syl.is_some() || !shuangpin_single_syls.is_empty();

        let best_single_exact_score = if is_single_syllable_input {
            terminal_beams
                .iter()
                .filter(|st| {
                    !st.last_is_english
                        && st.kind == MatchKind::Exact
                        && st.text.chars().count() == 1
                })
                .map(|st| st.score)
                .fold(f32::NEG_INFINITY, f32::max)
        } else {
            f32::NEG_INFINITY
        };
        let mut exact_single_rank = 0usize;

        let has_left_ctx = !ctx.left_context.trim().is_empty();
        let cross_boundary_map = if has_left_ctx {
            let lead_syl = single_exact_syl.or_else(|| {
                leading_edges
                    .iter()
                    .find(|e| {
                        !e.is_english
                            && e.surface.chars().count() == 1
                            && e.kind == MatchKind::Exact
                            && e.end <= lower_all.len()
                    })
                    .and_then(|e| ctx.fuzzy.lookup_exact(&lower_all[..e.end]))
            });
            lead_syl
                .map_or_default(|syl| cross_boundary_compound_chars(ctx.left_context, syl, lexicon))
        } else {
            HashMap::new()
        };

        let mut full_candidates: Vec<Candidate> = terminal_beams
            .iter()
            .filter(|st| {
                // Never split a valid single syllable (`gen`) into multi-char vowel fragments
                // (`g + en = 个嗯`) when no apostrophe `'` was typed!
                !(is_single_syllable_input && !st.last_is_english && st.text.chars().count() > 1)
            })
            .map(|st| {
                // Single-syllable inputs and single-edge full-span words (`st.edge_count <= 1`,
                // e.g. `nihao` -> `你好`) already received their safely clamped `user_bonus`
                // (`[-1.5, 2.2]`) on the lattice edge. Never apply `score_boost` a second time
                // here — double-applying an unclamped negative penalty caused a single rejection
                // to banish the rejected word out of all candidate pages (GitHub #49).
                // Multi-edge composed paths (`st.edge_count >= 2`) only receive a bounded delta.
                let user_delta =
                    if st.text.chars().count() == 1 || is_single_syllable_input || st.edge_count <= 1
                    {
                        0.0
                    } else {
                        user_store
                            .score_boost(
                                raw_input,
                                &st.text,
                                ctx.app_bundle_id,
                                ctx.now_epoch_secs,
                            )
                            .clamp(-1.25, 2.20)
                    };
                // Demote rare single characters (`哏`, `艮`, `揯`) below top everyday 2-character
                // words (`根据`, `根本`) ONLY when `left_context` is empty! With surrounding
                // context (`玉` + `gui`), all homophone single characters must enter Stage-2 on
                // equal footing so contextual cohesion (`玉` + `桂`) is never pre-handicapped!
                let is_exact_single = is_single_syllable_input
                    && !st.last_is_english
                    && st.kind == MatchKind::Exact
                    && st.text.chars().count() == 1;
                if is_exact_single {
                    exact_single_rank += 1;
                }
                let rare_single_pen = if !has_left_ctx
                    && is_exact_single
                    && exact_single_rank > 2
                    && st.score < -4.35_f32.min(best_single_exact_score - 0.15)
                {
                    -3.20
                } else {
                    0.0
                };
                let cb_bonus = if is_exact_single {
                    cross_boundary_map.get(&st.text).copied().unwrap_or(0.0)
                } else {
                    0.0
                };
                Candidate {
                    text: st.text.clone(),
                    score: st.score + user_delta + rare_single_pen + cb_bonus,
                    kind: st.kind,
                    consumed_bytes: n,
                }
            })
            .collect();

        // First-principles canonical-exact dominance in Stage-1 Frame-0: when the user typed
        // 100% canonical exact Pinyin (`yuyicuowu`) and at least one exact Chinese decomposition
        // exists (`语义错误`), never let a static `.imepack` single-edge `TypoCorrected` guess
        // (`羽衣催舞` via `cuo -> cui`) steal Slot #1 in Frame-0 before Route A (`BI-12L`) scores
        // the true joint semantic likelihood.
        let full_is_canonical_pinyin =
            ctx.scheme == ShuangpinScheme::Full && chime_phonetics::can_segment_exact(&lower_all);
        if full_is_canonical_pinyin
            && n >= 4
            && let Some(best_exact_score) = full_candidates
                .iter()
                .filter(|c| c.kind == MatchKind::Exact)
                .map(|c| c.score)
                .reduce(f32::max)
        {
            for cand in &mut full_candidates {
                if cand.kind == MatchKind::TypoCorrected && cand.score >= best_exact_score {
                    cand.score = best_exact_score - 0.50;
                }
            }
        }
        let is_oov_fragmented = if !is_single_syllable_input && n >= 4 {
            terminal_beams
                .iter()
                .find(|st| !st.last_is_english)
                .is_some_and(|top| {
                    #[allow(clippy::cast_precision_loss)]
                    let char_cnt = top.text.chars().count().max(1) as f32;
                    let avg_score = top.score / char_cnt;
                    (top.edge_count >= 2
                        && !top.has_bigram_link
                        && (top.max_word_chars <= 1 || avg_score < -3.35))
                        || (full_is_canonical_pinyin && top.kind == MatchKind::TypoCorrected)
                        || (full_is_canonical_pinyin && char_cnt <= 2.0 && top.score < -5.80)
                })
        } else {
            false
        };

        // Include custom user-coined full phrases from L1 Cedar trie!
        for (surf, weight) in user_store.lookup_custom_phrases(&lower_all) {
            if !full_candidates.iter().any(|c| c.text == *surf) {
                full_candidates.push(Candidate {
                    text: surf.clone(),
                    score: -2.0 + (1.0 + weight).ln(),
                    kind: MatchKind::Exact,
                    consumed_bytes: n,
                });
            }
        }

        // On single-syllable inputs (`gen`), populate high-utility 2-syllable everyday words
        // (`根据`, `根本`) into slots #4/#5 instead of cold Unihan single characters!
        if let Some(syl_id) = single_exact_syl {
            for phrase in lexicon.complete_2syl_from_single(syl_id, 3) {
                if !full_candidates.iter().any(|c| c.text == phrase.surface) {
                    let bg = if ctx.left_context.is_empty() {
                        0.0
                    } else {
                        let (_, prev_w) = extract_context_anchors(ctx.left_context);
                        lexicon.bigram_bonus(&prev_w, &phrase.surface) * 0.5
                    };
                    full_candidates.push(Candidate {
                        text: phrase.surface,
                        score: phrase.log_prob - 1.25 + bg,
                        kind: MatchKind::Completion,
                        consumed_bytes: n,
                    });
                }
            }
        }

        // Append curated English/tech prefix completions (`chatg` -> `ChatGPT`, `kubern` ->
        // `Kubernetes`), ignoring low-prior `/usr/share/dict/words` entries (`mingelen`) so valid
        // Mandarin words (`minge` -> `名额`) are never displaced!
        if lower_all.len() >= 4 {
            for comp in lexicon.complete_english_prefix(&lower_all, 4) {
                if (comp.is_tech_term || comp.log_prob > -4.5)
                    && !full_candidates.iter().any(|c| c.text == comp.surface)
                {
                    full_candidates.push(Candidate {
                        text: comp.surface,
                        score: comp.log_prob - 0.8,
                        kind: MatchKind::Completion,
                        consumed_bytes: n,
                    });
                }
            }
        }

        // Append classical poetry, tongue-twister, idiom & proverb prefix completions
        // (`tianshengwocai` -> `天生我材必有用`, `babaibiaobing` -> `八百标兵奔北坡`) ONLY when 4+
        // syllables are typed — kept strictly as `MatchKind::Completion` for Tab-only triggering
        // (never promoted into numbered candidate bar slots, and never matching 3-syllable everyday
        // phrases like `wozhengchang` into obscure opera lines).
        if let Some(exact_syls) = extract_greedy_syllables(&lower_all, ctx.scheme)
            && exact_syls.len() >= 4
        {
            for (q_syls, fz_pen) in expand_fuzzy_prefix_queries(&exact_syls, &ctx.fuzzy) {
                for verse in lexicon.complete_pinyin_prefix(&q_syls, 6) {
                    if !full_candidates.iter().any(|c| c.text == verse.surface) {
                        #[allow(clippy::cast_precision_loss)]
                        let comp_score = verse.log_prob
                            + ((q_syls.len().saturating_sub(2)) as f32) * 0.75
                            - fz_pen;
                        full_candidates.push(Candidate {
                            text: verse.surface,
                            score: comp_score,
                            kind: MatchKind::Completion,
                            consumed_bytes: n,
                        });
                    }
                }
            }
        }

        // Context-guided next-verse continuation promotion
        // (`君不见黄河之水天上来，奔流到海不复回。` + `junbujian` -> `#1 君不见高堂明镜悲白发`) AND
        // anti-repeat penalty against repeating an already-typed 5+ character verse verbatim!
        if !ctx.left_context.is_empty() && !is_single_syllable_input {
            if let Some(next_raw) = lexicon.next_clause_completion(ctx.left_context) {
                let clean_next = next_raw.trim_start_matches(|c: char| {
                    matches!(
                        c,
                        '，' | '。' | '！' | '？' | '；' | '：' | ',' | '.' | '!' | '?' | ';'
                    )
                });
                if !clean_next.is_empty()
                    && matches_expected_clause_prefix(&lower_all, clean_next, ctx)
                {
                    if let Some(existing) =
                        full_candidates.iter_mut().find(|c| c.text == clean_next)
                    {
                        existing.score += 7.5;
                    } else {
                        full_candidates.push(Candidate {
                            text: clean_next.to_string(),
                            score: 4.5,
                            kind: MatchKind::Completion,
                            consumed_bytes: n,
                        });
                    }
                }
            }

            for cand in &mut full_candidates {
                if cand.text.chars().count() >= 5 && ctx.left_context.contains(&cand.text) {
                    cand.score -= 5.5;
                }
            }
        }

        full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
        full_candidates.truncate(36);

        // Soft 1-bit nasal-fuzzy noisy-channel fallback (`in<->ing`, `en<->eng`): when standard
        // Pinyin (fuzzy OFF) yields only low per-syllable exact likelihood (`< -3.05` nats/syl),
        // probe single-syllable nasal slips with a fixed channel penalty (`-1.85`) so normal exact
        // words pay zero latency and are never hijacked.
        if ctx.scheme == ShuangpinScheme::Full
            && !ctx.fuzzy.in_ing
            && !ctx.fuzzy.en_eng
            && !is_single_syllable_input
            && (5..=18).contains(&lower_all.len())
            && lower_all.bytes().all(|b| b.is_ascii_lowercase())
        {
            let best_exact_score = full_candidates
                .iter()
                .find(|c| c.kind == MatchKind::Exact)
                .map_or(f32::NEG_INFINITY, |c| c.score);
            if let Some(exact_syls) = extract_greedy_syllables(&lower_all, ShuangpinScheme::Full)
                && (2..=6).contains(&exact_syls.len())
            {
                #[allow(clippy::cast_precision_loss)]
                let per_syl_lp = best_exact_score / (exact_syls.len() as f32);
                if per_syl_lp < -3.05 {
                    let mut soft_fuzzy = ctx.fuzzy;
                    soft_fuzzy.in_ing = true;
                    soft_fuzzy.en_eng = true;
                    let soft_ctx = DecodeContext {
                        fuzzy: soft_fuzzy,
                        ..*ctx
                    };
                    let mut rescued: Vec<Candidate> = Vec::new();
                    for (alt_syls, fz_pen) in
                        expand_fuzzy_prefix_queries(&exact_syls, &soft_ctx.fuzzy)
                    {
                        if alt_syls == exact_syls {
                            continue;
                        }
                        for entry in lexicon.lookup_exact(&alt_syls) {
                            let s = entry.log_prob - 1.85 - fz_pen;
                            if !full_candidates.iter().any(|c| c.text == entry.surface)
                                && !rescued.iter().any(|c| c.text == entry.surface)
                            {
                                rescued.push(Candidate {
                                    text: entry.surface.clone(),
                                    score: s,
                                    kind: MatchKind::TypoCorrected,
                                    consumed_bytes: n,
                                });
                            }
                        }
                        if (3..=5).contains(&alt_syls.len()) {
                            for mid in 1..alt_syls.len() {
                                let left_hits = lexicon.lookup_exact(&alt_syls[..mid]);
                                let right_hits = lexicon.lookup_exact(&alt_syls[mid..]);
                                if let (Some(l), Some(r)) = (left_hits.first(), right_hits.first())
                                {
                                    let combined = format!("{}{}", l.surface, r.surface);
                                    let s = l.log_prob + r.log_prob - 2.35 - fz_pen;
                                    if !full_candidates.iter().any(|c| c.text == combined)
                                        && !rescued.iter().any(|c| c.text == combined)
                                    {
                                        rescued.push(Candidate {
                                            text: combined,
                                            score: s,
                                            kind: MatchKind::TypoCorrected,
                                            consumed_bytes: n,
                                        });
                                    }
                                }
                            }
                        }
                    }
                    if !rescued.is_empty() {
                        full_candidates.extend(rescued);
                        full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
                        full_candidates.truncate(36);
                    }
                }
            }
        }

        let has_final_reranker = self
            .reranker
            .as_ref()
            .is_some_and(|r| r.supports_final_rerank());
        let contextual_single_syl = is_single_syllable_input && has_left_ctx;
        if let Some(reranker) = &self.reranker
            && (has_final_reranker || contextual_single_syl)
        {
            let best_non_comp = full_candidates
                .iter()
                .find(|c| c.kind != MatchKind::Completion)
                .map_or(f32::NEG_INFINITY, |c| c.score);
            let score_margin = if contextual_single_syl { 8.5 } else { 6.8 };
            let batch_cap = if contextual_single_syl { 20 } else { 22 };
            let mut scored_indices: Vec<usize> = full_candidates
                .iter()
                .enumerate()
                .filter(|(_, c)| {
                    (contextual_single_syl || c.kind != MatchKind::Completion)
                        && c.score >= best_non_comp - score_margin
                })
                .map(|(i, _)| i)
                .take(batch_cap)
                .collect();
            if scored_indices.len() >= 2 {
                let env_before = scored_indices
                    .iter()
                    .map(|&i| full_candidates[i].score)
                    .fold(f32::NEG_INFINITY, f32::max);
                let batch: Vec<Candidate> = scored_indices
                    .iter()
                    .map(|&i| full_candidates[i].clone())
                    .collect();
                let bonuses = if contextual_single_syl {
                    reranker.score_contextual_open_batch(
                        ctx.left_context,
                        ctx.app_bundle_id,
                        &batch,
                    )
                } else {
                    reranker.score_batch(ctx.left_context, ctx.app_bundle_id, &batch)
                };
                let min_bonus = bonuses.iter().copied().fold(0.0_f32, f32::min);
                let mut scored_mask = vec![false; full_candidates.len()];
                let mut env_after = f32::NEG_INFINITY;
                for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
                    full_candidates[idx].score += bonus;
                    env_after = env_after.max(full_candidates[idx].score);
                    scored_mask[idx] = true;
                }
                let unscored_shift = (min_bonus - 0.40).min(-0.40);
                for (idx, cand) in full_candidates.iter_mut().enumerate() {
                    if !scored_mask[idx]
                        && (contextual_single_syl || cand.kind != MatchKind::Completion)
                    {
                        cand.score += unscored_shift;
                    }
                }
                // Envelope-preserving calibration: keep exact pairwise differences among all
                // scored candidates while anchoring their maximum score to `env_before`.
                let drift = env_after - env_before;
                if drift.is_finite() {
                    for cand in &mut full_candidates {
                        if contextual_single_syl || cand.kind != MatchKind::Completion {
                            cand.score -= drift;
                        }
                    }
                }
                scored_indices.clear();
                full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        if has_explicit_feminine_antecedent(ctx.left_context) {
            promote_or_synthesize_pronoun_twin(&mut full_candidates, n, '他', '她', 0.35);
        } else if (!has_left_ctx || !has_final_reranker)
            && !has_feminine_or_neuter_cue(ctx.left_context)
        {
            // Only apply unmarked pronoun symmetry when there is no context or no contextual
            // neural LM; when a neural LM has already scored `left_context`, let it resolve
            // `他`/`她`/`它` across all antecedents without heuristic overrides.
            apply_unmarked_pronoun_symmetry(&mut full_candidates, n);
        }

        // Slot-1 Exactness Invariant: `MatchKind::Completion` represents untyped future syllables
        // for `Tab` auto-completion, never usurping Slot #1 (`Space` key) when a full-span match
        // for the actually typed syllables exists (unless explicitly promoted by left-context
        // couplet continuation `score > 2.0`)!
        if let Some((top_full, top_kind)) = full_candidates
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map(|c| (c.score, c.kind))
        {
            let mut clamped_comp = false;
            for cand in &mut full_candidates {
                let full_is_plausible =
                    top_kind == MatchKind::Exact || top_full > cand.score - 2.20;
                if full_is_plausible
                    && cand.kind == MatchKind::Completion
                    && cand.score < 2.0
                    && cand.score >= top_full
                {
                    cand.score = top_full - 0.05;
                    clamped_comp = true;
                }
            }
            if clamped_comp {
                full_candidates.sort_by(|a, b| b.score.total_cmp(&a.score));
            }
        }

        // Never promote `MatchKind::Completion` into the numbered candidate bar: untyped
        // continuations/completions are strictly Tab-only (`ChimeEngine` separates them out of
        // `all_candidates` into `tab_completion`) so Space / 1..9 only commit what the user typed.

        // Cap leading full-span candidates by query length so long sentences never fill the entire
        // visible 1x5 candidate bar with repetitive 10-character sentences:
        // - OOV / fragmented queries -> 1 full guess, then prefix words + single chars.
        // - Long sentences (`>= 5` chars) -> 1 best full sentence (or 2 when a `Tab` Completion is
        //   promoted to Slot #2), then Slots #2..#5 immediately offer word-by-word prefix
        //   candidates (`今天下午`, `今天`, `今`...) for effortless step-by-step selection!
        // - 4-char phrases -> top 2 full phrases, then prefix 2-char words in Slots #3..#5.
        // - Short 2-3 char words -> up to 6 full homophones.
        let mut overflow_full: Vec<Candidate> = Vec::new();
        let top_full_chars = full_candidates
            .first()
            .map_or(0, |c| c.text.chars().count());
        if !is_single_syllable_input {
            let has_user_coined = !user_store.lookup_custom_phrases(&lower_all).is_empty();
            let has_slot2_completion = full_candidates
                .get(1)
                .is_some_and(|c| c.kind == MatchKind::Completion);
            let keep_full = if is_oov_fragmented && !has_user_coined {
                1
            } else if top_full_chars >= 5 {
                if has_slot2_completion { 2 } else { 1 }
            } else if top_full_chars == 4 {
                2
            } else {
                6
            };
            if full_candidates.len() > keep_full {
                overflow_full = full_candidates.split_off(keep_full);
                // When Stage-2 runs asynchronously in `ChimeEngine` (`!has_final_reranker`),
                // keep up to 20 overflow full-span candidates so async neural reranking evaluates
                // the exact same top-22 pool as synchronous `LatticeDecoder` before re-capping.
                let overflow_cap = if has_final_reranker { 6 } else { 20 };
                overflow_full.truncate(overflow_cap);
            }
        }

        // 1) Append multi-character partial prefix word candidates (`consumed_bytes < n`, `chars >=
        //    2`) for step-by-step phrase composition, requiring a valid Pinyin remainder so
        //    dead-end splits (`yugu` + `igou`) never appear!
        let mut multi_prefix_edges: Vec<&LatticeEdge> = leading_edges
            .iter()
            .filter(|e| {
                e.end < n
                    && !e.is_english
                    && e.surface.chars().count() >= 2
                    && (!full_is_canonical_pinyin
                        || chime_phonetics::can_segment_exact(&lower_all[e.end..]))
                    && (!is_oov_fragmented || e.score >= -5.35)
            })
            .collect();
        multi_prefix_edges
            .sort_by(|a, b| b.end.cmp(&a.end).then_with(|| b.score.total_cmp(&a.score)));

        let prefix_cap = if is_oov_fragmented { 3 } else { 8 };
        for pe in multi_prefix_edges.into_iter().take(prefix_cap) {
            if !full_candidates.iter().any(|c| c.text == pe.surface) {
                full_candidates.push(Candidate {
                    text: pe.surface.clone(),
                    score: pe.score - 6.0,
                    kind: pe.kind,
                    consumed_bytes: pe.end,
                });
            }
        }

        // 2) Always append rich single-character candidates (`chars == 1`, up to 35 chars) for the
        // leading syllable (also verifying a valid Pinyin remainder so `gu` + `igou` is excluded!).
        let mut single_char_cands: Vec<Candidate> = leading_edges
            .iter()
            .filter(|e| {
                !e.is_english
                    && e.surface.chars().count() == 1
                    && (!full_is_canonical_pinyin
                        || e.end == n
                        || chime_phonetics::can_segment_exact(&lower_all[e.end..]))
            })
            .map(|e| {
                let cb = cross_boundary_map.get(&e.surface).copied().unwrap_or(0.0);
                Candidate {
                    text: e.surface.clone(),
                    score: e.score + cb - 9.0,
                    kind: e.kind,
                    consumed_bytes: e.end,
                }
            })
            .collect();
        single_char_cands.sort_by(|a, b| {
            let a_exact = u8::from(a.kind == MatchKind::Exact);
            let b_exact = u8::from(b.kind == MatchKind::Exact);
            b_exact
                .cmp(&a_exact)
                .then_with(|| b.score.total_cmp(&a.score))
        });

        // When stepping through an OOV phrase with left context (`玉` + `guigou`), contextually
        // rerank the top leading single-character candidates in open-prefix mode so `桂` rises
        // immediately into the top slots instead of staying buried by static unigram frequency!
        if is_oov_fragmented
            && has_left_ctx
            && single_char_cands.len() >= 2
            && let Some(reranker) = &self.reranker
        {
            let top_k = single_char_cands.len().min(16);
            let bonuses = reranker.score_contextual_open_batch(
                ctx.left_context,
                ctx.app_bundle_id,
                &single_char_cands[..top_k],
            );
            for (cand, bonus) in single_char_cands[..top_k].iter_mut().zip(bonuses) {
                cand.score += bonus;
            }
            single_char_cands[..top_k].sort_by(|a, b| {
                let a_exact = u8::from(a.kind == MatchKind::Exact);
                let b_exact = u8::from(b.kind == MatchKind::Exact);
                b_exact
                    .cmp(&a_exact)
                    .then_with(|| b.score.total_cmp(&a.score))
            });
        }

        for sc in single_char_cands {
            if !is_single_syllable_input && full_candidates.len() >= 180 {
                break;
            }
            if !full_candidates.iter().any(|c| c.text == sc.text) {
                full_candidates.push(sc);
            }
        }

        // Complete single-character homophone tail: high-density Mandarin syllables (`yi`, `ji`,
        // `shi`, `yan`, `yu`, `xian`, ...) contain 40-150 legitimate everyday & given-name
        // characters (`妍`, `嫣`, `琰`, `闫`, `砚`, `檐`, `熠`, `懿`, ...). Append EVERY
        // remaining exact single character from the mmap lexicon strictly below the top scored
        // frontier so no character in `core.imedict` is ever cut off when paging or expanding the
        // 5x5 grid!
        let mut full_tail_syls: SmallVec<[(SyllableId, usize); 2]> = SmallVec::new();
        if let Some(sid) = single_exact_syl {
            full_tail_syls.push((sid, n));
        } else if !shuangpin_single_syls.is_empty() {
            for sid in &shuangpin_single_syls {
                full_tail_syls.push((*sid, n));
            }
        } else if let Some(lead) = leading_edges.iter().find(|e| {
            !e.is_english
                && e.surface.chars().count() == 1
                && e.kind == MatchKind::Exact
                && e.end <= lower_all.len()
                && (!full_is_canonical_pinyin
                    || e.end == n
                    || chime_phonetics::can_segment_exact(&lower_all[e.end..]))
        }) {
            if ctx.scheme == ShuangpinScheme::Full {
                if let Some(sid) = ctx.fuzzy.lookup_exact(&lower_all[..lead.end]) {
                    full_tail_syls.push((sid, lead.end));
                }
            } else if lead.end == 2 {
                let b = lower_all.as_bytes();
                for sid in expand_shuangpin_pair(ctx.scheme, b[0], b[1]) {
                    full_tail_syls.push((sid, 2));
                }
            }
        }
        if !full_tail_syls.is_empty() {
            let mut seen: std::collections::HashSet<String> =
                full_candidates.iter().map(|c| c.text.clone()).collect();
            let tail_cap = if is_single_syllable_input {
                usize::MAX
            } else {
                180
            };
            for &(sid, consumed) in &full_tail_syls {
                // Tier 2: EVERY single character present in `core.imedict` / mounted `.imepack`
                // layers in strict descending corpus frequency order (zero truncation on single
                // syllables!).
                let lex_limit = if is_single_syllable_input {
                    usize::MAX
                } else {
                    256
                };
                for entry in lexicon.lookup_exact_with_limit(&[sid], lex_limit) {
                    if full_candidates.len() >= tail_cap {
                        break;
                    }
                    if entry.surface.chars().count() != 1 {
                        continue;
                    }
                    if seen.insert(entry.surface.clone()) {
                        let cb = cross_boundary_map
                            .get(&entry.surface)
                            .copied()
                            .unwrap_or(0.0);
                        full_candidates.push(Candidate {
                            text: entry.surface,
                            score: entry.log_prob + cb - 10.0,
                            kind: MatchKind::Exact,
                            consumed_bytes: consumed,
                        });
                    }
                }
            }
            // Tier 3 (single-syllable exhaustive fallback): append any remaining Unicode CJK
            // Unified Ideographs (`U+4E00..=U+9FFF`, e.g. `玙`, `晟`, `晗`, `煊`, `犇`, `骉`)
            // strictly AFTER all corpus-ranked lexicon characters so common characters always
            // lead while every single Chinese character can be paged through in order.
            if is_single_syllable_input {
                let mut rank_step = 0.0_f32;
                for &(sid, consumed) in &full_tail_syls {
                    for &ch in chime_phonetics::unicode_chars_for_syllable(sid) {
                        let text = ch.to_string();
                        if seen.insert(text.clone()) {
                            rank_step += 0.001;
                            full_candidates.push(Candidate {
                                text,
                                score: -24.0 - rank_step,
                                kind: MatchKind::Exact,
                                consumed_bytes: consumed,
                            });
                        }
                    }
                }
            }
        }

        for extra in overflow_full {
            if !full_candidates.iter().any(|c| c.text == extra.text) {
                full_candidates.push(extra);
            }
        }

        // Always keep raw input fallback so user is never trapped.
        if !full_candidates.iter().any(|c| c.text == raw_input) {
            #[allow(clippy::cast_precision_loss)]
            let fallback_score = -15.0 - 2.5 * (n as f32);
            full_candidates.push(Candidate {
                text: raw_input.to_string(),
                score: fallback_score,
                kind: MatchKind::CodeSwitch,
                consumed_bytes: n,
            });
        }

        full_candidates
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn build_edges_from(
        &self,
        raw_input: &str,
        lower: &str,
        full_is_canonical: bool,
        start_from: usize,
        lexicon: &Lexicon,
        user_store: &UserStore,
        ctx: &DecodeContext<'_>,
        is_dev_app: bool,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        let _ = self;
        let n = raw_input.len();
        let syl_edges = Self::build_syllable_spans(lower, ctx, full_is_canonical, start_from);

        Self::populate_mandarin_edges(
            lower,
            &syl_edges,
            full_is_canonical,
            start_from,
            lexicon,
            user_store,
            ctx.app_bundle_id,
            ctx.now_epoch_secs,
            is_dev_app,
            edges,
        );

        // Super-abbreviation initial skeletons (`zgr` -> `中国人`, `wsm` -> `为什么`, `bzd` ->
        // `不知道`): only trigger on whole-input abbreviation queries (or explicit `'`-delimited
        // spans), NEVER mid-syllable inside a valid full-Pinyin sentence where nasal codas (`ng` +
        // `d/z/s/c/l/h`) would otherwise hallucinate `戈达尔(gde)` / `工作(gz)` / `能够(ng)`!
        if ctx.scheme == ShuangpinScheme::Full {
            let full_is_canon_4 = n >= 4 && full_is_canonical;
            for start in start_from..n {
                let left_delimited = start == 0 || lower.as_bytes()[start - 1] == b'\'';
                if full_is_canon_4 && start > 0 {
                    break;
                }
                for len in 2..=6.min(n - start) {
                    let end = start + len;
                    let right_delimited = end == n || lower.as_bytes()[end] == b'\'';
                    if full_is_canon_4 && (!left_delimited || !right_delimited) {
                        continue;
                    }
                    let sub = &lower[start..end];
                    if !sub.bytes().all(|b| b.is_ascii_lowercase())
                        || chime_phonetics::is_valid_syllable(sub)
                    {
                        continue;
                    }
                    for entry in lexicon.lookup_skeleton(sub).into_iter().take(3) {
                        edges[start].push(LatticeEdge {
                            end,
                            surface: entry.surface,
                            score: entry.log_prob - 1.35,
                            kind: MatchKind::Abbreviation,
                            is_english: false,
                        });
                    }
                }
            }
            // Mixed Jianpin + Quanpin 2-syllable phrase matching (`kyi` -> `可以`, `bshi` ->
            // `不是`, `zme` -> `怎么`, `rguo` -> `如果`, `zhdao` -> `知道`, `xianz` -> `现在`,
            // `nikyi` -> `你可以`, `zhegekyi` -> `这个可以`): only runs when `!full_is_canonical`
            // (0 us overhead and 0% regression on canonical full-Pinyin sentences!).
            if !full_is_canonical {
                Self::populate_mixed_jianpin_edges(lower, start_from, lexicon, edges);
            }
        }

        // Modeless English / Code-Switch track (`macos` -> `macOS`, `github` -> `GitHub`, `pr` ->
        // `PR`), bounded to <= 18 bytes and pruned to valid Pinyin boundaries on canonical
        // lowercase sentences to eliminate O(N^2) substring lookups and typo scans!
        let is_pure_lower = raw_input
            .bytes()
            .all(|b| b.is_ascii_lowercase() || b == b'\'');
        let (can_reach_left, can_reach_right) = if full_is_canonical && is_pure_lower {
            compute_canonical_boundary_masks(lower)
        } else {
            (Vec::new(), Vec::new())
        };
        let use_boundary_mask = !can_reach_left.is_empty();

        for start in start_from..n {
            if use_boundary_mask && !can_reach_left[start] {
                continue;
            }
            let end_cap = n.min(start + 18);
            for end in (start + 2)..=end_cap {
                if use_boundary_mask && !can_reach_right[end] {
                    continue;
                }
                let raw_sub = &raw_input[start..end];
                let lower_sub = &lower[start..end];
                if ctx.scheme != ShuangpinScheme::Full && raw_sub == lower_sub && (end - start) <= 4
                {
                    continue;
                }
                if let Some(eng) = lexicon.lookup_english(lower_sub) {
                    let is_generic_lower =
                        !eng.is_tech_term && eng.surface == lower_sub && raw_sub == lower_sub;
                    let is_upper_acronym_on_pinyin_syl = raw_sub == lower_sub
                        && eng.surface.bytes().all(|b| b.is_ascii_uppercase())
                        && chime_phonetics::is_valid_syllable(lower_sub);
                    // Suppress all-uppercase English acronyms (`GUI`, `AI`) from hijacking a
                    // canonical lowercase Mandarin syllable inside a pure-Pinyin sentence
                    // (`yuguigou`, `yugui`, `baogui`) when the user typed no uppercase letters!
                    if is_upper_acronym_on_pinyin_syl
                        && !(start == 0 && end == n)
                        && full_is_canonical
                    {
                        continue;
                    }
                    // Suppress generic lowercase English words (`and`, `any`, `chile`, `wang`,
                    // `song`) from tearing apart Shuangpin pairs or internal Mandarin syllables
                    // (`jiandan` -> `ji + and + an`) when the user typed no uppercase cue and the
                    // word is neither a tech term nor proper-cased!
                    if is_generic_lower {
                        if ctx.scheme != ShuangpinScheme::Full {
                            // Suppress internal generic English fragments from tearing apart
                            // Shuangpin pairs, while allowing whole-input English words (`>= 5`
                            // chars, e.g. `action`, `chrome`, `milestone`, `insights`, #40) to
                            // stay intact instead of splitting into `act ion` / `Ch rome`.
                            if !(start == 0 && end == n && (end - start) >= 5) {
                                continue;
                            }
                        } else if !(start == 0 && end == n)
                            && (full_is_canonical
                                || (end - start) < 5
                                || chime_phonetics::can_segment_exact(lower_sub))
                        {
                            continue;
                        }
                    }
                    // On standalone canonical Pinyin inputs (`women` -> `我们`, `gui` -> `贵/归`),
                    // keep lowercase English homographs and acronyms below primary Mandarin words.
                    let base_eng_lp = if is_upper_acronym_on_pinyin_syl && start == 0 && end == n {
                        eng.log_prob.min(-5.15)
                    } else if start == 0
                        && end == n
                        && !eng.is_tech_term
                        && eng.surface == lower_sub
                        && raw_sub == lower_sub
                        && chime_phonetics::can_segment_exact(lower_sub)
                    {
                        eng.log_prob.min(-5.80)
                    } else {
                        eng.log_prob
                    };
                    let dev_bonus =
                        if is_dev_app && eng.is_tech_term && !is_upper_acronym_on_pinyin_syl {
                            0.95
                        } else {
                            0.0
                        };
                    let phonotactic_bonus = if chime_phonetics::can_segment_exact(lower_sub) {
                        0.0
                    } else if classify_code_switch(raw_sub) == CodeSwitchSignal::PhonotacticEnglish
                    {
                        1.2
                    } else if start == 0
                        && end == n
                        && (3..=8).contains(&lower_sub.len())
                        && (eng.is_tech_term || eng.log_prob > -5.8)
                    {
                        // Common standalone non-Pinyin English words (`not`, `for`, `mac`, `git`,
                        // `log`, `run`, `fix`, `app`) must beat nonsensical 3-char Jianpin
                        // concatenations like `not -> 嗯呕吐`!
                        2.4
                    } else {
                        0.0
                    };
                    edges[start].push(LatticeEdge {
                        end,
                        surface: eng.surface,
                        score: base_eng_lp + dev_bonus + phonotactic_bonus,
                        kind: MatchKind::CodeSwitch,
                        is_english: true,
                    });
                } else if ctx.scheme == ShuangpinScheme::Full {
                    if !(full_is_canonical && is_pure_lower && !(start == 0 && end == n)) {
                        Self::populate_english_typo_edges(
                            raw_sub,
                            lower_sub,
                            start,
                            end,
                            n,
                            lexicon,
                            ctx.english_auto_correct,
                            is_dev_app,
                            &mut edges[start],
                        );
                    }
                    if start == 0
                        && end == n
                        && classify_code_switch(raw_sub) != CodeSwitchSignal::AmbiguousAscii
                    {
                        // First-principles OOV intact-word guard: when a standalone 4..=16 char
                        // ASCII token (`plasma`, `qwen`, `synapse`) is phonotactically English and
                        // begins with NEITHER a valid 2-char Pinyin syllable (`kan`, `yong`) NOR a
                        // known >= 3-char English word (`fix` in `fixdiao`), keep it intact instead
                        // of shattering it into nonsense 2-letter fragments + trailing Hanzi
                        // (`pl as 码`).
                        let has_pinyin_prefix = (2..=6.min(lower_sub.len()))
                            .any(|k| chime_phonetics::lookup_syllable(&lower_sub[..k]).is_some());
                        let has_en_word_prefix = (3..lower_sub.len())
                            .any(|k| lexicon.lookup_english(&lower_sub[..k]).is_some());
                        let is_intact_oov_en = !full_is_canonical
                            && (4..=16).contains(&raw_sub.len())
                            && classify_code_switch(raw_sub)
                                == CodeSwitchSignal::PhonotacticEnglish
                            && !has_pinyin_prefix
                            && !has_en_word_prefix;
                        #[allow(clippy::cast_precision_loss)]
                        let per_char_cost = if is_intact_oov_en {
                            -5.20 - 0.55 * (raw_sub.len() as f32)
                        } else if raw_sub == lower_sub {
                            -3.20 - 1.95 * (raw_sub.len() as f32)
                        } else {
                            -1.95 * (raw_sub.len() as f32)
                        };
                        edges[start].push(LatticeEdge {
                            end,
                            surface: raw_sub.to_string(),
                            score: per_char_cost,
                            kind: MatchKind::CodeSwitch,
                            is_english: true,
                        });
                    }
                } else if start == 0
                    && end == n
                    && classify_code_switch(raw_sub) != CodeSwitchSignal::AmbiguousAscii
                {
                    #[allow(clippy::cast_precision_loss)]
                    let per_char_cost = if raw_sub == lower_sub {
                        -3.20 - 1.95 * (raw_sub.len() as f32)
                    } else {
                        -1.95 * (raw_sub.len() as f32)
                    };
                    edges[start].push(LatticeEdge {
                        end,
                        surface: raw_sub.to_string(),
                        score: per_char_cost,
                        kind: MatchKind::CodeSwitch,
                        is_english: true,
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn populate_english_typo_edges(
        raw_sub: &str,
        lower_sub: &str,
        start: usize,
        end: usize,
        total_len: usize,
        lexicon: &Lexicon,
        english_auto_correct: bool,
        is_dev_app: bool,
        out_edges: &mut Vec<LatticeEdge>,
    ) {
        let span_len = end - start;
        if !english_auto_correct
            || !(4..=18).contains(&span_len)
            || !lower_sub.bytes().all(|b| b.is_ascii_lowercase())
            || chime_phonetics::can_segment_exact(lower_sub)
            || lexicon.is_known_valid_english(lower_sub)
        {
            return;
        }

        let is_full_query = start == 0 && end == total_len;
        if is_full_query {
            // Do not hijack clean prefixes of longer English words (`pytho` -> `Python ⇥`).
            if lexicon
                .complete_english_prefix(lower_sub, 1)
                .into_iter()
                .any(|c| c.is_tech_term || c.log_prob > -4.5)
            {
                return;
            }
            for (corr, ranked_score, _) in lexicon.correct_english_word(lower_sub, 2) {
                let corr_lower = corr.surface.to_ascii_lowercase();
                if !corr.is_tech_term
                    && corr.surface == corr_lower
                    && chime_phonetics::can_segment_exact(&corr_lower)
                {
                    continue;
                }
                let dev_bonus = if is_dev_app && corr.is_tech_term {
                    0.85
                } else {
                    0.0
                };
                out_edges.push(LatticeEdge {
                    end,
                    surface: format_corrected_english_surface(raw_sub, &corr.surface),
                    score: ranked_score - 0.25 + dev_bonus,
                    kind: MatchKind::TypoCorrected,
                    is_english: true,
                });
            }
        } else if (5..=14).contains(&span_len)
            && (total_len <= 24 || start == 0 || end == total_len)
            && classify_code_switch(raw_sub) == CodeSwitchSignal::PhonotacticEnglish
        {
            for (corr, ranked_score, _) in lexicon.correct_english_word(lower_sub, 1) {
                if corr.log_prob < -4.25 {
                    continue;
                }
                let corr_lower = corr.surface.to_ascii_lowercase();
                if !corr.is_tech_term
                    && corr.surface == corr_lower
                    && chime_phonetics::can_segment_exact(&corr_lower)
                {
                    continue;
                }
                let dev_bonus = if is_dev_app && corr.is_tech_term {
                    0.85
                } else {
                    0.0
                };
                out_edges.push(LatticeEdge {
                    end,
                    surface: format_corrected_english_surface(raw_sub, &corr.surface),
                    score: ranked_score + 0.95 + dev_bonus,
                    kind: MatchKind::TypoCorrected,
                    is_english: true,
                });
            }
        }
    }

    #[allow(clippy::too_many_lines)]
    fn build_syllable_spans(
        lower: &str,
        ctx: &DecodeContext<'_>,
        full_is_canonical: bool,
        start_from: usize,
    ) -> Vec<Vec<(usize, SyllableId, f32, MatchKind)>> {
        let n = lower.len();
        let bytes = lower.as_bytes();
        let full_already_exact = n >= 10 && full_is_canonical;
        let mut spans: Vec<Vec<(usize, SyllableId, f32, MatchKind)>> = vec![Vec::new(); n];

        let has_touch_hints =
            ctx.touch_hints.len() == n && ctx.touch_hints.iter().any(|h| !h.neighbors.is_empty());

        let initial_mask = (ctx.scheme != ShuangpinScheme::Full)
            .then(|| chime_phonetics::shuangpin::shuangpin_initial_mask(ctx.scheme, bytes));
        for i in start_from..n {
            if bytes[i] == b'\'' {
                continue;
            }
            if let Some(mask) = &initial_mask {
                if i + 2 <= n {
                    for id in expand_shuangpin_pair(ctx.scheme, bytes[i], bytes[i + 1]) {
                        spans[i].push((i + 2, id, 0.0, MatchKind::Exact));
                        let canonical = chime_phonetics::canonical_syllable(id);
                        for (fid, pen) in ctx.fuzzy.expand(canonical) {
                            spans[i].push((i + 2, fid, -pen, MatchKind::Fuzzy));
                        }
                    }
                    if has_touch_hints {
                        // 2D touch neighbor recovery for Shuangpin pairs.
                        for alt in &ctx.touch_hints[i].neighbors {
                            let k = alt.key.to_ascii_lowercase();
                            if k == bytes[i] || !alt.cost.is_finite() || alt.cost < 0.0 {
                                continue;
                            }
                            let score = -(0.45 + alt.cost);
                            for id in expand_shuangpin_pair(ctx.scheme, k, bytes[i + 1]) {
                                if !spans[i]
                                    .iter()
                                    .any(|&(e, existing, _, _)| e == i + 2 && existing == id)
                                {
                                    spans[i].push((i + 2, id, score, MatchKind::TypoCorrected));
                                }
                            }
                        }
                        for alt in &ctx.touch_hints[i + 1].neighbors {
                            let k = alt.key.to_ascii_lowercase();
                            if k == bytes[i + 1] || !alt.cost.is_finite() || alt.cost < 0.0 {
                                continue;
                            }
                            let score = -(0.45 + alt.cost);
                            for id in expand_shuangpin_pair(ctx.scheme, bytes[i], k) {
                                if !spans[i]
                                    .iter()
                                    .any(|&(e, existing, _, _)| e == i + 2 && existing == id)
                                {
                                    spans[i].push((i + 2, id, score, MatchKind::TypoCorrected));
                                }
                            }
                        }
                    }
                }
                if mask[i] {
                    for id in expand_shuangpin_initial(ctx.scheme, bytes[i]) {
                        spans[i].push((
                            i + 1,
                            id,
                            chime_phonetics::shuangpin::initial_log_cost(i + 1, n),
                            MatchKind::Abbreviation,
                        ));
                    }
                }
                continue;
            }

            let max_len = (n - i).min(7);
            for len in 1..=max_len {
                let sub = &lower[i..i + len];
                if sub.contains('\'') {
                    break;
                }
                // GB/T 16159 Phonotactic Integrity:
                // 1) Bare nasal interjections `n`/`m`/`ng` (`嗯`/`呣`) only occur as standalone
                //    queries or `'`-delimited syllables, never splitting nasal codas (`zhen` ->
                //    `zhe+n` `这嗯`, `yijian` -> `yijia+n` `一家嗯`)!
                if matches!(sub, "n" | "m" | "ng") {
                    let left_ok = i == 0 || bytes[i - 1] == b'\'';
                    let right_ok = i + len == n || bytes[i + len] == b'\'';
                    if !(left_ok && right_ok && n <= 3) {
                        continue;
                    }
                }
                // 2) Penalize splitting a valid preceding syllable across an un-apostrophized
                //    1-letter vowel (`jihuo` -> `ji+hu+o` `几乎哦`, `yijia` -> `yi+ji+a` `一级啊`,
                //    `xiaorenwu` -> `xia+o` `下哦`)!
                let cross_vowel_pen = if len == 1
                    && i > 0
                    && bytes[i - 1] != b'\''
                    && matches!(bytes[i], b'a' | b'o' | b'e')
                    && (1..=3.min(i)).any(|back| {
                        !lower[i - back..=i].contains('\'')
                            && ctx.fuzzy.lookup_exact(&lower[i - back..=i]).is_some()
                    }) {
                    if i + 1 < n { -3.40 } else { -1.80 }
                } else {
                    0.0
                };
                let is_exact_syl = ctx.fuzzy.lookup_exact(sub);
                if let Some(id) = is_exact_syl {
                    spans[i].push((i + len, id, cross_vowel_pen, MatchKind::Exact));
                }
                if cross_vowel_pen == 0.0 && (is_exact_syl.is_some() || len >= 2) {
                    for (fid, pen) in ctx.fuzzy.expand(sub) {
                        if !spans[i]
                            .iter()
                            .any(|&(e, existing, _, _)| e == i + len && existing == fid)
                        {
                            spans[i].push((i + len, fid, -pen, MatchKind::Fuzzy));
                        }
                    }
                }
                // Geminate boundary consonant elision (`chunuanhuakai` -> `chun` + `nuan`,
                // `xiniankuaile` -> `xin` + `nian`, `changjiangungunlai` -> `jiang` + `gun`):
                // when a typist presses a shared boundary `n` or `g` once instead of twice!
                if len >= 2
                    && i + len + 1 < n
                    && matches!(bytes[i + len], b'n' | b'g')
                    && matches!(bytes[i + len + 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v')
                {
                    let extended = &lower[i..=i + len];
                    if !extended.contains('\'')
                        && let Some(gem_id) = lookup_syllable(extended)
                        && !spans[i]
                            .iter()
                            .any(|&(e, existing, _, _)| e == i + len && existing == gem_id)
                    {
                        spans[i].push((i + len, gem_id, -0.85, MatchKind::TypoCorrected));
                    }
                }
                if has_touch_hints && len <= 6 {
                    // When the user already typed an exact Mandarin syllable (e.g. `mang` in
                    // `taimang`), require a strong penalty (`1.85`) so a nearby border key (`l`)
                    // never hijacks exact Pinyin (`太忙` -> `太郎`), while keeping `0.35` for
                    // genuinely invalid/non-exact near-miss typos (e.g. `no` -> `ni`).
                    let touch_base_pen = if is_exact_syl.is_some() { 1.85 } else { 0.35 };
                    for (tid, tcost) in
                        generate_touch_typo_variants(sub, &ctx.touch_hints[i..i + len])
                    {
                        let score = -(touch_base_pen + tcost);
                        if let Some(existing) = spans[i]
                            .iter_mut()
                            .find(|(e, existing_id, _, _)| *e == i + len && *existing_id == tid)
                        {
                            if score > existing.2 {
                                existing.2 = score;
                            }
                        } else {
                            spans[i].push((i + len, tid, score, MatchKind::TypoCorrected));
                        }
                    }
                }
                if len >= 2 && !full_already_exact {
                    Self::expand_typo_spans(
                        sub,
                        i + len,
                        is_exact_syl.is_some(),
                        ctx,
                        &mut spans[i],
                    );
                }
            }
        }
        spans
    }

    fn expand_typo_spans(
        sub: &str,
        end: usize,
        is_exact_syl: bool,
        ctx: &DecodeContext<'_>,
        out: &mut Vec<(usize, SyllableId, f32, MatchKind)>,
    ) {
        if !is_exact_syl && starts_with_tech_acronym_plus_pinyin(sub) {
            return;
        }
        let sub_already_segments = !is_exact_syl && chime_phonetics::can_segment_exact(sub);
        let base_typo_pen = if is_exact_syl { 2.75 } else { 1.45 };
        let typo_cap = if is_exact_syl { 8 } else { 16 };
        for (tid, edit) in generate_typo_variants(sub).into_iter().take(typo_cap) {
            if sub_already_segments && matches!(edit, chime_phonetics::TypoEdit::NeighborKey { .. })
            {
                continue;
            }
            let t_cost = -(base_typo_pen + edit.cost());
            if !out
                .iter()
                .any(|&(e, existing, _, _)| e == end && existing == tid)
            {
                out.push((end, tid, t_cost, MatchKind::TypoCorrected));
            }
            if !is_exact_syl && sub.len() >= 3 {
                let canonical_t = chime_phonetics::canonical_syllable(tid);
                for (fid, fpen) in ctx.fuzzy.expand(canonical_t) {
                    if !out
                        .iter()
                        .any(|&(e, existing, _, _)| e == end && existing == fid)
                    {
                        out.push((end, fid, t_cost - fpen, MatchKind::TypoCorrected));
                    }
                }
            }
        }
    }

    /// Populates mixed Jianpin + Quanpin 2-syllable phrase edges (`initial + full_syllable` like
    /// `kyi` -> `可以`, `bshi` -> `不是`, `zme` -> `怎么`, `rguo` -> `如果`, `zhdao` -> `知道`,
    /// `nikyi` -> `你可以`, `zhegekyi` -> `这个可以`; and trailing `full_syllable + initial` like
    /// `xianz` -> `现在`, `meiy` -> `没有`, `zhid` -> `知道`).
    ///
    /// Only invoked in Full Pinyin mode when the full input cannot already segment as canonical
    /// exact Pinyin, keeping zero overhead and zero regression on canonical full-Pinyin queries.
    fn upsert_mixed_jianpin_edges(
        scratch: &mut Vec<chime_lexicon::WordEntry>,
        end: usize,
        penalty: f32,
        slot: &mut Vec<LatticeEdge>,
    ) {
        scratch.sort_by(|a, b| b.log_prob.total_cmp(&a.log_prob));
        let mut pushed = 0usize;
        for entry in scratch.drain(..) {
            let new_score = entry.log_prob - penalty;
            if let Some(existing) = slot
                .iter_mut()
                .find(|e| e.end == end && e.surface == entry.surface)
            {
                if new_score > existing.score {
                    existing.score = new_score;
                    existing.kind = MatchKind::Abbreviation;
                }
                continue;
            }
            slot.push(LatticeEdge {
                end,
                surface: entry.surface,
                score: new_score,
                kind: MatchKind::Abbreviation,
                is_english: false,
            });
            pushed += 1;
            if pushed >= 4 {
                break;
            }
        }
    }

    fn populate_mixed_jianpin_edges(
        lower: &str,
        start_from: usize,
        lexicon: &Lexicon,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        let bytes = lower.as_bytes();
        let n = lower.len();
        let mut scratch: Vec<chime_lexicon::WordEntry> = Vec::with_capacity(8);

        for start in start_from..n {
            if !bytes[start].is_ascii_lowercase() {
                continue;
            }
            // Pattern A: `initial(1..=2) + full_syllable(2..=6)` (`kyi`, `bshi`, `zme`, `zhdao`).
            for init_len in [1usize, 2usize] {
                let mid = start + init_len;
                if mid >= n || !chime_phonetics::is_pinyin_initial(&lower[start..mid]) {
                    continue;
                }
                let syl_start = if bytes[mid] == b'\'' { mid + 1 } else { mid };
                if syl_start >= n {
                    continue;
                }
                let init_syls = chime_phonetics::syllables_for_initial(&lower[start..mid]);
                for syl_len in 2..=(n - syl_start).min(6) {
                    let end = syl_start + syl_len;
                    let syl_str = &lower[syl_start..end];
                    if !syl_str.bytes().all(|b| b.is_ascii_lowercase()) {
                        break;
                    }
                    let Some(s2) = lookup_syllable(syl_str) else {
                        continue;
                    };
                    let sub = &lower[start..end];
                    if chime_phonetics::is_valid_syllable(sub)
                        || chime_phonetics::can_segment_exact(sub)
                        || lexicon
                            .lookup_english(sub)
                            .is_some_and(|e| e.log_prob > -5.5)
                    {
                        continue;
                    }
                    scratch.clear();
                    for &s1 in &init_syls {
                        scratch.extend(
                            lexicon
                                .lookup_exact(&[s1, s2])
                                .into_iter()
                                .take(2)
                                .filter(|e| e.surface.chars().count() == 2),
                        );
                    }
                    Self::upsert_mixed_jianpin_edges(&mut scratch, end, 0.65, &mut edges[start]);
                }
            }

            // Pattern B: trailing `full_syllable(2..=6) + initial(1..=2)` (`xianz`, `meiy`,
            // `zhid`).
            for syl_len in 2..=(n - start).min(6) {
                let mid = start + syl_len;
                let syl_str = &lower[start..mid];
                if !syl_str.bytes().all(|b| b.is_ascii_lowercase()) {
                    break;
                }
                let Some(s1) = lookup_syllable(syl_str) else {
                    continue;
                };
                for init_len in [1usize, 2usize] {
                    let end = mid + init_len;
                    if end > n || (end < n && bytes[end] != b'\'') {
                        continue;
                    }
                    let init = &lower[mid..end];
                    let sub = &lower[start..end];
                    if !chime_phonetics::is_pinyin_initial(init)
                        || chime_phonetics::is_valid_syllable(sub)
                        || chime_phonetics::can_segment_exact(sub)
                        || lexicon
                            .lookup_english(sub)
                            .is_some_and(|e| e.log_prob > -5.5)
                    {
                        continue;
                    }
                    scratch.clear();
                    for s2 in chime_phonetics::syllables_for_initial(init) {
                        scratch.extend(
                            lexicon
                                .lookup_exact(&[s1, s2])
                                .into_iter()
                                .take(2)
                                .filter(|e| e.surface.chars().count() == 2),
                        );
                    }
                    Self::upsert_mixed_jianpin_edges(&mut scratch, end, 0.75, &mut edges[start]);
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    fn populate_mandarin_edges(
        lower: &str,
        syl_edges: &[Vec<(usize, SyllableId, f32, MatchKind)>],
        full_is_canonical: bool,
        start_from: usize,
        lexicon: &Lexicon,
        user_store: &UserStore,
        app_bundle_id: &str,
        now_secs: u64,
        is_dev_app: bool,
        edges: &mut [Vec<LatticeEdge>],
    ) {
        type EdgeVisit = (usize, usize, SmallVec<[SyllableId; 16]>, f32, MatchKind);
        let n = lower.len();
        let full_exact_seg = n >= 6 && full_is_canonical;
        for start in start_from..n {
            let mut stack: Vec<EdgeVisit> = Vec::new();
            for &(end1, id1, cost1, kind1) in &syl_edges[start] {
                let mut seq = SmallVec::new();
                seq.push(id1);
                stack.push((end1, start, seq, cost1, kind1));
            }

            while let Some((cur_end, last_syl_start, seq, acc_cost, acc_kind)) = stack.pop() {
                let raw_slice = &lower[start..cur_end];
                let take_limit = if start == 0 && seq.len() == 1 {
                    34
                } else if seq.len() == 1 {
                    if acc_kind == MatchKind::Exact {
                        if n >= 16 { 16 } else { 26 }
                    } else {
                        4
                    }
                } else {
                    8
                };
                let entries: Vec<WordEntry> = lexicon.lookup_exact_with_limit(&seq, take_limit);
                for entry in entries {
                    let is_single_char = entry.surface.chars().count() == 1;
                    // Anti-Cold-Word & Single-Syllable Exact Dominance:
                    // 1) Never inject cold fuzzy single characters (`耕`, `梗`, `绠`, `郠`) when
                    //    typing a single syllable (`gen`); keep only ultra-common chars (`更`) with
                    //    a `-1.65` penalty so exact chars (`跟`, `根`) always take #1 and #2!
                    // 2) Suppress 1-char typo guesses on already-valid single-syllable inputs!
                    let single_non_exact_pen = if is_single_char && seq.len() == 1 {
                        match acc_kind {
                            MatchKind::Fuzzy => {
                                let min_lp = if start == 0 && cur_end == n {
                                    -4.15
                                } else {
                                    -3.85
                                };
                                if entry.log_prob < min_lp {
                                    continue;
                                }
                                -1.65
                            }
                            MatchKind::TypoCorrected => {
                                if start == 0
                                    && cur_end == n
                                    && chime_phonetics::is_valid_syllable(raw_slice)
                                {
                                    continue;
                                }
                                if entry.log_prob < -4.15 {
                                    continue;
                                }
                                -0.95
                            }
                            _ => 0.0,
                        }
                    } else {
                        0.0
                    };

                    let tech_bonus = if is_dev_app && entry.is_tech_term {
                        0.45
                    } else {
                        0.0
                    };
                    // Scope personal habits carefully:
                    // - Single-character habits apply ONLY to 1-syllable queries (`[-1.5, 1.35]`).
                    // - Multi-character habits on internal sub-edges of a longer sentence are
                    //   tightly bounded (`[-0.60, 0.65]`) so an everyday 2-char habit (`几个`) can
                    //   never tear apart a valid 3-char word (`这几个`) or drown out LM scores!
                    // - Exact full-span matches (`start == 0 && cur_end == n`) are capped at
                    //   `[-1.50, 2.20]` so habits promote preferred words without pushing valid
                    //   homophones outside Stage-2's neural reranking window.
                    let is_full_span_edge = start == 0 && cur_end == n;
                    let user_bonus = if is_single_char && !is_full_span_edge {
                        0.0
                    } else {
                        let raw_boost = user_store.score_boost(
                            raw_slice,
                            &entry.surface,
                            app_bundle_id,
                            now_secs,
                        );
                        if is_single_char {
                            raw_boost.clamp(-1.5, 1.35)
                        } else if is_full_span_edge {
                            raw_boost.clamp(-1.5, 2.20)
                        } else {
                            raw_boost.clamp(-0.60, 0.65)
                        }
                    };
                    // Information-theoretic frequency-calibrated lexical cohesion bonus:
                    // Genuine common compounds (`现在 -3.3`, `方案 -3.7`, `安静 -4.3`) receive
                    // strong multi-syllable cohesion, while rare proper names (`李德 -5.45`, `得数
                    // -5.50`, `龋齿 -6.10`, `童一剑 -6.42`) receive near-zero bonus so they never
                    // hijack adjacent grammatical clitics (`里 + 的`, `去 + 吃`, `同 + 一间`)!
                    #[allow(clippy::cast_precision_loss)]
                    let word_len_bonus = match seq.len() {
                        0 | 1 => 0.0,
                        2 | 3 => {
                            let cohesion = ((entry.log_prob + 5.55) / 1.65).clamp(0.05, 1.0);
                            let embedded_non_exact =
                                if !(start == 0 && cur_end == n) && acc_kind != MatchKind::Exact {
                                    if full_exact_seg { -1.35 } else { -0.45 }
                                } else {
                                    0.0
                                };
                            ((seq.len() - 1) as f32) * 0.72 * cohesion + embedded_non_exact
                        }
                        len => {
                            let base = 2.05 + ((len - 4) as f32) * 1.08;
                            if !(start == 0 && cur_end == n) && acc_kind != MatchKind::Exact {
                                base - 1.65
                            } else {
                                base
                            }
                        }
                    };
                    edges[start].push(LatticeEdge {
                        end: cur_end,
                        surface: entry.surface,
                        score: entry.log_prob
                            + acc_cost
                            + single_non_exact_pen
                            + word_len_bonus
                            + tech_bonus
                            + user_bonus,
                        kind: acc_kind,
                        is_english: false,
                    });
                }

                // Allow up to 16-syllable exact idioms, poems, merged Song Ci clauses & tongue
                // twisters (`念去去，千里烟波`, `君不见黄河之水天上来`,
                // `蓦然回首那人却在灯火阑珊处`), gated at every step by $O(\log N)$ prefix
                // existence check!
                if seq.len() < 16 && lexicon.has_longer_pinyin_prefix(&seq) {
                    let has_sep = cur_end < n && lower.as_bytes()[cur_end] == b'\'';
                    let next_pos = if has_sep { cur_end + 1 } else { cur_end };
                    if next_pos < n {
                        for &(end2, id2, cost2, kind2) in &syl_edges[next_pos] {
                            // Never chain multiple motor-slip typos inside a single word (`O(K^2)`
                            // explosion)!
                            if acc_kind == MatchKind::TypoCorrected
                                && kind2 == MatchKind::TypoCorrected
                            {
                                continue;
                            }
                            // Mild hiatus preference (`-0.35`) when a multi-syllable dictionary
                            // word splits a potential single syllable (`xian` -> `西安`, `jie` ->
                            // `饥饿`) without an apostrophe, so single-syllable words (`先`, `姐`)
                            // win standalone while established compounds (`去西安旅行`, `忍受饥饿`)
                            // remain competitive in context!
                            let hiatus_pen = if !has_sep
                                && chime_phonetics::canonical_syllable(id2)
                                    .bytes()
                                    .next()
                                    .is_some_and(|b| matches!(b, b'a' | b'o' | b'e'))
                                && lookup_syllable(&lower[last_syl_start..end2]).is_some()
                            {
                                -0.35
                            } else {
                                0.0
                            };
                            let mut next_seq = seq.clone();
                            next_seq.push(id2);
                            let merged_kind = merge_match_kind(acc_kind, kind2);
                            stack.push((
                                end2,
                                next_pos,
                                next_seq,
                                acc_cost + cost2 + hiatus_pen,
                                merged_kind,
                            ));
                        }
                    }
                }
            }
        }
    }

    fn prune_bucket_once(
        target: &mut Vec<u32>,
        nodes: &[BeamNode],
        beam_width: usize,
        scratch: &mut PruneScratch,
    ) {
        if target.len() <= 1 {
            return;
        }
        // O(K) in-place deduplication by `(text_hash, char_count)`, keeping the highest-scoring
        // node per surface across all incoming edges that landed at this byte position.
        scratch.dedup.clear();
        let mut write_idx = 0usize;
        for read_idx in 0..target.len() {
            let cand_id = target[read_idx];
            let cand = nodes[cand_id as usize];
            let key = (cand.text_hash, cand.char_count);
            if let Some(&slot_idx) = scratch.dedup.get(&key) {
                if cand.score > nodes[target[slot_idx] as usize].score {
                    target[slot_idx] = cand_id;
                }
            } else {
                scratch.dedup.insert(key, write_idx);
                target[write_idx] = cand_id;
                write_idx += 1;
            }
        }
        target.truncate(write_idx);

        target.sort_by(|&a, &b| nodes[b as usize].score.total_cmp(&nodes[a as usize].score));
        if target.len() <= beam_width {
            return;
        }

        // Zero-allocation multi-scale diverse beam pruning using rolling `u64` prefix hashes:
        // 1) Cap any 2-char opening (`head2_hash`) at 12 slots;
        // 2) Cap any `(char_len - 2)` prefix (`prev2_hash`, when `char_len >= 5`) at 8/3 slots;
        // 3) Cap `(char_len - 1)` stem (`prev1_hash`) at 8/1/2 slots!
        scratch.kept.clear();
        scratch.overflow.clear();
        scratch.stem_counts.clear();
        scratch.pre2_counts.clear();
        scratch.head_counts.clear();
        let mut top_stem: Option<u64> = None;
        let mut top_pre2: Option<u64> = None;

        for &nid in target.iter() {
            if scratch.kept.len() >= beam_width {
                break;
            }
            let st = nodes[nid as usize];
            let char_count = st.char_count;
            if char_count >= 4 {
                let hc = scratch.head_counts.entry(st.head2_hash).or_insert(0);
                if *hc >= 12 {
                    scratch.overflow.push(nid);
                    continue;
                }
                *hc += 1;
            }
            if char_count >= 5 {
                if top_pre2.is_none() {
                    top_pre2 = Some(st.prev2_hash);
                }
                let pre2_cap = if top_pre2 == Some(st.prev2_hash) {
                    8
                } else {
                    3
                };
                let pc = scratch.pre2_counts.entry(st.prev2_hash).or_insert(0);
                if *pc >= pre2_cap {
                    scratch.overflow.push(nid);
                    continue;
                }
                *pc += 1;
            }
            if char_count >= 3 {
                if top_stem.is_none() {
                    top_stem = Some(st.prev1_hash);
                }
                let cap = if top_stem == Some(st.prev1_hash) {
                    8
                } else if char_count <= 4 {
                    1
                } else {
                    2
                };
                let count = scratch.stem_counts.entry(st.prev1_hash).or_insert(0);
                if *count >= cap {
                    scratch.overflow.push(nid);
                    continue;
                }
                *count += 1;
            }
            scratch.kept.push(nid);
        }

        for &nid in &scratch.overflow {
            if scratch.kept.len() >= beam_width {
                break;
            }
            scratch.kept.push(nid);
        }
        target.clear();
        target.extend_from_slice(&scratch.kept);
    }
}

struct PruneScratch {
    dedup: HashMap<(u64, u16), usize>,
    kept: Vec<u32>,
    overflow: Vec<u32>,
    stem_counts: HashMap<u64, u8>,
    pre2_counts: HashMap<u64, u8>,
    head_counts: HashMap<u64, u8>,
}

impl PruneScratch {
    fn with_capacity(beam_width: usize) -> Self {
        Self {
            dedup: HashMap::with_capacity(beam_width * 8),
            kept: Vec::with_capacity(beam_width),
            overflow: Vec::with_capacity(beam_width * 2),
            stem_counts: HashMap::with_capacity(beam_width),
            pre2_counts: HashMap::with_capacity(beam_width),
            head_counts: HashMap::with_capacity(beam_width),
        }
    }
}

#[inline]
fn node_surface<'a>(
    node_id: u32,
    nodes: &[BeamNode],
    edges_by_start: &'a [Vec<LatticeEdge>],
    seed_fallback: &'a str,
) -> &'a str {
    if node_id == u32::MAX {
        return seed_fallback;
    }
    let nd = nodes[node_id as usize];
    if nd.edge_start == u16::MAX {
        return seed_fallback;
    }
    &edges_by_start[usize::from(nd.edge_start)][usize::from(nd.edge_idx)].surface
}

fn materialize_node_text(
    node_id: u32,
    nodes: &[BeamNode],
    edges_by_start: &[Vec<LatticeEdge>],
    pangu_spacing: bool,
) -> String {
    let mut chain: SmallVec<[&LatticeEdge; 16]> = SmallVec::new();
    let mut cur = node_id;
    while cur != u32::MAX {
        let nd = nodes[cur as usize];
        if nd.edge_start == u16::MAX {
            break;
        }
        chain.push(&edges_by_start[usize::from(nd.edge_start)][usize::from(nd.edge_idx)]);
        cur = nd.parent;
    }
    let mut out = String::with_capacity(chain.len() * 6);
    let mut prev_is_english = false;
    for (idx, edge) in chain.iter().rev().enumerate() {
        if idx > 0
            && pangu_spacing
            && (prev_is_english != edge.is_english)
            && !out.ends_with(' ')
            && !edge.surface.starts_with(' ')
        {
            out.push(' ');
        }
        out.push_str(&edge.surface);
        prev_is_english = edge.is_english;
    }
    out
}

#[inline]
const fn ascii_letter_bit(byte: u8) -> u32 {
    if byte.is_ascii_lowercase() {
        1_u32 << (byte - b'a')
    } else {
        0
    }
}

/// Computes the 26-bit mask of lowercase ASCII letters that can start a canonical Full Pinyin
/// syllable (all letters except `'i'`, `'u'`, and `'v'`).
fn full_pinyin_start_mask() -> u32 {
    let mut mask = 0_u32;
    for b in b'a'..=b'z' {
        let buf = [b];
        if let Ok(s) = std::str::from_utf8(&buf)
            && (chime_phonetics::is_valid_syllable(s)
                || chime_phonetics::is_proper_syllable_prefix(s))
        {
            mask |= ascii_letter_bit(b);
        }
    }
    mask
}

/// Computes the 26-bit mask of lowercase ASCII letters `c` such that `prefix + c` is either a
/// valid Mandarin Pinyin syllable (including `lue`/`nue`) or a proper prefix of one.
fn full_pinyin_continuation_mask(prefix: &str) -> u32 {
    if prefix.is_empty() || prefix.len() > 5 {
        return 0;
    }
    let mut buf = [0_u8; 6];
    let len = prefix.len();
    buf[..len].copy_from_slice(prefix.as_bytes());
    let mut mask = 0_u32;
    for b in b'a'..=b'z' {
        buf[len] = b;
        if let Ok(cand) = std::str::from_utf8(&buf[..=len])
            && (chime_phonetics::is_valid_syllable(cand)
                || matches!(cand, "lue" | "nue")
                || chime_phonetics::is_proper_syllable_prefix(cand))
        {
            mask |= ascii_letter_bit(b);
        }
    }
    mask
}

/// Computes a 26-bit lowercase ASCII mask (`bit 0 = 'a' .. bit 25 = 'z'`) of letters that can
/// validly continue the trailing partial syllable in `raw_buffer` under `scheme` (or start a new
/// syllable when `raw_buffer` ends at a complete syllable boundary).
///
/// Returns `0` when `raw_buffer` is empty or represents non-Pinyin / uppercase / code-switch
/// input so callers apply zero Pinyin bias in neutral or English contexts.
#[must_use]
pub fn valid_next_pinyin_keys(raw_buffer: &str, scheme: ShuangpinScheme) -> u32 {
    if raw_buffer.is_empty() || raw_buffer.bytes().any(|b| b.is_ascii_uppercase()) {
        return 0;
    }
    let allow_semicolon = scheme == ShuangpinScheme::Microsoft;
    if !raw_buffer
        .bytes()
        .all(|b| b.is_ascii_lowercase() || b == b'\'' || (allow_semicolon && b == b';'))
    {
        return 0;
    }

    let tail = raw_buffer.rsplit('\'').next().unwrap_or("");
    if scheme != ShuangpinScheme::Full {
        let mut mask = 0_u32;
        if tail.len() & 1 == 1 {
            let first = tail.as_bytes()[tail.len() - 1];
            for second in b'a'..=b'z' {
                if !expand_shuangpin_pair(scheme, first, second).is_empty() {
                    mask |= ascii_letter_bit(second);
                }
            }
        } else {
            for first in b'a'..=b'z' {
                if !expand_shuangpin_initial(scheme, first).is_empty() {
                    mask |= ascii_letter_bit(first);
                }
            }
        }
        return mask;
    }

    let start_mask = full_pinyin_start_mask();
    if tail.is_empty() {
        return start_mask;
    }

    let bytes = tail.as_bytes();
    let len = bytes.len();
    let mut reach = vec![0_u8; len + 1];
    reach[0] = 1;
    for i in 0..len {
        let state = reach[i];
        if state == 0 {
            continue;
        }
        let max_l = (len - i).min(6);
        for l in 1..=max_l {
            let sub = &tail[i..i + l];
            if !(chime_phonetics::is_valid_syllable(sub) || matches!(sub, "lue" | "nue")) {
                continue;
            }
            if l == 1 && matches!(bytes[i], b'a' | b'e' | b'o') && (state & 1) == 0 {
                continue;
            }
            let ends_vowel = matches!(bytes[i + l - 1], b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
            reach[i + l] |= if ends_vowel { 2 } else { 1 };
        }
    }

    let mut mask = 0_u32;
    for s in len.saturating_sub(5)..len {
        if reach[s] == 0 {
            continue;
        }
        if matches!(bytes[s], b'a' | b'e' | b'o') && (reach[s] & 1) == 0 {
            continue;
        }
        mask |= full_pinyin_continuation_mask(&tail[s..len]);
    }
    if reach[len] != 0 {
        mask |= start_mask;
    }
    if mask != 0 {
        return mask;
    }

    for s in len.saturating_sub(5)..len {
        let cont = full_pinyin_continuation_mask(&tail[s..len]);
        if cont != 0 {
            return cont;
        }
    }
    for s in len.saturating_sub(6)..len {
        let sub = &tail[s..len];
        if chime_phonetics::is_valid_syllable(sub) || matches!(sub, "lue" | "nue") {
            return start_mask;
        }
    }
    0
}

/// Returns `true` when a long lowercase Full-Pinyin string (`n >= 9`) consists of a canonically
/// segmentable prefix followed by an unfinished `1..=5`-byte Mandarin syllable prefix (such as
/// `...gongyuanz`, `...jintia`, `...zhon`), keeping incremental caching hot and preventing
/// quadratic typo/English-spellcheck explosions mid-sentence.
fn is_mid_syllable_canonical_long(lower: &str) -> bool {
    let n = lower.len();
    if n < 9 || !lower.bytes().all(|b| b.is_ascii_lowercase()) {
        return false;
    }
    let max_tail = (n - 4).min(5);
    for tail_len in 1..=max_tail {
        let split = n - tail_len;
        if chime_phonetics::is_proper_syllable_prefix(&lower[split..])
            && chime_phonetics::can_segment_exact(&lower[..split])
        {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shuangpin_mixes_multiple_omitted_finals_with_complete_pairs() {
        let mut lex = Lexicon::default();
        for (text, pinyin) in [
            ("第一", "di yi"),
            ("个", "ge"),
            ("是", "shi"),
            ("什么", "shen me"),
            ("东西", "dong xi"),
            ("呢", "ne"),
        ] {
            lex.insert_pinyin_word(text, pinyin, -2.0, false);
        }
        let dec = LatticeDecoder::new();
        let store = UserStore::new();
        for scheme in [
            ShuangpinScheme::Xiaohe,
            ShuangpinScheme::Ziranma,
            ShuangpinScheme::Microsoft,
        ] {
            let ctx = DecodeContext {
                scheme,
                ..Default::default()
            };
            for (keys, kind) in [
                ("dyigeuiufmdsxne", MatchKind::Abbreviation),
                ("dyigeuiufmedsxne", MatchKind::Abbreviation),
                ("d'yigeuiufmdsxne", MatchKind::Abbreviation),
                ("diyigeuiufmedsxine", MatchKind::Exact),
            ] {
                let cands = dec.decode(keys, &lex, &store, &ctx);
                assert_eq!(
                    (&*cands[0].text, cands[0].kind, cands[0].consumed_bytes),
                    ("第一个是什么东西呢", kind, keys.len()),
                    "{scheme:?}: {keys}"
                );
            }
        }
    }

    #[test]
    fn shuangpin_trailing_initial_is_selectable_until_the_final_is_typed() {
        let mut lex = Lexicon::default();
        for (text, pinyin) in [
            ("的", "de"),
            ("大", "da"),
            ("时候", "shi hou"),
            ("其他", "qi ta"),
        ] {
            lex.insert_pinyin_word(text, pinyin, -2.0, false);
        }
        let dec = LatticeDecoder::new();
        let store = UserStore::new();
        for scheme in [
            ShuangpinScheme::Xiaohe,
            ShuangpinScheme::Ziranma,
            ShuangpinScheme::Microsoft,
        ] {
            let ctx = DecodeContext {
                scheme,
                ..Default::default()
            };
            for (keys, expected) in [("d", "的"), ("d", "大"), ("uih", "时候"), ("qit", "其他")]
            {
                let cands = dec.decode(keys, &lex, &store, &ctx);
                assert!(
                    cands.iter().take(5).any(|c| c.text == expected
                        && c.consumed_bytes == keys.len()
                        && c.kind == MatchKind::Abbreviation),
                    "{scheme:?}: {keys} -> {cands:?}"
                );
            }
            let complete = dec.decode("de", &lex, &store, &ctx);
            assert_eq!(complete[0].text, "的");
            assert_eq!(complete[0].kind, MatchKind::Exact);
            assert!(!complete.iter().any(|c| c.text == "大"));
        }
    }

    #[test]
    fn test_should_decode_modeless_chinese_english_mixed_sentence() {
        let lex = Lexicon::with_builtin_seed();
        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();

        let cands = dec.decode("woshiyongmacoshegithub", &lex, &store, &ctx);
        assert_eq!(
            cands.first().map(|c| c.text.as_str()),
            Some("我使用 macOS 和 GitHub")
        );
        // Should also expose step-by-step prefix word candidates (`我`).
        assert!(
            cands
                .iter()
                .any(|c| c.text == "我" && c.consumed_bytes < 22)
        );
    }

    #[test]
    fn test_should_auto_correct_transposition_and_neighbor_typos() {
        let lex = Lexicon::with_builtin_seed();
        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();

        let cands = dec.decode("shaungpin", &lex, &store, &ctx);
        assert_eq!(cands[0].text, "双拼");
        assert_eq!(cands[0].kind, MatchKind::TypoCorrected);

        let cands2 = dec.decode("nohao", &lex, &store, &ctx);
        assert_eq!(cands2[0].text, "你好");
    }

    #[test]
    fn test_should_freeze_first_candidate_after_anti_jitter_window() {
        let initial = vec![
            Candidate {
                text: "亮化".into(),
                score: -4.0,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
            Candidate {
                text: "量化".into(),
                score: -4.2,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
            Candidate {
                text: "两话".into(),
                score: -4.5,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
        ];
        let late_rerank = vec![
            Candidate {
                text: "两话".into(),
                score: -1.5,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
            Candidate {
                text: "量化".into(),
                score: -2.0,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
            Candidate {
                text: "亮化".into(),
                score: -4.0,
                kind: MatchKind::Exact,
                consumed_bytes: 8,
            },
        ];

        let guarded = apply_anti_jitter_freeze_window(&initial, late_rerank, 75, 60);
        // Freeze ALL visible first-page slots (1..=5) after freeze window so pressing `2` or `3`
        // NEVER commits a silently swapped word!
        assert_eq!(guarded[0].text, "亮化");
        assert_eq!(guarded[1].text, "量化");
        assert_eq!(guarded[2].text, "两话");
    }

    #[test]
    fn test_should_enforce_classifier_syntax_and_prefix_diverse_beam_for_woshiyigebing() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("卧室", "wo shi", -4.62, false);
        lex.insert_pinyin_word("我试", "wo shi", -4.91, false);
        lex.insert_pinyin_word("我市", "wo shi", -5.17, false);
        lex.insert_pinyin_word("并", "bing", -2.82, false);
        lex.insert_english_term("chile", -5.40, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();

        let cands = dec.decode("woshiyigebing", &lex, &store, &ctx);
        assert_eq!(cands[0].text, "我是一个兵");
        // On a 5-char sentence, Slot #2..#5 immediately offer word-by-word prefix candidates
        // (`我是`, ...), while alternative full-sentence beams (`我是一个饼`) remain in the
        // full-span pool for Stage-2 neural reranking & later pages without dangling `并`!
        assert_eq!(cands[1].text, "我是");
        let full_texts: Vec<&str> = cands
            .iter()
            .filter(|c| c.consumed_bytes == "woshiyigebing".len())
            .map(|c| c.text.as_str())
            .collect();
        assert!(
            full_texts.contains(&"我是一个饼"),
            "expected 我是一个饼 in full-span candidate pool, got {full_texts:?}"
        );
        assert!(
            !full_texts.iter().take(6).any(|t| t.ends_with('并')),
            "dangling conjunction 并 after classifier 一个 must not enter top-6 full beams: \
             {full_texts:?}"
        );

        let cands_chile = dec.decode("chilelianggebing", &lex, &store, &ctx);
        assert!(
            !cands_chile[0].text.contains("chile"),
            "embedded /usr/share/dict/words entry chile must not hijack 吃了: {:?}",
            cands_chile[0].text
        );
    }

    #[test]
    fn test_should_auto_correct_english_typos_in_chinese_and_mixed_sentences() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("这个", "zhe ge", -2.55, false);
        lex.insert_pinyin_word("部署", "bu shu", -3.45, true);
        lex.insert_pinyin_word("到", "dao", -2.65, false);
        lex.insert_pinyin_word("我们", "wo men", -2.20, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();

        // 1. Standalone English misspellings in Chinese mode (`reivew`, `definately`, `kubernets`)
        assert_eq!(dec.decode("reivew", &lex, &store, &ctx)[0].text, "review");
        assert_eq!(
            dec.decode("definately", &lex, &store, &ctx)[0].text,
            "definitely"
        );
        assert_eq!(
            dec.decode("kubernets", &lex, &store, &ctx)[0].text,
            "Kubernetes"
        );
        assert_eq!(dec.decode("Teh", &lex, &store, &ctx)[0].text, "The");

        // 2. Mixed Chinese-English sentences with misspelled English spans!
        assert_eq!(
            dec.decode("bangworeivewzhegepr", &lex, &store, &ctx)[0].text,
            "帮我 review 这个 PR"
        );
        assert_eq!(
            dec.decode("bushudaokubernets", &lex, &store, &ctx)[0].text,
            "部署到 Kubernetes"
        );

        // 3. Canonical Chinese Pinyin homographs (`women` -> `我们`) must never be displaced!
        assert_eq!(dec.decode("women", &lex, &store, &ctx)[0].text, "我们");
    }

    #[test]
    fn test_should_prevent_gui_hijack_and_promote_single_chars_on_oov_yuguigou() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("与", "yu", -2.80, false);
        lex.insert_pinyin_word("于", "yu", -3.35, false);
        lex.insert_pinyin_word("玉", "yu", -4.20, false);
        lex.insert_pinyin_word("鬼", "gui", -4.60, false);
        lex.insert_pinyin_word("桂", "gui", -4.75, false);
        lex.insert_pinyin_word("狗", "gou", -4.30, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let dev_ctx = DecodeContext {
            app_bundle_id: "com.mitchellh.ghostty",
            ..DecodeContext::default()
        };

        let cands = dec.decode("yuguigou", &lex, &store, &dev_ctx);
        assert!(
            !cands[0].text.contains("GUI"),
            "lowercase Pinyin yuguigou must not be hijacked by GUI: {:?}",
            cands[0].text
        );
        // On OOV fragmented `yuguigou`, leading single chars (`与`, `于`, `玉`) must appear in the
        // very first row (`top 5`) instead of being buried behind 25 Cartesian-product phrases!
        let top5: Vec<&str> = cands.iter().take(5).map(|c| c.text.as_str()).collect();
        assert!(
            top5.contains(&"玉"),
            "expected leading single char 玉 in top-5 on OOV yuguigou, got {top5:?}"
        );

        let gui_cands = dec.decode("gui", &lex, &store, &dev_ctx);
        assert_ne!(
            gui_cands[0].text, "GUI",
            "lowercase standalone gui should put Chinese char above GUI: {:?}",
            gui_cands[0].text
        );
    }

    #[test]
    fn test_should_recover_touch_neighbor_near_miss_with_2d_hints() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("我的", "wo de", -2.10, false);
        lex.insert_pinyin_word("我大", "wo da", -6.50, false);
        lex.insert_pinyin_word("你好", "ni hao", -2.00, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();

        // User tapped `woda` intending `wode`, with thumb landing near the `a`/`e` boundary.
        let mut hints = vec![TouchKeyHint::default(); 4];
        hints[3] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'e',
                cost: 0.20,
            }]),
        };
        let ctx = DecodeContext {
            touch_hints: &hints,
            ..DecodeContext::default()
        };
        let cands = dec.decode("woda", &lex, &store, &ctx);
        assert!(
            cands.iter().take(3).any(|c| c.text == "我的"),
            "2D touch hints should surface 我的 near top for near-miss woda: {cands:?}"
        );
    }

    #[test]
    fn test_should_not_let_touch_neighbor_hijack_exact_pinyin_word() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("太忙", "tai mang", -5.64, false);
        lex.insert_pinyin_word("太郎", "tai lang", -4.87, false);
        lex.insert_pinyin_word("太芒", "tai mang", -7.20, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();

        // User typed exact `taimang`, with a mild neighbor hint `m -> l` (e.g. from right-edge
        // thumb drift). Because `mang` is already an exact valid syllable, `l` must NOT outrank
        // `太忙`!
        let mut hints = vec![TouchKeyHint::default(); 7];
        hints[3] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'l',
                cost: 0.15,
            }]),
        };
        let ctx = DecodeContext {
            touch_hints: &hints,
            ..DecodeContext::default()
        };
        let cands = dec.decode("taimang", &lex, &store, &ctx);
        assert_eq!(
            cands.first().map(|c| c.text.as_str()),
            Some("太忙"),
            "exact pinyin 太忙 must outrank touch-neighbor 太郎: {cands:?}"
        );
    }

    #[test]
    fn test_should_decode_mixed_jianpin_quanpin_and_limit_long_sentence_candidates() {
        let mut lex = Lexicon::with_builtin_seed();
        lex.insert_pinyin_word("可以", "ke yi", -2.5, false);
        lex.insert_pinyin_word("愧", "kui", -5.2, false);
        lex.insert_pinyin_word("不是", "bu shi", -2.4, false);
        lex.insert_pinyin_word("怎么", "zen me", -2.6, false);
        lex.insert_pinyin_word("现在", "xian zai", -2.7, false);
        lex.insert_pinyin_word("知道", "zhi dao", -2.5, false);
        lex.insert_pinyin_word("找到", "zhao dao", -3.2, false);
        lex.insert_pinyin_word("你", "ni", -2.1, false);
        lex.insert_pinyin_word("今天", "jin tian", -2.5, false);
        lex.insert_pinyin_word("今天下午", "jin tian xia wu", -3.2, false);
        lex.insert_pinyin_word("我们", "wo men", -2.3, false);
        lex.insert_pinyin_word("一起", "yi qi", -2.6, false);
        lex.insert_pinyin_word("去", "qu", -2.2, false);
        lex.insert_pinyin_word("区", "qu", -3.5, false);
        lex.insert_pinyin_word("取", "qu", -3.6, false);
        lex.insert_pinyin_word("吃饭", "chi fan", -2.8, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();

        // 1. Mixed Jianpin + Quanpin (`kyi` -> `可以`, `nikyi` -> `你可以`, `bshi` -> `不是`, `zme`
        //    -> `怎么`, `zhdao` -> `知道`, `xianz` -> `现在`) consumes the FULL byte span!
        let kyi = dec.decode("kyi", &lex, &store, &ctx);
        assert_eq!(kyi[0].text, "可以");
        assert_eq!(kyi[0].consumed_bytes, 3);
        let nikyi = dec.decode("nikyi", &lex, &store, &ctx);
        assert_eq!(nikyi[0].text, "你可以");
        assert_eq!(nikyi[0].consumed_bytes, 5);
        assert_eq!(dec.decode("bshi", &lex, &store, &ctx)[0].text, "不是");
        assert_eq!(dec.decode("zme", &lex, &store, &ctx)[0].text, "怎么");
        assert_eq!(dec.decode("zhdao", &lex, &store, &ctx)[0].text, "知道");
        assert_eq!(dec.decode("xianz", &lex, &store, &ctx)[0].text, "现在");

        // 2. Long sentences (`>= 5` chars) show ONLY #1 full-sentence prediction, immediately
        //    followed by word-by-word prefix candidates (`今天下午`, `今天`, ...) in Slots #2..#5!
        let long_q = "jintianxiawuwomenyiqiquchifan";
        let long_cands = dec.decode(long_q, &lex, &store, &ctx);
        assert_eq!(long_cands[0].text, "今天下午我们一起去吃饭");
        assert_eq!(long_cands[0].consumed_bytes, long_q.len());
        assert!(
            long_cands[1].consumed_bytes < long_q.len(),
            "slot #2 on long sentence must be a prefix word candidate, got {:?}",
            long_cands[1]
        );
        assert_eq!(long_cands[1].text, "今天下午");
        assert_eq!(long_cands[2].text, "今天");
    }

    #[test]
    fn test_single_syllable_exposes_all_homophones_beyond_top_36() {
        let mut lex = Lexicon::new();
        let yan_chars = [
            "言", "演", "烟", "眼", "盐", "严", "沿", "研", "验", "岩", "艳", "颜", "延", "铅",
            "厌", "炎", "彦", "燕", "焉", "宴", "淹", "阎", "腌", "晏", "殷", "阉", "掩", "咽",
            "谚", "雁", "妍", "谳", "衍", "焰", "闫", "俨", "偃", "檐", "砚", "嫣", "兖", "湮",
            "奄", "魇", "堰", "咽", "琰",
        ];
        for (i, &ch) in yan_chars.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            lex.insert_pinyin_word(ch, "yan", -3.0 - (i as f32) * 0.05, false);
        }
        // Also populate 2-syllable completions to ensure they never push out #31+ single chars.
        for (i, &w) in [
            "研究", "严重", "颜色", "眼睛", "延迟", "延续", "严格", "验证",
        ]
        .iter()
        .enumerate()
        {
            #[allow(clippy::cast_precision_loss)]
            lex.insert_pinyin_word(w, "yan jiu", -2.5 - (i as f32) * 0.1, false);
        }

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();
        let cands = dec.decode("yan", &lex, &store, &ctx);
        for target in ["言", "妍", "衍", "焰", "闫", "檐", "砚", "嫣", "堰", "琰"] {
            assert!(
                cands.iter().any(|c| c.text == target),
                "expected single-syllable yan to include `{target}`, total={}",
                cands.len()
            );
        }
        // Exhaustive Unicode CJK fallback: characters not even in `lex` (`玙`, `晟`, `晗`, `犇`)
        // remain reachable strictly AFTER corpus-ranked characters!
        let yan_idx_yan = cands.iter().position(|c| c.text == "言").unwrap_or(999);
        let yan_idx_nv = cands.iter().position(|c| c.text == "妍").unwrap_or(999);
        assert!(yan_idx_yan < yan_idx_nv);
        assert!(
            dec.decode("yu", &lex, &store, &ctx)
                .iter()
                .any(|c| c.text == "玙")
        );
        assert!(
            dec.decode("sheng", &lex, &store, &ctx)
                .iter()
                .any(|c| c.text == "晟")
        );
        assert!(
            dec.decode("han", &lex, &store, &ctx)
                .iter()
                .any(|c| c.text == "晗")
        );
        assert!(
            dec.decode("ben", &lex, &store, &ctx)
                .iter()
                .any(|c| c.text == "犇")
        );
    }

    #[test]
    fn test_incremental_decode_cache_with_touch_hints_matches_uncached() {
        let mut lex = Lexicon::with_builtin_seed();
        for (surf, py, lp) in [
            ("今天", "jin tian", -2.40),
            ("今天下午", "jin tian xia wu", -3.00),
            ("我们", "wo men", -2.20),
            ("一起", "yi qi", -2.50),
            ("去", "qu", -2.10),
            ("公园", "gong yuan", -2.90),
            ("散步", "san bu", -3.10),
            ("吃饭", "chi fan", -2.70),
            ("我的", "wo de", -2.05),
            ("我大", "wo da", -6.40),
        ] {
            lex.insert_pinyin_word(surf, py, lp, false);
        }

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let full_input = "jintianxiawuwomenyiqiqugongyuansanbu";
        let mut hints = vec![TouchKeyHint::default(); full_input.len()];
        // Sprinkle realistic 2D touch-zone neighbors across both early (cached) and late spans.
        hints[2] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'm',
                cost: 0.35,
            }]),
        };
        hints[10] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'q',
                cost: 0.40,
            }]),
        };
        hints[22] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'i',
                cost: 0.30,
            }]),
        };
        hints[30] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'm',
                cost: 0.25,
            }]),
        };

        let mut cache = IncrementalDecodeCache::default();
        let mut saw_cache_reuse = false;
        for len in 1..=full_input.len() {
            let prefix = &full_input[..len];
            let ctx = DecodeContext {
                touch_hints: &hints[..len],
                ..DecodeContext::default()
            };
            let cached = dec.decode_incremental(prefix, &lex, &store, &ctx, &mut cache);
            let uncached = dec.decode(prefix, &lex, &store, &ctx);
            if cache.last_reuse_until() > 0 {
                saw_cache_reuse = true;
            }
            assert_eq!(
                cached, uncached,
                "cached vs uncached diverged with touch_hints at prefix `{prefix}` (len={len})"
            );
        }
        assert!(
            saw_cache_reuse,
            "expected IncrementalDecodeCache to reuse prefix state with non-empty touch_hints"
        );

        // Mutating an earlier touch hint must invalidate the cache instead of serving stale state.
        let mut mutated_hints = hints.clone();
        mutated_hints[2] = TouchKeyHint {
            neighbors: SmallVec::from_slice(&[chime_phonetics::TouchKeyAlt {
                key: b'b',
                cost: 0.15,
            }]),
        };
        let extended = format!("{full_input}a");
        mutated_hints.push(TouchKeyHint::default());
        let mutated_ctx = DecodeContext {
            touch_hints: &mutated_hints,
            ..DecodeContext::default()
        };
        let cached_after_mutation =
            dec.decode_incremental(&extended, &lex, &store, &mutated_ctx, &mut cache);
        assert_eq!(
            cache.last_reuse_until(),
            0,
            "mutated prefix touch_hints must invalidate cached prefix state"
        );
        let uncached_after_mutation = dec.decode(&extended, &lex, &store, &mutated_ctx);
        assert_eq!(cached_after_mutation, uncached_after_mutation);
    }

    #[test]
    fn test_valid_next_pinyin_keys_full_and_shuangpin() {
        let mask_of = |chars: &str| -> u32 {
            chars
                .bytes()
                .fold(0_u32, |acc, b| acc | (1_u32 << (b - b'a')))
        };

        // Empty and uppercase/English code-switch inputs stay neutral (`0`).
        assert_eq!(valid_next_pinyin_keys("", ShuangpinScheme::Full), 0);
        assert_eq!(valid_next_pinyin_keys("Hello", ShuangpinScheme::Full), 0);
        assert_eq!(valid_next_pinyin_keys("v1.0", ShuangpinScheme::Full), 0);

        // Full Pinyin unfinished partial syllables.
        assert_eq!(
            valid_next_pinyin_keys("zh", ShuangpinScheme::Full),
            mask_of("aeiou")
        );
        assert_eq!(
            valid_next_pinyin_keys("zho", ShuangpinScheme::Full),
            mask_of("nu")
        );
        assert_eq!(
            valid_next_pinyin_keys("zhon", ShuangpinScheme::Full),
            mask_of("g")
        );
        assert_eq!(
            valid_next_pinyin_keys("jintia", ShuangpinScheme::Full),
            mask_of("no")
        );
        assert_eq!(
            valid_next_pinyin_keys("j", ShuangpinScheme::Full),
            mask_of("iu")
        );

        // Complete syllable that cannot extend further (`zhong`) accepts any valid syllable start
        // (every letter except `i`, `u`, `v`).
        let zhong_mask = valid_next_pinyin_keys("zhong", ShuangpinScheme::Full);
        assert_eq!(zhong_mask & mask_of("iuv"), 0);
        assert_eq!(zhong_mask & mask_of("zgbshaoe"), mask_of("zgbshaoe"));

        // Explicit apostrophe boundary starts a fresh syllable.
        assert_eq!(
            valid_next_pinyin_keys("xi'", ShuangpinScheme::Full),
            zhong_mask
        );

        // Typo earlier in buffer still falls back to trailing partial syllable (`zhon` -> `g`).
        assert_eq!(
            valid_next_pinyin_keys("xxzhon", ShuangpinScheme::Full),
            mask_of("g")
        );

        // Xiaohe Shuangpin: after initial `a` (zero-initial lead), only `a/i/n/h/o` are valid.
        assert_eq!(
            valid_next_pinyin_keys("a", ShuangpinScheme::Xiaohe),
            mask_of("ainho")
        );
        // Xiaohe Shuangpin: after initial `u` (`sh`), `l` (`shuang`) is valid while `b` (`in`)
        // and `t` (`ue`) are invalid.
        let xh_u = valid_next_pinyin_keys("u", ShuangpinScheme::Xiaohe);
        assert_ne!(xh_u & mask_of("l"), 0);
        assert_eq!(xh_u & mask_of("bmnpqst"), 0);
        // After a completed Xiaohe pair (`ul` = `shuang`), next key starts a new pair.
        let xh_ul = valid_next_pinyin_keys("ul", ShuangpinScheme::Xiaohe);
        assert_ne!(xh_ul & mask_of("vuiab"), 0);

        // Microsoft Shuangpin: after zero-initial `o`,
        // `a`/`e`/`o`/`r`/`l`/`j`/`h`/`k`/`z`/`f`/`g`/`b` are valid; at even boundary, `a` and `e`
        // cannot start a Microsoft pair.
        let ms_o = valid_next_pinyin_keys("o", ShuangpinScheme::Microsoft);
        assert_eq!(ms_o, mask_of("aeorljhkzfgb"));
        let ms_even = valid_next_pinyin_keys("ud", ShuangpinScheme::Microsoft);
        assert_eq!(ms_even & mask_of("ae"), 0);
        assert_ne!(ms_even & mask_of("ovui"), 0);
    }

    #[test]
    fn test_single_rejection_demotes_without_vanishing_word() {
        let mut lex = Lexicon::new();
        lex.insert_pinyin_word("你好", "ni hao", -2.5, false);
        lex.insert_pinyin_word("你号", "ni hao", -3.8, false);
        lex.insert_pinyin_word("拟好", "ni hao", -4.2, false);
        lex.insert_pinyin_word("你", "ni", -2.0, false);
        lex.insert_pinyin_word("好", "hao", -2.1, false);

        let mut store = UserStore::new();
        // Simulate GitHub #49: user types `nihao` and picks #2 (`你号`) once.
        store.record_negative_feedback("nihao", "你好", "你号");
        store.record_commit("nihao", "你号", "com.apple.Notes", 1_000);

        let dec = LatticeDecoder::new();
        let ctx = DecodeContext {
            now_epoch_secs: 1_010,
            app_bundle_id: "com.apple.Notes",
            ..DecodeContext::default()
        };
        let cands = dec.decode("nihao", &lex, &store, &ctx);
        assert_eq!(cands[0].text, "你号");
        // Rejected word `你好` must remain immediately accessible on Page 1 — never vanished!
        assert!(
            cands.iter().take(5).any(|c| c.text == "你好"),
            "rejected word 你好 vanished from Page 1: {:?}",
            cands.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
        );
    }

    #[test]
    fn test_shuangpin_english_words_never_split_with_spurious_spaces() {
        let mut lex = Lexicon::new();
        // Seed generic + capitalized dictionary words mirroring GitHub #40 (`Ch rome`, `act ion`,
        // `mile stone`, `Ins ights`).
        lex.insert_english_term("Chrome", -4.2, true);
        lex.insert_english_term("Ch", -4.0, false);
        lex.insert_english_term("Rome", -4.5, false);
        lex.insert_english_term("action", -4.4, false);
        lex.insert_english_term("act", -4.0, false);
        lex.insert_english_term("ion", -4.3, false);
        lex.insert_english_term("milestone", -5.0, false);
        lex.insert_english_term("mile", -4.1, false);
        lex.insert_english_term("stone", -4.2, false);
        lex.insert_english_term("insights", -4.8, false);
        lex.insert_english_term("Ins", -4.0, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext {
            scheme: ShuangpinScheme::Xiaohe,
            ..DecodeContext::default()
        };

        for (query, expected) in [
            ("chrome", "Chrome"),
            ("action", "action"),
            ("milestone", "milestone"),
            ("insights", "insights"),
        ] {
            let cands = dec.decode(query, &lex, &store, &ctx);
            assert!(
                cands.iter().take(3).any(|c| c.text == expected),
                "expected intact {expected} for Shuangpin `{query}`, got {:?}",
                cands.iter().take(5).map(|c| &c.text).collect::<Vec<_>>()
            );
            assert!(
                !cands.first().is_some_and(|c| c.text.contains(' ')),
                "top candidate for Shuangpin `{query}` split with spurious space: {:?}",
                cands.first()
            );
        }
    }

    #[test]
    fn canonical_exact_pinyin_never_loses_slot_one_to_pack_typo_guess() {
        let mut lex = Lexicon::new();
        lex.insert_pinyin_word("语义", "yu yi", -4.8, false);
        lex.insert_pinyin_word("错误", "cuo wu", -4.6, false);
        // Simulate a 4-char `.imepack` classical poetry entry whose 3rd syllable (`cui`) is a
        // 1-key neighbor typo of `cuo`: single-edge score would naively beat 2-edge `语义 + 错误`.
        lex.insert_pinyin_word("羽衣催舞", "yu yi cui wu", -5.2, false);

        let store = UserStore::new();
        let dec = LatticeDecoder::new();
        let ctx = DecodeContext::default();
        let cands = dec.decode("yuyicuowu", &lex, &store, &ctx);

        assert_eq!(
            cands.first().map(|c| (c.text.as_str(), c.kind)),
            Some(("语义错误", MatchKind::Exact)),
            "canonical exact Pinyin must never be overridden by a TypoCorrected pack word in Frame-0: {:?}",
            cands.iter().take(5).collect::<Vec<_>>()
        );
    }
}
