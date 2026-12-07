//! Route A neural constrained beam dispatch, Bayesian fusion merge, and Stage-2 budget reranking
//! extracted from `crates/core/src/lib.rs` (`clade:RFC-64` M5.4).

use std::{
    collections::HashMap,
    time::{Duration, Instant},
};

use chime_decoder::{Candidate, MatchKind};
use chime_neural::{AsyncRerankHandle, RerankJob, RouteADecodeRequest, ScoringMode};
use chime_phonetics::{ShuangpinScheme, shuangpin::shuangpin_initial_mask};

use crate::{ChimeEngine, RouteADispatch, TimingBudgetConfig, has_incomplete_syllable_tail};

impl ChimeEngine {
    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn dispatch_route_a(
        &self,
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: &str,
        effective_left: &str,
        has_right_ctx: bool,
        raw_clone: &str,
        now_epoch_secs: u64,
        burst_coalesce_ms: u64,
        need_cache_checkpoint: bool,
        stage1_cands: &[Candidate],
    ) -> RouteADispatch {
        if !worker.has_constrained_decoder() || raw_clone.is_empty() {
            return RouteADispatch::NotEligible;
        }
        if (self.config.uppercase_triggers_english
            && raw_clone.bytes().any(|b| b.is_ascii_uppercase()))
            || raw_clone
                .bytes()
                .any(|b| b.is_ascii_digit() || matches!(b, b'.' | b'/' | b'_' | b'-'))
        {
            return RouteADispatch::NotEligible;
        }

        let lower_raw = raw_clone.to_ascii_lowercase();
        let has_left_ctx = !effective_left.trim().is_empty();
        let is_single_syl = self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);
        let is_single_syl_ctx = has_left_ctx && is_single_syl;

        // A lone consonant letter (`w`, `n`, `j`, `s`, ...) cannot form a valid Chinese syllable;
        // Stage-1 serves instant 1-letter candidates in <0.3ms with zero MLX CPU/GPU work.
        if raw_clone.len() == 1 && !is_single_syl {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        let mut extra_stage1_candidates: Vec<(String, f32, bool)> = Vec::new();
        let mut has_stage1_exact = false;
        let bm_cfg = self.tuning.beam;
        let ch_cfg = self.tuning.channel;
        for lc in stage1_cands {
            if lc.consumed_bytes == raw_clone.len()
                && matches!(
                    lc.kind,
                    MatchKind::Exact
                        | MatchKind::Fuzzy
                        | MatchKind::TypoCorrected
                        | MatchKind::Abbreviation
                )
            {
                let (chan_cost, is_exact) = match lc.kind {
                    MatchKind::Exact => {
                        has_stage1_exact = true;
                        (0.0, true)
                    }
                    MatchKind::Fuzzy => (
                        -(self.config.fuzzy.fuzzy_penalty + ch_cfg.fuzzy_extra_cost),
                        false,
                    ),
                    MatchKind::Abbreviation => (-1.35, false),
                    _ => (bm_cfg.swap_channel_cost, false),
                };
                if raw_clone.len() >= 2
                    && !is_single_syl
                    && extra_stage1_candidates.len() < 8
                    && !extra_stage1_candidates
                        .iter()
                        .any(|(t, _, _)| t == &lc.text)
                {
                    extra_stage1_candidates.push((lc.text.clone(), chan_cost, is_exact));
                }
            }
        }

        // While the user is mid-syllable (`zhejiged`, `zhongg`, `shangyib`, `wozijix`), the
        // trailing lone consonant (including `n`/`g`/`r` when it cannot extend the preceding
        // syllable) cannot finish a syllable and will be superseded in ~40ms by the next vowel.
        // Skipping doomed GPU dispatch keeps Stage-1 at < 0.3ms, prevents wasting Metal GPU/CPU
        // cycles on bogus multi-pass typo rescues, and preserves `RouteABeamCache` hot!
        let last_b = lower_raw.as_bytes().last().copied().unwrap_or(0);
        let is_exact_canonical = chime_phonetics::can_segment_exact(&lower_raw);
        let is_known_en = self.lexicon.is_known_valid_english(&lower_raw);
        let is_mid_syllable_partial = self.config.scheme == ShuangpinScheme::Full
            && raw_clone.len() >= 4
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !matches!(last_b, b'a' | b'e' | b'i' | b'o' | b'u' | b'v');
        let prev_is_canonical = is_mid_syllable_partial
            && (chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 1])
                || (lower_raw.len() >= 5
                    && matches!(&lower_raw[lower_raw.len() - 2..], "zh" | "ch" | "sh")
                    && chime_phonetics::can_segment_exact(&lower_raw[..lower_raw.len() - 2])));
        if prev_is_canonical {
            worker.cancel_in_flight_route_a();
            return RouteADispatch::SkipMidSyllable;
        }

        // Incomplete multi-letter syllable prefix (`zho`, `zhon`, `jintia`, `xua`, `qion`, `nia`)
        // that is NOT a pure consonant abbreviation (`wsm`, `srf`) and NOT a known English word:
        // defer with a 110 ms coalesce window instead of launching immediate multi-pass swap/typo
        // rescues! During continuous typing the next key supersedes it with ZERO CPU/GPU work,
        // while pausing on a genuine typo or half-jianpin still receives full Route A rescue.
        let is_pure_consonant_skel = (2..=6).contains(&lower_raw.len())
            && lower_raw
                .bytes()
                .all(|b| b.is_ascii_lowercase() && !matches!(b, b'a' | b'e' | b'i' | b'o' | b'u'));
        let is_incomplete_tail = self.config.scheme == ShuangpinScheme::Full
            && !has_stage1_exact
            && !is_exact_canonical
            && !is_known_en
            && !is_pure_consonant_skel
            && has_incomplete_syllable_tail(&lower_raw);

        // Never block the main thread waiting on an already-busy Metal GPU worker or during
        // continuous typing; adapt the coalesce window to the user's measured typing cadence
        // (`1.30 * ema_key_gap_ms`, clamped to `95..=215 ms`) so both fast (~105 ms/key) and
        // medium (~165 ms/key) typists on fanless M1/M2 Airs incur ZERO wasted MLX/GPU passes
        // mid-sentence, while a ~22-byte canonical checkpoint keeps `RouteABeamCache` hot!
        let (sync_budget, coalesce) = if is_incomplete_tail {
            (
                Duration::ZERO,
                Duration::from_millis(burst_coalesce_ms.max(150)),
            )
        } else if need_cache_checkpoint && !worker.is_busy() {
            (Duration::ZERO, Duration::ZERO)
        } else if is_mid_syllable_partial || burst_coalesce_ms > 0 || worker.is_busy() {
            let ms = if burst_coalesce_ms > 0 {
                burst_coalesce_ms
            } else if raw_clone.len() >= 10 {
                150
            } else {
                115
            };
            (Duration::ZERO, Duration::from_millis(ms))
        } else if raw_clone.len() >= 6 {
            (Duration::from_millis(5), Duration::ZERO)
        } else {
            (Duration::from_millis(10), Duration::ZERO)
        };

        let req = RouteADecodeRequest {
            app_bundle_id: app_bundle_id.to_string(),
            left_context: effective_left.to_string(),
            raw_input: raw_clone.to_string(),
            scheme: self.config.scheme,
            fuzzy: self.config.fuzzy,
            pangu_spacing: self.config.pangu_spacing,
            scoring_mode: if is_single_syl_ctx || has_right_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            beam_width: if worker.config().num_hidden_layers >= 20 || raw_clone.len() > 32 {
                4
            } else {
                6
            },
            extra_stage1_candidates,
            session_entities: self.active_session_entities(),
            dynamic_entities: self.active_dynamic_entities(
                &lower_raw,
                app_bundle_id,
                now_epoch_secs,
            ),
        };
        let Some(ncands) = worker.decode_route_a_timed_or_async_with_coalesce(
            session_id,
            generation_id,
            req,
            sync_budget,
            coalesce,
        ) else {
            return RouteADispatch::PendingAsync;
        };
        if ncands.is_empty() {
            return RouteADispatch::NotEligible;
        }
        RouteADispatch::Sync(self.merge_route_a_candidates(
            app_bundle_id,
            effective_left,
            raw_clone,
            now_epoch_secs,
            stage1_cands,
            ncands,
        ))
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn is_single_syllable_query(&self, lower_raw: &str) -> bool {
        if lower_raw.contains('\'') {
            return false;
        }
        if self.config.scheme == ShuangpinScheme::Full {
            self.config.fuzzy.lookup_exact(lower_raw).is_some()
        } else {
            lower_raw.len() == 2
                && !chime_phonetics::expand_shuangpin_pair(
                    self.config.scheme,
                    lower_raw.as_bytes()[0],
                    lower_raw.as_bytes()[1],
                )
                .is_empty()
        }
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_lines)]
    pub(crate) fn merge_route_a_candidates(
        &self,
        app_bundle_id: &str,
        effective_left: &str,
        raw_clone: &str,
        now_epoch_secs: u64,
        stage1_cands: &[Candidate],
        ncands: Vec<chime_neural::NeuralBeamCandidate>,
    ) -> Vec<Candidate> {
        let lower_raw = raw_clone.to_ascii_lowercase();
        let is_single_syl_ctx = !effective_left.trim().is_empty()
            && self.config.scheme == ShuangpinScheme::Full
            && !raw_clone.contains('\'')
            && chime_phonetics::is_valid_syllable(&lower_raw);

        let lead_full_count = stage1_cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        let mut stage1_full: Vec<Candidate> = Vec::new();
        let mut stage1_completions: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in stage1_cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand.clone());
                } else if cand.kind == MatchKind::Completion {
                    stage1_completions.push(cand.clone());
                } else {
                    stage1_full.push(cand.clone());
                }
            } else {
                middle_partial.push(cand.clone());
            }
        }

        let mut merged_full: Vec<Candidate> = Vec::with_capacity(ncands.len() + stage1_full.len());
        let mut min_neural_score = f32::INFINITY;
        // An omitted final (including inside the sentence) is not a spelling correction.
        let abbreviated = self.config.scheme != ShuangpinScheme::Full
            && shuangpin_initial_mask(self.config.scheme, lower_raw.as_bytes()).contains(&true);
        let merge_cfg = self.tuning.merge;
        let fusion_cfg = self.tuning.fusion;
        let has_left_ctx = !effective_left.trim().is_empty();
        // Extract trailing 1..4 char token from `effective_left` for personal bigram lookup.
        let prev_tail_2: String = effective_left
            .trim_end()
            .chars()
            .rev()
            .take(2)
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        let prev_tail_1: String = effective_left
            .trim_end()
            .chars()
            .last()
            .map_or_default(|c| c.to_string());
        let stage1_top_score = stage1_full.first().map_or(0.0_f32, |c| c.score);
        let stage1_score_map: HashMap<&str, f32> = stage1_full
            .iter()
            .map(|c| {
                (
                    c.text.as_str(),
                    (c.score - stage1_top_score).clamp(-12.0, 0.0),
                )
            })
            .collect();

        for nc in ncands {
            let final_score = if fusion_cfg.enabled {
                let is_no_ctx_short = !has_left_ctx && nc.text.chars().count() <= 2;
                let lex_rel = stage1_score_map
                    .get(nc.text.as_str())
                    .copied()
                    .unwrap_or(-6.0);
                let user_habit = if nc.is_exact {
                    self.user_store
                        .score_boost(&lower_raw, &nc.text, app_bundle_id, now_epoch_secs)
                } else {
                    0.0
                };
                let user_bigram = if prev_tail_2.is_empty() {
                    0.0
                } else {
                    self.user_store
                        .bigram_boost(&prev_tail_2, &nc.text)
                        .max(self.user_store.bigram_boost(&prev_tail_1, &nc.text))
                };
                // Preserve any closure delta baked into `nc.score - (nc.lm_log_prob +
                // nc.channel_cost)`
                let closure_delta = nc.score - (nc.lm_log_prob + nc.channel_cost);
                fusion_cfg.score(
                    nc.lm_log_prob + closure_delta,
                    nc.channel_cost,
                    lex_rel,
                    is_no_ctx_short,
                    user_habit,
                    user_bigram,
                    nc.is_exact,
                )
            } else {
                let habit_bonus = if nc.is_exact && nc.text.chars().count() >= 2 {
                    (self.user_store.score_boost(
                        &lower_raw,
                        &nc.text,
                        app_bundle_id,
                        now_epoch_secs,
                    ) * merge_cfg.habit_scale)
                        .clamp(merge_cfg.habit_min_clamp, merge_cfg.habit_max_clamp)
                } else {
                    0.0
                };
                let short_lex_bonus = if !has_left_ctx
                    && nc.text.chars().count() <= 2
                    && merge_cfg.short_no_ctx_lex_alpha > 0.0
                {
                    let lex_rel = stage1_score_map
                        .get(nc.text.as_str())
                        .copied()
                        .unwrap_or(-6.0);
                    merge_cfg.short_no_ctx_lex_alpha * lex_rel
                } else {
                    0.0
                };
                nc.score + habit_bonus + short_lex_bonus
            };
            min_neural_score = min_neural_score.min(final_score);
            merged_full.push(Candidate {
                text: nc.text,
                score: final_score,
                consumed_bytes: raw_clone.len(),
                kind: if nc.is_exact {
                    MatchKind::Exact
                } else if abbreviated {
                    MatchKind::Abbreviation
                } else {
                    MatchKind::TypoCorrected
                },
            });
        }
        merged_full.sort_by(|a, b| b.score.total_cmp(&a.score));

        // Append remaining Stage-1 full-span candidates (e.g. full 5x5 single-char homophone grid
        // or secondary dictionary words) strictly below the Route A neural frontier so no rare
        // character or fallback word is ever unreachable!
        let tail_base = if min_neural_score.is_finite() {
            min_neural_score - 1.0
        } else {
            -100.0
        };
        let mut merged_seen: std::collections::HashSet<String> =
            merged_full.iter().map(|c| c.text.clone()).collect();
        let mut tail_step = 0.0_f32;
        for s1 in stage1_full {
            if merged_seen.insert(s1.text.clone()) {
                tail_step += 0.01;
                merged_full.push(Candidate {
                    text: s1.text,
                    score: tail_base - tail_step,
                    consumed_bytes: s1.consumed_bytes,
                    kind: s1.kind,
                });
            }
        }

        // Never re-inject `MatchKind::Completion` (`stage1_completions`) into the numbered
        // candidate bar — completions live strictly in `sess.tab_completion` for Tab-only commit!
        let _ = stage1_completions;
        let _ = is_single_syl_ctx;

        let is_single_syl_input = self.is_single_syllable_query(&lower_raw);

        let keep_full = if middle_partial.is_empty() || is_single_syl_input {
            merged_full.len()
        } else {
            // Preserve the #2 full-span neural candidate whenever `BI-12L` reports a genuinely
            // tight exact runner-up (e.g. `我再来写一些字` vs `我再来写一些自`), so users can pick
            // it directly with `2` instead of committing + backspacing the trailing character.
            let tight_runner_up = merged_full.len() >= 2
                && merged_full[0].kind == MatchKind::Exact
                && merged_full[1].kind == MatchKind::Exact
                && (merged_full[0].score - merged_full[1].score) <= 2.25;
            let min_keep = if tight_runner_up { 2 } else { 1 };
            lead_full_count.max(min_keep).min(merged_full.len())
        };
        let mut overflow = if merged_full.len() > keep_full {
            merged_full.split_off(keep_full)
        } else {
            Vec::new()
        };
        overflow.truncate(24);
        merged_full.extend(middle_partial);
        merged_full.extend(overflow);
        merged_full.extend(raw_fallback);
        merged_full
    }

    #[cfg(feature = "neural-mlx")]
    #[allow(clippy::too_many_arguments, clippy::too_many_lines)]
    pub(crate) fn rerank_candidates_with_budget(
        worker: &AsyncRerankHandle,
        session_id: u64,
        generation_id: u64,
        app_bundle_id: String,
        effective_left: String,
        raw_clone: &str,
        mut cands: Vec<Candidate>,
        timing: TimingBudgetConfig,
    ) -> Vec<Candidate> {
        let has_left_ctx = !effective_left.trim().is_empty();
        let lead_full_count = cands
            .iter()
            .take_while(|c| {
                c.consumed_bytes == raw_clone.len()
                    && !(c.kind == MatchKind::CodeSwitch && c.text == raw_clone)
            })
            .count();

        // OOV stepwise mode (`玉` + `guigou`): `lead_full_count <= 1` on a short/fragmented query
        // (NOT a coherent long sentence `>= 5` chars whose #2..#5 intentionally show prefix words),
        // followed by leading single-character candidates (`consumed_bytes < raw_clone.len()`).
        // Contextually rerank the top 16 leading single chars in `OpenContextual` mode so `桂`
        // jumps to the top!
        let is_long_sentence_lead = cands
            .first()
            .is_some_and(|c| c.consumed_bytes == raw_clone.len() && c.text.chars().count() >= 5);
        if has_left_ctx && lead_full_count <= 1 && !is_long_sentence_lead {
            let sc_indices: Vec<usize> = cands
                .iter()
                .enumerate()
                .skip(lead_full_count)
                .filter(|(_, c)| c.consumed_bytes < raw_clone.len() && c.text.chars().count() == 1)
                .take(16)
                .map(|(i, _)| i)
                .collect();
            if sc_indices.len() >= 2 {
                let sc_texts: Vec<String> =
                    sc_indices.iter().map(|&i| cands[i].text.clone()).collect();
                let job = RerankJob {
                    session_id,
                    generation_id,
                    app_bundle_id,
                    left_context: effective_left,
                    candidate_texts: sc_texts,
                    scoring_mode: ScoringMode::OpenContextual,
                    dispatched_at: Instant::now(),
                };
                if let Some(bonuses) = worker
                    .submit_with_budget(job, Duration::from_millis(timing.oov_rerank_budget_ms))
                {
                    let mut reranked: Vec<Candidate> = sc_indices
                        .iter()
                        .zip(bonuses)
                        .map(|(&idx, bonus)| {
                            let mut c = cands[idx].clone();
                            c.score += bonus;
                            c
                        })
                        .collect();
                    reranked.sort_by(|a, b| {
                        let a_exact = u8::from(a.kind == MatchKind::Exact);
                        let b_exact = u8::from(b.kind == MatchKind::Exact);
                        b_exact
                            .cmp(&a_exact)
                            .then_with(|| b.score.total_cmp(&a.score))
                    });
                    for (&idx, updated) in sc_indices.iter().zip(reranked) {
                        cands[idx] = updated;
                    }
                }
                return cands;
            }
        }

        // Partition `cands` into ALL full-span non-raw candidates (leading + trailing overflow
        // from Stage-1) vs. middle partial/prefix candidates and raw fallback. Reranking the full
        // pool BEFORE re-applying `keep_full = lead_full_count` gives `Chime.app` 100% parity with
        // synchronous `LatticeDecoder` so candidates ranked #7..#22 by Stage-1 (e.g. `上一版`,
        // `我自己写一页纸`) can rise straight to #1!
        let mut all_full: Vec<Candidate> = Vec::new();
        let mut middle_partial: Vec<Candidate> = Vec::new();
        let mut raw_fallback: Vec<Candidate> = Vec::new();
        for cand in cands {
            if cand.consumed_bytes == raw_clone.len() {
                if cand.kind == MatchKind::CodeSwitch && cand.text == raw_clone {
                    raw_fallback.push(cand);
                } else {
                    all_full.push(cand);
                }
            } else {
                middle_partial.push(cand);
            }
        }

        let is_single_syl_query = all_full
            .iter()
            .any(|c| c.kind == MatchKind::Exact && c.text.chars().count() == 1);
        let is_single_syl_ctx = has_left_ctx && middle_partial.is_empty() && is_single_syl_query;

        let reassemble = |mut full: Vec<Candidate>,
                          middle: Vec<Candidate>,
                          raw: Vec<Candidate>|
         -> Vec<Candidate> {
            let keep_full = if middle.is_empty() || is_single_syl_query {
                full.len()
            } else {
                lead_full_count.max(1).min(full.len())
            };
            let mut overflow = if full.len() > keep_full {
                full.split_off(keep_full)
            } else {
                Vec::new()
            };
            overflow.truncate(24);
            full.extend(middle);
            full.extend(overflow);
            full.extend(raw);
            full
        };

        let best_non_comp = all_full
            .iter()
            .find(|c| c.kind != MatchKind::Completion)
            .map_or(f32::NEG_INFINITY, |c| c.score);
        let score_margin = if is_single_syl_ctx { 8.5 } else { 6.8 };
        let batch_cap = if is_single_syl_ctx { 20 } else { 22 };
        let scored_indices: Vec<usize> = all_full
            .iter()
            .enumerate()
            .filter(|(_, c)| {
                (is_single_syl_ctx || c.kind != MatchKind::Completion)
                    && c.score >= best_non_comp - score_margin
            })
            .take(batch_cap)
            .map(|(i, _)| i)
            .collect();
        if scored_indices.len() < 2 {
            return reassemble(all_full, middle_partial, raw_fallback);
        }
        let full_texts: Vec<String> = scored_indices
            .iter()
            .map(|&i| all_full[i].text.clone())
            .collect();
        let has_fem_cue = effective_left.chars().any(|c| {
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
        });
        let job = RerankJob {
            session_id,
            generation_id,
            app_bundle_id,
            left_context: effective_left,
            candidate_texts: full_texts,
            scoring_mode: if is_single_syl_ctx {
                ScoringMode::OpenContextual
            } else {
                ScoringMode::ClosedSentence
            },
            dispatched_at: Instant::now(),
        };
        let Some(bonuses) =
            worker.submit_with_budget(job, Duration::from_millis(timing.sentence_rerank_budget_ms))
        else {
            return reassemble(all_full, middle_partial, raw_fallback);
        };
        let env_before = scored_indices
            .iter()
            .map(|&i| all_full[i].score)
            .fold(f32::NEG_INFINITY, f32::max);
        let min_bonus = bonuses.iter().copied().fold(0.0_f32, f32::min);
        let mut scored_mask = vec![false; all_full.len()];
        let mut env_after = f32::NEG_INFINITY;
        for (&idx, &bonus) in scored_indices.iter().zip(bonuses.iter()) {
            all_full[idx].score += bonus;
            env_after = env_after.max(all_full[idx].score);
            scored_mask[idx] = true;
        }
        let unscored_shift = (min_bonus - 0.40).min(-0.40);
        for (idx, cand) in all_full.iter_mut().enumerate() {
            if !scored_mask[idx] && (is_single_syl_ctx || cand.kind != MatchKind::Completion) {
                cand.score += unscored_shift;
            }
        }
        let drift = env_after - env_before;
        if drift.is_finite() {
            for cand in &mut all_full {
                if is_single_syl_ctx || cand.kind != MatchKind::Completion {
                    cand.score -= drift;
                }
            }
        }
        all_full.sort_by(|a, b| b.score.total_cmp(&a.score));
        if !has_fem_cue {
            chime_decoder::apply_unmarked_pronoun_symmetry(&mut all_full, raw_clone.len());
        }
        let _ = is_single_syl_ctx;
        reassemble(all_full, middle_partial, raw_fallback)
    }
}
