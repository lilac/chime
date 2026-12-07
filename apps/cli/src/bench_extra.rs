//! Extended RFC-64 M0 benchmark runners:
//! - Personal chronological online replay (`--replay`) with strict PII sanitization and temp-only
//!   detailed output (`RFC-64` M0.1)
//! - Per-case loss attribution (`--attribution`: Recall / Ranking / Post-processing override)
//!   (`RFC-64` M0.2)
//! - Engine-level timing simulation (`--engine-timing`) driving real `ChimeEngine::process_key` +
//!   Space commit with realistic keystroke cadence and reporting runtime counters (`RFC-64` M0.5)

use std::{
    collections::HashMap,
    fmt::Write as FmtWrite,
    fs,
    io::Write,
    path::{Path, PathBuf},
    time::{Duration, Instant},
};

use anyhow::{Context, Result};
use chime_core::{ChimeConfig, ChimeEngine, KeyEvent, TuningConfig};
use chime_decoder::{Candidate, DecodeContext, LatticeDecoder, MatchKind};
use chime_lexicon::{Lexicon, TypingSample, UserStore};
use chime_neural::{AsyncRerankHandle, LoraMountSpec, SafetensorsReranker, Tier2Config};
use chime_phonetics::{FuzzyConfig, ShuangpinScheme};

/// Per-case attribution record (`RFC-64` M0.2).
#[derive(Debug, Clone)]
pub struct AttributionRow {
    pub category: String,
    pub keys: String,
    pub expected: String,
    pub in_lattice: bool,
    pub stage1_rank: Option<usize>,
    pub route_a_rank: Option<usize>,
    pub tier2_escalated: bool,
    pub tier2_rank: Option<usize>,
    pub final_rank: Option<usize>,
    pub loss_kind: &'static str,
}

/// Aggregated three-way loss summary (`RFC-64` M0.2).
#[derive(Debug, Default)]
pub struct AttributionSummary {
    pub total: usize,
    pub ok: usize,
    pub recall_lattice: usize,
    pub recall_beam: usize,
    pub ranking_top2: usize,
    pub ranking_top3: usize,
    pub ranking_other: usize,
    pub postprocess_override: usize,
    pub rows: Vec<AttributionRow>,
}

impl AttributionSummary {
    /// Classifies one evaluated query into recall / ranking / post-processing override loss.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &mut self,
        category: &str,
        keys: &str,
        expected: &str,
        in_lattice: bool,
        stage1_rank: Option<usize>,
        route_a_rank: Option<usize>,
        tier2_escalated: bool,
        tier2_rank: Option<usize>,
        final_rank: Option<usize>,
    ) {
        self.total += 1;
        let loss_kind = if final_rank == Some(0) {
            self.ok += 1;
            "ok"
        } else if route_a_rank == Some(0) || (route_a_rank.is_none() && stage1_rank == Some(0)) {
            self.postprocess_override += 1;
            "postprocess_override"
        } else if let Some(rank) = final_rank {
            if rank == 1 {
                self.ranking_top2 += 1;
                "ranking_top2"
            } else if rank == 2 {
                self.ranking_top3 += 1;
                "ranking_top3"
            } else {
                self.ranking_other += 1;
                "ranking_other"
            }
        } else if !in_lattice {
            self.recall_lattice += 1;
            "recall_lattice"
        } else {
            self.recall_beam += 1;
            "recall_beam"
        };
        self.rows.push(AttributionRow {
            category: category.to_string(),
            keys: keys.to_string(),
            expected: expected.to_string(),
            in_lattice,
            stage1_rank,
            route_a_rank,
            tier2_escalated,
            tier2_rank,
            final_rank,
            loss_kind,
        });
    }

    /// Prints the three-way loss summary table to `out`.
    pub fn print_summary(&self, out: &mut impl Write) -> Result<()> {
        let fails = self.total.saturating_sub(self.ok);
        let recall = self.recall_lattice + self.recall_beam;
        let ranking = self.ranking_top2 + self.ranking_top3 + self.ranking_other;
        writeln!(
            out,
            "\n--- Per-Case Loss Attribution ({fails} failures / {} total) ---",
            self.total
        )?;
        writeln!(
            out,
            "  Recall Loss          : {:>5} (lattice_miss={}, beam_pruned={})",
            recall, self.recall_lattice, self.recall_beam
        )?;
        writeln!(
            out,
            "  Ranking Loss         : {:>5} (rank#2={}, rank#3={}, rank#4+={})",
            ranking, self.ranking_top2, self.ranking_top3, self.ranking_other
        )?;
        writeln!(
            out,
            "  Post-Process Override: {:>5}",
            self.postprocess_override
        )?;
        Ok(())
    }

    /// Writes per-case attribution rows to a TSV file.
    pub fn write_tsv(&self, path: &Path) -> Result<()> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let mut buf = String::from(
            "category\tkeys\texpected\tin_lattice\tstage1_rank\troute_a_rank\ttier2_escalated\\
             ttier2_rank\tfinal_rank\tloss_kind\n",
        );
        let fmt_rank =
            |r: Option<usize>| r.map_or_else(|| "MISS".to_string(), |i| (i + 1).to_string());
        for row in &self.rows {
            let _ = writeln!(
                buf,
                "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
                row.category,
                row.keys,
                row.expected,
                row.in_lattice,
                fmt_rank(row.stage1_rank),
                fmt_rank(row.route_a_rank),
                row.tier2_escalated,
                fmt_rank(row.tier2_rank),
                fmt_rank(row.final_rank),
                row.loss_kind
            );
        }
        fs::write(path, buf)?;
        Ok(())
    }
}

/// Checks whether a string looks like a secret/token/URL/email/long-ID (matches
/// `tools/build_personal_bench.py` sanitization policy).
fn contains_sensitive_pattern(s: &str) -> bool {
    if s.contains("sk-")
        || s.contains("ghp_")
        || s.contains("AKIA")
        || s.contains("Bearer ")
        || s.contains("http://")
        || s.contains("https://")
        || s.contains('@')
    {
        return true;
    }
    let mut digit_run = 0usize;
    let mut hex_run = 0usize;
    for b in s.bytes() {
        if b.is_ascii_digit() {
            digit_run += 1;
            if digit_run >= 6 {
                return true;
            }
        } else {
            digit_run = 0;
        }
        if b.is_ascii_hexdigit() {
            hex_run += 1;
            if hex_run >= 24 {
                return true;
            }
        } else {
            hex_run = 0;
        }
    }
    false
}

fn is_valid_pinyin_keys(keys: &str) -> bool {
    !keys.is_empty()
        && keys.len() <= 64
        && keys.bytes().all(|b| b.is_ascii_lowercase() || b == b'\'')
}

fn sanitize_left_ctx(s: &str) -> String {
    let cleaned = s.replace(['\t', '\r', '\n'], " ");
    let trimmed = cleaned.trim();
    if contains_sensitive_pattern(trimmed) {
        return String::new();
    }
    let chars: Vec<char> = trimmed.chars().collect();
    if chars.len() > 48 {
        chars[chars.len() - 48..].iter().collect()
    } else {
        trimmed.to_string()
    }
}

fn classify_personal_sample(surface: &str, left_ctx: &str) -> &'static str {
    let n = surface.chars().count();
    let has_ascii = surface.chars().any(|c| c.is_ascii_alphabetic());
    if has_ascii {
        return "code_switching";
    }
    if n >= 5 {
        return "5plus_sentence";
    }
    if n >= 3 {
        return "3to4_phrase";
    }
    if left_ctx.is_empty() {
        "standalone_1to2"
    } else {
        "contextual_1to2"
    }
}

fn length_bucket(surface: &str) -> &'static str {
    match surface.chars().count() {
        0 | 1 => "len_1",
        2 => "len_2",
        3 | 4 => "len_3_4",
        _ => "len_5plus",
    }
}

/// Loads, chronologically sorts, and PII-sanitizes local `typing_samples` from `db_path`.
pub fn load_sanitized_replay_samples(db_path: &Path) -> Result<Vec<(TypingSample, u64)>> {
    let raw = UserStore::export_typing_samples_readonly(db_path)
        .with_context(|| format!("failed to read typing_samples from {}", db_path.display()))?;
    let mut out = Vec::with_capacity(raw.len());
    for (sample, ts) in raw {
        let keys = sample.raw_keys.trim().to_ascii_lowercase();
        let surf = sample.committed_surface.trim();
        let app = if sample.app_bundle_id.trim().is_empty() {
            "com.apple.TextEdit".to_string()
        } else {
            sample.app_bundle_id.trim().to_string()
        };
        if !is_valid_pinyin_keys(&keys) {
            continue;
        }
        if surf.is_empty()
            || surf.contains(['\t', '\r', '\n'])
            || contains_sensitive_pattern(surf)
            || !surf.chars().any(|c| ('\u{4e00}'..='\u{9fff}').contains(&c))
        {
            continue;
        }
        out.push((
            TypingSample {
                left_context: sanitize_left_ctx(&sample.left_context),
                raw_keys: keys,
                committed_surface: surf.to_string(),
                app_bundle_id: app,
            },
            ts,
        ));
    }
    Ok(out)
}

#[derive(Default)]
struct BucketStats {
    total: usize,
    hit1: usize,
    hit3: usize,
    hit5: usize,
    mrr_sum: f64,
    latencies_us: Vec<u64>,
}

/// Chronological online personal replay benchmark (`RFC-64` M0.1):
/// replays `typing_samples` in strict time order, predicting with the online `UserStore` BEFORE
/// recording each commit into the temporary in-memory `UserStore`.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss
)]
pub fn run_personal_replay(
    out: &mut impl Write,
    db_path: &Path,
    eval_tail: usize,
    base_lex: &Lexicon,
    lora_specs: &[LoraMountSpec],
    neural_path: Option<&Path>,
    tier2_spec: Option<(&Path, Tier2Config)>,
    route_a: bool,
    beam_width: usize,
    tuning: &TuningConfig,
    attribution_out: Option<&Path>,
    dump_train_features_out: Option<&Path>,
    record_path: Option<&Path>,
    tag: &str,
) -> Result<()> {
    let samples = load_sanitized_replay_samples(db_path)?;
    anyhow::ensure!(
        !samples.is_empty(),
        "no clean typing_samples found in {}",
        db_path.display()
    );

    let mut route_a_slm = if route_a {
        let np = neural_path.context("--replay --route-a requires --neural <model_dir>")?;
        let mut slm = SafetensorsReranker::load_dir_with_loras(np, lora_specs)?;
        slm.set_beam_config(tuning.beam);
        slm.set_channel_config(tuning.channel);
        if let Some((t2_dir, t2_cfg)) = tier2_spec {
            slm.attach_tier2(t2_dir, t2_cfg)?;
        }
        Some(slm)
    } else {
        None
    };

    let decoder = LatticeDecoder::new();
    let mut user_store = UserStore::new();
    let total_samples = samples.len();
    let eval_start = if eval_tail == 0 || eval_tail >= total_samples {
        0
    } else {
        total_samples - eval_tail
    };

    // Warm up in-memory UserStore strictly on chronologically earlier samples.
    // When `--dump-train-features` is set, dump strictly numerical candidate feature vectors (ZERO
    // private text) from the final 2,000 samples of the earlier training slice (`eval_start - 2000
    // .. eval_start`), strictly disjoint from the held-out evaluation tail!
    let feat_dump_start = eval_start.saturating_sub(2000);
    let mut train_feature_lines: Vec<String> = Vec::new();
    let mut prev_surface: Option<String> = None;
    for (idx, (sample, ts)) in samples[..eval_start].iter().enumerate() {
        if dump_train_features_out.is_some()
            && idx >= feat_dump_start
            && let Some(slm) = route_a_slm.as_mut()
        {
            let keys = sample.raw_keys.as_str();
            let left_ctx = sample.left_context.as_str();
            let app = sample.app_bundle_id.as_str();
            let expected = sample.committed_surface.as_str();
            let fuzzy_cfg = FuzzyConfig::default();
            let stage1_ctx = DecodeContext {
                left_context: left_ctx,
                app_bundle_id: app,
                scheme: ShuangpinScheme::Full,
                fuzzy: fuzzy_cfg,
                pangu_spacing: true,
                uppercase_triggers_english: true,
                english_auto_correct: true,
                now_epoch_secs: *ts,
                touch_hints: &[],
            };
            let stage1 = decoder.decode(keys, base_lex, &user_store, &stage1_ctx);
            let stage1_full: Vec<&Candidate> = stage1
                .iter()
                .filter(|c| c.consumed_bytes == keys.len())
                .collect();
            let stage1_top_score = stage1_full.first().map_or(0.0_f32, |c| c.score);
            let s1_map: HashMap<&str, f32> = stage1_full
                .iter()
                .map(|c| {
                    (
                        c.text.as_str(),
                        (c.score - stage1_top_score).clamp(-12.0, 0.0),
                    )
                })
                .collect();
            let is_single_syl_ctx = !left_ctx.trim().is_empty()
                && !keys.contains('\'')
                && chime_phonetics::is_valid_syllable(keys);
            let mode = if is_single_syl_ctx {
                chime_neural::ScoringMode::OpenContextual
            } else {
                chime_neural::ScoringMode::ClosedSentence
            };
            let mut extra_items: Vec<(String, f32, bool)> = Vec::new();
            if keys.len() >= 2 && !is_single_syl_ctx {
                for lc in &stage1 {
                    if lc.consumed_bytes == keys.len()
                        && matches!(
                            lc.kind,
                            MatchKind::Exact | MatchKind::Fuzzy | MatchKind::TypoCorrected
                        )
                        && !extra_items.iter().any(|(t, _, _)| t == &lc.text)
                    {
                        let (chan_cost, is_exact) = match lc.kind {
                            MatchKind::Exact => (0.0, true),
                            MatchKind::Fuzzy => (
                                -(fuzzy_cfg.fuzzy_penalty + tuning.channel.fuzzy_extra_cost),
                                false,
                            ),
                            _ => (tuning.beam.swap_channel_cost, false),
                        };
                        extra_items.push((lc.text.clone(), chan_cost, is_exact));
                        if extra_items.len() >= 8 {
                            break;
                        }
                    }
                }
            }
            let ncands = slm.decode_constrained_with_proposals_and_entities_tier1_only(
                left_ctx,
                app,
                keys,
                ShuangpinScheme::Full,
                fuzzy_cfg,
                true,
                mode,
                beam_width,
                &extra_items,
                &[],
            );
            if ncands.len() >= 2 && ncands.iter().any(|c| c.text == expected) {
                let has_left = !left_ctx.trim().is_empty();
                let prev_t2: String = left_ctx
                    .trim_end()
                    .chars()
                    .rev()
                    .take(2)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let prev_t1: String = left_ctx
                    .trim_end()
                    .chars()
                    .last()
                    .map_or_default(|c| c.to_string());
                let c_json: Vec<String> = ncands
                    .iter()
                    .take(8)
                    .map(|nc| {
                        let closure_delta = nc.score - (nc.lm_log_prob + nc.channel_cost);
                        let lm_eff = nc.lm_log_prob + closure_delta;
                        let lex_rel = s1_map.get(nc.text.as_str()).copied().unwrap_or(-6.0);
                        let is_ncs = u8::from(!has_left && nc.text.chars().count() <= 2);
                        let habit = if nc.is_exact {
                            user_store.score_boost(keys, &nc.text, app, *ts)
                        } else {
                            0.0
                        };
                        let bigram = if prev_t2.is_empty() {
                            0.0
                        } else {
                            user_store
                                .bigram_boost(&prev_t2, &nc.text)
                                .max(user_store.bigram_boost(&prev_t1, &nc.text))
                        };
                        let exact = u8::from(nc.is_exact);
                        let y = u8::from(nc.text == expected);
                        format!(
                            "[{lm_eff:.5},{:.5},{lex_rel:.5},{is_ncs},{habit:.5},{bigram:.5},\
                             {exact},{y}]",
                            nc.channel_cost
                        )
                    })
                    .collect();
                train_feature_lines.push(format!("{{\"c\":[{}]}}", c_json.join(",")));
            }
        }
        user_store.record_commit(
            &sample.raw_keys,
            &sample.committed_surface,
            &sample.app_bundle_id,
            *ts,
        );
        if let Some(prev) = prev_surface.as_deref() {
            user_store.record_bigram(prev, &sample.committed_surface, *ts);
        }
        prev_surface = Some(sample.committed_surface.clone());
    }
    if let Some(f_path) = dump_train_features_out {
        let safe_path = if f_path.starts_with("/tmp") || f_path.starts_with(std::env::temp_dir()) {
            f_path.to_path_buf()
        } else {
            PathBuf::from("/tmp/chime_bench_replay/train_features.jsonl")
        };
        if let Some(parent) = safe_path.parent() {
            fs::create_dir_all(parent)?;
        }
        fs::write(&safe_path, train_feature_lines.join("\n") + "\n")?;
        writeln!(
            out,
            "Dumped {} strictly-numerical training feature groups to {}",
            train_feature_lines.len(),
            safe_path.display()
        )?;
    }

    let mut cat_map: HashMap<&'static str, BucketStats> = HashMap::new();
    let mut len_map: HashMap<&'static str, BucketStats> = HashMap::new();
    let mut all_latencies: Vec<u64> = Vec::new();
    let mut total = 0usize;
    let mut hit1 = 0usize;
    let mut hit3 = 0usize;
    let mut hit5 = 0usize;
    let mut mrr_sum = 0.0_f64;
    let mut attrib = AttributionSummary::default();

    let wall_t0 = Instant::now();
    for (sample, ts) in &samples[eval_start..] {
        let keys = sample.raw_keys.as_str();
        let left_ctx = sample.left_context.as_str();
        let app = sample.app_bundle_id.as_str();
        let expected = sample.committed_surface.as_str();
        let fuzzy_cfg = FuzzyConfig::default();

        let t0 = Instant::now();
        let stage1_ctx = DecodeContext {
            left_context: left_ctx,
            app_bundle_id: app,
            scheme: ShuangpinScheme::Full,
            fuzzy: fuzzy_cfg,
            pangu_spacing: true,
            uppercase_triggers_english: true,
            english_auto_correct: true,
            now_epoch_secs: *ts,
            touch_hints: &[],
        };
        let stage1 = decoder.decode(keys, base_lex, &user_store, &stage1_ctx);
        let stage1_full: Vec<&Candidate> = stage1
            .iter()
            .filter(|c| c.consumed_bytes == keys.len())
            .collect();
        let stage1_rank = stage1_full.iter().position(|c| c.text == expected);

        let (eval_pool, in_lattice, route_a_rank, tier2_escalated, tier2_rank) =
            if let Some(slm) = route_a_slm.as_mut() {
                let in_lat = if attribution_out.is_some() {
                    slm.is_target_in_lattice(keys, expected, ShuangpinScheme::Full, fuzzy_cfg)
                } else {
                    true
                };
                let is_single_syl_ctx = !left_ctx.trim().is_empty()
                    && !keys.contains('\'')
                    && chime_phonetics::is_valid_syllable(keys);
                let mode = if is_single_syl_ctx {
                    chime_neural::ScoringMode::OpenContextual
                } else {
                    chime_neural::ScoringMode::ClosedSentence
                };
                let mut extra_items: Vec<(String, f32, bool)> = Vec::new();
                if keys.len() >= 2 && !is_single_syl_ctx {
                    for lc in &stage1 {
                        if lc.consumed_bytes == keys.len()
                            && matches!(
                                lc.kind,
                                MatchKind::Exact | MatchKind::Fuzzy | MatchKind::TypoCorrected
                            )
                            && !extra_items.iter().any(|(t, _, _)| t == &lc.text)
                        {
                            let (chan_cost, is_exact) = match lc.kind {
                                MatchKind::Exact => (0.0, true),
                                MatchKind::Fuzzy => (
                                    -(fuzzy_cfg.fuzzy_penalty + tuning.channel.fuzzy_extra_cost),
                                    false,
                                ),
                                _ => (tuning.beam.swap_channel_cost, false),
                            };
                            extra_items.push((lc.text.clone(), chan_cost, is_exact));
                            if extra_items.len() >= 8 {
                                break;
                            }
                        }
                    }
                }
                let is_dev_app = UserStore::is_developer_app(app);
                let mut dyn_raw = base_lex.matching_route_a_domain_hints(keys, is_dev_app, 10);
                if keys.len() >= 4 {
                    for item in user_store.matching_personal_entities(keys, *ts, 32) {
                        if !dyn_raw.iter().any(|(_, s, _)| s == &item.1) {
                            dyn_raw.push(item);
                        }
                    }
                }
                let dyn_ents = slm.prepare_dynamic_entities(&dyn_raw);
                let mut ncands = slm.decode_constrained_with_proposals_and_entities_tier1_only(
                    left_ctx,
                    app,
                    keys,
                    ShuangpinScheme::Full,
                    fuzzy_cfg,
                    true,
                    mode,
                    beam_width,
                    &extra_items,
                    &dyn_ents,
                );
                let ra_rank = ncands.iter().position(|c| c.text == expected);
                let t2_esc =
                    slm.rerank_with_tier2(left_ctx, keys, ShuangpinScheme::Full, mode, &mut ncands);
                let t2_rank = if t2_esc {
                    ncands.iter().position(|c| c.text == expected)
                } else {
                    None
                };

                // Apply online UserStore habit + learned log-linear fusion matching
                // ChimeEngine::merge_route_a_candidates
                let merge_cfg = tuning.merge;
                let fusion_cfg = tuning.fusion;
                let has_left = !left_ctx.trim().is_empty();
                let prev_t2: String = left_ctx
                    .trim_end()
                    .chars()
                    .rev()
                    .take(2)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let prev_t1: String = left_ctx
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
                let mut scored: Vec<(String, f32)> = ncands
                    .into_iter()
                    .map(|nc| {
                        let s = if fusion_cfg.enabled {
                            let is_ncs = !has_left && nc.text.chars().count() <= 2;
                            let lex_rel = stage1_score_map
                                .get(nc.text.as_str())
                                .copied()
                                .unwrap_or(-6.0);
                            let habit = if nc.is_exact {
                                user_store.score_boost(keys, &nc.text, app, *ts)
                            } else {
                                0.0
                            };
                            let bigram = if prev_t2.is_empty() {
                                0.0
                            } else {
                                user_store
                                    .bigram_boost(&prev_t2, &nc.text)
                                    .max(user_store.bigram_boost(&prev_t1, &nc.text))
                            };
                            let closure_delta = nc.score - (nc.lm_log_prob + nc.channel_cost);
                            fusion_cfg.score(
                                nc.lm_log_prob + closure_delta,
                                nc.channel_cost,
                                lex_rel,
                                is_ncs,
                                habit,
                                bigram,
                                nc.is_exact,
                            )
                        } else {
                            let habit_bonus = if nc.is_exact && nc.text.chars().count() >= 2 {
                                (user_store.score_boost(keys, &nc.text, app, *ts)
                                    * merge_cfg.habit_scale)
                                    .clamp(merge_cfg.habit_min_clamp, merge_cfg.habit_max_clamp)
                            } else {
                                0.0
                            };
                            nc.score + habit_bonus
                        };
                        (nc.text, s)
                    })
                    .collect();
                scored.sort_by(|a, b| b.1.total_cmp(&a.1));
                let mut pool: Vec<String> = scored.into_iter().map(|(t, _)| t).collect();
                for s1 in &stage1_full {
                    if !pool.iter().any(|t| t == &s1.text) {
                        pool.push(s1.text.clone());
                    }
                }
                (pool, in_lat, ra_rank, t2_esc, t2_rank)
            } else {
                let pool: Vec<String> = if stage1_full.is_empty() {
                    stage1.iter().map(|c| c.text.clone()).collect()
                } else {
                    stage1_full.iter().map(|c| c.text.clone()).collect()
                };
                (pool, stage1_rank.is_some(), None, false, None)
            };

        let us = u64::try_from(t0.elapsed().as_micros()).unwrap_or(u64::MAX);
        let found_pos = eval_pool.iter().position(|t| t == expected);
        let rr = found_pos.map_or(0.0, |i| 1.0 / ((i + 1) as f64));
        let is_h1 = found_pos == Some(0);
        let is_h3 = found_pos.is_some_and(|i| i < 3);
        let is_h5 = found_pos.is_some_and(|i| i < 5);

        total += 1;
        hit1 += usize::from(is_h1);
        hit3 += usize::from(is_h3);
        hit5 += usize::from(is_h5);
        mrr_sum += rr;
        all_latencies.push(us);

        let cat = classify_personal_sample(expected, left_ctx);
        let lcat = length_bucket(expected);
        for (map, key) in [(&mut cat_map, cat), (&mut len_map, lcat)] {
            let st = map.entry(key).or_default();
            st.total += 1;
            st.hit1 += usize::from(is_h1);
            st.hit3 += usize::from(is_h3);
            st.hit5 += usize::from(is_h5);
            st.mrr_sum += rr;
            st.latencies_us.push(us);
        }

        if attribution_out.is_some() {
            attrib.record(
                cat,
                keys,
                expected,
                in_lattice,
                stage1_rank,
                route_a_rank,
                tier2_escalated,
                tier2_rank,
                found_pos,
            );
        }

        // Now record ground truth into online UserStore for subsequent future predictions
        user_store.record_commit(keys, expected, app, *ts);
        if let Some(prev) = prev_surface.as_deref() {
            user_store.record_bigram(prev, expected, *ts);
        }
        prev_surface = Some(expected.to_string());
    }
    let wall_ms = wall_t0.elapsed().as_millis();

    writeln!(
        out,
        "\n==================== Chime Chronological Personal Replay ({total} eval / {eval_start} \
         warmup in {wall_ms} ms) ===================="
    )?;
    writeln!(
        out,
        "{:<24} {:>6} {:>9} {:>9} {:>9} {:>8} {:>9}",
        "Stratum", "Cases", "Acc@1", "Hit@3", "Hit@5", "MRR", "p50(us)"
    )?;
    writeln!(out, "{}", "-".repeat(82))?;
    for cat in [
        "contextual_1to2",
        "standalone_1to2",
        "3to4_phrase",
        "5plus_sentence",
        "code_switching",
    ] {
        if let Some(st) = cat_map.get_mut(cat) {
            st.latencies_us.sort_unstable();
            let c_p50 = st
                .latencies_us
                .get(st.latencies_us.len() / 2)
                .copied()
                .unwrap_or(0);
            let nf = st.total.max(1) as f64;
            writeln!(
                out,
                "{:<24} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.4} {:>9}",
                cat,
                st.total,
                100.0 * st.hit1 as f64 / nf,
                100.0 * st.hit3 as f64 / nf,
                100.0 * st.hit5 as f64 / nf,
                st.mrr_sum / nf,
                c_p50
            )?;
        }
    }
    writeln!(out, "{}", "-".repeat(82))?;
    for lcat in ["len_1", "len_2", "len_3_4", "len_5plus"] {
        if let Some(st) = len_map.get_mut(lcat) {
            st.latencies_us.sort_unstable();
            let c_p50 = st
                .latencies_us
                .get(st.latencies_us.len() / 2)
                .copied()
                .unwrap_or(0);
            let nf = st.total.max(1) as f64;
            writeln!(
                out,
                "{:<24} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.4} {:>9}",
                lcat,
                st.total,
                100.0 * st.hit1 as f64 / nf,
                100.0 * st.hit3 as f64 / nf,
                100.0 * st.hit5 as f64 / nf,
                st.mrr_sum / nf,
                c_p50
            )?;
        }
    }
    writeln!(out, "{}", "-".repeat(82))?;
    all_latencies.sort_unstable();
    let n_all = total.max(1) as f64;
    let p50 = all_latencies.get(total / 2).copied().unwrap_or(0);
    let p95 = all_latencies.get((total * 95) / 100).copied().unwrap_or(0);
    let p99 = all_latencies.get((total * 99) / 100).copied().unwrap_or(0);
    writeln!(
        out,
        "{:<24} {:>6} {:>8.2}% {:>8.2}% {:>8.2}% {:>8.4} {:>9}",
        "OVERALL ONLINE REPLAY",
        total,
        100.0 * hit1 as f64 / n_all,
        100.0 * hit3 as f64 / n_all,
        100.0 * hit5 as f64 / n_all,
        mrr_sum / n_all,
        p50
    )?;
    writeln!(
        out,
        "Online Replay Hits: Top-1={hit1}/{total}, Top-3={hit3}/{total}, Top-5={hit5}/{total} | \
         Latency p50={p50} us, p95={p95} us, p99={p99} us"
    )?;

    if let Some(a_path) = attribution_out {
        attrib.print_summary(out)?;
        // Privacy guard: replay attribution stays strictly under /tmp or temp_dir
        let safe_path = if a_path.starts_with("/tmp") || a_path.starts_with(std::env::temp_dir()) {
            a_path.to_path_buf()
        } else {
            let fname = a_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("replay_attribution.tsv");
            PathBuf::from("/tmp/chime_bench_replay").join(fname)
        };
        attrib.write_tsv(&safe_path)?;
        writeln!(
            out,
            "Replay attribution written to {} (local temp only)",
            safe_path.display()
        )?;
    }

    if let Some(rec_file) = record_path {
        if let Some(parent) = rec_file.parent() {
            fs::create_dir_all(parent)?;
        }
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let acc1 = (10000.0 * hit1 as f64 / n_all).round() / 100.0;
        let h3 = (10000.0 * hit3 as f64 / n_all).round() / 100.0;
        let h5 = (10000.0 * hit5 as f64 / n_all).round() / 100.0;
        let mrr_val = (10000.0 * mrr_sum / n_all).round() / 10000.0;
        let mut f = fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(rec_file)?;
        writeln!(
            f,
            concat!(
                "{{\"timestamp\":{ts},\"version\":{ver:?},\"tag\":{tag:?},",
                "\"suite\":\"personal_replay\",\"cases\":{total},",
                "\"acc_at_1\":{acc1:.2},\"hit_at_3\":{h3:.2},\"hit_at_5\":{h5:.2},",
                "\"mrr\":{mrr_val:.4},\"p50_us\":{p50},\"p95_us\":{p95},\"p99_us\":{p99}}}"
            ),
            ts = ts,
            ver = env!("CARGO_PKG_VERSION"),
            tag = tag,
            total = total,
            acc1 = acc1,
            h3 = h3,
            h5 = h5,
            mrr_val = mrr_val,
            p50 = p50,
            p95 = p95,
            p99 = p99,
        )?;
    }

    Ok(())
}

/// Single case for engine-level timing simulation (`RFC-64` M0.5).
#[derive(Debug, Clone)]
pub struct TimingCase {
    pub app_bundle_id: String,
    pub left_context: String,
    pub keys: String,
    pub expected_alts: Vec<String>,
}

/// Engine-level timing benchmark (`RFC-64` M0.5): drives real `ChimeEngine::process_key` + Space
/// commit under realistic keystroke cadence and reports committed Top-1, Stage-1 placeholder
/// commit rate, freeze triggers, Tier-2 display rate, and commit latency.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::cast_precision_loss
)]
pub fn run_engine_timing_bench(
    out: &mut impl Write,
    cases: &[TimingCase],
    base_lex: Lexicon,
    lora_specs: Vec<LoraMountSpec>,
    neural_path: Option<&Path>,
    tier2_spec: Option<(&Path, Tier2Config)>,
    tuning: &TuningConfig,
    key_interval_ms: u64,
    space_delay_ms: u64,
    simulate_swift_stop_on_first_poll: bool,
) -> Result<()> {
    let worker = if let Some(np) = neural_path
        && np.join("model.safetensors").exists()
    {
        let h = AsyncRerankHandle::spawn_from_dir_with_loras(np, lora_specs)?;
        if let Some((t2_dir, t2_cfg)) = tier2_spec {
            let _ = h.configure_tier2(Some(t2_dir), t2_cfg);
        }
        Some(h)
    } else {
        None
    };

    let mut engine = ChimeEngine::with_custom_assets(
        ChimeConfig::default(),
        base_lex,
        UserStore::new(),
        worker,
        *tuning,
    );
    engine.reset_runtime_counters();

    let mut total = 0usize;
    let mut exact_commit_hits = 0usize;
    let mut commit_latencies_us: Vec<u64> = Vec::with_capacity(cases.len());

    let wall_t0 = Instant::now();
    for (idx, tc) in cases.iter().enumerate() {
        let sid = engine.create_session(tc.app_bundle_id.as_str());
        engine.sync_surrounding_context(sid, &tc.left_context);
        let now_secs = 1_700_000_000u64 + idx as u64;

        for b in tc.keys.bytes() {
            let _ = engine.process_key(
                sid,
                KeyEvent {
                    ascii_char: b,
                    key_code: 0,
                    shift: false,
                    has_command_or_ctrl: false,
                    secure_input: false,
                },
                now_secs,
            );
            if key_interval_ms > 0 {
                std::thread::sleep(Duration::from_millis(key_interval_ms));
                let _ = engine.poll_async_rerank(sid);
            }
        }

        // Simulate Swift polling between last keystroke and Space commit
        if space_delay_ms > 0 {
            let poll_step = 20u64;
            let mut waited = 0u64;
            let mut swift_stopped = false;
            while waited < space_delay_ms {
                let dt = poll_step.min(space_delay_ms - waited);
                std::thread::sleep(Duration::from_millis(dt));
                waited += dt;
                if !swift_stopped
                    && engine.poll_async_rerank(sid).is_some()
                    && simulate_swift_stop_on_first_poll
                {
                    swift_stopped = true;
                }
            }
        }

        let t_commit = Instant::now();
        let resp = engine.process_key(
            sid,
            KeyEvent {
                ascii_char: b' ',
                key_code: 0x31,
                shift: false,
                has_command_or_ctrl: false,
                secure_input: false,
            },
            now_secs,
        );
        let commit_us = u64::try_from(t_commit.elapsed().as_micros()).unwrap_or(u64::MAX);
        commit_latencies_us.push(commit_us);

        total += 1;
        if tc.expected_alts.iter().any(|e| e == &resp.committed_text) {
            exact_commit_hits += 1;
        }
        engine.destroy_session(sid);
    }

    let c = engine.runtime_counters();
    commit_latencies_us.sort_unstable();
    let n_all = total.max(1) as f64;
    let p50 = commit_latencies_us.get(total / 2).copied().unwrap_or(0);
    let p95 = commit_latencies_us
        .get((total * 95) / 100)
        .copied()
        .unwrap_or(0);
    let p99 = commit_latencies_us
        .get((total * 99) / 100)
        .copied()
        .unwrap_or(0);
    let stage1_fallback_commits = c.commit_stage1_under_80ms_rule + c.commit_route_a_timeout;

    writeln!(
        out,
        "\n==================== Chime Engine-Level Timing Benchmark ({total} cases, key={}ms, \
         space_delay={}ms, swift_stop_first={}, wall={}ms) ====================",
        key_interval_ms,
        space_delay_ms,
        simulate_swift_stop_on_first_poll,
        wall_t0.elapsed().as_millis()
    )?;
    writeln!(
        out,
        "  Committed Top-1 Accuracy   : {:>6.2}% ({exact_commit_hits}/{total})",
        100.0 * exact_commit_hits as f64 / n_all
    )?;
    writeln!(
        out,
        "  Stage-1 Placeholder Commits: {:>6.2}% ({stage1_fallback_commits}/{total}; \
         under_80ms_skipped={}, flush_timeout={})",
        100.0 * stage1_fallback_commits as f64 / n_all,
        c.commit_stage1_under_80ms_rule,
        c.commit_route_a_timeout
    )?;
    writeln!(
        out,
        "  Route A Commits            : ready={}, flushed={}, async_delivered={}",
        c.commit_route_a_ready, c.commit_route_a_flushed, c.route_a_delivered
    )?;
    writeln!(
        out,
        "  Anti-Jitter Freeze Window  : triggered={}, exempted={}",
        c.freeze_window_triggered, c.freeze_window_exempted
    )?;
    writeln!(
        out,
        "  Tier-2 Delivery            : changed_top1={}, displayed={}, dropped_stale={}, \
         dropped_frozen={}",
        c.tier2_changed_top1, c.tier2_displayed, c.tier2_dropped_stale, c.tier2_dropped_frozen
    )?;
    writeln!(
        out,
        "  Commit Wait Latency        : p50={p50} us ({:.1} ms), p95={p95} us ({:.1} ms), \
         p99={p99} us ({:.1} ms)",
        p50 as f64 / 1000.0,
        p95 as f64 / 1000.0,
        p99 as f64 / 1000.0
    )?;
    Ok(())
}
