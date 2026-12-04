//! Tests of the judges against the REAL fixtures of the port workspace (`$CHIME_GOLDEN_DIR` and its
//! siblings `product/` and `voice/`). Without the fixtures they print `SKIP` and pass, unless
//! `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure.
//!
//! What they pin: the metric code reproduces the real engine's own report, the compact-vocabulary
//! token counter reproduces the Python oracle's token ids, the CER reproduces `transcripts.json`,
//! and the product-parity judge accepts the reference against itself, tolerates noise inside the
//! tolerance, and rejects each kind of regression (score out of tolerance, a lost clear win, too
//! many flips, a metric drop).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]

use std::path::PathBuf;

use serde_json::Value;

use crate::{
    Group,
    parity::{
        CompactVocab, Metrics, ParityRules, Query, TokenCounter, judge_product_parity, read_dump,
    },
    tokens::{GoldenStep, TokenVerdict, cer_exact, cer_norm, judge_token_ids},
};

const SUITES: [&str; 4] = [
    "contextual_open_suite",
    "dev_suite",
    "test_holdout",
    "v27_stress_1000",
];

fn require_fixtures() -> bool {
    std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
}

/// Prints SKIP (or panics when fixtures are required) and returns `None`.
fn skip<T>(what: &str) -> Option<T> {
    assert!(
        !require_fixtures(),
        "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
    );
    eprintln!("SKIP: {what}");
    None
}

fn sibling(name: &str, var: &str) -> Option<PathBuf> {
    let dir = std::env::var_os(var).map(PathBuf::from).or_else(|| {
        std::env::var_os("CHIME_GOLDEN_DIR").map(|g| PathBuf::from(g).join("..").join(name))
    });
    match dir {
        Some(d) if d.is_dir() => Some(d),
        _ => skip(&format!("{var} / CHIME_GOLDEN_DIR/../{name}")),
    }
}

fn golden_root() -> Option<PathBuf> {
    match std::env::var_os("CHIME_GOLDEN_DIR").map(PathBuf::from) {
        Some(d) if d.is_dir() => Some(d),
        _ => skip("CHIME_GOLDEN_DIR"),
    }
}

fn product_dir() -> Option<PathBuf> {
    sibling("product", "CHIME_PRODUCT_GOLDEN_DIR")
}

fn voice_dir() -> Option<PathBuf> {
    sibling("voice", "CHIME_VOICE_GOLDEN_DIR")
}

fn reference(suite: &str) -> Option<Vec<Query>> {
    let path = product_dir()?.join(format!("mlx_{suite}_cands.jsonl"));
    Some(read_dump(&path).unwrap())
}

/// The model's compact vocabulary when `CHIME_REAL_MODEL_DIR` is set, else one token per character
/// (a looser tolerance, still consistent between the judge and the test that sizes its noise).
fn counter() -> Box<dyn TokenCounter> {
    match std::env::var_os("CHIME_REAL_MODEL_DIR") {
        Some(dir) => {
            Box::new(CompactVocab::from_file(&PathBuf::from(dir).join("vocab.json")).unwrap())
        }
        None => Box::new(|t: &str| t.chars().count()),
    }
}

fn judge(r: &[Query], c: &[Query], tokens: &dyn TokenCounter) -> crate::parity::ParityReport {
    judge_product_parity(r, c, &ParityRules::default(), tokens)
}

/// Margin / flip margin of a query's reference Top-1 versus Top-2 (`None` for a single candidate).
fn margin_ratio(q: &Query, tokens: &dyn TokenCounter) -> Option<f64> {
    let rules = ParityRules::default();
    let (a, b) = (q.cands.first()?, q.cands.get(1)?);
    let flip = rules.score_tol(tokens.count(&a.text)) + rules.score_tol(tokens.count(&b.text));
    Some((a.score - b.score) / flip)
}

#[test]
fn the_metric_code_reproduces_the_product_report() {
    // `golden/product/README.md`: Acc@1, Hit@3, Hit@5, MRR as printed by `chime bench`
    let table = [
        ("contextual_open_suite", 60, 93.33, 100.00, 100.00, 0.9667),
        ("dev_suite", 1258, 91.65, 94.67, 94.75, 0.9314),
        ("test_holdout", 1010, 92.18, 94.26, 94.36, 0.9318),
        ("v27_stress_1000", 866, 95.50, 99.19, 99.42, 0.9724),
    ];
    for (suite, n, acc1, hit3, hit5, mrr) in table {
        let Some(q) = reference(suite) else { return };
        let m = Metrics::of(&q.iter().collect::<Vec<_>>());
        assert_eq!(m.n, n, "{suite}");
        assert!(
            (m.acc1 - acc1).abs() < 0.005,
            "{suite} Acc@1 {} vs {acc1}",
            m.acc1
        );
        assert!(
            (m.hit3 - hit3).abs() < 0.005,
            "{suite} Hit@3 {} vs {hit3}",
            m.hit3
        );
        assert!(
            (m.hit5 - hit5).abs() < 0.005,
            "{suite} Hit@5 {} vs {hit5}",
            m.hit5
        );
        // the bench MRR also counts answers ranked below the five the dump keeps
        assert!(
            (m.mrr - mrr).abs() < 0.0003,
            "{suite} MRR {} vs {mrr}",
            m.mrr
        );
    }
}

#[test]
fn the_compact_vocab_counter_reproduces_the_oracle_token_ids() {
    let Some(root) = golden_root() else { return };
    let Some(model) = std::env::var_os("CHIME_REAL_MODEL_DIR").map(PathBuf::from) else {
        skip::<()>("CHIME_REAL_MODEL_DIR (vocab.json of the base model)");
        return;
    };
    let vocab = CompactVocab::from_file(&model.join("vocab.json")).unwrap();
    let doc: Value =
        serde_json::from_slice(&std::fs::read(root.join("score_candidates.json")).unwrap())
            .unwrap();
    let mut checked = 0;
    for case in doc["cases"].as_array().unwrap() {
        let texts = case["candidates_text"].as_array().unwrap();
        let ids = case["candidates_ids"].as_array().unwrap();
        for (t, i) in texts.iter().zip(ids) {
            let (t, i) = (t.as_str().unwrap(), i.as_array().unwrap());
            assert_eq!(vocab.count(t), i.len(), "token count of `{t}`");
            checked += 1;
        }
    }
    assert!(checked >= 90, "only {checked} candidates checked");
}

#[test]
fn the_reference_dump_judged_against_itself_passes_on_every_suite() {
    let tk = counter();
    for suite in SUITES {
        let Some(r) = reference(suite) else { return };
        let rep = judge(&r, &r, tk.as_ref());
        assert!(rep.passed(), "{suite}\n{rep}");
        assert_eq!(rep.n_matched, r.len(), "{suite}");
        assert_eq!(rep.top1_identical, r.len(), "{suite}");
        assert_eq!(rep.top5_identical, r.len(), "{suite}");
        assert!(rep.max_abs_delta.abs() < f64::EPSILON, "{suite}");
        assert_eq!(rep.score_violations, 0);
        assert_eq!(rep.membership_unexplained, 0);
    }
}

#[test]
fn a_score_perturbed_copy_passes_inside_the_tolerance_and_fails_outside() {
    let tk = counter();
    let rules = ParityRules::default();
    for suite in SUITES {
        let Some(r) = reference(suite) else { return };
        // every candidate moves by 90 % of its own tolerance, sign alternating with its position;
        // the list order is kept, as an engine whose ranking is robust to this noise would
        let mut c = r.clone();
        for (qi, q) in c.iter_mut().enumerate() {
            for (ci, cd) in q.cands.iter_mut().enumerate() {
                let sign = if (qi + ci) % 2 == 0 { 0.9 } else { -0.9 };
                cd.score += sign * rules.score_tol(tk.count(&cd.text));
            }
        }
        let rep = judge(&r, &c, tk.as_ref());
        assert_eq!(rep.score_violations, 0, "{suite}\n{rep}");
        assert!(
            rep.worst_ratio > 0.85 && rep.worst_ratio < 0.95,
            "{suite}: {}",
            rep.worst_ratio
        );
        assert!(rep.passed(), "{suite}\n{rep}");

        // one candidate beyond the tolerance, in the middle of the suite
        let q = r.len() / 2;
        let tol = rules.score_tol(tk.count(&c[q].cands[1].text));
        c[q].cands[1].score = r[q].cands[1].score - 1.05 * tol;
        let rep = judge(&r, &c, tk.as_ref());
        assert_eq!(rep.score_violations, 1, "{suite}\n{rep}");
        assert!(!rep.passed(), "{suite}");
    }
}

#[test]
fn a_top1_swapped_copy_fails_on_a_clear_win_and_tolerates_near_ties() {
    let tk = counter();
    for suite in ["dev_suite", "test_holdout"] {
        let Some(r) = reference(suite) else { return };
        let ratio = |q: &Query| margin_ratio(q, tk.as_ref());
        // a clear MLX win swapped: caught even though 1 query is only 0.08 % of the suite
        let clear = r
            .iter()
            .position(|q| ratio(q).is_some_and(|x| x > 1.0))
            .unwrap();
        let mut c = r.clone();
        c[clear].cands.swap(0, 1);
        let rep = judge(&r, &c, tk.as_ref());
        assert_eq!(rep.top1_clear_win_violations, 1, "{suite}\n{rep}");
        assert_eq!(rep.score_violations, 0, "scores travel with their texts");
        assert!(!rep.passed(), "{suite}");

        // one near-tie swapped (margin below a tenth of the flip margin): allowed
        let near: Vec<usize> = r
            .iter()
            .enumerate()
            .filter(|(_, q)| ratio(q).is_some_and(|x| x.abs() < 0.1))
            .map(|(i, _)| i)
            .collect();
        assert!(near.len() > 6, "{suite} has only {} near ties", near.len());
        let mut c = r.clone();
        c[near[0]].cands.swap(0, 1);
        let rep = judge(&r, &c, tk.as_ref());
        assert_eq!(rep.top1_flips_allowed, 1, "{suite}\n{rep}");
        assert_eq!(rep.top1_clear_win_violations, 0);
        assert!(
            rep.passed(),
            "one flip of {} queries is inside 99.5 %\n{rep}",
            r.len()
        );

        // more near-tie flips than 0.5 % of the queries: the agreement rule fails, not the
        // clear-win rule
        let allowed = ((1.0 - crate::parity::MIN_TOP1_AGREEMENT) * r.len() as f64).floor() as usize;
        let mut c = r.clone();
        let needed = allowed + 1;
        let near_loose: Vec<usize> = r
            .iter()
            .enumerate()
            .filter(|(_, q)| ratio(q).is_some_and(|x| x.abs() < 0.5))
            .map(|(i, _)| i)
            .collect();
        assert!(
            near_loose.len() >= needed,
            "{suite}: {} near ties",
            near_loose.len()
        );
        for &i in near_loose.iter().take(needed) {
            c[i].cands.swap(0, 1);
        }
        let rep = judge(&r, &c, tk.as_ref());
        assert_eq!(rep.top1_clear_win_violations, 0, "{suite}\n{rep}");
        assert!(
            rep.top1_agreement() < crate::parity::MIN_TOP1_AGREEMENT,
            "{suite}\n{rep}"
        );
        assert!(!rep.passed(), "{suite}");
    }
}

#[test]
fn a_metric_drop_beyond_0_3_points_fails_even_when_every_swap_is_a_near_tie() {
    let tk = counter();
    let Some(r) = reference("dev_suite") else {
        return;
    };
    // swap Top-1/Top-2 on near-tie queries whose answer is at rank 1 until Acc@1 drops > 0.3 points
    let rules = ParityRules {
        min_top1_agreement: 0.0, // isolate the metric rule
        ..ParityRules::default()
    };
    let mut c = r.clone();
    let mut swapped = 0;
    for (q, cq) in r.iter().zip(c.iter_mut()) {
        let near = margin_ratio(q, tk.as_ref()).is_some_and(|x| x.abs() < 1.0);
        if near
            && q.cands
                .first()
                .is_some_and(|f| q.expected.contains(&f.text))
        {
            cq.cands.swap(0, 1);
            swapped += 1;
        }
    }
    let rep = judge_product_parity(&r, &c, &rules, tk.as_ref());
    assert!(swapped > 5, "{swapped}");
    assert_eq!(rep.top1_clear_win_violations, 0, "{rep}");
    assert!(
        rep.reference.acc1 - rep.candidate.acc1 > 0.3,
        "{swapped} swaps cost only {:.3} points",
        rep.reference.acc1 - rep.candidate.acc1
    );
    assert!(
        rep.checks
            .iter()
            .any(|ck| ck.name == "Acc@1 / Hit@3 / MRR" && !ck.passed),
        "{rep}"
    );
}

#[test]
fn a_prefix_run_is_judged_on_the_matched_queries_only() {
    let tk = counter();
    let Some(r) = reference("dev_suite") else {
        return;
    };
    let prefix = r[..300].to_vec();
    let strict = judge(&r, &prefix, tk.as_ref());
    assert!(!strict.passed());
    assert_eq!((strict.n_matched, strict.n_missing), (300, r.len() - 300));
    let rules = ParityRules {
        require_full_coverage: false,
        ..ParityRules::default()
    };
    let rep = judge_product_parity(&r, &prefix, &rules, tk.as_ref());
    assert!(rep.passed(), "{rep}");
    assert_eq!(rep.reference.n, 300);
}

/// The real engine against itself: the same queries in reverse order, and each query alone in a
/// fresh process. Scores move by up to 0.032 nats (the prefix cache computes the shared root KV
/// with different kernel shapes), yet this is a CORRECT run: a judge that rejects it is too tight.
#[test]
fn the_real_engines_own_order_noise_is_inside_the_tolerance() {
    let tk = counter();
    let Some(r) = reference("dev_suite") else {
        return;
    };
    let Some(dir) = product_dir() else { return };
    let rules = ParityRules {
        require_full_coverage: false,
        ..ParityRules::default()
    };
    for (file, n, max_delta, min_top5) in [
        (
            "noise/mlx_dev300_reverse_order_cands.jsonl",
            300,
            0.0320,
            297,
        ),
        ("noise/mlx_dev25_fresh_process_cands.jsonl", 25, 0.0224, 24),
    ] {
        let Ok(noisy) = read_dump(&dir.join(file)) else {
            skip::<()>(file);
            continue;
        };
        let rep = judge_product_parity(&r, &noisy, &rules, tk.as_ref());
        assert_eq!(rep.n_matched, n, "{file}");
        assert!(rep.passed(), "{file}\n{rep}");
        // it really is noisy (not a copy of the reference) and as small as D2 measured
        assert!(
            rep.max_abs_delta > 0.5 * max_delta,
            "{file}: {}",
            rep.max_abs_delta
        );
        assert!(
            rep.max_abs_delta < max_delta + 1e-4,
            "{file}: {}",
            rep.max_abs_delta
        );
        assert_eq!(rep.top1_identical, n, "{file}");
        assert!(
            rep.top5_identical >= min_top5,
            "{file}: {}",
            rep.top5_identical
        );
        // the tolerance leaves at least a factor 15 over the engine's own noise
        assert!(rep.worst_ratio < 1.0 / 15.0, "{file}: {}", rep.worst_ratio);
    }
}

#[test]
fn the_per_token_slope_is_the_worst_calibrated_one() {
    let Some(root) = golden_root() else { return };
    let doc: Value =
        serde_json::from_slice(&std::fs::read(root.join("tolerances.json")).unwrap()).unwrap();
    let sc = doc
        .pointer("/scalars/score_candidates")
        .unwrap()
        .as_object()
        .unwrap();
    let worst = sc
        .values()
        .map(|v| {
            v.pointer("/candle_tol/per_token")
                .unwrap()
                .as_f64()
                .unwrap()
        })
        .fold(0.0, f64::max);
    let floor = sc
        .values()
        .map(|v| v.pointer("/candle_tol/floor").unwrap().as_f64().unwrap())
        .fold(0.0, f64::max);
    assert!(
        (worst - crate::parity::PER_TOKEN_TOL).abs() < 1e-4,
        "{worst}"
    );
    assert!((floor - crate::parity::SCORE_FLOOR).abs() < 1e-9, "{floor}");
}

#[test]
fn cer_reproduces_transcripts_json() {
    let Some(dir) = voice_dir() else { return };
    let doc: Value =
        serde_json::from_slice(&std::fs::read(dir.join("transcripts.json")).unwrap()).unwrap();
    // Python's round(x, 4) breaks exact binary ties (5/32 = 0.15625) to even
    let round4 = |x: f64| (x * 1e4).round_ties_even() / 1e4;
    let (mut checked, mut scored) = (0, 0);
    for (clip, c) in doc["clips"].as_object().unwrap() {
        let intended = c["intended"].as_str().unwrap();
        for (model, m) in c["models"].as_object().unwrap() {
            let mut rows: Vec<(String, &Value)> = Vec::new();
            let raw = &m["raw_model_output"];
            if raw.get("text").is_some() && raw.get("cer_exact").is_some() {
                rows.push(("raw".into(), raw));
            }
            for style in ["written_polish", "light_clean", "raw"] {
                let e = &m["product_worker"][style];
                if e.get("final_text").is_some() && e.get("cer_exact").is_some() {
                    rows.push((style.into(), e));
                }
            }
            for (what, e) in rows {
                let hyp = e
                    .get("text")
                    .or_else(|| e.get("final_text"))
                    .and_then(Value::as_str)
                    .unwrap();
                for (name, got, key) in [
                    ("exact", cer_exact(intended, hyp), "cer_exact"),
                    ("norm", cer_norm(intended, hyp), "cer_norm"),
                ] {
                    let oracle = e[key].as_f64();
                    assert_eq!(
                        got.map(round4),
                        oracle.map(round4),
                        "{clip}/{model}/{what} cer_{name}: hyp `{hyp}`"
                    );
                    checked += 1;
                }
            }
            if raw.get("cer_exact").is_some_and(|v| !v.is_null()) {
                scored += 1;
            }
        }
    }
    assert!(checked >= 150, "only {checked} CER values compared");
    assert!(scored >= 30, "only {scored} scored clip x model pairs");

    // the per-model means of the summary
    for (model, s) in doc["summary"].as_object().unwrap() {
        let vals: Vec<f64> = doc["clips"]
            .as_object()
            .unwrap()
            .values()
            .filter_map(|c| c["models"][model]["raw_model_output"]["cer_exact"].as_f64())
            .collect();
        let mean = vals.iter().sum::<f64>() / vals.len() as f64;
        assert!(
            (round4(mean) - s["mean_cer_exact_raw_model_output"].as_f64().unwrap()).abs() < 1.5e-4,
            "{model}: mean {mean}"
        );
        assert_eq!(vals.len() as u64, s["n_scored_clips"].as_u64().unwrap());
    }
}

#[test]
fn the_near_tie_rule_on_the_real_asr_decoder_dumps() {
    let Some(dir) = voice_dir() else { return };
    let tol_doc: Value =
        serde_json::from_slice(&std::fs::read(dir.join("tolerances.json")).unwrap()).unwrap();
    let tol_lp = tol_doc
        .pointer("/rules/parity/asr_decoder/tol_lp")
        .unwrap()
        .as_f64()
        .unwrap();
    for model in ["0.6b", "pro", "pro-lora"] {
        let g = Group::load(&dir.join("real_engine"), &format!("asr_{model}")).unwrap();
        let (mut clips, mut near_ties_exercised, mut clear_exercised) = (0, 0, 0);
        for (clip, c) in g.meta["clips"].as_object().unwrap() {
            let Some(out) = c.get("out_ids").and_then(Value::as_array) else {
                continue; // silence_only: no model ran
            };
            let out: Vec<i32> = out
                .iter()
                .map(|v| i32::try_from(v.as_i64().unwrap()).unwrap())
                .collect();
            let ids = g.tensor(&format!("{clip}.dec.topk_ids")).unwrap();
            let lps = g.tensor(&format!("{clip}.dec.topk_lp")).unwrap();
            let k = ids.shape[1];
            let rows = ids.shape[0];
            let id_rows: Vec<Vec<i32>> = ids.as_i32().chunks(k).map(<[i32]>::to_vec).collect();
            let lp_rows: Vec<Vec<f32>> = lps.data.chunks(k).map(<[f32]>::to_vec).collect();
            let steps: Vec<GoldenStep<'_>> = id_rows
                .iter()
                .zip(&lp_rows)
                .take(out.len() + 1) // the dump runs one row past the stop
                .map(|(ids, lp)| GoldenStep { ids, lp })
                .collect();
            assert!(rows > out.len(), "{clip}");
            let stop = c["terminal_row_argmax"]
                .as_i64()
                .and_then(|v| i32::try_from(v).ok())
                .unwrap();
            let what = format!("{model}/{clip}");

            // the golden run against itself
            let v = judge_token_ids(&what, &out, &out, &steps, stop, tol_lp).unwrap();
            assert_eq!(v, TokenVerdict::Identical);
            clips += 1;

            // a near-tie row replaced by the golden runner-up: a legitimate divergence
            let margin = |r: usize| f64::from(lp_rows[r][0]) - f64::from(lp_rows[r][1]);
            if let Some(r) = (0..out.len()).find(|&r| margin(r) <= 2.0 * tol_lp) {
                let mut got = out[..r].to_vec();
                got.push(id_rows[r][1]);
                got.extend_from_slice(&[0, 0, 0]); // whatever follows is not compared
                let v = judge_token_ids(&what, &got, &out, &steps, stop, tol_lp).unwrap();
                assert_eq!(v, TokenVerdict::NearTieDivergence { step: r });
                near_ties_exercised += 1;
            }
            // a clear-win row replaced by the runner-up: rejected
            if let Some(r) = (0..out.len()).find(|&r| margin(r) > 2.0 * tol_lp) {
                let mut got = out.clone();
                got[r] = id_rows[r][1];
                assert!(judge_token_ids(&what, &got, &out, &steps, stop, tol_lp).is_err());
                clear_exercised += 1;
            }
        }
        assert_eq!(clips, 13, "{model}: the dump has 13 clips with a model run");
        assert!(
            near_ties_exercised >= 3,
            "{model}: only {near_ties_exercised} clips with a near tie"
        );
        assert_eq!(clear_exercised, 13, "{model}");
    }
}
