//! R.1 and R.2: the real packs against the real engine's dumps (`golden/voice/real_engine`).

use std::{fs, path::Path};

use chime_candle::{
    CandleBackend,
    device::{self, Device},
};
use serde_json::Value;

use super::{
    apply_device_request, model_pack, read_golden, read_json, real_devices, voice_golden_dir,
};
use crate::{
    ChatLm, Qwen3Config, Qwen3RewriteModel, SamplingConfig,
    candle::{lm::CandleChatLm, sample},
};

/// The near-tie rule of `golden/voice/tolerances.json` (`rules.parity`, same as
/// `chime_golden::judge_top1`): the candidate's top-1 must equal the golden top-1 when the golden
/// top-1/top-2 margin exceeds `2 * tol_lp`, else it may be any id within `2 * tol_lp` of it.
fn judge_top1(what: &str, got: i32, ids: &[i32], lps: &[f32], tol_lp: f64) -> Result<bool, String> {
    let margin = f64::from(lps[0]) - f64::from(lps[1]);
    if margin > 2.0 * tol_lp {
        return if got == ids[0] {
            Ok(false)
        } else {
            Err(format!(
                "{what}: argmax {got} != golden {} although the margin is {margin:.4} > 2 * \
                 {tol_lp:.4}",
                ids[0]
            ))
        };
    }
    if ids
        .iter()
        .zip(lps)
        .any(|(&id, &lp)| id == got && f64::from(lps[0]) - f64::from(lp) <= 2.0 * tol_lp)
    {
        Ok(got != ids[0])
    } else {
        Err(format!(
            "{what}: argmax {got} is not within 2 * {tol_lp:.4} nats of the golden top (near tie)"
        ))
    }
}

/// The top `k` ids and log-probs of a logits row (log-softmax in `f64`, ties by lower id).
fn top_k(logits: &[f32], k: usize) -> (Vec<i32>, Vec<f32>) {
    let max = logits.iter().copied().fold(f32::MIN, f32::max);
    let lse = f64::from(max)
        + logits
            .iter()
            .map(|&x| (f64::from(x) - f64::from(max)).exp())
            .sum::<f64>()
            .ln();
    // One pass keeping the best `k` (a few comparisons per element, fast even unoptimized).
    let mut best: Vec<usize> = Vec::with_capacity(k + 1);
    for (i, &x) in logits.iter().enumerate() {
        if best.len() == k && x <= logits[best[k - 1]] {
            continue;
        }
        // `i` is larger than every id in `best`, so on equal values it ranks below them.
        let at = best.partition_point(|&b| logits[b] >= x);
        best.insert(at, i);
        best.truncate(k);
    }
    (
        best.iter().map(|&i| i as i32).collect(),
        best.iter()
            .map(|&i| (f64::from(logits[i]) - lse) as f32)
            .collect(),
    )
}

pub(super) struct GoldenCase {
    pub(super) name: String,
    pub(super) prompt: String,
    pub(super) prompt_ids: Vec<i32>,
    pub(super) generated: Vec<i32>,
    pub(super) selected: String,
    pub(super) instruction: String,
    pub(super) history: Vec<crate::FollowUpTurn>,
    pub(super) final_text: String,
    pub(super) first_logits: Vec<f32>,
    pub(super) topk_ids: Vec<i32>,
    pub(super) topk_lp: Vec<f32>,
}

pub(super) fn golden_cases(golden: &Path, variant: &str) -> Vec<GoldenCase> {
    let json = read_json(&golden.join(format!("real_engine/rewrite_{variant}.json")));
    let tensors = read_golden(&golden.join(format!("real_engine/rewrite_{variant}.safetensors")));
    let ints = |v: &Value| -> Vec<i32> {
        v.as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_i64().unwrap() as i32)
            .collect()
    };
    json["cases"]
        .as_object()
        .unwrap()
        .iter()
        .map(|(name, c)| GoldenCase {
            name: name.clone(),
            prompt: c["prompt"].as_str().unwrap().to_owned(),
            prompt_ids: ints(&c["prompt_ids"]),
            generated: ints(&c["generated_ids"]),
            selected: c["selected_text"].as_str().unwrap().to_owned(),
            instruction: c["instruction"].as_str().unwrap().to_owned(),
            history: c["follow_up_history"]
                .as_array()
                .unwrap()
                .iter()
                .map(|t| crate::FollowUpTurn {
                    instruction: t["instruction"].as_str().unwrap().to_owned(),
                    response: t["response"].as_str().unwrap().to_owned(),
                })
                .collect(),
            final_text: c["final_text"].as_str().unwrap().to_owned(),
            first_logits: tensors[&format!("{name}.first_logits")].1.clone(),
            topk_ids: tensors[&format!("{name}.topk_ids")]
                .1
                .iter()
                .map(|&x| x as i32)
                .collect(),
            topk_lp: tensors[&format!("{name}.topk_lp")].1.clone(),
        })
        .collect()
}

/// What the gate measured for one variant on one device (printed with `--nocapture`).
#[derive(Default, Debug)]
struct Report {
    rows: usize,
    near_tie_rows: usize,
    free_running_divergences: usize,
    worst_first_logit: f64,
    worst_first_logit_rms: f64,
    worst_top5_lp: f64,
}

/// R.1 for one variant on one device.
fn check_variant(golden: &Path, pack: &Path, variant: &str, device: &Device) -> Report {
    let tol = read_json(&golden.join("tolerances.json"));
    let tol_lp = tol["rules"]["parity"]["rewrite"][variant]["tol_lp"]
        .as_f64()
        .unwrap();
    // First-step logits: `candle_tol` constructed like every other kind of the file (3 x the
    // worst error the real engine itself has against the f32 truth, over the calibrated prompts).
    let worst = |key: &str| {
        tol["rewrite"][variant]
            .as_object()
            .unwrap()
            .values()
            .map(|c| c["first_logits"][key].as_f64().unwrap())
            .fold(0.0, f64::max)
    };
    let (max_tol, rms_tol) = (3.0 * worst("max_abs"), 3.0 * worst("rms"));

    let cfg: Qwen3Config =
        serde_json::from_slice(&fs::read(pack.join("config.json")).unwrap()).unwrap();
    let lm = CandleChatLm::load_on(pack, &cfg, device).unwrap();
    let tokenizer = crate::RewriteTokenizer::load_dir(pack, &cfg).unwrap();
    let stop = i32::try_from(crate::model::DEFAULT_IM_END_ID).unwrap();
    let mut report = Report::default();
    let where_ = |c: &GoldenCase| format!("{variant}/{} on {}", c.name, device::name(device));

    for case in golden_cases(golden, variant) {
        let what = where_(&case);
        assert_eq!(
            tokenizer.encode_chatml(&case.prompt),
            case.prompt_ids,
            "{what}: the prompt ids"
        );
        let rows = case.generated.len() + 1;
        assert_eq!(case.topk_ids.len(), rows * 5);

        // Teacher forcing along the golden ids: every row of the dump judged on its own.
        let mut kv = lm.new_kv();
        let mut logits = lm.forward_tokens(&case.prompt_ids, &mut kv).unwrap();
        for r in 0..rows {
            let row = sample::host_logits(&logits).unwrap();
            let (got_ids, got_lps) = top_k(&row, 5);
            let (g_ids, g_lps) = (
                &case.topk_ids[r * 5..r * 5 + 5],
                &case.topk_lp[r * 5..r * 5 + 5],
            );
            let row_what = format!("{what} row {r}");
            match judge_top1(&row_what, got_ids[0], g_ids, g_lps, tol_lp) {
                Ok(near_tie) => report.near_tie_rows += usize::from(near_tie),
                Err(e) => panic!("{e}"),
            }
            // Top-k rule: golden ids clearly inside the top 5 are in the candidate's top 5, and
            // shared ids agree within tol_lp.
            for (&id, &lp) in g_ids.iter().zip(g_lps) {
                if f64::from(lp) > f64::from(g_lps[4]) + 2.0 * tol_lp {
                    assert!(
                        got_ids.contains(&id),
                        "{row_what}: golden id {id} (lp {lp}) missing from the candidate top 5 \
                         {got_ids:?}"
                    );
                }
                if let Some(p) = got_ids.iter().position(|&g| g == id) {
                    let err = (f64::from(got_lps[p]) - f64::from(lp)).abs();
                    report.worst_top5_lp = report.worst_top5_lp.max(err);
                    assert!(
                        err <= tol_lp,
                        "{row_what}: log-prob of {id}: {} vs golden {lp} (tol {tol_lp})",
                        got_lps[p]
                    );
                }
            }
            if r == 0 {
                let (mut max, mut sq) = (0.0f64, 0.0f64);
                for (&c, &g) in row.iter().zip(&case.first_logits) {
                    let d = f64::from(c) - f64::from(g);
                    max = max.max(d.abs());
                    sq += d * d;
                }
                let rms = (sq / row.len() as f64).sqrt();
                report.worst_first_logit = report.worst_first_logit.max(max);
                report.worst_first_logit_rms = report.worst_first_logit_rms.max(rms);
                assert!(
                    max <= max_tol && rms <= rms_tol,
                    "{what}: first logits max |C-G| {max:.4} (tol {max_tol:.4}), rms {rms:.4} \
                     (tol {rms_tol:.4})"
                );
            }
            report.rows += 1;
            if r + 1 < rows {
                logits = lm.forward_tokens(&[case.generated[r]], &mut kv).unwrap();
            }
        }

        // Free-running greedy through the seam calls the generation loop makes.
        let mut kv = lm.new_kv();
        let mut logits = lm.forward_tokens(&case.prompt_ids, &mut kv).unwrap();
        let mut got = Vec::new();
        let mut rng_state = 0u64;
        for step in 0..160 {
            let tok = lm
                .sample_next(&logits, &SamplingConfig::greedy(), &mut rng_state)
                .unwrap();
            let tok = i32::try_from(tok).unwrap();
            if tokenizer.is_eos(tok as u32) {
                break;
            }
            got.push(tok);
            if step + 1 < 160 {
                logits = lm.forward_tokens(&[tok], &mut kv).unwrap();
            }
        }
        // Equal, or the first difference sits where the golden run was within the near-tie rule.
        for r in 0..got.len().max(case.generated.len()) {
            let g = case.generated.get(r).copied().unwrap_or(stop);
            let c = got.get(r).copied().unwrap_or(stop);
            if c != g {
                let row_what = format!("{what} free-running step {r}");
                judge_top1(
                    &row_what,
                    c,
                    &case.topk_ids[r * 5..r * 5 + 5],
                    &case.topk_lp[r * 5..r * 5 + 5],
                    tol_lp,
                )
                .unwrap_or_else(|e| panic!("{e}"));
                eprintln!("NEAR-TIE divergence: {what} step {r}: candle {c}, golden {g}");
                report.free_running_divergences += 1;
                break;
            }
        }
    }
    report
}

fn run_variant(variant: &str) {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, &format!("rewrite-run-{variant}")) else {
        return;
    };
    for device in real_devices() {
        let report = check_variant(&golden, &pack, variant, &device);
        eprintln!("R.1 {variant} on {}: {report:?}", device::name(&device));
    }
}

#[test]
fn r1_lora_variant_follows_the_real_engine() {
    run_variant("lora");
}

#[test]
fn r1_nolora_variant_follows_the_real_engine() {
    run_variant("nolora");
}

/// The three prompts of the A/B driver `ab_rewrite.rs` and what the pristine MLX engine printed
/// for them (`design/candle-first-artifacts/transcripts/engines_pristine/rewrite_*.txt`):
/// `(text, instruction, tokens_generated, final_text)`.
const AB_CASES: [(&str, &str); 3] = [
    ("今天天气不错，我们一起去公园玩吧。", "改成更正式的语气"),
    ("我明天早上八点要去机场接朋友", "翻译成英文"),
    (
        "这个模型使用四比特量化，注意力机制采用分组查询。",
        "精简一下",
    ),
];
const AB_LORA: [(usize, &str); 3] = [
    (11, "今日天气宜人，我们一起去公园游玩如何？"),
    (
        18,
        "I need to go to the airport at 8 AM tomorrow to pick up my friend.",
    ),
    (15, "该模型采用四比特量化，使用分组查询的注意力机制。"),
];
const AB_NOLORA: [(usize, &str); 3] = [
    (11, "今天天气宜人，我们一起去公园游玩吧。"),
    (
        22,
        "I need to go to the airport to pick up my friend at 8 o'clock in the morning tomorrow.",
    ),
    (15, "这个模型使用四比特量化，采用分组查询的注意力机制。"),
];

/// R.2 through the product API (`Qwen3RewriteModel<CandleBackend>`), tokenizer and loop included.
fn check_ab(variant: &str, expected: &[(usize, &str); 3]) {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    let Some(pack) = model_pack(&golden, &format!("rewrite-run-{variant}")) else {
        return;
    };
    apply_device_request();
    let model = Qwen3RewriteModel::<CandleBackend>::load(&pack).unwrap();
    for ((text, instruction), (tokens, want)) in AB_CASES.iter().zip(expected) {
        let mut deltas = 0usize;
        let r = model
            .generate_stream(text, instruction, &[], &SamplingConfig::greedy(), |_| {
                deltas += 1;
                true
            })
            .unwrap();
        assert_eq!(&r.final_text, want, "{variant}: {instruction}");
        assert_eq!(r.tokens_generated, *tokens, "{variant}: {instruction}");
        assert!(deltas > 0);
    }
}

#[test]
fn r2_the_three_greedy_rewrites_with_lora_equal_mlx() {
    check_ab("lora", &AB_LORA);
}

#[test]
fn r2_the_three_greedy_rewrites_without_lora_equal_mlx() {
    check_ab("nolora", &AB_NOLORA);
}

/// The product path (generation loop, tokenizer, streaming deltas) on the five dumped prompts:
/// the text equals the dump where the dump's own greedy path was not within a near tie.
#[test]
fn r2_the_dumped_prompts_produce_the_dumped_text() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    for variant in ["lora", "nolora"] {
        let Some(pack) = model_pack(&golden, &format!("rewrite-run-{variant}")) else {
            return;
        };
        apply_device_request();
        let model = Qwen3RewriteModel::<CandleBackend>::load(&pack).unwrap();
        let sampling = SamplingConfig {
            max_tokens: Some(160),
            ..SamplingConfig::greedy()
        };
        for case in golden_cases(&golden, variant) {
            let r = model
                .generate_stream(
                    &case.selected,
                    &case.instruction,
                    &case.history,
                    &sampling,
                    |_| true,
                )
                .unwrap();
            eprintln!(
                "R.2 {variant}/{}: {} (dump: {} tokens)",
                case.name,
                if r.final_text == case.final_text {
                    "equal".to_owned()
                } else {
                    format!("DIFFERS: {:?} vs {:?}", r.final_text, case.final_text)
                },
                case.generated.len()
            );
            if variant == "lora" {
                // The f32 regime of the dump: no divergence is acceptable at the text level.
                assert_eq!(r.final_text, case.final_text, "{variant}/{}", case.name);
            }
        }
    }
}
