//! Backend conformance harness: runs one golden fixture directory against any [`NeuralBackend`].
//!
//! A fixture directory (see `design/generic.proto/oracle-demo/gen_tiny_rand_golden.py`) holds
//! `config.json`, `model.safetensors`, `lora.safetensors`, `cases.json` and
//! `expected.safetensors` produced by an *independent* oracle (Python MLX, one beam at a time).
//! Every backend crate calls [`run_tiny_rand`] from its own `#[test]`, so MLX, candle and the
//! reference backend are held to the same numbers and the same tolerance.

use std::path::Path;

use chime_nn::st_header::read_all_f32;
use serde::Deserialize;

use crate::{
    CausalLm, LoraMountSpec, LoraRouting, ModelConfig, NeuralBackend, PrefixCache, PrefixCacheOf,
};

#[derive(Debug, Deserialize)]
struct PrefixCase {
    prefix_ids: Vec<u32>,
    lora_scales: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct StepCase {
    parents: Vec<Vec<u32>>,
    step_tokens: Vec<u32>,
    allowed: Vec<u32>,
    lora_scales: Vec<f32>,
}

#[derive(Debug, Deserialize)]
struct Step2Case {
    step_tokens: Vec<u32>,
    allowed: Vec<u32>,
}

#[derive(Debug, Deserialize)]
struct ScoreCase {
    prefix_ids: Vec<u32>,
    cands: Vec<Vec<u32>>,
    closure_ids: Vec<u32>,
    closure_weight: f32,
}

#[derive(Debug, Deserialize)]
struct Cases {
    prefix: PrefixCase,
    step: StepCase,
    step2: Step2Case,
    score: ScoreCase,
}

fn max_abs_diff(name: &str, got: &[f32], want: &[f32], tol: f32) -> Result<f32, String> {
    if got.len() != want.len() {
        return Err(format!(
            "{name}: length {} != expected {}",
            got.len(),
            want.len()
        ));
    }
    let worst = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0_f32, f32::max);
    if worst > tol {
        return Err(format!(
            "{name}: max |diff| {worst:e} exceeds tolerance {tol:e}; got[..6]={:?} want[..6]={:?}",
            &got[..got.len().min(6)],
            &want[..want.len().min(6)]
        ));
    }
    Ok(worst)
}

/// Runs the `tiny-rand` fixture in `dir` on backend `B` and returns the worst absolute error per
/// check (`prefix`, `step`, `step2`, `score`), or the first violated tolerance.
///
/// # Errors
///
/// Returns a human-readable description of the first load failure or tolerance violation.
pub fn run_tiny_rand<B: NeuralBackend>(
    dir: &Path,
    tol: f32,
) -> Result<Vec<(&'static str, f32)>, String> {
    let e = |what: &str, err: &dyn std::fmt::Display| format!("{what}: {err}");
    let cfg: ModelConfig = serde_json::from_slice(
        &std::fs::read(dir.join("config.json")).map_err(|x| e("config", &x))?,
    )
    .map_err(|x| e("config json", &x))?;
    let cases: Cases =
        serde_json::from_slice(&std::fs::read(dir.join("cases.json")).map_err(|x| e("cases", &x))?)
            .map_err(|x| e("cases json", &x))?;
    let exp = read_all_f32(&dir.join("expected.safetensors")).map_err(|x| e("expected", &x))?;
    let want = |k: &str| -> Result<&[f32], String> {
        exp.get(k)
            .map(|t| t.1.as_slice())
            .ok_or_else(|| format!("expected.safetensors lacks `{k}`"))
    };

    let mut lm =
        B::Lm::load_file(&cfg, &dir.join("model.safetensors")).map_err(|x| e("load", &x))?;
    lm.mount_lora(&LoraMountSpec {
        id: "golden".into(),
        path: dir.join("lora.safetensors"),
        scale: 1.0,
        routing: LoraRouting::Always,
    })
    .map_err(|x| e("mount_lora", &x))?;
    let scales = &cases.prefix.lora_scales;
    let mut report = Vec::new();

    // 1. prefix prefill -> next-token log-probs over the whole vocabulary
    let mut cache = PrefixCacheOf::<B>::default();
    lm.ensure_prefix_cached_with_scales(&cases.prefix.prefix_ids, scales, &mut cache)
        .map_err(|x| e("prefill", &x))?;
    report.push((
        "prefix",
        max_abs_diff(
            "prefix",
            cache.next_token_log_probs(),
            want("prefix_lps")?,
            tol,
        )?,
    ));

    // 2. one batched step over beams of DIFFERENT seq_len (heterogeneous parents)
    let mut kvs = Vec::new();
    for ids in &cases.step.parents {
        let mut c = PrefixCacheOf::<B>::default();
        lm.ensure_prefix_cached_with_scales(ids, &cases.step.lora_scales, &mut c)
            .map_err(|x| e("parent prefill", &x))?;
        kvs.push(c.to_beam_kv());
    }
    let parents: Vec<&_> = kvs.iter().collect();
    let (lps, kids) = lm
        .step_beams_gather_lps(
            &parents,
            &cases.step.step_tokens,
            &cases.step.allowed,
            &cases.step.lora_scales,
        )
        .map_err(|x| e("step", &x))?;
    report.push(("step", max_abs_diff("step", &lps, want("step_lps")?, tol)?));

    // 3. chain a second step from the CHILD kv handles (checks child KV content, not just lps)
    let kid_refs: Vec<&_> = kids.iter().collect();
    let lps2 = lm
        .step_beams_gather_lps_no_kv(
            &kid_refs,
            &cases.step2.step_tokens,
            &cases.step2.allowed,
            &cases.step.lora_scales,
        )
        .map_err(|x| e("step2", &x))?;
    report.push((
        "step2",
        max_abs_diff("step2", &lps2, want("step2_lps")?, tol)?,
    ));

    // 4. batched candidate scoring with right-boundary closure
    let mut c = PrefixCacheOf::<B>::default();
    lm.ensure_prefix_cached_with_scales(&cases.score.prefix_ids, scales, &mut c)
        .map_err(|x| e("score prefill", &x))?;
    let joint = lm
        .score_candidates_with_closure(
            &c,
            &cases.score.cands,
            scales,
            &cases.score.closure_ids,
            cases.score.closure_weight,
        )
        .map_err(|x| e("score", &x))?;
    report.push((
        "score",
        max_abs_diff("score", &joint, want("score_joint")?, tol)?,
    ));
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn golden_dir(variant: &str) -> Option<std::path::PathBuf> {
        let root = std::env::var_os("CHIME_SEAM_GOLDEN")?;
        Some(std::path::PathBuf::from(root).join(variant))
    }

    macro_rules! conformance {
        ($($name:ident: $backend:ty),+ $(,)?) => {$(
            #[test]
            fn $name() {
                for variant in ["exact", "snlm"] {
                    let Some(dir) = golden_dir(variant) else { return };
                    match run_tiny_rand::<$backend>(&dir, 2e-4) {
                        Ok(rep) => eprintln!("{} {variant}: worst |diff| {rep:?}", stringify!($name)),
                        Err(msg) => panic!("{} {variant}: {msg}", stringify!($name)),
                    }
                }
            }
        )+};
    }

    conformance!(reference_backend_matches_python_mlx_oracle: crate::ref_backend::RefBackend);
    #[cfg(chime_mlx)]
    conformance!(mlx_backend_matches_python_mlx_oracle: chime_mlx::MlxBackend);
}
