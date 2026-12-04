//! Backend conformance harness: runs one golden fixture directory against any [`NeuralBackend`].
//!
//! A fixture directory (see `oracle/tiny/gen_tiny_rand_golden.py` in the port workspace) holds
//! `config.json`, `model.safetensors`, `lora.safetensors`, `cases.json` and
//! `expected.safetensors` produced by an *independent* oracle (Python MLX, one beam at a time).
//! Every backend crate calls [`run_tiny_rand`] from its own `#[test]`, so MLX, candle and the
//! reference backend are held to the same numbers and the same tolerance.
//!
//! The second half of the file is the **Tier-2 judge harness**: no real judge bundle is shipped
//! with the model packs, so nothing else executes the judge head with weights.
//! [`write_synthetic_judge_bundle`] writes a tiny random bundle with the tensor names (and, on
//! request, the `F16` dtype) of a real one, and [`run_judge_roundtrip`] loads it on any backend,
//! scores markers, and holds the result to [`crate::ref_backend::RefJudge`], an independent
//! dense-f32 implementation.

use std::path::{Path, PathBuf};

use chime_nn::st_header::read_all_f32;
use chime_phonetics::ShuangpinScheme;
use safetensors::{Dtype, tensor::TensorView};
use serde::Deserialize;

use crate::{
    CausalLm, ListwiseJudge, LoraMountSpec, LoraRouting, ModelConfig, NeuralBackend,
    NeuralBeamCandidate, NeuralError, PrefixCache, PrefixCacheOf, ScoringMode,
    ref_backend::RefBackend,
    tier2::{Tier2Config, Tier2Reranker},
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

// ---------------------------------------------------------------------------------------------
// Tier-2 judge: a synthetic bundle and the round trip
// ---------------------------------------------------------------------------------------------

/// Tensor dtype of a synthetic judge bundle (the shipped judge bundles are `F16`; the dense
/// `F32` one gives the tightest comparison between backends).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JudgeDtype {
    /// `F32` weights.
    F32,
    /// `F16` weights, as `export_safetensors` of the judge trainers writes them.
    F16,
}

/// The (dtype, tolerance) cases [`judge_roundtrip!`](crate::judge_roundtrip) runs. The `F32` bound
/// is two orders above the MLX Metal error of the tiny fixtures (9.5e-6); the `F16` bound covers
/// f16 activations in the MLX backbone against the dense-f32 reference.
pub const JUDGE_CASES: [(JudgeDtype, f32); 2] = [(JudgeDtype::F32, 1e-3), (JudgeDtype::F16, 3e-2)];

/// A synthetic judge bundle on disk, as written by [`write_synthetic_judge_bundle`].
#[derive(Debug, Clone)]
pub struct SyntheticJudge {
    /// The `config.json` next to the weights.
    pub config: ModelConfig,
    /// The compact vocabulary (`vocab.json`, one token per embedding row).
    pub vocab: Vec<String>,
    /// `judge_fp16.safetensors`, the file name every judge trainer exports.
    pub weights: PathBuf,
}

/// Seeded splitmix64 stream (no `rand` dependency; the bundle must be reproducible byte for byte).
struct SplitMix(u64);

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
impl SplitMix {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform in the open interval (0, 1).
    fn uniform(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64 + 0.5) / (1_u64 << 53) as f64
    }

    /// Standard normal (Box-Muller).
    fn normal(&mut self) -> f32 {
        let (u, v) = (self.uniform(), self.uniform());
        ((-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()) as f32
    }

    fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.normal()).collect()
    }
}

/// `f32` to IEEE half bits, round to nearest even (overflow saturates to infinity).
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss
)]
fn f32_to_f16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xff) as i32;
    let man = bits & 0x007f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man == 0 { 0 } else { 0x0200 };
    }
    let e = exp - 127 + 15;
    if e >= 0x1f {
        return sign | 0x7c00;
    }
    let round = |value: u32, rem: u32, halfway: u32| {
        if rem > halfway || (rem == halfway && value & 1 == 1) {
            value + 1
        } else {
            value
        }
    };
    if e <= 0 {
        // subnormal half (or zero): shift the significand with its implicit bit
        if e < -10 {
            return sign;
        }
        let m = man | 0x0080_0000;
        let shift = (14 - e) as u32;
        let rem = m & ((1 << shift) - 1);
        return sign | round(m >> shift, rem, 1 << (shift - 1)) as u16;
    }
    let half = ((e as u32) << 10) | (man >> 13);
    sign | round(half, man & 0x1fff, 0x1000) as u16
}

fn tensor_bytes(values: &[f32], dtype: JudgeDtype) -> Vec<u8> {
    match dtype {
        JudgeDtype::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        JudgeDtype::F16 => values
            .iter()
            .flat_map(|&v| f32_to_f16_bits(v).to_le_bytes())
            .collect(),
    }
}

/// Writes a tiny random Tier-2 judge bundle into `dir` (`config.json`, `vocab.json`,
/// `judge_fp16.safetensors`) and returns what it wrote.
///
/// The tensors are exactly the ones `export_safetensors` of the judge trainers
/// (`tools/train_bidir_judge_v3.py`, `tools/train_v28_keyboard_snlm_bpe_ghost.py`) writes: the
/// backbone (`model.embed_tokens.weight`, `model.norm.weight` and per layer the two norms, the four
/// attention projections with `q_norm` / `k_norm`, and the three MLP projections; no `lm_head`) and
/// the score head `score_head.0.{weight,bias}` (`[d/2, d]`, `[d/2]`) and `score_head.2.{weight,
/// bias}` (`[1, d/2]`, `[1]`). Two layers, hidden size 32, GQA 4:2, head size 8, a 51-token compact
/// vocabulary; weights are seeded normals scaled so that attention is far from uniform (a causal
/// forward and a bidirectional one give clearly different marker scores).
///
/// # Errors
///
/// Returns [`NeuralError`] if a file cannot be written.
#[allow(clippy::too_many_lines)]
pub fn write_synthetic_judge_bundle(
    dir: &Path,
    seed: u64,
    dtype: JudgeDtype,
) -> Result<SyntheticJudge, NeuralError> {
    const D: usize = 32;
    const FF: usize = 64;
    const LAYERS: usize = 2;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 8;

    let mut vocab: Vec<String> = ["<bos>", "<unk>", "|", "1", "2", "3", "4", "5", ":"]
        .iter()
        .map(|t| (*t).to_owned())
        .collect();
    vocab.extend(('a'..='z').map(String::from));
    vocab.extend("今天气甜你好我们的是在有了不人这".chars().map(String::from));
    let config = ModelConfig {
        hidden_size: D,
        intermediate_size: FF,
        num_hidden_layers: LAYERS,
        num_attention_heads: NH,
        num_key_value_heads: NKV,
        head_dim: Some(HD),
        vocab_size: vocab.len(),
        rms_norm_eps: 1e-6,
        rope_theta: 10_000.0,
        quantization: None,
        conditioning: None,
        snlm_log_z: None,
    };

    let mut rng = SplitMix(seed);
    let mut tensors: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut add = |name: String, shape: &[usize], data: Vec<f32>| {
        tensors.push((name, shape.to_vec(), data));
    };
    add(
        "model.embed_tokens.weight".into(),
        &[vocab.len(), D],
        rng.vec(vocab.len() * D, 0.5, 0.0),
    );
    add("model.norm.weight".into(), &[D], rng.vec(D, 0.1, 1.0));
    for i in 0..LAYERS {
        let p = format!("model.layers.{i}");
        add(
            format!("{p}.input_layernorm.weight"),
            &[D],
            rng.vec(D, 0.1, 1.0),
        );
        add(
            format!("{p}.post_attention_layernorm.weight"),
            &[D],
            rng.vec(D, 0.1, 1.0),
        );
        for (proj, rows, cols) in [
            ("q_proj", NH * HD, D),
            ("k_proj", NKV * HD, D),
            ("v_proj", NKV * HD, D),
            ("o_proj", D, NH * HD),
        ] {
            add(
                format!("{p}.self_attn.{proj}.weight"),
                &[rows, cols],
                rng.vec(rows * cols, 0.25, 0.0),
            );
        }
        for norm in ["q_norm", "k_norm"] {
            add(
                format!("{p}.self_attn.{norm}.weight"),
                &[HD],
                rng.vec(HD, 0.1, 1.0),
            );
        }
        for (proj, rows, cols) in [
            ("gate_proj", FF, D),
            ("up_proj", FF, D),
            ("down_proj", D, FF),
        ] {
            add(
                format!("{p}.mlp.{proj}.weight"),
                &[rows, cols],
                rng.vec(rows * cols, 0.25, 0.0),
            );
        }
    }
    add(
        "score_head.0.weight".into(),
        &[D / 2, D],
        rng.vec(D / 2 * D, 0.3, 0.0),
    );
    add(
        "score_head.0.bias".into(),
        &[D / 2],
        rng.vec(D / 2, 0.1, 0.0),
    );
    add(
        "score_head.2.weight".into(),
        &[1, D / 2],
        rng.vec(D / 2, 0.5, 0.0),
    );
    add("score_head.2.bias".into(), &[1], rng.vec(1, 0.1, 0.0));

    let st_dtype = match dtype {
        JudgeDtype::F32 => Dtype::F32,
        JudgeDtype::F16 => Dtype::F16,
    };
    let bytes: Vec<Vec<u8>> = tensors
        .iter()
        .map(|(_, _, data)| tensor_bytes(data, dtype))
        .collect();
    let views: Vec<(&str, TensorView<'_>)> = tensors
        .iter()
        .zip(&bytes)
        .map(|((name, shape, _), raw)| {
            TensorView::new(st_dtype, shape.clone(), raw)
                .map(|view| (name.as_str(), view))
                .map_err(|e| NeuralError::Safetensors(e.to_string()))
        })
        .collect::<Result<_, _>>()?;
    let serialized =
        safetensors::serialize(views, None).map_err(|e| NeuralError::Safetensors(e.to_string()))?;

    std::fs::create_dir_all(dir)?;
    std::fs::write(dir.join("config.json"), serde_json::to_vec_pretty(&config)?)?;
    std::fs::write(dir.join("vocab.json"), serde_json::to_vec_pretty(&vocab)?)?;
    let weights = dir.join("judge_fp16.safetensors");
    std::fs::write(&weights, serialized)?;
    Ok(SyntheticJudge {
        config,
        vocab,
        weights,
    })
}

/// Outcome of [`run_judge_roundtrip`].
#[derive(Debug, Clone, Copy)]
pub struct JudgeReport {
    /// Number of `(ids, markers)` cases scored.
    pub cases: usize,
    /// Largest `|score - reference score|` over every case.
    pub worst_vs_reference: f32,
    /// How far the reference's score at marker 0 moves when only the LAST token changes (zero for
    /// a causal forward): proves the bundle makes the check discriminate bidirectional attention.
    pub bidirectional_effect: f32,
    /// Largest `|score - reference score|` after the Tier-2 rerank through `Tier2Reranker`.
    pub tier2_worst_vs_reference: f32,
}

/// Scores a fixed set of marker cases on `judge`, twice, requiring finite, reproducible output.
fn score_cases<J: ListwiseJudge>(
    judge: &J,
    cases: &[(Vec<u32>, Vec<usize>)],
    who: &str,
) -> Result<Vec<Vec<f32>>, String> {
    let mut out = Vec::new();
    for (i, (ids, markers)) in cases.iter().enumerate() {
        let a = judge
            .score_markers(ids, markers)
            .map_err(|e| format!("{who} case {i}: {e}"))?;
        if a.len() != markers.len() || a.iter().any(|v| !v.is_finite()) {
            return Err(format!(
                "{who} case {i}: {} scores for {} markers: {a:?}",
                a.len(),
                markers.len()
            ));
        }
        let b = judge
            .score_markers(ids, markers)
            .map_err(|e| format!("{who} case {i} (repeat): {e}"))?;
        if a.iter().zip(&b).any(|(x, y)| x.to_bits() != y.to_bits()) {
            return Err(format!(
                "{who} case {i} is not deterministic: {a:?} vs {b:?}"
            ));
        }
        out.push(a);
    }
    Ok(out)
}

fn worst_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0.0, f32::max)
}

/// Writes a synthetic judge bundle of `dtype` into `dir`, loads it on backend `B` and on the
/// dense-f32 reference ([`crate::ref_backend::RefJudge`]), and checks that
///
/// 1. `B::Judge::try_load` recognizes it (header-only probe) and rejects a plain causal bundle,
/// 2. `score_markers` returns one finite, reproducible score per marker,
/// 3. every score is within `tol` of the reference,
/// 4. the reference itself is bidirectional (the last token moves the first marker's score) and
///    marker-dependent, so the bundle really exercises the judge head and the unmasked pass,
/// 5. `Tier2Reranker::<B>::load_dir` auto-detects the judge, reranks three candidates with
///    zero-centered deltas, and lands within `tol` of the reference's rerank.
///
/// # Errors
///
/// Returns a description of the first violated check.
#[allow(clippy::too_many_lines)]
pub fn run_judge_roundtrip<B: NeuralBackend>(
    dir: &Path,
    dtype: JudgeDtype,
    tol: f32,
) -> Result<JudgeReport, String> {
    let bundle = write_synthetic_judge_bundle(dir, 20_261_203, dtype)
        .map_err(|e| format!("write bundle: {e}"))?;
    let cfg = &bundle.config;

    // 1. detection: judge bundle yes, causal bundle no
    let judge = <B::Judge as ListwiseJudge>::try_load(dir, cfg)
        .map_err(|e| format!("try_load: {e}"))?
        .ok_or("try_load did not recognize the synthetic judge bundle")?;
    let reference = <<RefBackend as NeuralBackend>::Judge as ListwiseJudge>::try_load(dir, cfg)
        .map_err(|e| format!("reference try_load: {e}"))?
        .ok_or("the reference judge did not recognize the synthetic judge bundle")?;
    let causal = dir.join("causal");
    crate::TinyModelBuilder::write_demo_bundle(&causal, &[("端侧", "量化")])
        .map_err(|e| format!("write causal bundle: {e}"))?;
    let causal_cfg: ModelConfig = serde_json::from_slice(
        &std::fs::read(causal.join("config.json")).map_err(|e| e.to_string())?,
    )
    .map_err(|e| e.to_string())?;
    if <B::Judge as ListwiseJudge>::try_load(&causal, &causal_cfg)
        .map_err(|e| format!("try_load on a causal bundle: {e}"))?
        .is_some()
    {
        return Err("a plain causal bundle was taken for a judge".into());
    }

    // 2. + 3. marker scores
    let v = u32::try_from(bundle.vocab.len()).map_err(|e| e.to_string())?;
    let seq = |n: u32, salt: u32| -> Vec<u32> { (0..n).map(|i| (i * 7 + salt) % v).collect() };
    let mut flipped = seq(12, 3);
    if let Some(last) = flipped.last_mut() {
        *last = (*last + 11) % v;
    }
    let cases = vec![
        (seq(12, 3), vec![2, 5, 9]),
        (flipped, vec![2, 5, 9]),
        (seq(4, 17), vec![3]),
        (seq(20, 5), vec![1, 8, 15, 19]),
        (seq(1, 9), vec![0]),
    ];
    let got = score_cases(&judge, &cases, "judge")?;
    let want = score_cases(&reference, &cases, "reference judge")?;
    let mut worst = 0.0_f32;
    for (i, (g, w)) in got.iter().zip(&want).enumerate() {
        let d = worst_diff(g, w);
        if d > tol {
            return Err(format!(
                "case {i}: max |judge - reference| {d:e} exceeds {tol:e}; judge {g:?} reference \
                 {w:?}"
            ));
        }
        worst = worst.max(d);
    }

    // 4. the check discriminates
    let bidirectional_effect = (want[0][0] - want[1][0]).abs();
    if bidirectional_effect < 10.0 * tol {
        return Err(format!(
            "the last token moves the reference's first marker by only {bidirectional_effect:e}: \
             the synthetic bundle does not exercise the bidirectional pass"
        ));
    }
    let spread = want[0].iter().copied().fold(f32::MIN, f32::max)
        - want[0].iter().copied().fold(f32::MAX, f32::min);
    if spread < 10.0 * tol {
        return Err(format!(
            "the three markers of case 0 score alike ({spread:e})"
        ));
    }

    // 5. through Tier-2: detection, tokenization, delta centering
    let cand = |text: &str, score: f32| NeuralBeamCandidate {
        text: text.to_owned(),
        score,
        lm_log_prob: score,
        channel_cost: 0.0,
        is_exact: true,
        consumed_bytes: text.len(),
    };
    let base = [cand("天气", -3.0), cand("甜气", -3.4), cand("你好", -3.9)];
    let tier2 = |cfg: Tier2Config| -> Result<Vec<NeuralBeamCandidate>, String> {
        let mut t = Tier2Reranker::<B>::load_dir(dir, cfg).map_err(|e| format!("load_dir: {e}"))?;
        if !t.is_bidir_judge() {
            return Err("Tier2Reranker did not auto-detect the judge bundle".into());
        }
        let mut c = base.to_vec();
        if !t.rerank_candidates(
            "今天",
            "tianqi",
            ShuangpinScheme::Full,
            ScoringMode::ClosedSentence,
            &mut c,
        ) {
            return Err("the margin gate did not escalate to the judge".into());
        }
        if t.stats() != (1, 1) {
            return Err(format!("stats {:?}, expected (1, 1)", t.stats()));
        }
        Ok(c)
    };
    let tier2_ref = |cfg: Tier2Config| -> Result<Vec<NeuralBeamCandidate>, String> {
        let mut t = Tier2Reranker::<RefBackend>::load_dir(dir, cfg)
            .map_err(|e| format!("load_dir: {e}"))?;
        let mut c = base.to_vec();
        t.rerank_candidates(
            "今天",
            "tianqi",
            ShuangpinScheme::Full,
            ScoringMode::ClosedSentence,
            &mut c,
        );
        Ok(c)
    };
    let cfg2 = Tier2Config::default();
    let got2 = tier2(cfg2).map_err(|e| format!("tier-2: {e}"))?;
    let want2 = tier2_ref(cfg2).map_err(|e| format!("tier-2 reference: {e}"))?;
    let shift: f32 = got2
        .iter()
        .map(|c| {
            c.score
                - base
                    .iter()
                    .find(|b| b.text == c.text)
                    .map_or(0.0, |b| b.score)
        })
        .sum();
    if shift.abs() > 1e-4 {
        return Err(format!(
            "the judge deltas are not zero-centered (sum {shift:e})"
        ));
    }
    let mut tier2_worst = 0.0_f32;
    for c in &got2 {
        let w = want2
            .iter()
            .find(|w| w.text == c.text)
            .ok_or_else(|| format!("tier-2 lost candidate `{}`", c.text))?;
        tier2_worst = tier2_worst.max((c.score - w.score).abs());
    }
    if tier2_worst > tol {
        return Err(format!(
            "tier-2 scores differ from the reference by {tier2_worst:e} (> {tol:e}): {:?} vs {:?}",
            got2.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>(),
            want2.iter().map(|c| (&c.text, c.score)).collect::<Vec<_>>()
        ));
    }

    Ok(JudgeReport {
        cases: cases.len(),
        worst_vs_reference: worst,
        bidirectional_effect,
        tier2_worst_vs_reference: tier2_worst,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    crate::conformance!(reference_backend_matches_python_mlx_oracle: crate::ref_backend::RefBackend);
    #[cfg(chime_mlx)]
    crate::conformance!(mlx_backend_matches_python_mlx_oracle: chime_mlx::MlxBackend);

    crate::judge_roundtrip!(reference_judge_roundtrips_a_synthetic_bundle: crate::ref_backend::RefBackend);
    #[cfg(chime_mlx)]
    crate::judge_roundtrip!(mlx_judge_matches_the_reference_on_a_synthetic_bundle: chime_mlx::MlxBackend);

    #[test]
    fn f16_conversion_is_round_to_nearest_even() {
        for (x, bits) in [
            (0.0_f32, 0x0000_u16),
            (-0.0, 0x8000),
            (1.0, 0x3c00),
            (-2.0, 0xc000),
            (0.5, 0x3800),
            (65_504.0, 0x7bff),
            (65_520.0, 0x7c00), // rounds up to infinity
            (1e6, 0x7c00),
            (6.103_515_6e-5, 0x0400),     // smallest normal
            (5.960_464_5e-8, 0x0001),     // smallest subnormal
            (1.0 + 1.0 / 2048.0, 0x3c00), // tie rounds to even (down)
            (1.0 + 3.0 / 2048.0, 0x3c02), // tie rounds to even (up)
            (0.1, 0x2e66),
        ] {
            assert_eq!(f32_to_f16_bits(x), bits, "{x}");
        }
        assert_eq!(f32_to_f16_bits(f32::INFINITY), 0x7c00);
        assert_eq!(f32_to_f16_bits(f32::NEG_INFINITY), 0xfc00);
        assert_eq!(f32_to_f16_bits(f32::NAN) & 0x7c00, 0x7c00);
        assert_ne!(f32_to_f16_bits(f32::NAN) & 0x03ff, 0);
    }

    #[test]
    fn the_synthetic_bundle_has_the_tensors_of_a_real_judge_and_is_reproducible() {
        let dir = tempfile::tempdir().unwrap();
        let b = write_synthetic_judge_bundle(dir.path(), 7, JudgeDtype::F16).unwrap();
        let mut want: Vec<String> = ["model.embed_tokens.weight", "model.norm.weight"]
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        for i in 0..b.config.num_hidden_layers {
            for suffix in [
                "input_layernorm.weight",
                "post_attention_layernorm.weight",
                "self_attn.q_proj.weight",
                "self_attn.k_proj.weight",
                "self_attn.v_proj.weight",
                "self_attn.o_proj.weight",
                "self_attn.q_norm.weight",
                "self_attn.k_norm.weight",
                "mlp.gate_proj.weight",
                "mlp.up_proj.weight",
                "mlp.down_proj.weight",
            ] {
                want.push(format!("model.layers.{i}.{suffix}"));
            }
        }
        for t in [
            "score_head.0.weight",
            "score_head.0.bias",
            "score_head.2.weight",
            "score_head.2.bias",
        ] {
            want.push(t.to_owned());
        }
        want.sort();
        let mut got = chime_nn::st_header::tensor_names(&b.weights).unwrap();
        got.sort();
        assert_eq!(got, want);

        // dtype and shapes straight from the safetensors header
        let bytes = std::fs::read(&b.weights).unwrap();
        let st = safetensors::SafeTensors::deserialize(&bytes).unwrap();
        let head = st.tensor("score_head.2.weight").unwrap();
        assert_eq!((head.dtype(), head.shape()), (Dtype::F16, &[1, 16][..]));
        let embed = st.tensor("model.embed_tokens.weight").unwrap();
        assert_eq!(embed.shape(), &[b.vocab.len(), 32][..]);
        assert_eq!(b.config.vocab_size, b.vocab.len());

        // the same seed writes the same bytes, another seed other weights
        let dir2 = tempfile::tempdir().unwrap();
        write_synthetic_judge_bundle(dir2.path(), 7, JudgeDtype::F16).unwrap();
        assert_eq!(
            std::fs::read(dir2.path().join("judge_fp16.safetensors")).unwrap(),
            bytes
        );
        write_synthetic_judge_bundle(dir2.path(), 8, JudgeDtype::F16).unwrap();
        assert_ne!(
            std::fs::read(dir2.path().join("judge_fp16.safetensors")).unwrap(),
            bytes
        );
        // the F32 bundle reads back through the host reader, the F16 one to within half precision
        let f32_dir = tempfile::tempdir().unwrap();
        let b32 = write_synthetic_judge_bundle(f32_dir.path(), 7, JudgeDtype::F32).unwrap();
        let (w32, w16) = (
            read_all_f32(&b32.weights).unwrap(),
            read_all_f32(&b.weights).unwrap(),
        );
        for (name, (shape, data)) in &w32 {
            let (shape16, data16) = &w16[name];
            assert_eq!(shape, shape16);
            for (a, h) in data.iter().zip(data16) {
                assert!((a - h).abs() <= a.abs() * 1e-3 + 1e-6, "{name}: {a} vs {h}");
            }
        }
    }

    #[test]
    fn a_missing_or_mismatched_judge_bundle_is_handled_by_the_reference() {
        let dir = tempfile::tempdir().unwrap();
        let b = write_synthetic_judge_bundle(dir.path(), 1, JudgeDtype::F32).unwrap();
        let none = tempfile::tempdir().unwrap();
        assert!(
            <crate::ref_backend::RefJudge as ListwiseJudge>::try_load(none.path(), &b.config)
                .unwrap()
                .is_none()
        );
        // a wrong hidden size is an error, not a silent garbage forward
        let mut bad = b.config.clone();
        bad.hidden_size = 48;
        assert!(
            <crate::ref_backend::RefJudge as ListwiseJudge>::try_load(dir.path(), &bad).is_err()
        );
    }

    #[test]
    fn the_reference_judge_is_bidirectional_and_marker_dependent() {
        let dir = tempfile::tempdir().unwrap();
        let b = write_synthetic_judge_bundle(dir.path(), 20_261_203, JudgeDtype::F32).unwrap();
        let j = <crate::ref_backend::RefJudge as ListwiseJudge>::try_load(dir.path(), &b.config)
            .unwrap()
            .unwrap();
        let a = j
            .score_markers(&[3, 9, 14, 20, 25, 31], &[0, 2, 5])
            .unwrap();
        let c = j
            .score_markers(&[3, 9, 14, 20, 25, 32], &[0, 2, 5])
            .unwrap();
        assert!(
            (a[0] - c[0]).abs() > 1e-3,
            "marker 0 must see the changed last token: {a:?} {c:?}"
        );
        assert!(
            (a[0] - a[1]).abs() > 1e-6 && (a[1] - a[2]).abs() > 1e-6,
            "{a:?}"
        );
        // an out-of-range marker and an empty sequence are errors
        assert!(j.score_markers(&[3, 9], &[2]).is_err());
        assert!(j.score_markers(&[], &[0]).is_err());
    }
}
