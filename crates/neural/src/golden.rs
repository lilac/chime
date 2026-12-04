//! Real-model golden runner: drives the shared fixtures of the independent Python MLX oracle
//! (`/Users/USER/chime-port/oracle/neural`, goldens in `golden/neural/`) through the **public
//! seam only** ([`CausalLm`] / [`PrefixCache`]) of any [`NeuralBackend`].
//!
//! Only groups whose inputs *and* outputs are host values can be exercised here; everything that
//! needs device tensors (layer residuals, injected parent KV, op-level goldens) belongs to the
//! backend crate's own tests. Parents of the beam-step scenarios are therefore **rebuilt from
//! their token histories** (the oracle itself documents this route for its `LoRA` scenario), which
//! adds the prefill-versus-incremental noise measured by the oracle (`incremental` group, up to
//! 0.07 nats) on top of the step kernel error.
//!
//! Pass rule (oracle README): `max|C-G| <= candle_tol.max_abs` **and** `rms(C-G) <=
//! candle_tol.rms`, per tensor, from `golden/neural/tolerances.json`; candidate scalars use the
//! file's `abs <= max(0.06, 3 * per_token * n_tokens)` rule.

use std::{
    collections::HashMap,
    fmt::Write as _,
    path::{Path, PathBuf},
};

use chime_nn::st_header::read_all_f32;
use serde_json::Value;

use crate::{
    CausalLm, LoraMountSpec, LoraRouting, ModelConfig, NeuralBackend, PrefixCache, PrefixCacheOf,
    conformance::abs_diff,
};

type Tensors = HashMap<String, (Vec<usize>, Vec<f32>)>;

/// Locations of the shared real-model fixtures.
#[derive(Debug, Clone)]
pub struct RealGoldenPaths {
    /// `golden/neural` (`manifest.json`, `tolerances.json`, `<group>.json|safetensors`).
    pub golden_dir: PathBuf,
    /// The production Tier-1 pack (`models/base/neural`: `config.json`, `model.safetensors`).
    pub model_dir: PathBuf,
    /// `classics-poetry.imepack/lora.safetensors` (mounted first, routing `classical`).
    pub classics_lora: PathBuf,
    /// `tech-developer.imepack/lora.safetensors` (mounted second, routing `developer`).
    pub tech_lora: PathBuf,
}

/// One compared tensor or scalar vector.
#[derive(Debug, Clone)]
pub struct Check {
    /// Golden group (`beam_steps`, `lora`, ...).
    pub group: &'static str,
    /// Case name inside the group.
    pub case: String,
    /// Worst absolute difference.
    pub max_abs: f32,
    /// Root-mean-square difference.
    pub rms: f32,
    /// Allowed worst absolute difference.
    pub tol_max_abs: f32,
    /// Allowed rms difference.
    pub tol_rms: f32,
}

impl Check {
    /// Worst observed-to-allowed ratio over both rules (`<= 1` passes).
    #[must_use]
    pub fn ratio(&self) -> f32 {
        let a = self.max_abs / self.tol_max_abs.max(f32::MIN_POSITIVE);
        let r = self.rms / self.tol_rms.max(f32::MIN_POSITIVE);
        a.max(r)
    }

    /// Whether both rules hold.
    #[must_use]
    pub fn passed(&self) -> bool {
        self.max_abs <= self.tol_max_abs && self.rms <= self.tol_rms
    }
}

/// Outcome of [`run_real_goldens`].
#[derive(Debug, Default)]
pub struct RealGoldenReport {
    /// Every comparison that was made.
    pub checks: Vec<Check>,
    /// Argmax / top-k rule violations and other non-numeric failures.
    pub violations: Vec<String>,
}

impl RealGoldenReport {
    /// `true` when every check passed and no rule was violated.
    #[must_use]
    pub fn all_passed(&self) -> bool {
        self.violations.is_empty() && self.checks.iter().all(Check::passed)
    }

    /// Human-readable summary: per-group counts and the worst ratio, then every failure.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut groups: Vec<&'static str> = Vec::new();
        for c in &self.checks {
            if !groups.contains(&c.group) {
                groups.push(c.group);
            }
        }
        let mut out = String::new();
        for g in groups {
            let of: Vec<&Check> = self.checks.iter().filter(|c| c.group == g).collect();
            let worst = of
                .iter()
                .max_by(|a, b| a.ratio().total_cmp(&b.ratio()))
                .map_or(0.0, |c| c.ratio());
            let failed = of.iter().filter(|c| !c.passed()).count();
            let _ = writeln!(
                out,
                "{g:<18} checks {:>3}  failed {failed:>2}  worst observed/allowed {worst:.3}",
                of.len()
            );
        }
        for c in self.checks.iter().filter(|c| !c.passed()) {
            let _ = writeln!(
                out,
                "  FAIL {}/{}: max_abs {:.4e} (allowed {:.4e}) rms {:.4e} (allowed {:.4e})",
                c.group, c.case, c.max_abs, c.tol_max_abs, c.rms, c.tol_rms
            );
        }
        for v in &self.violations {
            let _ = writeln!(out, "  VIOLATION {v}");
        }
        out
    }
}

// ---------------------------------------------------------------------------------------------
// fixture access
// ---------------------------------------------------------------------------------------------

fn bad(what: &str) -> String {
    format!("golden fixture: missing or malformed `{what}`")
}

fn read_json(path: &Path) -> Result<Value, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

fn arr<'a>(v: &'a Value, key: &str) -> Result<&'a Vec<Value>, String> {
    v.get(key).and_then(Value::as_array).ok_or_else(|| bad(key))
}

fn text<'a>(v: &'a Value, key: &str) -> Result<&'a str, String> {
    v.get(key).and_then(Value::as_str).ok_or_else(|| bad(key))
}

fn count(v: &Value, key: &str) -> Result<usize, String> {
    v.get(key)
        .and_then(Value::as_u64)
        .and_then(|n| usize::try_from(n).ok())
        .ok_or_else(|| bad(key))
}

fn ids_of(v: &Value) -> Result<Vec<u32>, String> {
    v.as_array()
        .ok_or_else(|| bad("id list"))?
        .iter()
        .map(|x| {
            x.as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or_else(|| bad("token id"))
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation)]
fn floats_of(v: &Value) -> Result<Vec<f32>, String> {
    v.as_array()
        .ok_or_else(|| bad("float list"))?
        .iter()
        .map(|x| x.as_f64().map(|f| f as f32).ok_or_else(|| bad("float")))
        .collect()
}

fn tensor<'a>(t: &'a Tensors, name: &str) -> Result<&'a [f32], String> {
    t.get(name)
        .map(|x| x.1.as_slice())
        .ok_or_else(|| format!("golden fixture: tensor `{name}` not found"))
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn tensor_ids(t: &Tensors, name: &str) -> Result<Vec<u32>, String> {
    Ok(tensor(t, name)?.iter().map(|&x| x as u32).collect())
}

/// `golden/neural/tolerances.json`, reduced to what the runner needs.
struct Tolerances {
    tensors: HashMap<String, (f32, f32)>,
    per_token: HashMap<String, f32>,
    tol_lp: f32,
}

impl Tolerances {
    #[allow(clippy::cast_possible_truncation)]
    fn load(dir: &Path) -> Result<Self, String> {
        // The shipped-build goldens (`golden/neural/alt_mlx_0.32.2`) are judged with the tolerances
        // of the golden root, which sits one level above them.
        let own = dir.join("tolerances.json");
        let path = if own.is_file() {
            own
        } else {
            dir.join("..").join("tolerances.json")
        };
        let v = read_json(&path)?;
        let mut tensors = HashMap::new();
        for (k, e) in v
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| bad("tensors"))?
        {
            let Some(ct) = e.get("candle_tol") else {
                continue;
            };
            if let (Some(a), Some(r)) = (
                ct.get("max_abs").and_then(Value::as_f64),
                ct.get("rms").and_then(Value::as_f64),
            ) {
                tensors.insert(k.clone(), (a as f32, r as f32));
            }
        }
        let mut per_token = HashMap::new();
        if let Some(sc) = v
            .pointer("/scalars/score_candidates")
            .and_then(Value::as_object)
        {
            for (variant, e) in sc {
                if let Some(p) = e.pointer("/candle_tol/per_token").and_then(Value::as_f64) {
                    per_token.insert(variant.clone(), p as f32);
                }
            }
        }
        let tol_lp = v
            .pointer("/rules/tol_lp")
            .and_then(Value::as_f64)
            .ok_or_else(|| bad("rules.tol_lp"))? as f32;
        Ok(Self {
            tensors,
            per_token,
            tol_lp,
        })
    }

    fn get(&self, key: &str) -> Result<(f32, f32), String> {
        self.tensors
            .get(key)
            .copied()
            .ok_or_else(|| format!("tolerances.json has no candle_tol for `{key}`"))
    }
}

fn compare(
    group: &'static str,
    case: &str,
    got: &[f32],
    want: &[f32],
    tol: (f32, f32),
) -> Result<Check, String> {
    if got.len() != want.len() {
        return Err(format!(
            "{group}/{case}: got {} values, golden has {}",
            got.len(),
            want.len()
        ));
    }
    // A NaN difference is infinite (`abs_diff`), so it fails both the max and the rms rule.
    let mut max_abs = 0.0_f32;
    let mut sq = 0.0_f64;
    for (&a, &b) in got.iter().zip(want) {
        let d = abs_diff(a, b);
        max_abs = max_abs.max(d);
        sq += f64::from(d) * f64::from(d);
    }
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    let rms = (sq / got.len().max(1) as f64).sqrt() as f32;
    Ok(Check {
        group,
        case: case.to_string(),
        max_abs,
        rms,
        tol_max_abs: tol.0,
        tol_rms: tol.1,
    })
}

/// Compares our full next-token log-prob vector to a golden top-32 list (ids + log-probs) and
/// applies the oracle's argmax rule.
#[allow(clippy::too_many_arguments)]
fn check_top32(
    rep: &mut RealGoldenReport,
    tol: &Tolerances,
    group: &'static str,
    case: &str,
    full: &[f32],
    gold_ids: &[u32],
    gold_lp: &[f32],
    tol_key: &str,
) -> Result<(), String> {
    let got: Vec<f32> = gold_ids
        .iter()
        .map(|&i| full.get(i as usize).copied().unwrap_or(f32::NAN))
        .collect();
    rep.checks
        .push(compare(group, case, &got, gold_lp, tol.get(tol_key)?)?);
    // `compare` sees only the golden ids, and `total_cmp` below sorts a NaN whose sign bit is set
    // before every number, where `max_by` never looks: scan the whole vector for a NaN.
    if let Some(id) = full.iter().position(|v| v.is_nan()) {
        rep.violations
            .push(format!("{group}/{case}: NaN log-prob at id {id}"));
    }
    if gold_lp.len() >= 2 {
        let ours = full
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(i, _)| i);
        let margin = gold_lp[0] - gold_lp[1];
        let ours_lp_in_gold = gold_ids
            .iter()
            .position(|&i| i as usize == ours)
            .map(|p| gold_lp[p]);
        let ok = if margin > 2.0 * tol.tol_lp {
            ours == gold_ids[0] as usize
        } else {
            ours_lp_in_gold.is_some_and(|lp| gold_lp[0] - lp <= 2.0 * tol.tol_lp)
        };
        if !ok {
            rep.violations.push(format!(
                "{group}/{case}: argmax rule (ours {ours}, golden {}, margin {margin:.4})",
                gold_ids[0]
            ));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// models
// ---------------------------------------------------------------------------------------------

struct Models<B: NeuralBackend> {
    /// SNLM on, no adapters (`base_snlm`).
    base: B::Lm,
    /// `snlm_log_z` removed (`base_no_snlm`): exact log-softmax gather.
    nosnlm: B::Lm,
    /// Two cartridges mounted in the shipped order (`lora_classics_tech_snlm`).
    lora: B::Lm,
    /// Cartridges plus the synthetic rank-4 adapter (`lora3_*`).
    lora3: B::Lm,
}

fn load_models<B: NeuralBackend>(p: &RealGoldenPaths) -> Result<Models<B>, String> {
    B::configure(&p.model_dir);
    let cfg_bytes = std::fs::read(p.model_dir.join("config.json")).map_err(|e| e.to_string())?;
    let cfg: ModelConfig = serde_json::from_slice(&cfg_bytes).map_err(|e| e.to_string())?;
    let model_file = p.model_dir.join("model.safetensors");
    let synth = p.golden_dir.join("synth_lora_r4.safetensors");
    let load =
        |cfg: &ModelConfig, mounts: &[(&str, &Path, LoraRouting)]| -> Result<B::Lm, String> {
            let mut lm = B::Lm::load_file(cfg, &model_file).map_err(|e| format!("load: {e}"))?;
            for (id, path, routing) in mounts {
                lm.mount_lora(&LoraMountSpec {
                    id: (*id).to_string(),
                    path: path.to_path_buf(),
                    scale: 1.0,
                    routing: *routing,
                })
                .map_err(|e| format!("mount {id}: {e}"))?;
            }
            Ok(lm)
        };
    let cartridges = [
        (
            "classics-poetry",
            p.classics_lora.as_path(),
            LoraRouting::Classical,
        ),
        (
            "tech-developer",
            p.tech_lora.as_path(),
            LoraRouting::Developer,
        ),
    ];
    let mut no_snlm = cfg.clone();
    no_snlm.snlm_log_z = None;
    let mut three = cartridges.to_vec();
    three.push(("synth-r4", synth.as_path(), LoraRouting::Always));
    Ok(Models {
        base: load(&cfg, &[])?,
        nosnlm: load(&no_snlm, &[])?,
        lora: load(&cfg, &cartridges)?,
        lora3: load(&cfg, &three)?,
    })
}

fn prefill<B: NeuralBackend>(
    lm: &B::Lm,
    ids: &[u32],
    scales: &[f32],
) -> Result<PrefixCacheOf<B>, String> {
    let mut c = PrefixCacheOf::<B>::default();
    lm.ensure_prefix_cached_with_scales(ids, scales, &mut c)
        .map_err(|e| format!("prefill: {e}"))?;
    Ok(c)
}

// ---------------------------------------------------------------------------------------------
// groups
// ---------------------------------------------------------------------------------------------

fn beam_steps<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("beam_steps.json"))?;
    let t =
        read_all_f32(&p.golden_dir.join("beam_steps.safetensors")).map_err(|e| e.to_string())?;
    let parents = meta.get("parents").ok_or_else(|| bad("parents"))?;
    for sc in arr(&meta, "scenarios")? {
        let id = text(sc, "id")?;
        let lm = match text(sc, "model_variant")? {
            "base_snlm" => &m.base,
            "base_no_snlm" => &m.nosnlm,
            "lora_classics_tech_snlm" => &m.lora,
            other => return Err(format!("beam_steps/{id}: unknown model_variant {other}")),
        };
        let scales = floats_of(sc.get("lora_scales").ok_or_else(|| bad("lora_scales"))?)?;
        let names: Vec<&str> = arr(sc, "parents")?
            .iter()
            .map(|v| v.as_str().ok_or_else(|| bad("parent name")))
            .collect::<Result<_, _>>()?;
        // One KV handle per distinct parent: repeated names share the SAME handle, which is how
        // the oracle's `same_parent` path is reached.
        let mut kvs: HashMap<&str, <B::Lm as CausalLm>::BeamKv> = HashMap::new();
        for &n in &names {
            if !kvs.contains_key(n) {
                let toks = ids_of(
                    parents
                        .get(n)
                        .and_then(|e| e.get("tokens"))
                        .ok_or_else(|| bad("parent tokens"))?,
                )?;
                kvs.insert(n, prefill::<B>(lm, &toks, &scales)?.to_beam_kv());
            }
        }
        let refs: Vec<&<B::Lm as CausalLm>::BeamKv> = names
            .iter()
            .map(|n| kvs.get(n).ok_or_else(|| bad("parent kv")))
            .collect::<Result<_, _>>()?;
        let step_tokens = ids_of(sc.get("step_tokens").ok_or_else(|| bad("step_tokens"))?)?;
        let allowed = ids_of(sc.get("allowed_ids").ok_or_else(|| bad("allowed_ids"))?)?;
        let need_kv = sc
            .get("need_child_kv")
            .and_then(Value::as_bool)
            .unwrap_or(true);
        let lps = if need_kv {
            lm.step_beams_gather_lps(&refs, &step_tokens, &allowed, &scales)
                .map_err(|e| format!("beam_steps/{id}: {e}"))?
                .0
        } else {
            lm.step_beams_gather_lps_no_kv(&refs, &step_tokens, &allowed, &scales)
                .map_err(|e| format!("beam_steps/{id}: {e}"))?
        };
        let key = format!("{id}.lps");
        rep.checks.push(compare(
            "beam_steps",
            id,
            &lps,
            tensor(&t, &key)?,
            tol.get(&format!("beam_steps/{key}"))?,
        )?);
    }
    Ok(())
}

/// The candidate-scalar rule of `tolerances.json`, `|d| <= max(0.06, 3 * per_token * n_tokens)` per
/// candidate, encoded as a [`Check`] whose observed value is the worst `|d| / allowed` (and whose
/// tolerance is 1) so that [`RealGoldenReport`] stays uniform. A NaN score is an infinite ratio
/// ([`abs_diff`]): it fails the check.
#[allow(clippy::cast_precision_loss)]
fn score_check(
    case: &str,
    per_token: f32,
    cands: &[Vec<u32>],
    got: &[f32],
    want: &[f32],
) -> Result<Check, String> {
    if got.len() != want.len() || cands.len() != want.len() {
        return Err(format!("score_candidates/{case}: length mismatch"));
    }
    let mut worst = 0.0_f32;
    let mut ratio = 0.0_f32;
    for ((&g, &w), c) in got.iter().zip(want).zip(cands) {
        let allowed = (3.0 * per_token * c.len() as f32).max(0.06);
        let d = abs_diff(g, w);
        worst = worst.max(d);
        ratio = ratio.max(d / allowed);
    }
    Ok(Check {
        group: "score_candidates",
        case: format!("{case} (abs {worst:.4})"),
        max_abs: ratio,
        rms: ratio,
        tol_max_abs: 1.0,
        tol_rms: 1.0,
    })
}

#[allow(clippy::too_many_lines)]
fn score_candidates<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("score_candidates.json"))?;
    let check = |rep: &mut RealGoldenReport,
                 case: &str,
                 variant: &str,
                 cands: &[Vec<u32>],
                 got: &[f32],
                 want: &[f32]|
     -> Result<(), String> {
        let per_token = tol.per_token.get(variant).copied().unwrap_or(0.044);
        rep.checks
            .push(score_check(case, per_token, cands, got, want)?);
        Ok(())
    };
    for c in arr(&meta, "cases")? {
        let case = format!("{}/{}", text(c, "case")?, text(c, "variant")?);
        let variant = text(c, "variant")?;
        let lm = if variant == "base" { &m.base } else { &m.lora };
        let scales = floats_of(c.get("lora_scales").ok_or_else(|| bad("lora_scales"))?)?;
        let prefix = ids_of(c.get("prefix_ids").ok_or_else(|| bad("prefix_ids"))?)?;
        let cands: Vec<Vec<u32>> = arr(c, "candidates_ids")?
            .iter()
            .map(ids_of)
            .collect::<Result<_, _>>()?;
        let closure = ids_of(c.get("closure_ids").ok_or_else(|| bad("closure_ids"))?)?;
        #[allow(clippy::cast_possible_truncation)]
        let weight = c
            .get("closure_weight")
            .and_then(Value::as_f64)
            .ok_or_else(|| bad("closure_weight"))? as f32;
        let cache = prefill::<B>(lm, &prefix, &scales)?;
        let joint = lm
            .score_candidates_with_closure(&cache, &cands, &scales, &[], 0.0)
            .map_err(|e| format!("score {case}: {e}"))?;
        let with_closure = lm
            .score_candidates_with_closure(&cache, &cands, &scales, &closure, weight)
            .map_err(|e| format!("score+closure {case}: {e}"))?;
        check(
            rep,
            &format!("{case} joint"),
            variant,
            &cands,
            &joint,
            &floats_of(c.get("joint_lp").ok_or_else(|| bad("joint_lp"))?)?,
        )?;
        check(
            rep,
            &format!("{case} closure"),
            variant,
            &cands,
            &with_closure,
            &floats_of(c.get("closure_lp").ok_or_else(|| bad("closure_lp"))?)?,
        )?;
    }
    let edge = meta.get("edge_cases").ok_or_else(|| bad("edge_cases"))?;
    let prefix = ids_of(edge.get("prefix_ids").ok_or_else(|| bad("prefix_ids"))?)?;
    let cache = prefill::<B>(&m.base, &prefix, &[])?;
    let closure_ids = {
        // The closure ids of the edge cases are the same four punctuation ids as everywhere else.
        let first = arr(&meta, "cases")?.first().ok_or_else(|| bad("cases"))?;
        ids_of(first.get("closure_ids").ok_or_else(|| bad("closure_ids"))?)?
    };
    for name in ["empty_single_long", "ids_clamped"] {
        let e = edge.get(name).ok_or_else(|| bad(name))?;
        let cands: Vec<Vec<u32>> = arr(e, "cands")?
            .iter()
            .map(ids_of)
            .collect::<Result<_, _>>()?;
        let joint = m
            .base
            .score_candidates_with_closure(&cache, &cands, &[], &[], 0.0)
            .map_err(|e| format!("edge {name}: {e}"))?;
        let with_closure = m
            .base
            .score_candidates_with_closure(&cache, &cands, &[], &closure_ids, 1.05)
            .map_err(|e| format!("edge {name}: {e}"))?;
        check(
            rep,
            &format!("edge {name} joint"),
            "base",
            &cands,
            &joint,
            &floats_of(e.get("joint_lp").ok_or_else(|| bad("joint_lp"))?)?,
        )?;
        check(
            rep,
            &format!("edge {name} closure"),
            "base",
            &cands,
            &with_closure,
            &floats_of(e.get("closure_lp").ok_or_else(|| bad("closure_lp"))?)?,
        )?;
    }
    Ok(())
}

fn lora_group<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("lora.json"))?;
    let t = read_all_f32(&p.golden_dir.join("lora.safetensors")).map_err(|e| e.to_string())?;
    let seqs = meta.get("sequences").ok_or_else(|| bad("sequences"))?;
    for cfg in arr(&meta, "configs")? {
        let cid = text(cfg, "id")?;
        let scales = floats_of(cfg.get("lora_scales").ok_or_else(|| bad("lora_scales"))?)?;
        let lm = if cid.starts_with("lora3_") {
            &m.lora3
        } else {
            &m.lora
        };
        for sname in ["A_poem20", "B_tech33"] {
            let toks = ids_of(seqs.get(sname).ok_or_else(|| bad(sname))?)?;
            let cache = prefill::<B>(lm, &toks, &scales)?;
            let full = cache.next_token_log_probs();
            let base = format!("{cid}.{sname}");
            check_top32(
                rep,
                tol,
                "lora",
                &base,
                full,
                &tensor_ids(&t, &format!("{base}.top32_ids"))?,
                tensor(&t, &format!("{base}.top32_lp"))?,
                &format!("lora/{base}.top32_lp"),
            )?;
            if let Some((_, want)) = t.get(&format!("{base}.full_lp")) {
                rep.checks.push(compare(
                    "lora",
                    &format!("{base}.full_lp"),
                    full,
                    want,
                    tol.get(&format!("lora/{base}.full_lp"))?,
                )?);
            }
        }
    }
    Ok(())
}

fn prefix_cache_ops<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("prefix_cache_ops.json"))?;
    let t = read_all_f32(&p.golden_dir.join("prefix_cache_ops.safetensors"))
        .map_err(|e| e.to_string())?;
    // ONE cache object across the whole script (the point of the group).
    let mut cache = PrefixCacheOf::<B>::default();
    for op in arr(&meta, "ops")? {
        let i = count(op, "op")?;
        let toks = ids_of(op.get("target_ids").ok_or_else(|| bad("target_ids"))?)?;
        let scales = floats_of(op.get("lora_scales").ok_or_else(|| bad("lora_scales"))?)?;
        m.lora
            .ensure_prefix_cached_with_scales(&toks, &scales, &mut cache)
            .map_err(|e| format!("prefix_cache_ops/op{i}: {e}"))?;
        check_top32(
            rep,
            tol,
            "prefix_cache_ops",
            &format!("op{i} {}", text(op, "name")?),
            cache.next_token_log_probs(),
            &tensor_ids(&t, &format!("op{i}.top32_ids"))?,
            tensor(&t, &format!("op{i}.top32_lp"))?,
            &format!("prefix_cache_ops/op{i}.top32_lp"),
        )?;
    }
    Ok(())
}

fn forward_seqs<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("forward_seqs.json"))?;
    let t =
        read_all_f32(&p.golden_dir.join("forward_seqs.safetensors")).map_err(|e| e.to_string())?;
    for c in arr(&meta, "cases")? {
        let id = text(c, "id")?;
        let toks = ids_of(c.get("tokens").ok_or_else(|| bad("tokens"))?)?;
        let cache = prefill::<B>(&m.base, &toks, &[])?;
        let full = cache.next_token_log_probs();
        check_top32(
            rep,
            tol,
            "forward_seqs",
            id,
            full,
            &tensor_ids(&t, &format!("{id}.top32_ids"))?,
            tensor(&t, &format!("{id}.top32_lp"))?,
            &format!("forward_seqs/{id}.top32_lp"),
        )?;
        if let Some((_, want)) = t.get(&format!("{id}.full_lp")) {
            rep.checks.push(compare(
                "forward_seqs",
                &format!("{id}.full_lp"),
                full,
                want,
                tol.get(&format!("forward_seqs/{id}.full_lp"))?,
            )?);
        }
    }
    Ok(())
}

#[allow(clippy::many_single_char_names)] // (n, k) and (m, p, t) mirror the oracle's notation
fn incremental<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    tol: &Tolerances,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("incremental.json"))?;
    let t =
        read_all_f32(&p.golden_dir.join("incremental.safetensors")).map_err(|e| e.to_string())?;
    for c in arr(&meta, "cases")? {
        let id = text(c, "id")?;
        let toks = ids_of(c.get("tokens").ok_or_else(|| bad("tokens"))?)?;
        let (n, k) = (count(c, "n_prefill")?, count(c, "k_steps")?);
        // (pc) one cache, n tokens then k one-token extensions
        let mut cache = PrefixCacheOf::<B>::default();
        let mut rows: Vec<f32> = Vec::new();
        for j in 0..=k {
            m.base
                .ensure_prefix_cached(&toks[..n + j], &mut cache)
                .map_err(|e| format!("incremental/{id}: {e}"))?;
            rows.extend_from_slice(cache.next_token_log_probs());
        }
        rep.checks.push(compare(
            "incremental",
            &format!("{id}.pc_lp"),
            &rows,
            tensor(&t, &format!("{id}.pc_lp"))?,
            tol.get(&format!("incremental/{id}.pc_lp"))?,
        )?);
        // (beam) single-beam chain: each child KV is the next parent
        let allowed = tensor_ids(&t, &format!("{id}.allowed_ids"))?;
        let root = prefill::<B>(&m.base, &toks[..n], &[])?;
        let mut parent = root.to_beam_kv();
        let mut got: Vec<f32> = Vec::new();
        for j in 0..k {
            let (lps, mut kids) = m
                .base
                .step_beams_gather_lps(&[&parent], &[toks[n + j]], &allowed, &[])
                .map_err(|e| format!("incremental/{id}: {e}"))?;
            got.extend_from_slice(&lps);
            parent = kids
                .pop()
                .ok_or_else(|| format!("incremental/{id}: no child"))?;
        }
        rep.checks.push(compare(
            "incremental",
            &format!("{id}.beam_snlm"),
            &got,
            tensor(&t, &format!("{id}.beam_snlm"))?,
            tol.get(&format!("incremental/{id}.beam_snlm"))?,
        )?);
    }
    Ok(())
}

fn lora_routing<B: NeuralBackend>(
    p: &RealGoldenPaths,
    m: &Models<B>,
    rep: &mut RealGoldenReport,
) -> Result<(), String> {
    let meta = read_json(&p.golden_dir.join("lora_routing.json"))?;
    for c in arr(&meta, "cases")? {
        let id = text(c, "id")?;
        let cands: Vec<String> = arr(c, "candidate_texts")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("candidate"))
            })
            .collect::<Result<_, _>>()?;
        let got =
            m.lora
                .compute_lora_scales(text(c, "app_bundle_id")?, text(c, "left_context")?, &cands);
        let want = floats_of(c.get("scales").ok_or_else(|| bad("scales"))?)?;
        rep.checks
            .push(compare("lora_routing", id, &got, &want, (1e-6, 1e-6))?);
    }
    for (i, c) in arr(&meta, "always_cases")?.iter().enumerate() {
        let cands: Vec<String> = arr(c, "candidate_texts")?
            .iter()
            .map(|v| {
                v.as_str()
                    .map(str::to_string)
                    .ok_or_else(|| bad("candidate"))
            })
            .collect::<Result<_, _>>()?;
        #[allow(clippy::cast_possible_truncation)]
        let base = c
            .get("base_scale")
            .and_then(Value::as_f64)
            .ok_or_else(|| bad("base_scale"))? as f32;
        let got = LoraRouting::Always.effective_scale(base, "", text(c, "left_context")?, &cands);
        let want = floats_of(&Value::Array(vec![
            c.get("scale").cloned().ok_or_else(|| bad("scale"))?,
        ]))?;
        rep.checks.push(compare(
            "lora_routing",
            &format!("always{i}"),
            &[got],
            &want,
            (1e-6, 1e-6),
        )?);
    }
    Ok(())
}

/// Runs every seam-level group of the shared real-model goldens on backend `B`.
///
/// Loads the production Tier-1 pack four times (plain, without SNLM, with the two shipped
/// cartridges, with an extra synthetic rank-4 adapter).
///
/// # Errors
///
/// Returns a description of the first fixture, load or device failure. Numerical disagreement is
/// *not* an error: it is reported in the returned [`RealGoldenReport`].
pub fn run_real_goldens<B: NeuralBackend>(p: &RealGoldenPaths) -> Result<RealGoldenReport, String> {
    let tol = Tolerances::load(&p.golden_dir)?;
    let models = load_models::<B>(p)?;
    let mut rep = RealGoldenReport::default();
    let done = |name: &str, rep: &RealGoldenReport| {
        eprintln!("golden: {name} done ({} checks so far)", rep.checks.len());
    };
    forward_seqs::<B>(p, &models, &tol, &mut rep)?;
    done("forward_seqs", &rep);
    prefix_cache_ops::<B>(p, &models, &tol, &mut rep)?;
    done("prefix_cache_ops", &rep);
    lora_group::<B>(p, &models, &tol, &mut rep)?;
    done("lora", &rep);
    lora_routing::<B>(p, &models, &mut rep)?;
    done("lora_routing", &rep);
    score_candidates::<B>(p, &models, &tol, &mut rep)?;
    done("score_candidates", &rep);
    incremental::<B>(p, &models, &tol, &mut rep)?;
    done("incremental", &rep);
    beam_steps::<B>(p, &models, &tol, &mut rep)?;
    done("beam_steps", &rep);
    Ok(rep)
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    // `CHIME_REAL_GOLDEN_DIR`, `CHIME_REAL_MODEL_DIR`, `CHIME_REAL_LORA_CLASSICS` and
    // `CHIME_REAL_LORA_TECH` select the fixtures (`test_support::real_golden_paths`); the arms of
    // the other engines are invoked from their own directories (`candle/tests.rs`).
    #[cfg(chime_mlx)]
    crate::real_golden!(mlx_reproduces_the_shared_real_goldens: chime_mlx::MlxBackend);

    // The comparators below decide whether an engine "reproduces the goldens": a NaN output of the
    // engine under test must fail each of them (see `conformance::abs_diff`).

    const TOL: (f32, f32) = (1e-2, 1e-2);

    fn check_of(max_abs: f32, rms: f32) -> Check {
        Check {
            group: "g",
            case: "c".into(),
            max_abs,
            rms,
            tol_max_abs: 1.0,
            tol_rms: 1.0,
        }
    }

    #[test]
    fn a_check_with_a_nan_does_not_pass() {
        assert!(check_of(0.5, 0.5).passed());
        assert!(!check_of(f32::NAN, 0.5).passed());
        assert!(!check_of(0.5, f32::NAN).passed());
        let mut rep = RealGoldenReport::default();
        rep.checks.push(check_of(f32::NAN, f32::NAN));
        assert!(!rep.all_passed());
    }

    #[test]
    fn compare_fails_a_nan_wherever_it_sits() {
        let want = vec![-1.0_f32; 64];
        assert!(compare("g", "same", &want, &want, TOL).unwrap().passed());
        for at in [0, 31, 63] {
            let mut got = want.clone();
            got[at] = f32::NAN;
            let c = compare("g", "nan", &got, &want, TOL).unwrap();
            assert!(!c.passed(), "a NaN at [{at}] passed: {c:?}");
            assert!(c.max_abs.is_infinite() && c.rms.is_infinite(), "{c:?}");
        }
        assert!(compare("g", "len", &want[..63], &want, TOL).is_err());
    }

    #[test]
    fn score_check_applies_the_per_token_rule_and_fails_a_nan() {
        // allowed = max(0.06, 3 * 0.044 * n_tokens): 0.264 for two tokens, 0.132 for one
        let cands = vec![vec![1, 2], vec![3], vec![4, 5, 6]];
        let want = [-3.0_f32, -2.0, -5.0];
        let run = |got: [f32; 3]| score_check("c", 0.044, &cands, &got, &want).unwrap();
        assert!(run(want).passed());
        assert!(run([-3.25, -2.0, -5.0]).passed(), "0.25 < 0.264");
        assert!(!run([-3.30, -2.0, -5.0]).passed(), "0.30 > 0.264");
        assert!(!run([-3.0, -2.15, -5.0]).passed(), "0.15 > 0.132");
        for at in 0..3 {
            let mut got = want;
            got[at] = f32::NAN;
            let c = run(got);
            assert!(!c.passed(), "a NaN score at [{at}] passed: {c:?}");
            assert!(c.max_abs.is_infinite(), "{c:?}");
        }
        assert!(score_check("c", 0.044, &cands, &want[..2], &want[..2]).is_err());
    }

    #[test]
    fn the_argmax_scan_sees_a_nan_outside_the_golden_ids() {
        let tol = Tolerances {
            tensors: HashMap::from([("t".to_string(), TOL)]),
            per_token: HashMap::new(),
            tol_lp: 0.1,
        };
        let (ids, lp) = ([3_u32, 7], [-0.1_f32, -2.5]);
        let mut full = vec![-20.0_f32; 100];
        full[3] = lp[0];
        full[7] = lp[1];
        let run = |full: &[f32]| {
            let mut rep = RealGoldenReport::default();
            check_top32(&mut rep, &tol, "g", "c", full, &ids, &lp, "t").unwrap();
            rep
        };
        assert!(run(&full).all_passed());
        // A NaN that no golden id covers, with either sign bit: `total_cmp` sorts the one whose
        // sign bit is set below every number, so the argmax alone never sees it.
        for bits in [0x7fc0_0000_u32, 0xffc0_0000] {
            full[50] = f32::from_bits(bits);
            assert!(
                !run(&full).all_passed(),
                "a NaN ({bits:#x}) at id 50 passed"
            );
        }
        for bits in [0x7fc0_0000_u32, 0xffc0_0000] {
            full[50] = f32::from_bits(bits);
            let rep = run(&full);
            assert!(
                rep.violations
                    .iter()
                    .any(|v| v.contains("NaN log-prob at id 50")),
                "a NaN ({bits:#x}) at id 50 is not reported as a NaN: {:?}",
                rep.violations
            );
        }
    }
}
