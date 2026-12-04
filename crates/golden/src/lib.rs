//! Golden-fixture loader and tolerance judges shared by every backend's tests (dev-only).
//!
//! Three things live here, all of them thresholds-from-files, never thresholds-in-test-code:
//!
//! * the **tensor judge** ([`Golden`], [`Group`], [`Tolerances`], [`judge`], [`judge_top1`],
//!   [`judge_topk`]): reads what the Python MLX oracle writes and applies the calibrated
//!   `candle_tol` of `tolerances.json`;
//! * the **product-parity judge** ([`parity`], binary `chime-parity`): gate N.3, a candidate
//!   engine's `chime bench --dump-cands` file against the real Rust-MLX engine's;
//! * the **voice / rewrite primitives** ([`tokens`]): token-id equality with the near-tie rule and
//!   the character error rate.
//!
//! # Layout of the fixtures
//!
//! ```text
//! $CHIME_GOLDEN_DIR/                      golden/neural of the port workspace ($CHIME_PORT)
//!   manifest.json  tolerances.json
//!   <group>.json + <group>.safetensors    primary build (MLX 0.32.5, NAX)
//!   alt_mlx_0.32.2/<group>.*              the MLX build Chime's Rust actually links (non-NAX)
//! golden/product/mlx_<suite>_cands.jsonl  the real engine's Top-5 candidates per benchmark query
//! golden/voice/real_engine/<name>.{json,safetensors}   voice and rewrite dumps (see its README)
//! ```
//!
//! Pass rule (`tolerances.json`): an output `C` passes golden `G` when `max|C-G| <=
//! candle_tol.max_abs` **and** `rms(C-G) <= candle_tol.rms`. Log-prob lists additionally follow the
//! argmax / top-k rules of `tolerances.json["rules"]` ([`judge_top1`], [`judge_topk`]).
//!
//! # Running the gates (for WS-N, WS-E, WS-V1/V2, WS-R)
//!
//! `$CHIME_PORT` is the directory of the port workspace (models, goldens, oracles, toolchains, the
//! helper scripts in `bin/`); `source $CHIME_PORT/env.sh` defines it and puts the pinned Rust
//! toolchain first on `PATH`.
//!
//! | variable | value | read by |
//! |---|---|---|
//! | `CHIME_GOLDEN_DIR` | `$CHIME_PORT/golden/neural` | this crate's fixture tests, [`Golden::from_env`] |
//! | `CHIME_GOLDEN_BUILD` | optional, e.g. `alt_mlx_0.32.2` | [`Golden::from_env`] |
//! | `CHIME_SEAM_GOLDEN` | `$CHIME_PORT/golden/tiny/tiny-rand-v1` (holds `exact/` and `snlm/`) | `chime-neural` tiny-fixture conformance |
//! | `CHIME_REAL_GOLDEN_DIR` | `$CHIME_PORT/golden/neural`, or `.../alt_mlx_0.32.2` for the shipped build | `chime-neural` real goldens (145 checks) |
//! | `CHIME_REAL_MODEL_DIR` | `$CHIME_PORT/models/base/neural` | real goldens, `chime-parity` (vocabulary) |
//! | `CHIME_REAL_LORA_CLASSICS` | `$CHIME_PORT/models/pack-classics/classics-poetry.imepack/lora.safetensors` | real goldens |
//! | `CHIME_REAL_LORA_TECH` | `$CHIME_PORT/models/pack-tech/tech-developer.imepack/lora.safetensors` | real goldens |
//! | `CHIME_PRODUCT_GOLDEN_DIR` | `$CHIME_PORT/golden/product` (default: `$CHIME_GOLDEN_DIR/../product`) | `chime-parity` |
//! | `CHIME_REQUIRE_FIXTURES` | `1` | this crate's and `chime-neural`'s tests: a fixture-based test **fails** instead of skipping when its variables are unset |
//!
//! Without the variables every fixture-based test prints `SKIP` and passes, so a green run on a
//! machine without the model packs proves nothing: set `CHIME_REQUIRE_FIXTURES=1` when the result
//! matters. The one-screen board that sets all of this up is `$CHIME_PORT/bin/candle-gates`.
//!
//! ```sh
//! source $CHIME_PORT/env.sh
//! # The board: every `candle::` test of chime-neural, ignored or already enabled, in its own
//! # process (a shared test body abort()s on an engine error, which would end a single
//! # `-- --ignored` run at the first failure), the real goldens on both MLX builds, the synthetic
//! # judge, the seam laws, and product parity
//! $CHIME_PORT/bin/candle-gates [--suite dev_suite:300]
//! # One arm by hand (no MLX needed: the candle engine builds on its own); the owner deletes the
//! # `#[ignore]` of a test in candle/tests.rs when its gate is green
//! CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-neural --no-default-features \
//!     --features candle,conformance --lib -- --ignored --exact candle::tests::<name>
//! # N.1 real goldens, the shipped MLX build instead of the primary one:
//! CHIME_REAL_GOLDEN_DIR=$CHIME_PORT/golden/neural/alt_mlx_0.32.2 ...
//! # N.3 product parity: run the candle engine on a suite, then judge its dump
//! cargo build --release -p chime-cli --no-default-features --features candle
//! $CARGO_TARGET_DIR/release/chime bench benchmarks/dev_suite.tsv --route-a --beam-width 8 \
//!     --backend candle --dict <core.imedict> --neural $CHIME_REAL_MODEL_DIR --dump-cands out.jsonl
//! cargo run -p chime-golden --bin chime-parity -- --suite dev_suite out.jsonl
//! ```
//!
//! ## Which tolerance judges what
//!
//! * Tensors: per tensor `candle_tol`. Log-prob top-k lists: [`judge_top1`] / [`judge_topk`] with
//!   `rules.tol_lp` (0.0985 nats for the Tier-1 LM; 0.1834 for the ASR decoder, from
//!   `golden/voice/tolerances.json`). Candidate scalars: `max(0.06, 3 x per_token x n_tokens)`.
//! * Compare against `alt_mlx_0.32.2` (the shipped, non-NAX build): the real engine reproduces its
//!   Python oracle bit for bit on 568 of 569 tensors, while the primary build (NAX kernels) differs
//!   by f16 noise.
//! * End-to-end ghost punctuation probabilities (`ghost_e2e`) are fed by the backbone's hidden
//!   state, which differs by f16 noise between MLX builds: 6 of 22 contexts move by 1.0e-4 ..
//!   4.5e-4 against the primary goldens. The 1e-4 `smart_punct_prob` tolerance is valid only for
//!   identical hidden inputs (the `smart_punct` group); judge `ghost_e2e` on the class and the
//!   ghost string, and on the probability only against the shipped-build goldens.
//! * Product parity ([`parity`]) never asks for identical scores: running the real engine's own
//!   queries in reverse order moves scores by up to 0.032 nats (prefix-cache chunking).

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use safetensors::{Dtype, SafeTensors};
use serde_json::Value;

pub mod parity;
pub mod tokens;

#[cfg(test)]
mod fixture_tests;

/// Result type of this module; the messages are written to be pasted into test failures.
pub type Result<T> = std::result::Result<T, String>;

/// The groups the oracle writes (`manifest.json["groups"]`).
pub const GROUPS: [&str; 10] = [
    "forward_seqs",
    "mask_modes",
    "snlm_rows",
    "incremental",
    "beam_steps",
    "lora",
    "eagle",
    "smart_punct",
    "prefix_cache_ops",
    "ops_unit",
];

/// Tensor kinds that are test INPUTS (they carry no tolerance).
pub const INPUT_KINDS: [&str; 3] = ["hidden_in", "kv_in", "ids"];

/// Host copy of one golden tensor: every dtype widened to `f32` (integer ids stay exact).
#[derive(Clone, Debug, PartialEq)]
pub struct HostTensor {
    /// Dimensions as stored.
    pub shape: Vec<usize>,
    /// Row-major values.
    pub data: Vec<f32>,
    /// The oracle's `kind` tag (`hidden`, `kv`, `logprob_top`, `ids`, ...).
    pub kind: String,
}

impl HostTensor {
    /// The values as `i32` (meaningful for `ids` tensors).
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn as_i32(&self) -> Vec<i32> {
        self.data.iter().map(|&v| v as i32).collect()
    }
}

/// Calibrated tolerance of one output tensor (`candle_tol`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tol {
    /// Largest allowed `|C - G|`.
    pub max_abs: f64,
    /// Largest allowed `rms(C - G)`.
    pub rms: f64,
}

/// `tolerances.json`: per-tensor [`Tol`] plus the global log-prob tolerance of the argmax rules.
#[derive(Debug)]
pub struct Tolerances {
    tensors: BTreeMap<String, Tol>,
    tol_lp: f64,
}

impl Tolerances {
    /// Parses `<root>/tolerances.json`.
    ///
    /// # Errors
    ///
    /// Returns a message if the file is missing or does not have the expected schema.
    pub fn load(root: &Path) -> Result<Self> {
        let doc = read_json(&root.join("tolerances.json"))?;
        let table = doc
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or("tolerances.json: no `tensors` object")?;
        let mut tensors = BTreeMap::new();
        for (key, entry) in table {
            let c = entry
                .get("candle_tol")
                .ok_or_else(|| format!("tolerances.json: `{key}` has no candle_tol"))?;
            let get = |f: &str| {
                c.get(f)
                    .and_then(Value::as_f64)
                    .ok_or_else(|| format!("tolerances.json: `{key}`.candle_tol.{f} missing"))
            };
            tensors.insert(
                key.clone(),
                Tol {
                    max_abs: get("max_abs")?,
                    rms: get("rms")?,
                },
            );
        }
        let tol_lp = doc
            .pointer("/rules/tol_lp")
            .and_then(Value::as_f64)
            .ok_or("tolerances.json: rules.tol_lp missing")?;
        Ok(Self { tensors, tol_lp })
    }

    /// Tolerance of `<group>/<tensor>`, `None` for inputs.
    #[must_use]
    pub fn get(&self, group: &str, tensor: &str) -> Option<Tol> {
        self.tensors.get(&format!("{group}/{tensor}")).copied()
    }

    /// Number of tensors that carry a tolerance (the oracle documents 511).
    #[must_use]
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// `true` if no tensor carries a tolerance.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Global log-prob tolerance (nats) used by [`judge_top1`] / [`judge_topk`].
    #[must_use]
    pub const fn tol_lp(&self) -> f64 {
        self.tol_lp
    }
}

/// One loaded golden group: its JSON description plus every tensor of its safetensors file.
#[derive(Debug)]
pub struct Group {
    /// Group name (`beam_steps`, `forward_seqs`, ...).
    pub name: String,
    /// The group's `<name>.json` (cases / scenarios / metadata).
    pub meta: Value,
    /// Tensors by name (key pattern is documented per group in the oracle README).
    pub tensors: BTreeMap<String, HostTensor>,
}

impl Group {
    /// Loads `<dir>/<name>.json` + `<dir>/<name>.safetensors` and cross-checks the declared shapes.
    ///
    /// # Errors
    ///
    /// Returns a message if a file is missing/corrupt or a tensor disagrees with its JSON entry.
    pub fn load(dir: &Path, name: &str) -> Result<Self> {
        let meta = read_json(&dir.join(format!("{name}.json")))?;
        let raw = read_safetensors(&dir.join(format!("{name}.safetensors")))?;
        let table = meta
            .get("tensors")
            .and_then(Value::as_object)
            .ok_or_else(|| format!("{name}.json: no `tensors` table"))?;
        let mut tensors = BTreeMap::new();
        for (tname, (shape, data)) in raw {
            let entry = table.get(&tname).ok_or_else(|| {
                format!("{name}: tensor `{tname}` is not described in {name}.json")
            })?;
            let declared: Vec<usize> =
                entry
                    .get("shape")
                    .and_then(Value::as_array)
                    .map_or_else(Vec::new, |a| {
                        a.iter()
                            .filter_map(Value::as_u64)
                            .filter_map(|d| usize::try_from(d).ok())
                            .collect()
                    });
            if declared != shape {
                return Err(format!(
                    "{name}/{tname}: safetensors shape {shape:?} != json shape {declared:?}"
                ));
            }
            let kind = entry
                .get("kind")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned();
            tensors.insert(tname, HostTensor { shape, data, kind });
        }
        if tensors.len() != table.len() {
            return Err(format!(
                "{name}: {} tensors in safetensors but {} in json",
                tensors.len(),
                table.len()
            ));
        }
        Ok(Self {
            name: name.to_owned(),
            meta,
            tensors,
        })
    }

    /// One tensor by name.
    ///
    /// # Errors
    ///
    /// Returns a message if the tensor does not exist.
    pub fn tensor(&self, name: &str) -> Result<&HostTensor> {
        self.tensors
            .get(name)
            .ok_or_else(|| format!("{}: no tensor `{name}`", self.name))
    }

    /// The group's case list (`cases`, `scenarios` or `ops`, whichever the group uses).
    #[must_use]
    pub fn cases(&self) -> &[Value] {
        ["cases", "scenarios", "ops"]
            .iter()
            .find_map(|k| self.meta.get(*k).and_then(Value::as_array))
            .map_or(&[], Vec::as_slice)
    }
}

/// A golden directory (primary build or one of the `alt_mlx_*` builds) plus the shared tolerances.
#[derive(Debug)]
pub struct Golden {
    dir: PathBuf,
    tolerances: Tolerances,
}

impl Golden {
    /// Opens `root` (primary build) or `root/<build>` (e.g. `alt_mlx_0.32.2`); tolerances always
    /// come from `root`.
    ///
    /// # Errors
    ///
    /// Returns a message if `tolerances.json` cannot be read.
    pub fn open(root: &Path, build: Option<&str>) -> Result<Self> {
        let dir = build.map_or_else(|| root.to_path_buf(), |b| root.join(b));
        Ok(Self {
            dir,
            tolerances: Tolerances::load(root)?,
        })
    }

    /// `$CHIME_GOLDEN_DIR` (+ optional `$CHIME_GOLDEN_BUILD`); `None` when unset so tests can print
    /// a SKIP line and pass on machines without fixtures.
    #[must_use]
    pub fn from_env() -> Option<Self> {
        let root = PathBuf::from(std::env::var_os("CHIME_GOLDEN_DIR")?);
        let build = std::env::var("CHIME_GOLDEN_BUILD").ok();
        Self::open(&root, build.as_deref()).ok()
    }

    /// Loads one group.
    ///
    /// # Errors
    ///
    /// See [`Group::load`].
    pub fn group(&self, name: &str) -> Result<Group> {
        Group::load(&self.dir, name)
    }

    /// The calibrated tolerances.
    #[must_use]
    pub const fn tolerances(&self) -> &Tolerances {
        &self.tolerances
    }
}

/// `max|C-G| <= tol.max_abs && rms(C-G) <= tol.rms` (computed in `f64`).
///
/// # Errors
///
/// Returns a description of the worst violation (index, error, tolerance).
pub fn judge(what: &str, got: &[f32], want: &[f32], tol: Tol) -> Result<()> {
    if got.len() != want.len() {
        return Err(format!(
            "{what}: length {} != golden {}",
            got.len(),
            want.len()
        ));
    }
    let (mut max, mut at, mut sq) = (0.0_f64, 0_usize, 0.0_f64);
    for (i, (&c, &g)) in got.iter().zip(want).enumerate() {
        let d = f64::from(c) - f64::from(g);
        if d.is_nan() {
            return Err(format!("{what}: NaN at [{i}] (got {c}, golden {g})"));
        }
        let a = d.abs();
        if a > max {
            (max, at) = (a, i);
        }
        sq += d * d;
    }
    #[allow(clippy::cast_precision_loss)]
    let rms = if got.is_empty() {
        0.0
    } else {
        (sq / got.len() as f64).sqrt()
    };
    if max > tol.max_abs || rms > tol.rms {
        return Err(format!(
            "{what}: max|C-G| = {max:.4e} at [{at}] (tol {:.4e}), rms = {rms:.4e} (tol {:.4e})",
            tol.max_abs, tol.rms
        ));
    }
    Ok(())
}

/// Argmax rule on a golden top-k list (`ids` / `lp` sorted by log-prob, descending): if the golden
/// top-1/top-2 margin exceeds `2 * tol_lp` the candidate's top-1 id must equal the golden top-1,
/// otherwise any id within `2 * tol_lp` of the golden top is acceptable.
///
/// # Errors
///
/// Returns a message if the rule is violated or the golden list is shorter than two entries.
pub fn judge_top1(
    what: &str,
    got_top1: i32,
    golden_ids: &[i32],
    golden_lp: &[f32],
    tol_lp: f64,
) -> Result<()> {
    if golden_ids.len() < 2 || golden_ids.len() != golden_lp.len() {
        return Err(format!("{what}: malformed golden top-k list"));
    }
    let margin = f64::from(golden_lp[0]) - f64::from(golden_lp[1]);
    if margin > 2.0 * tol_lp {
        if got_top1 != golden_ids[0] {
            return Err(format!(
                "{what}: argmax {got_top1} != golden {} although margin {margin:.4} > \
                 2*{tol_lp:.4}",
                golden_ids[0]
            ));
        }
        return Ok(());
    }
    let ok = golden_ids.iter().zip(golden_lp).any(|(&id, &lp)| {
        id == got_top1 && f64::from(golden_lp[0]) - f64::from(lp) <= 2.0 * tol_lp
    });
    if ok {
        Ok(())
    } else {
        Err(format!(
            "{what}: argmax {got_top1} is not within 2*{tol_lp:.4} nats of the golden top \
             (near-tie)"
        ))
    }
}

/// Top-k rule: every golden id whose log-prob exceeds the golden k-th log-prob by more than
/// `2 * tol_lp` must be in the candidate's top-k id set (boundary ids may swap).
///
/// # Errors
///
/// Returns a message naming the first missing id.
pub fn judge_topk(
    what: &str,
    got_ids: &[i32],
    golden_ids: &[i32],
    golden_lp: &[f32],
    tol_lp: f64,
) -> Result<()> {
    let Some(&kth) = golden_lp.last() else {
        return Err(format!("{what}: empty golden top-k list"));
    };
    for (&id, &lp) in golden_ids.iter().zip(golden_lp) {
        if f64::from(lp) > f64::from(kth) + 2.0 * tol_lp && !got_ids.contains(&id) {
            return Err(format!(
                "{what}: golden id {id} (lp {lp:.4}, k-th {kth:.4}) missing from the candidate \
                 top-{}",
                got_ids.len()
            ));
        }
    }
    Ok(())
}

fn read_json(path: &Path) -> Result<Value> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

type RawTensors = BTreeMap<String, (Vec<usize>, Vec<f32>)>;

fn read_safetensors(path: &Path) -> Result<RawTensors> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut out = BTreeMap::new();
    for (name, view) in st.tensors() {
        let raw = view.data();
        let data: Vec<f32> = match view.dtype() {
            Dtype::F32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect(),
            #[allow(clippy::cast_precision_loss)]
            Dtype::I32 => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| i32::from_le_bytes(*c) as f32)
                .collect(),
            Dtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f16_to_f32(u16::from_le_bytes(*c)))
                .collect(),
            other => {
                return Err(format!(
                    "{}: {name}: unsupported dtype {other:?}",
                    path.display()
                ));
            }
        };
        out.insert(name, (view.shape().to_vec(), data));
    }
    Ok(out)
}

fn f16_to_f32(h: u16) -> f32 {
    let sign = if h >> 15 == 1 { -1.0_f32 } else { 1.0 };
    let exp = i32::from((h >> 10) & 0x1f);
    let man = f32::from(h & 0x3ff);
    sign * match exp {
        0 => man * 2.0_f32.powi(-24),
        31 if man == 0.0 => f32::INFINITY,
        31 => f32::NAN,
        _ => (1.0 + man / 1024.0) * 2.0_f32.powi(exp - 15),
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
mod tests {
    use super::*;

    const OUTPUTS_WITH_TOLERANCE: usize = 511; // oracle README, "Tolerances"
    const ALT_BUILD: &str = "alt_mlx_0.32.2"; // the MLX build Chime's Rust links

    fn golden() -> Option<(PathBuf, Golden)> {
        let Some(root) = std::env::var_os("CHIME_GOLDEN_DIR").map(PathBuf::from) else {
            assert!(
                std::env::var_os("CHIME_REQUIRE_FIXTURES").is_none_or(|v| v.is_empty() || v == "0"),
                "CHIME_REQUIRE_FIXTURES is set but CHIME_GOLDEN_DIR is not"
            );
            return None;
        };
        let g = Golden::open(&root, None).ok()?;
        Some((root, g))
    }

    #[test]
    fn f16_conversion_matches_ieee_half() {
        assert_eq!(f16_to_f32(0x3c00), 1.0);
        assert_eq!(f16_to_f32(0xc000), -2.0);
        assert_eq!(f16_to_f32(0x0001), 2.0_f32.powi(-24)); // smallest subnormal
        assert_eq!(f16_to_f32(0x7bff), 65504.0);
        assert!(f16_to_f32(0x7c00).is_infinite());
        assert!(f16_to_f32(0x7e00).is_nan());
    }

    #[test]
    fn judge_applies_both_max_and_rms_limits() {
        let tol = Tol {
            max_abs: 0.1,
            rms: 0.05,
        };
        let want = vec![0.0_f32; 100];
        let mut got = want.clone();
        got[7] = 0.09; // max ok, rms = 0.009 ok
        assert!(judge("t", &got, &want, tol).is_ok());
        got[7] = 0.11; // max violated
        assert!(judge("t", &got, &want, tol).is_err());
        let all = vec![0.06_f32; 100]; // max ok, rms 0.06 > 0.05
        assert!(judge("t", &all, &want, tol).is_err());
        assert!(judge("t", &want[..99], &want, tol).is_err());
        got[7] = f32::NAN;
        assert!(judge("t", &got, &want, tol).is_err());
    }

    #[test]
    fn argmax_and_topk_rules() {
        let (ids, lp) = ([5, 9, 2, 7], [-1.0_f32, -1.5, -2.0, -2.2]);
        // margin 0.5 > 2*0.1: top-1 must match exactly
        assert!(judge_top1("t", 5, &ids, &lp, 0.1).is_ok());
        assert!(judge_top1("t", 9, &ids, &lp, 0.1).is_err());
        // near tie (margin 0.5 <= 2*0.3): id 9 is within 0.6 nats of the top
        assert!(judge_top1("t", 9, &ids, &lp, 0.3).is_ok());
        assert!(judge_top1("t", 2, &ids, &lp, 0.3).is_err());
        // top-k: ids strictly above kth + 2*tol must be present, boundary ids may swap
        assert!(judge_topk("t", &[5, 9, 2, 11], &ids, &lp, 0.1).is_ok()); // 7 is boundary (-2.2 vs kth -2.2)
        assert!(judge_topk("t", &[5, 2, 7, 11], &ids, &lp, 0.1).is_err()); // 9 missing
    }

    #[test]
    fn every_group_loads_and_matches_the_manifest() {
        let Some((root, g)) = golden() else {
            eprintln!("SKIP: CHIME_GOLDEN_DIR not set");
            return;
        };
        let manifest = read_json(&root.join("manifest.json")).unwrap();
        for name in GROUPS {
            let grp = g.group(name).unwrap();
            let want = manifest
                .pointer(&format!("/groups/{name}/tensors"))
                .and_then(Value::as_u64)
                .unwrap();
            assert_eq!(grp.tensors.len() as u64, want, "{name}: tensor count");
        }
    }

    #[test]
    fn tolerance_table_covers_exactly_the_output_tensors() {
        let Some((_, g)) = golden() else {
            eprintln!("SKIP: CHIME_GOLDEN_DIR not set");
            return;
        };
        assert_eq!(g.tolerances().len(), OUTPUTS_WITH_TOLERANCE);
        let mut covered = 0;
        for name in GROUPS {
            for (t, h) in &g.group(name).unwrap().tensors {
                match g.tolerances().get(name, t) {
                    Some(_) => covered += 1,
                    None => assert!(
                        INPUT_KINDS.contains(&h.kind.as_str()),
                        "{name}/{t} (kind {}) has no tolerance but is not an input",
                        h.kind
                    ),
                }
            }
        }
        assert_eq!(covered, OUTPUTS_WITH_TOLERANCE);
    }

    /// The oracle documents that the production MLX build (what Chime's Rust links) stays inside
    /// the calibrated tolerances of the primary goldens, except `smart_punct/logits` whose *input*
    /// hidden vectors differ between the builds. This re-derives that claim with the Rust judge.
    #[test]
    fn production_build_goldens_stay_inside_the_primary_tolerances() {
        let Some((root, primary)) = golden() else {
            eprintln!("SKIP: CHIME_GOLDEN_DIR not set");
            return;
        };
        let alt = Golden::open(&root, Some(ALT_BUILD)).unwrap();
        let (mut checked, mut failed) = (0, Vec::new());
        for name in GROUPS {
            let (p, a) = (primary.group(name).unwrap(), alt.group(name).unwrap());
            for (t, ph) in &p.tensors {
                let Some(tol) = primary.tolerances().get(name, t) else {
                    continue;
                };
                checked += 1;
                if let Err(e) = judge(
                    &format!("{name}/{t}"),
                    &a.tensor(t).unwrap().data,
                    &ph.data,
                    tol,
                ) {
                    failed.push(e);
                }
            }
        }
        assert_eq!(checked, OUTPUTS_WITH_TOLERANCE);
        assert_eq!(failed.len(), 1, "unexpected violations: {failed:#?}");
        assert!(failed[0].starts_with("smart_punct/logits"), "{}", failed[0]);
    }

    #[test]
    fn top1_and_topk_rules_hold_between_builds_on_every_forward_seq() {
        let Some((root, primary)) = golden() else {
            eprintln!("SKIP: CHIME_GOLDEN_DIR not set");
            return;
        };
        let alt = Golden::open(&root, Some(ALT_BUILD)).unwrap();
        let (p, a) = (
            primary.group("forward_seqs").unwrap(),
            alt.group("forward_seqs").unwrap(),
        );
        let tol_lp = primary.tolerances().tol_lp();
        let mut lists = 0;
        for case in p.cases() {
            let id = case["id"].as_str().unwrap();
            let (gi, gl) = (
                p.tensor(&format!("{id}.top32_ids")).unwrap().as_i32(),
                &p.tensor(&format!("{id}.top32_lp")).unwrap().data,
            );
            let ai = a.tensor(&format!("{id}.top32_ids")).unwrap().as_i32();
            judge_top1(id, ai[0], &gi, gl, tol_lp).unwrap();
            judge_topk(id, &ai, &gi, gl, tol_lp).unwrap();
            lists += 1;
        }
        assert_eq!(lists, 21);
    }

    #[test]
    fn judge_rejects_a_perturbed_golden_and_rule_rejects_a_wrong_argmax() {
        let Some((_, g)) = golden() else {
            eprintln!("SKIP: CHIME_GOLDEN_DIR not set");
            return;
        };
        let grp = g.group("forward_seqs").unwrap();
        let name = "s05_sentence11.h_final";
        let want = &grp.tensor(name).unwrap().data;
        let tol = g.tolerances().get("forward_seqs", name).unwrap();
        let mut got = want.clone();
        got[3] += (0.5 * tol.max_abs) as f32;
        judge(name, &got, want, tol).unwrap();
        got[3] = want[3] + (1.5 * tol.max_abs) as f32;
        assert!(judge(name, &got, want, tol).is_err());

        let id = "s05_sentence11";
        let ids = grp.tensor(&format!("{id}.top32_ids")).unwrap().as_i32();
        let lp = &grp.tensor(&format!("{id}.top32_lp")).unwrap().data;
        assert!(
            f64::from(lp[0] - lp[1]) > 2.0 * g.tolerances().tol_lp(),
            "fixture margin too small"
        );
        assert!(judge_top1(id, ids[1], &ids, lp, g.tolerances().tol_lp()).is_err());
    }
}
