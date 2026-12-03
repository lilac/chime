//! ORACLE-TREE ONLY. Runs the REAL Rust-MLX neural engine (chime-neural / chime-mlx / mlx-rs, MLX
//! v0.32.2 non-NAX JIT) on the inputs of every golden group in `golden/neural` and writes
//! `<out>/<group>.{safetensors,json}` with the primary goldens' tensor names/dtypes, plus
//! `<out>/manifest.json`.
//!
//!   oracle-dump [--golden DIR] [--out DIR] [--model-dir DIR] [--only g1,g2] [--identity FILE]
//!
//! See /Users/USER/chime-port/oracle/rust-dump/neural/README.md.

mod groups_a;
mod groups_b;
mod groups_c;
mod groups_d;
mod models;
mod util;

use std::{path::PathBuf, time::Instant};

use anyhow::{Result, bail};
use serde_json::{Map, Value, json};

use crate::{
    models::{Models, Paths},
    util::{Golden, GroupOut},
};

const ALL_GROUPS: [&str; 13] = [
    "forward_seqs",
    "mask_modes",
    "snlm_rows",
    "incremental",
    "beam_steps",
    "lora",
    "lora_routing",
    "eagle",
    "smart_punct",
    "score_candidates",
    "prefix_cache_ops",
    "ghost_e2e",
    "ops_unit",
];

fn main() -> Result<()> {
    let mut golden = PathBuf::from("/Users/USER/chime-port/golden/neural");
    let mut out: Option<PathBuf> = None;
    let mut model_dir = PathBuf::from("/Users/USER/chime-port/models/base/neural");
    let mut only: Vec<String> = Vec::new();
    let mut identity: Option<PathBuf> = None;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        let mut val = |what: &str| {
            args.next()
                .ok_or_else(|| anyhow::anyhow!("{what} needs a value"))
        };
        match a.as_str() {
            "--golden" => golden = PathBuf::from(val("--golden")?),
            "--out" => out = Some(PathBuf::from(val("--out")?)),
            "--model-dir" => model_dir = PathBuf::from(val("--model-dir")?),
            "--identity" => identity = Some(PathBuf::from(val("--identity")?)),
            "--only" => {
                only = val("--only")?
                    .split(',')
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .collect();
            }
            "--list" => {
                println!("{}", ALL_GROUPS.join("\n"));
                return Ok(());
            }
            other => bail!("unknown argument {other}"),
        }
    }
    let out_dir = out.unwrap_or_else(|| golden.join("real_engine"));
    let wanted: Vec<&str> = if only.is_empty() {
        ALL_GROUPS.to_vec()
    } else {
        only.iter().map(String::as_str).collect()
    };
    for w in &wanted {
        if !ALL_GROUPS.contains(w) {
            bail!("unknown group {w}; --list shows the valid ones");
        }
    }

    let t_load = Instant::now();
    let paths = Paths {
        model_dir,
        classics: PathBuf::from(
            "/Users/USER/chime-port/models/pack-classics/classics-poetry.imepack/lora.\
             safetensors",
        ),
        tech: PathBuf::from(
            "/Users/USER/chime-port/models/pack-tech/tech-developer.imepack/lora.safetensors",
        ),
        golden: golden.clone(),
    };
    let m = Models::load(paths)?;
    eprintln!("models loaded in {:.2}s", t_load.elapsed().as_secs_f64());
    let g = Golden {
        dir: golden.clone(),
    };

    let manifest_path = out_dir.join("manifest.json");
    let mut groups: Map<String, Value> = Map::new();
    if !only.is_empty() && manifest_path.is_file() {
        // partial re-run: keep the entries of the groups not re-run
        if let Ok(old) = serde_json::from_slice::<Value>(&std::fs::read(&manifest_path)?) {
            if let Some(o) = old.get("groups").and_then(Value::as_object) {
                groups = o.clone();
            }
        }
    }
    for name in wanted {
        let t = Instant::now();
        let go: GroupOut = match name {
            "forward_seqs" => groups_a::forward_seqs(&m, &g)?,
            "mask_modes" => groups_a::mask_modes(&m, &g)?,
            "snlm_rows" => groups_a::snlm_rows(&m, &g)?,
            "incremental" => groups_a::incremental(&m, &g)?,
            "beam_steps" => groups_b::beam_steps(&m, &g)?,
            "lora" => groups_b::lora(&m, &g)?,
            "lora_routing" => groups_b::lora_routing(&m, &g)?,
            "eagle" => groups_c::eagle(&m, &g)?,
            "smart_punct" => groups_c::smart_punct(&m, &g)?,
            "score_candidates" => groups_d::score_candidates(&m, &g)?,
            "prefix_cache_ops" => groups_d::prefix_cache_ops(&m, &g)?,
            "ghost_e2e" => groups_c::ghost_e2e(&m, &g)?,
            "ops_unit" => groups_d::ops_unit(&m, &g)?,
            _ => unreachable!(),
        };
        let (n, bytes) = go.save(&out_dir)?;
        let secs = t.elapsed().as_secs_f64();
        eprintln!(
            "[{name}] {n} tensors, {:.2} MB, {secs:.1}s",
            bytes as f64 / 1e6
        );
        groups.insert(
            name.to_string(),
            json!({
                "safetensors": (n > 0).then(|| format!("{name}.safetensors")),
                "json": format!("{name}.json"),
                "tensors": n, "bytes": bytes, "seconds": secs,
            }),
        );
    }

    let identity_doc: Value = match identity {
        Some(p) => serde_json::from_slice(&std::fs::read(p)?)?,
        None => Value::Null,
    };
    let manifest = json!({
        "kind": "real_engine",
        "tool": "oracle-dump (apps/oracle-dump in the oracle tree)",
        "engine": "Chime Rust-MLX (chime-neural + chime-mlx + mlx-rs 0.34, MLX v0.32.2 non-NAX JIT metallib)",
        "cargo_features": ["chime-neural/oracle-hooks"],
        "dump_unix_time": std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs()),
        "golden_dir": golden,
        "model_dir": m.paths.model_dir,
        "identity": identity_doc,
        "groups": groups,
    });
    std::fs::create_dir_all(&out_dir)?;
    std::fs::write(&manifest_path, serde_json::to_vec_pretty(&manifest)?)?;
    eprintln!("wrote {}", manifest_path.display());
    Ok(())
}
