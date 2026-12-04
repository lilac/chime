//! `chime-parity`: judges a `chime bench --dump-cands` file against the real MLX engine's dump
//! (gate N.3, see `chime_golden::parity`).
//!
//! ```text
//! chime-parity [--suite NAME | --reference FILE] [--product-dir DIR] [--vocab FILE|DIR]
//!              [--allow-subset] <candidate.jsonl>
//! ```
//!
//! Exit status: 0 the engine reproduces the reference, 1 it does not, 2 usage or I/O error.

use std::{env, path::PathBuf, process::ExitCode};

use chime_golden::parity::{CompactVocab, ParityRules, judge_product_parity, read_dump};

const USAGE: &str = "usage: chime-parity [--suite NAME | --reference FILE] [--product-dir DIR] \
                     [--vocab FILE|DIR] [--allow-subset] <candidate.jsonl>

  --suite NAME       judge against <product-dir>/mlx_NAME_cands.jsonl
  --reference FILE   judge against this JSONL instead
  --product-dir DIR  default: $CHIME_PRODUCT_GOLDEN_DIR, else $CHIME_GOLDEN_DIR/../product
  --vocab FILE|DIR   compact vocabulary (vocab.json or the model directory holding it);
                     default: $CHIME_REAL_MODEL_DIR/vocab.json
  --allow-subset     candidate is a prefix run (e.g. dev_suite:300): judge the matched queries
exit status: 0 pass, 1 fail, 2 usage or I/O error";

struct Args {
    candidate: PathBuf,
    reference: PathBuf,
    vocab: PathBuf,
    allow_subset: bool,
}

fn env_path(name: &str) -> Option<PathBuf> {
    env::var_os(name).map(PathBuf::from)
}

fn parse_args() -> Result<Args, String> {
    let mut it = env::args().skip(1);
    let (mut suite, mut reference, mut product_dir, mut vocab) = (None, None, None, None);
    let (mut candidate, mut allow_subset) = (None, false);
    while let Some(a) = it.next() {
        let mut value = |what: &str| it.next().ok_or_else(|| format!("{what} needs a value"));
        match a.as_str() {
            "--suite" => suite = Some(value("--suite")?),
            "--reference" => reference = Some(PathBuf::from(value("--reference")?)),
            "--product-dir" => product_dir = Some(PathBuf::from(value("--product-dir")?)),
            "--vocab" => vocab = Some(PathBuf::from(value("--vocab")?)),
            "--allow-subset" => allow_subset = true,
            "-h" | "--help" => return Err(String::new()),
            s if s.starts_with("--") => return Err(format!("unknown option {s}")),
            _ if candidate.is_none() => candidate = Some(PathBuf::from(a)),
            _ => return Err("more than one candidate file".into()),
        }
    }
    let candidate = candidate.ok_or("no candidate file")?;
    let reference = match (reference, suite) {
        (Some(r), None) => r,
        (None, Some(s)) => {
            let dir = product_dir
                .or_else(|| env_path("CHIME_PRODUCT_GOLDEN_DIR"))
                .or_else(|| env_path("CHIME_GOLDEN_DIR").map(|g| g.join("..").join("product")))
                .ok_or(
                    "--suite needs --product-dir, CHIME_PRODUCT_GOLDEN_DIR or CHIME_GOLDEN_DIR",
                )?;
            dir.join(format!("mlx_{s}_cands.jsonl"))
        }
        _ => return Err("give exactly one of --suite and --reference".into()),
    };
    let vocab = vocab
        .or_else(|| env_path("CHIME_REAL_MODEL_DIR"))
        .ok_or("no vocabulary: pass --vocab or set CHIME_REAL_MODEL_DIR (models/base/neural)")?;
    let vocab = if vocab.is_dir() {
        vocab.join("vocab.json")
    } else {
        vocab
    };
    Ok(Args {
        candidate,
        reference,
        vocab,
        allow_subset,
    })
}

fn run(args: &Args) -> Result<bool, String> {
    let reference = read_dump(&args.reference)?;
    let candidate = read_dump(&args.candidate)?;
    let vocab = CompactVocab::from_file(&args.vocab)?;
    let rules = ParityRules {
        require_full_coverage: !args.allow_subset,
        ..ParityRules::default()
    };
    println!("reference {}", args.reference.display());
    println!("candidate {}", args.candidate.display());
    println!("vocab     {}", args.vocab.display());
    let report = judge_product_parity(&reference, &candidate, &rules, &vocab);
    println!("{report}");
    Ok(report.passed())
}

fn main() -> ExitCode {
    match parse_args() {
        Err(msg) => {
            if !msg.is_empty() {
                eprintln!("chime-parity: {msg}");
            }
            eprintln!("{USAGE}");
            ExitCode::from(2)
        }
        Ok(args) => match run(&args) {
            Ok(true) => ExitCode::SUCCESS,
            Ok(false) => ExitCode::from(1),
            Err(msg) => {
                eprintln!("chime-parity: {msg}");
                ExitCode::from(2)
            }
        },
    }
}
