//! End-to-end test of the `chime-parity` binary on synthetic dumps: the exit status carries the
//! verdict (0 pass, 1 fail, 2 usage or I/O error) and `--suite` resolves `mlx_<suite>_cands.jsonl`.

#![allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
};

use chime_golden::parity::{Candidate, Query, to_jsonl};

fn queries() -> Vec<Query> {
    (0..40)
        .map(|i| Query {
            category: "demo".into(),
            scheme: "full".into(),
            left_ctx: String::new(),
            keys: format!("keys{i}"),
            expected: vec![format!("第{i}句")],
            cands: [(format!("第{i}句"), -10.0), (format!("别的{i}"), -14.0)]
                .into_iter()
                .map(|(text, score)| Candidate {
                    text,
                    score,
                    lm: Some(score),
                    chan: Some(0.0),
                    exact: Some(true),
                })
                .collect(),
        })
        .collect()
}

struct Dir(PathBuf);

impl Dir {
    fn new(tag: &str) -> Self {
        let d = std::env::temp_dir().join(format!("chime-parity-cli-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        fs::write(
            d.join("vocab.json"),
            r#"["<bos>","<unk>","第","句","别","的"]"#,
        )
        .unwrap();
        Self(d)
    }

    fn write(&self, name: &str, qs: &[Query]) -> PathBuf {
        let p = self.0.join(name);
        fs::write(&p, to_jsonl(qs)).unwrap();
        p
    }

    fn run(args: &[&Path]) -> Output {
        Command::new(env!("CARGO_BIN_EXE_chime-parity"))
            .args(args)
            .env_remove("CHIME_GOLDEN_DIR")
            .env_remove("CHIME_PRODUCT_GOLDEN_DIR")
            .env_remove("CHIME_REAL_MODEL_DIR")
            .output()
            .unwrap()
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn code(o: &Output) -> i32 {
    o.status.code().unwrap()
}

#[test]
fn the_exit_status_carries_the_verdict() {
    let d = Dir::new("verdict");
    let reference = d.write("ref.jsonl", &queries());
    let vocab = d.0.join("vocab.json");
    let (r, v) = (Path::new("--reference"), Path::new("--vocab"));

    let same = d.write("same.jsonl", &queries());
    let o = Dir::run(&[r, &reference, v, &vocab, &same]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stdout));
    assert!(String::from_utf8_lossy(&o.stdout).contains("VERDICT: PASS"));

    // a clear win lost (margin 4.0 nats against a flip margin of 0.4)
    let mut swapped = queries();
    swapped[7].cands.swap(0, 1);
    let bad = d.write("bad.jsonl", &swapped);
    let o = Dir::run(&[r, &reference, v, &vocab, &bad]);
    assert_eq!(code(&o), 1);
    let out = String::from_utf8_lossy(&o.stdout);
    assert!(
        out.contains("VERDICT: FAIL") && out.contains("[FAIL] top-1 clear wins"),
        "{out}"
    );
}

#[test]
fn a_prefix_run_needs_allow_subset_and_a_suite_resolves_its_reference() {
    let d = Dir::new("subset");
    let product = d.0.join("product");
    fs::create_dir_all(&product).unwrap();
    d.write("product/mlx_demo_cands.jsonl", &queries());
    let prefix = d.write("prefix.jsonl", &queries()[..10]);
    let (suite, pd, v) = (
        Path::new("--suite"),
        Path::new("--product-dir"),
        Path::new("--vocab"),
    );
    let vocab = d.0.join("vocab.json");
    let (demo, product_dir) = (Path::new("demo"), product.as_path());

    let o = Dir::run(&[suite, demo, pd, product_dir, v, &vocab, &prefix]);
    assert_eq!(code(&o), 1, "missing queries fail a full run");
    let o = Dir::run(&[
        suite,
        demo,
        pd,
        product_dir,
        v,
        &vocab,
        Path::new("--allow-subset"),
        &prefix,
    ]);
    assert_eq!(code(&o), 0, "{}", String::from_utf8_lossy(&o.stdout));
}

#[test]
fn usage_and_io_errors_exit_with_2() {
    let d = Dir::new("usage");
    let reference = d.write("ref.jsonl", &queries());
    let vocab = d.0.join("vocab.json");
    // no candidate file
    assert_eq!(code(&Dir::run(&[])), 2);
    // missing candidate file
    let o = Dir::run(&[
        Path::new("--reference"),
        &reference,
        Path::new("--vocab"),
        &vocab,
        &d.0.join("absent.jsonl"),
    ]);
    assert_eq!(code(&o), 2);
    // neither --suite nor --reference
    let cand = d.write("c.jsonl", &queries());
    assert_eq!(code(&Dir::run(&[Path::new("--vocab"), &vocab, &cand])), 2);
    // no vocabulary available
    let o = Dir::run(&[Path::new("--reference"), &reference, &cand]);
    assert_eq!(code(&o), 2);
    assert!(String::from_utf8_lossy(&o.stderr).contains("no vocabulary"));
}
