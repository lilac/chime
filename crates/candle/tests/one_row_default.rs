//! The products of one row that a process fuses (`ops::one_row_ops`): the default when
//! `CHIME_CANDLE_ONE_ROW` says nothing, and what each value of the variable chooses.
//!
//! The choice is read once per process and any test of a binary may change it for the process, so
//! every choice is a process of its own here: the test starts this binary again (the probe below,
//! with the variable set or removed) and reads what that process chose.

#![allow(clippy::unwrap_used, clippy::expect_used)]

use std::process::Command;

use chime_candle::ops::{FusionPolicy, OneRowOps, one_row_ops};

/// The variable that makes [`probe`] do something: without it the test is a no-op, so that a plain
/// `cargo test` does not print for nothing.
const PROBE: &str = "CHIME_ONE_ROW_PROBE";

/// What the products of one row of this process are, on one line (the child of
/// [`the_environment_chooses_the_products_of_one_row`]).
#[test]
fn probe() {
    if std::env::var_os(PROBE).is_none() {
        return;
    }
    // (a line of its own: with `--nocapture` the harness has printed `test probe ... ` before)
    println!(
        "\nONE_ROW {:?} decoder_fuses_the_row={}",
        one_row_ops(),
        FusionPolicy::decode().one_row
    );
}

/// The line that [`probe`] prints in a process whose `CHIME_CANDLE_ONE_ROW` is `value` (`None`:
/// not set).
fn chosen(value: Option<&str>) -> String {
    let mut child = Command::new(std::env::current_exe().unwrap());
    child
        .args(["--exact", "probe", "--nocapture", "--test-threads=1"])
        .env(PROBE, "1")
        .env_remove("CHIME_CANDLE_ONE_ROW");
    if let Some(value) = value {
        child.env("CHIME_CANDLE_ONE_ROW", value);
    }
    let out = child.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        out.status.success(),
        "the probe failed for {value:?}: {stdout}{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let found = stdout.lines().find(|l| l.starts_with("ONE_ROW "));
    assert!(
        found.is_some(),
        "the probe printed nothing for {value:?}: {stdout}"
    );
    found.unwrap().to_string()
}

/// The line of a process that chose `ops`.
fn line(ops: OneRowOps) -> String {
    format!("ONE_ROW {ops:?} decoder_fuses_the_row={}", ops.any())
}

/// A process that does not say fuses the gate/up product and the head of one row (the set that
/// keeps the product replay of the voice worker at 42 of 42 on the three packs), `all` fuses every
/// product, `0` none, and a list the products it names.
#[test]
fn the_environment_chooses_the_products_of_one_row() {
    assert_eq!(chosen(None), line(OneRowOps::DEFAULT), "not set");
    assert_eq!(chosen(Some("")), line(OneRowOps::DEFAULT), "empty");
    assert_eq!(chosen(Some("default")), line(OneRowOps::DEFAULT), "default");
    assert_eq!(chosen(Some("all")), line(OneRowOps::ALL), "all");
    assert_eq!(chosen(Some("0")), line(OneRowOps::NONE), "0");
    assert_eq!(
        chosen(Some("gate_up,head")),
        line(OneRowOps::DEFAULT),
        "the default is the list gate_up,head"
    );
    assert_eq!(
        chosen(Some("residual")),
        line(OneRowOps {
            norm_linear: false,
            gate_up: false,
            residual: true,
            head: false,
            residual_everywhere: true,
        }),
        "a list names the products"
    );
    // the default is a choice of some products: the decoder's policy fuses the row
    assert!(chosen(None).ends_with("decoder_fuses_the_row=true"));
    assert!(chosen(Some("0")).ends_with("decoder_fuses_the_row=false"));
}
