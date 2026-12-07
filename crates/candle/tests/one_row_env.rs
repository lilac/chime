//! `CHIME_CANDLE_ONE_ROW` as a process reads it. The variable is read once per process (the
//! products of one row that a decoder fuses are chosen when its policy is made, never under a
//! running decode), so every setting is a process of its own: the test starts this binary again
//! with the variable set or removed and reads what that process chose, for itself
//! (`ops::one_row_override`) and for an engine that asks for the products of its table entry
//! (`FusionPolicy::decode_with`).
//!
//! * not set: nothing is chosen from outside, the engine gets the products of its table entry;
//! * set, in any spelling: the value replaces the table entry as a whole (`1`, `on`, `all`, `true`,
//!   the empty value: every product; `0`, `off`, `none`, `false`: none; `nax`: every product, the
//!   residual add of one row only where the accelerators are; a comma separated list: only what it
//!   names, blanks and case ignored), whatever the table said.

#![allow(
    missing_docs,
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used
)]

use std::process::Command;

use chime_candle::ops::{FusionPolicy, OneRowOps, one_row_override};

const CHILD: &str = "CHIME_ONE_ROW_ENV_CHILD";

/// The table entry of an engine in this test: not `ALL`, not `NONE`, so that a replacement and a
/// default cannot be mistaken for each other.
const ENGINE: OneRowOps = OneRowOps {
    norm_linear: true,
    gate_up: false,
    residual: true,
    head: false,
    attention: true,
    residual_everywhere: true,
};

fn flags(ops: OneRowOps) -> String {
    format!(
        "nl={} gu={} res={} head={} att={} everywhere={}",
        u8::from(ops.norm_linear),
        u8::from(ops.gate_up),
        u8::from(ops.residual),
        u8::from(ops.head),
        u8::from(ops.attention),
        u8::from(ops.residual_everywhere)
    )
}

/// The child: prints what this process chose, on a line of its own.
#[test]
fn child_prints_what_the_process_chose() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let override_ = one_row_override().map_or_else(|| "unset".to_string(), flags);
    // (a line of its own: with `--nocapture` the harness has printed the name of the test before)
    println!(
        "\nONEROWENV override: {override_} | engine gets: {}",
        flags(FusionPolicy::decode_with(ENGINE).one_row)
    );
}

/// `(what the override is, what an engine with the table entry `ENGINE` gets)` in a process whose
/// `CHIME_CANDLE_ONE_ROW` is `value` (`None`: not set).
fn chosen(value: Option<&str>) -> (String, String) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_prints_what_the_process_chose",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1")
    .env_remove("CHIME_CANDLE_ONE_ROW");
    if let Some(v) = value {
        cmd.env("CHIME_CANDLE_ONE_ROW", v);
    }
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{value:?}: {text}");
    let line = text
        .lines()
        .find_map(|l| l.strip_prefix("ONEROWENV override: "))
        .unwrap_or_else(|| panic!("{value:?}: no line in {text}"));
    let (override_, engine) = line.split_once(" | engine gets: ").unwrap();
    (override_.to_string(), engine.to_string())
}

#[test]
fn a_process_without_the_variable_leaves_the_choice_to_the_engine() {
    let (override_, engine) = chosen(None);
    assert_eq!(override_, "unset");
    assert_eq!(engine, flags(ENGINE), "the table entry, as it is");
}

#[test]
fn the_variable_replaces_the_table_entry_as_a_whole_in_every_spelling() {
    let nax = OneRowOps {
        residual_everywhere: false,
        ..OneRowOps::ALL
    };
    let only = |nl, gu, res, head, att| OneRowOps {
        norm_linear: nl,
        gate_up: gu,
        residual: res,
        head,
        attention: att,
        residual_everywhere: true,
    };
    for (value, want) in [
        ("", OneRowOps::ALL),
        ("1", OneRowOps::ALL),
        ("on", OneRowOps::ALL),
        ("true", OneRowOps::ALL),
        (" ALL ", OneRowOps::ALL),
        ("All", OneRowOps::ALL),
        ("0", OneRowOps::NONE),
        ("off", OneRowOps::NONE),
        ("false", OneRowOps::NONE),
        ("NONE", OneRowOps::NONE),
        // (a list that names nothing the decoder knows is no product)
        ("bogus", OneRowOps::NONE),
        ("nax", nax),
        ("gate_up,head", only(false, true, false, true, false)),
        ("attention", only(false, false, false, false, true)),
        (
            " norm_linear , Residual ",
            only(true, false, true, false, false),
        ),
        (
            "gate_up,residual,nax",
            OneRowOps {
                residual_everywhere: false,
                ..only(false, true, true, false, false)
            },
        ),
    ] {
        let (override_, engine) = chosen(Some(value));
        assert_eq!(override_, flags(want), "{value:?}: the override");
        assert_eq!(
            engine,
            flags(want),
            "{value:?}: an engine whose table entry is another one gets the variable's choice"
        );
        assert_eq!(want, OneRowOps::parse(value), "{value:?}: the parse");
    }
}
