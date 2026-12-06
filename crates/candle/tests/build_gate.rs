//! The two ways in which a checkout WITHOUT the candle fork meets this crate, run as real builds of
//! the workspace in a scratch target directory (`CHIME_CANDLE_FORK=off`: what `Cargo.lock` of a
//! checkout without the fork makes of it):
//!
//! * an engine crate with its `candle` feature on (`-p chime-neural|voice|rewrite|chime-cli
//!   --features candle`) stops at this crate with the steps to take (`tools/ci/fork-config.sh`),
//!   not at fifteen unresolved imports of the engine that do not name the fork;
//! * the crate is empty there, so a release build does not ask for the Metal compiler (`build.rs`:
//!   the check is for the kernels of a crate that is compiled), also with only the Command Line
//!   Tools selected.
//!
//! The builds take minutes (the dependencies of the kit are checked once in the scratch directory),
//! so the tests are ignored by default: `cargo test -p chime-candle --test build_gate -- --ignored
//! --test-threads=1`. They need the registry and the fork's sources (the workspace's own
//! `.cargo/config.local.toml` is what makes the dependencies resolve), not a Metal compiler.

#![allow(missing_docs, clippy::unwrap_used, clippy::print_stdout)]

use std::{path::PathBuf, process::Command};

/// The workspace root (this crate's manifest is `crates/candle/Cargo.toml`).
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

/// `cargo check <args>` in the workspace with the fork treated as not consumed, in a target
/// directory of its own; returns (success, stderr).
fn check_without_the_fork(args: &[&str], extra_env: &[(&str, &str)]) -> (bool, String) {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root().join("target"), PathBuf::from)
        .join("build-gate");
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root())
        .arg("check")
        .arg("--offline")
        .args(args)
        .env("CARGO_TARGET_DIR", target)
        .env("CHIME_CANDLE_FORK", "off")
        // a build that does not compile Metal libraries itself: the environment of the developer
        // (`require`, which would fail in the kernels' own build script) is not what is tested
        .env("CANDLE_METAL_AOT", "on")
        .env_remove("CHIME_CANDLE_AOT")
        .env_remove("CHIME_REQUIRE_AOT");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
#[ignore = "builds the candle dependencies in a scratch target directory (minutes)"]
fn an_engine_that_asks_for_the_kit_without_the_fork_is_told_to_configure_it() {
    for package in [
        &[
            "-p",
            "chime-neural",
            "--no-default-features",
            "--features",
            "candle",
        ][..],
        &[
            "-p",
            "chime-voice",
            "--no-default-features",
            "--features",
            "candle",
        ],
        &[
            "-p",
            "chime-rewrite",
            "--no-default-features",
            "--features",
            "candle",
        ],
        &[
            "-p",
            "chime-cli",
            "--no-default-features",
            "--features",
            "candle",
        ],
    ] {
        let (ok, stderr) = check_without_the_fork(package, &[]);
        assert!(!ok, "{package:?}: the build must stop without the fork");
        assert!(
            stderr.contains("tools/ci/fork-config.sh"),
            "{package:?}: the error names the script that configures the fork:\n{stderr}"
        );
        assert!(
            !stderr.contains("unresolved import"),
            "{package:?}: it stops at the kit, before the engines fail on its missing \
             items:\n{stderr}"
        );
    }
    // the kit alone, without the feature, is the empty crate and compiles
    let (ok, stderr) = check_without_the_fork(&["-p", "chime-candle"], &[]);
    assert!(ok, "the empty kit compiles:\n{stderr}");
}

#[test]
#[ignore = "builds the candle dependencies in a scratch target directory (minutes)"]
#[cfg(target_vendor = "apple")]
fn a_release_build_of_the_empty_kit_does_not_ask_for_the_metal_compiler() {
    // the Command Line Tools have the C toolchain that the build scripts link with and no Metal
    // compiler: `xcrun -f metal` fails there. Without them (or with a compiler in them) the
    // condition cannot be made.
    let tools = "/Library/Developer/CommandLineTools";
    let has_compiler = Command::new("xcrun")
        .args(["--sdk", "macosx", "-f", "metal"])
        .env("DEVELOPER_DIR", tools)
        .output()
        .is_ok_and(|o| o.status.success());
    if !std::path::Path::new(tools).is_dir() || has_compiler {
        println!("SKIP: no developer directory without the Metal compiler on this machine");
        return;
    }
    let (ok, stderr) = check_without_the_fork(
        &["--release", "-p", "chime-candle"],
        &[("DEVELOPER_DIR", tools)],
    );
    assert!(
        ok,
        "the empty kit of a release build needs no Metal compiler:\n{stderr}"
    );
    assert!(!stderr.contains("needs the Metal compiler"), "{stderr}");
}

/// `tools/ci/fork-config.sh --force` keeps the config it replaces as
/// `.cargo/config.local.toml.bak`, which holds a path of the machine: git must not offer it for a
/// commit (`git add -A`).
#[test]
fn the_backup_of_the_fork_config_is_ignored_by_git() {
    if !root().join(".git").exists() {
        println!("SKIP: not a git checkout");
        return;
    }
    for name in [".cargo/config.local.toml", ".cargo/config.local.toml.bak"] {
        let ignored = Command::new("git")
            .current_dir(root())
            .args(["check-ignore", "-q", name])
            .status()
            .unwrap()
            .success();
        assert!(ignored, "{name} is not ignored by git");
    }
}

/// The two documents that a developer reads first said "without the fork nothing else breaks",
/// which is true of the default (MLX) commands only: `--all-features` turns the engines' `candle`
/// features on and `--all-targets` compiles this crate's tests and examples, and both need the
/// fork. The unqualified promise must not come back, and the README names the commands that are
/// affected.
#[test]
fn the_documents_do_not_promise_that_nothing_else_breaks_without_the_fork() {
    for (name, text) in [
        ("crates/candle/README.md", include_str!("../README.md")),
        (
            "tools/ci/fork-config.sh",
            include_str!("../../../tools/ci/fork-config.sh"),
        ),
    ] {
        let flat = text.split_whitespace().collect::<Vec<_>>().join(" ");
        assert!(
            !flat.contains("Without the fork nothing else breaks"),
            "{name}: the unqualified promise is back"
        );
    }
    let readme = include_str!("../README.md");
    assert!(
        readme.contains("--all-features"),
        "the README does not name the commands that turn the candle features on"
    );
}
