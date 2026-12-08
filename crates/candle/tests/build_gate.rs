//! How the workspace gets the candle fork the kit needs (it uses APIs that the crates.io release of
//! candle does not have, see `README.md`), and the build checks that go with it:
//!
//! * **the vendored default**: a checkout with no `.cargo/config.local.toml` resolves
//!   `candle-core`, `candle-nn` and `candle-metal-kernels` from `vendor/candle` through the
//!   `[patch.crates-io]` of the root manifest, never from the registry;
//! * **the external override**: a `[patch.crates-io]` of the cargo configuration (what
//!   `tools/ci/fork-config.sh` writes into the untracked `.cargo/config.local.toml`; here the same
//!   table comes from `--config`) takes the three crates from another checkout of the fork, crate
//!   by crate, and the tracked lock accepts it;
//! * **the Metal compiler**: a release build of the kit on a machine whose selected developer
//!   directory has no Metal compiler stops at the build script with the steps to take
//!   (`CHIME_CANDLE_AOT=off` is the way out), instead of producing a binary that compiles its GPU
//!   kernels in every process.
//!
//! The first two only resolve (`cargo metadata --offline --locked`, seconds). The third builds
//! the candle dependencies in a scratch target directory (minutes), so it is ignored by default:
//! `cargo test -p chime-candle --test build_gate -- --ignored --test-threads=1`. It needs the
//! registry, not a Metal compiler.

#![allow(missing_docs, clippy::unwrap_used, clippy::print_stdout)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// The workspace root (this crate's manifest is `crates/candle/Cargo.toml`).
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn cargo() -> Command {
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root());
    cmd
}

const FORK_CRATES: [&str; 3] = ["candle-core", "candle-nn", "candle-metal-kernels"];

/// `cargo metadata` of the workspace as the candle crates see it: for each of the three crates the
/// registry source (or `""` for a path) and the directory of its manifest, with the extra
/// `--config` arguments given. The lock must accept what cargo resolves (`--locked`), and nothing
/// is fetched.
fn candle_crates(config: &[String]) -> Vec<(String, String, PathBuf)> {
    let mut cmd = cargo();
    cmd.args(["metadata", "--format-version", "1", "--offline", "--locked"]);
    for c in config {
        cmd.args(["--config", c]);
    }
    // a scratch target directory is not needed (metadata builds nothing), but a developer's
    // CARGO_TARGET_DIR must not matter either
    let out = cmd.output().unwrap();
    assert!(
        out.status.success(),
        "cargo metadata failed:\n{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let meta: serde_json::Value = serde_json::from_slice(&out.stdout).unwrap();
    let mut found = Vec::new();
    for package in meta["packages"].as_array().unwrap() {
        let name = package["name"].as_str().unwrap();
        if FORK_CRATES.contains(&name) {
            let source = package["source"].as_str().unwrap_or("").to_owned();
            let manifest = PathBuf::from(package["manifest_path"].as_str().unwrap());
            found.push((
                name.to_owned(),
                source,
                manifest.parent().unwrap().to_path_buf(),
            ));
        }
    }
    found.sort();
    assert_eq!(
        found.len(),
        3,
        "the workspace does not use the three candle crates: {found:?}"
    );
    found
}

/// A copy of the vendored fork in a scratch directory: a stand-in for a checkout of the fork that a
/// developer works on (it has the layout `fork-config.sh` wants: the three crates side by side).
fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

#[test]
fn a_checkout_with_no_local_config_consumes_the_vendored_fork() {
    let local = root().join(".cargo").join("config.local.toml");
    if local.exists() {
        println!(
            "SKIP: {} points this checkout at a fork of its own",
            local.display()
        );
        return;
    }
    let vendored = root().join("vendor").join("candle");
    for (name, source, dir) in candle_crates(&[]) {
        assert_eq!(
            source, "",
            "{name} comes from the registry ({source}), not from vendor/candle"
        );
        assert_eq!(dir, vendored.join(&name), "{name} is not the vendored copy");
    }
}

#[test]
fn a_patch_of_the_cargo_configuration_takes_the_crates_from_another_checkout_of_the_fork() {
    let scratch = std::env::temp_dir().join(format!("chime-fork-override-{}", std::process::id()));
    let _ = fs::remove_dir_all(&scratch);
    copy_dir(&root().join("vendor").join("candle"), &scratch);
    // the three crates, as `fork-config.sh` writes them (all or none: the crates of the fork depend
    // on each other by path, and cargo refuses two copies of `candle-core`)
    let patch = |name: &str| {
        format!(
            "patch.crates-io.{name}.path={:?}",
            scratch.join(name).to_string_lossy()
        )
    };
    let found = candle_crates(&FORK_CRATES.map(patch));
    fs::remove_dir_all(&scratch).unwrap();
    for (name, source, dir) in &found {
        assert_eq!(source, "", "{name}: a path, not the registry");
        assert_eq!(
            dir,
            &scratch.join(name),
            "{name} does not come from the checkout of the fork"
        );
    }
}

/// `cargo check` of the kit in the release profile with the Command Line Tools selected (they have
/// the C toolchain that the build scripts link with and no Metal compiler: `xcrun -f metal` fails
/// there), in a target directory of its own; returns (success, stderr).
#[cfg(target_vendor = "apple")]
fn check_release_without_the_metal_compiler(extra_env: &[(&str, &str)]) -> (bool, String) {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root().join("target"), PathBuf::from)
        .join("build-gate");
    let mut cmd = cargo();
    cmd.args(["check", "--offline", "--release", "-p", "chime-candle"])
        .env("CARGO_TARGET_DIR", target)
        .env("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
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
#[ignore = "checks the candle dependencies in a scratch target directory (minutes)"]
#[cfg(target_vendor = "apple")]
fn a_release_build_of_the_kit_without_the_metal_compiler_stops_with_the_steps_to_take() {
    let tools = "/Library/Developer/CommandLineTools";
    let has_compiler = Command::new("xcrun")
        .args(["--sdk", "macosx", "-f", "metal"])
        .env("DEVELOPER_DIR", tools)
        .output()
        .is_ok_and(|o| o.status.success());
    if !Path::new(tools).is_dir() || has_compiler {
        println!("SKIP: no developer directory without the Metal compiler on this machine");
        return;
    }
    let (ok, stderr) = check_release_without_the_metal_compiler(&[]);
    assert!(!ok, "a release build without the Metal compiler must stop");
    assert!(stderr.contains("needs the Metal compiler"), "{stderr}");
    assert!(
        stderr.contains("CHIME_CANDLE_AOT=off"),
        "the way out is named:\n{stderr}"
    );
    // the way out: a build that is only used to measure something
    let (ok, stderr) = check_release_without_the_metal_compiler(&[("CHIME_CANDLE_AOT", "off")]);
    assert!(
        ok,
        "CHIME_CANDLE_AOT=off builds without the compiler:\n{stderr}"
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
