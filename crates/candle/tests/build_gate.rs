//! How the workspace gets the candle fork the kit needs (it uses APIs that the crates.io release of
//! candle does not have, see `README.md`), and the build checks that go with it:
//!
//! * **the vendored default**: a checkout whose `.cargo/config.local.toml` does not patch the
//!   crates (it has none, or only the optimized dependencies) resolves `candle-core`, `candle-nn`
//!   and `candle-metal-kernels` from `vendor/candle` through the `[patch.crates-io]` of the root
//!   manifest, never from the registry;
//! * **the external override**: a `[patch.crates-io]` of the cargo configuration (what
//!   `tools/ci/fork-config.sh` writes into the untracked `.cargo/config.local.toml`; here the same
//!   table comes from `--config`) takes the three crates from another checkout of the fork, crate
//!   by crate, and the tracked lock accepts it;
//! * **the Metal compiler**: a release build of the kit on a machine whose selected developer
//!   directory has no Metal compiler stops at the build script with the steps to take
//!   (`CHIME_CANDLE_AOT=off` is the way out), instead of producing a binary that compiles its GPU
//!   kernels in every process.
//!
//! The first two only resolve (`cargo pkgid --offline --locked`: seconds, nothing is downloaded or
//! built). The third builds the candle dependencies in a scratch target directory (minutes), so it
//! is ignored by default: `cargo test -p chime-candle --test build_gate -- --ignored
//! --test-threads=1`. It needs the registry, not a Metal compiler.
//!
//! # Why `cargo pkgid` and not `cargo metadata`
//!
//! These tests run in `cargo test --workspace --all-features` (release.yml), in `make
//! BACKEND=candle test` and in the Linux jobs of portable.yml, on runners that start with an empty
//! cargo home: it holds only the packages that the build of that run downloaded, for its platform
//! and with its features. `cargo metadata` lists every package of the whole workspace for every
//! platform and downloads the ones it does not have: Windows-only crates of the dependencies, and
//! the MLX crates that a candle recipe leaves out of its build. With `--offline` it fails on such a
//! runner, also with `--filter-platform`: "failed to download `anstyle-wincon`" after `cargo test
//! --workspace --all-features`, "failed to download `bindgen`" (a build dependency of `mlx-sys`)
//! after `make BACKEND=candle test`. `cargo pkgid` asks the resolution only, which the lock and the
//! registry index of the cargo home answer, downloads nothing, and says which source cargo takes
//! each crate from. A machine whose registry holds every crate of every platform (a developer's)
//! cannot see the difference: a change to these tests is checked by a test run in a checkout
//! exported with `git archive` and a fresh `CARGO_HOME`.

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

/// The source and the directory that a package id (what `cargo pkgid` prints) names. A path crate
/// is `path+file:///dir/of/the/crate#0.11.1` (the fragment is `name@version` when the directory is
/// not named like the package), one of the registry is `registry+<index url>#candle-core@0.11.1`,
/// one of git `git+<url>?rev=<rev>#candle-core@0.11.1`. The source is `""` for a path and the
/// directory is then the path with its URL encoding undone; for the others the source is the URL
/// before the fragment and the directory is empty.
fn parse_pkgid(id: &str) -> (String, PathBuf) {
    let source = id.trim().split('#').next().unwrap_or_default();
    match source
        .strip_prefix("path+file://")
        .or_else(|| source.strip_prefix("file://"))
    {
        Some(path) => (String::new(), PathBuf::from(percent_decode(path))),
        None => (source.to_owned(), PathBuf::new()),
    }
}

/// `%20` is a space: cargo puts the path of a package into its id as a URL.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let escaped = bytes
            .get(i + 1..i + 3)
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match (bytes[i], escaped) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Where cargo takes the three candle crates from, with the extra `--config` arguments given: for
/// each the source (`""` for a path, else the registry or git URL) and, for a path, its directory
/// as the file system has it (symbolic links resolved: `/var` of a macOS temporary directory is
/// `/private/var`). The lock must accept what cargo resolves (`--locked`) and nothing is fetched
/// (`--offline`): `cargo pkgid`, see the module documentation for why not `cargo metadata`.
fn candle_crates(config: &[String]) -> Vec<(String, String, PathBuf)> {
    let mut found = Vec::new();
    for name in FORK_CRATES {
        let mut cmd = cargo();
        cmd.args(["pkgid", "--offline", "--locked", "--package", name]);
        for c in config {
            cmd.args(["--config", c]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "cargo pkgid {name} failed. The root Cargo.toml patches {FORK_CRATES:?} with the copy \
             in vendor/candle and Cargo.lock must agree with what cargo resolves (`git checkout \
             Cargo.toml Cargo.lock` if either was edited); a `[patch]` of the cargo configuration \
             must name all three crates:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (source, dir) = parse_pkgid(&String::from_utf8_lossy(&out.stdout));
        let dir = dir.canonicalize().unwrap_or(dir);
        found.push((name.to_owned(), source, dir));
    }
    found.sort();
    found
}

#[test]
fn a_package_id_tells_a_path_from_the_registry() {
    assert_eq!(
        parse_pkgid("path+file:///work/chime/vendor/candle/candle-core#0.11.1\n"),
        (
            String::new(),
            PathBuf::from("/work/chime/vendor/candle/candle-core")
        )
    );
    // a directory that is not named like the package gets the name in the fragment, and a path
    // with a space is a URL
    assert_eq!(
        parse_pkgid("path+file:///my%20work/fork/core#candle-core@0.11.1"),
        (String::new(), PathBuf::from("/my work/fork/core"))
    );
    assert_eq!(
        parse_pkgid("registry+https://github.com/rust-lang/crates.io-index#candle-core@0.11.1"),
        (
            "registry+https://github.com/rust-lang/crates.io-index".to_owned(),
            PathBuf::new()
        )
    );
    assert_eq!(
        parse_pkgid("git+https://example.invalid/candle?rev=abc#candle-nn@0.11.1"),
        (
            "git+https://example.invalid/candle?rev=abc".to_owned(),
            PathBuf::new()
        )
    );
}

/// Whether the untracked `.cargo/config.local.toml` (a developer's, or the one that
/// `tools/ci/fork-config.sh <fork>` writes) has a `[patch]`: such a checkout consumes a fork of its
/// own. One that only optimizes the dependencies (`fork-config.sh --optimize-dependencies`, which
/// the arm64 Linux job of portable.yml runs) consumes the vendored copy like every other.
fn local_config_patches_the_crates() -> bool {
    fs::read_to_string(root().join(".cargo").join("config.local.toml")).is_ok_and(|text| {
        text.lines()
            .map(str::trim)
            .any(|line| !line.starts_with('#') && line.contains("patch"))
    })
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
    if local_config_patches_the_crates() {
        println!("SKIP: .cargo/config.local.toml points this checkout at a fork of its own");
        return;
    }
    let vendored = root().join("vendor").join("candle").canonicalize().unwrap();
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
    let scratch_real = scratch.canonicalize().unwrap();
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
            &scratch_real.join(name),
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
