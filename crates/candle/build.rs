//! Build script of the kit: which cfg the crate is compiled with, and whether a release build for
//! an Apple target can compile the Metal kernels ahead of time.
//!
//! # `cfg(chime_fork)`: is the candle fork consumed?
//!
//! The kit needs APIs that the crates.io release of candle does not have (`candle_nn::affine`, the
//! ragged attention, `rope_rows`, ... see `README.md`), so it can only be compiled against the fork
//! that the repository's local cargo configuration patches in. Everything else in the workspace
//! must not depend on that: the commands of the default (MLX) build, `cargo clippy --workspace
//! --lib --bins` and `cargo test --workspace --lib`, compile every member, this crate included, on
//! a checkout that has no fork. So the library is **empty** unless `chime_fork` is set, and this
//! script sets it when `Cargo.lock` names `candle-nn` without a registry source (a `[patch]` of a
//! path or a git dependency, which is what consuming the fork looks like) or when
//! `CHIME_CANDLE_FORK=on`; `CHIME_CANDLE_FORK=off` makes it empty on purpose. An engine crate that
//! asks for the `candle` feature without the fork gets a compile error of this crate (its `engine`
//! feature, `src/lib.rs`) that names `tools/ci/fork-config.sh`. The integration tests and examples
//! of this crate need the fork too and are not gated.
//!
//! # Ahead-of-time Metal kernels
//!
//! The kernels are compiled by the build script of `candle-metal-kernels` (asked for by
//! `CANDLE_METAL_AOT` in the environment of the build, which the tracked `.cargo/config.toml` sets
//! to `on`; no cargo feature is named in any manifest) with Xcode's Metal compiler, which takes the
//! list of quantized formats from `CANDLE_METAL_AOT_AFFINE` (set for the whole workspace in
//! `.cargo/config.toml`). Without the compiler that build only warns, and every process that then
//! uses the GPU compiles the kernels at its first use: 3 to 6 s for the libraries of an engine, 6
//! to 12 s for a whole cold start, again in every freshly built binary. A development build can
//! live with that (it builds on a machine without Xcode's Metal toolchain); a build that is
//! released cannot, so in the release profile this script checks that the compiler is there and
//! stops the build with the steps to take if it is not (only where the kit is compiled: the empty
//! crate of a checkout without the fork has nothing to compile ahead of time, and a release build
//! of the workspace on a machine without Xcode's Metal toolchain must not fail in it): the
//! equivalent, for this crate, of `CANDLE_METAL_AOT=require`, which the `Makefile` and the
//! workflows of the application can set as well (the cargo calls of every crate that needs the
//! kernels, not only of this one).
//!
//! * `CHIME_CANDLE_AOT=require` asks for the check in any profile, `off` (also `0`, `false`, `no`)
//!   skips it, for a release build that is only used to measure something and does not need the
//!   kernels compiled;
//! * `CANDLE_METAL_AOT=off` skips it too (the kernels are not compiled at all then, by choice) and
//!   `CANDLE_METAL_AOT=require` asks for it, like for `candle-metal-kernels`.
//!
//! What the check cannot see is a compile that fails after the compiler was found, or a list that
//! lacks a format of a pack: `candle-metal-kernels` fails the build for the first with
//! `CANDLE_METAL_AOT=require`, and `tests/aot_coverage.rs` (with `CHIME_REQUIRE_AOT=1`) fails for
//! the second and for what the built binary really has.

use std::{
    env, fs,
    path::Path,
    process::{Command, exit},
};

/// The value of an environment variable, trimmed and lower-cased.
fn setting(name: &str) -> Option<String> {
    env::var(name)
        .ok()
        .map(|v| v.trim().to_ascii_lowercase())
        .filter(|v| !v.is_empty())
}

fn is_off(value: Option<&String>) -> bool {
    value.is_some_and(|v| matches!(v.as_str(), "off" | "0" | "false" | "no"))
}

/// Whether the candle crates that `lock` (the text of a `Cargo.lock`) resolves are not the
/// crates.io ones: `candle-nn` is there and has no registry source. `None` when the lock does not
/// name it.
fn candle_from_elsewhere(lock: &str) -> Option<bool> {
    let (mut inside, mut found) = (false, false);
    for line in lock.lines().map(str::trim) {
        if line == "[[package]]" {
            inside = false;
        } else if let Some(name) = line.strip_prefix("name = ") {
            inside = name.trim_matches('"') == "candle-nn";
            found |= inside;
        } else if inside && line.starts_with("source = \"registry+") {
            return Some(false);
        }
    }
    found.then_some(true)
}

/// Whether the fork is consumed (see the module documentation): the setting `CHIME_CANDLE_FORK`,
/// else what the `Cargo.lock` above this crate says. When neither can be told the answer is yes, so
/// that a problem shows as the compile errors of the kit and not as an empty crate.
fn fork_consumed() -> bool {
    match setting("CHIME_CANDLE_FORK").as_deref() {
        Some("on" | "1" | "true" | "yes") => return true,
        Some("off" | "0" | "false" | "no") => return false,
        _ => {}
    }
    let Some(dir) = env::var_os("CARGO_MANIFEST_DIR") else {
        return true;
    };
    for ancestor in Path::new(&dir).ancestors() {
        let lock = ancestor.join("Cargo.lock");
        if let Ok(text) = fs::read_to_string(&lock) {
            println!("cargo::rerun-if-changed={}", lock.display());
            return candle_from_elsewhere(&text).unwrap_or(true);
        }
    }
    true
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rerun-if-env-changed=CHIME_CANDLE_FORK");
    println!("cargo::rustc-check-cfg=cfg(chime_fork)");
    let fork = fork_consumed();
    if fork {
        println!("cargo::rustc-cfg=chime_fork");
    }
    for var in [
        "CHIME_CANDLE_AOT",
        "CANDLE_METAL_AOT",
        "DEVELOPER_DIR",
        "SDKROOT",
        "PROFILE",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    // the crate is empty without the fork: nothing to compile ahead of time, no compiler to check
    // for
    if !fork || env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
        return;
    }
    let (kit, kernels) = (setting("CHIME_CANDLE_AOT"), setting("CANDLE_METAL_AOT"));
    if is_off(kit.as_ref()) || is_off(kernels.as_ref()) {
        return;
    }
    let asked = kit.as_deref() == Some("require") || kernels.as_deref() == Some("require");
    let release = env::var("PROFILE").as_deref() == Ok("release");
    if !(asked || release) {
        return;
    }
    // the SDKs that candle-metal-kernels compiles for (the other Apple targets are not compiled
    // ahead of time there either)
    let cfg = |name: &str| env::var(format!("CARGO_CFG_TARGET_{name}")).unwrap_or_default();
    let sdk = match (cfg("OS").as_str(), cfg("ABI").as_str()) {
        ("macos", _) => "macosx",
        ("ios", "sim") => "iphonesimulator",
        ("ios", _) => "iphoneos",
        _ => return,
    };
    for tool in ["metal", "metallib"] {
        let found = Command::new("xcrun")
            .args(["--sdk", sdk, "-f", tool])
            .output()
            .is_ok_and(|o| o.status.success());
        if !found {
            eprintln!(
                "error: chime-candle: this build (release profile, or CHIME_CANDLE_AOT / \
                 CANDLE_METAL_AOT = require) needs the Metal compiler to compile the GPU kernels \
                 ahead of time (`xcrun --sdk {sdk} -f {tool}` does not find it), or every process \
                 that uses the GPU compiles them when it first runs them: 3 to 6 s per engine, 6 \
                 to 12 s for a cold start.\n\nInstall Xcode's Metal toolchain (`xcodebuild \
                 -downloadComponent MetalToolchain`) and select Xcode (`xcode-select -s \
                 /Applications/Xcode.app/Contents/Developer`, or for one shell `export \
                 DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`), then `cargo clean -p \
                 candle-metal-kernels -p chime-candle` (cargo does not notice that a toolchain \
                 appeared).\nA build that does not need the kernels compiled (a measurement of \
                 something else) can say CHIME_CANDLE_AOT=off. See crates/candle/warmup/README.md."
            );
            exit(1);
        }
    }
}
