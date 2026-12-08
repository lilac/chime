//! Build script of the kit: whether a release build for an Apple target can compile the Metal
//! kernels ahead of time.
//!
//! (The kit needs APIs that the crates.io release of candle does not have, `candle_nn::affine`, the
//! ragged attention, `rope_rows`, ... The repository vendors the fork that has them in
//! `vendor/candle` and patches crates.io with it in the root `Cargo.toml`, so this script has
//! nothing to decide about it: see `README.md` of this crate.)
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
//! stops the build with the steps to take if it is not: the equivalent, for this crate, of
//! `CANDLE_METAL_AOT=require`, which the `Makefile` and the workflows of the application can set
//! as well (the cargo calls of every crate that needs the kernels, not only of this one). Nothing
//! of the default (MLX) build compiles this crate in the release profile: the release builds of the
//! application, `cargo build --release -p chime-ffi` and `-p chime-cli`, do not have it in their
//! graph.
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
    env,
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

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    for var in [
        "CHIME_CANDLE_AOT",
        "CANDLE_METAL_AOT",
        "DEVELOPER_DIR",
        "SDKROOT",
        "PROFILE",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    if env::var("CARGO_CFG_TARGET_VENDOR").as_deref() != Ok("apple") {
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
