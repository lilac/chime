//! AOT-compiles Chime's macOS 14.0+ portable Metal 3.1 compute shaders into an embedded
//! `.metallib` (`clade:RFC-66`).
#![allow(clippy::expect_used, clippy::panic)]

use std::{env, path::PathBuf, process::Command};

fn main() {
    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let shader = manifest_dir.join("shaders/chime_metal31.metal");
    println!("cargo:rerun-if-changed={}", shader.display());

    let air_path = out_dir.join("chime_metal31.air");
    let metallib_path = out_dir.join("chime_metal31.metallib");

    // Strictly target Metal 3.1 + macOS 14.0 (or iOS 17.0 when cross-compiling for iOS) so the
    // embedded AOT library runs identically across M1–M5 and Apple mobile GPUs without external
    // `.metallib` runtime dependencies.
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_else(|_| "macos".to_owned());
    let mut metal_cmd = Command::new("xcrun");
    if target_os == "ios" {
        metal_cmd.args([
            "-sdk",
            "iphoneos",
            "metal",
            "-std=metal3.1",
            "-mios-version-min=17.0",
            "-O2",
            "-ffast-math",
            "-c",
        ]);
    } else {
        metal_cmd.args([
            "metal",
            "-std=metal3.1",
            "-mmacosx-version-min=14.0",
            "-O2",
            "-ffast-math",
            "-c",
        ]);
    }
    let status = metal_cmd
        .arg(&shader)
        .arg("-o")
        .arg(&air_path)
        .status()
        .expect("failed to execute xcrun metal");
    assert!(
        status.success(),
        "xcrun metal failed compiling {}",
        shader.display()
    );

    let mut lib_cmd = Command::new("xcrun");
    if target_os == "ios" {
        lib_cmd.args(["-sdk", "iphoneos"]);
    }
    let status = lib_cmd
        .arg("metallib")
        .arg(&air_path)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to execute xcrun metallib");
    assert!(status.success(), "xcrun metallib failed");
}
