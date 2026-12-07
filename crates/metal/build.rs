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

    // Strictly target Metal 3.1 + macOS 14.0 deployment so the embedded library runs identically
    // across M1/M2/M3/M4/M5 and macOS 14/15/26 without `mlx.metallib` version drift.
    let status = Command::new("xcrun")
        .args([
            "metal",
            "-std=metal3.1",
            "-mmacosx-version-min=14.0",
            "-O2",
            "-ffast-math",
            "-c",
        ])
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

    let status = Command::new("xcrun")
        .arg("metallib")
        .arg(&air_path)
        .arg("-o")
        .arg(&metallib_path)
        .status()
        .expect("failed to execute xcrun metallib");
    assert!(status.success(), "xcrun metallib failed");
}
