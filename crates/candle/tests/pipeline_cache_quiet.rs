//! A directory for the file of compiled pipelines that cannot be used (a caches directory that is
//! read-only or sandboxed, a path that is not a directory) is not an error of the program: the
//! pipelines are compiled as usual and nothing is printed, as before the file was read on a thread
//! of its own. The reason is printed when `CANDLE_METAL_LOG_COMPILE` asks the kernels to say what
//! they compile. (The fork's `enable_pipeline_cache_in_background` prints it always: the kit opens
//! the file itself, `device::enable_pipeline_cache`.)
//!
//! The cache is enabled once per process, so the test runs itself as a child for every case.

#![cfg(target_vendor = "apple")]
#![allow(
    missing_docs,
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used
)]

use std::process::Command;

use chime_candle::device::{DType, Tensor, default_device, enable_pipeline_cache, is_gpu};

const CHILD: &str = "CHIME_PIPELINE_CACHE_QUIET_CHILD";
const SAID: &str = "no pipeline cache";

/// The child: enables the cache as an engine does when it loads, then runs a kernel (a pipeline
/// that is created waits for the cache to be open or to have failed).
#[test]
fn child_enables_the_cache_and_runs_a_kernel() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    enable_pipeline_cache();
    let device = default_device();
    if !is_gpu(&device) {
        println!("CACHEQUIET no gpu");
        return;
    }
    let x = Tensor::ones(16, DType::F32, &device).unwrap();
    let sum = (x * 3.0)
        .unwrap()
        .sum_all()
        .unwrap()
        .to_scalar::<f32>()
        .unwrap();
    assert!((sum - 48.0).abs() < 1e-6, "{sum}");
    println!("CACHEQUIET done");
}

/// `(ran on a GPU, stderr of the child)` for the directory `dir` and the compile log on or off.
fn child(dir: &str, log: bool) -> (bool, String) {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_enables_the_cache_and_runs_a_kernel",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1")
    .env("CHIME_CANDLE_PIPELINE_CACHE_DIR", dir)
    .env_remove("CANDLE_METAL_PIPELINE_CACHE");
    // The kit leaves the file of pipelines alone under Metal's validation layers (`device.rs`,
    // `apply_pipeline_cache`): the child runs without them, whatever the environment of the run
    // says (this test runs in the validation-layer legs of the matrix too).
    for layer in [
        "MTL_DEBUG_LAYER",
        "MTL_SHADER_VALIDATION",
        "METAL_DEVICE_WRAPPER_TYPE",
    ] {
        cmd.env_remove(layer);
    }
    if log {
        cmd.env("CANDLE_METAL_LOG_COMPILE", "1");
    } else {
        cmd.env_remove("CANDLE_METAL_LOG_COMPILE");
    }
    let out = cmd.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    assert!(out.status.success(), "{dir}: {stdout}\n{stderr}");
    (stdout.contains("CACHEQUIET done"), stderr)
}

#[test]
fn an_unusable_directory_for_the_file_of_pipelines_is_silent_unless_the_compile_log_is_on() {
    // below a file: the directory cannot be created
    let (gpu, quiet) = child("/dev/null/nope", false);
    if !gpu {
        eprintln!("SKIP: no GPU");
        return;
    }
    assert!(
        !quiet.contains(SAID),
        "an unusable directory printed a line: {quiet}"
    );
    let (_, logged) = child("/dev/null/nope", true);
    assert!(
        logged.contains(SAID),
        "the compile log does not say why there is no file of pipelines: {logged}"
    );
    // a usable one never says it
    let dir = std::env::temp_dir().join(format!("chime-candle-cache-quiet-{}", std::process::id()));
    for log in [false, true] {
        let (_, said) = child(dir.to_str().unwrap(), log);
        assert!(
            !said.contains(SAID),
            "a usable directory printed it: {said}"
        );
    }
    let _ = std::fs::remove_dir_all(&dir);
}
