//! `CHIME_CANDLE_FUSION` decides where the residual add is fused, when it is set, on every GPU: the
//! blocks and the audio tower (which calls `linear_residual` directly) give the same answer, and a
//! request for no fusion is no fusion on a GPU with the neural accelerators either. Not set, the
//! accelerators decide (`ops::residual_fusion_allowed`).
//!
//! The variable is read once per process, so the test runs itself as a child for every setting, on
//! the CPU device and on the default device (a GPU where there is one), with the accelerators and,
//! on an Apple GPU, without them (`CANDLE_METAL_DISABLE_NAX=1`: what an M4 is).

#![allow(
    missing_docs,
    clippy::panic,
    clippy::print_stdout,
    clippy::unwrap_used,
    clippy::expect_used
)]

use std::process::Command;

use chime_candle::{
    device::{Device, default_device, is_gpu},
    ops::{FusionPolicy, has_accelerators, residual_fusion_allowed},
};

const CHILD: &str = "CHIME_FUSION_ENV_CHILD";

/// The child: prints, for the CPU and for the default device, whether the GPU has the accelerators
/// and whether the residual add is fused there.
#[test]
fn child_prints_where_the_residual_is_fused() {
    if std::env::var_os(CHILD).is_none() {
        return;
    }
    let mut devices = vec![("cpu", Device::Cpu)];
    let default = default_device();
    if is_gpu(&default) {
        devices.push(("gpu", default));
    }
    for (name, device) in &devices {
        println!(
            "FUSIONENV {name} accelerators={} residual={} policy_residual={}",
            has_accelerators(device),
            residual_fusion_allowed(device),
            FusionPolicy::default().residual
        );
    }
}

/// What a child prints: `(device, accelerators, residual allowed, residual of the policy)`.
fn answers(setting: Option<&str>, no_accelerators: bool) -> Vec<(String, bool, bool, bool)> {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_prints_where_the_residual_is_fused",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, "1");
    match setting {
        Some(v) => cmd.env("CHIME_CANDLE_FUSION", v),
        None => cmd.env_remove("CHIME_CANDLE_FUSION"),
    };
    if no_accelerators {
        cmd.env("CANDLE_METAL_DISABLE_NAX", "1");
    }
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(out.status.success(), "{setting:?}: {text}");
    let flag = |line: &str, key: &str| -> bool {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(key))
            .unwrap_or_else(|| panic!("{line}: no {key}"))
            == "true"
    };
    text.lines()
        .filter_map(|l| l.split_once("FUSIONENV "))
        .map(|(_, rest)| {
            (
                rest.split_whitespace().next().unwrap().to_string(),
                flag(rest, "accelerators="),
                flag(rest, "residual="),
                flag(rest, "policy_residual="),
            )
        })
        .collect()
}

#[test]
fn the_value_of_the_variable_decides_on_every_gpu() {
    for no_accelerators in [false, true] {
        // not set: the accelerators decide (the CPU has none), the policy fuses everything
        for (device, accelerators, residual, policy) in answers(None, no_accelerators) {
            assert_eq!(residual, accelerators, "{device}, not set");
            assert!(policy, "{device}: the policy defaults to every fusion");
        }
        // a request that names the residual fuses it everywhere, on the CPU device as well (the ops
        // are exact fallbacks there: the answer is the request's, the kernel is not run)
        for yes in [
            "1",
            "on",
            "true",
            "all",
            "",
            "residual",
            "gate_up,residual",
            " Residual ",
        ] {
            for (device, _, residual, policy) in answers(Some(yes), no_accelerators) {
                assert!(
                    residual && policy,
                    "{device}, {yes:?}: the residual is asked for"
                );
            }
        }
        // a request that does not name it fuses it nowhere: the accelerators do not override it
        for no in [
            "0",
            "off",
            "none",
            "false",
            "norm_linear,gate_up",
            "bogus",
            "one_row",
        ] {
            for (device, accelerators, residual, policy) in answers(Some(no), no_accelerators) {
                assert!(
                    !residual && !policy,
                    "{device} (accelerators {accelerators}), {no:?}: the residual is not asked for"
                );
            }
        }
    }
}
