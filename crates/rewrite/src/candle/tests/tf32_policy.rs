//! TF32 for the rewrite model (WS-TF32): the model computes in `f32`, so when it loads on a GPU
//! with the neural accelerators it asks the kit's policy (`chime_candle::tf32`) to run its
//! products of several rows there at the precision of TF32; every other GPU, the CPU and an
//! explicit `CANDLE_METAL_ALLOW_TF32` decide as the policy says. What is tested here:
//!
//! * the dtype of the model is the one of the table of the policy, which is what keeps the list of
//!   the f32 engines honest (a model that moved to `f16` would no longer need the switch, one that
//!   moved to `bf16` never reached the accelerators);
//! * a load asks exactly where the policy says it does (in this thread, so the other tests of the
//!   binary, which load the model as well, do not move the count), also a load that fails
//!   afterwards (the request is the first thing the load does and is not withdrawn: the count is
//!   per thread, the switch itself is looked at in a process of its own, after loads that fail at
//!   four different places), and before the warm-up pass of the load (`CHIME_CANDLE_WARMUP=1`) runs
//!   its first product;
//! * the bound of the logits that the other tests of the crate compare with is the tight one of
//!   `f32` wherever TF32 cannot apply (the CPU, a dense pack, a lane with
//!   `CANDLE_METAL_ALLOW_TF32=0` or `CANDLE_METAL_DISABLE_NAX=1`) and the loose one only where the
//!   policy may turn it on;
//! * in a process of its own the load turns the switch of the fork on (and leaves it off with
//!   `CANDLE_METAL_ALLOW_TF32=0`), and the logits of a tiny pack are TF32 numbers on a GPU with the
//!   accelerators and **bit for bit** the numbers of `f32` on a GPU without them (the kernel choice
//!   of an M4: `CANDLE_METAL_DISABLE_NAX=1`, or `CANDLE_METAL_NAX_FAIL_BUILD=1`: the accelerators
//!   fail to build).

use std::time::Duration;

use chime_candle::{
    device::{self, DType, Device},
    hostile::{self, Limits},
    ops::has_accelerators,
    tf32::{self, Engine},
};
use tempfile::tempdir;

use super::{
    F32_LOGIT_TOLERANCE, TF32_LOGIT_TOLERANCE, logit_tolerance,
    reference::{SPECS, ids, to_i32, write_tiny_pack},
    tiny_devices,
};
use crate::{
    ChatLm,
    candle::{lm::CandleChatLm, sample},
};

/// What the child is told: which environment it runs in is the parent's business, the child only
/// has to load.
const CHILD: &str = "CHIME_REWRITE_TF32_CHILD";

/// Whether `CANDLE_METAL_ALLOW_TF32` is set in the environment of this test.
fn environment_says_something() -> bool {
    std::env::var_os(tf32::ENV).is_some()
}

#[test]
fn the_rewrite_model_computes_in_the_dtype_of_the_tf32_table() {
    assert_eq!(
        crate::candle::lm::ACTIVATIONS,
        Engine::Rewrite.gpu_activations(),
        "the activations of the rewrite model changed: update `tf32::Engine::gpu_activations` and \
         `tf32::F32_ENGINES` (an f32 engine asks for TF32, an f16 one never does)"
    );
    assert_eq!(Engine::Rewrite.gpu_activations(), DType::F32);
    assert!(tf32::F32_ENGINES.contains(&Engine::Rewrite));
}

/// A load asks for TF32 once, when the device has the accelerators and the environment says
/// nothing; on the CPU, on a GPU without the accelerators and with a value in the environment it
/// asks nothing. (A mutant that drops the request fails here on a GPU with the accelerators.)
#[test]
fn a_load_asks_for_tf32_where_the_policy_says() {
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 1);
    // (where the accelerators fail to build, the first product of any test of this process may
    // take them out between the question and the load: the count is then 0 or 1)
    let failing = std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1");
    for device in tiny_devices() {
        let want = usize::from(has_accelerators(&device) && !environment_says_something());
        let before = tf32::requested_here(Engine::Rewrite);
        CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
        let asked = tf32::requested_here(Engine::Rewrite) - before;
        if failing {
            assert!(asked <= want, "{}: {asked} requests", device::name(&device));
        } else {
            assert_eq!(
                asked,
                want,
                "{}: the load asked {asked} times for TF32",
                device::name(&device)
            );
            if want == 1 {
                assert!(tf32::in_force(&device));
            }
        }
        // the engines that do not compute in f32 have no request to count
        assert_eq!(tf32::requested_here(Engine::Pinyin), 0);
        assert_eq!(tf32::requested_here(Engine::Voice), 0);
    }
}

/// A load that fails has asked all the same: the request is the first thing the load does and it
/// is not withdrawn when the load fails afterwards (`chime_candle::tf32` says why, and what the
/// switch does to the other users of the process). An empty directory is an `Err`, and the count of
/// requests is the one of a load that works. (A mutant that asks only for a load that succeeds, or
/// behind the reads of the weights, fails here on a GPU with the accelerators. The count is per
/// thread and does not see the switch: that a failed load does not withdraw it is
/// [`a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own`].)
#[test]
fn a_load_that_fails_has_asked_all_the_same() {
    let good = tempdir().unwrap();
    let cfg = write_tiny_pack(good.path(), SPECS[0], 1);
    let empty = tempdir().unwrap();
    let failing = std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1");
    for device in tiny_devices() {
        let want = usize::from(has_accelerators(&device) && !environment_says_something());
        let before = tf32::requested_here(Engine::Rewrite);
        assert!(
            CandleChatLm::load_on(empty.path(), &cfg, &device).is_err(),
            "{}: a directory without weights loaded",
            device::name(&device)
        );
        let asked = tf32::requested_here(Engine::Rewrite) - before;
        if failing {
            assert!(asked <= want, "{}: {asked} requests", device::name(&device));
        } else {
            assert_eq!(
                asked,
                want,
                "{}: the failed load asked {asked} times for TF32",
                device::name(&device)
            );
        }
    }
}

/// Set for the child of the warm-up test: it loads the tiny pack and nothing else.
const WARM_UP_CHILD: &str = "CHIME_REWRITE_TF32_WARM_UP_CHILD";

/// The child of [`the_warm_up_pass_of_the_load_already_computes_at_tf32`]: one load, with the
/// forward pass of the load switched on and the manifest pre-warm off by the parent.
#[test]
fn child_loads_the_model_with_its_warm_up_pass() {
    if hostile::child_value(WARM_UP_CHILD).is_none() {
        return;
    }
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 7);
    let device = device::default_device();
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
    drop(lm);
    eprintln!(
        "TF32WARMUP accelerators={} in_force={}",
        has_accelerators(&device),
        tf32::in_force(&device)
    );
}

/// The pipelines of the accelerators that compute `f32` products, in the recording of a process:
/// the lines of `AffineQuantizedNax` whose activations are `float` (the manifest format of
/// `CANDLE_METAL_RECORD_PIPELINES`).
fn f32_accelerator_pipelines(recording: &str) -> usize {
    recording
        .lines()
        .filter(|l| l.starts_with("AffineQuantizedNax\t") && l.contains("AFFINE_T float"))
        .count()
}

/// The request comes before the warm-up pass of the load (`CHIME_CANDLE_WARMUP=1`, a forward pass
/// of 64 tokens and decode steps at the end of the load): the pass already computes at TF32, so a
/// process that loads the model with the pass creates the pipelines of the accelerators for its
/// `f32` products. The manifest pre-warm is off, so every pipeline in the recording is made by
/// the pass; with `CANDLE_METAL_ALLOW_TF32=0` the pass creates none of them (the control that says
/// what the count measures). A mutant that moves the request behind the pass fails here, on a GPU
/// with the accelerators.
#[test]
fn the_warm_up_pass_of_the_load_already_computes_at_tf32() {
    let record = |tf32_value: Option<&str>| -> (bool, usize, String) {
        let dir = tempdir().unwrap();
        let file = dir.path().join("pipelines.txt");
        let run = hostile::run_test_env(
            "candle::tests::tf32_policy::child_loads_the_model_with_its_warm_up_pass",
            &[
                (WARM_UP_CHILD, Some("1")),
                (tf32::ENV, tf32_value),
                ("CHIME_CANDLE_WARMUP", Some("1")),
                ("CHIME_CANDLE_PREWARM", Some("0")),
                ("CANDLE_METAL_RECORD_PIPELINES", file.to_str()),
                ("CANDLE_METAL_DISABLE_NAX", None),
                ("CANDLE_METAL_NAX_FAIL_BUILD", None),
            ],
            Limits {
                rss_mib: 2048,
                time: Duration::from_secs(120),
            },
        );
        assert!(run.passed(), "{run}");
        let report = run
            .stderr
            .lines()
            .find_map(|l| l.strip_prefix("TF32WARMUP "))
            .unwrap_or_else(|| panic!("the child printed no report: {run}"));
        let accelerators = report.contains("accelerators=true");
        let recording = std::fs::read_to_string(&file).unwrap_or_default();
        (
            accelerators,
            f32_accelerator_pipelines(&recording),
            recording,
        )
    };
    let (accelerators, default, recording) = record(None);
    if !accelerators {
        eprintln!("SKIP: no accelerators on this machine");
        return;
    }
    let (_, off, _) = record(Some("0"));
    assert_eq!(off, 0, "the control: TF32 is off and the pass made some");
    assert!(
        default > 0,
        "the warm-up pass of the load did not compute at TF32: no pipeline of the accelerators \
         for f32 products was created by it (the request must come first in \
         `load_on`):\n{recording}"
    );
}

/// The child: loads a tiny pack on the default device and runs a prefill and three decode steps;
/// prints whether TF32 is in force before and after the load, and a hash of the logits.
#[test]
fn child_loads_the_model_and_prints_what_the_process_did() {
    if hostile::child_value(CHILD).is_none() {
        return;
    }
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 7);
    let device = device::default_device();
    let before = tf32::in_force(&device);
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &device).unwrap();
    let after = tf32::in_force(&device);
    let tokens = ids(&mut super::Rng::new(11), 14);
    let mut kv = lm.new_kv();
    let accelerators = has_accelerators(&device);
    let mut words = Vec::new();
    let mut logits = lm.forward_tokens(&to_i32(&tokens[..9]), &mut kv).unwrap();
    for at in 9..12 {
        words.extend(
            sample::host_logits(&logits)
                .unwrap()
                .iter()
                .map(|v| format!("{:08x}", v.to_bits())),
        );
        logits = lm.forward_tokens(&[tokens[at] as i32], &mut kv).unwrap();
    }
    eprintln!(
        "TF32REWRITE device={} accelerators={accelerators} in_force_before={before} \
         in_force_after={after} in_force_end={} logits={}",
        device::name(&device),
        tf32::in_force(&device),
        words.join(",")
    );
}

/// What a child printed.
#[allow(clippy::struct_excessive_bools)]
struct Child {
    accelerators: bool,
    in_force_before: bool,
    in_force_after: bool,
    in_force_end: bool,
    /// The logits of the prefill and of the three decode steps, as the bits of the values.
    logits: Vec<u32>,
}

impl std::fmt::Debug for Child {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Child")
            .field("accelerators", &self.accelerators)
            .field("in_force_before", &self.in_force_before)
            .field("in_force_after", &self.in_force_after)
            .field("in_force_end", &self.in_force_end)
            .field("logits", &format_args!("{} values", self.logits.len()))
            .finish()
    }
}

impl Child {
    /// The largest difference of the logits from `other`'s, and the largest logit.
    fn difference(&self, other: &Self) -> (f64, f64) {
        assert_eq!(self.logits.len(), other.logits.len());
        self.logits
            .iter()
            .zip(&other.logits)
            .fold((0.0_f64, 0.0_f64), |(diff, scale), (a, b)| {
                let (a, b) = (f64::from(f32::from_bits(*a)), f64::from(f32::from_bits(*b)));
                (diff.max((a - b).abs()), scale.max(a.abs()))
            })
    }
}

fn run_child(tf32_value: Option<&str>, no_accelerators: bool, fail_build: bool) -> Child {
    let run = hostile::run_test_env(
        "candle::tests::tf32_policy::child_loads_the_model_and_prints_what_the_process_did",
        &[
            (CHILD, Some("1")),
            (tf32::ENV, tf32_value),
            ("CANDLE_METAL_DISABLE_NAX", no_accelerators.then_some("1")),
            ("CANDLE_METAL_NAX_FAIL_BUILD", fail_build.then_some("1")),
        ],
        Limits {
            rss_mib: 2048,
            time: Duration::from_secs(120),
        },
    );
    assert!(run.passed(), "{run}");
    let line = run
        .stderr
        .lines()
        .find_map(|l| l.strip_prefix("TF32REWRITE "))
        .unwrap_or_else(|| panic!("the child printed no report: {run}"));
    let field = |key: &str| {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(&format!("{key}=")))
            .unwrap_or_else(|| panic!("no {key} in {line}"))
            .to_string()
    };
    Child {
        accelerators: field("accelerators") == "true",
        in_force_before: field("in_force_before") == "true",
        in_force_after: field("in_force_after") == "true",
        in_force_end: field("in_force_end") == "true",
        logits: field("logits")
            .split(',')
            .map(|w| u32::from_str_radix(w, 16).unwrap())
            .collect(),
    }
}

/// In a process that loads nothing else, the load of the model turns TF32 on where the policy
/// says (a GPU with the accelerators, the environment silent) and the prefill of the model is
/// then computed at TF32 precision: its logits are not those of `CANDLE_METAL_ALLOW_TF32=0`.
#[test]
fn the_load_turns_the_switch_on_in_a_process_of_its_own() {
    let default = run_child(None, false, false);
    assert!(!default.in_force_before, "{default:?}");
    assert_eq!(default.in_force_after, default.accelerators, "{default:?}");
    let off = run_child(Some("0"), false, false);
    assert!(!off.in_force_before && !off.in_force_after, "{off:?}");
    // the same model with and without the switch: the numbers differ where the products of the
    // prefill take the accelerators, and only there, by the error of TF32
    assert_eq!(
        default.logits != off.logits,
        default.accelerators,
        "default {default:?}, TF32 off {off:?}"
    );
    let (diff, scale) = default.difference(&off);
    assert!(
        diff <= 4e-3 * (1.0 + scale),
        "TF32 moved the logits by {diff} (scale {scale})"
    );
    // an explicit `1` has it on from the start, and the load changes nothing
    let on = run_child(Some("1"), false, false);
    assert_eq!(on.in_force_before, on.accelerators, "{on:?}");
    assert_eq!(on.in_force_after, on.accelerators, "{on:?}");
    assert_eq!(on.logits, default.logits, "{on:?} {default:?}");
}

/// On a GPU without the accelerators (their kernels switched off: what an M1 to M4 does) the
/// model computes exactly as it did before the request existed: the logits are bit for bit those
/// of a process where TF32 is forbidden, and the policy has nothing to ask.
#[test]
fn without_the_accelerators_the_model_computes_exactly_as_before() {
    let default = run_child(None, true, false);
    let off = run_child(Some("0"), true, false);
    assert!(
        !default.accelerators && !default.in_force_end,
        "{default:?}"
    );
    assert_eq!(
        default.logits, off.logits,
        "the request changed the numbers of a GPU without the accelerators: {default:?} {off:?}"
    );
}

/// Where the kernels of the accelerators fail to build (`CANDLE_METAL_NAX_FAIL_BUILD=1`: a system
/// that looks able to run them and is not) the model asks, because nothing says it cannot; its
/// first product that the accelerators would take falls back to the kernels of the other GPUs, and
/// from then on the process has no accelerators (the fork's rule, the same for every engine). The
/// answers are those of `f32`: within the rounding of `f32` of the process that forbids TF32 (the
/// fallback runs the composed code, which rounds the fused products' sums once more), nowhere near
/// the error of TF32.
#[test]
fn where_the_accelerators_fail_to_build_the_model_falls_back_to_the_precision_of_f32() {
    let default = run_child(None, false, true);
    let off = run_child(Some("0"), false, true);
    if !default.accelerators {
        return; // no accelerators on this machine: nothing fails to build
    }
    assert!(default.in_force_after, "the model did not ask: {default:?}");
    assert!(
        !default.in_force_end,
        "the accelerators did not fall out: {default:?}"
    );
    let (diff, scale) = default.difference(&off);
    assert!(
        diff <= 2e-5 * (1.0 + scale),
        "the fallback is not the precision of f32: moved by {diff} (scale {scale})"
    );
}

/// Set for the child of [`a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own`].
const FAILED_CHILD: &str = "CHIME_REWRITE_TF32_FAILED_CHILD";

/// How many loads that fail the child makes (below).
const FAILING_LOADS: usize = 4;

/// The child: makes loads that fail at four different places and prints whether TF32 is in force
/// before the first and after each one: a configuration with a size of zero (the load stops before
/// it looks at the pack), a directory without weights, a weights file that is not a safetensors
/// file (it stops inside the loader), and a pack whose embedding disagrees with the configuration
/// (it stops after the weights were read and the embedding was built).
#[test]
fn child_fails_to_load_the_model_and_prints_what_the_process_did() {
    if hostile::child_value(FAILED_CHILD).is_none() {
        return;
    }
    let good = tempdir().unwrap();
    let cfg = write_tiny_pack(good.path(), SPECS[0], 7);
    let empty = tempdir().unwrap();
    let garbage = tempdir().unwrap();
    std::fs::write(
        garbage.path().join("model.safetensors"),
        b"this is not a safetensors file",
    )
    .unwrap();
    let mut zero = cfg.clone();
    zero.hidden_size = 0;
    let mut wide = cfg.clone();
    wide.vocab_size += 1;
    let device = device::default_device();
    let accelerators = has_accelerators(&device);
    let before = tf32::in_force(&device);
    let mut after = Vec::new();
    for (label, dir, config) in [
        ("a size of zero", good.path(), &zero),
        ("a directory without weights", empty.path(), &cfg),
        ("a weights file that is not one", garbage.path(), &cfg),
        ("an embedding of another size", good.path(), &wide),
    ] {
        assert!(
            CandleChatLm::load_on(dir, config, &device).is_err(),
            "the load with {label} worked"
        );
        after.push(tf32::in_force(&device).to_string());
    }
    eprintln!(
        "TF32REWRITEFAILED accelerators={accelerators} in_force_before={before} in_force_after={}",
        after.join(",")
    );
}

/// What the child of the failed loads printed.
#[derive(Debug)]
struct FailedChild {
    accelerators: bool,
    in_force_before: bool,
    /// After each of the failed loads.
    in_force_after: Vec<bool>,
}

fn run_failed_child(tf32_value: Option<&str>) -> FailedChild {
    let run = hostile::run_test_env(
        "candle::tests::tf32_policy::child_fails_to_load_the_model_and_prints_what_the_process_did",
        &[
            (FAILED_CHILD, Some("1")),
            (tf32::ENV, tf32_value),
            ("CANDLE_METAL_DISABLE_NAX", None),
            ("CANDLE_METAL_NAX_FAIL_BUILD", None),
        ],
        Limits {
            rss_mib: 2048,
            time: Duration::from_secs(120),
        },
    );
    assert!(run.passed(), "{run}");
    let line = run
        .stderr
        .lines()
        .find_map(|l| l.strip_prefix("TF32REWRITEFAILED "))
        .unwrap_or_else(|| panic!("the child printed no report: {run}"));
    let field = |key: &str| {
        line.split_whitespace()
            .find_map(|w| w.strip_prefix(&format!("{key}=")))
            .unwrap_or_else(|| panic!("no {key} in {line}"))
            .to_string()
    };
    FailedChild {
        accelerators: field("accelerators") == "true",
        in_force_before: field("in_force_before") == "true",
        in_force_after: field("in_force_after")
            .split(',')
            .map(|w| w == "true")
            .collect(),
    }
}

/// A load that fails has asked all the same and the request is NOT withdrawn: in a process of its
/// own TF32 is in force after every failed load, the ones that stop before the pack is looked at
/// and the one that stops after the weights were read (the policy decided "documented and pinned,
/// not withdrawn", `chime_candle::tf32`). The count of requests of
/// [`a_load_that_fails_has_asked_all_the_same`] is per thread and cannot see the switch itself: a
/// mutant that withdraws it on the error paths of `CandleChatLm::load_on`
/// (`set_allow_tf32(None)`) passes that test and fails this one, on a GPU with the accelerators.
/// The control is `CANDLE_METAL_ALLOW_TF32=0`, where the loads ask nothing and it is never in
/// force.
#[test]
fn a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own() {
    let default = run_failed_child(None);
    assert_eq!(default.in_force_after.len(), FAILING_LOADS, "{default:?}");
    assert!(!default.in_force_before, "{default:?}");
    assert!(
        default
            .in_force_after
            .iter()
            .all(|in_force| *in_force == default.accelerators),
        "a failed load did not leave TF32 in force (or the load of a GPU without the accelerators \
         turned it on): {default:?}"
    );
    let off = run_failed_child(Some("0"));
    assert_eq!(off.in_force_after.len(), FAILING_LOADS, "{off:?}");
    assert!(
        !off.in_force_before && off.in_force_after.iter().all(|in_force| !in_force),
        "TF32 is forbidden and was in force: {off:?}"
    );
}

/// Whether `CANDLE_METAL_ALLOW_TF32` of this process has a value that the fork reads as off (set,
/// and not `true`, `t`, `yes`, `y` or `1`, in lower case): TF32 is forbidden for the process.
fn lane_forbids_tf32() -> bool {
    std::env::var_os(tf32::ENV).is_some_and(|v| !matches!(v.to_str(), Some(v) if on(v)))
}

/// Whether `CANDLE_METAL_DISABLE_NAX` of this process switches the accelerators off (the fork
/// reads the same five values as "on").
fn lane_disables_the_accelerators() -> bool {
    std::env::var_os("CANDLE_METAL_DISABLE_NAX")
        .is_some_and(|v| matches!(v.to_str(), Some(v) if on(v)))
}

/// The values that the fork reads as true in a boolean variable.
fn on(value: &str) -> bool {
    matches!(value, "true" | "t" | "yes" | "y" | "1")
}

/// The README of the kit says that the `CANDLE_METAL_ALLOW_TF32=0` and `CANDLE_METAL_DISABLE_NAX=1`
/// lanes keep the tight bounds alive: the bound of the logits that the tests of this crate compare
/// with (`logit_tolerance`, by `tf32::may_apply`) is the tight bound of `f32` where TF32 cannot
/// apply, and the loose one of TF32 only where it may. The expectation is computed from the
/// environment of THIS process (the lane's), not from `may_apply`: a mutant of `may_apply` that
/// ignores the environment, or a bound that is loose everywhere, fails here in the lanes it is
/// about, and the CPU and the dense packs fail it in every lane.
#[test]
fn the_tight_bound_is_selected_where_tf32_cannot_apply() {
    assert_eq!(
        logit_tolerance(&Device::Cpu, true),
        F32_LOGIT_TOLERANCE,
        "the CPU has no accelerators"
    );
    // (a build that fails takes the accelerators out at the first product that needs them, on
    // whichever thread gets there first: the two questions below could see different answers)
    let failing = std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1");
    for device in tiny_devices() {
        let name = device::name(&device);
        assert_eq!(
            logit_tolerance(&device, false),
            F32_LOGIT_TOLERANCE,
            "a dense pack has no product that TF32 reaches ({name})"
        );
        if failing {
            continue;
        }
        let may_apply =
            has_accelerators(&device) && !lane_forbids_tf32() && !lane_disables_the_accelerators();
        let want = if may_apply {
            TF32_LOGIT_TOLERANCE
        } else {
            F32_LOGIT_TOLERANCE
        };
        assert_eq!(
            logit_tolerance(&device, true),
            want,
            "{name}: accelerators {}, TF32 forbidden {}, accelerators switched off {}",
            has_accelerators(&device),
            lane_forbids_tf32(),
            lane_disables_the_accelerators()
        );
    }
}

/// The bounds themselves. The test above compares `logit_tolerance` with the two named constants,
/// so a constant that drifted (the tight bound loosened to the value of the loose one, say) would
/// pass it: the tight bound is the documented 5e-4 at most and the loose one is looser.
#[test]
fn the_tight_bound_is_tight_and_the_loose_one_is_looser() {
    assert!(
        std::hint::black_box(F32_LOGIT_TOLERANCE) <= 5e-4,
        "{F32_LOGIT_TOLERANCE}: the lanes that keep the tight bound alive hold the logits to 5e-4"
    );
    assert!(
        std::hint::black_box(TF32_LOGIT_TOLERANCE) > F32_LOGIT_TOLERANCE,
        "{TF32_LOGIT_TOLERANCE} against {F32_LOGIT_TOLERANCE}"
    );
}

/// The CPU is not asked: a CPU load (the product's `set_cpu_mode`) leaves the switch alone.
#[test]
fn a_cpu_load_does_not_ask() {
    let dir = tempdir().unwrap();
    let cfg = write_tiny_pack(dir.path(), SPECS[0], 1);
    let before = tf32::requested_here(Engine::Rewrite);
    let lm = CandleChatLm::load_on(dir.path(), &cfg, &Device::Cpu).unwrap();
    assert_eq!(tf32::requested_here(Engine::Rewrite), before);
    drop(lm);
}

/// Set for the child of `tf32_against_f32_on_the_real_packs`: the directory it writes to.
const DUMP: &str = "CHIME_REWRITE_TF32_DUMP";

/// The child of the report: loads the two real packs (with and without the rewrite `LoRA`) on the
/// default device and, for every dumped prompt, writes the logits of the prefill and the greedy
/// decode (token and margin between the two largest logits of every step, 160 steps at most). The
/// environment of the process (`CANDLE_METAL_ALLOW_TF32`) says which precision it ran at.
#[test]
fn child_dumps_the_first_logits_and_the_greedy_rewrites() {
    let Some(dir) = hostile::child_value(DUMP) else {
        return;
    };
    let dir = std::path::PathBuf::from(dir);
    let golden = super::voice_golden_dir().unwrap();
    for variant in ["lora", "nolora"] {
        let pack = super::model_pack(&golden, &format!("rewrite-run-{variant}")).unwrap();
        let cfg: crate::Qwen3Config =
            serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
        let lm = CandleChatLm::load_on(&pack, &cfg, &device::default_device()).unwrap();
        let tokenizer = crate::RewriteTokenizer::load_dir(&pack, &cfg).unwrap();
        for case in super::golden::golden_cases(&golden, variant) {
            let mut kv = lm.new_kv();
            let mut logits = lm.forward_tokens(&case.prompt_ids, &mut kv).unwrap();
            let first: Vec<u8> = sample::host_logits(&logits)
                .unwrap()
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect();
            std::fs::write(dir.join(format!("{variant}.{}.first", case.name)), first).unwrap();
            let mut lines = Vec::new();
            let mut rng = 0u64;
            for step in 0..160 {
                let row = sample::host_logits(&logits).unwrap();
                let (mut best, mut second) = (f32::MIN, f32::MIN);
                for &v in &row {
                    if v > best {
                        second = best;
                        best = v;
                    } else if v > second {
                        second = v;
                    }
                }
                let token = lm
                    .sample_next(&logits, &crate::SamplingConfig::greedy(), &mut rng)
                    .unwrap();
                lines.push(format!("{step} {token} {}", best - second));
                if tokenizer.is_eos(token) {
                    break;
                }
                logits = lm
                    .forward_tokens(&[i32::try_from(token).unwrap()], &mut kv)
                    .unwrap();
            }
            std::fs::write(
                dir.join(format!("{variant}.{}.greedy", case.name)),
                lines.join("\n"),
            )
            .unwrap();
        }
    }
}

/// The numerics of TF32 against `f32` for the rewrite model on the real packs (the report of the
/// decision to turn TF32 on for it): two child processes, `CANDLE_METAL_ALLOW_TF32=0` and `=1`,
/// run the dumped prompts of both variants; the logits of the prefill are compared (rms and largest
/// difference as a fraction of the rms and of the largest `f32` logit, the slope of the TF32 values
/// on the `f32` ones: 1 is no bias) and so are the greedy decodes (the first step at which the two
/// differ, with the margin between the two largest logits of each run there, and the near ties of
/// the `f32` decode: the steps whose margin is below 0.1, which are where a different rounding
/// could turn the choice). Needs the fixtures and a GPU with the neural accelerators (without them
/// the two runs are the same bits); the children run with the accelerators on whatever
/// `CANDLE_METAL_DISABLE_NAX` and `CANDLE_METAL_NAX_FAIL_BUILD` say here (the other environment,
/// `CANDLE_METAL_POISON` included, is inherited). Prints; it asserts only that the children ran
/// and that the decoded tokens of every prompt are the same:
///
/// ```text
/// CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-rewrite --no-default-features --features candle \
///   --lib candle::tests::tf32_policy::tf32_against_f32_on_the_real_packs -- --ignored --nocapture
/// ```
#[test]
#[ignore = "measurement: prints the numerics of TF32 against f32 on the real packs"]
fn tf32_against_f32_on_the_real_packs() {
    let Some(golden) = super::voice_golden_dir() else {
        return;
    };
    for variant in ["lora", "nolora"] {
        if super::model_pack(&golden, &format!("rewrite-run-{variant}")).is_none() {
            return;
        }
    }
    let run = |tf32: &str| -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("chime-rewrite-tf32-{}-{tf32}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let run = hostile::run_test_env(
            "candle::tests::tf32_policy::child_dumps_the_first_logits_and_the_greedy_rewrites",
            &[
                (DUMP, Some(dir.to_str().unwrap())),
                (tf32::ENV, Some(tf32)),
                ("CANDLE_METAL_DISABLE_NAX", None),
                ("CANDLE_METAL_NAX_FAIL_BUILD", None),
            ],
            Limits {
                rss_mib: 6 * 1024,
                time: Duration::from_mins(15),
            },
        );
        assert!(run.passed(), "{run}");
        dir
    };
    let (exact_dir, tf32_dir) = (run("0"), run("1"));
    let read = |dir: &std::path::Path, name: &str| -> Vec<f32> {
        let bytes = std::fs::read(dir.join(name)).unwrap();
        bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|c| f32::from_le_bytes(*c))
            .collect()
    };
    let greedy = |dir: &std::path::Path, name: &str| -> Vec<(u32, f32)> {
        std::fs::read_to_string(dir.join(name))
            .unwrap()
            .lines()
            .map(|l| {
                let mut w = l.split_whitespace().skip(1);
                (
                    w.next().unwrap().parse().unwrap(),
                    w.next().unwrap().parse().unwrap(),
                )
            })
            .collect()
    };
    eprintln!(
        "{:<28}{:>8}{:>14}{:>10}{:>10}{:>10}{:>10}  greedy (steps; near ties below 0.1 of the f32 \
         run)",
        "prefill logits", "values", "rms diff/rms", "max/rms", "max/max", "max abs", "slope"
    );
    let mut different_tokens = Vec::new();
    for variant in ["lora", "nolora"] {
        for case in super::golden::golden_cases(&golden, variant) {
            let key = format!("{variant}.{}", case.name);
            let (a, b) = (
                read(&exact_dir, &format!("{key}.first")),
                read(&tf32_dir, &format!("{key}.first")),
            );
            let (mut sq_diff, mut sq, mut dot, mut max_diff, mut max) =
                (0f64, 0f64, 0f64, 0f64, 0f64);
            for (x, y) in a.iter().zip(&b) {
                let (x, y) = (f64::from(*x), f64::from(*y));
                sq_diff += (x - y).powi(2);
                sq += x * x;
                dot += x * y;
                max_diff = max_diff.max((x - y).abs());
                max = max.max(x.abs());
            }
            let n = a.len() as f64;
            let rms = (sq / n).sqrt();
            let (ga, gb) = (
                greedy(&exact_dir, &format!("{key}.greedy")),
                greedy(&tf32_dir, &format!("{key}.greedy")),
            );
            let first_difference = ga.iter().zip(&gb).position(|(x, y)| x.0 != y.0);
            let near_ties = ga.iter().filter(|(_, margin)| *margin < 0.1).count();
            let smallest = ga.iter().fold(f32::MAX, |m, (_, margin)| m.min(*margin));
            eprintln!(
                "{key:<28}{:>8}{:>14.2e}{:>10.2e}{:>10.2e}{:>10.4}{:>10.5}  {} steps, {} near \
                 ties (smallest margin {smallest:.3}), {}",
                a.len(),
                (sq_diff / n).sqrt() / rms,
                max_diff / rms,
                max_diff / max,
                max_diff,
                dot / sq,
                ga.len(),
                near_ties,
                first_difference.map_or_else(
                    || "tokens equal".to_string(),
                    |s| format!(
                        "FIRST DIFFERENCE at step {s}: f32 {} (margin {:.4}), TF32 {} (margin \
                         {:.4})",
                        ga[s].0, ga[s].1, gb[s].0, gb[s].1
                    )
                )
            );
            if first_difference.is_some() || ga.len() != gb.len() {
                different_tokens.push(key);
            }
        }
    }
    for dir in [&exact_dir, &tf32_dir] {
        let _ = std::fs::remove_dir_all(dir);
    }
    assert!(
        different_tokens.is_empty(),
        "the greedy tokens of TF32 and of f32 differ for {different_tokens:?}"
    );
}
