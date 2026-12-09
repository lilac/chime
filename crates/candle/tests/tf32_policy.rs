//! The policy of TF32 for the engines that compute in `f32` (`chime_candle::tf32`), end to end.
//!
//! The switch of the fork is a property of the **process** and the policy never withdraws it, so
//! every case below runs in a child process of its own (this test binary started again on one
//! test), with the environment of the case: `CANDLE_METAL_ALLOW_TF32` unset, `0`, `1` and a few
//! other values, `CANDLE_METAL_DISABLE_NAX=1` (a GPU without the accelerators, as far as the kernel
//! choice goes) and `CANDLE_METAL_NAX_FAIL_BUILD=1` (their kernels do not build). A child pretends
//! to be an engine: it asks the policy as the engine would, and it runs a set of products before
//! and after, hashing the results:
//!
//! * the products that TF32 can change are the **quantized** products of **`f32`** activations of
//!   **four or more rows** (the kernels for the accelerators: `NAX_MIN_ROWS` of the fork); after
//!   the request of an f32 engine on a GPU with the accelerators exactly those change, and their
//!   error against an exact `f64` product goes from about 1e-6 to about 1e-3 of the largest value;
//! * the products of one to three rows, of `f16` and `bf16` activations (the products of the Pinyin
//!   and voice engines; the voice worker of the app hosts the voice engine and the f32 tagger in
//!   one process) and the dense products are **bit for bit** what they were: asking changes nothing
//!   for the other engines;
//! * where the policy does not ask (an f16 engine, an `f32` engine that loads a `bf16` model, the
//!   CPU, a GPU without the accelerators, an explicit value of the variable) nothing changes at
//!   all, whatever the value says in the other direction (`1` turns it on for everybody, and then
//!   the request has nothing left to change);
//! * where the accelerators fail to build, the engine asks (the system looked able to), the first
//!   product that needs them falls back to the kernels of the other GPUs, and the results are those
//!   of `f32`.
//!
//! Also here: a scan of the sources that fails when the switch of the fork is turned on anywhere
//! but in `crates/candle/src/tf32.rs`, or when a call of the policy appears that is not the one
//! of the rewrite model or of the edit tagger.
//!
//! The expectations follow what the child reports about its GPU (`accelerators=`), so the tests
//! also pass, with the weaker expectations of "nothing changes", on a Mac without the
//! accelerators, on a CPU-only host and on Linux.

#![allow(
    missing_docs,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]

mod common;

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    process::Command,
};

use candle_nn::affine::AffineQTensor;
use chime_candle::{
    device::{DType, Device, Tensor, default_device},
    ops::has_accelerators,
    tf32::{self, Engine},
};
use common::{decode_4bit, exact_product, host, relative_error, slope};

/// Set for the child: what it pretends to be (`rewrite`, `tagger`, `pinyin`, `voice`,
/// `rewrite-bf16`, `rewrite-cpu`).
const CHILD: &str = "CHIME_TF32_POLICY_CHILD";
/// Set for the child: ask first and run the products once (the order of a load: the request comes
/// before the first product; the only meaningful order when the accelerators fail to build, where
/// the first product of any kind takes them out).
const ASK_FIRST: &str = "CHIME_TF32_POLICY_ASK_FIRST";

/// The products of a child: name, quantized or dense, activation dtype, rows.
#[derive(Clone, Copy)]
struct Case {
    name: &'static str,
    quantized: bool,
    dtype: DType,
    rows: usize,
}

const fn case(name: &'static str, quantized: bool, dtype: DType, rows: usize) -> Case {
    Case {
        name,
        quantized,
        dtype,
        rows,
    }
}

/// What the engines run (the shapes are those of a small layer, the formats those of the packs:
/// 4 bit, group 64, `f16` scales under `f16` activations, `bf16` scales under the others).
const CASES: [Case; 12] = [
    case("q4_f16_r8", true, DType::F16, 8),
    case("q4_f16_r64", true, DType::F16, 64),
    case("q4_bf16_r8", true, DType::BF16, 8),
    case("q4_f32_r1", true, DType::F32, 1),
    case("q4_f32_r3", true, DType::F32, 3),
    case("q4_f32_r4", true, DType::F32, 4),
    case("q4_f32_r8", true, DType::F32, 8),
    case("q4_f32_r64", true, DType::F32, 64),
    case("q4_f32_r300", true, DType::F32, 300),
    case("dense_f32_r64", false, DType::F32, 64),
    case("dense_f16_r64", false, DType::F16, 64),
    case("dense_bf16_r64", false, DType::BF16, 64),
];

/// The products that TF32 changes: quantized, `f32`, four rows or more (sorted: the order of
/// [`Report::changed`]).
const CHANGED_BY_TF32: [&str; 4] = ["q4_f32_r300", "q4_f32_r4", "q4_f32_r64", "q4_f32_r8"];

const N: usize = 512;
const K: usize = 1024;

/// FNV-1a of the bits of the values.
fn hash(values: &[f32]) -> u64 {
    values.iter().fold(0xcbf2_9ce4_8422_2325_u64, |h, v| {
        (h ^ u64::from(v.to_bits())).wrapping_mul(0x0100_0000_01b3)
    })
}

/// The weights and activations of the cases, made once per child so that the runs before and
/// after the request see the same numbers.
struct Products {
    device: Device,
    /// `(weights, decoded)` per scale type: `f16` scales (under `f16` activations) and `bf16`.
    quantized: BTreeMap<&'static str, (AffineQTensor, Vec<f32>)>,
    /// Dense weights `[N, K]` per dtype name.
    dense: BTreeMap<&'static str, Tensor>,
    /// Activations per case.
    inputs: Vec<Tensor>,
}

impl Products {
    fn new(device: &Device) -> Self {
        let w = Tensor::randn(0f32, 1f32, (N, K), &Device::Cpu).unwrap();
        let mut quantized = BTreeMap::new();
        for (key, scales) in [("f16", DType::F16), ("bf16", DType::BF16)] {
            let q = AffineQTensor::quantize(&w.to_dtype(scales).unwrap(), 4, 64).unwrap();
            let q = AffineQTensor::new(
                q.weight().to_device(device).unwrap(),
                q.scales().to_device(device).unwrap(),
                q.biases().to_device(device).unwrap(),
                4,
                64,
            )
            .unwrap();
            let decoded = decode_4bit(&q);
            quantized.insert(key, (q, decoded));
        }
        let mut dense = BTreeMap::new();
        for (key, dtype) in [
            ("f32", DType::F32),
            ("f16", DType::F16),
            ("bf16", DType::BF16),
        ] {
            if let Ok(t) = w.to_dtype(dtype).and_then(|t| t.to_device(device)) {
                dense.insert(key, t);
            }
        }
        let inputs = CASES
            .iter()
            .map(|c| {
                Tensor::randn(0f32, 1f32, (c.rows, K), &Device::Cpu)
                    .unwrap()
                    .to_dtype(c.dtype)
                    .unwrap()
                    .to_device(device)
                    .unwrap()
            })
            .collect();
        Self {
            device: device.clone(),
            quantized,
            dense,
            inputs,
        }
    }

    /// Runs every case: `(hash of the result, error and slope against the exact product when it is
    /// an `f32` quantized one)`; `None` for a product that the device cannot run (half precision on
    /// the CPU).
    fn run(&self) -> Vec<Option<Measured>> {
        CASES
            .iter()
            .zip(&self.inputs)
            .map(|(c, x)| {
                let key = match c.dtype {
                    DType::F16 => "f16",
                    DType::BF16 => "bf16",
                    _ => "f32",
                };
                let out = if c.quantized {
                    let (q, _) =
                        &self.quantized[if c.dtype == DType::F16 { "f16" } else { "bf16" }];
                    q.matmul_t(x).ok()?
                } else {
                    let w = self.dense.get(key)?;
                    x.matmul(&w.t().unwrap()).ok()?
                };
                let values = host(&out);
                let exact = (c.quantized && c.dtype == DType::F32).then(|| {
                    let (_, decoded) = &self.quantized["bf16"];
                    let want = exact_product(&host(x), decoded, (c.rows, N, K));
                    (relative_error(&values, &want), slope(&values, &want))
                });
                Some((hash(&values), exact.map(|e| e.0), exact.map(|e| e.1)))
            })
            .collect()
    }
}

/// The child: pretends to be an engine, asks the policy, runs the products, prints what happened.
#[test]
fn child_asks_the_policy_and_runs_the_products() {
    let Ok(kind) = std::env::var(CHILD) else {
        return;
    };
    let ask_first = std::env::var_os(ASK_FIRST).is_some();
    let (engine, dtype, cpu) = match kind.as_str() {
        "rewrite" => (Engine::Rewrite, DType::F32, false),
        "tagger" => (Engine::Tagger, DType::F32, false),
        "pinyin" => (Engine::Pinyin, DType::F16, false),
        "voice" => (Engine::Voice, DType::F16, false),
        "rewrite-bf16" => (Engine::Rewrite, DType::BF16, false),
        "rewrite-cpu" => (Engine::Rewrite, DType::F32, true),
        other => panic!("no such child: {other}"),
    };
    let device = if cpu { Device::Cpu } else { default_device() };
    let products = Products::new(&device);
    let accelerators = has_accelerators(&device);
    let before = if ask_first {
        vec![None; CASES.len()]
    } else {
        products.run()
    };
    // (the accelerators may have failed to build during `run`: the policy asks what the state of
    // the process is now, like an engine that loads after something else has run)
    let force_before = tf32::in_force(&device);
    let may_before = tf32::may_apply(&device);
    let asked_before = tf32::requested_here(engine);
    let decision = tf32::allow_for(engine, &products.device, dtype);
    let asked = tf32::requested_here(engine) - asked_before;
    let force_after_ask = tf32::in_force(&device);
    let after = products.run();
    let force_end = tf32::in_force(&device);
    println!(
        "TF32POLICY kind={kind} device={} accelerators={accelerators} decision={decision:?} \
         asked={asked} in_force_before={force_before} in_force_after_ask={force_after_ask} \
         in_force_end={force_end} may_apply_before={may_before} may_apply_end={}",
        candle_name(&device),
        tf32::may_apply(&device)
    );
    for ((c, b), a) in CASES.iter().zip(&before).zip(&after) {
        let fmt = |r: &Option<Measured>| {
            let number = |v: Option<f64>| v.map_or_else(|| "-".into(), |v| format!("{v:e}"));
            r.map_or_else(
                || "-".to_string(),
                |(h, e, s)| format!("{h:016x}/{}/{}", number(e), number(s)),
            )
        };
        println!("TF32PRODUCT {} before={} after={}", c.name, fmt(b), fmt(a));
    }
}

fn candle_name(device: &Device) -> &'static str {
    chime_candle::device::name(device)
}

/// What a product gave: the hash of the result and, for an `f32` quantized product, its error and
/// its slope against the exact one.
type Measured = (u64, Option<f64>, Option<f64>);

/// The same as read back from the report of a child (`None`: the run did not happen, or the
/// device cannot run the product).
type Run = (Option<u64>, Option<f64>, Option<f64>);

/// What a child reported.
#[derive(Debug)]
#[allow(clippy::struct_excessive_bools)]
struct Report {
    accelerators: bool,
    decision: String,
    asked: usize,
    in_force_before: bool,
    in_force_after_ask: bool,
    in_force_end: bool,
    /// `tf32::may_apply` before the request and at the end of the child.
    may_apply_before: bool,
    may_apply_end: bool,
    /// Per product: the hash and the error of the run before, and of the run after.
    products: BTreeMap<String, (Run, Run)>,
}

impl Report {
    /// The products whose results are not the same before and after the request.
    fn changed(&self) -> Vec<&str> {
        self.products
            .iter()
            .filter(|(_, ((hb, _, _), (ha, _, _)))| hb.is_some() && ha.is_some() && hb != ha)
            .map(|(name, _)| name.as_str())
            .collect()
    }

    /// The error of the product `name` after the request.
    fn error_after(&self, name: &str) -> f64 {
        self.products[name]
            .1
            .1
            .unwrap_or_else(|| panic!("{name}: no error measured: {self:?}"))
    }

    fn error_before(&self, name: &str) -> f64 {
        self.products[name]
            .0
            .1
            .unwrap_or_else(|| panic!("{name}: no error measured: {self:?}"))
    }

    /// The slope of the product `name` on the exact one after the request.
    fn slope_after(&self, name: &str) -> f64 {
        self.products[name]
            .1
            .2
            .unwrap_or_else(|| panic!("{name}: no slope measured: {self:?}"))
    }

    /// `tf32::may_apply` says what its documentation says, before the request of the child and at
    /// its end, for the value of `CANDLE_METAL_ALLOW_TF32` that the child ran with (`None`: not
    /// set): the tests of the engines choose the loose or the tight bound of their comparisons by
    /// it, so the `CANDLE_METAL_ALLOW_TF32=0` and `CANDLE_METAL_DISABLE_NAX=1` lanes keep the tight
    /// one only if it follows the environment. Not asked of a child whose accelerators fail to
    /// build (they fall out in the middle of its run).
    fn assert_may_apply(&self, environment: Option<&str>, case: &str) {
        let want = expected_may_apply(self.accelerators, environment);
        assert_eq!(
            self.may_apply_before, want,
            "{case}: may_apply before the request, environment {environment:?}: {self:?}"
        );
        assert_eq!(
            self.may_apply_end, want,
            "{case}: may_apply at the end, environment {environment:?}: {self:?}"
        );
    }
}

/// What the fork reads as "on" in `CANDLE_METAL_ALLOW_TF32`: `true`, `t`, `yes`, `y` and `1`, in
/// lower case (`is_truthy` of `candle-metal-kernels`); every other value, an empty one included, is
/// off.
fn the_fork_reads_it_as_on(value: &str) -> bool {
    matches!(value, "true" | "t" | "yes" | "y" | "1")
}

/// `tf32::may_apply(device)` as its documentation says it, spelled out for the test and not
/// computed by the code under test: the device has the accelerators, and TF32 is allowed (the
/// variable has an "on" value) or the environment is silent (so that the load of an f32 engine may
/// turn it on). A value that the fork reads as off, `0` or `TRUE`, forbids it for good.
fn expected_may_apply(accelerators: bool, environment: Option<&str>) -> bool {
    accelerators && environment.is_none_or(the_fork_reads_it_as_on)
}

/// The environment of a child, spelled out: every one of the three variables is set or removed, so
/// that the case does not depend on the environment this test was started in.
#[derive(Clone, Copy)]
struct Env {
    /// `CANDLE_METAL_ALLOW_TF32`.
    tf32: Option<&'static str>,
    /// `CANDLE_METAL_DISABLE_NAX=1`.
    no_accelerators: bool,
    /// `CANDLE_METAL_NAX_FAIL_BUILD=1`.
    fail_build: bool,
}

const ON: Env = Env {
    tf32: None,
    no_accelerators: false,
    fail_build: false,
};

fn run_child(kind: &str, env: Env, ask_first: bool) -> Report {
    let mut cmd = Command::new(std::env::current_exe().unwrap());
    cmd.args([
        "child_asks_the_policy_and_runs_the_products",
        "--exact",
        "--nocapture",
        "--test-threads=1",
    ])
    .env(CHILD, kind);
    let set = |cmd: &mut Command, name: &str, value: Option<&str>| {
        match value {
            Some(v) => cmd.env(name, v),
            None => cmd.env_remove(name),
        };
    };
    set(&mut cmd, "CANDLE_METAL_ALLOW_TF32", env.tf32);
    set(
        &mut cmd,
        "CANDLE_METAL_DISABLE_NAX",
        env.no_accelerators.then_some("1"),
    );
    set(
        &mut cmd,
        "CANDLE_METAL_NAX_FAIL_BUILD",
        env.fail_build.then_some("1"),
    );
    set(&mut cmd, ASK_FIRST, ask_first.then_some("1"));
    let out = cmd.output().unwrap();
    let text = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "{kind} ({}): the child failed\n{text}\n{stderr}",
        describe(env, ask_first)
    );
    // (the harness prints `test <name> ... ` before the first line that the test itself prints)
    let header = text
        .lines()
        .find_map(|l| l.split_once("TF32POLICY ").map(|(_, rest)| rest))
        .unwrap_or_else(|| panic!("{kind}: no report\n{text}\n{stderr}"));
    let field = |key: &str| -> String {
        header
            .split_whitespace()
            .find_map(|w| w.strip_prefix(&format!("{key}=")))
            .unwrap_or_else(|| panic!("no {key} in {header}"))
            .to_string()
    };
    let flag = |key: &str| field(key) == "true";
    let parse = |s: &str| -> Run {
        if s == "-" {
            return (None, None, None);
        }
        let mut fields = s.split('/');
        let hash = u64::from_str_radix(fields.next().unwrap(), 16).unwrap();
        let mut number = || {
            fields
                .next()
                .filter(|v| *v != "-")
                .map(|v| v.parse().unwrap())
        };
        let (error, slope) = (number(), number());
        (Some(hash), error, slope)
    };
    let products = text
        .lines()
        .filter_map(|l| l.strip_prefix("TF32PRODUCT "))
        .map(|l| {
            let mut words = l.split_whitespace();
            let name = words.next().unwrap().to_string();
            let before = words.next().unwrap().strip_prefix("before=").unwrap();
            let after = words.next().unwrap().strip_prefix("after=").unwrap();
            (name, (parse(before), parse(after)))
        })
        .collect();
    Report {
        accelerators: flag("accelerators"),
        decision: field("decision"),
        asked: field("asked").parse().unwrap(),
        in_force_before: flag("in_force_before"),
        in_force_after_ask: flag("in_force_after_ask"),
        in_force_end: flag("in_force_end"),
        may_apply_before: flag("may_apply_before"),
        may_apply_end: flag("may_apply_end"),
        products,
    }
}

fn describe(env: Env, ask_first: bool) -> String {
    format!(
        "CANDLE_METAL_ALLOW_TF32={:?} DISABLE_NAX={} FAIL_BUILD={} ask_first={ask_first}",
        env.tf32, env.no_accelerators, env.fail_build
    )
}

/// An f32 error that is the error of `f32`, not of TF32 (about 1e-6 against about 1e-3).
const F32_ERROR: f64 = 2e-5;
/// The error of TF32 is at least this (it was 1.3e-3 to 2.6e-3 where measured).
const TF32_ERROR: f64 = 2e-4;

/// An engine that computes in `f32`, loaded on a GPU with the accelerators in a process whose
/// environment says nothing, turns TF32 on: the quantized products of `f32` activations of four or
/// more rows change from the precision of `f32` to the precision of TF32, and nothing else changes
/// by a bit. The two engines (the rewrite model and the edit tagger) do the same.
#[test]
fn an_f32_engine_on_the_accelerators_turns_tf32_on_and_nothing_else_changes() {
    for kind in ["rewrite", "tagger"] {
        let r = run_child(kind, ON, false);
        // the environment is silent: where there are accelerators TF32 may apply, before the
        // request as well as after it
        r.assert_may_apply(None, kind);
        if !r.accelerators {
            // a GPU without the accelerators, the CPU: the policy has nothing to ask
            assert_eq!(r.decision, "NoAccelerators", "{kind}: {r:?}");
            assert_eq!(r.asked, 0, "{kind}: {r:?}");
            assert!(!r.in_force_end, "{kind}: {r:?}");
            assert!(r.changed().is_empty(), "{kind}: {r:?}");
            continue;
        }
        assert_eq!(r.decision, "Requested", "{kind}: {r:?}");
        assert_eq!(r.asked, 1, "{kind}: {r:?}");
        assert!(
            !r.in_force_before && r.in_force_after_ask && r.in_force_end,
            "{kind}: {r:?}"
        );
        assert_eq!(r.changed(), CHANGED_BY_TF32, "{kind}: {r:?}");
        for name in ["q4_f32_r1", "q4_f32_r3"] {
            assert!(r.error_before(name) <= F32_ERROR, "{kind} {name}: {r:?}");
            assert!(r.error_after(name) <= F32_ERROR, "{kind} {name}: {r:?}");
        }
        for name in CHANGED_BY_TF32 {
            assert!(r.error_before(name) <= F32_ERROR, "{kind} {name}: {r:?}");
            assert!(r.error_after(name) >= TF32_ERROR, "{kind} {name}: {r:?}");
            assert!(r.error_after(name) <= 5e-2, "{kind} {name}: {r:?}");
            // the results of TF32 are no larger than the exact ones, and 0.9993 of them on
            // average (the cut-off of the operands is a rounding toward zero): no bias beyond that
            let slope = r.slope_after(name);
            assert!(
                (0.995..=1.001).contains(&slope),
                "{kind} {name}: slope {slope}: {r:?}"
            );
        }
    }
}

/// The engines that compute in `f16` (the Pinyin reranker, the voice engine), an f32 engine that
/// loads a bf16 model, and the CPU never ask: the switch stays where it was and nothing changes.
#[test]
fn the_f16_engines_and_the_other_dtypes_and_the_cpu_never_ask() {
    for (kind, decision) in [
        ("pinyin", "NotF32"),
        ("voice", "NotF32"),
        ("rewrite-bf16", "NotF32"),
        ("rewrite-cpu", "NoAccelerators"),
    ] {
        let r = run_child(kind, ON, false);
        assert_eq!(r.decision, decision, "{kind}: {r:?}");
        assert_eq!(r.asked, 0, "{kind}: {r:?}");
        assert!(
            !r.in_force_before && !r.in_force_after_ask && !r.in_force_end,
            "{kind}: {r:?}"
        );
        // nobody asked and TF32 is not in force, but the environment is silent: a load of an f32
        // engine in this process (of the test binaries, of the CLI) would turn it on, so it MAY
        // apply (the CPU never has the accelerators: `rewrite-cpu` has none to apply to)
        r.assert_may_apply(None, kind);
        assert!(r.changed().is_empty(), "{kind}: {r:?}");
        if kind != "rewrite-cpu" || r.products["q4_f32_r8"].1.0.is_some() {
            assert!(r.error_after("q4_f32_r8") <= F32_ERROR, "{kind}: {r:?}");
            assert!(r.error_after("q4_f32_r300") <= F32_ERROR, "{kind}: {r:?}");
        }
    }
}

/// An explicit value of `CANDLE_METAL_ALLOW_TF32` wins over the default, in both directions: `0`
/// keeps the f32 engines at the precision of `f32` on a GPU with the accelerators, `1` has it on
/// before any engine asks (and for every engine, the f16 ones included, which it changes in no
/// product: their results are the same with it), and any other value is read by the fork as it
/// reads it (`true`, `t`, `yes`, `y`, `1`, in lower case, are on, every other one, an empty one and
/// `TRUE`, `True`, `ON`, `Yes` included, is off) and the policy leaves it at that: a user who
/// writes `TRUE` gets TF32 off, and this test says so.
#[test]
fn an_explicit_value_of_the_environment_wins_in_both_directions() {
    let with = |value| Env {
        tf32: Some(value),
        ..ON
    };
    for value in [
        "0", "", "off", "on", "false", "2", "TRUE", "True", "ON", "Yes",
    ] {
        let r = run_child("rewrite", with(value), false);
        // a value that the fork reads as off forbids TF32 for good: it may not apply, and the
        // tight bounds of the tests of the engines stay selected
        assert!(!the_fork_reads_it_as_on(value), "{value:?} is an off value");
        assert!(
            !r.may_apply_before && !r.may_apply_end,
            "{value:?}: TF32 is forbidden but may_apply says it may apply: {r:?}"
        );
        r.assert_may_apply(Some(value), value);
        let want = if r.accelerators {
            "Environment"
        } else {
            "NoAccelerators"
        };
        assert_eq!(r.decision, want, "{value:?}: {r:?}");
        assert_eq!(r.asked, 0, "{value:?}: {r:?}");
        assert!(
            !r.in_force_before && !r.in_force_after_ask && !r.in_force_end,
            "{value:?}: {r:?}"
        );
        assert!(r.changed().is_empty(), "{value:?}: {r:?}");
        assert!(r.error_after("q4_f32_r8") <= F32_ERROR, "{value:?}: {r:?}");
    }
    for value in ["1", "true", "yes"] {
        for kind in ["rewrite", "pinyin"] {
            let r = run_child(kind, with(value), false);
            assert_eq!(r.asked, 0, "{value:?} {kind}: {r:?}");
            assert!(the_fork_reads_it_as_on(value), "{value:?} is an on value");
            r.assert_may_apply(Some(value), &format!("{value} {kind}"));
            if r.accelerators {
                assert!(
                    r.in_force_before && r.in_force_after_ask && r.in_force_end,
                    "{value:?} {kind}: {r:?}"
                );
                // on from the start: the request had nothing to change, and the products are
                // the TF32 ones from the first run
                assert!(r.changed().is_empty(), "{value:?} {kind}: {r:?}");
                for name in CHANGED_BY_TF32 {
                    assert!(r.error_before(name) >= TF32_ERROR, "{value:?}: {r:?}");
                }
                assert_eq!(
                    r.decision,
                    if kind == "pinyin" {
                        "NotF32"
                    } else {
                        "Environment"
                    },
                    "{value:?} {kind}: {r:?}"
                );
            } else {
                assert!(!r.in_force_end, "{value:?} {kind}: {r:?}");
            }
        }
    }
}

/// A GPU without the accelerators (`CANDLE_METAL_DISABLE_NAX=1`: the kernel choice of an M1 to
/// M4) is not asked for TF32 and runs its f32 products exactly as before, and where the kernels of
/// the accelerators fail to build (`CANDLE_METAL_NAX_FAIL_BUILD=1`) the engine asks, the first
/// product that needs them falls back to the kernels of the other GPUs and the results are those of
/// `f32`, on that product and on every later one.
#[test]
fn without_usable_accelerators_the_f32_products_stay_at_the_precision_of_f32() {
    let r = run_child(
        "rewrite",
        Env {
            no_accelerators: true,
            ..ON
        },
        false,
    );
    assert!(!r.accelerators, "{r:?}");
    assert_eq!(r.decision, "NoAccelerators", "{r:?}");
    assert_eq!(r.asked, 0, "{r:?}");
    assert!(!r.in_force_end, "{r:?}");
    assert!(r.changed().is_empty(), "{r:?}");
    assert!(r.error_after("q4_f32_r8") <= F32_ERROR, "{r:?}");
    // no accelerators, so TF32 cannot apply to anything and the tight bounds stay selected, with
    // the environment silent as well as with an "on" value
    assert!(!r.may_apply_before && !r.may_apply_end, "{r:?}");
    r.assert_may_apply(None, "CANDLE_METAL_DISABLE_NAX=1");
    let on = run_child(
        "rewrite",
        Env {
            tf32: Some("1"),
            no_accelerators: true,
            ..ON
        },
        false,
    );
    assert!(!on.accelerators, "{on:?}");
    assert!(!on.may_apply_before && !on.may_apply_end, "{on:?}");
    assert!(on.changed().is_empty(), "{on:?}");
    assert!(on.error_after("q4_f32_r8") <= F32_ERROR, "{on:?}");

    let r = run_child(
        "rewrite",
        Env {
            fail_build: true,
            ..ON
        },
        true,
    );
    if !r.accelerators {
        // no accelerators here at all: the same as the case above
        assert_eq!(r.decision, "NoAccelerators", "{r:?}");
        return;
    }
    // the engine was told that it could (the system looks able to), and was right to ask
    assert_eq!(r.decision, "Requested", "{r:?}");
    assert!(r.in_force_after_ask, "{r:?}");
    // the first product of the accelerators failed to build: they are out for the process, and
    // every f32 product ran at the precision of f32
    assert!(!r.in_force_end, "{r:?}");
    for name in CHANGED_BY_TF32 {
        assert!(r.error_after(name) <= F32_ERROR, "{name}: {r:?}");
    }
}

// --- the scan of the sources ----------------------------------------------------------------

fn workspace_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .canonicalize()
        .unwrap()
}

/// Every `.rs` file under `dir` (not `target`, not hidden directories).
fn rust_files(dir: &Path, out: &mut Vec<PathBuf>) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if path.is_dir() {
            if name != "target" && !name.starts_with('.') {
                rust_files(&path, out);
            }
        } else if name.ends_with(".rs") {
            out.push(path);
        }
    }
}

/// The code of a source file: every line without its `//` comment (a line comment is where the
/// documents talk about the switch; the scan is about the calls).
fn code(path: &Path) -> String {
    fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|l| l.split_once("//").map_or(l, |(code, _)| code))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The switch of the fork is called in one place of the product, `crates/candle/src/tf32.rs`, and
/// the policy is asked by exactly two engines: the rewrite model (`Engine::Rewrite`) and the edit
/// tagger (`Engine::Tagger`), from the function that loads them. A third call, or another engine
/// that asks, is a decision for the maintainer (`tf32::F32_ENGINES`) and fails this test until the
/// list below says so.
#[test]
fn the_switch_is_turned_on_in_one_place_and_asked_by_two_engines() {
    let root = workspace_root();
    if !root.join("crates").is_dir() || !root.join("Cargo.toml").is_file() {
        eprintln!("SKIP: not inside the workspace");
        return;
    }
    let mut files = Vec::new();
    for dir in ["crates", "apps"] {
        rust_files(&root.join(dir), &mut files);
    }
    assert!(files.len() > 100, "{} sources found", files.len());
    let relative = |p: &Path| {
        p.strip_prefix(&root)
            .unwrap()
            .to_string_lossy()
            .replace('\\', "/")
    };
    // 1. the fork's switch: only the policy (and the tests of the kit, which are about it)
    let mut switches = Vec::new();
    // 2. the asks: `tf32::allow_for(tf32::Engine::X, ...` outside the kit
    let mut asks: Vec<(String, String)> = Vec::new();
    for file in &files {
        let rel = relative(file);
        let text = code(file);
        if text.contains("set_allow_tf32(") {
            switches.push(rel.clone());
        }
        if rel.starts_with("crates/candle/") {
            continue;
        }
        for (at, _) in text.match_indices("allow_for(") {
            let call: String = text[at..]
                .chars()
                .take(80)
                .collect::<String>()
                .split_whitespace()
                .collect();
            let engine = call.split("Engine::").nth(1).map_or_else(
                || format!("(not a named engine) {call}"),
                |e| e.chars().take_while(|c| c.is_alphanumeric()).collect(),
            );
            asks.push((rel.clone(), engine));
        }
    }
    switches.retain(|f| !f.starts_with("crates/candle/tests/"));
    assert_eq!(
        switches,
        ["crates/candle/src/tf32.rs"],
        "the fork's switch (`set_allow_tf32`) is for the policy of the kit alone"
    );
    asks.sort();
    assert_eq!(
        asks,
        [
            (
                "crates/rewrite/src/candle/lm.rs".to_string(),
                "Rewrite".to_string()
            ),
            (
                "crates/voice/src/candle/tagger.rs".to_string(),
                "Tagger".to_string()
            ),
        ],
        "the engines that ask for TF32 are the ones of `tf32::F32_ENGINES`: the rewrite model and \
         the edit tagger, once each, when they load"
    );
}

/// The request is the first thing a load does: in the function that loads each of the two engines
/// the call of the policy comes before the prewarm of the manifest, before the weights are read and
/// before the warm-up pass of the rewrite model (`CHIME_CANDLE_WARMUP=1`), so that the first
/// product of the engine, and the pass, already compute at TF32, and so that a load that fails
/// afterwards has asked all the same (the policy documents both). The tests of the engines pin the
/// behaviour (the pipelines that the warm-up pass creates, the count of requests of a load that
/// fails); this scan pins the order in the text of the two functions, which also covers what no
/// test can see (the tagger has no warm-up pass, only the prewarm).
#[test]
fn the_request_is_made_before_the_load_prewarms_reads_or_warms_up() {
    let root = workspace_root();
    if !root.join("crates").is_dir() || !root.join("Cargo.toml").is_file() {
        eprintln!("SKIP: not inside the workspace");
        return;
    }
    // (the file, what its load function does afterwards: each marker must be in the function, so
    // that renaming one does not make the test pass for nothing)
    let loaders: [(&str, &[&str]); 2] = [
        (
            "crates/rewrite/src/candle/lm.rs",
            &["device::prewarm(", "load_weights(", "warm_up()"],
        ),
        (
            "crates/voice/src/candle/tagger.rs",
            &["device::prewarm(", "load_raw_tensors_with("],
        ),
    ];
    for (file, markers) in loaders {
        let text = code(&root.join(file));
        let start = text
            .find("fn load_on(")
            .unwrap_or_else(|| panic!("{file} has no `fn load_on(` any more: update this test"));
        let body = &text[start..];
        let ask = body
            .find("allow_for(")
            .unwrap_or_else(|| panic!("{file}: `load_on` does not call `allow_for(`"));
        for marker in markers {
            let at = body.find(marker).unwrap_or_else(|| {
                panic!("{file}: `{marker}` is not in `load_on` any more: update this test")
            });
            assert!(
                ask < at,
                "{file}: `{marker}` comes before the request for TF32 in `load_on` (the request \
                 is the first thing a load does)"
            );
        }
    }
}
