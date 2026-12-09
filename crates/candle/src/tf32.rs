//! TF32 for the engines that compute in `f32` on a GPU with the neural accelerators: the policy,
//! in one place.
//!
//! # What it is
//!
//! The neural accelerators of the M5 (`ops::has_accelerators`) multiply `f32` operands at the
//! precision of TF32: both operands are cut off at 10 bits of mantissa, the products accumulate
//! in `f32` and the results are `f32` again (they are 0.9993 times the exact ones on average and
//! 7.5e-4 of their size away, rms; `candle_nn::affine` has the numbers). The fork lets its
//! quantized kernels for the accelerators take a product of `f32` activations **only** when that
//! is allowed (`CANDLE_METAL_ALLOW_TF32`, or `candle_nn::affine::set_allow_tf32`), and off it
//! runs them on the kernels that compute at the precision of `f32`. The `f16` products take the
//! accelerators whatever the switch says, and nothing else depends on it: the dense products of
//! the accelerators are `f16` / `bf16` only, a CPU has no accelerators.
//!
//! The maintainer decided on 2026-12-08 that the two engines of the product that compute in `f32`
//! on a GPU, the rewrite model and the edit tagger, ask for it when they load, **on a GPU with the
//! accelerators only**: on the M5 it takes their products of four or more rows (the prefill of the
//! rewrite model, the whole forward pass of the tagger) from the kernels of the other generations
//! to the accelerators. Every other GPU, and the CPU, run them exactly as before. The data are the
//! `candle-tf32` variant of the benchmark sessions of 2026-12-08 (`docs/candle-backend.md`, 6.5).
//!
//! What it does to the numbers, measured here (`tests/tf32_policy.rs` for the products, the
//! `tf32_against_f32_on_the_real_pack(s)` tests of the engines for the real packs): a product of a
//! 4-bit matrix with `f32` activations is 2e-7 of the largest value away from the exact one at the
//! precision of `f32` and about 4e-4 away with TF32, and 0.9996 times the exact one on average
//! (slope); the prefill logits of the rewrite model move by 4.6e-4 to 2.8e-3 of their rms on the
//! 10 dumped prompts and the hidden states of the tagger by 2.6e-4 on the dumped drafts.
//!
//! **It does change what a model decides where the decision is within a rounding of a tie**, and
//! how often depends on the sample. On the samples of the tests of the engines nothing moved: no
//! greedy token of the 10 dumped rewrite prompts (the closest step of their `f32` decodes has a
//! margin of 0.11 between the two largest logits) and no decision of the tagger on the 629 drafts
//! of its gates (12 dumped, 17 of `ab_tagger`, 600 synthetic). The independent review of this
//! change (2026-12-09; scratch tests that are not in the tree) took wider samples and found
//! moves. Rewrite: 66 varied prompts of about 100 to 1,833 tokens, with and without the `LoRA`,
//! 132 greedy decodes of up to 96 tokens: **2 of the 132 decodes change a token** under TF32, at
//! step 20 (where the two largest logits of the `f32` run are 0.016 apart) and at step 8 (0.0013
//! apart), and the `f32` decodes have 27 steps with a margin below 0.1; the prefill logits move by
//! 1.2e-3 of their rms at the median and 6.5e-3 at the worst. Tagger: 3,029 drafts without a
//! different decision, and 1 of 220 long ones (4 to 32 synthetic drafts joined, up to 400
//! characters) with one: a comma that the `f32` run keeps and the TF32 run drops. "TF32 changes no
//! decision" is true of the samples of the tests only: about 1.5 % of the decodes of the review's
//! rewrite sample moved a token, each at a margin below 0.02 of the `f32` run.
//!
//! # The policy
//!
//! [`allow_for`] is the only place of the product that switches TF32 on, and the two f32 engines
//! call it from the one function that loads them (`CandleChatLm::load_on`,
//! `CandleTaggerNet::load_on`). It asks (`set_allow_tf32(Some(true))`) if and only if
//!
//! 1. the engine computes in `f32` on a GPU ([`F32_ENGINES`], the table of [`Engine`]) and the
//!    dtype it loads with is `f32` (a `bf16` or `f16` backbone, as the tests of the tagger load,
//!    never asks), **and**
//! 2. the device has the accelerators ([`crate::ops::has_accelerators`]: a Metal device of
//!    generation 17 or later on macOS 26.2 or later, and `CANDLE_METAL_DISABLE_NAX` does not switch
//!    them off), **and**
//! 3. the environment variable `CANDLE_METAL_ALLOW_TF32` is **not set**. An explicit value (`0` or
//!    `1`) wins over the default in both directions, and the policy leaves the fork to it. The fork
//!    reads `true`, `t`, `yes`, `y` and `1`, in lower case, as on and every other value as off:
//!    `TRUE`, `True`, `on` and an empty value are off, and since the policy counts any set value as
//!    explicit, a user who writes `TRUE` to turn TF32 on gets it off, silently.
//!
//! The request is made **when a load starts**, before the engine prewarms its pipelines, reads its
//! weights or runs a warm-up pass, so that the first product of the engine, and a warm-up pass
//! that comes before it, already compute at TF32 (`tests/tf32_policy.rs` and the tests of the
//! two engines pin the order). A load that fails afterwards has asked all the same, and the
//! request is not withdrawn: the switch is a property of the process, other threads may have
//! encoded `f32` products at TF32 meanwhile, and in the product only these two engines run `f32`
//! products on the accelerators, so a failed load changes nothing that a later load would not
//! have changed anyway. (Withdrawing it would need a count of the requests that are alive in the
//! process, and would make "never withdrawn" false for no effect in the product.)
//!
//! The answer is a [`Decision`], and [`requested_here`] counts the requests of the calling thread
//! (per thread, like `ops::fused_calls`, so that a test of the policy is not moved by a test that
//! runs next to it).
//!
//! # A process that hosts several engines
//!
//! The switch is a property of the process, and the request is never withdrawn. The macOS app
//! runs three processes and none of them hosts all four engines: the Pinyin reranker is in the
//! IME daemon, the voice engine with its edit tagger in `Chime --voice-worker`, the rewrite model
//! in `Chime --rewrite-worker` (`macos/Sources/ChimeIME/main.swift`; `chime_voice_inprocess_*` is
//! the entry of the iOS app, which links no candle engine). The voice worker is the one process
//! of the product that mixes the dtypes: its tower and decoder compute in `f16`, its tagger in
//! `f32`. The load of the tagger turns the switch on for the worker, and that changes nothing for
//! the `f16` engines of the same process, and nothing for the Pinyin reranker or for the rewrite
//! model, which never share a process with another engine of the app. The `f16` engines compute
//! on the accelerators ([`Engine::gpu_activations`]) with or without the switch, so their
//! pipelines, their numbers and their outputs are those of a process in which the switch was
//! never touched. Other hosts, the CLI built with the candle feature and the test binaries,
//! do load several engines into one process, and then the first load of an f32 engine turns TF32
//! on for the f32 products of all of them. (The tests of the engines pin that table: each engine
//! crate asserts the dtype it computes in against [`Engine::gpu_activations`], and
//! `tests/tf32_policy.rs` asserts that no other call of [`allow_for`] exists than the two of the
//! f32 engines.) A product of
//! `f32` activations that a future engine would run on a GPU with the accelerators would run at
//! TF32 precision as soon as one of the f32 engines is loaded: [`F32_ENGINES`] is where that
//! decision is made. The one latent case of the product today is the Tier-2 judge of the Pinyin
//! engine, whose backbone follows the dtype of its embedding rows: `f16` in the judge bundles that
//! were shipped (so it is [`Engine::Pinyin`] here), and `f32` in the synthetic bundle of its tests;
//! a bundle with `f32` rows and quantized layers would run at TF32 in a process that has loaded an
//! f32 engine. Every other `f32` computation on a GPU (the dense heads of the Pinyin engine, of the
//! tagger and of the judge, the dense products of the adapters) is a dense product, which the
//! accelerators do not take at `f32` at all.
//!
//! Test binaries run their tests in threads of one process: a test that loads an f32 engine on a
//! GPU with the accelerators turns the switch on for the tests that run after it and next to it.
//! The kit's own tests load no engine, so they keep `f32` at its precision (`tests/tf32_off.rs`),
//! and the tests of the engines that compare an `f32` product on a GPU with a reference use a
//! tolerance that is right for both precisions where [`may_apply`] says that TF32 may be in
//! force.

use std::cell::Cell;

use crate::device::{DType, Device};

/// The environment variable that the fork reads (`candle_metal_kernels::tf32_allowed`); set to
/// any value it decides, whatever the engines would ask for.
pub const ENV: &str = "CANDLE_METAL_ALLOW_TF32";

/// The engines of the product, for the one table that matters here: the type of their activations
/// on a GPU.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Engine {
    /// The Pinyin reranker (and its EAGLE and smart-punctuation heads, and the Tier-2 judge).
    Pinyin,
    /// The voice engine: audio tower and text decoder.
    Voice,
    /// The edit tagger.
    Tagger,
    /// The rewrite model (Qwen3-1.7B instruct).
    Rewrite,
}

impl Engine {
    /// Every engine, in the order of the table of the hand-off document (3.2).
    pub const ALL: [Self; 4] = [Self::Pinyin, Self::Voice, Self::Tagger, Self::Rewrite];

    /// The dtype of the activations of the engine on a GPU: the table of section 3.2 of
    /// `docs/candle-backend.md`, which each engine crate pins with a test (a change of an
    /// engine's dtype fails it and sends the author here). The CPU dtype is of no interest to
    /// TF32 (a CPU has no accelerators).
    ///
    /// * Pinyin: the dtype of the embedding rows, `f16` in the shipped pack (the dense test bundles
    ///   are `f32` but their products are dense);
    /// * voice (tower and decoder): `f16`, like the reference engine;
    /// * edit tagger: `f32`, the same kernels and the same decisions on every device;
    /// * rewrite: `f32`, the regime of the shipped variant (MLX promotes the network to `f32` once
    ///   the adapter is mounted).
    #[must_use]
    pub const fn gpu_activations(self) -> DType {
        match self {
            Self::Pinyin | Self::Voice => DType::F16,
            Self::Tagger | Self::Rewrite => DType::F32,
        }
    }

    /// The name that the documents and the messages use.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Pinyin => "pinyin",
            Self::Voice => "voice",
            Self::Tagger => "tagger",
            Self::Rewrite => "rewrite",
        }
    }

    /// Position in [`Engine::ALL`] (the index of the per-thread counters).
    const fn index(self) -> usize {
        match self {
            Self::Pinyin => 0,
            Self::Voice => 1,
            Self::Tagger => 2,
            Self::Rewrite => 3,
        }
    }
}

/// The engines that compute with `f32` activations on a GPU, which are the only ones that ask for
/// TF32 (the engines of [`Engine::ALL`] whose [`Engine::gpu_activations`] is `f32`: a test keeps
/// the two in step).
pub const F32_ENGINES: [Engine; 2] = [Engine::Tagger, Engine::Rewrite];

/// What [`allow_for`] decided.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Decision {
    /// TF32 was asked for (`set_allow_tf32(Some(true))`): the engine is an f32 engine, it loads
    /// with `f32`, the device has the accelerators and the environment says nothing.
    Requested,
    /// `CANDLE_METAL_ALLOW_TF32` is set in the environment, to whatever value: the fork follows
    /// it and nothing was asked.
    Environment,
    /// Nothing to ask: the device is not a GPU with usable accelerators (the CPU, a GPU of an
    /// older generation, a system before macOS 26.2, `CANDLE_METAL_DISABLE_NAX` set, or their
    /// kernels failed to build): its `f32` products run at the precision of `f32`, as before.
    NoAccelerators,
    /// Nothing to ask: the engine does not compute in `f32` on a GPU (the table of [`Engine`]),
    /// or it loads with another dtype than `f32`.
    NotF32,
}

/// The decision, from the four facts it depends on (a pure function: the truth table is tested
/// without a GPU).
const fn decide(
    engine: Engine,
    dtype: DType,
    accelerators: bool,
    environment_says_something: bool,
) -> Decision {
    if !matches!(engine.gpu_activations(), DType::F32) || !matches!(dtype, DType::F32) {
        Decision::NotF32
    } else if !accelerators {
        Decision::NoAccelerators
    } else if environment_says_something {
        Decision::Environment
    } else {
        Decision::Requested
    }
}

/// Whether `CANDLE_METAL_ALLOW_TF32` is set, to any value (an empty one or one that is not
/// Unicode included: the fork reads those as off, and the policy leaves the fork to it).
fn environment_says_something() -> bool {
    std::env::var_os(ENV).is_some()
}

thread_local! {
    static REQUESTED: Cell<[usize; 4]> = const { Cell::new([0; 4]) };
}

/// How many times `engine` asked for TF32 **on the calling thread** ([`Decision::Requested`]),
/// since the thread started. Take a count before and after a load and subtract: the tests of the
/// engines do (per thread, because the tests of one process run in parallel threads and the
/// switch itself is shared by all of them).
#[must_use]
pub fn requested_here(engine: Engine) -> usize {
    REQUESTED.with(|c| c.get()[engine.index()])
}

fn record_request(engine: Engine) {
    REQUESTED.with(|c| {
        let mut counts = c.get();
        counts[engine.index()] += 1;
        c.set(counts);
    });
}

/// Turns TF32 on for the process, on behalf of `engine` that loads on `device` with activations
/// of `dtype`, when the policy of the module says so (see the module documentation). Called by
/// the f32 engines when they load, nowhere else; cheap and idempotent (an atomic store).
///
/// The request is process-wide and is never withdrawn, **also when the load that made it fails**
/// (the engines call this first, before anything of the load can fail: see the module
/// documentation). Products that other threads are encoding at that moment may take either
/// precision (the fork's contract), which cannot matter for the engine that asks: it has not run a
/// product yet.
#[allow(clippy::must_use_candidate)] // the request is the point, the decision is for the tests
pub fn allow_for(engine: Engine, device: &Device, dtype: DType) -> Decision {
    let decision = decide(
        engine,
        dtype,
        crate::ops::has_accelerators(device),
        environment_says_something(),
    );
    if decision == Decision::Requested {
        request();
        record_request(engine);
    }
    decision
}

/// The one call of the fork's switch in the product.
#[cfg(target_vendor = "apple")]
fn request() {
    candle_nn::affine::set_allow_tf32(Some(true));
}

/// Without Metal there are no accelerators: [`decide`] never gets here.
#[cfg(not(target_vendor = "apple"))]
fn request() {}

/// Whether the fork lets `f32` products on the accelerators run now (the environment variable or
/// the request of an engine).
#[cfg(target_vendor = "apple")]
fn allowed() -> bool {
    candle_metal_kernels::tf32_allowed()
}

/// No Metal, no TF32.
#[cfg(not(target_vendor = "apple"))]
fn allowed() -> bool {
    false
}

/// Whether the products of `f32` activations with four or more rows of a quantized matrix on
/// `device` run at the precision of TF32 **now**: the device has the accelerators and TF32 is
/// allowed (by the request of an engine that has loaded, or by the environment).
#[must_use]
pub fn in_force(device: &Device) -> bool {
    crate::ops::has_accelerators(device) && allowed()
}

/// Whether the products of `f32` activations on `device` may run at the precision of TF32 at some
/// moment of this process: [`in_force`], or the device has the accelerators and the environment
/// is silent, so that the load of an f32 engine (by this thread or another) turns it on.
///
/// For the tests that compare an `f32` product on a GPU with a reference: a tolerance that is
/// right for TF32 (relative error about 1e-3 per product) where this is true, the tolerance of
/// `f32` where it is not (`CANDLE_METAL_ALLOW_TF32=0`, `CANDLE_METAL_DISABLE_NAX=1`, a GPU
/// without the accelerators, the CPU). Asking [`in_force`] instead would race with the load of
/// an engine in another test thread.
#[must_use]
pub fn may_apply(device: &Device) -> bool {
    crate::ops::has_accelerators(device) && (allowed() || !environment_says_something())
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// Every combination of the four facts: only an f32 engine that loads with `f32` on a device
    /// with the accelerators while the environment is silent asks.
    #[test]
    fn only_an_f32_engine_with_f32_on_the_accelerators_and_a_silent_environment_asks() {
        let dtypes = [DType::F32, DType::F16, DType::BF16];
        for engine in Engine::ALL {
            for dtype in dtypes {
                for accelerators in [false, true] {
                    for environment in [false, true] {
                        let got = decide(engine, dtype, accelerators, environment);
                        let f32_engine = F32_ENGINES.contains(&engine);
                        let want = if !f32_engine || dtype != DType::F32 {
                            Decision::NotF32
                        } else if !accelerators {
                            Decision::NoAccelerators
                        } else if environment {
                            Decision::Environment
                        } else {
                            Decision::Requested
                        };
                        assert_eq!(
                            got,
                            want,
                            "{} with {dtype:?}, accelerators {accelerators}, environment \
                             {environment}",
                            engine.name()
                        );
                    }
                }
            }
        }
        // the one row that asks, spelled out
        assert_eq!(
            decide(Engine::Rewrite, DType::F32, true, false),
            Decision::Requested
        );
        assert_eq!(
            decide(Engine::Tagger, DType::F32, true, false),
            Decision::Requested
        );
        // an explicit value wins in both directions: the policy never overrides the environment
        assert_eq!(
            decide(Engine::Rewrite, DType::F32, true, true),
            Decision::Environment
        );
        // the engines that compute in f16 never ask, with any dtype and any GPU
        for engine in [Engine::Pinyin, Engine::Voice] {
            for dtype in dtypes {
                assert_eq!(decide(engine, dtype, true, false), Decision::NotF32);
            }
        }
    }

    /// The list of the f32 engines is the table: the engines whose activations on a GPU are `f32`,
    /// and nothing else.
    #[test]
    fn the_list_of_f32_engines_is_the_f32_rows_of_the_table() {
        let from_table: Vec<Engine> = Engine::ALL
            .into_iter()
            .filter(|e| e.gpu_activations() == DType::F32)
            .collect();
        assert_eq!(from_table, F32_ENGINES);
        assert_eq!(
            F32_ENGINES.map(Engine::name),
            ["tagger", "rewrite"],
            "the decision of 2026-12-08: the rewrite model and the edit tagger"
        );
        // the table and the per-thread counters have a slot for every engine, once
        let mut seen = [false; 4];
        for (i, engine) in Engine::ALL.into_iter().enumerate() {
            assert_eq!(engine.index(), i, "{}", engine.name());
            assert!(!std::mem::replace(&mut seen[engine.index()], true));
        }
    }

    /// The names of the engines are the ones the documents use, and the f16 engines are f16.
    #[test]
    fn the_table_says_what_the_hand_off_document_says() {
        let rows: Vec<(&str, DType)> = Engine::ALL
            .into_iter()
            .map(|e| (e.name(), e.gpu_activations()))
            .collect();
        assert_eq!(
            rows,
            [
                ("pinyin", DType::F16),
                ("voice", DType::F16),
                ("tagger", DType::F32),
                ("rewrite", DType::F32),
            ]
        );
    }

    /// On the CPU, and for an engine or a dtype that never asks, `allow_for` does nothing: no
    /// request is counted and the switch of the process is not touched (the CPU never has
    /// accelerators, so this test cannot turn the switch on in the process that runs it).
    #[test]
    fn the_cpu_and_the_f16_engines_never_ask() {
        let before: Vec<usize> = Engine::ALL.into_iter().map(requested_here).collect();
        let tf32_before = allowed();
        for engine in Engine::ALL {
            for dtype in [DType::F32, DType::F16, DType::BF16] {
                let got = allow_for(engine, &Device::Cpu, dtype);
                let want = if F32_ENGINES.contains(&engine) && dtype == DType::F32 {
                    Decision::NoAccelerators
                } else {
                    Decision::NotF32
                };
                assert_eq!(got, want, "{} with {dtype:?}", engine.name());
            }
        }
        let after: Vec<usize> = Engine::ALL.into_iter().map(requested_here).collect();
        assert_eq!(before, after);
        assert_eq!(tf32_before, allowed());
        assert!(!in_force(&Device::Cpu));
        assert!(!may_apply(&Device::Cpu));
    }

    /// What the child of [`may_apply_follows_the_environment_in_a_process_of_its_own`] is told
    /// (nothing in the normal run of the test binary).
    const CHILD: &str = "CHIME_TF32_MAY_APPLY_CHILD";

    /// The child: asks `may_apply` about the default device of the host and prints the answer
    /// together with whether that device has the accelerators.
    #[test]
    fn child_prints_what_may_apply_says() {
        if crate::hostile::child_value(CHILD).is_none() {
            return;
        }
        let device = crate::device::default_device();
        eprintln!(
            "MAYAPPLY accelerators={} may_apply={}",
            crate::ops::has_accelerators(&device),
            may_apply(&device)
        );
    }

    /// `may_apply` is "the device has the accelerators and TF32 is not forbidden" for every value
    /// of `CANDLE_METAL_ALLOW_TF32` (the fork reads it once per process, so each case is a process
    /// of its own): unset, or a value that the fork reads as on (`1`, `true`, in lower case): it
    /// is true where there are accelerators; every other value (`0`, the empty one, `TRUE`): false;
    /// and false for all of them without accelerators (`CANDLE_METAL_DISABLE_NAX=1`). The
    /// expectation is a table written out here, not computed by the function, and the tests of the
    /// engines choose their bounds by this answer, so the lanes with `CANDLE_METAL_ALLOW_TF32=0`
    /// and `CANDLE_METAL_DISABLE_NAX=1` keep the tight ones only if it holds. A `may_apply` that
    /// ignores the environment fails this on a Mac with the accelerators
    /// (`tests/tf32_policy.rs` asserts the same for more values and for the state before and
    /// after the request of an engine).
    #[test]
    fn may_apply_follows_the_environment_in_a_process_of_its_own() {
        use crate::hostile::{Limits, run_test_env};
        let ask = |value: Option<&str>, no_accelerators: bool| -> (bool, bool) {
            let run = run_test_env(
                "tf32::tests::child_prints_what_may_apply_says",
                &[
                    (CHILD, Some("1")),
                    (ENV, value),
                    ("CANDLE_METAL_DISABLE_NAX", no_accelerators.then_some("1")),
                    ("CANDLE_METAL_NAX_FAIL_BUILD", None),
                ],
                Limits {
                    rss_mib: 1024,
                    time: std::time::Duration::from_secs(60),
                },
            );
            assert!(run.passed(), "{run}");
            let line = run
                .stderr
                .lines()
                .find_map(|l| l.strip_prefix("MAYAPPLY "))
                .unwrap_or_else(|| panic!("the child printed no answer: {run}"));
            let flag = |key: &str| {
                let value = line
                    .split_whitespace()
                    .find_map(|w| w.strip_prefix(&format!("{key}=")))
                    .unwrap_or_else(|| panic!("no {key} in {line}"));
                value == "true"
            };
            (flag("accelerators"), flag("may_apply"))
        };
        for (value, on) in [
            (None, true),
            (Some("1"), true),
            (Some("true"), true),
            (Some("0"), false),
            (Some(""), false),
            (Some("TRUE"), false),
        ] {
            let (accelerators, may) = ask(value, false);
            assert_eq!(
                may,
                accelerators && on,
                "CANDLE_METAL_ALLOW_TF32={value:?}: accelerators {accelerators}"
            );
        }
        for value in [None, Some("1")] {
            let (accelerators, may) = ask(value, true);
            assert!(
                !accelerators && !may,
                "CANDLE_METAL_DISABLE_NAX=1 with CANDLE_METAL_ALLOW_TF32={value:?}: accelerators \
                 {accelerators}, may_apply {may}"
            );
        }
    }
}
