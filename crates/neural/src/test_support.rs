//! Shared test-suite home (ownership: WS-T): the instantiation macros of the shared suites and the
//! fixture lookups they use.
//!
//! Every shared suite is one *generic* body over `B: NeuralBackend` (it knows nothing about an
//! engine). A suite is instantiated once per engine by a macro that is **invoked from the engine's
//! own directory**, so no engine workstream ever edits a shared test file:
//!
//! | macro | suite | invoked for the reference and MLX engines in | for candle in |
//! |---|---|---|---|
//! | [`backend_tests!`](crate::backend_tests) | generic `Reranker`, `LoRA`, Route-A beam search | `lib.rs` (next to the bodies) | `candle/tests.rs` |
//! | [`conformance!`](crate::conformance) | tiny fixtures against the Python MLX oracle (`CHIME_SEAM_GOLDEN`) | `conformance.rs` | `candle/tests.rs` |
//! | [`seam_laws!`](crate::seam_laws) | executable laws L1-L5 between the seam's own methods (tiny fixtures) | `conformance.rs` | `candle/tests.rs` |
//! | [`real_golden!`](crate::real_golden) | the real-model goldens, 145 checks (`CHIME_REAL_*`) | `golden.rs` | `candle/tests.rs` |
//! | [`judge_roundtrip!`](crate::judge_roundtrip) | synthetic Tier-2 judge bundle against `RefBackend` | `conformance.rs` | `candle/tests.rs` |
//!
//! Every macro takes attributes in front of each test, e.g. `#[ignore = "candle engine not
//! landed"]`: the candle arms start ignored and their owner deletes one attribute per gate that
//! goes green, so `cargo test -p chime-neural --features candle,conformance -- --ignored` is the
//! progress board.
//!
//! Fixture tests skip (and say so) when their environment variables are unset, so a machine
//! without the model packs stays green; `CHIME_REQUIRE_FIXTURES=1` turns every skip into a failure,
//! which is what a board run must use (a skipped test would otherwise report a vacuous pass).

use std::path::PathBuf;

use crate::golden::RealGoldenPaths;

/// `true` when `CHIME_REQUIRE_FIXTURES` is set to anything but empty or `0`.
pub(crate) fn require_fixtures() -> bool {
    std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
}

/// An unset fixture variable: skip with a message, or fail when fixtures are required.
fn unset<T>(var: &str) -> Option<T> {
    assert!(
        !require_fixtures(),
        "CHIME_REQUIRE_FIXTURES is set but `{var}` is not"
    );
    eprintln!("SKIP: `{var}` is not set");
    None
}

/// `$CHIME_SEAM_GOLDEN/<variant>`: a tiny-fixture directory (`exact` or `snlm`).
pub(crate) fn seam_golden_dir(variant: &str) -> Option<PathBuf> {
    match std::env::var_os("CHIME_SEAM_GOLDEN") {
        Some(root) => Some(PathBuf::from(root).join(variant)),
        None => unset("CHIME_SEAM_GOLDEN"),
    }
}

/// `CHIME_REAL_GOLDEN_DIR` (`golden/neural`, or its `alt_mlx_0.32.2` build),
/// `CHIME_REAL_MODEL_DIR` (`models/base/neural`) and `CHIME_REAL_LORA_CLASSICS` /
/// `CHIME_REAL_LORA_TECH` (the two cartridges' `lora.safetensors`).
pub(crate) fn real_golden_paths() -> Option<RealGoldenPaths> {
    let var = |k: &str| std::env::var_os(k).map(PathBuf::from).or_else(|| unset(k));
    Some(RealGoldenPaths {
        golden_dir: var("CHIME_REAL_GOLDEN_DIR")?,
        model_dir: var("CHIME_REAL_MODEL_DIR")?,
        classics_lora: var("CHIME_REAL_LORA_CLASSICS")?,
        tech_lora: var("CHIME_REAL_LORA_TECH")?,
    })
}

/// Instantiates the generic suite of `lib.rs` (`should_load_safetensors_and_batch_score`, ...).
///
/// *Host form*, invoked once by `lib.rs` next to the generic bodies: `backend_tests!(name, ...)`
/// generates the `on_ref` (and, when MLX is compiled in, `on_mlx`) test modules and a crate-visible
/// `suite` module that re-exports every body.
///
/// *Backend form*, invoked from an engine's own directory:
///
/// ```text
/// crate::backend_tests! {
///     on_candle for chime_candle::CandleBackend {
///         #[ignore = "candle engine not landed"] should_load_safetensors_and_batch_score,
///     }
/// }
/// ```
#[macro_export]
macro_rules! backend_tests {
    ($arm:ident for $backend:ty { $( $(#[$meta:meta])* $name:ident ),+ $(,)? }) => {
        mod $arm {
            $(
                $(#[$meta])*
                #[test]
                fn $name() {
                    $crate::tests::suite::$name::<$backend>();
                }
            )+
        }
    };
    ($($name:ident),+ $(,)?) => {
        mod on_ref {
            $( #[test] fn $name() { super::$name::<$crate::ref_backend::RefBackend>(); } )+
        }
        #[cfg(chime_mlx)]
        mod on_mlx {
            $( #[test] fn $name() { super::$name::<chime_mlx::MlxBackend>(); } )+
        }
        /// The generic bodies, reachable from the engines' own test directories.
        #[allow(dead_code)]
        pub(crate) mod suite {
            $( pub(crate) fn $name<B: $crate::NeuralBackend>() { super::$name::<B>(); } )+
        }
    };
}

/// Instantiates [`run_tiny_rand`](crate::conformance::run_tiny_rand) on the `exact` and `snlm`
/// tiny fixtures of `CHIME_SEAM_GOLDEN` (tolerance 2e-4): `conformance!(#[attrs] test_name:
/// Backend, ...)`.
#[macro_export]
macro_rules! conformance {
    ($($(#[$meta:meta])* $name:ident : $backend:ty),+ $(,)?) => {$(
        $(#[$meta])*
        #[test]
        fn $name() {
            for variant in ["exact", "snlm"] {
                let Some(dir) = $crate::test_support::seam_golden_dir(variant) else {
                    return;
                };
                match $crate::conformance::run_tiny_rand::<$backend>(&dir, 2e-4) {
                    Ok(rep) => eprintln!("{} {variant}: worst |diff| {rep:?}", stringify!($name)),
                    Err(msg) => panic!("{} {variant}: {msg}", stringify!($name)),
                }
            }
        }
    )+};
}

/// Instantiates [`run_seam_laws`](crate::conformance::run_seam_laws) (laws L1-L5) on the `exact` and
/// `snlm` tiny fixtures of `CHIME_SEAM_GOLDEN` (tolerance 2e-4): `seam_laws!(#[attrs] test_name:
/// Backend, ...)`.
#[macro_export]
macro_rules! seam_laws {
    ($($(#[$meta:meta])* $name:ident : $backend:ty),+ $(,)?) => {$(
        $(#[$meta])*
        #[test]
        fn $name() {
            for variant in ["exact", "snlm"] {
                let Some(dir) = $crate::test_support::seam_golden_dir(variant) else {
                    return;
                };
                match $crate::conformance::run_seam_laws::<$backend>(&dir, 2e-4) {
                    Ok(rep) => eprintln!("{} {variant}: worst deviations {rep:?}", stringify!($name)),
                    Err(msg) => panic!("{} {variant}: {msg}", stringify!($name)),
                }
            }
        }
    )+};
}

/// Instantiates [`run_real_goldens`](crate::golden::run_real_goldens) on the real-model goldens
/// (`CHIME_REAL_*`): `real_golden!(#[attrs] test_name: Backend, ...)`.
#[macro_export]
macro_rules! real_golden {
    ($($(#[$meta:meta])* $name:ident : $backend:ty),+ $(,)?) => {$(
        $(#[$meta])*
        #[test]
        fn $name() {
            let Some(p) = $crate::test_support::real_golden_paths() else {
                return;
            };
            let rep = match $crate::golden::run_real_goldens::<$backend>(&p) {
                Ok(rep) => rep,
                Err(e) => {
                    eprintln!("{} failed to run: {e}", stringify!($name));
                    std::process::abort()
                }
            };
            eprintln!("{}\n{}", stringify!($name), rep.summary());
            assert!(rep.all_passed(), "{}", rep.summary());
        }
    )+};
}

/// Instantiates [`run_judge_roundtrip`](crate::conformance::run_judge_roundtrip) for every case of
/// [`JUDGE_CASES`](crate::conformance::JUDGE_CASES) (`F32` and `F16` bundles) in a fresh temporary
/// directory: `judge_roundtrip!(#[attrs] test_name: Backend, ...)`.
#[macro_export]
macro_rules! judge_roundtrip {
    ($($(#[$meta:meta])* $name:ident : $backend:ty),+ $(,)?) => {$(
        $(#[$meta])*
        #[test]
        fn $name() {
            for (dtype, tol) in $crate::conformance::JUDGE_CASES {
                let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
                match $crate::conformance::run_judge_roundtrip::<$backend>(dir.path(), dtype, tol) {
                    Ok(rep) => eprintln!("{} {dtype:?}: {rep:?}", stringify!($name)),
                    Err(msg) => panic!("{} {dtype:?}: {msg}", stringify!($name)),
                }
            }
        }
    )+};
}
