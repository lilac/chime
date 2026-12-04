//! Candle arms of the shared neural test suites (ownership: WS-N). Every arm starts
//! `#[ignore = "candle engine not landed"]`; delete the attribute of a test when its gate goes
//! green. `cargo test -- --ignored` is the progress board of WS-N (and WS-E for the judge):
//!
//! ```text
//! CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-neural --no-default-features \
//!     --features candle,conformance --lib -- --ignored
//! ```
//!
//! (`$CHIME_PORT/bin/candle-gates` runs every test in its own process, sets the fixture variables
//! and prints one table; see the `chime-golden` crate docs for the variables.) The suites, their
//! bodies and the macros are WS-T's (`test_support.rs`, `conformance.rs`, `golden.rs`, `lib.rs`);
//! this file only lists the candle arms.
//!
//! Note: `smart_punct_and_eagle_ghost_on_real_bundle` returns early unless `dist/base_neural` holds
//! the heads (it does not in a clean checkout), so a green result proves nothing there; WS-E's gate
//! for the heads is the `smart_punct` / `eagle` / `ghost_e2e` goldens.

// N.2: the generic Reranker / LoRA / Route-A tests of `lib.rs`, instantiated on RefBackend and
// MlxBackend there. They load the `TinyModelBuilder` demo bundle, so they need no fixtures.
crate::backend_tests! {
    on_candle for chime_candle::CandleBackend {
        #[ignore = "candle engine not landed"] should_load_safetensors_and_batch_score,
        #[ignore = "candle engine not landed"] should_mount_multi_lora_sidecar_and_shift_scores_with_routing,
        #[ignore = "candle engine not landed"] batched_candidate_scoring_matches_individual_and_poetic_cadence_routing,
        #[ignore = "candle engine not landed"] route_a_constrained_beam_and_incremental_kv_cache,
        #[ignore = "candle engine not landed"] smart_punct_and_eagle_ghost_on_real_bundle,
    }
}

// N.1: tiny random bundles (exact and SNLM heads, heterogeneous beams, chained steps, closure
// scoring) against the independent Python MLX oracle, within 2e-4. CHIME_SEAM_GOLDEN.
crate::conformance!(
    #[ignore = "candle engine not landed"]
    candle_backend_matches_python_mlx_oracle: chime_candle::CandleBackend
);

// N.1: the executable seam laws L1-L5 (prefix reuse, step == prefix path, batch == solo calls,
// immutable parents and chained children, candidate scoring) on the same tiny bundles.
crate::seam_laws!(
    #[ignore = "candle engine not landed"]
    candle_backend_obeys_the_seam_laws: chime_candle::CandleBackend
);

// N.1: the real Tier-1 model against the shared goldens, 145 checks within the calibrated
// tolerances. CHIME_REAL_GOLDEN_DIR may name `golden/neural` or its `alt_mlx_0.32.2` build (the
// MLX build Chime ships); run both.
crate::real_golden!(
    #[ignore = "candle engine not landed"]
    candle_reproduces_the_shared_real_goldens: chime_candle::CandleBackend
);

// E.3: a synthetic Tier-2 judge bundle (F32 and F16) loads, scores markers like the dense-f32
// reference and reranks through `Tier2Reranker`. Needs no fixtures.
crate::judge_roundtrip!(
    #[ignore = "candle engine not landed"]
    candle_judge_matches_the_reference_on_a_synthetic_bundle: chime_candle::CandleBackend
);
