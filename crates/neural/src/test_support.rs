//! Shared test-suite home (ownership: WS-T). Intentionally empty in the seam landing.
//!
//! The generic suites are instantiated once per compiled-in engine by macros that currently sit
//! next to their bodies: `backend_tests!` in the test module of `lib.rs`, `conformance!` in
//! `conformance.rs` and `real_golden!` in `golden.rs`. This module is the reserved place to hoist
//! them (`#[macro_export]`, `cfg(test)`), so that each backend's own directory (`mlx_impl.rs`,
//! `candle/tests.rs`) can invoke them without anyone editing a shared test file.
