//! Fused operators (ownership: WS-O).
//!
//! One file per fused op, each reached through a function that has the signature of the composed
//! candle code and falls back to it, so correctness never depends on a kernel. Each op has a
//! process wide switch (environment variable read once, or a setter) so that a benchmark can
//! alternate the composed and the fused code in one process. The kernels live in the candle fork
//! (`candle-metal-kernels`, `candle-nn`); the files here are the Chime wiring: when the kernel
//! applies, the plans it needs, the fallbacks and the tests. Kernels that need `unsafe` would live
//! here, with a `SAFETY` comment and a test.

pub mod fused_attention;
pub mod qk_rope_append;
pub mod ragged_sdpa;
