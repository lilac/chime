//! Fused operators (ownership: WS-O). Empty in the landing skeleton.
//!
//! One file per fused op, each a `CustomOp1/2/3` with a CPU and a Metal implementation, reached
//! through a function that has the signature of the composed candle code and falls back to it, so
//! correctness never depends on a kernel. Each op ships a unit golden test and a micro-benchmark.
//! Kernels that need `unsafe` live here, with a `SAFETY` comment and a test.
