//! Linear layers over affine-quantized weights (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `Linear::{Dense, Affine}` and `Linear::load`, built on the quantized tensor
//! type of the candle fork; fused QKV and gate+up through `Linear::concat_outputs`; bits 3, 4, 6
//! and 8, group sizes 32, 64 and 128. Every method works on CPU and Metal, with a dequantize +
//! dense matmul fallback that is also the correctness reference for any fused kernel.
