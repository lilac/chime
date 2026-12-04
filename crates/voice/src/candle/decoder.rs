//! Candle Qwen3 text decoder of the ASR device (ownership: WS-V2). Empty in the landing skeleton.
//!
//! To come: the 28-layer decoder over affine-quantized `Linear` / `Embedding` with a growing KV
//! arena, the prefill over `[prefix] [audio] [suffix] [forced prefix]`, the tied `lm_head`
//! argmax and the repetition-loop guard (`decode_greedy`, `deliver_greedy`).
