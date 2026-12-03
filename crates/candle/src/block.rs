//! The Qwen3 decoder block (ownership: WS-K). Empty in the landing skeleton.
//!
//! Planned contents: `Qwen3Block`: fused `QKV` (+ bias), q/k `RMSNorm`, `RoPE`, KV, attention,
//! output projection, `RMSNorm`, fused gate/up `SwiGLU` and down projection, with optional `LoRA`
//! overlays on the four projections; shared by the neural, voice and rewrite engines.
