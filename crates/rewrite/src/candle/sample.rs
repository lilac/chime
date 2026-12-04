//! Next-token selection for the candle decoder (ownership: WS-R). Empty in the landing skeleton.
//!
//! To come: device-side greedy argmax for `temperature <= 1e-5` (only a scalar crosses back) and
//! the `f32` logits readback that feeds `crate::sample_from_host_logits` for every other
//! temperature, so all backends sample identically from the same host logits.
