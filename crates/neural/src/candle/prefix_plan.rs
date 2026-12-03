//! Prefix-reuse planner (ownership: WS-N). Empty in the landing skeleton.
//!
//! To come: `PrefixState`, `PrefixPlan`, `lora_signature` and `plan_prefix`: the pure integer logic
//! that decides how much of a cached prefix survives a new target (`LoRA` signature
//! `round(1000 * scale)`, common prefix, last-token refresh), pinned by the `prefix_cache_ops`
//! golden.
