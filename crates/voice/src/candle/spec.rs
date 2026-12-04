//! Speculative decoding of the candle ASR device (ownership: WS-V2). Empty in the landing
//! skeleton.
//!
//! To come: the lossless verify loop over the shared drafters of `crate::spec_decode`
//! (`PreviewVerifyDrafter`, `PromptLookupDrafter`) and the `EAGLE` drafter of `eagle.rs`, bit-exact
//! with cold greedy decoding (`decode_greedy` with `verify_draft`, `deliver_speculative`).
