//! Candle audio tower (ownership: WS-V1). Empty in the landing skeleton.
//!
//! To come: the three stride-2 `conv2d` stages over the NHWC `f16` mel, `conv_out`, the sinusoidal
//! positional table, the 8-second window block-attention encoder (`d_model` 896 / 1024) and the
//! projector, validated stage by stage against the `conv.*`, `enc.*` and `audio.*` goldens.
