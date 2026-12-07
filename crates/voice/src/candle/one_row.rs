//! Which products of ONE row the decoder of a voice model fuses ([`OneRowOps`]): the policy of the
//! decode step of a single sequence, chosen per model.
//!
//! # The rule
//!
//! The parity gates decide. The fused products of one row (the input norm inside the QKV product,
//! the post-attention norm with the gate/up product and `silu(gate) * up`, the residual adds inside
//! `o_proj` and `down_proj`, the final norm inside the head, and the whole attention of the step
//! in one dispatch) save dispatches (twelve per layer composed, six with the four products, five
//! with the attention) and round once where the composed code rounds twice, and they sum over `K`
//! in the order of the matrix-vector kernel, not the order of the composed products. That is
//! enough to move a near tie of a greedy decode, and which clip moves depends on the exact set of
//! the fused products (see below). So the products that a model fuses by default are the set that
//! satisfies both:
//!
//! 1. **it pays**: every product of the set gains at least 3 % per token in the set, measured as
//!    what taking it out of the set costs (p50 and p10 of `bench_one_row_products`: the variants in
//!    one process, interleaved, the order rotated every round, under `with-bench-lock`; the product
//!    alone against the composed layers is in the same table);
//! 2. **it is parity neutral**: the set leaves every result of the product replay as the composed
//!    code leaves it (the real worker loop over the 42 transcripts of `golden/voice/real_engine`
//!    per pack) with the neural accelerators, without them and with their kernels failing to build.
//!
//! A product that moves a replay result that the composed code kept is **opt-in** for that model
//! (`CHIME_CANDLE_ONE_ROW`), whatever it gains.
//!
//! # The key
//!
//! The model's own configuration: the hidden size of the text decoder, which separates what a
//! decode step is bound by. A step of the 0.6B decoder (hidden size 1024) is bound by the number
//! of dispatches and their dependent latency, which the fused products cut in half; a step of the
//! Pro decoder (hidden size 2048, three-bit weights) is bound by reading the weights, which fusing
//! does not change. A decoder of any other size is not in the table: it gets none until the A/B
//! and the replay above have been run for it and the table says so. (The acoustic adapter of the
//! Pro pack touches the encoder only: its decoder is the Pro decoder, and the Pro pack with the
//! adapter is the configuration that the product ships.)
//!
//! # The table
//!
//! | decoder | fused by default | why |
//! |---|---|---|
//! | hidden 1024 (voice 0.6B) | norm + QKV, gate/up, residual adds, the attention of the step | the three products gain 4 to 14 % each in the set (together 16 to 18 % per token); the attention saves 2 to 3 us a layer, 3.4 to 5.8 % of the 1.6 ms step (the kernel, locked) and 5 to 7 % per token in the A/B of the whole decoder (WS-O7C, two loaded sessions); the head did not gain (one dispatch of 172); the replay is 42 of 42 with them and without the accelerators (where the attention is not asked: `DecodeSwitch::Auto`) |
//! | any other (voice Pro) | none | no product gains 3 % on Pro (all of the four together -2.2 % at p50, +1.0 % at p10: bandwidth bound); the attention saves the same 2 to 3 us a layer, 1.7 to 3.0 % of its 3.1 to 3.3 ms step, and 0 to 5 % per token in the A/B of the whole decoder (two loaded sessions): not shown to cross the line; and the norm + QKV and the residual products move `zh_tech_01` of the Pro pack with the adapter (39 of 42) where the composed code keeps 42 |
//!
//! The environment variable `CHIME_CANDLE_ONE_ROW` replaces the table as a whole (a list of
//! `norm_linear`, `gate_up`, `residual`, `head`, `attention`, or `all` / `none`:
//! [`OneRowOps::parse`]), for the measurements that compare the products and for a field report
//! that needs the other behaviour. The measurements, with their conditions, are in the docs of
//! `decoder.rs` (Numerics).

use chime_candle::ops::{FusionPolicy, OneRowOps};

use crate::model_config::VoiceModelConfig;

/// The hidden size of the text decoder of the 0.6B pack.
const SMALL_DECODER_HIDDEN: usize = 1024;

/// What the table fuses for the decoder of the 0.6B pack: the input norm with the QKV product, the
/// post-attention norm with the gate/up product and `silu(gate) * up`, the residual adds of
/// `o_proj` and `down_proj` (each of them on every GPU: the matrix-vector kernel of one row is the
/// same on all of them), and the attention of the step in one dispatch (where the switch of the
/// kit lets the GPU have it: with the neural accelerators). **Not the head** (the final norm with
/// the head product): it is one dispatch of 172 per step and did not gain 3 % there.
pub(super) const SMALL_DECODER: OneRowOps = OneRowOps {
    norm_linear: true,
    gate_up: true,
    residual: true,
    head: false,
    attention: true,
    residual_everywhere: true,
};

/// The products of one row that the decoder of the model `cfg` describes fuses unless
/// `CHIME_CANDLE_ONE_ROW` says otherwise: [`SMALL_DECODER`] for the decoder of the 0.6B pack
/// (hidden size 1024), none for the others (the Pro decoder, hidden size 2048, and any size that
/// has not been measured).
pub(super) fn default_for(cfg: &VoiceModelConfig) -> OneRowOps {
    match cfg.text.hidden_size {
        SMALL_DECODER_HIDDEN => SMALL_DECODER,
        _ => OneRowOps::NONE,
    }
}

/// The fusion policy of the decoder of the model `cfg` describes: the environment's choice of the
/// fusions of more rows, this module's choice for the products of one row,
/// `CHIME_CANDLE_ONE_ROW` over it ([`FusionPolicy::decode_with`]).
pub(super) fn policy(cfg: &VoiceModelConfig) -> FusionPolicy {
    FusionPolicy::decode_with(default_for(cfg))
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use chime_candle::ops::one_row_override;

    use super::{OneRowOps, SMALL_DECODER, VoiceModelConfig, default_for, policy};

    /// The configuration of a text decoder of `hidden` units (the other fields are those of the
    /// shipped packs).
    fn config(hidden: usize) -> VoiceModelConfig {
        serde_json::from_value(serde_json::json!({
            "format": "chime-qwen3-asr-mlx-v1",
            "quantization": {"mode": "affine", "group_size": 64, "audio_bits": 8,
                             "embed_bits": 8, "decoder_bits": 4},
            "eos_token_ids": [1],
            "audio": {"num_mel_bins": 128, "d_model": 896, "downsample_hidden_size": 480,
                      "encoder_attention_heads": 14, "encoder_ffn_dim": 3584,
                      "encoder_layers": 18, "max_source_positions": 1500, "n_window": 50,
                      "n_window_infer": 800, "output_dim": hidden},
            "text": {"vocab_size": 51648, "hidden_size": hidden, "intermediate_size": hidden * 3,
                     "num_hidden_layers": 28, "num_attention_heads": 16,
                     "num_key_value_heads": 8, "head_dim": 128, "rms_norm_eps": 1e-6,
                     "rope_theta": 1e6}
        }))
        .unwrap()
    }

    /// The table: the decoder of the 0.6B pack (1024) fuses the norm + QKV, the gate/up and the
    /// residual products of one row and the attention of the step, and not the head; the Pro
    /// decoder (2048) and a size that was never measured fuse none.
    #[test]
    fn the_table_fuses_the_small_decoder_and_nothing_else() {
        // the products that the measurements name (the head is not one of them)
        assert_eq!(
            default_for(&config(1024)),
            OneRowOps {
                norm_linear: true,
                gate_up: true,
                residual: true,
                head: false,
                attention: true,
                residual_everywhere: true,
            }
        );
        assert_eq!(SMALL_DECODER, default_for(&config(1024)));
        // the Pro decoder (2048) among the sizes that fuse none
        for hidden in [512, 768, 1536, 2048, 2560, 4096] {
            assert_eq!(default_for(&config(hidden)), OneRowOps::NONE, "{hidden}");
        }
    }

    /// The policy of a decoder is its table entry for the products of one row, replaced as a
    /// whole by `CHIME_CANDLE_ONE_ROW` when that is set, and the environment's choice
    /// (`CHIME_CANDLE_FUSION`, everything on by default) for the products of more rows.
    #[test]
    fn the_policy_is_the_table_entry_unless_the_environment_replaces_it() {
        for hidden in [1024, 2048] {
            let cfg = config(hidden);
            let expected = one_row_override().unwrap_or_else(|| default_for(&cfg));
            assert_eq!(policy(&cfg).one_row, expected, "{hidden}");
            assert_eq!(
                (
                    policy(&cfg).norm_linear,
                    policy(&cfg).gate_up,
                    policy(&cfg).residual
                ),
                {
                    let all = chime_candle::ops::FusionPolicy::default();
                    (all.norm_linear, all.gate_up, all.residual)
                },
                "{hidden}: the products of more rows are the environment's"
            );
        }
    }
}
