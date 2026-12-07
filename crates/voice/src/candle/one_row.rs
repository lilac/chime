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
//! Pro decoder (hidden size 2048) reads about twice the weights, so what a dispatch saves is a
//! smaller part of it. A decoder of any other size is not in the table: it gets none until the A/B
//! and the replay above have been run for it and the table says so. (The acoustic adapter of the
//! Pro pack touches the encoder only: its decoder is the Pro decoder, and the Pro pack with the
//! adapter is the configuration that the product ships.)
//!
//! The key is the hidden size alone on purpose: the packs that ship match on it, and a key with
//! the bit widths in it would switch the table off, silently, for a shipped pack whose widths
//! changed. The price is that a pack with the SAME hidden size and other weights or other bit
//! widths (a retrained or requantized 0.6B decoder, a Pro decoder at another mix of 3, 4 and 6
//! bits) takes the entry of that size without asking, although the entry was validated as a set
//! on the shipped weights and the near ties of a greedy decode move with the exact set AND the
//! exact weights. Such a pack must be replayed before it ships (rule 2 above: the worker over the
//! 42 transcripts of the pack with the accelerators, without them and with their kernels failing
//! to build, against the transcripts of the real engine for the same pack; the section "Shipping
//! a new pack" of `crates/candle/README.md` has the recipe), and its entry, or the key, changed
//! when a transcript moves. A decoder of another size already gets none. A test pins the part
//! that a test can see: the real configurations of the shipped packs select their entries
//! (`the_real_configs_of_the_shipped_packs_select_their_entries_of_the_table`, with the
//! fixtures).
//!
//! # The table
//!
//! Measured on the final fork snapshot (`7733495a`), M5 Max, `with-bench-lock` on AC power, the 15
//! s clip, the loop of the product (a step runs ahead of the host), `bench_one_row_products`: the
//! variants in one process, the order rotated every round, 40 to 60 rounds of 3 decodes. "Costs"
//! is what taking the product out of the set adds to the time per token; the p50, the p10 and the
//! median of the per-round ratios agree within a third of a point in the quiet sessions below.
//! INDICATIVE (a shared machine, the GPU round trip read 250 to 280 us at the start of the sessions
//! with no one else on it, load 2 to 4; the Pro part of one of them ran while another agent
//! compiled).
//!
//! | decoder | fused by default | why |
//! |---|---|---|
//! | hidden 1024 (voice 0.6B) | norm + QKV, gate/up, residual adds, the attention of the step | out of the set each costs: norm + QKV 4.2 % (3.9 to 4.6 % in two sessions), gate/up 13.8 %, residual adds 7.2 %, attention 5.1 %; the set takes the step from 1.59 to 1.22 ms (-23 %); the head costs 0.4 % (one dispatch of 172: not in the set); the replay is 42 of 42 with the set, without the accelerators and with their kernels failing to build (where the attention of the step is not asked: `DecodeSwitch::Auto`) |
//! | hidden 2048 (voice Pro) | gate/up | alone it gains 4.0 to 4.4 % per token (two quiet sessions; 2.2 to 2.5 % in a third that read the composed layers 3 % slower), the attention of the step alone 2.9 to 3.6 % but only 2.0 to 3.1 % on top of the gate/up product (the kernel saves the same 2 to 3 us a layer in every model, which is a smaller part of a 2.7 ms step: not shown to cross the line), the head -0.3 %; the replay is 42 of 42 (Pro) and 42 of 42 with the adapter, as the composed code. NOT in the set, because they move `zh_tech_01` of the Pro pack with the adapter (39 of 42 where the composed code keeps 42: the near tie "4D算量化" / "4D简化"): norm + QKV and the residual adds, which are what takes the step from -6 % to -17 % (`CHIME_CANDLE_ONE_ROW=all`: opt-in) |
//! | any other | none | not measured |
//!
//! # The waiver: the residual add of one row on every GPU
//!
//! Both entries say `residual_everywhere: true`: the residual add of ONE row is fused into the
//! `o_proj` and `down_proj` products on every GPU, where the residual add of more rows is fused
//! only on a GPU with the neural accelerators (`ops::residual_fusion_allowed`). For the 0.6B
//! decoder that is part of the set above (the Pro entry does not fuse the residual adds, so for it
//! the field matters only under `CHIME_CANDLE_ONE_ROW=all`). It is a waiver and not a result: the
//! replay of the product (the worker over the 42 transcripts of each pack) ran on an M5 with the
//! accelerators on, off (`CANDLE_METAL_DISABLE_NAX=1`) and with their kernels failing to build
//! (`CANDLE_METAL_NAX_FAIL_BUILD=1`), and the last two change the kernels of the products of more
//! rows, not the kernel of one row; no M1 to M4 has run it. The argument is that the kernel of one
//! row does not depend on the generation of the GPU (`OneRowOps::residual_everywhere` says what
//! it rests on). `CHIME_CANDLE_ONE_ROW=nax`, or an entry with `residual_everywhere: false`,
//! restores the conservative behaviour (the residual add of one row stays a separate dispatch
//! where there are no accelerators) and gives up, on those GPUs, the 7 to 9 % of the step of the
//! 0.6B decoder that the residual adds are worth (7.2 % in the sessions above): replay the three
//! packs on an M1 to M4 when one is at hand, and make the entries say what it showed.
//!
//! # The environment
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

/// The hidden size of the text decoder of the Pro pack (with or without its acoustic adapter).
const PRO_DECODER_HIDDEN: usize = 2048;

/// What the table fuses for the decoder of the Pro pack: the post-attention norm with the gate/up
/// product and `silu(gate) * up`. Not the norm + QKV and the residual adds (they move the near tie
/// `zh_tech_01` of the replay of the pack with the adapter), not the attention of the step (it
/// does not cross the 3 % line on top of the gate/up product) and not the head (it costs
/// nothing and gains nothing).
pub(super) const PRO_DECODER: OneRowOps = OneRowOps {
    norm_linear: false,
    gate_up: true,
    residual: false,
    head: false,
    attention: false,
    residual_everywhere: true,
};

/// The products of one row that the decoder of the model `cfg` describes fuses unless
/// `CHIME_CANDLE_ONE_ROW` says otherwise: [`SMALL_DECODER`] for the decoder of the 0.6B pack
/// (hidden size 1024), [`PRO_DECODER`] for the Pro pack (hidden size 2048), none for any size
/// that has not been measured.
pub(super) fn default_for(cfg: &VoiceModelConfig) -> OneRowOps {
    match cfg.text.hidden_size {
        SMALL_DECODER_HIDDEN => SMALL_DECODER,
        PRO_DECODER_HIDDEN => PRO_DECODER,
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

    use super::{OneRowOps, PRO_DECODER, SMALL_DECODER, VoiceModelConfig, default_for, policy};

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
    /// decoder (2048) fuses the gate/up product only; a size that was never measured fuses none.
    #[test]
    fn the_table_has_the_two_measured_decoders_and_nothing_else() {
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
        // the Pro decoder: the one product that gains where the replay keeps its near tie
        assert_eq!(
            default_for(&config(2048)),
            OneRowOps {
                norm_linear: false,
                gate_up: true,
                residual: false,
                head: false,
                attention: false,
                residual_everywhere: true,
            }
        );
        assert_eq!(PRO_DECODER, default_for(&config(2048)));
        // the sizes that were not measured fuse none
        for hidden in [512, 768, 1536, 2560, 4096] {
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
