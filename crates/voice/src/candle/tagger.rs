//! Candle edit-tagging network (ownership: WS-E): the tensor half of the bidirectional edit
//! tagger, the counterpart of `edit_tagger_mlx.rs`.
//!
//! ```text
//! ids [S] -> embedding (4-bit, bf16 scales) -> 6 x unmasked Qwen3 block (kit `BidirEncoder`) -> RMS norm
//!         -> h_all [1, S, 1024]
//! h_all[atom_pos] -> f32 -> action_head [A,4]   punct_head [A,7]   (+ legacy prior shift)
//! h_all[0]        -> f32 -> utt_head    [1,3]
//! h_all[ent_pos]  -> f32 -> ent_k [E,256];  h_atoms -> ent_q [A,256];  ptr = q_e k_all^T [A,E(+1)]
//! ```
//!
//! ONE unmasked bidirectional forward per call, no KV cache; the decisions (`argmax`) are taken on
//! the host from the small head outputs, with the first index winning ties like the reference
//! engine. Everything above this file (atomization, BPE input encoding, `DEL`-margin guards,
//! prosody invariants, reconstruction) is the shared policy of `edit_tagger.rs`.
//!
//! # Numerics
//!
//! The reference engine runs the backbone in `bf16` (the pack stores `bf16` scales, biases and
//! norms) and the heads in `f32`. This implementation computes the backbone in the dtype chosen at
//! load ([`CandleTaggerNet::load_on`]); the default is `F32` on every device (see
//! [`default_dtype`]). An `F32` backbone also dequantizes the embedding rows exactly (the table's
//! scales and biases follow the backbone dtype), so the whole forward equals an independent `f32`
//! evaluation of the pack (the numpy truth of the oracle) to a few `1e-5` relative on the CPU and
//! on Metal (on a GPU with the neural accelerators: with TF32 off, see the last section), while the
//! reference engine's own `bf16` rounding differs from that truth by up to `0.18` on the logits and
//! `0.77` on the hidden states. `BF16` is available and reproduces the
//! reference's kind of noise (about 1.5 times its size, since the rounding points differ). Heads
//! are `F32` either way. The gates are the dumps of the real engine: decisions equal and every
//! tensor within `golden/voice/tolerances.json` `edit_tagger.candle_tol` (tests in `tests.rs`).
//!
//! The legacy `v0.25.0` pack bakes `-ln(w)` into `action_head.2.bias` (flagged by
//! `bayes_action_prior_weights`) but not into `punct_head.2.bias`; the missing shift is applied
//! at load, exactly as `edit_tagger_mlx.rs` does it.
//!
//! # TF32 on the neural accelerators
//!
//! The backbone's `F32` products of several rows reach the neural accelerators of the M5 only at
//! the precision of TF32 (10 bits of mantissa for both operands, `f32` accumulation: about 4e-4 of
//! the largest value away from the exact product and 0.9996 of it on average in the kit's test of a
//! 4-bit matrix, where `f32` is 2e-7 away). A load with an `F32` backbone asks for it on a GPU that
//! has the accelerators (`chime_candle::tf32::allow_for`, the policy of the kit and its one switch:
//! a decision of the maintainer of 2026-12-08, and an explicit `CANDLE_METAL_ALLOW_TF32` in the
//! environment wins); a `BF16` or `F16` backbone, the CPU and every other GPU compute as before.
//!
//! On the real pack (`tf32_against_f32_on_the_real_pack`, two processes with
//! `CANDLE_METAL_ALLOW_TF32=0` and `=1`) the hidden states of the 12 dumped drafts differ from
//! those of `f32` by 2.6e-4 of their rms, the tensors of the heads by 0.7e-4 to 2.8e-4 (slope of
//! the TF32 values on the `f32` ones: 1.0000), no per-atom argmax of the heads changes, and the
//! decisions of the 12 dumped drafts, of the 17 `ab_tagger` cases and of 600 synthetic drafts are
//! the same as with `f32` (a wider sample of the review, 3,029 short drafts and 220 long ones, had
//! one decision of a long draft that moved, a comma: `chime_candle::tf32` has the numbers). The
//! tensors of an `F32` backbone on such a GPU are TF32 numbers, so the tests that compare them
//! with a reference on a GPU that may have TF32 in force use a tolerance that is right for it
//! (`tf32::may_apply`).

use std::path::{Path, PathBuf};

use chime_candle::{
    bidir::{BidirConfig, BidirEncoder, MlpHead, gather_rows, linear_f32},
    block::{BlockConfig, Qwen3Block},
    device::{self, DType, Device, Tensor},
    embedding::Embedding,
    loader::{RawTensors, load_raw_tensors_with, take},
    profile,
    quant::{Linear, QuantSpec},
    tf32,
};

use crate::{
    TagHeads, TaggerNet, VoiceError,
    edit_tagger::{EditTaggerConfig, LEGACY_V25_PUNCT_PRIOR_WEIGHTS},
};

/// Classes of the action head (`KEEP`, `DEL`, `SUB_B`, `SUB_I`).
const ACTIONS: usize = 4;
/// Classes of the punctuation head (`""`, `，`, `。`, `？`, `！`, `、`, `；`).
const PUNCTS: usize = 7;
/// Classes of the utterance head (`NORMAL`, `ABORT`, `REWRITE`).
const UTTS: usize = 3;
/// Positions the `RoPE` tables cover; the shared encoder truncates inputs to 384 tokens.
const MAX_POSITIONS: usize = 1024;

/// Candle edit-tagging network: the 6-layer bidirectional backbone and the four heads.
#[derive(Debug)]
pub struct CandleTaggerNet {
    embed: Embedding,
    encoder: BidirEncoder,
    action_head: MlpHead,
    punct_head: MlpHead,
    utt_head: MlpHead,
    ent_q: Linear,
    ent_k: Linear,
    /// Learned `NULL` entity key `[1, dim]` (`F32`), when the pack has one.
    null_ent_key: Option<Tensor>,
}

/// The activation dtype of the backbone when the caller does not choose one.
///
/// `F32` on every device: the reference engine's `bf16` rounding is noise around the real-valued
/// function the weights define, and the `F32` pipeline computes that function (it matches an
/// independent `f32` evaluation to a few `1e-5` relative where its products are computed at the
/// precision of `f32`, with 10 to 1000 times less error than the reference engine; on a GPU with
/// the neural accelerators the products of four or more rows are TF32 by default, which moves the
/// hidden states by 2.6e-4 of their rms: the module documentation, last section), runs the same
/// kernels on every device (the CPU and Metal give the same decisions at the precision of `f32`)
/// and is as fast as `BF16` on a 6-layer model that reads 85 MB of weights per call.
#[must_use]
pub const fn default_dtype(_device: &Device) -> DType {
    DType::F32
}

fn fail(what: &str) -> impl FnOnce(device::Error) -> VoiceError + '_ {
    move |e| VoiceError::Backend {
        backend: "candle",
        message: format!("edit tagger: {what}: {e}"),
    }
}

fn spec(bits: i32, group_size: i32) -> Result<QuantSpec, VoiceError> {
    let conv = |v: i32, what: &str| {
        usize::try_from(v)
            .ok()
            .filter(|&v| v > 0)
            .ok_or_else(|| VoiceError::InvalidPack(format!("edit tagger: invalid {what} {v}")))
    };
    Ok(QuantSpec::new(
        conv(bits, "quantization bits")?,
        conv(group_size, "quantization group size")?,
    ))
}

/// The safetensors file of an edit-tagger pack directory.
fn pack_file(dir: &Path) -> Result<PathBuf, VoiceError> {
    ["model.safetensors", "edit_tagger_fp16.safetensors"]
        .into_iter()
        .map(|n| dir.join(n))
        .find(|p| p.is_file())
        .ok_or_else(|| {
            VoiceError::InvalidPack(format!(
                "missing edit_tagger safetensors in {}",
                dir.display()
            ))
        })
}

/// The quantization of the layers and of the embedding table (`None`: a dense pack).
fn quant_specs(
    cfg: &EditTaggerConfig,
) -> Result<(Option<QuantSpec>, Option<QuantSpec>), VoiceError> {
    let Some(q) = cfg.quantization.as_ref() else {
        return Ok((None, None));
    };
    Ok((
        Some(spec(q.bits, q.group_size)?),
        Some(spec(
            q.embed_bits.unwrap_or(q.bits),
            q.embed_group_size.unwrap_or(q.group_size),
        )?),
    ))
}

/// The rows of a quantized table are dequantized in the dtype of its scales: keep the scales and
/// biases of the embedding in the dtype the backbone computes in, so that an `F32` backbone starts
/// from the exact rows and a `BF16` one rounds them like the reference engine.
fn embedding_follows(raw: &mut RawTensors, dtype: DType) -> device::Result<()> {
    for part in ["scales", "biases"] {
        let key = format!("model.embed_tokens.{part}");
        if let Some(t) = raw.get(&key)
            && t.dtype() != dtype
        {
            let converted = t.to_dtype(dtype)?;
            raw.insert(key, converted);
        }
    }
    Ok(())
}

impl CandleTaggerNet {
    /// Loads the pack in `dir` onto `device` and computes the backbone in `dtype`.
    ///
    /// Used by [`TaggerNet::load`] with the process-default device and [`default_dtype`], and by
    /// the tests to compare devices and dtypes.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] when the safetensors file or a tensor is missing, when shapes
    /// disagree with `cfg`, or when a head does not have the documented class count.
    pub(super) fn load_on(
        dir: &Path,
        cfg: &EditTaggerConfig,
        device: &Device,
        dtype: DType,
    ) -> Result<Self, VoiceError> {
        let _profile = profile::scope("tagger load");
        // An `F32` backbone on a GPU with the neural accelerators runs its products of several
        // rows there at the precision of TF32 (the policy of the kit decides, see the module
        // docs; the decision of a load is of no use to the caller).
        let _ = tf32::allow_for(tf32::Engine::Tagger, device, dtype);
        // The pipelines of the encoder are created on background threads while the weights load
        // (best effort: the handle is dropped, a failed warm-up never fails the load).
        let spawn = profile::span("prewarm.spawn");
        drop(device::prewarm(device, device::manifests::EDIT_TAGGER));
        drop(spawn);
        let weights_span = profile::span("weights");
        let mut raw: RawTensors = load_raw_tensors_with(
            &pack_file(dir)?,
            device,
            &Qwen3Block::load_options("model.layers", cfg.num_hidden_layers),
        )
        .map_err(fail("load safetensors"))?;
        drop(weights_span);
        let (layer_spec, embed_spec) = quant_specs(cfg)?;
        let embed_span = profile::span("embedding");
        embedding_follows(&mut raw, dtype).map_err(fail("embedding"))?;
        let embed = Embedding::load(&mut raw, "model.embed_tokens", embed_spec)
            .map_err(fail("embedding"))?;
        drop(embed_span);
        if embed.dim() != cfg.hidden_size {
            return Err(VoiceError::InvalidPack(format!(
                "edit tagger: embedding width {} but hidden_size {}",
                embed.dim(),
                cfg.hidden_size
            )));
        }
        let encoder_span = profile::span("encoder");
        let encoder = BidirEncoder::load(
            &mut raw,
            BidirConfig {
                block: BlockConfig {
                    hidden: cfg.hidden_size,
                    n_heads: cfg.num_attention_heads,
                    n_kv_heads: cfg.num_key_value_heads,
                    head_dim: cfg.head_dim,
                    intermediate: cfg.intermediate_size,
                    rms_eps: cfg.rms_norm_eps,
                },
                layers: cfg.num_hidden_layers,
                rope_theta: cfg.rope_theta,
                max_positions: MAX_POSITIONS,
            },
            layer_spec,
            dtype,
        )
        .map_err(fail("backbone"))?;
        drop(encoder_span);

        let heads_span = profile::span("heads");
        let action_head = MlpHead::load(&mut raw, "action_head").map_err(fail("action_head"))?;
        let mut punct_head = MlpHead::load(&mut raw, "punct_head").map_err(fail("punct_head"))?;
        // Legacy `v0.25.0` exports baked `-ln(w)` into `action_head.2.bias` (indicated by
        // `bayes_action_prior_weights`) but omitted `-ln(w)` on `punct_head.2.bias`, inflating
        // comma odds `5.14x` over `NONE`; apply the exact Bayes prior correction at load time
        // whenever `bayes_punct_prior_weights` is not already baked (as `edit_tagger_mlx.rs`).
        if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
            let shift: Vec<f32> = LEGACY_V25_PUNCT_PRIOR_WEIGHTS
                .iter()
                .map(|w| -w.ln())
                .collect();
            punct_head
                .shift_output_bias(&shift)
                .map_err(fail("punct_head Bayes prior shift"))?;
        }
        let ent_q = linear_f32(&mut raw, "ent_q").map_err(fail("ent_q"))?;
        let ent_k = linear_f32(&mut raw, "ent_k").map_err(fail("ent_k"))?;
        let null_ent_key = if raw.contains_key("null_ent_key") {
            let key = take(&mut raw, "null_ent_key")
                .and_then(|k| k.to_dtype(DType::F32))
                .map_err(fail("null_ent_key"))?;
            let dim = key.elem_count();
            Some(key.reshape((1, dim)).map_err(fail("null_ent_key"))?)
        } else {
            None
        };
        let utt_head = MlpHead::load(&mut raw, "utt_head").map_err(fail("utt_head"))?;
        drop(heads_span);

        for (name, got, want) in [
            ("action_head", action_head.out_features(), ACTIONS),
            ("punct_head", punct_head.out_features(), PUNCTS),
            ("utt_head", utt_head.out_features(), UTTS),
        ] {
            if got != want {
                return Err(VoiceError::InvalidPack(format!(
                    "edit tagger: `{name}` has {got} classes, expected {want}"
                )));
            }
        }
        Ok(Self {
            embed,
            encoder,
            action_head,
            punct_head,
            utt_head,
            ent_q,
            ent_k,
            null_ent_key,
        })
    }

    /// The backbone and the heads up to the logits, all still on the device.
    fn forward_heads(
        &self,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
    ) -> device::Result<HeadTensors> {
        if ids.is_empty() {
            return Err(device::Error::Msg("no tokens".into()));
        }
        if atom_pos.is_empty() {
            return Err(device::Error::Msg("no atoms".into()));
        }
        let tokens = self.embed.lookup_batch(ids, 1, ids.len())?;
        let h_all = self.encoder.forward(&tokens)?; // [1, S, D]
        let h_atoms = gather_rows(&h_all, atom_pos)?; // [A, D] f32
        let h_bos = gather_rows(&h_all, &[0])?; // [1, D] f32
        let act = self.action_head.forward(&h_atoms)?; // [A, 4]
        let pnc = self.punct_head.forward(&h_atoms)?; // [A, 7]
        let utt = self.utt_head.forward(&h_bos)?; // [1, 3]
        let pointer = if ent_pos.is_empty() {
            None
        } else {
            let h_ents = gather_rows(&h_all, ent_pos)?; // [E, D] f32
            let q_e = self.ent_q.forward(&h_atoms)?; // [A, 256]
            let k_e = self.ent_k.forward(&h_ents)?; // [E, 256]
            let k_all = match &self.null_ent_key {
                Some(null) => Tensor::cat(&[null, &k_e], 0)?,
                None => k_e,
            };
            let logits = q_e.matmul(&k_all.t()?.contiguous()?)?; // [A, E] or [A, 1 + E]
            Some(PointerTensors { q_e, k_all, logits })
        };
        Ok(HeadTensors {
            h_all,
            h_atoms,
            act,
            pnc,
            utt,
            pointer,
        })
    }

    /// Everything the heads produced, on the host (the golden tests compare these tensors).
    #[cfg(test)]
    pub(super) fn taps(
        &self,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
    ) -> Result<Taps, VoiceError> {
        let t = self
            .forward_heads(ids, atom_pos, ent_pos)
            .map_err(fail("forward"))?;
        let host = |t: &Tensor| -> Result<Vec<f32>, VoiceError> {
            t.to_device(&Device::Cpu)
                .and_then(|t| t.to_dtype(DType::F32))
                .and_then(|t| t.flatten_all())
                .and_then(|t| t.to_vec1::<f32>())
                .map_err(fail("readback"))
        };
        Ok(Taps {
            h_all: host(&t.h_all)?,
            h_atoms: host(&t.h_atoms)?,
            act: host(&t.act)?,
            pnc: host(&t.pnc)?,
            utt: host(&t.utt)?,
            q_e: t.pointer.as_ref().map(|p| host(&p.q_e)).transpose()?,
            k_all: t.pointer.as_ref().map(|p| host(&p.k_all)).transpose()?,
            ptr: t.pointer.as_ref().map(|p| host(&p.logits)).transpose()?,
        })
    }
}

/// The pointer head's tensors: queries of the atoms, keys of the entities (with the `NULL` key
/// first when the pack has one) and their dot products.
#[cfg_attr(not(test), allow(dead_code))]
struct PointerTensors {
    q_e: Tensor,
    k_all: Tensor,
    logits: Tensor,
}

/// The device-side outputs of one tagging pass (`h_all`, `h_atoms`, `q_e` and `k_all` are read by
/// the test taps only).
#[cfg_attr(not(test), allow(dead_code))]
struct HeadTensors {
    h_all: Tensor,
    h_atoms: Tensor,
    act: Tensor,
    pnc: Tensor,
    utt: Tensor,
    pointer: Option<PointerTensors>,
}

/// The host copy of every tensor of one pass (test taps; `h_all` is `[S, 1024]` row-major, the
/// others are as documented in `golden/voice/README.md`).
#[cfg(test)]
#[derive(Debug)]
pub(super) struct Taps {
    pub h_all: Vec<f32>,
    pub h_atoms: Vec<f32>,
    pub act: Vec<f32>,
    pub pnc: Vec<f32>,
    pub utt: Vec<f32>,
    pub q_e: Option<Vec<f32>>,
    pub k_all: Option<Vec<f32>>,
    pub ptr: Option<Vec<f32>>,
}

/// Index of the largest value; the FIRST of equal values wins and a `NaN` never does (the
/// reference engine's `argmax` returns the lowest index on ties).
fn argmax(row: &[f32]) -> i32 {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    i32::try_from(best).unwrap_or(i32::MAX)
}

impl TaggerNet for CandleTaggerNet {
    fn load(dir: &Path, cfg: &EditTaggerConfig) -> Result<Self, VoiceError> {
        let device = device::default_device();
        let dtype = default_dtype(&device);
        Self::load_on(dir, cfg, &device, dtype)
    }

    fn tag(
        &self,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
    ) -> Result<TagHeads, VoiceError> {
        let t = self
            .forward_heads(ids, atom_pos, ent_pos)
            .map_err(fail("forward"))?;
        // ONE readback: the small outputs are concatenated on the device, so the call waits for
        // the GPU once.
        let mut parts = vec![
            t.act.flatten_all(),
            t.pnc.flatten_all(),
            t.utt.flatten_all(),
        ];
        if let Some(p) = &t.pointer {
            parts.push(p.logits.flatten_all());
        }
        let flat = parts
            .into_iter()
            .collect::<device::Result<Vec<Tensor>>>()
            .and_then(|parts| {
                let refs: Vec<&Tensor> = parts.iter().collect();
                Tensor::cat(&refs, 0)?.to_vec1::<f32>()
            })
            .map_err(fail("readback"))?;

        let atoms = atom_pos.len();
        let (act, rest) = flat.split_at(atoms * ACTIONS);
        let (pnc, rest) = rest.split_at(atoms * PUNCTS);
        let (utt, ptr) = rest.split_at(UTTS);

        let act_pred = act
            .as_chunks::<ACTIONS>()
            .0
            .iter()
            .map(|row| {
                // Structurally forbid SUB_B / SUB_I when no entities are supplied (KEEP/DEL only).
                if ent_pos.is_empty() {
                    argmax(&row[..2])
                } else {
                    argmax(row)
                }
            })
            .collect();
        let ptr_pred = t.pointer.as_ref().map(|_| {
            let columns = ptr.len() / atoms;
            ptr.chunks_exact(columns).map(argmax).collect()
        });
        Ok(TagHeads {
            act_logits: act.to_vec(),
            act_pred,
            punct_pred: pnc
                .as_chunks::<PUNCTS>()
                .0
                .iter()
                .map(|row| argmax(row))
                .collect(),
            utt_pred: argmax(utt),
            ptr_pred,
            has_null_slot: self.null_ent_key.is_some(),
        })
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::many_single_char_names,
    clippy::too_many_lines,
    clippy::needless_range_loop,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::type_complexity
)]
mod tests {
    //! Synthetic packs (random weights, no fixtures): the wiring around the backbone. The
    //! backbone itself is verified against an f64 reference in `chime_candle::bidir`, and the
    //! whole network against the real engine's dumps in `candle/tests.rs`.

    use std::{collections::HashMap, fs};

    use chime_candle::quant::AffineQTensor;
    use chime_nn::ComputeDevice;
    use safetensors::{Dtype, tensor::TensorView};
    use serde_json::json;

    use super::*;

    const HIDDEN: usize = 128;
    const INTER: usize = 192;
    const LAYERS: usize = 2;
    const VOCAB: usize = 300;
    const WIDTH: usize = 40;
    const ENT_DIM: usize = 24;

    fn noise(n: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        (0..n)
            .map(|_| {
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                let u = (x >> 40) as f32 / (1u64 << 24) as f32;
                (2.0 * u - 1.0) * scale
            })
            .collect()
    }

    /// `bf16` bit pattern (round to nearest even) of every value, little endian.
    fn bf16_bytes(v: &[f32]) -> Vec<u8> {
        v.iter()
            .flat_map(|x| {
                let bits = x.to_bits();
                let rounded = bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16;
                u16::try_from(rounded).unwrap().to_le_bytes()
            })
            .collect()
    }

    /// The value a `bf16` file stores for `x`.
    fn bf16_round(x: f32) -> f32 {
        let b = bf16_bytes(&[x]);
        f32::from_bits(u32::from(u16::from_le_bytes([b[0], b[1]])) << 16)
    }

    #[derive(Default)]
    struct Pack {
        tensors: Vec<(String, Dtype, Vec<usize>, Vec<u8>)>,
        /// The values dense tensors hold after the `bf16` rounding (for the host reference).
        values: HashMap<String, Vec<f32>>,
        seed: u64,
    }

    impl Pack {
        fn dense(&mut self, name: &str, shape: &[usize], scale: f32, offset: f32) {
            self.seed += 1;
            let n: usize = shape.iter().product();
            let v: Vec<f32> = noise(n, self.seed, scale)
                .iter()
                .map(|x| bf16_round(x + offset))
                .collect();
            self.set(name, shape, v);
        }

        fn set(&mut self, name: &str, shape: &[usize], v: Vec<f32>) {
            self.tensors.retain(|t| t.0 != name);
            self.tensors.push((
                name.to_string(),
                Dtype::BF16,
                shape.to_vec(),
                bf16_bytes(&v),
            ));
            self.values.insert(name.to_string(), v);
        }

        /// A 4-bit g64 affine-quantized projection `[n, k]` (`bf16` scales and biases).
        fn quantized(&mut self, name: &str, n: usize, k: usize) {
            self.seed += 1;
            let w = Tensor::from_vec(noise(n * k, self.seed, 0.35), (n, k), &Device::Cpu)
                .unwrap()
                .to_dtype(DType::BF16)
                .unwrap();
            let q = AffineQTensor::quantize(&w, 4, 64).unwrap();
            let words: Vec<u8> = q
                .weight()
                .flatten_all()
                .unwrap()
                .to_vec1::<u32>()
                .unwrap()
                .iter()
                .flat_map(|w| w.to_le_bytes())
                .collect();
            let (rows, packed) = q.weight().dims2().unwrap();
            self.tensors.push((
                format!("{name}.weight"),
                Dtype::U32,
                vec![rows, packed],
                words,
            ));
            for part in ["scales", "biases"] {
                let t = if part == "scales" {
                    q.scales()
                } else {
                    q.biases()
                };
                let shape = t.dims().to_vec();
                let v = t
                    .to_dtype(DType::F32)
                    .unwrap()
                    .flatten_all()
                    .unwrap()
                    .to_vec1::<f32>()
                    .unwrap();
                self.tensors
                    .push((format!("{name}.{part}"), Dtype::BF16, shape, bf16_bytes(&v)));
            }
        }

        fn write(&self, dir: &Path, file: &str) {
            let views: Vec<(String, TensorView<'_>)> = self
                .tensors
                .iter()
                .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
                .collect();
            safetensors::serialize_to_file(views, None, &dir.join(file)).unwrap();
        }
    }

    #[derive(Clone, Copy, Default)]
    struct Options {
        null_slot: bool,
        /// Write the dense `edit_tagger_fp16.safetensors` variant instead of the 4-bit pack.
        dense: bool,
        /// Override `action_head.2.bias`.
        action_bias: Option<[f32; ACTIONS]>,
    }

    fn build(opts: Options) -> (tempfile::TempDir, Pack) {
        let mut p = Pack::default();
        let proj = |p: &mut Pack, name: &str, n: usize, k: usize| {
            if opts.dense {
                p.dense(&format!("{name}.weight"), &[n, k], 0.35, 0.0);
            } else {
                p.quantized(name, n, k);
            }
        };
        if opts.dense {
            p.dense("model.embed_tokens.weight", &[VOCAB, HIDDEN], 1.0, 0.0);
        } else {
            p.quantized("model.embed_tokens", VOCAB, HIDDEN);
        }
        for l in 0..LAYERS {
            let n = format!("model.layers.{l}");
            p.dense(&format!("{n}.input_layernorm.weight"), &[HIDDEN], 0.3, 1.0);
            p.dense(
                &format!("{n}.post_attention_layernorm.weight"),
                &[HIDDEN],
                0.3,
                1.0,
            );
            p.dense(&format!("{n}.self_attn.q_norm.weight"), &[64], 0.3, 1.0);
            p.dense(&format!("{n}.self_attn.k_norm.weight"), &[64], 0.3, 1.0);
            proj(&mut p, &format!("{n}.self_attn.q_proj"), 256, HIDDEN);
            proj(&mut p, &format!("{n}.self_attn.k_proj"), 128, HIDDEN);
            proj(&mut p, &format!("{n}.self_attn.v_proj"), 128, HIDDEN);
            proj(&mut p, &format!("{n}.self_attn.o_proj"), HIDDEN, 256);
            proj(&mut p, &format!("{n}.mlp.gate_proj"), INTER, HIDDEN);
            proj(&mut p, &format!("{n}.mlp.up_proj"), INTER, HIDDEN);
            proj(&mut p, &format!("{n}.mlp.down_proj"), HIDDEN, INTER);
        }
        p.dense("model.norm.weight", &[HIDDEN], 0.3, 1.0);
        for (head, out) in [
            ("action_head", ACTIONS),
            ("punct_head", PUNCTS),
            ("utt_head", UTTS),
        ] {
            p.dense(&format!("{head}.0.weight"), &[WIDTH, HIDDEN], 0.3, 0.0);
            p.dense(&format!("{head}.0.bias"), &[WIDTH], 0.3, 0.0);
            p.dense(&format!("{head}.2.weight"), &[out, WIDTH], 0.5, 0.0);
            p.dense(&format!("{head}.2.bias"), &[out], 0.5, 0.0);
        }
        if let Some(b) = opts.action_bias {
            p.set("action_head.2.bias", &[ACTIONS], b.to_vec());
        }
        for e in ["ent_q", "ent_k"] {
            p.dense(&format!("{e}.weight"), &[ENT_DIM, HIDDEN], 0.3, 0.0);
            p.dense(&format!("{e}.bias"), &[ENT_DIM], 0.3, 0.0);
        }
        if opts.null_slot {
            p.dense("null_ent_key", &[ENT_DIM], 1.0, 0.0);
        }
        let dir = tempfile::tempdir().unwrap();
        p.write(
            dir.path(),
            if opts.dense {
                "edit_tagger_fp16.safetensors"
            } else {
                "model.safetensors"
            },
        );
        (dir, p)
    }

    /// `prior`: `(bayes_action_prior_weights, bayes_punct_prior_weights)` baked in the config.
    fn config(dense: bool, prior: (bool, bool)) -> EditTaggerConfig {
        let mut cfg = json!({
            "hidden_size": HIDDEN, "intermediate_size": INTER, "num_hidden_layers": LAYERS,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "rms_norm_eps": 1e-6, "rope_theta": 1e4,
        });
        if !dense {
            cfg["quantization"] = json!({"bits": 4, "group_size": 64, "embed_bits": 4,
                "embed_group_size": 64});
        }
        if prior.0 {
            cfg["bayes_action_prior_weights"] = json!([1.0, 2.2, 3.5, 3.0]);
        }
        if prior.1 {
            cfg["bayes_punct_prior_weights"] = json!([0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2]);
        }
        serde_json::from_value(cfg).unwrap()
    }

    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return v;
        }
        if let Ok(gpu) = device::select(ComputeDevice::Gpu) {
            v.push(gpu);
        }
        v
    }

    const IDS: [u32; 12] = [7, 21, 80, 80, 112, 3, 250, 91, 44, 6, 17, 120];
    const ATOMS: [usize; 6] = [1, 2, 4, 5, 8, 9];
    const ENTS: [usize; 2] = [10, 11];

    fn mlp(x: &[f64], rows: usize, p: &Pack, name: &str, out: usize) -> Vec<f64> {
        let v = |n: &str| -> Vec<f64> {
            p.values[&format!("{name}.{n}")]
                .iter()
                .map(|&x| f64::from(x))
                .collect()
        };
        let (w0, b0, w2, b2) = (v("0.weight"), v("0.bias"), v("2.weight"), v("2.bias"));
        let mut y = vec![0f64; rows * out];
        for r in 0..rows {
            let h: Vec<f64> = (0..WIDTH)
                .map(|j| {
                    let s: f64 = (0..HIDDEN)
                        .map(|i| x[r * HIDDEN + i] * w0[j * HIDDEN + i])
                        .sum();
                    let s = s + b0[j];
                    s / (1.0 + (-s).exp())
                })
                .collect();
            for c in 0..out {
                y[r * out + c] = b2[c] + (0..WIDTH).map(|j| h[j] * w2[c * WIDTH + j]).sum::<f64>();
            }
        }
        y
    }

    fn rows_of(h_all: &[f32], pos: &[usize]) -> Vec<f64> {
        pos.iter()
            .flat_map(|&p| {
                h_all[p * HIDDEN..(p + 1) * HIDDEN]
                    .iter()
                    .map(|&v| f64::from(v))
            })
            .collect()
    }

    fn assert_close(what: &str, got: &[f32], want: &[f64]) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            let tol = 2e-4 * w.abs().max(1.0);
            assert!(
                (f64::from(*g) - w).abs() < tol,
                "{what}[{i}]: got {g}, reference {w}"
            );
        }
    }

    fn host_argmax(row: &[f32]) -> i32 {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as i32
    }

    #[test]
    fn the_heads_read_the_backbone_at_the_documented_positions() {
        for dense in [false, true] {
            for null_slot in [false, true] {
                let (dir, pack) = build(Options {
                    null_slot,
                    dense,
                    ..Options::default()
                });
                // legacy pack: the action prior is baked, the punctuation prior is not
                let cfg = config(dense, (true, false));
                for device in devices() {
                    for dtype in [DType::F32, DType::BF16] {
                        let net =
                            CandleTaggerNet::load_on(dir.path(), &cfg, &device, dtype).unwrap();
                        let taps = net.taps(&IDS, &ATOMS, &ENTS).unwrap();
                        let label = format!(
                            "dense {dense} null {null_slot} {dtype:?} on {}",
                            device::name(&device)
                        );
                        assert_eq!(taps.h_all.len(), IDS.len() * HIDDEN, "{label}");
                        assert!(taps.h_all.iter().all(|v| v.is_finite()), "{label}");
                        let atoms = rows_of(&taps.h_all, &ATOMS);
                        assert_close(&format!("{label} h_atoms"), &taps.h_atoms, &atoms);
                        let act = mlp(&atoms, ATOMS.len(), &pack, "action_head", ACTIONS);
                        assert_close(&format!("{label} act"), &taps.act, &act);
                        // the legacy shift: `-ln(w)` on every punctuation class
                        let mut pnc = mlp(&atoms, ATOMS.len(), &pack, "punct_head", PUNCTS);
                        for (i, v) in pnc.iter_mut().enumerate() {
                            *v -= f64::from(LEGACY_V25_PUNCT_PRIOR_WEIGHTS[i % PUNCTS]).ln();
                        }
                        assert_close(&format!("{label} pnc"), &taps.pnc, &pnc);
                        let bos = rows_of(&taps.h_all, &[0]);
                        let utt = mlp(&bos, 1, &pack, "utt_head", UTTS);
                        assert_close(&format!("{label} utt"), &taps.utt, &utt);

                        // pointer: q_e = ent_q(h_atoms), k_e = ent_k(h_ents), NULL key first
                        let lin = |name: &str, x: &[f64], rows: usize| -> Vec<f64> {
                            let w = &pack.values[&format!("{name}.weight")];
                            let b = &pack.values[&format!("{name}.bias")];
                            (0..rows * ENT_DIM)
                                .map(|o| {
                                    let (r, j) = (o / ENT_DIM, o % ENT_DIM);
                                    f64::from(b[j])
                                        + (0..HIDDEN)
                                            .map(|i| {
                                                x[r * HIDDEN + i] * f64::from(w[j * HIDDEN + i])
                                            })
                                            .sum::<f64>()
                                })
                                .collect()
                        };
                        let q_e = lin("ent_q", &atoms, ATOMS.len());
                        let k_e = lin("ent_k", &rows_of(&taps.h_all, &ENTS), ENTS.len());
                        let mut k_all: Vec<f64> = Vec::new();
                        if null_slot {
                            k_all.extend(pack.values["null_ent_key"].iter().map(|&v| f64::from(v)));
                        }
                        k_all.extend(&k_e);
                        let cols = ENTS.len() + usize::from(null_slot);
                        assert_close(
                            &format!("{label} k_all"),
                            taps.k_all.as_ref().unwrap(),
                            &k_all,
                        );
                        assert_close(&format!("{label} q_e"), taps.q_e.as_ref().unwrap(), &q_e);
                        let ptr: Vec<f64> = (0..ATOMS.len() * cols)
                            .map(|o| {
                                let (a, c) = (o / cols, o % cols);
                                (0..ENT_DIM)
                                    .map(|d| q_e[a * ENT_DIM + d] * k_all[c * ENT_DIM + d])
                                    .sum()
                            })
                            .collect();
                        let got_ptr = taps.ptr.as_ref().unwrap();
                        assert_eq!(got_ptr.len(), ATOMS.len() * cols, "{label}");
                        for (i, (g, w)) in got_ptr.iter().zip(&ptr).enumerate() {
                            assert!(
                                (f64::from(*g) - w).abs() < 2e-3 * w.abs().max(1.0),
                                "{label} ptr[{i}]: got {g}, reference {w}"
                            );
                        }

                        // `tag` is the same pass plus the decisions
                        let heads = net.tag(&IDS, &ATOMS, &ENTS).unwrap();
                        assert_eq!(heads.act_logits, taps.act, "{label}");
                        assert_eq!(heads.has_null_slot, null_slot, "{label}");
                        assert_eq!(
                            heads.act_pred,
                            taps.act
                                .chunks(ACTIONS)
                                .map(host_argmax)
                                .collect::<Vec<_>>(),
                            "{label}"
                        );
                        assert_eq!(
                            heads.punct_pred,
                            taps.pnc.chunks(PUNCTS).map(host_argmax).collect::<Vec<_>>(),
                            "{label}"
                        );
                        assert_eq!(heads.utt_pred, host_argmax(&taps.utt), "{label}");
                        assert_eq!(
                            heads.ptr_pred.unwrap(),
                            got_ptr.chunks(cols).map(host_argmax).collect::<Vec<_>>(),
                            "{label}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn without_entities_substitutions_are_structurally_forbidden() {
        // SUB_B wins by a mile when it may
        let (dir, _) = build(Options {
            action_bias: Some([0.0, 0.0, 60.0, 0.0]),
            ..Options::default()
        });
        let cfg = config(false, (true, false));
        for device in devices() {
            let net = CandleTaggerNet::load_on(dir.path(), &cfg, &device, DType::F32).unwrap();
            let with = net.tag(&IDS, &ATOMS, &ENTS).unwrap();
            assert!(with.act_pred.iter().all(|&a| a == 2), "{:?}", with.act_pred);
            assert_eq!(with.ptr_pred.as_ref().map(Vec::len), Some(ATOMS.len()));
            let without = net.tag(&IDS, &ATOMS, &[]).unwrap();
            assert!(
                without.act_pred.iter().all(|&a| a == 0 || a == 1),
                "{:?}",
                without.act_pred
            );
            assert!(without.ptr_pred.is_none());
            // the logits themselves are unchanged by the (absent) entities
            assert_eq!(without.act_logits, with.act_logits);
            assert_eq!(without.utt_pred, with.utt_pred);
        }
    }

    #[test]
    fn the_legacy_punctuation_prior_is_shifted_in_only_when_it_is_not_baked() {
        let (dir, _) = build(Options::default());
        let device = Device::Cpu;
        let pnc = |prior: (bool, bool)| {
            let net =
                CandleTaggerNet::load_on(dir.path(), &config(false, prior), &device, DType::F32)
                    .unwrap();
            net.taps(&IDS, &ATOMS, &[]).unwrap().pnc
        };
        let (legacy, unbaked, both) = (pnc((true, false)), pnc((false, false)), pnc((true, true)));
        assert_eq!(unbaked, both, "a baked punctuation prior is left alone");
        for (i, (a, b)) in legacy.iter().zip(&unbaked).enumerate() {
            let want = -LEGACY_V25_PUNCT_PRIOR_WEIGHTS[i % PUNCTS].ln();
            assert!(
                (a - b - want).abs() < 1e-5,
                "class {} at {i}: {} vs {want}",
                i % PUNCTS,
                a - b
            );
        }
    }

    /// The bound (relative to the rms, 1.0 at least) of the comparison of an `F32` backbone on a
    /// GPU with the CPU where the products may be TF32 (`tf32::may_apply`): 3.7e-3 of the rms was
    /// measured on the 2-layer pack.
    const TF32_RELATIVE_TOLERANCE: f32 = 1.2e-2;
    /// The same where they are computed at the precision of `f32`: the CPU, a GPU without the
    /// accelerators and the lanes with `CANDLE_METAL_ALLOW_TF32=0` or `CANDLE_METAL_DISABLE_NAX=1`
    /// (`the_tight_bound_is_selected_where_tf32_cannot_apply` pins it).
    const F32_RELATIVE_TOLERANCE: f32 = 2e-4;

    fn f32_relative_tolerance(device: &Device) -> f32 {
        if tf32::may_apply(device) {
            TF32_RELATIVE_TOLERANCE
        } else {
            F32_RELATIVE_TOLERANCE
        }
    }

    /// The bounds themselves. The test above compares `f32_relative_tolerance` with the two named
    /// constants, so a constant that drifted (the tight bound loosened to the value of the loose
    /// one, say) would pass it: the tight bound is the documented 2e-4 at most and the loose one
    /// is looser.
    #[test]
    fn the_tight_bound_is_tight_and_the_loose_one_is_looser() {
        assert!(
            std::hint::black_box(F32_RELATIVE_TOLERANCE) <= 2e-4,
            "{F32_RELATIVE_TOLERANCE}: the lanes that keep the tight bound alive hold the \
             backbone to 2e-4 of the rms"
        );
        assert!(
            std::hint::black_box(TF32_RELATIVE_TOLERANCE) > F32_RELATIVE_TOLERANCE,
            "{TF32_RELATIVE_TOLERANCE} against {F32_RELATIVE_TOLERANCE}"
        );
    }

    #[test]
    fn cpu_and_gpu_agree_on_the_tensors_and_on_every_decision() {
        let (dir, _) = build(Options {
            null_slot: true,
            ..Options::default()
        });
        let cfg = config(false, (true, false));
        let devs = devices();
        for dtype in [DType::F32, DType::BF16] {
            let nets: Vec<_> = devs
                .iter()
                .map(|d| CandleTaggerNet::load_on(dir.path(), &cfg, d, dtype).unwrap())
                .collect();
            let first = nets[0].taps(&IDS, &ATOMS, &ENTS).unwrap();
            let first_heads = nets[0].tag(&IDS, &ATOMS, &ENTS).unwrap();
            for (net, device) in nets[1..].iter().zip(&devs[1..]) {
                let other = net.taps(&IDS, &ATOMS, &ENTS).unwrap();
                // F32: the two devices differ by accumulation order only (relative to the rms),
                // or, where the products of several rows may take the neural accelerators at the
                // precision of TF32 (the load of an `F32` backbone asks for it, see the module
                // docs: 3.7e-3 of the rms measured on the 2-layer pack, 1.2e-2 allowed);
                // BF16: by rounding noise of 2^-8 per operation, a few ulps of the peak after
                // two layers (the real pack is judged against the reference engine in tests.rs)
                let rms =
                    |v: &[f32]| (v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32).sqrt();
                let peak = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
                for (what, a, b) in [
                    ("h_all", &first.h_all, &other.h_all),
                    ("act", &first.act, &other.act),
                    ("pnc", &first.pnc, &other.pnc),
                    ("utt", &first.utt, &other.utt),
                ] {
                    let max = a
                        .iter()
                        .zip(b)
                        .map(|(x, y)| (x - y).abs())
                        .fold(0f32, f32::max);
                    let allowed = if dtype == DType::F32 {
                        f32_relative_tolerance(device) * rms(a).max(1.0)
                    } else {
                        4e-2 * peak(a).max(1.0)
                    };
                    assert!(
                        max < allowed,
                        "{dtype:?} {what}: cpu vs gpu max {max} (allowed {allowed}, rms {}, peak \
                         {})",
                        rms(a),
                        peak(a)
                    );
                }
                if dtype == DType::F32 {
                    let heads = net.tag(&IDS, &ATOMS, &ENTS).unwrap();
                    assert_eq!(heads.act_pred, first_heads.act_pred);
                    assert_eq!(heads.punct_pred, first_heads.punct_pred);
                    assert_eq!(heads.utt_pred, first_heads.utt_pred);
                    assert_eq!(heads.ptr_pred, first_heads.ptr_pred);
                }
            }
        }
    }

    /// `LONGEST_TIMING_LEN` of `candle/tests.rs`, the longest text that the knob
    /// `CHIME_TIMING_LENS` of the latency test accepts, is a copy of the number of positions of the
    /// model, which is private to this module: change both together (the model refuses one more,
    /// `invalid_inputs_and_packs_are_errors_not_panics`).
    #[test]
    fn the_positions_of_the_model_are_the_copy_of_the_timing_knob() {
        assert_eq!(std::hint::black_box(MAX_POSITIONS), 1024);
    }

    #[test]
    fn invalid_inputs_and_packs_are_errors_not_panics() {
        let (dir, _) = build(Options::default());
        let cfg = config(false, (true, false));
        let net = CandleTaggerNet::load_on(dir.path(), &cfg, &Device::Cpu, DType::F32).unwrap();
        let err = |r: Result<TagHeads, VoiceError>| r.unwrap_err().to_string();
        assert!(err(net.tag(&IDS, &[99], &[])).contains("position 99"));
        assert!(err(net.tag(&IDS, &ATOMS, &[12])).contains("position 12"));
        assert!(err(net.tag(&IDS, &[], &[])).contains("no atoms"));
        assert!(err(net.tag(&[], &[1], &[])).contains("no tokens"));
        let long = vec![5u32; MAX_POSITIONS + 1];
        assert!(err(net.tag(&long, &[1], &[])).contains("positions"));
        // a directory without a pack, and a pack missing a tensor
        let empty = tempfile::tempdir().unwrap();
        let missing = CandleTaggerNet::load_on(empty.path(), &cfg, &Device::Cpu, DType::F32);
        assert!(
            matches!(missing, Err(VoiceError::InvalidPack(_))),
            "{missing:?}"
        );
        let (partial, mut pack) = build(Options::default());
        pack.tensors.retain(|t| t.0 != "ent_k.weight");
        pack.write(partial.path(), "model.safetensors");
        let broken = CandleTaggerNet::load_on(partial.path(), &cfg, &Device::Cpu, DType::F32);
        assert!(format!("{broken:?}").contains("ent_k"), "{broken:?}");
        // a wrong class count is rejected at load
        let (wrong, mut pack) = build(Options::default());
        pack.dense("utt_head.2.weight", &[4, WIDTH], 0.5, 0.0);
        pack.dense("utt_head.2.bias", &[4], 0.5, 0.0);
        pack.write(wrong.path(), "model.safetensors");
        let bad = CandleTaggerNet::load_on(wrong.path(), &cfg, &Device::Cpu, DType::F32);
        assert!(format!("{bad:?}").contains("4 classes"), "{bad:?}");
        // the trait entry point loads on the process-default device
        let net = <CandleTaggerNet as TaggerNet>::load(dir.path(), &cfg).unwrap();
        assert!(net.tag(&IDS, &ATOMS, &[]).is_ok());
        let _ = fs::metadata(dir.path());
    }

    #[test]
    fn the_embedding_follows_the_dtype_of_the_backbone() {
        // An F32 backbone starts from the exact dequantized rows (`q * scale + bias` in F32), a
        // BF16 one from the same rows rounded to bf16 like the reference engine.
        let (dir, _) = build(Options::default());
        let cfg = config(false, (true, false));
        let ids = [3u32, 17, 99, 250, 7];
        let rows = |dtype: DType| -> Vec<f32> {
            let net = CandleTaggerNet::load_on(dir.path(), &cfg, &Device::Cpu, dtype).unwrap();
            let t = net.embed.lookup_slice(&ids).unwrap();
            assert_eq!(t.dtype(), dtype);
            t.to_dtype(DType::F32)
                .unwrap()
                .flatten_all()
                .unwrap()
                .to_vec1::<f32>()
                .unwrap()
        };
        let (exact, rounded) = (rows(DType::F32), rows(DType::BF16));
        let not_bf16 = exact.iter().filter(|v| bf16_round(**v) != **v).count();
        assert!(
            not_bf16 * 4 > exact.len(),
            "only {not_bf16} of {} exact values are not bf16 numbers",
            exact.len()
        );
        let differ = exact
            .iter()
            .zip(&rounded)
            .filter(|(e, r)| bf16_round(**e) != **r)
            .count();
        assert!(
            differ * 200 <= exact.len(),
            "{differ} of {} differ",
            exact.len()
        );
    }

    #[test]
    fn the_network_is_send_and_sync() {
        // the worker thread owns the engine and the flight recorder reads it from another one
        fn check<T: Send + Sync>() {}
        check::<CandleTaggerNet>();
    }

    #[test]
    fn ties_go_to_the_lowest_index_and_nan_never_wins() {
        assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 1);
        assert_eq!(argmax(&[0.0, 0.0, 0.0]), 0);
        assert_eq!(argmax(&[f32::NAN, 1.0, 2.0]), 0);
        assert_eq!(argmax(&[1.0, f32::NAN, 2.0]), 2);
        assert_eq!(argmax(&[-3.0, -2.0]), 1);
    }

    /// What the child of `a_hostile_layer_count_is_an_error_at_once` is told: the layer count.
    const HOSTILE_LAYERS: &str = "CHIME_TAGGER_HOSTILE_LAYERS";

    /// The child: a load of a pack of `LAYERS` layers whose configuration says another count
    /// (nothing in the normal run of the test binary).
    #[test]
    fn child_loads_the_tagger_with_a_hostile_layer_count() {
        let Some(count) = chime_candle::hostile::child_value(HOSTILE_LAYERS) else {
            return;
        };
        let layers: usize = count.parse().unwrap();
        let (dir, _) = build(Options::default());
        let mut cfg = config(false, (false, false));
        cfg.num_hidden_layers = layers;
        let started = std::time::Instant::now();
        let err = CandleTaggerNet::load_on(dir.path(), &cfg, &Device::Cpu, DType::F32)
            .unwrap_err()
            .to_string();
        // the first layer that the file lacks, not a count that the file does not back
        assert!(err.contains(&format!("model.layers.{LAYERS}")), "{err}");
        eprintln!(
            "HOSTILE {layers} layers: `{err}` in {:?}",
            started.elapsed()
        );
    }

    /// The layer count of `config.json` is what a hostile pack says it is: the edit tagger's load
    /// with 50 million, 10^9 or `usize::MAX` layers is the error of the first layer that the file
    /// lacks, at once and with the memory of the file (it spun for minutes in the conversion of
    /// the norm weights of the kit's encoder: four keys per counted layer). The load runs in a
    /// child that is killed past 1 GiB or 20 s.
    #[test]
    fn a_hostile_layer_count_is_an_error_at_once() {
        for count in ["50000000", "1000000000", &usize::MAX.to_string()] {
            let run = chime_candle::hostile::run_test(
                "candle::tagger::tests::child_loads_the_tagger_with_a_hostile_layer_count",
                &[(HOSTILE_LAYERS, count)],
                chime_candle::hostile::Limits {
                    rss_mib: 1024,
                    time: std::time::Duration::from_secs(20),
                },
            );
            eprintln!("tagger, {count} layers: {run}");
            assert!(run.passed(), "{count} layers: {run}");
        }
    }

    /// The dtype of the tagger is the one of the table of the TF32 policy, which is what keeps the
    /// list of the f32 engines honest: a tagger that moved to `bf16` never reaches the
    /// accelerators, one that moved to `f16` no longer needs the switch.
    #[test]
    fn the_tagger_computes_in_the_dtype_of_the_tf32_table() {
        for device in devices() {
            assert_eq!(
                default_dtype(&device),
                tf32::Engine::Tagger.gpu_activations(),
                "{}: the activations of the tagger changed: update \
                 `tf32::Engine::gpu_activations` and `tf32::F32_ENGINES`",
                device::name(&device)
            );
        }
        assert_eq!(tf32::Engine::Tagger.gpu_activations(), DType::F32);
        assert!(tf32::F32_ENGINES.contains(&tf32::Engine::Tagger));
    }

    /// The load of an `F32` backbone asks for TF32 where the policy says (a GPU with the
    /// accelerators, the environment silent); a `BF16` or `F16` backbone, the CPU and a variable in
    /// the environment ask nothing. (A mutant that drops the request fails here on a GPU with the
    /// accelerators.)
    #[test]
    fn a_load_asks_for_tf32_where_the_policy_says() {
        let (dir, _) = build(Options::default());
        let cfg = config(false, (true, false));
        // (where the accelerators fail to build, the first product of any test of this process
        // may take them out between the question and the load: the count is then 0 or 1)
        let failing = std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1");
        for device in devices() {
            for dtype in [DType::F32, DType::BF16, DType::F16] {
                let want = usize::from(
                    dtype == DType::F32
                        && chime_candle::ops::has_accelerators(&device)
                        && std::env::var_os(tf32::ENV).is_none(),
                );
                let before = tf32::requested_here(tf32::Engine::Tagger);
                CandleTaggerNet::load_on(dir.path(), &cfg, &device, dtype).unwrap();
                let asked = tf32::requested_here(tf32::Engine::Tagger) - before;
                let label = format!("{dtype:?} on {}", device::name(&device));
                if failing {
                    assert!(asked <= want, "{label}: {asked} requests");
                } else {
                    assert_eq!(asked, want, "{label}: the load asked {asked} times");
                    if want == 1 {
                        assert!(tf32::in_force(&device), "{label}");
                    }
                }
            }
        }
        assert_eq!(tf32::requested_here(tf32::Engine::Rewrite), 0);
        assert_eq!(tf32::requested_here(tf32::Engine::Pinyin), 0);
    }

    /// A load that fails has asked all the same: the request is the first thing the load does,
    /// before the pack is even looked for, and it is not withdrawn (`chime_candle::tf32` says why).
    /// An empty directory is an `Err`, and the count of requests is the one of a load that works.
    /// (A mutant that asks only for a load that succeeds, or behind the read of the weights, fails
    /// here on a GPU with the accelerators. The count is per thread and does not see the switch:
    /// that a failed load does not withdraw it is
    /// `a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own`.)
    #[test]
    fn a_load_that_fails_has_asked_all_the_same() {
        let cfg = config(false, (true, false));
        let empty = tempfile::tempdir().unwrap();
        let failing = std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1");
        for device in devices() {
            let want = usize::from(
                chime_candle::ops::has_accelerators(&device)
                    && std::env::var_os(tf32::ENV).is_none(),
            );
            let before = tf32::requested_here(tf32::Engine::Tagger);
            assert!(
                CandleTaggerNet::load_on(empty.path(), &cfg, &device, DType::F32).is_err(),
                "{}: a directory without a pack loaded",
                device::name(&device)
            );
            let asked = tf32::requested_here(tf32::Engine::Tagger) - before;
            if failing {
                assert!(asked <= want, "{}: {asked} requests", device::name(&device));
            } else {
                assert_eq!(
                    asked,
                    want,
                    "{}: the failed load asked {asked} times for TF32",
                    device::name(&device)
                );
            }
        }
    }

    /// Set for the child of `a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own`.
    const TF32_FAILED_CHILD: &str = "CHIME_TAGGER_TF32_FAILED_CHILD";

    /// How many loads that fail the child makes (below).
    const FAILING_LOADS: usize = 3;

    /// The child: makes loads that fail at three different places and prints whether TF32 is in
    /// force before the first and after each one: a directory without a pack (the load stops when
    /// it looks for the file), a file that is not a safetensors file (it stops inside the loader)
    /// and a pack that lacks a tensor of its heads (it stops after the weights were read and the
    /// backbone was built).
    #[test]
    fn child_fails_to_load_the_tagger_and_prints_what_the_process_did() {
        if chime_candle::hostile::child_value(TF32_FAILED_CHILD).is_none() {
            return;
        }
        let cfg = config(false, (true, false));
        let empty = tempfile::tempdir().unwrap();
        let garbage = tempfile::tempdir().unwrap();
        fs::write(
            garbage.path().join("model.safetensors"),
            b"this is not a safetensors file",
        )
        .unwrap();
        let (partial, mut pack) = build(Options::default());
        pack.tensors.retain(|t| t.0 != "ent_k.weight");
        pack.write(partial.path(), "model.safetensors");
        let device = device::default_device();
        let accelerators = chime_candle::ops::has_accelerators(&device);
        let before = tf32::in_force(&device);
        let mut after = Vec::new();
        for (label, dir) in [
            ("a directory without a pack", empty.path()),
            ("a file that is not a pack", garbage.path()),
            ("a pack without a tensor of its heads", partial.path()),
        ] {
            assert!(
                CandleTaggerNet::load_on(dir, &cfg, &device, DType::F32).is_err(),
                "the load of {label} worked"
            );
            after.push(tf32::in_force(&device).to_string());
        }
        eprintln!(
            "TF32TAGGERFAILED accelerators={accelerators} in_force_before={before} \
             in_force_after={}",
            after.join(",")
        );
    }

    /// What the child of the failed loads printed.
    #[derive(Debug)]
    struct FailedChild {
        accelerators: bool,
        in_force_before: bool,
        /// After each of the failed loads.
        in_force_after: Vec<bool>,
    }

    fn run_failed_child(tf32_value: Option<&str>) -> FailedChild {
        let run = chime_candle::hostile::run_test_env(
            "candle::tagger::tests::child_fails_to_load_the_tagger_and_prints_what_the_process_did",
            &[
                (TF32_FAILED_CHILD, Some("1")),
                (tf32::ENV, tf32_value),
                ("CANDLE_METAL_DISABLE_NAX", None),
                ("CANDLE_METAL_NAX_FAIL_BUILD", None),
            ],
            chime_candle::hostile::Limits {
                rss_mib: 2048,
                time: std::time::Duration::from_secs(120),
            },
        );
        assert!(run.passed(), "{run}");
        let line = run
            .stderr
            .lines()
            .find_map(|l| l.strip_prefix("TF32TAGGERFAILED "))
            .unwrap_or_else(|| panic!("the child printed no report: {run}"));
        let field = |key: &str| {
            line.split_whitespace()
                .find_map(|w| w.strip_prefix(&format!("{key}=")))
                .unwrap_or_else(|| panic!("no {key} in {line}"))
                .to_string()
        };
        FailedChild {
            accelerators: field("accelerators") == "true",
            in_force_before: field("in_force_before") == "true",
            in_force_after: field("in_force_after")
                .split(',')
                .map(|w| w == "true")
                .collect(),
        }
    }

    /// A load that fails has asked all the same and the request is NOT withdrawn: in a process of
    /// its own TF32 is in force after every failed load, the ones that stop when the pack is
    /// looked for and read and the one that stops after the weights were read (the policy decided
    /// "documented and pinned, not withdrawn", `chime_candle::tf32`). The count of requests of
    /// `a_load_that_fails_has_asked_all_the_same` is per thread and cannot see the switch itself: a
    /// mutant that withdraws it on the error paths of `CandleTaggerNet::load_on`
    /// (`set_allow_tf32(None)`) passes that test and fails this one, on a GPU with the
    /// accelerators. The control is `CANDLE_METAL_ALLOW_TF32=0`, where the loads ask nothing and it
    /// is never in force.
    #[test]
    fn a_load_that_fails_leaves_tf32_in_force_in_a_process_of_its_own() {
        let default = run_failed_child(None);
        assert_eq!(default.in_force_after.len(), FAILING_LOADS, "{default:?}");
        assert!(!default.in_force_before, "{default:?}");
        assert!(
            default
                .in_force_after
                .iter()
                .all(|in_force| *in_force == default.accelerators),
            "a failed load did not leave TF32 in force (or the load of a GPU without the \
             accelerators turned it on): {default:?}"
        );
        let off = run_failed_child(Some("0"));
        assert_eq!(off.in_force_after.len(), FAILING_LOADS, "{off:?}");
        assert!(
            !off.in_force_before && off.in_force_after.iter().all(|in_force| !in_force),
            "TF32 is forbidden and was in force: {off:?}"
        );
    }

    /// The values that the fork reads as true in a boolean variable (lower case only).
    fn on(value: &str) -> bool {
        matches!(value, "true" | "t" | "yes" | "y" | "1")
    }

    /// Whether `CANDLE_METAL_ALLOW_TF32` of this process has a value that the fork reads as off:
    /// TF32 is forbidden for the process.
    fn lane_forbids_tf32() -> bool {
        std::env::var_os(tf32::ENV).is_some_and(|v| !matches!(v.to_str(), Some(v) if on(v)))
    }

    /// Whether `CANDLE_METAL_DISABLE_NAX` of this process switches the accelerators off.
    fn lane_disables_the_accelerators() -> bool {
        std::env::var_os("CANDLE_METAL_DISABLE_NAX")
            .is_some_and(|v| matches!(v.to_str(), Some(v) if on(v)))
    }

    /// The README of the kit says that the `CANDLE_METAL_ALLOW_TF32=0` and
    /// `CANDLE_METAL_DISABLE_NAX=1` lanes keep the tight bounds alive: the bound that the
    /// comparison of the CPU and the GPU uses (`f32_relative_tolerance`, by `tf32::may_apply`) is
    /// the tight bound of `f32` where TF32 cannot apply, and the loose one of TF32 only where it
    /// may. The expectation is computed from the environment of THIS process (the lane's), not
    /// from `may_apply`: a mutant of `may_apply` that ignores the environment, or a bound that is
    /// loose everywhere, fails here in the lanes it is about, and the CPU fails it in every lane.
    #[test]
    fn the_tight_bound_is_selected_where_tf32_cannot_apply() {
        assert!(
            (f32_relative_tolerance(&Device::Cpu) - F32_RELATIVE_TOLERANCE).abs() < f32::EPSILON,
            "the CPU has no accelerators"
        );
        // (a build that fails takes the accelerators out at the first product that needs them, on
        // whichever thread gets there first: the two questions below could see different answers)
        if std::env::var_os("CANDLE_METAL_NAX_FAIL_BUILD").is_some_and(|v| v == "1") {
            return;
        }
        for device in devices() {
            let may_apply = chime_candle::ops::has_accelerators(&device)
                && !lane_forbids_tf32()
                && !lane_disables_the_accelerators();
            let want = if may_apply {
                TF32_RELATIVE_TOLERANCE
            } else {
                F32_RELATIVE_TOLERANCE
            };
            let got = f32_relative_tolerance(&device);
            assert!(
                (got - want).abs() < f32::EPSILON,
                "{}: bound {got}, wanted {want} (accelerators {}, TF32 forbidden {}, accelerators \
                 switched off {})",
                device::name(&device),
                chime_candle::ops::has_accelerators(&device),
                lane_forbids_tf32(),
                lane_disables_the_accelerators()
            );
        }
    }

    /// What the child of the tests below is told (nothing in the normal run of the binary).
    const TF32_CHILD: &str = "CHIME_TAGGER_TF32_CHILD";

    /// The child: loads the tiny pack with an `F32` backbone on the default device, runs the
    /// forward pass, and prints whether TF32 is in force before and after the load and the tensors
    /// of the pass.
    #[test]
    fn child_loads_the_tagger_and_prints_what_the_process_did() {
        if chime_candle::hostile::child_value(TF32_CHILD).is_none() {
            return;
        }
        let (dir, _) = build(Options {
            null_slot: true,
            ..Options::default()
        });
        let cfg = config(false, (true, false));
        let device = device::default_device();
        let accelerators = chime_candle::ops::has_accelerators(&device);
        let before = tf32::in_force(&device);
        let net = CandleTaggerNet::load_on(dir.path(), &cfg, &device, DType::F32).unwrap();
        let after = tf32::in_force(&device);
        let taps = net.taps(&IDS, &ATOMS, &ENTS).unwrap();
        let words: Vec<String> = taps
            .h_all
            .iter()
            .map(|v| format!("{:08x}", v.to_bits()))
            .collect();
        eprintln!(
            "TF32TAGGER device={} accelerators={accelerators} in_force_before={before} \
             in_force_after={after} in_force_end={} h_all={}",
            device::name(&device),
            tf32::in_force(&device),
            words.join(",")
        );
    }

    /// What a child printed: the facts and the bits of `h_all`.
    #[allow(clippy::struct_excessive_bools)]
    struct Child {
        accelerators: bool,
        in_force_before: bool,
        in_force_after: bool,
        in_force_end: bool,
        h_all: Vec<u32>,
    }

    impl std::fmt::Debug for Child {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.debug_struct("Child")
                .field("accelerators", &self.accelerators)
                .field("in_force_before", &self.in_force_before)
                .field("in_force_after", &self.in_force_after)
                .field("in_force_end", &self.in_force_end)
                .field("h_all", &format_args!("{} values", self.h_all.len()))
                .finish()
        }
    }

    impl Child {
        /// The largest difference of `h_all` from `other`'s, and the rms of `h_all`.
        fn difference(&self, other: &Self) -> (f64, f64) {
            assert_eq!(self.h_all.len(), other.h_all.len());
            let value = |w: u32| f64::from(f32::from_bits(w));
            let diff = self
                .h_all
                .iter()
                .zip(&other.h_all)
                .fold(0.0_f64, |m, (a, b)| m.max((value(*a) - value(*b)).abs()));
            let rms = (self.h_all.iter().map(|w| value(*w).powi(2)).sum::<f64>()
                / self.h_all.len() as f64)
                .sqrt();
            (diff, rms)
        }
    }

    fn run_child(tf32_value: Option<&str>, no_accelerators: bool, fail_build: bool) -> Child {
        let run = chime_candle::hostile::run_test_env(
            "candle::tagger::tests::child_loads_the_tagger_and_prints_what_the_process_did",
            &[
                (TF32_CHILD, Some("1")),
                (tf32::ENV, tf32_value),
                ("CANDLE_METAL_DISABLE_NAX", no_accelerators.then_some("1")),
                ("CANDLE_METAL_NAX_FAIL_BUILD", fail_build.then_some("1")),
            ],
            chime_candle::hostile::Limits {
                rss_mib: 2048,
                time: std::time::Duration::from_secs(120),
            },
        );
        assert!(run.passed(), "{run}");
        let line = run
            .stderr
            .lines()
            .find_map(|l| l.strip_prefix("TF32TAGGER "))
            .unwrap_or_else(|| panic!("the child printed no report: {run}"));
        let field = |key: &str| {
            line.split_whitespace()
                .find_map(|w| w.strip_prefix(&format!("{key}=")))
                .unwrap_or_else(|| panic!("no {key} in {line}"))
                .to_string()
        };
        Child {
            accelerators: field("accelerators") == "true",
            in_force_before: field("in_force_before") == "true",
            in_force_after: field("in_force_after") == "true",
            in_force_end: field("in_force_end") == "true",
            h_all: field("h_all")
                .split(',')
                .map(|w| u32::from_str_radix(w, 16).unwrap())
                .collect(),
        }
    }

    /// In a process that loads nothing else, the load of an `F32` backbone turns TF32 on where the
    /// policy says (a GPU with the accelerators, the environment silent) and the pass is then
    /// computed at TF32 precision: its tensors are not those of `CANDLE_METAL_ALLOW_TF32=0`, and
    /// they differ by the error of TF32 and no more. An explicit `1` has it on from the start.
    #[test]
    fn the_load_turns_the_switch_on_in_a_process_of_its_own() {
        let default = run_child(None, false, false);
        assert!(!default.in_force_before, "{default:?}");
        assert_eq!(default.in_force_after, default.accelerators, "{default:?}");
        let off = run_child(Some("0"), false, false);
        assert!(!off.in_force_before && !off.in_force_after, "{off:?}");
        assert_eq!(
            default.h_all != off.h_all,
            default.accelerators,
            "default {default:?}, TF32 off {off:?}"
        );
        let (diff, rms) = default.difference(&off);
        assert!(
            diff <= 1.2e-2 * rms.max(1.0),
            "TF32 moved h_all by {diff} (rms {rms})"
        );
        let on = run_child(Some("1"), false, false);
        assert_eq!(on.in_force_before, on.accelerators, "{on:?}");
        assert_eq!(on.h_all, default.h_all, "{on:?} {default:?}");
    }

    /// On a GPU without the accelerators (their kernels switched off: what an M1 to M4 does) the
    /// tagger computes exactly as it did before the request existed: bit for bit the tensors of a
    /// process where TF32 is forbidden.
    #[test]
    fn without_the_accelerators_the_tagger_computes_exactly_as_before() {
        let default = run_child(None, true, false);
        let off = run_child(Some("0"), true, false);
        assert!(
            !default.accelerators && !default.in_force_end,
            "{default:?}"
        );
        assert_eq!(
            default.h_all, off.h_all,
            "the request changed the numbers of a GPU without the accelerators"
        );
    }

    /// Where the kernels of the accelerators fail to build (`CANDLE_METAL_NAX_FAIL_BUILD=1`) the
    /// tagger asks (nothing says it cannot), the first product that the accelerators would take
    /// falls back to the kernels of the other GPUs, from then on the process has none, and the
    /// tensors are those of `f32` (the fallback runs the composed code: a rounding of `f32` away
    /// from the fused products of a process that never asked, nowhere near the error of TF32).
    #[test]
    fn where_the_accelerators_fail_to_build_the_tagger_falls_back_to_the_precision_of_f32() {
        let default = run_child(None, false, true);
        let off = run_child(Some("0"), false, true);
        if !default.accelerators {
            return; // no accelerators on this machine: nothing fails to build
        }
        assert!(
            default.in_force_after,
            "the tagger did not ask: {default:?}"
        );
        assert!(
            !default.in_force_end,
            "the accelerators did not fall out: {default:?}"
        );
        let (diff, rms) = default.difference(&off);
        assert!(
            diff <= 2e-5 * rms.max(1.0),
            "the fallback is not the precision of f32: moved by {diff} (rms {rms})"
        );
    }
}
