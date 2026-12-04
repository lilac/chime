//! Candle smart-punctuation head and EAGLE ghost-Tab drafter (ownership: WS-E): the two small
//! models that ride on the Tier-1 backbone after a commit.
//!
//! `Reranker::predict_post_commit_ghost` (shared logic, `lib.rs`) runs ONE causal pass of the
//! backbone over the tail of the left context ([`crate::CausalLm::forward_hidden_sequence`], here a
//! [`CandleHidden`] `[1, L, 1024]`, F16, final-normed), then asks the heads in this order, each
//! behind its own confidence gate:
//!
//! ```text
//! h_seq [1, L, D] --last row--> CandleSmartPunct --(class, prob)--> strong sentence end  (？ ！ 。)
//!        |                                                          clause pause          (， 、)
//!        '--------------------> CandleEagle::draft_phrase ---------> 2..=10 char phrase
//! ```
//!
//! # `CandleSmartPunct`
//!
//! `silu(h @ fc1^T + b1) @ fc2^T + b2` over the last position of the sequence, F32 end to end
//! (1024 -> 512 -> 7 classes, `SMART_PUNCT_LABELS`): the F16 hidden row is widened first, the two
//! linears are the kit's dense F32 [`Linear`]s, the 7 logits come back to the host and the class
//! and its softmax probability are taken there exactly as `SmartPunctHead::predict_with_codeswitch`
//! does (first maximum wins a tie, the probability is `1 / sum(exp(l - max))` summed in `f64`).
//! The optional `codeswitch_head` of `smart_punct_v2` files is not read: nothing in the seam
//! consumes it (the MLX engine's `predict` ignores it too).
//!
//! # `CandleEagle`
//!
//! The ghost drafter of `EagleGhostHead::draft_phrase` on the kit's [`EagleDraftHead`]:
//!
//! 1. the backbone's own `lm_head` proposes the first token from the last hidden row
//!    ([`CandleLm::lm_head_top1`]: the two special ids are masked, the probability is renormalized
//!    over the others), gated by `MIN_FIRST_PROB` and a "clean piece" test (no punctuation, no
//!    control characters: the punctuation head owns punctuation);
//! 2. the draft head is primed with the WHOLE prompt in one chunk, its inputs being the backbone
//!    hidden rows and the embeddings of the prompt **shifted left by one token with the first
//!    drafted token appended** (`prompt[1..] + [first]`), so row `t` pairs the hidden state at `t`
//!    with the token that actually followed it;
//! 3. up to `MAX_EXTRA_STEPS` single-row steps follow, each feeding the previous draft hidden state
//!    and the embedding of its argmax token, with the head's own incremental KV (`kv.offset()` is
//!    the `RoPE` position of the next row); each step is gated by `MIN_STEP_PROB`, repetition, a
//!    clean piece and the 10-character budget;
//! 4. the phrase is returned when it has at least 2 characters and its mean probability reaches
//!    `MIN_AVG_PROB`.
//!
//! The backbone projections (`lm_head_top1`, `embed_sequence`) belong to [`CandleLm`]; this file
//! holds the head and the drafting loop. A step reads the vocabulary logits back once
//! (`lm_head_top1` reduces them on the host: 147 KB, where MLX reduces on the GPU and transfers
//! 8 bytes); nothing else leaves the device.
//!
//! Devices: the heads load onto the device of the process policy (`CHIME_CANDLE_DEVICE` or the
//! kit default), like the backbone; hidden states that arrive from a backbone on another device
//! are moved (a no-op when the devices agree).
//!
//! # Mirrors of frozen MLX code
//!
//! `is_clean_ghost_piece` and the gate constants copy `mlx_backend.rs` (a frozen file, so the
//! copy cannot be shared); they are pinned by the `eagle` / `ghost_e2e` goldens while both exist.

use std::path::Path;

use chime_candle::{
    bidir::linear_f32,
    device::{DType, Device, Tensor},
    eagle::{EagleBackboneShape, EagleDraftHead, EagleKvState},
    loader::load_raw_tensors,
    quant::Linear,
};

use super::{
    lm::{CandleHidden, CandleLm},
    loader::{err, fail, resolve_device},
};
use crate::{GhostDrafter, ModelConfig, NeuralError, SMART_PUNCT_LABELS, SmartPunct};

/// Candle smart-punctuation head: a 2-layer F32 MLP over the last hidden row.
#[derive(Debug)]
pub struct CandleSmartPunct {
    /// `punct_head.fc1`: hidden -> 512, with bias.
    fc1: Linear,
    /// `punct_head.fc2`: 512 -> 7 classes, with bias.
    fc2: Linear,
    device: Device,
}

impl CandleSmartPunct {
    /// Loads `smart_punct_head_fp16.safetensors` (or the v2 file) onto `device`.
    ///
    /// # Errors
    ///
    /// Fails when the file cannot be read, a tensor is missing, or the shapes are not
    /// `hidden -> width -> 7`.
    pub(super) fn load_on(path: &Path, device: &Device) -> Result<Self, NeuralError> {
        let mut raw = load_raw_tensors(path, device).map_err(err)?;
        let fc1 = linear_f32(&mut raw, "punct_head.fc1").map_err(err)?;
        let fc2 = linear_f32(&mut raw, "punct_head.fc2").map_err(err)?;
        for (name, layer) in [("punct_head.fc1", &fc1), ("punct_head.fc2", &fc2)] {
            if layer.bias().is_none() {
                return Err(fail(format!("missing tensor `{name}.bias`")));
            }
        }
        if fc1.out_features() != fc2.in_features() || fc2.out_features() != SMART_PUNCT_LABELS.len()
        {
            return Err(fail(format!(
                "smart punct head is {} -> {} -> {}, expected hidden -> width -> {} classes",
                fc1.in_features(),
                fc1.out_features(),
                fc2.out_features(),
                SMART_PUNCT_LABELS.len()
            )));
        }
        Ok(Self {
            fc1,
            fc2,
            device: device.clone(),
        })
    }

    /// The 7 class logits (`F32`) of one hidden row (any shape with `hidden` elements, any float
    /// dtype, any device).
    pub(super) fn logits_of_row(&self, row: &Tensor) -> Result<Vec<f32>, NeuralError> {
        let width = self.fc1.in_features();
        if row.elem_count() != width {
            return Err(fail(format!(
                "smart punct: a hidden row of {} values, the head reads {width}",
                row.elem_count()
            )));
        }
        let x = row
            .to_device(&self.device)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.reshape((1, width)))
            .map_err(err)?;
        self.fc1
            .forward(&x)
            .and_then(|h| h.silu())
            .and_then(|h| self.fc2.forward(&h))
            .and_then(|l| l.flatten_all())
            .and_then(|l| l.to_vec1::<f32>())
            .map_err(err)
    }
}

/// `(argmax, softmax probability of it)` of the class logits, as `SmartPunctHead` computes them:
/// the first maximum wins a tie, the probability is `1 / sum(exp(l - max))` accumulated in `f64`.
fn class_and_prob(vals: &[f32]) -> (usize, f32) {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in vals.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    let sum_exp: f64 = vals.iter().map(|&v| f64::from((v - best_v).exp())).sum();
    #[allow(clippy::cast_possible_truncation)] // an f64 probability stored as f32
    let prob = if sum_exp > 0.0 {
        (1.0 / sum_exp) as f32
    } else {
        0.0
    };
    (best_i, prob)
}

impl SmartPunct<CandleLm> for CandleSmartPunct {
    fn load_safetensors(path: &Path) -> Result<Self, NeuralError> {
        Self::load_on(path, &resolve_device()?)
    }

    fn predict_last(&self, h_seq: &CandleHidden) -> Result<(usize, f32), NeuralError> {
        let len = h_seq.seq_len();
        if len == 0 {
            return Err(fail("smart punct: empty hidden sequence"));
        }
        let last = h_seq.tensor().narrow(1, len - 1, 1).map_err(err)?;
        Ok(class_and_prob(&self.logits_of_row(&last)?))
    }
}

/// The draft is abandoned when the first token's probability is below this.
const MIN_FIRST_PROB: f32 = 0.12;
/// ... or when a later step's probability is below this.
const MIN_STEP_PROB: f32 = 0.20;
/// The phrase is dropped when its mean token probability is below this.
const MIN_AVG_PROB: f32 = 0.18;
/// Draft steps after the first token (a phrase has at most `1 + MAX_EXTRA_STEPS` tokens).
const MAX_EXTRA_STEPS: usize = 3;
/// Characters a phrase may have.
const MAX_CHARS: usize = 10;

/// Candle EAGLE ghost drafter: the 1-layer 4-bit draft head and the drafting loop.
#[derive(Debug)]
pub struct CandleEagle {
    head: EagleDraftHead,
}

impl CandleEagle {
    /// Loads `eagle_ghost.safetensors` (or `eagle_draft_fp16.safetensors`,
    /// `eagle_draft.safetensors`) with the optional `eagle_config.json` of `model_dir` onto
    /// `device`, auto-detecting the 1-layer and the 2-layer architectures.
    ///
    /// # Errors
    ///
    /// Fails when no file can be read, a tensor is missing, or the head does not fit the backbone.
    pub(super) fn load_on(
        model_dir: &Path,
        base_cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self, NeuralError> {
        let st_path = [
            "eagle_ghost.safetensors",
            "eagle_draft_fp16.safetensors",
            "eagle_draft.safetensors",
        ]
        .into_iter()
        .map(|name| model_dir.join(name))
        .find(|p| p.is_file())
        .unwrap_or_else(|| model_dir.join("eagle_ghost.safetensors"));
        let cfg_path = model_dir.join("eagle_config.json");
        let backbone = EagleBackboneShape {
            num_attention_heads: base_cfg.num_attention_heads,
            num_key_value_heads: base_cfg.num_key_value_heads,
            head_dim: base_cfg.effective_head_dim(),
            rms_norm_eps: base_cfg.rms_norm_eps,
            rope_theta: base_cfg.rope_theta,
        };
        let head = EagleDraftHead::load(
            &st_path,
            cfg_path.is_file().then_some(cfg_path.as_path()),
            backbone,
            device,
        )
        .map_err(err)?;
        if head.hidden_size() != base_cfg.hidden_size {
            return Err(fail(format!(
                "eagle head is {} wide, the backbone's hidden size is {}",
                head.hidden_size(),
                base_cfg.hidden_size
            )));
        }
        Ok(Self { head })
    }

    /// Number of transformer layers of the head (`1` or `2`).
    #[cfg(test)]
    pub(super) fn num_layers(&self) -> usize {
        self.head.num_layers()
    }
}

/// One draft run in progress: the head's incremental KV and the inputs of its next step.
struct DraftRun<'a> {
    eagle: &'a CandleEagle,
    backbone: &'a CandleLm,
    kv: EagleKvState,
    pending_h: Tensor,
    pending_emb: Tensor,
}

/// One drafted token: the argmax of the backbone's `lm_head` over the head's output, its
/// probability, and that output (the hidden input of the next step).
struct DraftStep {
    tid: u32,
    prob: f32,
    hidden: Tensor,
}

impl<'a> DraftRun<'a> {
    /// Primes the run with the whole prompt as one chunk: the backbone's hidden rows `h_seq` and
    /// the embeddings of the prompt SHIFTED left by one token with the first drafted token
    /// appended, so that row `t` pairs the hidden state at `t` with the token that followed it.
    /// (`h_seq` and `prompt_ids` have the same length, checked by the head.)
    fn start(
        eagle: &'a CandleEagle,
        backbone: &'a CandleLm,
        prompt_ids: &[u32],
        h_seq: &CandleHidden,
        first_tid: u32,
    ) -> Result<Self, NeuralError> {
        let mut init_toks: Vec<u32> = Vec::with_capacity(prompt_ids.len());
        init_toks.extend_from_slice(prompt_ids.get(1..).unwrap_or_default());
        init_toks.push(first_tid);
        Ok(Self {
            kv: eagle.head.new_kv_state().map_err(err)?,
            pending_h: eagle.to_head(h_seq.tensor())?,
            pending_emb: eagle.to_head(&backbone.embed_sequence(&init_toks)?)?,
            eagle,
            backbone,
        })
    }

    /// Runs the head on the pending inputs (appending to its KV) and projects the result through
    /// the backbone's `lm_head`.
    fn step(&mut self) -> Result<DraftStep, NeuralError> {
        let hidden = self
            .eagle
            .head
            .step_draft(&self.pending_h, &self.pending_emb, &mut self.kv)
            .map_err(err)?;
        let to_lm = hidden.to_device(&self.backbone.device).map_err(err)?;
        let (tid, prob) = self.backbone.lm_head_top1(&to_lm)?;
        Ok(DraftStep { tid, prob, hidden })
    }

    /// Accepts a step: its output and the embedding of its token are the inputs of the next one.
    fn accept(&mut self, step: &DraftStep) -> Result<(), NeuralError> {
        self.pending_h = step.hidden.clone();
        self.pending_emb = self
            .eagle
            .to_head(&self.backbone.embed_sequence(&[step.tid])?)?;
        Ok(())
    }
}

impl CandleEagle {
    /// `t` on the device of the head: a no-op when the head and the backbone share a device
    /// (always, in the product: both load through the same policy).
    fn to_head(&self, t: &Tensor) -> Result<Tensor, NeuralError> {
        t.to_device(self.head.device()).map_err(err)
    }
}

impl GhostDrafter<CandleLm> for CandleEagle {
    fn load_dir(model_dir: &Path, base_cfg: &ModelConfig) -> Result<Self, NeuralError> {
        Self::load_on(model_dir, base_cfg, &resolve_device()?)
    }

    fn draft_phrase(
        &self,
        backbone: &CandleLm,
        prompt_ids: &[u32],
        h_seq: &CandleHidden,
        vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError> {
        let seq_len = h_seq.seq_len();
        if seq_len < 2 || prompt_ids.len() < 2 {
            return Ok(None);
        }
        let h_last = h_seq
            .tensor()
            .narrow(1, seq_len - 1, 1)
            .and_then(|t| t.to_device(&backbone.device))
            .map_err(err)?;
        let (first_tid, p0) = backbone.lm_head_top1(&h_last)?;
        if p0 < MIN_FIRST_PROB {
            return Ok(None);
        }
        let Some(first_piece) = vocab_tokens.get(first_tid as usize) else {
            return Ok(None);
        };
        if !is_clean_ghost_piece(first_piece) {
            return Ok(None);
        }

        let mut drafted_ids = vec![first_tid];
        let mut out = first_piece.clone();
        let mut prob_sum = p0;

        let mut run = DraftRun::start(self, backbone, prompt_ids, h_seq, first_tid)?;
        for _ in 0..MAX_EXTRA_STEPS {
            if out.chars().count() >= MAX_CHARS {
                break;
            }
            let step = run.step()?;
            if step.prob < MIN_STEP_PROB || drafted_ids.contains(&step.tid) {
                break;
            }
            let Some(piece) = vocab_tokens.get(step.tid as usize) else {
                break;
            };
            if !is_clean_ghost_piece(piece) {
                break;
            }
            if out.chars().count() + piece.chars().count() > MAX_CHARS {
                break;
            }
            out.push_str(piece);
            drafted_ids.push(step.tid);
            prob_sum += step.prob;
            run.accept(&step)?;
        }

        let avg_prob = prob_sum / f32::from(u16::try_from(drafted_ids.len()).unwrap_or(1));
        let n_chars = out.chars().count();
        if n_chars >= 2 && avg_prob >= MIN_AVG_PROB {
            Ok(Some(out))
        } else {
            Ok(None)
        }
    }
}

/// Whether a vocabulary piece may be drafted: non-empty, no control characters, not blank and no
/// punctuation (`SmartPunct` owns punctuation, so the drafter never suggests stray commas or
/// sentence breaks). A copy of the private `is_clean_ghost_piece` of `mlx_backend.rs`.
fn is_clean_ghost_piece(piece: &str) -> bool {
    if piece.is_empty() || piece.chars().any(char::is_control) {
        return false;
    }
    let trimmed = piece.trim();
    if trimmed.is_empty() {
        return false;
    }
    !trimmed.chars().any(|c| {
        matches!(
            c,
            '，' | '。'
                | '？'
                | '！'
                | '、'
                | '；'
                | '：'
                | '“'
                | '”'
                | '‘'
                | '’'
                | '（'
                | '）'
                | '《'
                | '》'
                | ','
                | '.'
                | '?'
                | '!'
                | ';'
                | ':'
                | '"'
                | '\''
                | '('
                | ')'
        )
    })
}

/// The devices the tests of the heads and of the judge run on: the CPU and, when there is one, the
/// GPU (`CHIME_TEST_DEVICES=cpu` restricts the list to the CPU).
#[cfg(test)]
pub(super) fn test_devices() -> Vec<Device> {
    use chime_candle::device::select;
    use chime_nn::ComputeDevice;

    let mut devices = vec![Device::Cpu];
    if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
        return devices;
    }
    if let Ok(gpu) = select(ComputeDevice::Gpu) {
        devices.push(gpu);
    }
    devices
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines,
    clippy::similar_names,
    clippy::type_complexity
)]
mod tests {
    use std::{
        collections::HashMap,
        path::{Path, PathBuf},
    };

    use chime_candle::{device::name, loader::RawTensors};
    use chime_nn::st_header::read_all_f32;
    use serde_json::Value;

    use super::*;
    use crate::{CausalLm, Reranker, test_support::require_fixtures};

    /// `(golden root, Tier-1 pack)` from `CHIME_GOLDEN_DIR` and `CHIME_REAL_MODEL_DIR`: the
    /// variables of `bin/candle-gates`. Without them the test prints SKIP and passes;
    /// `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure.
    fn fixtures() -> Option<(PathBuf, PathBuf)> {
        let var = |k: &str| std::env::var_os(k).map(PathBuf::from);
        let pack_ok = |p: &Path| {
            ["smart_punct_head_fp16", "eagle_ghost"]
                .iter()
                .all(|f| p.join(format!("{f}.safetensors")).is_file())
        };
        match (var("CHIME_GOLDEN_DIR"), var("CHIME_REAL_MODEL_DIR")) {
            (Some(golden), Some(pack)) if pack_ok(&pack) => Some((golden, pack)),
            _ => {
                assert!(
                    !require_fixtures(),
                    "CHIME_REQUIRE_FIXTURES is set but CHIME_GOLDEN_DIR / CHIME_REAL_MODEL_DIR \
                     (with the heads) are not"
                );
                eprintln!("SKIP: CHIME_GOLDEN_DIR / CHIME_REAL_MODEL_DIR are not set");
                None
            }
        }
    }

    /// The builds a head is judged against: the shipped MLX 0.32.2 (non-NAX) and the primary
    /// goldens (0.32.5 with NAX), as `(label, directory)`.
    fn builds(root: &Path) -> [(&'static str, PathBuf); 2] {
        [
            ("alt_mlx_0.32.2", root.join("alt_mlx_0.32.2")),
            ("primary 0.32.5 NAX", root.to_path_buf()),
        ]
    }

    fn json(path: &Path) -> Value {
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
    }

    /// The tensors of golden group `name` of the build directory `dir`.
    fn tensors(dir: &Path, name: &str) -> HashMap<String, (Vec<usize>, Vec<f32>)> {
        read_all_f32(&dir.join(format!("{name}.safetensors"))).unwrap()
    }

    /// `(max_abs, rms)` of `candle_tol` of the tensor `key` of `tolerances.json`.
    fn tol(root: &Path, key: &str) -> (f32, f32) {
        let t = &json(&root.join("tolerances.json"))["tensors"][key]["candle_tol"];
        (
            t["max_abs"].as_f64().unwrap() as f32,
            t["rms"].as_f64().unwrap() as f32,
        )
    }

    /// `scalars.<name>.candle_tol_abs` of `tolerances.json`.
    fn scalar_tol(root: &Path, name: &str) -> f32 {
        json(&root.join("tolerances.json"))["scalars"][name]["candle_tol_abs"]
            .as_f64()
            .unwrap() as f32
    }

    /// `(max |a - b|, rms(a - b))`.
    fn diff(a: &[f32], b: &[f32]) -> (f32, f32) {
        assert_eq!(a.len(), b.len());
        let mut max = 0f32;
        let mut sq = 0f64;
        for (&x, &y) in a.iter().zip(b) {
            let d = (x - y).abs();
            assert!(!d.is_nan(), "NaN in a comparison ({x} vs {y})");
            max = max.max(d);
            sq += f64::from(d) * f64::from(d);
        }
        (max, (sq / a.len().max(1) as f64).sqrt() as f32)
    }

    /// `values` as an F16 tensor `[1, n, width]` on `device` (the goldens store f16 values as f32,
    /// so the conversion is exact).
    fn hidden_on(values: &[f32], width: usize, device: &Device) -> Tensor {
        Tensor::from_slice(values, (1, values.len() / width, width), &Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F16))
            .and_then(|t| t.to_device(device))
            .unwrap()
    }

    fn model_config(pack: &Path) -> ModelConfig {
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap()
    }

    /// The Tier-1 backbone of the pack on `device` (the engine's loader picks the device from the
    /// process policy; the tests choose it per case).
    fn backbone_on(pack: &Path, device: &Device) -> CandleLm {
        let mut raw: RawTensors =
            load_raw_tensors(&pack.join("model.safetensors"), device).unwrap();
        CandleLm::from_raw_tensors(&model_config(pack), &mut raw, device).unwrap()
    }

    fn vocab_of(pack: &Path) -> Vec<String> {
        serde_json::from_slice(&std::fs::read(pack.join("vocab.json")).unwrap()).unwrap()
    }

    #[test]
    fn the_class_is_the_first_maximum_and_its_probability_the_softmax() {
        // a tie goes to the first index, like `SmartPunctHead`
        assert_eq!(class_and_prob(&[1.0, 3.0, 3.0, 0.0]).0, 1);
        let (class, prob) = class_and_prob(&[0.0, 1.0, 2.0, 0.5]);
        let denom: f64 = [0.0_f64, 1.0, 2.0, 0.5].iter().map(|v| v.exp()).sum();
        assert_eq!(class, 2);
        assert!((f64::from(prob) - 2.0_f64.exp() / denom).abs() < 1e-6);
        // one dominant logit: probability 1; all equal: 1 / n
        assert!((class_and_prob(&[100.0, 0.0]).1 - 1.0).abs() < 1e-6);
        assert!((class_and_prob(&[2.0; 7]).1 - 1.0 / 7.0).abs() < 1e-6);
        // nothing finite to rank: class 0, probability 0 (never NaN)
        let (c, p) = class_and_prob(&[f32::NAN; 7]);
        assert_eq!((c, p), (0, 0.0));
    }

    #[test]
    fn only_clean_pieces_may_be_drafted() {
        for ok in ["快乐", "公园", "ab", " 好", "地址", "AI"] {
            assert!(is_clean_ghost_piece(ok), "{ok:?}");
        }
        for bad in [
            "",
            " ",
            "\t",
            "\n",
            "，",
            "。",
            "？",
            "！",
            "、",
            "；",
            "：",
            "“好",
            "好”",
            "（",
            "）",
            "《书》",
            ",",
            ".",
            "?",
            "!",
            ";",
            ":",
            "\"",
            "'",
            "(",
            ")",
            "好。",
            "a\u{7}b",
            "\u{85}",
        ] {
            assert!(!is_clean_ghost_piece(bad), "{bad:?}");
        }
    }

    /// The oracle's `smart_punct` group: the 6 hidden rows the oracle fed its head, judged on the
    /// logits with the calibrated `candle_tol` (f32 end to end), the class (equal unless the two
    /// best golden logits are within 2e-3) and the probability (`smart_punct_prob`, 1e-4), on every
    /// device against both MLX builds.
    #[test]
    fn the_punct_head_reproduces_the_smart_punct_goldens() {
        let Some((root, pack)) = fixtures() else {
            return;
        };
        let (max_tol, rms_tol) = tol(&root, "smart_punct/logits");
        let p_tol = scalar_tol(&root, "smart_punct_prob");
        for device in test_devices() {
            let head =
                CandleSmartPunct::load_on(&pack.join("smart_punct_head_fp16.safetensors"), &device)
                    .unwrap();
            for (build, dir) in builds(&root) {
                let meta = json(&dir.join("smart_punct.json"));
                let t = tensors(&dir, "smart_punct");
                let (h_shape, h) = &t["h"];
                let (_, want) = &t["logits"];
                assert_eq!(h_shape, &[6, 1024]);
                let cases = meta["cases"].as_array().unwrap();
                assert_eq!(cases.len(), 6);
                let mut got = Vec::new();
                for (i, case) in cases.iter().enumerate() {
                    let row = hidden_on(&h[i * 1024..(i + 1) * 1024], 1024, &device);
                    let logits = head.logits_of_row(&row).unwrap();
                    assert_eq!(logits.len(), 7);
                    let (class, prob) = head.predict_last(&CandleHidden::new(row)).unwrap();
                    assert_eq!((class, prob), class_and_prob(&logits), "case {i}");
                    // the class follows the logits unless the golden's two best are within 2e-3
                    let mut gold: Vec<f32> = want[i * 7..(i + 1) * 7].to_vec();
                    gold.sort_by(|a, b| b.total_cmp(a));
                    let want_class = usize::try_from(case["class"].as_u64().unwrap()).unwrap();
                    assert!(
                        class == want_class || gold[0] - gold[1] < 2e-3,
                        "{build} case {i}: class {class}, golden {want_class}"
                    );
                    if class == want_class {
                        let want_prob = case["prob"].as_f64().unwrap() as f32;
                        assert!(
                            (prob - want_prob).abs() <= p_tol,
                            "{build} case {i}: prob {prob} vs {want_prob} (tol {p_tol})"
                        );
                    }
                    got.extend(logits);
                }
                let (max, rms) = diff(&got, want);
                eprintln!(
                    "smart_punct on {} vs {build}: max|C-G| {max:.2e} (tol {max_tol:.1e}), rms \
                     {rms:.2e} (tol {rms_tol:.1e})",
                    name(&device)
                );
                assert!(
                    max <= max_tol && rms <= rms_tol,
                    "{build}: {max:e} / {rms:e}"
                );
            }
        }
    }

    /// Bad head files are errors that say what is wrong.
    #[test]
    fn a_head_file_with_the_wrong_shape_is_rejected() {
        let Some((_, pack)) = fixtures() else {
            return;
        };
        let device = Device::Cpu;
        assert!(CandleSmartPunct::load_on(&pack.join("missing.safetensors"), &device).is_err());
        // the Tier-1 weights are not a punctuation head
        let err = CandleSmartPunct::load_on(&pack.join("model.safetensors"), &device)
            .unwrap_err()
            .to_string();
        assert!(err.contains("punct_head.fc1"), "{err}");
        // a hidden row of the wrong width
        let head =
            CandleSmartPunct::load_on(&pack.join("smart_punct_head_fp16.safetensors"), &device)
                .unwrap();
        let err = head
            .logits_of_row(&hidden_on(&[0.0; 512], 512, &device))
            .unwrap_err()
            .to_string();
        assert!(err.contains("512") && err.contains("1024"), "{err}");
        // an eagle head of another width than the backbone
        let mut cfg = model_config(&pack);
        cfg.hidden_size = 2048;
        let err = CandleEagle::load_on(&pack, &cfg, &device)
            .unwrap_err()
            .to_string();
        assert!(err.contains("1024") && err.contains("2048"), "{err}");
        // no file at all
        let empty = tempfile::tempdir().unwrap();
        assert!(CandleEagle::load_on(empty.path(), &model_config(&pack), &device).is_err());
    }

    /// The ghost path on the real backbone, head by head, against the oracle's `ghost_e2e` group
    /// (22 left contexts, the real tokenization given as `prompt_ids`): the punctuation class and
    /// probability, the first drafted token and its probability, and the drafted phrase, on every
    /// pairing of backbone device and head device against both MLX builds. A phrase may differ
    /// only in a context whose `min_gate_margin` flags it as fragile (< 0.01, the oracle's note);
    /// any such flip is printed. Probabilities follow `compare.py`: `smart_punct_prob` for the
    /// punctuation head, `lm_head_top1_prob` for the first token.
    #[test]
    fn the_heads_on_the_real_backbone_reproduce_the_ghost_e2e_goldens() {
        let Some((root, pack)) = fixtures() else {
            return;
        };
        let cfg = model_config(&pack);
        let vocab = vocab_of(&pack);
        let e_tol = scalar_tol(&root, "lm_head_top1_prob");
        let p_tol = scalar_tol(&root, "smart_punct_prob");
        let devices = test_devices();
        for lm_device in &devices {
            let lm = backbone_on(&pack, lm_device);
            for head_device in &devices {
                let punct = CandleSmartPunct::load_on(
                    &pack.join("smart_punct_head_fp16.safetensors"),
                    head_device,
                )
                .unwrap();
                let eagle = CandleEagle::load_on(&pack, &cfg, head_device).unwrap();
                assert_eq!(eagle.num_layers(), 1);
                let who = format!("backbone {} / heads {}", name(lm_device), name(head_device));
                // the cross pairings are a plumbing check: the shipped build only
                let builds: Vec<_> = builds(&root)
                    .into_iter()
                    .filter(|(label, _)| {
                        lm_device.same_device(head_device) || label.starts_with("alt")
                    })
                    .collect();
                for (build, dir) in builds {
                    let meta = json(&dir.join("ghost_e2e.json"));
                    let (mut judged, mut worst_p, mut worst_e) = (0usize, 0f32, 0f32);
                    let mut flips = Vec::new();
                    for case in meta["cases"].as_array().unwrap() {
                        let Some(ids) = case.get("prompt_ids") else {
                            continue; // a context the shared logic rejects before any model runs
                        };
                        let ids: Vec<u32> = ids
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                            .collect();
                        let ctx = case["left_context"].as_str().unwrap();
                        let fragile = case["min_gate_margin"].as_f64().unwrap() < 0.01;
                        let h = lm.forward_hidden_sequence(&ids).unwrap();

                        let (class, prob) = punct.predict_last(&h).unwrap();
                        let want_class =
                            usize::try_from(case["punct_class"].as_u64().unwrap()).unwrap();
                        assert_eq!(
                            class, want_class,
                            "{who} vs {build}: punct class of {ctx:?}"
                        );
                        let want_prob = case["punct_prob"].as_f64().unwrap() as f32;
                        worst_p = worst_p.max((prob - want_prob).abs());

                        let h_last = h.tensor().narrow(1, h.seq_len() - 1, 1).unwrap();
                        let (first, p0) = lm.lm_head_top1(&h_last).unwrap();
                        let want_first = &case["eagle_first"];
                        assert_eq!(
                            u64::from(first),
                            want_first[0].as_u64().unwrap(),
                            "{who} vs {build}: first token of {ctx:?}"
                        );
                        let want_p0 = want_first[1].as_f64().unwrap() as f32;
                        worst_e = worst_e.max((p0 - want_p0).abs());
                        assert!(
                            (p0 - want_p0).abs() <= e_tol,
                            "{who} vs {build}: {ctx:?} first prob {p0} vs {want_p0}"
                        );

                        let phrase = eagle.draft_phrase(&lm, &ids, &h, &vocab).unwrap();
                        let want_phrase = case["eagle_phrase"].as_str();
                        if phrase.as_deref() != want_phrase {
                            flips.push(format!(
                                "{ctx:?}: {phrase:?} vs {want_phrase:?} (margin {})",
                                case["min_gate_margin"]
                            ));
                            assert!(
                                fragile,
                                "{who} vs {build}: the phrase of {ctx:?} flipped in a context \
                                 that is not fragile: {phrase:?} vs {want_phrase:?}"
                            );
                        }
                        judged += 1;
                    }
                    eprintln!(
                        "ghost_e2e {who} vs {build}: {judged} contexts, worst |dp| punct \
                         {worst_p:.2e} (tol {p_tol:.0e} for identical hidden), first token \
                         {worst_e:.2e} (tol {e_tol:.1e}), phrase flips {flips:?}"
                    );
                    assert_eq!(judged, 21, "ghost_e2e has 21 contexts that run a model");
                    // The punctuation probability is fed by OUR backbone's hidden state, which
                    // differs from MLX's by f16 noise (the two MLX builds differ by up to 4.5e-4
                    // for the same reason; the 1e-4 `smart_punct_prob` tolerance holds for
                    // identical hidden inputs only). The class and every gate decision are
                    // asserted above; this is a regression guard at about three times the worst
                    // value observed on any device (9e-4), not a calibrated tolerance.
                    assert!(
                        worst_p <= 3e-3,
                        "{who} vs {build}: punctuation probability moved by {worst_p:e}"
                    );
                }
            }
        }
    }

    /// The drafter's own steps against the oracle's `eagle` group: for its 3 prompts the first
    /// token and the 3 teacher-forced steps with every gate bypassed (each step is fed the
    /// previous output and the embedding of that step's argmax token, the very chain the gated
    /// loop runs), judged on the argmax ids and their probabilities (`lm_head_top1_prob`, 0.0203)
    /// and on the concatenated pieces (`forced_phrase`), on every device against both MLX builds.
    /// This is the wiring of steps 1 and 2, which the gated phrases of `ghost_e2e` rarely reach.
    #[test]
    fn the_drafting_steps_reproduce_the_forced_chain_of_the_eagle_group() {
        let Some((root, pack)) = fixtures() else {
            return;
        };
        let cfg = model_config(&pack);
        let vocab = vocab_of(&pack);
        let e_tol = scalar_tol(&root, "lm_head_top1_prob");
        for device in test_devices() {
            let lm = backbone_on(&pack, &device);
            let eagle = CandleEagle::load_on(&pack, &cfg, &device).unwrap();
            for (build, dir) in builds(&root) {
                let meta = json(&dir.join("eagle.json"));
                let (mut cases, mut steps, mut worst) = (0usize, 0usize, 0f32);
                for case in meta["cases"].as_array().unwrap() {
                    let id = case["id"].as_str().unwrap();
                    let ids: Vec<u32> = case["prompt_ids"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| u32::try_from(v.as_u64().unwrap()).unwrap())
                        .collect();
                    let h = lm.forward_hidden_sequence(&ids).unwrap();
                    let h_last = h.tensor().narrow(1, ids.len() - 1, 1).unwrap();
                    let (first, p0) = lm.lm_head_top1(&h_last).unwrap();
                    let want_first = &case["first"];
                    assert_eq!(
                        u64::from(first),
                        want_first["tid"].as_u64().unwrap(),
                        "{build} {id}: first token"
                    );
                    worst = worst.max((p0 - want_first["prob"].as_f64().unwrap() as f32).abs());
                    // the oracle's shifted inputs: prompt[1..] + [first]
                    let shifted: Vec<u64> = case["init_tokens"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|v| v.as_u64().unwrap())
                        .collect();
                    let mut want_shifted: Vec<u64> =
                        ids[1..].iter().map(|&t| u64::from(t)).collect();
                    want_shifted.push(u64::from(first));
                    assert_eq!(shifted, want_shifted, "{build} {id}");

                    let mut run = DraftRun::start(&eagle, &lm, &ids, &h, first).unwrap();
                    let mut forced = vocab[first as usize].clone();
                    for (i, want) in case["steps"].as_array().unwrap().iter().enumerate() {
                        let step = run.step().unwrap();
                        assert_eq!(
                            u64::from(step.tid),
                            want["lm_head_top1_id"].as_u64().unwrap(),
                            "{build} {id} step {i}: argmax token ({} on {})",
                            step.tid,
                            name(&device)
                        );
                        let dp =
                            (step.prob - want["lm_head_top1_prob"].as_f64().unwrap() as f32).abs();
                        worst = worst.max(dp);
                        assert!(
                            dp <= e_tol,
                            "{build} {id} step {i}: probability {} vs {} on {}",
                            step.prob,
                            want["lm_head_top1_prob"],
                            name(&device)
                        );
                        forced.push_str(&vocab[step.tid as usize]);
                        run.accept(&step).unwrap();
                        steps += 1;
                    }
                    assert_eq!(
                        forced,
                        case["forced_phrase"].as_str().unwrap(),
                        "{build} {id}"
                    );
                    cases += 1;
                }
                eprintln!(
                    "eagle chain on {} vs {build}: {cases} prompts, {steps} steps, worst |dp| \
                     {worst:.2e} (tol {e_tol:.1e})",
                    name(&device)
                );
                assert_eq!((cases, steps), (3, 9));
            }
        }
    }

    /// `Reranker::predict_post_commit_ghost` (the shared composition: the `CompactVocab`
    /// tokenization of the last 40 characters, one causal pass, the punctuation gates, the
    /// drafter, the clause pause) on the candle engine against the oracle's ghost texts of the 22
    /// contexts, on the device of the process policy (run it again with `CHIME_CANDLE_DEVICE=cpu`
    /// for the CPU). A text may differ only in a context whose `min_gate_margin` flags it as
    /// fragile (< 0.01); any flip is printed.
    #[test]
    fn the_candle_reranker_reproduces_the_ghost_texts_of_the_oracle() {
        let Some((root, pack)) = fixtures() else {
            return;
        };
        let slm = Reranker::<chime_candle::CandleBackend>::load_dir(&pack).unwrap();
        assert!(slm.has_smart_punct() && slm.has_eagle_ghost());
        for (build, dir) in builds(&root) {
            let meta = json(&dir.join("ghost_e2e.json"));
            let (mut judged, mut flips) = (0usize, Vec::new());
            for case in meta["cases"].as_array().unwrap() {
                let ctx = case["left_context"].as_str().unwrap();
                let want = case["ghost"].as_str();
                let got = slm.predict_post_commit_ghost(ctx, true, true);
                if got.as_deref() != want {
                    let margin = case["min_gate_margin"].as_f64();
                    flips.push(format!("{ctx:?}: {got:?} vs {want:?} (margin {margin:?})"));
                    assert!(
                        margin.is_some_and(|m| m < 0.01),
                        "{build}: the ghost text of {ctx:?} flipped in a context that is not \
                         fragile: {got:?} vs {want:?}"
                    );
                }
                judged += 1;
            }
            eprintln!(
                "candle reranker vs {build}: {judged} contexts, {} flips {flips:?}",
                flips.len()
            );
            assert_eq!(judged, 22);
        }
        // the switches of the product: nothing enabled, nothing to say
        assert_eq!(
            slm.predict_post_commit_ghost("你明天下午有空吗", false, false),
            None
        );
        // never double-punctuate, never fire on a non-CJK tail or a clause of two characters
        assert_eq!(
            slm.predict_post_commit_ghost("你明天下午有空吗？", true, true),
            None
        );
        assert_eq!(slm.predict_post_commit_ghost("ab", true, true), None);
        assert_eq!(slm.predict_post_commit_ghost("你好", true, true), None);
    }
}
