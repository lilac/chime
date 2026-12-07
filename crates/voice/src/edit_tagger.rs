//! Non-autoregressive Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger`, 6-layer Qwen3-0.6B
//! Full-BPE, 4-bit MLX Metal, `< 10 ms`).
//!
//! Replaces unconstrained free-form autoregressive Pass 2 rewriting for all `[APPEND]` utterances:
//! every draft atom is tagged in ONE unmasked bidirectional Metal forward pass with bounded
//! operations (`KEEP`, `DEL`, `SUB_B`, `SUB_I`), a 7-class trailing-punctuation head, and an
//! open-vocabulary bilinear entity pointer over retrieved `rag_terms`.
//!
//! Because reconstruction can ONLY copy or delete original draft atoms, insert from 6 fixed
//! punctuation marks, or substitute an exact string from `rag_terms`, LLM question-answering
//! fabrication (`#445`), English script wipeout (`#424`), and premature EOS truncation (`#446`,
//! `#411`, `#52`) are structurally impossible.

use std::{collections::HashMap, fs, path::Path, sync::Mutex};

use chime_metal::{MetalBidirQwen3, load_optional_tensors_f32};
use chime_mlx::{
    ByteLevelBpe, Embedding, Linear, QuantConfig, Qwen3AttnConfig, Qwen3Layer, configure_metallib,
    eval_batch, mlx_dim, take_tensor, transpose_2d,
};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    fast::{rms_norm, scaled_dot_product_attention},
    nn::silu,
    ops::{
        concatenate,
        indexing::{TryIndexOp, argmax_axis, take_axis},
        softmax_axis,
    },
    transforms::eval,
};
use serde::Deserialize;

use crate::{VoiceError, phonetic_rag::PhoneticMemoryIndex};

const PUNCT_CHARS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];
/// Default `train_v29_bidir_edit_tagger.py` `punct_head` training class weights that were NOT
/// baked into the `v0.25.0` safetensors bias (`bayes_action_prior_weights` was baked, while
/// `punct_head` kept its `5.14x` comma-over-NONE odds skew). Subtracting `ln(w)` restores exact
/// Bayes posteriors at zero extra download cost.
const LEGACY_V25_PUNCT_PRIOR_WEIGHTS: [f32; 7] = [0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2];
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete a known spoken hesitation
/// filler (`呃`/`嗯`/`啊`/`额`/`um`/`uh`).
const FILLER_DEL_MIN_MARGIN: f32 = 0.60;
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required to delete an ordinary non-filler
/// content atom (`P(DEL) >= 90%`). Because non-autoregressive tagging scores each character
/// independently, moderate-confidence `DEL` near a filler (`"希望呃，就是"` -> `"希"`, `"看一下呃"`
/// -> `"看一"`) rips two-character words in half unless content deletions require high confidence.
const CONTENT_DEL_MIN_MARGIN: f32 = 2.20;
/// Minimum logit margin `logit(DEL) - logit(KEEP)` required for the weaker character of an
/// adjacent 2-character spoken discourse filler (`就是`/`然后`/`那个`/`这个`) when the stronger
/// character already clears [`CONTENT_DEL_MIN_MARGIN`], preventing non-autoregressive margin
/// cliffs from tearing `"就是"` into `"" + "是"`.
const DISCOURSE_PAIR_MIN_MARGIN: f32 = 1.20;
const ACT_KEEP: i32 = 0;

fn is_two_char_discourse_filler(a: &str, b: &str) -> bool {
    matches!((a, b), ("就", "是") | ("然", "后") | ("那" | "这", "个"))
}

/// Converts raw per-atom `KEEP`/`DEL` logits into span-coherent deletion decisions:
/// 1. Requires `FILLER_DEL_MIN_MARGIN` for single hesitation fillers (`呃`/`嗯`/…) and
///    `CONTENT_DEL_MIN_MARGIN` for general content atoms.
/// 2. Keeps 2-character spoken discourse fillers (`就是`/`然后`/`那个`/`这个`) atomic when both
///    characters predict `DEL`, one clears `CONTENT_DEL_MIN_MARGIN`, and the other clears
///    `DISCOURSE_PAIR_MIN_MARGIN` — preventing `"同时又不是，呃，就是很多"` ->
///    `"同时又不是是很多"`.
/// 3. Never rips a repeated 2-character unit `AB AB` (`一个一个`) into an orphaned `B` (`个长文`):
///    if the first `AB` is deleted and the second `AB` has `[DEL, KEEP]`, restores the second `A`
///    so the surviving unit stays intact (`一个长文`).
fn apply_coherent_del_margins(atoms: &[String], raw_acts: &[i32], act_logits: &[f32]) -> Vec<i32> {
    let n = atoms.len().min(raw_acts.len());
    let mut acts: Vec<i32> = (0..n)
        .map(|i| {
            let act = raw_acts[i];
            if act == ACT_DEL {
                let atom_str = atoms[i].as_str();
                let is_punct = atom_str.chars().count() == 1
                    && atom_str.chars().next().is_some_and(is_punct_char);
                if !is_punct
                    && let (Some(&k_lg), Some(&d_lg)) =
                        (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                {
                    let min_margin = if is_spoken_hesitation_atom(atom_str) {
                        FILLER_DEL_MIN_MARGIN
                    } else {
                        CONTENT_DEL_MIN_MARGIN
                    };
                    if d_lg - k_lg < min_margin {
                        return ACT_KEEP;
                    }
                }
            }
            act
        })
        .collect();

    // Atomic 2-character discourse filler hysteresis (`就是` / `然后` / `那个` / `这个`).
    for i in 0..n.saturating_sub(1) {
        if raw_acts[i] == ACT_DEL
            && raw_acts[i + 1] == ACT_DEL
            && (acts[i] == ACT_DEL) != (acts[i + 1] == ACT_DEL)
            && is_two_char_discourse_filler(&atoms[i], &atoms[i + 1])
            && let (Some(&k0), Some(&d0), Some(&k1), Some(&d1)) = (
                act_logits.get(i * 4),
                act_logits.get(i * 4 + 1),
                act_logits.get((i + 1) * 4),
                act_logits.get((i + 1) * 4 + 1),
            )
        {
            let m0 = d0 - k0;
            let m1 = d1 - k1;
            if m0.max(m1) >= CONTENT_DEL_MIN_MARGIN && m0.min(m1) >= DISCOURSE_PAIR_MIN_MARGIN {
                acts[i] = ACT_DEL;
                acts[i + 1] = ACT_DEL;
            }
        }
    }

    // Repeated 2-character unit integrity (`一个一个长文` -> `一个长文`, never `个长文`).
    for i in 0..n.saturating_sub(3) {
        if atoms[i] == atoms[i + 2]
            && atoms[i + 1] == atoms[i + 3]
            && atoms[i].chars().all(is_cjk)
            && atoms[i + 1].chars().all(is_cjk)
            && acts[i] == ACT_DEL
            && acts[i + 1] == ACT_DEL
            && acts[i + 2] == ACT_DEL
            && acts[i + 3] == ACT_KEEP
        {
            acts[i + 2] = ACT_KEEP;
        }
    }

    acts
}

fn is_spoken_hesitation_atom(atom: &str) -> bool {
    matches!(
        atom.to_ascii_lowercase().as_str(),
        "呃" | "嗯" | "啊" | "额" | "唉" | "唔" | "哦" | "um" | "uh" | "er" | "erm"
    )
}

fn has_explicit_self_correction_cue(draft: &str) -> bool {
    const CUES: [&str; 10] = [
        "不对",
        "说错",
        "重说",
        "不是",
        "等等",
        "改成",
        "换成",
        "算了",
        "scratch that",
        "actually no",
    ];
    let low = draft.to_ascii_lowercase();
    CUES.iter().any(|cue| low.contains(cue))
}

/// Prevents non-autoregressive `DEL` runs from silently wiping multi-atom non-filler content spans
/// (e.g. `"UI的话，我"` before `"呃，就是"`) when the utterance contains neither an explicit
/// self-correction cue (`不对`/`说错`/`重说`) nor an immediate stutter repetition of the next span.
fn guard_non_filler_content_deletions(draft: &str, atoms: &[String], acts: &mut [i32]) {
    if has_explicit_self_correction_cue(draft) {
        return;
    }
    let n = atoms.len().min(acts.len());
    let mut i = 0;
    while i < n {
        if acts[i] != ACT_DEL {
            i += 1;
            continue;
        }
        let start = i;
        while i < n && acts[i] == ACT_DEL {
            i += 1;
        }
        let end = i;
        let non_filler_indices: Vec<usize> = (start..end)
            .filter(|&k| {
                let a = atoms[k].as_str();
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .collect();
        if non_filler_indices.len() < 2 {
            continue;
        }
        // Allow genuine stutter deletions where the deleted non-filler span repeats immediately
        // after `end` (e.g. `这个 这个` or `然后 然后`).
        let del_seq: Vec<&str> = non_filler_indices
            .iter()
            .map(|&k| atoms[k].as_str())
            .collect();
        let next_seq: Vec<&str> = (end..n)
            .filter(|&k| acts[k] != ACT_DEL)
            .map(|k| atoms[k].as_str())
            .filter(|a| {
                let is_p = a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char);
                !is_p && !is_spoken_hesitation_atom(a)
            })
            .take(del_seq.len())
            .collect();
        if del_seq == next_seq {
            continue;
        }
        // Restore every non-filler content atom (and any internal punctuation inside the span),
        // while still keeping hesitation fillers inside the run deleted.
        for k in start..end {
            if !is_spoken_hesitation_atom(&atoms[k]) {
                acts[k] = ACT_KEEP;
            }
        }
    }
}
const ACT_DEL: i32 = 1;
const ACT_SUB_B: i32 = 2;
const ACT_SUB_I: i32 = 3;

const UTT_ABORT: i32 = 1;
const UTT_REWRITE: i32 = 2;

const MAX_SEQ_LEN: usize = 384;
const MAX_ENTITIES: usize = 16;
const MAX_PREV_CHARS: usize = 96;

/// Decision produced by [`BidirEditTagger::edit_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditTagDecision {
    /// Cleaned text produced exclusively via bounded copy/delete/punct/entity-sub edits.
    Append(String),
    /// Utterance-level abort/cancel (`"算了"` / pure hesitation fillers).
    AbortNoop,
    /// Explicit cross-sentence rewrite intent (only emitted when `has_prev == true`).
    RewritePrev,
    /// Intra-utterance spoken self-repair / slot replacement detected by the frozen-backbone
    /// `SemanticRepairRouter` (`DES-372`). Carries the bounded `v3` fast-path reconstruction as an
    /// immediate zero-degradation fallback when the slow-channel 1.7B model is unavailable.
    SemanticRepair {
        /// Exact `v3` fast-path output to use if the slow channel is unavailable or guarded out.
        fast_fallback: String,
        /// Router confidence probability scaled to `[0..=1000]`.
        score_milli: u16,
    },
}

#[derive(Debug, Deserialize)]
struct EditTaggerQuantConfig {
    bits: i32,
    group_size: i32,
    #[serde(default)]
    embed_bits: Option<i32>,
    #[serde(default)]
    embed_group_size: Option<i32>,
}

#[derive(Debug, Deserialize)]
struct EditTaggerConfig {
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    #[serde(default = "default_rms_eps")]
    rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    rope_theta: f32,
    #[serde(default)]
    quantization: Option<EditTaggerQuantConfig>,
    /// Present when `action_head.2.bias` already had `-ln(w)` baked during export (`v0.25.0+`).
    #[serde(default)]
    bayes_action_prior_weights: Option<Vec<f32>>,
    /// Present when `punct_head.2.bias` already had `-ln(w)` baked during export (`v2+`).
    #[serde(default)]
    bayes_punct_prior_weights: Option<Vec<f32>>,
    /// Present when entity pointer includes a learnable `NULL` slot 0 (`v6+`).
    #[serde(default)]
    has_null_ent_slot: bool,
    /// Present when the model was trained with `|P:<prev_tail>` cross-sentence context (`v6+`).
    #[serde(default)]
    supports_prev_context: bool,
    /// Calibrated probability threshold for escalating to the `Qwen3-1.7B` slow channel.
    #[serde(default = "default_repair_router_threshold")]
    repair_router_threshold: f32,
    /// Attention heads in the optional 1-layer Transformer `SemanticRepairRouter` (`v8b+`).
    #[serde(default = "default_repair_router_num_heads")]
    repair_router_num_heads: usize,
}

const fn default_repair_router_threshold() -> f32 {
    0.70
}

const fn default_repair_router_num_heads() -> usize {
    4
}

const fn default_rms_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

#[derive(Debug)]
struct MlpHead {
    w0_t: Array,
    b0: Array,
    w2_t: Array,
    b2: Array,
}

impl MlpHead {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w0_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.0.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b0 = take_tensor(raw, &format!("{prefix}.0.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let w2_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.2.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b2 = take_tensor(raw, &format!("{prefix}.2.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w0_t, b0, w2_t, b2 })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w0_t);
        out.push(&self.b0);
        out.push(&self.w2_t);
        out.push(&self.b2);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        let h1 = silu(
            &x.matmul(&self.w0_t)
                .and_then(|v| v.add(&self.b0))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?,
        )
        .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        h1.matmul(&self.w2_t)
            .and_then(|v| v.add(&self.b2))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

#[derive(Debug)]
struct DenseLinearF32 {
    w_t: Array,
    b: Array,
}

impl DenseLinearF32 {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w_t = transpose_2d(&take_tensor(raw, &format!("{prefix}.weight"))?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let b = take_tensor(raw, &format!("{prefix}.bias"))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        Ok(Self { w_t, b })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        out.push(&self.w_t);
        out.push(&self.b);
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        x.matmul(&self.w_t)
            .and_then(|v| v.add(&self.b))
            .map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

/// Optional 1-layer Bidirectional Self-Attention block (`d_model=256`, `4 heads`, `~1.7 MB` BF16)
/// mounted inside [`RepairRouterHead`] so the router can attend across retracted and replacement
/// spans while keeping all 84 `v3` backbone tensors 100% frozen (`DES-372`).
#[derive(Debug)]
struct RepairRouterTransformer {
    in_proj: DenseLinearF32,
    pos_emb: Array,
    norm1: Array,
    qkv: DenseLinearF32,
    o_proj: DenseLinearF32,
    norm2: Array,
    ff1: DenseLinearF32,
    ff2: DenseLinearF32,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    max_pos: usize,
}

impl RepairRouterTransformer {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        num_heads: usize,
    ) -> Result<Self, VoiceError> {
        let in_proj = DenseLinearF32::load(raw, "repair_router.in_proj")?;
        let pos_emb = take_tensor(raw, "repair_router.pos_emb")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let norm1 = take_tensor(raw, "repair_router.norm1")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let qkv = DenseLinearF32::load(raw, "repair_router.qkv")?;
        let o_proj = DenseLinearF32::load(raw, "repair_router.o_proj")?;
        let norm2 = take_tensor(raw, "repair_router.norm2")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let ff1 = DenseLinearF32::load(raw, "repair_router.ff1")?;
        let ff2 = DenseLinearF32::load(raw, "repair_router.ff2")?;
        let shape = pos_emb.shape();
        if shape.len() != 2 {
            return Err(VoiceError::Mlx(format!(
                "repair_router.pos_emb expected 2D shape, got {shape:?}"
            )));
        }
        let max_pos =
            usize::try_from(shape[0]).map_err(|_| VoiceError::Mlx("bad pos_emb".into()))?;
        let d_model =
            usize::try_from(shape[1]).map_err(|_| VoiceError::Mlx("bad pos_emb".into()))?;
        if d_model == 0 || !d_model.is_multiple_of(num_heads) {
            return Err(VoiceError::Mlx(format!(
                "repair_router d_model={d_model} not divisible by num_heads={num_heads}"
            )));
        }
        Ok(Self {
            in_proj,
            pos_emb,
            norm1,
            qkv,
            o_proj,
            norm2,
            ff1,
            ff2,
            d_model,
            num_heads,
            head_dim: d_model / num_heads,
            max_pos,
        })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        self.in_proj.collect_arrays(out);
        out.push(&self.pos_emb);
        out.push(&self.norm1);
        self.qkv.collect_arrays(out);
        self.o_proj.collect_arrays(out);
        out.push(&self.norm2);
        self.ff1.collect_arrays(out);
        self.ff2.collect_arrays(out);
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, h_draft: &Array) -> Result<Array, VoiceError> {
        let seq = usize::try_from(h_draft.shape()[0])
            .map_err(|_| VoiceError::Mlx("invalid router seq len".into()))?;
        let s_i32 = mlx_dim("router_seq", seq)?;
        let d_i32 = mlx_dim("router_d_model", self.d_model)?;
        let nh_i32 = mlx_dim("router_heads", self.num_heads)?;
        let hd_i32 = mlx_dim("router_head_dim", self.head_dim)?;

        let mut x = self.in_proj.forward(h_draft)?; // [S, d_model]
        let pos_slice = if seq <= self.max_pos {
            self.pos_emb
                .try_index((..s_i32, ..))
                .map_err(|e| VoiceError::Mlx(format!("router pos_emb slice failed: {e}")))?
        } else {
            let max_last = mlx_dim("router_max_pos_last", self.max_pos.saturating_sub(1))?;
            let idx: Vec<i32> = (0..seq)
                .map(|i| mlx_dim("pos_i", i).map(|v| v.min(max_last)))
                .collect::<Result<_, _>>()?;
            let idx_arr = Array::from_slice(&idx, &[s_i32]);
            take_axis(&self.pos_emb, &idx_arr, 0)
                .map_err(|e| VoiceError::Mlx(format!("router pos_emb gather failed: {e}")))?
        };
        x = x
            .add(&pos_slice)
            .map_err(|e| VoiceError::Mlx(format!("router pos add failed: {e}")))?;

        // 1. Bidirectional self-attention block
        let xn = rms_norm(&x, Some(&self.norm1), 1e-6)
            .map_err(|e| VoiceError::Mlx(format!("router norm1 failed: {e}")))?;
        let qkv = self.qkv.forward(&xn)?; // [S, 3*d_model]
        let q = qkv
            .try_index((.., ..d_i32))
            .and_then(|a| a.reshape(&[1, s_i32, nh_i32, hd_i32]))
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let k = qkv
            .try_index((.., d_i32..2 * d_i32))
            .and_then(|a| a.reshape(&[1, s_i32, nh_i32, hd_i32]))
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let v = qkv
            .try_index((.., 2 * d_i32..))
            .and_then(|a| a.reshape(&[1, s_i32, nh_i32, hd_i32]))
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let attn = scaled_dot_product_attention(&q, &k, &v, scale, None, None)
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .and_then(|a| a.reshape(&[s_i32, d_i32]))
            .map_err(|e| VoiceError::Mlx(format!("router sdpa failed: {e}")))?;
        let o_out = self.o_proj.forward(&attn)?;
        x = x.add(&o_out).map_err(|e| VoiceError::Mlx(e.to_string()))?;

        // 2. SiLU FFN block
        let xn2 = rms_norm(&x, Some(&self.norm2), 1e-6)
            .map_err(|e| VoiceError::Mlx(format!("router norm2 failed: {e}")))?;
        let f1 = self.ff1.forward(&xn2)?;
        let f_act = silu(&f1).map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let f2 = self.ff2.forward(&f_act)?;
        x.add(&f2).map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

/// Binary semantic self-repair router (`~2.2 MB` BF16, `< 0.25 ms`) mounted on frozen
/// `BidirEditTagger v3` hidden states (`DES-372`) to detect intra-utterance spoken self-repairs.
#[derive(Debug)]
struct RepairRouterHead {
    transformer: Option<RepairRouterTransformer>,
    probes_t: Array,
    fc1: DenseLinearF32,
    fc2: DenseLinearF32,
    inv_sqrt_d: f32,
    threshold: f32,
}

impl RepairRouterHead {
    fn load(
        raw: &mut std::collections::HashMap<String, Array>,
        hidden_size: usize,
        num_heads: usize,
        threshold: f32,
    ) -> Result<Self, VoiceError> {
        let transformer = if raw.contains_key("repair_router.in_proj.weight") {
            Some(RepairRouterTransformer::load(raw, num_heads.max(1))?)
        } else {
            None
        };
        let probes = take_tensor(raw, "repair_router.probes")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;
        let probes_t = transpose_2d(&probes)?; // [D_pool, P]
        let fc1 = DenseLinearF32::load(raw, "repair_router.fc1")?;
        let fc2 = DenseLinearF32::load(raw, "repair_router.fc2")?;
        let pool_dim = transformer.as_ref().map_or(hidden_size, |t| t.d_model);
        #[allow(clippy::cast_precision_loss)]
        let inv_sqrt_d = 1.0_f32 / (pool_dim as f32).sqrt();
        Ok(Self {
            transformer,
            probes_t,
            fc1,
            fc2,
            inv_sqrt_d,
            threshold,
        })
    }

    fn collect_arrays<'a>(&'a self, out: &mut Vec<&'a Array>) {
        if let Some(ref tr) = self.transformer {
            tr.collect_arrays(out);
        }
        out.push(&self.probes_t);
        self.fc1.collect_arrays(out);
        self.fc2.collect_arrays(out);
    }

    /// Computes scalar router logit `[1, 1]` over `[S_draft, D]` FP32 hidden states.
    fn forward_logit(&self, h_draft: &Array) -> Result<Array, VoiceError> {
        let h_in = match &self.transformer {
            Some(tr) => tr.forward(h_draft)?,
            None => h_draft.clone(),
        };
        let scale = Array::from_f32(self.inv_sqrt_d);
        let scores = h_in
            .matmul(&self.probes_t)
            .and_then(|s| s.multiply(&scale))
            .map_err(|e| VoiceError::Mlx(format!("repair_router score matmul failed: {e}")))?;
        let attn = softmax_axis(&scores, 0, true)
            .map_err(|e| VoiceError::Mlx(format!("repair_router softmax failed: {e}")))?;
        let attn_t = transpose_2d(&attn)?; // [P, S_draft]
        let pooled = attn_t
            .matmul(&h_in)
            .map_err(|e| VoiceError::Mlx(format!("repair_router pool matmul failed: {e}")))?;
        let flat_dim = pooled.size();
        let flat = pooled
            .reshape(&[1, mlx_dim("repair_router_flat", flat_dim)?])
            .map_err(|e| VoiceError::Mlx(format!("repair_router reshape failed: {e}")))?;
        let h1 = self.fc1.forward(&flat)?;
        let act = silu(&h1).map_err(|e| VoiceError::Mlx(e.to_string()))?;
        self.fc2.forward(&act)
    }
}

/// Pure-Rust FP32 dense linear projection (`weight [out_dim, in_dim]`, `bias [out_dim]`) for
/// zero-MLX `BidirEditTagger` classification, pointer, and router heads.
#[derive(Debug)]
struct CpuDenseLinear {
    weight: Vec<f32>,
    bias: Vec<f32>,
    in_dim: usize,
    out_dim: usize,
}

impl CpuDenseLinear {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let w_key = format!("{prefix}.weight");
        let b_key = format!("{prefix}.bias");
        let (w_shape, weight) = map
            .remove(&w_key)
            .ok_or_else(|| VoiceError::Mlx(format!("missing tensor `{w_key}`")))?;
        let (_b_shape, bias) = map
            .remove(&b_key)
            .ok_or_else(|| VoiceError::Mlx(format!("missing tensor `{b_key}`")))?;
        if w_shape.len() != 2 || bias.len() != w_shape[0] {
            return Err(VoiceError::Mlx(format!(
                "invalid linear head shape for `{prefix}`: w={w_shape:?}, b={}",
                bias.len()
            )));
        }
        Ok(Self {
            weight,
            bias,
            out_dim: w_shape[0],
            in_dim: w_shape[1],
        })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut out = vec![0.0_f32; rows * self.out_dim];
        let k_chunks = self.in_dim / 8;
        let k_rem_start = k_chunks * 8;
        for r in 0..rows {
            let x_row = &x[r * self.in_dim..(r + 1) * self.in_dim];
            let y_row = &mut out[r * self.out_dim..(r + 1) * self.out_dim];
            for o in 0..self.out_dim {
                let w_row = &self.weight[o * self.in_dim..(o + 1) * self.in_dim];
                let mut acc = [0.0_f32; 8];
                let x_c = x_row[..k_rem_start].as_chunks::<8>().0;
                let w_c = w_row[..k_rem_start].as_chunks::<8>().0;
                for (xv, wv) in x_c.iter().zip(w_c.iter()) {
                    for i in 0..8 {
                        acc[i] = xv[i].mul_add(wv[i], acc[i]);
                    }
                }
                let mut sum = self.bias[o]
                    + ((acc[0] + acc[1]) + (acc[2] + acc[3]))
                    + ((acc[4] + acc[5]) + (acc[6] + acc[7]));
                for k in k_rem_start..self.in_dim {
                    sum = x_row[k].mul_add(w_row[k], sum);
                }
                y_row[o] = sum;
            }
        }
        out
    }
}

#[derive(Debug)]
struct CpuMlpHead {
    l0: CpuDenseLinear,
    l2: CpuDenseLinear,
}

impl CpuMlpHead {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        prefix: &str,
    ) -> Result<Self, VoiceError> {
        let l0 = CpuDenseLinear::from_map(map, &format!("{prefix}.0"))?;
        let l2 = CpuDenseLinear::from_map(map, &format!("{prefix}.2"))?;
        Ok(Self { l0, l2 })
    }

    fn forward(&self, x: &[f32], rows: usize) -> Vec<f32> {
        let mut h = self.l0.forward(x, rows);
        for v in &mut h {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        self.l2.forward(&h, rows)
    }
}

fn cpu_rms_norm(x: &[f32], weight: &[f32], rows: usize, dim: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0_f32; rows * dim];
    #[allow(clippy::cast_precision_loss)]
    let inv_d = 1.0_f32 / (dim as f32);
    for r in 0..rows {
        let src = &x[r * dim..(r + 1) * dim];
        let dst = &mut out[r * dim..(r + 1) * dim];
        let sq_sum: f32 = src.iter().map(|&v| v * v).sum();
        let inv_rms = 1.0_f32 / (sq_sum * inv_d + eps).sqrt();
        for i in 0..dim {
            dst[i] = src[i] * inv_rms * weight[i];
        }
    }
    out
}

#[derive(Debug)]
struct CpuRepairRouterTransformer {
    in_proj: CpuDenseLinear,
    pos_emb: Vec<f32>,
    norm1: Vec<f32>,
    qkv: CpuDenseLinear,
    o_proj: CpuDenseLinear,
    norm2: Vec<f32>,
    ff1: CpuDenseLinear,
    ff2: CpuDenseLinear,
    d_model: usize,
    num_heads: usize,
    head_dim: usize,
    max_pos: usize,
}

impl CpuRepairRouterTransformer {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        num_heads: usize,
    ) -> Result<Self, VoiceError> {
        let in_proj = CpuDenseLinear::from_map(map, "repair_router.in_proj")?;
        let (pos_shape, pos_emb) = map
            .remove("repair_router.pos_emb")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.pos_emb".into()))?;
        let (_, norm1) = map
            .remove("repair_router.norm1")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.norm1".into()))?;
        let qkv = CpuDenseLinear::from_map(map, "repair_router.qkv")?;
        let o_proj = CpuDenseLinear::from_map(map, "repair_router.o_proj")?;
        let (_, norm2) = map
            .remove("repair_router.norm2")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.norm2".into()))?;
        let ff1 = CpuDenseLinear::from_map(map, "repair_router.ff1")?;
        let ff2 = CpuDenseLinear::from_map(map, "repair_router.ff2")?;
        if pos_shape.len() != 2 || pos_shape[1] == 0 || !pos_shape[1].is_multiple_of(num_heads) {
            return Err(VoiceError::Mlx(format!(
                "invalid repair_router.pos_emb shape {pos_shape:?} for num_heads={num_heads}"
            )));
        }
        let max_pos = pos_shape[0];
        let d_model = pos_shape[1];
        Ok(Self {
            in_proj,
            pos_emb,
            norm1,
            qkv,
            o_proj,
            norm2,
            ff1,
            ff2,
            d_model,
            num_heads,
            head_dim: d_model / num_heads,
            max_pos,
        })
    }

    #[allow(clippy::cast_precision_loss)]
    fn forward(&self, h_draft: &[f32], seq: usize) -> Vec<f32> {
        let d = self.d_model;
        let mut x = self.in_proj.forward(h_draft, seq);
        for s in 0..seq {
            let p_idx = s.min(self.max_pos.saturating_sub(1));
            let pos_row = &self.pos_emb[p_idx * d..(p_idx + 1) * d];
            let x_row = &mut x[s * d..(s + 1) * d];
            for i in 0..d {
                x_row[i] += pos_row[i];
            }
        }

        let xn = cpu_rms_norm(&x, &self.norm1, seq, d, 1e-6);
        let qkv = self.qkv.forward(&xn, seq); // [S, 3*d]
        let mut attn_out = vec![0.0_f32; seq * d];
        let scale = 1.0_f32 / (self.head_dim as f32).sqrt();
        let mut scores = vec![0.0_f32; seq];

        for h in 0..self.num_heads {
            let h_off = h * self.head_dim;
            for i in 0..seq {
                let q_row = &qkv[i * 3 * d + h_off..i * 3 * d + h_off + self.head_dim];
                let mut max_s = f32::NEG_INFINITY;
                for j in 0..seq {
                    let k_row = &qkv[j * 3 * d + d + h_off..j * 3 * d + d + h_off + self.head_dim];
                    let mut dot = 0.0_f32;
                    for t in 0..self.head_dim {
                        dot = q_row[t].mul_add(k_row[t], dot);
                    }
                    let sc = dot * scale;
                    scores[j] = sc;
                    if sc > max_s {
                        max_s = sc;
                    }
                }
                let mut sum_e = 0.0_f32;
                for sc in &mut scores {
                    *sc = (*sc - max_s).exp();
                    sum_e += *sc;
                }
                let inv_sum = if sum_e > 0.0 { 1.0_f32 / sum_e } else { 0.0 };
                let out_slice = &mut attn_out[i * d + h_off..i * d + h_off + self.head_dim];
                for (j, &w_raw) in scores.iter().enumerate() {
                    let w = w_raw * inv_sum;
                    let v_row =
                        &qkv[j * 3 * d + 2 * d + h_off..j * 3 * d + 2 * d + h_off + self.head_dim];
                    for t in 0..self.head_dim {
                        out_slice[t] = w.mul_add(v_row[t], out_slice[t]);
                    }
                }
            }
        }
        let o_out = self.o_proj.forward(&attn_out, seq);
        for (xv, ov) in x.iter_mut().zip(o_out.iter()) {
            *xv += *ov;
        }

        let xn2 = cpu_rms_norm(&x, &self.norm2, seq, d, 1e-6);
        let mut f1 = self.ff1.forward(&xn2, seq);
        for v in &mut f1 {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        let f2 = self.ff2.forward(&f1, seq);
        for (xv, fv) in x.iter_mut().zip(f2.iter()) {
            *xv += *fv;
        }
        x
    }
}

#[derive(Debug)]
struct CpuRepairRouterHead {
    transformer: Option<CpuRepairRouterTransformer>,
    probes: Vec<f32>,
    num_probes: usize,
    pool_dim: usize,
    fc1: CpuDenseLinear,
    fc2: CpuDenseLinear,
    inv_sqrt_d: f32,
    threshold: f32,
}

impl CpuRepairRouterHead {
    fn from_map(
        map: &mut HashMap<String, (Vec<usize>, Vec<f32>)>,
        hidden_size: usize,
        num_heads: usize,
        threshold: f32,
    ) -> Result<Self, VoiceError> {
        let transformer = if map.contains_key("repair_router.in_proj.weight") {
            Some(CpuRepairRouterTransformer::from_map(map, num_heads.max(1))?)
        } else {
            None
        };
        let (p_shape, probes) = map
            .remove("repair_router.probes")
            .ok_or_else(|| VoiceError::Mlx("missing repair_router.probes".into()))?;
        if p_shape.len() != 2 {
            return Err(VoiceError::Mlx(format!(
                "invalid repair_router.probes shape {p_shape:?}"
            )));
        }
        let num_probes = p_shape[0];
        let pool_dim = transformer.as_ref().map_or(hidden_size, |t| t.d_model);
        let fc1 = CpuDenseLinear::from_map(map, "repair_router.fc1")?;
        let fc2 = CpuDenseLinear::from_map(map, "repair_router.fc2")?;
        #[allow(clippy::cast_precision_loss)]
        let inv_sqrt_d = 1.0_f32 / (pool_dim as f32).sqrt();
        Ok(Self {
            transformer,
            probes,
            num_probes,
            pool_dim,
            fc1,
            fc2,
            inv_sqrt_d,
            threshold,
        })
    }

    fn forward_logit(&self, h_draft: &[f32], seq: usize) -> f32 {
        let owned;
        let h_in: &[f32] = if let Some(ref tr) = self.transformer {
            owned = tr.forward(h_draft, seq);
            &owned
        } else {
            h_draft
        };
        let d = self.pool_dim;
        let mut flat = vec![0.0_f32; self.num_probes * d];
        let mut weights = vec![0.0_f32; seq];
        for p in 0..self.num_probes {
            let probe = &self.probes[p * d..(p + 1) * d];
            let mut max_s = f32::NEG_INFINITY;
            for s in 0..seq {
                let row = &h_in[s * d..(s + 1) * d];
                let mut dot = 0.0_f32;
                for i in 0..d {
                    dot = row[i].mul_add(probe[i], dot);
                }
                let sc = dot * self.inv_sqrt_d;
                weights[s] = sc;
                if sc > max_s {
                    max_s = sc;
                }
            }
            let mut sum_e = 0.0_f32;
            for w in &mut weights {
                *w = (*w - max_s).exp();
                sum_e += *w;
            }
            let inv_sum = if sum_e > 0.0 { 1.0_f32 / sum_e } else { 0.0 };
            let dst = &mut flat[p * d..(p + 1) * d];
            for (s, &w_raw) in weights.iter().enumerate() {
                let w = w_raw * inv_sum;
                let row = &h_in[s * d..(s + 1) * d];
                for i in 0..d {
                    dst[i] = w.mul_add(row[i], dst[i]);
                }
            }
        }
        let mut h1 = self.fc1.forward(&flat, 1);
        for v in &mut h1 {
            *v = *v / (1.0_f32 + (-*v).exp());
        }
        let out = self.fc2.forward(&h1, 1);
        out.first().copied().unwrap_or(0.0)
    }
}

fn argmax_row_f32(row: &[f32]) -> i32 {
    let mut best_i = 0usize;
    let mut best_v = f32::NEG_INFINITY;
    for (i, &v) in row.iter().enumerate() {
        if v > best_v {
            best_v = v;
            best_i = i;
        }
    }
    i32::try_from(best_i).unwrap_or(0)
}

#[derive(Debug)]
struct MetalEditTaggerInner {
    backbone: MetalBidirQwen3,
    action_head: CpuMlpHead,
    punct_head: CpuMlpHead,
    ent_q: CpuDenseLinear,
    ent_k: CpuDenseLinear,
    null_ent_key: Option<Vec<f32>>,
    utt_head: CpuMlpHead,
    repair_router: Option<CpuRepairRouterHead>,
}

#[derive(Debug)]
struct MlxEditTaggerInner {
    embed: Embedding,
    layers: Vec<Qwen3Layer>,
    norm_w: Array,
    action_head: MlpHead,
    punct_head: MlpHead,
    ent_q: DenseLinearF32,
    ent_k: DenseLinearF32,
    null_ent_key: Option<Array>,
    utt_head: MlpHead,
    repair_router: Option<RepairRouterHead>,
}

#[derive(Debug)]
enum EditTaggerBackend {
    NativeMetal(Box<Mutex<MetalEditTaggerInner>>),
    Mlx(Box<MlxEditTaggerInner>),
}

/// Raw head predictions returned by either the native Metal 3.1 or MLX backend.
struct EditTaggerRawOutput {
    utt_cls: i32,
    act_logits: Vec<f32>,
    raw_acts: Vec<i32>,
    pncs: Vec<i32>,
    ptrs: Vec<i32>,
    repair_prob_opt: Option<f32>,
}

const EDIT_TAGGER_HEAD_TENSORS: &[&str] = &[
    "action_head.0.weight",
    "action_head.0.bias",
    "action_head.2.weight",
    "action_head.2.bias",
    "punct_head.0.weight",
    "punct_head.0.bias",
    "punct_head.2.weight",
    "punct_head.2.bias",
    "utt_head.0.weight",
    "utt_head.0.bias",
    "utt_head.2.weight",
    "utt_head.2.bias",
    "ent_q.weight",
    "ent_q.bias",
    "ent_k.weight",
    "ent_k.bias",
    "null_ent_key",
    "repair_router.probes",
    "repair_router.fc1.weight",
    "repair_router.fc1.bias",
    "repair_router.fc2.weight",
    "repair_router.fc2.bias",
    "repair_router.in_proj.weight",
    "repair_router.in_proj.bias",
    "repair_router.pos_emb",
    "repair_router.norm1",
    "repair_router.qkv.weight",
    "repair_router.qkv.bias",
    "repair_router.o_proj.weight",
    "repair_router.o_proj.bias",
    "repair_router.norm2",
    "repair_router.ff1.weight",
    "repair_router.ff1.bias",
    "repair_router.ff2.weight",
    "repair_router.ff2.bias",
];

fn prefer_native_metal_edit_tagger(cfg: &EditTaggerConfig) -> bool {
    if std::env::var("CHIME_BACKEND").is_ok_and(|v| v.eq_ignore_ascii_case("mlx")) {
        return false;
    }
    cfg.quantization
        .as_ref()
        .is_some_and(|q| matches!(q.bits, 4 | 8) && matches!(q.embed_bits.unwrap_or(q.bits), 4 | 8))
}

/// 6-layer Bidirectional Qwen3-0.6B Edit-Tagging Pass 2 engine (`< 10 ms` on Apple Silicon Metal).
#[derive(Debug)]
pub struct BidirEditTagger {
    cfg: EditTaggerConfig,
    bpe: ByteLevelBpe,
    bos_id: u32,
    backend: EditTaggerBackend,
}

impl BidirEditTagger {
    /// Loads a `BidirEditTagger` directory containing `config.json`, `vocab.json`, `merges.txt`,
    /// and `model.safetensors` (4-bit) or `edit_tagger_fp16.safetensors`.
    ///
    /// Defaults to native Metal 3.1 (zero MLX) for quantized checkpoints unless
    /// `CHIME_BACKEND=mlx` is explicitly set.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if any weight, config, or tokenizer file is missing or malformed.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        let cfg_bytes = fs::read(dir.join("config.json"))?;
        let cfg: EditTaggerConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger config.json parse failed: {e}")))?;
        let use_metal = prefer_native_metal_edit_tagger(&cfg);
        Self::load_from_dir_inner(dir, cfg, use_metal)
    }

    #[allow(clippy::too_many_lines)]
    fn load_from_dir_inner(
        dir: &Path,
        cfg: EditTaggerConfig,
        use_metal: bool,
    ) -> Result<Self, VoiceError> {
        let bpe = ByteLevelBpe::from_dir(dir)?;
        let bos_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);

        let st_path = [
            dir.join("model.safetensors"),
            dir.join("edit_tagger_fp16.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            VoiceError::Mlx(format!(
                "missing edit_tagger safetensors in {}",
                dir.display()
            ))
        })?;

        let backend = if use_metal {
            let backbone =
                MetalBidirQwen3::load(dir, Some(&st_path), MAX_SEQ_LEN).map_err(|e| {
                    VoiceError::Mlx(format!("edit_tagger native metal load failed: {e}"))
                })?;
            let mut heads = load_optional_tensors_f32(&st_path, EDIT_TAGGER_HEAD_TENSORS)
                .map_err(|e| VoiceError::Mlx(format!("edit_tagger head load failed: {e}")))?;
            let action_head = CpuMlpHead::from_map(&mut heads, "action_head")?;
            let mut punct_head = CpuMlpHead::from_map(&mut heads, "punct_head")?;
            if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
                for (b, &w) in punct_head
                    .l2
                    .bias
                    .iter_mut()
                    .zip(LEGACY_V25_PUNCT_PRIOR_WEIGHTS.iter())
                {
                    *b -= w.ln();
                }
            }
            let ent_q = CpuDenseLinear::from_map(&mut heads, "ent_q")?;
            let ent_k = CpuDenseLinear::from_map(&mut heads, "ent_k")?;
            let null_ent_key = heads.remove("null_ent_key").map(|(_, v)| v);
            let utt_head = CpuMlpHead::from_map(&mut heads, "utt_head")?;
            let repair_router = if heads.contains_key("repair_router.probes") {
                Some(CpuRepairRouterHead::from_map(
                    &mut heads,
                    cfg.hidden_size,
                    cfg.repair_router_num_heads,
                    cfg.repair_router_threshold,
                )?)
            } else {
                None
            };
            EditTaggerBackend::NativeMetal(Box::new(Mutex::new(MetalEditTaggerInner {
                backbone,
                action_head,
                punct_head,
                ent_q,
                ent_k,
                null_ent_key,
                utt_head,
                repair_router,
            })))
        } else {
            configure_metallib(dir);
            let mut raw = Array::load_safetensors(&st_path).map_err(|e| {
                VoiceError::Mlx(format!("edit_tagger load_safetensors failed: {e}"))
            })?;

            let layer_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
                bits: q.bits,
                group_size: q.group_size,
            });
            let embed_qcfg = cfg.quantization.as_ref().map(|q| QuantConfig {
                bits: q.embed_bits.unwrap_or(q.bits),
                group_size: q.embed_group_size.unwrap_or(q.group_size),
            });

            let embed = Embedding::load(&mut raw, "model.embed_tokens", embed_qcfg)?;
            let norm_w = take_tensor(&mut raw, "model.norm.weight")?;
            let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
            for i in 0..cfg.num_hidden_layers {
                let p = format!("model.layers.{i}");
                let in_norm = take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?;
                let q = Linear::load(&mut raw, &format!("{p}.self_attn.q_proj"), layer_qcfg)?;
                let k = Linear::load(&mut raw, &format!("{p}.self_attn.k_proj"), layer_qcfg)?;
                let v = Linear::load(&mut raw, &format!("{p}.self_attn.v_proj"), layer_qcfg)?;
                let qkv_proj = Linear::concat_outputs_lazy(&[&q, &k, &v])?;
                let q_norm = take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?;
                let k_norm = take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?;
                let o_proj = Linear::load(&mut raw, &format!("{p}.self_attn.o_proj"), layer_qcfg)?;
                let post_norm =
                    take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?;
                let gate = Linear::load(&mut raw, &format!("{p}.mlp.gate_proj"), layer_qcfg)?;
                let up = Linear::load(&mut raw, &format!("{p}.mlp.up_proj"), layer_qcfg)?;
                let gate_up_proj = Linear::concat_outputs_lazy(&[&gate, &up])?;
                let down_proj = Linear::load(&mut raw, &format!("{p}.mlp.down_proj"), layer_qcfg)?;
                layers.push(Qwen3Layer {
                    input_norm: in_norm,
                    qkv_proj,
                    q_bias: None,
                    q_norm: Some(q_norm),
                    k_bias: None,
                    k_norm: Some(k_norm),
                    v_bias: None,
                    o_proj,
                    post_attn_norm: post_norm,
                    gate_up_proj,
                    down_proj,
                    q_lora: Vec::new(),
                    v_lora: Vec::new(),
                    o_lora: Vec::new(),
                    down_lora: Vec::new(),
                });
            }

            let action_head = MlpHead::load(&mut raw, "action_head")?;
            let mut punct_head = MlpHead::load(&mut raw, "punct_head")?;
            if cfg.bayes_action_prior_weights.is_some() && cfg.bayes_punct_prior_weights.is_none() {
                let neg_log_w: Vec<f32> = LEGACY_V25_PUNCT_PRIOR_WEIGHTS
                    .iter()
                    .map(|w| -w.ln())
                    .collect();
                let adj = Array::from_slice(&neg_log_w, &[7]);
                punct_head.b2 = punct_head.b2.add(&adj).map_err(|e| {
                    VoiceError::Mlx(format!("punct_head Bayes prior shift failed: {e}"))
                })?;
            }
            let ent_q = DenseLinearF32::load(&mut raw, "ent_q")?;
            let ent_k = DenseLinearF32::load(&mut raw, "ent_k")?;
            let null_ent_key =
                if raw.contains_key("null_ent_key") {
                    let k = take_tensor(&mut raw, "null_ent_key")?
                        .as_dtype(MlxDtype::Float32)
                        .map_err(|e| VoiceError::Mlx(e.to_string()))?;
                    let dim = k.shape().last().copied().unwrap_or(256);
                    Some(k.reshape(&[1, dim]).map_err(|e| {
                        VoiceError::Mlx(format!("null_ent_key reshape failed: {e}"))
                    })?)
                } else {
                    None
                };
            let utt_head = MlpHead::load(&mut raw, "utt_head")?;
            let repair_router = if raw.contains_key("repair_router.probes") {
                Some(RepairRouterHead::load(
                    &mut raw,
                    cfg.hidden_size,
                    cfg.repair_router_num_heads,
                    cfg.repair_router_threshold,
                )?)
            } else {
                None
            };

            let mut to_eval: Vec<&Array> = Vec::with_capacity(layers.len() * 14 + 32);
            to_eval.push(&norm_w);
            for l in &layers {
                l.collect_eval_arrays(&mut to_eval);
                l.o_proj.collect_arrays(&mut to_eval);
                l.down_proj.collect_arrays(&mut to_eval);
            }
            action_head.collect_arrays(&mut to_eval);
            punct_head.collect_arrays(&mut to_eval);
            ent_q.collect_arrays(&mut to_eval);
            ent_k.collect_arrays(&mut to_eval);
            if let Some(ref k_null) = null_ent_key {
                to_eval.push(k_null);
            }
            utt_head.collect_arrays(&mut to_eval);
            if let Some(ref rr) = repair_router {
                rr.collect_arrays(&mut to_eval);
            }
            eval_batch(&to_eval)?;

            EditTaggerBackend::Mlx(Box::new(MlxEditTaggerInner {
                embed,
                layers,
                norm_w,
                action_head,
                punct_head,
                ent_q,
                ent_k,
                null_ent_key,
                utt_head,
                repair_router,
            }))
        };

        let tagger = Self {
            cfg,
            bpe,
            bos_id,
            backend,
        };
        // Warm up bidirectional Metal kernels on a tiny synthetic draft.
        let _ = tagger.edit_draft("今天天气不错。", &["天气".to_string()], false);
        Ok(tagger)
    }

    /// Returns `true` when running on the zero-MLX native Metal 3.1 backend.
    #[must_use]
    pub const fn is_native_metal(&self) -> bool {
        matches!(self.backend, EditTaggerBackend::NativeMetal(_))
    }

    /// Releases transient GPU scratchpad & KV working memory when idle.
    pub fn trim_memory(&self) {
        if let EditTaggerBackend::NativeMetal(ref inner) = self.backend
            && let Ok(mut guard) = inner.lock()
        {
            guard.backbone.trim_memory();
        }
    }

    /// Runs ONE unmasked bidirectional Metal forward pass to tag `draft` against `entities`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    pub fn edit_draft(
        &self,
        draft: &str,
        entities: &[String],
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        self.edit_draft_with_prev(draft, entities, None, has_prev)
    }

    /// Runs ONE unmasked bidirectional Metal forward pass to tag `draft` against `entities` and
    /// optional previous committed utterance context (`|P:<prev_tail>` for `v6+` checkpoints).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::too_many_lines
    )]
    pub fn edit_draft_with_prev(
        &self,
        draft: &str,
        entities: &[String],
        prev_text: Option<&str>,
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        let atoms = split_edit_atoms(draft);
        if atoms.is_empty() {
            return Ok(EditTagDecision::AbortNoop);
        }
        let capped_ents: &[String] = &entities[..entities.len().min(MAX_ENTITIES)];
        let (ids, atom_pos, ent_pos, draft_tok_len) =
            self.encode_input(&atoms, capped_ents, prev_text);

        let content_chars = draft
            .chars()
            .filter(|c| !c.is_whitespace() && !is_punct_char(*c))
            .count();

        let raw_out = match &self.backend {
            EditTaggerBackend::NativeMetal(inner_mutex) => {
                let mut inner = inner_mutex
                    .lock()
                    .map_err(|_| VoiceError::Mlx("edit_tagger metal mutex poisoned".into()))?;
                self.eval_heads_native_metal(
                    &mut inner,
                    &ids,
                    &atom_pos,
                    &ent_pos,
                    draft_tok_len,
                    content_chars,
                )?
            }
            EditTaggerBackend::Mlx(inner) => self.eval_heads_mlx(
                inner,
                &ids,
                &atom_pos,
                &ent_pos,
                draft_tok_len,
                content_chars,
            )?,
        };

        if raw_out.utt_cls == UTT_ABORT {
            if let Some(prob) = raw_out.repair_prob_opt {
                #[allow(clippy::cast_sign_loss)]
                let score_milli = (prob * 1000.0).round().clamp(0.0, 1000.0) as u16;
                return Ok(EditTagDecision::SemanticRepair {
                    fast_fallback: draft.trim().to_string(),
                    score_milli,
                });
            }
            return Ok(EditTagDecision::AbortNoop);
        }
        if raw_out.utt_cls == UTT_REWRITE && has_prev {
            return Ok(EditTagDecision::RewritePrev);
        }

        let act_logits = &raw_out.act_logits;
        let pncs = &raw_out.pncs;
        let mut acts = apply_coherent_del_margins(&atoms, &raw_out.raw_acts, act_logits);
        guard_non_filler_content_deletions(draft, &atoms, &mut acts);
        // Multi-modal prosody boundary invariant: Pass-1 ASR hears rising intonation & pauses,
        // whereas text-only `BidirEditTagger` does not. Deleting an acoustic sentence boundary
        // (`？`/`！`/`。`) into ZERO punctuation (when the preceding kept content atom has
        // `pncs[prev] == 0`) destroys prosodic structure (`是吗？就只有这两个。` ->
        // `是吗就只有这两个。`). Preserve `?`/`!` whenever the preceding clause survives, and
        // require `CONTENT_DEL_MIN_MARGIN` before deleting `。`/`.` to nothing.
        for i in 0..acts.len() {
            if acts[i] != ACT_DEL {
                continue;
            }
            let atom_str = atoms.get(i).map_or("", String::as_str);
            let mut ch_iter = atom_str.chars();
            let Some(ch) = ch_iter.next() else {
                continue;
            };
            if ch_iter.next().is_some() || crate::postprocess::punct_precedence(ch) < 3 {
                continue;
            }
            let prev_kept = (0..i).rev().find(|&j| acts[j] != ACT_DEL);
            let Some(prev_idx) = prev_kept else {
                continue;
            };
            let prev_re_puncts = pncs.get(prev_idx).copied().unwrap_or(0) > 0;
            if prev_re_puncts {
                continue;
            }
            let prev_is_content = atoms.get(prev_idx).is_some_and(|a| {
                !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char))
            });
            if !prev_is_content {
                continue;
            }
            if matches!(ch, '？' | '！' | '?' | '!') {
                acts[i] = ACT_KEEP;
            } else if let (Some(&k_lg), Some(&d_lg)) =
                (act_logits.get(i * 4), act_logits.get(i * 4 + 1))
                && d_lg - k_lg < CONTENT_DEL_MIN_MARGIN
            {
                acts[i] = ACT_KEEP;
            }
        }
        let reconstructed = apply_structural_post_invariants(
            draft,
            &atoms,
            &reconstruct_from_tags(&atoms, &acts, pncs, &raw_out.ptrs, capped_ents),
        );
        if let Some(prob) = raw_out.repair_prob_opt {
            #[allow(clippy::cast_sign_loss)]
            let score_milli = (prob * 1000.0).round().clamp(0.0, 1000.0) as u16;
            return Ok(EditTagDecision::SemanticRepair {
                fast_fallback: reconstructed,
                score_milli,
            });
        }
        Ok(EditTagDecision::Append(reconstructed))
    }

    fn eval_heads_native_metal(
        &self,
        inner: &mut MetalEditTaggerInner,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
        draft_tok_len: usize,
        content_chars: usize,
    ) -> Result<EditTaggerRawOutput, VoiceError> {
        let h_all = inner.backbone.forward_hidden_f32(ids).map_err(|e| {
            VoiceError::Mlx(format!("edit_tagger native metal forward failed: {e}"))
        })?;
        let d = self.cfg.hidden_size;

        let repair_prob_opt = if content_chars > 5
            && let Some(ref router) = inner.repair_router
        {
            let dl = draft_tok_len.max(1).min(ids.len());
            let logit = router.forward_logit(&h_all[..dl * d], dl);
            let prob = 1.0_f32 / (1.0_f32 + (-logit).exp());
            (prob >= router.threshold).then_some(prob)
        } else {
            None
        };

        let a_count = atom_pos.len();
        let mut h_atoms = Vec::with_capacity(a_count * d);
        for &p in atom_pos {
            h_atoms.extend_from_slice(&h_all[p * d..(p + 1) * d]);
        }
        let h_bos = &h_all[..d];

        let act_logits = inner.action_head.forward(&h_atoms, a_count);
        let pnc_logits = inner.punct_head.forward(&h_atoms, a_count);
        let utt_logits = inner.utt_head.forward(h_bos, 1);

        let utt_cls = argmax_row_f32(&utt_logits);
        let pncs: Vec<i32> = (0..a_count)
            .map(|i| argmax_row_f32(&pnc_logits[i * 7..(i + 1) * 7]))
            .collect();

        let (raw_acts, ptrs) = if ent_pos.is_empty() {
            let acts = (0..a_count)
                .map(|i| argmax_row_f32(&act_logits[i * 4..i * 4 + 2]))
                .collect();
            (acts, vec![-1; a_count])
        } else {
            let acts = (0..a_count)
                .map(|i| argmax_row_f32(&act_logits[i * 4..(i + 1) * 4]))
                .collect();
            let e_count = ent_pos.len();
            let mut h_ents = Vec::with_capacity(e_count * d);
            for &p in ent_pos {
                h_ents.extend_from_slice(&h_all[p * d..(p + 1) * d]);
            }
            let q_e = inner.ent_q.forward(&h_atoms, a_count);
            let k_e = inner.ent_k.forward(&h_ents, e_count);
            let k_dim = inner.ent_q.out_dim;
            let has_null_slot = inner.null_ent_key.is_some() || self.cfg.has_null_ent_slot;
            let mut k_all: Vec<f32> =
                Vec::with_capacity((e_count + usize::from(inner.null_ent_key.is_some())) * k_dim);
            if let Some(ref k_null) = inner.null_ent_key {
                k_all.extend_from_slice(k_null);
            }
            k_all.extend_from_slice(&k_e);
            let n_keys = k_all.len() / k_dim;
            let mut ptrs = Vec::with_capacity(a_count);
            for i in 0..a_count {
                let q_row = &q_e[i * k_dim..(i + 1) * k_dim];
                let mut best_k = 0usize;
                let mut best_s = f32::NEG_INFINITY;
                for k in 0..n_keys {
                    let k_row = &k_all[k * k_dim..(k + 1) * k_dim];
                    let mut dot = 0.0_f32;
                    for t in 0..k_dim {
                        dot = q_row[t].mul_add(k_row[t], dot);
                    }
                    if dot > best_s {
                        best_s = dot;
                        best_k = k;
                    }
                }
                let raw = i32::try_from(best_k).unwrap_or(0);
                ptrs.push(if has_null_slot {
                    if raw <= 0 { -1 } else { raw - 1 }
                } else {
                    raw
                });
            }
            (acts, ptrs)
        };

        Ok(EditTaggerRawOutput {
            utt_cls,
            act_logits,
            raw_acts,
            pncs,
            ptrs,
            repair_prob_opt,
        })
    }

    #[allow(clippy::too_many_lines)]
    fn eval_heads_mlx(
        &self,
        inner: &MlxEditTaggerInner,
        ids: &[u32],
        atom_pos: &[usize],
        ent_pos: &[usize],
        draft_tok_len: usize,
        content_chars: usize,
    ) -> Result<EditTaggerRawOutput, VoiceError> {
        let h_all = self.forward_hidden_mlx(inner, ids)?; // [1, S, D]

        let repair_logit_opt = if content_chars > 5
            && let Some(ref router) = inner.repair_router
        {
            let dl = mlx_dim("draft_tok_len", draft_tok_len.max(1))?;
            let h_draft = h_all
                .try_index((0, ..dl, ..))
                .and_then(|a| a.as_dtype(MlxDtype::Float32))
                .map_err(|e| VoiceError::Mlx(format!("repair_router slice failed: {e}")))?;
            Some(router.forward_logit(&h_draft)?)
        } else {
            None
        };

        let atom_idx_i32: Vec<i32> = atom_pos
            .iter()
            .map(|&p| mlx_dim("atom_pos", p))
            .collect::<Result<_, _>>()?;
        let atom_idx = Array::from_slice(&atom_idx_i32, &[mlx_dim("atoms", atom_idx_i32.len())?]);
        let h_atoms = take_axis(&h_all, &atom_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let bos_idx = Array::from_slice(&[0_i32], &[1]);
        let h_bos = take_axis(&h_all, &bos_idx, 1)
            .and_then(|a| a.squeeze_axes(&[0]))
            .and_then(|a| a.as_dtype(MlxDtype::Float32))
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let act_lg = inner.action_head.forward(&h_atoms)?;
        let pnc_lg = inner.punct_head.forward(&h_atoms)?;
        let utt_lg = inner.utt_head.forward(&h_bos)?;

        let pnc_pred = argmax_axis(&pnc_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("punct argmax failed: {e}")))?;
        let utt_pred = argmax_axis(&utt_lg, -1, false)
            .map_err(|e| VoiceError::Mlx(format!("utt argmax failed: {e}")))?;

        let (act_pred, ptr_pred) = if ent_pos.is_empty() {
            let keep_del = act_lg
                .try_index((.., ..2))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let ap = argmax_axis(&keep_del, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            (ap, None)
        } else {
            let ent_idx_i32: Vec<i32> = ent_pos
                .iter()
                .map(|&p| mlx_dim("ent_pos", p))
                .collect::<Result<_, _>>()?;
            let ent_idx = Array::from_slice(&ent_idx_i32, &[mlx_dim("ents", ent_idx_i32.len())?]);
            let h_ents = take_axis(&h_all, &ent_idx, 1)
                .and_then(|a| a.squeeze_axes(&[0]))
                .and_then(|a| a.as_dtype(MlxDtype::Float32))
                .map_err(|e| VoiceError::Mlx(e.to_string()))?;
            let q_e = inner.ent_q.forward(&h_atoms)?;
            let k_e = inner.ent_k.forward(&h_ents)?;
            let k_all = if let Some(ref k_null) = inner.null_ent_key {
                concatenate(&[k_null, &k_e], 0)
                    .map_err(|e| VoiceError::Mlx(format!("null_ent_key concat failed: {e}")))?
            } else {
                k_e
            };
            let k_all_t = transpose_2d(&k_all)?;
            let ptr_lg = q_e
                .matmul(&k_all_t)
                .map_err(|e| VoiceError::Mlx(format!("entity pointer matmul failed: {e}")))?;
            let ap = argmax_axis(&act_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("act argmax failed: {e}")))?;
            let pp = argmax_axis(&ptr_lg, -1, false)
                .map_err(|e| VoiceError::Mlx(format!("ptr argmax failed: {e}")))?;
            (ap, Some(pp))
        };

        let mut eval_list: Vec<&Array> = vec![&act_lg, &act_pred, &pnc_pred, &utt_pred];
        if let Some(ref pp) = ptr_pred {
            eval_list.push(pp);
        }
        if let Some(ref rl) = repair_logit_opt {
            eval_list.push(rl);
        }
        eval_batch(&eval_list)?;

        let repair_prob_opt =
            if let (Some(router), Some(rl)) = (&inner.repair_router, &repair_logit_opt) {
                let logit = rl.as_slice::<f32>()[0];
                let prob = 1.0_f32 / (1.0_f32 + (-logit).exp());
                (prob >= router.threshold).then_some(prob)
            } else {
                None
            };

        let utt_cls = utt_pred.as_slice::<u32>()[0].cast_signed();
        let act_logits = act_lg.as_slice::<f32>().to_vec();
        let pncs: Vec<i32> = pnc_pred
            .as_slice::<u32>()
            .iter()
            .map(|&v| v.cast_signed())
            .collect();
        let raw_acts: Vec<i32> = act_pred
            .as_slice::<u32>()
            .iter()
            .map(|&v| v.cast_signed())
            .collect();
        let has_null_slot = inner.null_ent_key.is_some() || self.cfg.has_null_ent_slot;
        let ptrs: Vec<i32> = match ptr_pred {
            Some(pp) => pp
                .as_slice::<u32>()
                .iter()
                .map(|&v| {
                    let raw = v.cast_signed();
                    if has_null_slot {
                        if raw <= 0 { -1 } else { raw - 1 }
                    } else {
                        raw
                    }
                })
                .collect(),
            None => vec![-1; raw_acts.len()],
        };

        Ok(EditTaggerRawOutput {
            utt_cls,
            act_logits,
            raw_acts,
            pncs,
            ptrs,
            repair_prob_opt,
        })
    }

    /// Evaluates the optional `SemanticRepairRouter` probability (`[0.0, 1.0]`) on `draft` alone.
    ///
    /// Returns `Ok(None)` when the loaded checkpoint does not carry `repair_router.*` tensors.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if Metal execution fails.
    pub fn predict_repair_prob(&self, draft: &str) -> Result<Option<f32>, VoiceError> {
        let atoms = split_edit_atoms(draft);
        match &self.backend {
            EditTaggerBackend::NativeMetal(inner_mutex) => {
                let mut inner = inner_mutex
                    .lock()
                    .map_err(|_| VoiceError::Mlx("edit_tagger metal mutex poisoned".into()))?;
                if inner.repair_router.is_none() {
                    return Ok(None);
                }
                if atoms.is_empty() {
                    return Ok(Some(0.0));
                }
                let (ids, _, _, draft_tok_len) = self.encode_input(&atoms, &[], None);
                let h_all = inner.backbone.forward_hidden_f32(&ids).map_err(|e| {
                    VoiceError::Mlx(format!("edit_tagger native metal forward failed: {e}"))
                })?;
                let d = self.cfg.hidden_size;
                let dl = draft_tok_len.max(1).min(ids.len());
                let logit = inner
                    .repair_router
                    .as_ref()
                    .map_or(0.0, |r| r.forward_logit(&h_all[..dl * d], dl));
                Ok(Some(1.0_f32 / (1.0_f32 + (-logit).exp())))
            }
            EditTaggerBackend::Mlx(inner) => {
                let Some(ref router) = inner.repair_router else {
                    return Ok(None);
                };
                if atoms.is_empty() {
                    return Ok(Some(0.0));
                }
                let (ids, _, _, draft_tok_len) = self.encode_input(&atoms, &[], None);
                let h_all = self.forward_hidden_mlx(inner, &ids)?;
                let dl = mlx_dim("draft_tok_len", draft_tok_len.max(1))?;
                let h_draft = h_all
                    .try_index((0, ..dl, ..))
                    .and_then(|a| a.as_dtype(MlxDtype::Float32))
                    .map_err(|e| VoiceError::Mlx(format!("repair_router slice failed: {e}")))?;
                let rl = router.forward_logit(&h_draft)?;
                eval([&rl]).map_err(|e| VoiceError::Mlx(e.to_string()))?;
                let logit = rl.as_slice::<f32>()[0];
                Ok(Some(1.0_f32 / (1.0_f32 + (-logit).exp())))
            }
        }
    }

    fn encode_input(
        &self,
        atoms: &[String],
        entities: &[String],
        prev_text: Option<&str>,
    ) -> (Vec<u32>, Vec<usize>, Vec<usize>, usize) {
        let mut ids: Vec<u32> = Vec::with_capacity(atoms.len() * 2 + entities.len() * 4 + 24);
        ids.push(self.bos_id);
        let mut atom_pos = Vec::with_capacity(atoms.len());
        for a in atoms {
            atom_pos.push(ids.len());
            let toks = self.bpe.encode_u32(a);
            if toks.is_empty() {
                ids.push(self.bos_id);
            } else {
                ids.extend(toks);
            }
        }
        let draft_tok_len = ids.len().min(MAX_SEQ_LEN);
        let mut ent_pos = Vec::with_capacity(entities.len());
        for (idx, ent) in entities.iter().take(MAX_ENTITIES).enumerate() {
            ent_pos.push(ids.len());
            ids.extend(self.bpe.encode_u32(&format!("|{}:", idx + 1)));
            ids.extend(self.bpe.encode_u32(ent));
        }
        if self.cfg.supports_prev_context
            && let Some(prev) = prev_text
        {
            let trimmed = prev.trim();
            if !trimmed.is_empty() {
                let tail: String = trimmed
                    .chars()
                    .rev()
                    .take(MAX_PREV_CHARS)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                ids.extend(self.bpe.encode_u32("|P:"));
                ids.extend(self.bpe.encode_u32(&tail));
            }
        }
        if ids.len() > MAX_SEQ_LEN {
            ids.truncate(MAX_SEQ_LEN);
        }
        let last_i = ids.len().saturating_sub(1);
        for p in &mut atom_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        for p in &mut ent_pos {
            if *p > last_i {
                *p = last_i;
            }
        }
        (ids, atom_pos, ent_pos, draft_tok_len)
    }

    fn forward_hidden_mlx(
        &self,
        inner: &MlxEditTaggerInner,
        token_ids: &[u32],
    ) -> Result<Array, VoiceError> {
        let seq_i32 = mlx_dim("seq_len", token_ids.len())?;
        let d_model = mlx_dim("hidden_size", self.cfg.hidden_size)?;
        let n_heads = mlx_dim("num_attention_heads", self.cfg.num_attention_heads)?;
        let n_kv = mlx_dim("num_key_value_heads", self.cfg.num_key_value_heads)?;
        let head_dim = mlx_dim("head_dim", self.cfg.head_dim)?;
        let inter_size = mlx_dim("intermediate_size", self.cfg.intermediate_size)?;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        let ids_arr = Array::from_slice(token_ids, &[seq_i32]);
        let mut h = inner
            .embed
            .lookup_ids(&ids_arr)?
            .reshape(&[1, seq_i32, d_model])
            .map_err(|e| VoiceError::Mlx(e.to_string()))?;

        let attn_cfg = Qwen3AttnConfig {
            n_heads,
            n_kv_heads: n_kv,
            head_dim,
            inter_size,
            eps,
            rope_theta: theta,
        };
        for layer in &inner.layers {
            h = layer.forward_bidirectional(&h, &attn_cfg)?;
        }

        rms_norm(&h, Some(&inner.norm_w), eps).map_err(|e| VoiceError::Mlx(e.to_string()))
    }
}

fn is_cjk(ch: char) -> bool {
    matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}')
}

fn is_punct_char(ch: char) -> bool {
    matches!(
        ch,
        '，' | '。' | '？' | '！' | '、' | '；' | '：' | ',' | '.' | '?' | '!' | ';' | ':'
    )
}

fn is_ascii_word_char(ch: char) -> bool {
    ch.is_ascii()
        && (ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '+' | '-' | '/' | '#' | '@'))
}

/// Deterministic atom splitter matching `tools/train_v29_bidir_edit_tagger.py::split_edit_atoms`
/// bit-for-bit.
#[must_use]
pub fn split_edit_atoms(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut atoms = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        let ch = chars[i];
        if ch.is_whitespace() {
            i += 1;
            continue;
        }
        if is_cjk(ch) || is_punct_char(ch) {
            atoms.push(ch.to_string());
            i += 1;
            continue;
        }
        if is_ascii_word_char(ch) {
            let mut j = i + 1;
            while j < chars.len() && is_ascii_word_char(chars[j]) {
                j += 1;
            }
            let mut word: String = chars[i..j].iter().collect();
            let mut trail = Vec::new();
            while word.len() > 1
                && word
                    .chars()
                    .last()
                    .is_some_and(|c| matches!(c, '.' | ',' | '?' | '!' | ';' | ':'))
            {
                if let Some(tp) = word.pop() {
                    trail.push(tp);
                }
            }
            atoms.push(word);
            for tp in trail.into_iter().rev() {
                atoms.push(tp.to_string());
            }
            i = j;
            continue;
        }
        atoms.push(ch.to_string());
        i += 1;
    }
    atoms
}

fn needs_ascii_space(prev: &str, nxt: &str) -> bool {
    let Some(p_end) = prev.chars().last() else {
        return false;
    };
    let Some(n_beg) = nxt.chars().next() else {
        return false;
    };
    p_end.is_ascii_alphanumeric() && n_beg.is_ascii_alphanumeric()
}

fn is_spoken_or_ascii_digit(c: char) -> bool {
    c.is_ascii_digit()
        || matches!(
            c,
            '零' | '〇'
                | '一'
                | '二'
                | '两'
                | '三'
                | '四'
                | '五'
                | '六'
                | '七'
                | '八'
                | '九'
                | '十'
                | '百'
                | '千'
        )
}

fn ascii_levenshtein(a: &[u8], b: &[u8]) -> usize {
    let m = b.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr = vec![0usize; m + 1];
    for (i, &ac) in a.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &bc) in b.iter().enumerate() {
            let cost = usize::from(ac != bc);
            curr[j + 1] = (prev[j + 1] + 1).min(curr[j] + 1).min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

fn phonetic_initial_group(b: u8) -> u8 {
    match b {
        b'c' | b'k' | b'q' => b'k',
        b's' | b'z' => b's',
        b'f' | b'v' => b'f',
        b'i' | b'y' => b'i',
        other => other,
    }
}

/// Universal acoustic & lexical grounding invariant for `SUB_B..SUB_I` entity replacement:
/// 1. **Digit preservation**: if `span_atoms` contains spoken or Arabic digits (`idea三八`, `I D
///    R三八零`, `a一百`), `entity` MUST contain an ASCII digit (`IDEA-380`, `A100`) — never
///    overwrite a numeric identifier with a digit-less word (`Please`, `In`).
/// 2. **Cross-script & ASCII grounding**: pure-CJK spans require phonetic match (`卡购` <->
///    `cargo`, `可拉得` <-> `clade`); ASCII spans replaced by pure-ASCII entities require exact
///    compacted equality (`post mortem` <-> `postmortem`, `ML Training`), phonetic RAG match
///    (`a一百` <-> `A100`, `Laria` <-> `Lyria`), or high lexical similarity (`>= 0.55` with
///    matching initial phonetic class) — structurally blocking `idea` -> `Please` and `I D R` ->
///    `In`.
fn is_sub_span_grounded(span_atoms: &[String], entity: &str) -> bool {
    let joined: String = span_atoms.iter().map(String::as_str).collect();
    if joined.is_empty() {
        return false;
    }
    let entity_has_cjk = entity.chars().any(is_cjk);
    // Invariant 1: never drop spoken or Arabic digits when replacing with a digit-less ASCII word.
    let span_has_digit = joined.chars().any(is_spoken_or_ascii_digit);
    let entity_has_digit = entity
        .chars()
        .any(|c| c.is_ascii_digit() || is_spoken_or_ascii_digit(c));
    if span_has_digit && !entity_has_digit && !entity_has_cjk {
        return false;
    }
    if entity_has_cjk {
        let span_has_cjk = joined.chars().any(is_cjk);
        let entity_has_ascii = entity.chars().any(|c| c.is_ascii_alphanumeric());
        // Invariant 3: a pure-CJK entity (`是要`) MUST NEVER overwrite a pure-ASCII span
        // (`rewrite`), and any CJK replacement requires phonetic or character grounding.
        if !span_has_cjk && !entity_has_ascii {
            return false;
        }
        if joined == entity {
            return true;
        }
        if !PhoneticMemoryIndex::from_terms([entity])
            .retrieve_for_draft(&joined, 1)
            .is_empty()
        {
            return true;
        }
        let shared_cjk = joined
            .chars()
            .filter(|&c| is_cjk(c) && entity.chars().any(|ec| ec == c))
            .count();
        if shared_cjk >= 1 && joined.chars().filter(|&c| is_cjk(c)).count() >= 2 {
            return true;
        }
        if entity_has_ascii {
            let span_alnum: String = joined
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            let ent_alnum: String = entity
                .chars()
                .filter(char::is_ascii_alphanumeric)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if !span_alnum.is_empty() && span_alnum == ent_alnum {
                return true;
            }
        }
        return false;
    }

    let span_has_ascii = span_atoms
        .iter()
        .any(|a| a.chars().any(|c| c.is_ascii_alphanumeric()));
    if span_has_ascii {
        let span_alnum: String = joined
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        let ent_alnum: String = entity
            .chars()
            .filter(char::is_ascii_alphanumeric)
            .map(|c| c.to_ascii_lowercase())
            .collect();
        if !span_alnum.is_empty() && span_alnum == ent_alnum {
            return true;
        }
        if !PhoneticMemoryIndex::from_terms([entity])
            .retrieve_for_draft(&joined, 1)
            .is_empty()
        {
            return true;
        }
        if !span_alnum.is_empty() && !ent_alnum.is_empty() {
            let a = span_alnum.as_bytes();
            let b = ent_alnum.as_bytes();
            let max_len = a.len().max(b.len());
            let is_two_char_swap = a.len() == 2 && b.len() == 2 && a[0] == b[1] && a[1] == b[0];
            if is_two_char_swap {
                return true;
            }
            if max_len >= 3 {
                let dist = ascii_levenshtein(a, b);
                // High overall lexical similarity (`>= 75%`, e.g. `lmtraining` <-> `mltraining`),
                // or moderate similarity (`>= 55%`) with matching initial phonetic group.
                if dist * 4 <= max_len
                    || (phonetic_initial_group(a[0]) == phonetic_initial_group(b[0])
                        && dist * 20 <= max_len * 9)
                {
                    return true;
                }
            }
        }
        return false;
    }

    !PhoneticMemoryIndex::from_terms([entity])
        .retrieve_for_draft(&joined, 1)
        .is_empty()
}

fn single_punct_char(s: &str) -> Option<char> {
    let mut it = s.chars();
    let ch = it.next()?;
    if it.next().is_none() && is_punct_char(ch) {
        Some(ch)
    } else {
        None
    }
}

/// Emits a punctuation token under the universal [`crate::postprocess::punct_precedence`] lattice:
/// - Drops leading punctuation (when filler deletion removed everything before it).
/// - Collapses ANY adjacent punctuation collision (`？` + `，` -> `？`, `，` + `。` -> `。`, `，` +
///   `，` -> `，`, `？` + `。` -> `？`), making consecutive punctuation impossible.
fn push_punct_with_precedence<'a>(out: &mut Vec<&'a str>, punct: &'a str) {
    let Some(new_ch) = single_punct_char(punct) else {
        out.push(punct);
        return;
    };
    if out.is_empty() {
        return;
    }
    if let Some(&prev) = out.last()
        && let Some(prev_ch) = single_punct_char(prev)
    {
        if crate::postprocess::punct_precedence(new_ch)
            > crate::postprocess::punct_precedence(prev_ch)
        {
            out.pop();
            out.push(punct);
        }
        return;
    }
    out.push(punct);
}

/// Deterministic reconstruction matching
/// `tools/train_v29_bidir_edit_tagger.py::reconstruct_from_tags` bit-for-bit, upgraded with the
/// universal punctuation precedence lattice so filler deletion can never create adjacent marks.
/// Returns `true` when `atoms[i]` is the opening comma of a comma-wrapped hesitation filler
/// (`，呃，` / `，嗯，`) whose flanking commas and filler atoms were all marked `ACT_DEL`, AND both
/// flanking clauses are long independent clauses (`>= 8` non-punct atoms on the left AND `>= 8`
/// non-punct atoms on the right). For short clauses (`那数字，呃，已经很好了。` ->
/// `那数字已经很好了。`, `...句子里的逗号，嗯，不应该存在。` -> `...句子里的逗号不应该存在。`),
/// dropping the filler drops BOTH flanking commas so no orphan comma remains (#818/#820).
fn is_deleted_comma_wrapped_filler(atoms: &[String], actions: &[i32], i: usize) -> bool {
    let n = atoms.len();
    if !matches!(atoms[i].as_str(), "，" | ",") || i + 2 >= n {
        return false;
    }
    let mut j = i + 1;
    while j < n
        && actions.get(j).copied().unwrap_or(ACT_KEEP) == ACT_DEL
        && is_spoken_hesitation_atom(&atoms[j])
    {
        j += 1;
    }
    if !(j > i + 1
        && j < n
        && matches!(atoms[j].as_str(), "，" | ",")
        && actions.get(j).copied().unwrap_or(ACT_KEEP) == ACT_DEL)
    {
        return false;
    }
    let left_clause_atoms = (0..i)
        .rev()
        .take_while(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) == ACT_DEL
                || single_punct_char(&atoms[k]).is_none()
        })
        .filter(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) != ACT_DEL
                && single_punct_char(&atoms[k]).is_none()
        })
        .count();
    let right_clause_atoms = (j + 1..n)
        .take_while(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) == ACT_DEL
                || single_punct_char(&atoms[k]).is_none()
        })
        .filter(|&k| {
            actions.get(k).copied().unwrap_or(ACT_KEEP) != ACT_DEL
                && single_punct_char(&atoms[k]).is_none()
        })
        .count();
    left_clause_atoms >= 8 && right_clause_atoms >= 8
}

/// Deterministic reconstruction matching
/// `tools/train_v29_bidir_edit_tagger.py::reconstruct_from_tags` bit-for-bit, upgraded with the
/// universal punctuation precedence lattice so filler deletion can never create adjacent marks.
#[must_use]
pub fn reconstruct_from_tags(
    atoms: &[String],
    actions: &[i32],
    puncts: &[i32],
    ent_ptrs: &[i32],
    entities: &[String],
) -> String {
    let mut out: Vec<&str> = Vec::with_capacity(atoms.len() * 2);
    let mut in_active_sub = false;
    let n = atoms.len();
    for i in 0..n {
        let act = actions.get(i).copied().unwrap_or(ACT_KEEP);
        let p_id = puncts.get(i).copied().unwrap_or(0);
        if act == ACT_DEL {
            if !out.is_empty()
                && out.last().and_then(|s| single_punct_char(s)).is_none()
                && is_deleted_comma_wrapped_filler(atoms, actions, i)
            {
                push_punct_with_precedence(&mut out, "，");
            }
            in_active_sub = false;
            continue;
        }
        if act == ACT_SUB_B {
            let mut span_end = i + 1;
            while span_end < n && actions.get(span_end).copied().unwrap_or(ACT_KEEP) == ACT_SUB_I {
                span_end += 1;
            }
            let is_single_atom_sub = span_end == i + 1;
            // General self-identity invariant: if a single-atom span ALREADY matches an entity in
            // `entities` verbatim (case-insensitively), keep that exact entity rather than letting
            // a noisy pointer overwrite it with a distractor (e.g. `ML` -> `Colab`).
            let exact_self = if is_single_atom_sub {
                entities
                    .iter()
                    .find(|e| e.eq_ignore_ascii_case(&atoms[i]))
                    .map(String::as_str)
            } else {
                None
            };
            let ptr = ent_ptrs.get(i).copied().unwrap_or(-1);
            let matched = exact_self.or_else(|| {
                if ptr >= 0 {
                    usize::try_from(ptr)
                        .ok()
                        .and_then(|idx| entities.get(idx))
                        .map(String::as_str)
                        .filter(|ent| is_sub_span_grounded(&atoms[i..span_end], ent))
                } else {
                    None
                }
            });
            in_active_sub = matched.is_some();
            let piece = matched.unwrap_or(atoms[i].as_str());
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        } else if act == ACT_SUB_I {
            if !in_active_sub {
                let piece = atoms[i].as_str();
                if let Some(&prev) = out.last()
                    && needs_ascii_space(prev, piece)
                {
                    out.push(" ");
                }
                out.push(piece);
            }
        } else {
            in_active_sub = false;
            let piece = atoms[i].as_str();
            if single_punct_char(piece).is_some() {
                push_punct_with_precedence(&mut out, piece);
                continue;
            }
            if let Some(&prev) = out.last()
                && needs_ascii_space(prev, piece)
            {
                out.push(" ");
            }
            out.push(piece);
        }

        let is_span_end = act == ACT_KEEP
            || (matches!(act, ACT_SUB_B | ACT_SUB_I)
                && (i + 1 >= n || actions.get(i + 1).copied().unwrap_or(ACT_KEEP) != ACT_SUB_I));
        if is_span_end && (1..7).contains(&p_id) {
            let mut nxt_is_kept_p = false;
            for (j, nxt_atom) in atoms.iter().enumerate().skip(i + 1) {
                if actions.get(j).copied().unwrap_or(ACT_KEEP) != ACT_DEL {
                    nxt_is_kept_p = single_punct_char(nxt_atom).is_some();
                    break;
                }
            }
            if !nxt_is_kept_p
                && let Ok(idx) = usize::try_from(p_id)
                && let Some(&p_str) = PUNCT_CHARS.get(idx)
            {
                push_punct_with_precedence(&mut out, p_str);
            }
        }
    }
    out.concat()
}

fn is_sentence_boundary(c: char) -> bool {
    matches!(c, '。' | '？' | '！' | '.' | '?' | '!')
}

fn is_clause_pause(c: char) -> bool {
    matches!(c, '，' | ',' | '、' | '；' | ';')
}

/// Retracts structurally framed spoken parallel self-repairs that text-only 6-layer edit taggers
/// miss when the repair cue is a high-frequency negation word (`不是，` / `不对，` / `说错了，`),
/// such as:
/// - `"在不同的输入法下面不是，不同的字体下面"` -> `"在不同的字体下面"` (shared prefix `"不同的"`
///   + shared suffix `"下面"`)
/// - `"在Mac上面不是，在iPhone上面"` -> `"在iPhone上面"` (shared prefix `"在"` + shared suffix
///   `"上面"`)
/// - `"输入法下面不是，字体下面"` -> `"字体下面"` (shared suffix `"下面"`, short 1..=4 char slot)
/// - `"Python的不是Python，是Rust的"` / `"crime的不是crime，是Chime的"` -> `"Rust的"` / `"Chime的"`
///   (explicit `X [的]? [，]? 不是 X [，]? 是 Y` self-correction frame)
///
/// Strictly requires a clause pause immediately after the repair marker (or explicit `X 不是 X 是`)
/// AND a non-trivial shared structural frame so ordinary negations (`"我不是这么说的"`,
/// `"同时又不是，就是很多..."`, `"他不是，我才是"`, `"这不是，这是另一个"`,
/// `"重点不是这个，重点是那个"`) are never touched.
#[allow(clippy::too_many_lines)]
fn retract_parallel_self_repairs(input: &str) -> String {
    const CUES: [&[char]; 6] = [
        &['说', '错', '了'],
        &['搞', '错', '了'],
        &['说', '错'],
        &['搞', '错'],
        &['不', '对'],
        &['不', '是'],
    ];
    let mut chars: Vec<char> = input.chars().collect();
    let mut changed = true;
    while changed {
        changed = false;
        let n = chars.len();
        // Pass 1: explicit `X [的]? [，]? 不是 X [，]? 是 Y` spoken self-correction
        // (`Python的不是Python，是Rust的`, `F1不是F1，是Fn`, `crime的不是crime，是Chime的`).
        let mut p = 0;
        while p + 4 < n {
            if chars[p] == '不' && chars[p + 1] == '是' {
                let mut left_end = p;
                while left_end > 0 && is_clause_pause(chars[left_end - 1]) {
                    left_end -= 1;
                }
                let left_core_end = if left_end > 0 && chars[left_end - 1] == '的' {
                    left_end - 1
                } else {
                    left_end
                };
                let after_bushi = p + 2;
                let max_x = left_core_end.min(10).min(n.saturating_sub(after_bushi + 1));
                let mut matched_span: Option<(usize, usize)> = None;
                for x_len in (1..=max_x).rev() {
                    let x_start = left_core_end - x_len;
                    let x_left = &chars[x_start..left_core_end];
                    if x_left
                        .iter()
                        .any(|&c| is_clause_pause(c) || is_sentence_boundary(c))
                    {
                        continue;
                    }
                    // For single-char X, require ASCII or digit (avoid false hit on `这`/`那`).
                    if x_len == 1 && !x_left[0].is_ascii_alphanumeric() {
                        continue;
                    }
                    let x_right_end = after_bushi + x_len;
                    if x_right_end < n
                        && chars[after_bushi..x_right_end]
                            .iter()
                            .zip(x_left.iter())
                            .all(|(a, b)| a.eq_ignore_ascii_case(b))
                    {
                        let mut shi_pos = x_right_end;
                        while shi_pos < n && is_clause_pause(chars[shi_pos]) {
                            shi_pos += 1;
                        }
                        if shi_pos + 1 < n && chars[shi_pos] == '是' {
                            matched_span = Some((x_start, shi_pos + 1));
                            break;
                        }
                    }
                }
                if let Some((start, end)) = matched_span {
                    chars.drain(start..end);
                    changed = true;
                    break;
                }
            }
            p += 1;
        }
        if changed {
            continue;
        }

        let mut pos = 0;
        while pos < n {
            let matched_after = CUES.iter().find_map(|&cue| {
                let cue_end = pos + cue.len();
                if cue_end < n && chars[pos..cue_end] == *cue && is_clause_pause(chars[cue_end]) {
                    Some(cue_end + 1)
                } else {
                    None
                }
            });
            let Some(after_start) = matched_after else {
                pos += 1;
                continue;
            };
            // Skip any trailing pause right before the cue (and optional vocal cue prefix like
            // `哦`/`哎` immediately before `不是`/`不对`).
            let mut left_end = pos;
            while left_end > 0 && is_clause_pause(chars[left_end - 1]) {
                left_end -= 1;
            }
            if left_end > 0 && matches!(chars[left_end - 1], '哦' | '哎' | '啊' | '嗯' | '呃')
            {
                let before_interj = left_end - 1;
                if before_interj == 0 || is_clause_pause(chars[before_interj - 1]) {
                    left_end = before_interj;
                    while left_end > 0 && is_clause_pause(chars[left_end - 1]) {
                        left_end -= 1;
                    }
                }
            }
            let after_slice = &chars[after_start..];
            if left_end == 0 || after_slice.is_empty() {
                pos = after_start;
                continue;
            }
            // Limit search strictly to the current sentence (never cross `。`/`？`/`！`) and a
            // bounded retraction window (`<= 18` chars).
            let sent_start = (0..left_end)
                .rev()
                .find(|&k| is_sentence_boundary(chars[k]))
                .map_or(0, |k| k + 1);
            let win_start = sent_start.max(left_end.saturating_sub(18));

            let after_sent_end = after_slice
                .iter()
                .position(|&c| is_sentence_boundary(c))
                .unwrap_or(after_slice.len());
            let after_sent = &after_slice[..after_sent_end];

            // Find the best retraction anchor `s in win_start..left_end` maximizing total shared
            // structural frame length `(prefix_len + suffix_len)`, breaking ties by closest `s`.
            let mut best: Option<(usize, usize)> = None; // (frame_score, start_idx)
            for s in win_start..left_end {
                let retracted = &chars[s..left_end];
                if retracted.is_empty() || is_clause_pause(retracted[0]) {
                    continue;
                }
                let prefix_len = retracted
                    .iter()
                    .zip(after_sent.iter())
                    .take_while(|(a, b)| a == b)
                    .count();

                // Measure longest shared suffix `suf_len >= 1` between the end of `retracted` and
                // a matching anchor inside `after_sent[prefix_len..]` after a non-empty replaced
                // slot (`1..=8` chars).
                let rem_left = &retracted[prefix_len..];
                let mut best_suffix_len = 0usize;
                if !rem_left.is_empty() {
                    let max_suf = rem_left.len().saturating_sub(1).min(6);
                    for suf_len in (1..=max_suf).rev() {
                        let suf = &rem_left[rem_left.len() - suf_len..];
                        if suf.iter().any(|&c| is_clause_pause(c)) {
                            continue;
                        }
                        let left_slot_len = rem_left.len() - suf_len;
                        if !(1..=8).contains(&left_slot_len) {
                            continue;
                        }
                        let search_lo = prefix_len + 1;
                        let search_hi =
                            (prefix_len + 8).min(after_sent.len().saturating_sub(suf_len));
                        let found_after = search_lo <= search_hi
                            && (search_lo..=search_hi).any(|k| {
                                let after_slot = &after_sent[prefix_len..k];
                                !after_slot.iter().any(|&c| is_clause_pause(c))
                                    && after_slot != &rem_left[..left_slot_len]
                                    && &after_sent[k..k + suf_len] == suf
                            });
                        if found_after {
                            best_suffix_len = suf_len;
                            break;
                        }
                    }
                }

                let frame_score = prefix_len + best_suffix_len;
                let has_internal_comma = retracted.iter().any(|&c| is_clause_pause(c));
                let valid = if prefix_len >= 2 {
                    // Strong shared prefix (`不同的输入法下面` / `不同的字体下面`, `明天下午三点`
                    // / `明天下午四点半`).
                    !has_internal_comma
                        && (rem_left.is_empty()
                            || after_sent.len() > prefix_len
                                && &after_sent
                                    [prefix_len..after_sent.len().min(prefix_len + rem_left.len())]
                                    != rem_left)
                } else if prefix_len == 1 && best_suffix_len >= 1 && frame_score >= 2 {
                    // Shared prefix + suffix frame (`在Mac上面` / `在iPhone上面`, `把宽度改大` /
                    // `把高度改大`).
                    !has_internal_comma
                } else if prefix_len == 0 && best_suffix_len >= 2 {
                    // Pure shared suffix frame (`输入法下面不是，字体下面`): require starting on a
                    // clause boundary (never chop a word like `输入|法下面` in half!), a short
                    // `1..=4` char slot on the left, and no internal pause.
                    let at_clause_start = s == sent_start || is_clause_pause(chars[s - 1]);
                    let left_slot_len = retracted.len().saturating_sub(best_suffix_len);
                    at_clause_start && !has_internal_comma && (1..=4).contains(&left_slot_len)
                } else {
                    false
                };

                if valid {
                    let better = match best {
                        None => true,
                        Some((best_score, best_s)) => {
                            frame_score > best_score || (frame_score == best_score && s > best_s)
                        }
                    };
                    if better {
                        best = Some((frame_score, s));
                    }
                }
            }

            if let Some((_, retract_start)) = best {
                chars.drain(retract_start..after_start);
                changed = true;
                break;
            }
            pos = after_start;
        }
    }
    chars.into_iter().collect()
}

/// Removes accidental ASCII whitespace strictly flanked by two CJK Han characters (e.g.
/// `"但是 你 不 去 follow up 的 话"` -> `"但是你不去 follow up 的话"`), while preserving all
/// spaces around ASCII words and punctuation.
#[must_use]
pub(crate) fn strip_cjk_inter_char_spaces(input: &str) -> String {
    let chars: Vec<char> = input.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(input.len());
    for i in 0..n {
        if chars[i] == ' ' && i > 0 && i + 1 < n && is_cjk(chars[i - 1]) && is_cjk(chars[i + 1]) {
            continue;
        }
        out.push(chars[i]);
    }
    out
}

/// Ensures script-consistent punctuation and standard English spacing:
/// 1. In pure-Latin/English utterances (`0` CJK chars), maps all full-width CJK punctuation
///    (`，。？！；：、“”‘’（）`) to ASCII so Chinese commas never leak into English prose
///    (`clickhouse，for the work，they do so` -> `clickhouse, for the work, they do so`).
/// 2. In mixed Chinese-English utterances, converts full-width `，`/`；`/`、` strictly inside
///    multi-word ASCII-only English runs (`>= 3` ASCII words around it with zero CJK) to ASCII `, `
///    while keeping Chinese punctuation around CJK text untouched.
/// 3. Inserts a single space after ASCII `,`/`?`/`!`/`;` before an ASCII letter and after `.`
///    following a multi-char word or closing quote/paren before a `TitleCase` sentence start
///    (`"yes".Although` -> `"yes". Although`), preserving decimals, versions, filenames, domains,
///    and acronyms (`v0.27`, `agents.md`, `core.imedict`, `U.S.`).
#[must_use]
pub(crate) fn normalize_script_punctuation_and_spacing(input: &str) -> String {
    if input.is_empty() {
        return String::new();
    }
    let has_cjk = input.chars().any(is_cjk);
    let mut chars: Vec<char> = input.chars().collect();

    if has_cjk {
        // Mixed CJK-English: normalize full-width `，`/`；`/`、` only when strictly flanked by
        // ASCII words inside an English-only sub-clause (`>= 3` ASCII words, 0 CJK).
        let n = chars.len();
        for i in 1..n.saturating_sub(1) {
            if !matches!(chars[i], '，' | '；' | '、') {
                continue;
            }
            let prev_ascii =
                chars[i - 1].is_ascii_alphanumeric() || matches!(chars[i - 1], '"' | '\'' | ')');
            let next_ascii = chars[i + 1].is_ascii_alphabetic()
                || (chars[i + 1] == ' ' && i + 2 < n && chars[i + 2].is_ascii_alphabetic());
            if !prev_ascii || !next_ascii {
                continue;
            }
            // Scan outward to nearest sentence boundary or CJK character.
            let mut l = i;
            while l > 0 && !is_cjk(chars[l - 1]) && !is_sentence_boundary(chars[l - 1]) {
                l -= 1;
            }
            let mut r = i + 1;
            while r < n && !is_cjk(chars[r]) && !is_sentence_boundary(chars[r]) {
                r += 1;
            }
            let span: String = chars[l..r].iter().collect();
            let ascii_words = span
                .split(|c: char| !c.is_ascii_alphabetic())
                .filter(|w| !w.is_empty())
                .count();
            if ascii_words >= 3 {
                chars[i] = if chars[i] == '；' { ';' } else { ',' };
            }
        }
    } else {
        for ch in &mut chars {
            *ch = match *ch {
                '，' | '、' => ',',
                '。' => '.',
                '？' => '?',
                '！' => '!',
                '；' => ';',
                '：' => ':',
                '“' | '”' => '"',
                '‘' | '’' => '\'',
                '（' => '(',
                '）' => ')',
                other => other,
            };
        }
    }

    // Standard English post-punctuation spacing.
    let mut out = String::with_capacity(input.len() + 16);
    let n = chars.len();
    for i in 0..n {
        let ch = chars[i];
        out.push(ch);
        if i + 1 >= n {
            continue;
        }
        let nxt = chars[i + 1];
        if matches!(ch, ',' | '?' | '!' | ';') && nxt.is_ascii_alphabetic() {
            out.push(' ');
        } else if ch == '.' && nxt.is_ascii_alphanumeric() {
            // 1. Dotted single-letter abbreviations (`p.m.`, `a.m.`, `e.g.`, `i.e.`, `U.S.`)
            //    followed by an English word (`3 p.m.tomorrow` -> `3 p.m. tomorrow`), without
            //    splitting longer dotted acronyms (`U.S.A.`), filenames (`agents.md`), versions
            //    (`v0.28`), or decimals (`3.14`).
            let is_dotted_abbrev = i >= 3
                && chars[i - 1].is_ascii_alphabetic()
                && chars[i - 2] == '.'
                && chars[i - 3].is_ascii_alphabetic()
                && (i == 3 || !chars[i - 4].is_ascii_alphanumeric())
                && !(i + 2 < n && chars[i + 2] == '.');
            if is_dotted_abbrev && nxt.is_ascii_alphabetic() {
                out.push(' ');
            } else if nxt.is_ascii_uppercase() {
                // 2. Insert space after `.` only when preceded by a multi-char ASCII word (`>= 2`
                //    alnum) or closing quote/paren (`"`, `'`, `)`) and followed by a TitleCase word
                //    (`Uppercase` + `lowercase`, e.g. `"yes".Although` -> `"yes". Although`), so
                //    acronyms (`U.S.`), versions (`v0.27`), and filenames (`agents.md`) stay
                //    intact.
                let next_is_title_word = i + 2 < n && chars[i + 2].is_ascii_lowercase();
                let prev_is_closing = i > 0 && matches!(chars[i - 1], '"' | '\'' | ')');
                let prev_word_len = (0..i)
                    .rev()
                    .take_while(|&k| chars[k].is_ascii_alphanumeric())
                    .count();
                if next_is_title_word && (prev_is_closing || prev_word_len >= 2) {
                    out.push(' ');
                }
            }
        }
    }
    out
}

/// Applies structural punctuation & tail-integrity invariants after tag reconstruction:
/// 1. Retracts structurally framed parallel self-repairs (`在不同的输入法下面不是，不同的字体下面`
///    -> `在不同的字体下面`).
/// 2. Preserves terminal sentence punctuation (`。`/`？`/`！`) when the Pass-1 acoustic draft
///    already ended with one and the tagger downgraded it to a dangling trailing comma
///    (`，`/`、`/`；`).
/// 3. Guards ultra-short utterances (`<= 4` content atoms with no internal punctuation in the
///    original draft) from stray mid-word comma injection.
/// 4. Enforces script-consistent punctuation and standard English spacing.
fn apply_structural_post_invariants(draft: &str, atoms: &[String], reconstructed: &str) -> String {
    let mut text = retract_parallel_self_repairs(reconstructed);
    let draft_trim = draft.trim();
    let draft_terminal = draft_trim
        .chars()
        .last()
        .filter(|&c| matches!(c, '。' | '？' | '！' | '.' | '?' | '!'));

    // Guard 1: preserve terminal sentence punctuation (`。`/`？`/`！`) when the Pass-1 acoustic
    // draft already ended with one — never downgrade it to a dangling comma or silently drop it.
    if let Some(term) = draft_terminal
        && !text.is_empty()
    {
        match text.chars().last() {
            Some('，' | ',' | '、' | '；' | ';') => {
                text.pop();
                text.push(term);
            }
            Some(c) if !matches!(c, '。' | '？' | '！' | '.' | '?' | '!') => {
                text.push(term);
            }
            _ => {}
        }
    }

    // Guard 2: short utterance (`<= 12` non-punct atoms) whose Pass-1 draft had no internal clause
    // commas (ignoring any leading filler like `呃，`) must NOT have internal commas injected
    // between adjacent words/characters (e.g. `"继续吧。"` -> `"继，续，吧。"`, or #813
    // `"呃，只能说有些场景还是不对。"` -> `"只能说有些场景还是不，对。"`).
    let content_atoms = atoms
        .iter()
        .filter(|a| !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char)))
        .count();
    let draft_body = draft_terminal.map_or(draft_trim, |t| {
        draft_trim.strip_suffix(t).unwrap_or(draft_trim)
    });
    let draft_body_no_lead_filler = strip_leading_hesitation_prefix(draft_body);
    let draft_has_internal_punct = draft_body_no_lead_filler.chars().any(is_punct_char);
    if content_atoms <= 12 && !draft_has_internal_punct {
        let mut cleaned = String::with_capacity(text.len());
        let chars: Vec<char> = text.chars().collect();
        for (idx, &ch) in chars.iter().enumerate() {
            let is_last = idx + 1 == chars.len();
            if !is_last && matches!(ch, '，' | ',' | '、' | '；' | ';') {
                continue;
            }
            cleaned.push(ch);
        }
        text = cleaned;
    }

    // Guard 3: prune filler-induced orphan commas (`那数字，呃，已经很好了。` ->
    // `那数字已经很好了。`, `...句子里的逗号，嗯，不应该存在。` -> `...句子里的逗号不应该存在。`),
    // 1-char trailing comma splits (`...还是不，对。` -> `...还是不对。`), and pause commas
    // immediately after short sentence-initial discourse connectors (`就是，尤其是...` ->
    // `就是尤其是...`).
    text = prune_short_filler_and_orphan_commas(draft_trim, &text);

    normalize_script_punctuation_and_spacing(&text)
}

fn strip_leading_hesitation_prefix(s: &str) -> &str {
    let mut cur = s.trim_start();
    for p in ["呃，", "嗯，", "啊，", "哦，", "额，", "呃,", "嗯,"] {
        if let Some(rest) = cur.strip_prefix(p) {
            cur = rest.trim_start();
        }
    }
    cur
}

fn prune_short_filler_and_orphan_commas(draft: &str, text: &str) -> String {
    let mut cur = text.to_string();

    // 1. If `draft` had `X，呃，` / `X，嗯，` and `text` deleted the filler but kept `X，` while
    //    either flanking clause is short (`<= 6` chars), remove that filler-artifact comma!
    for filler in ["呃", "嗯", "额", "啊"] {
        let pat_fullwidth = format!("，{filler}，");
        let pat_ascii = format!(",{filler},");
        for pat in [&pat_fullwidth, &pat_ascii] {
            let mut search_from = 0usize;
            while let Some(rel) = draft[search_from..].find(pat.as_str()) {
                let pos = search_from + rel;
                let left_tail: String = draft[..pos]
                    .chars()
                    .rev()
                    .take_while(|&c| !is_punct_char(c))
                    .take(4)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect();
                let right_head: String = draft[pos + pat.len()..]
                    .chars()
                    .take_while(|&c| !is_punct_char(c))
                    .take(4)
                    .collect();
                let left_clause_len = draft[..pos]
                    .chars()
                    .rev()
                    .take_while(|&c| !is_punct_char(c))
                    .count();
                let right_clause_len = draft[pos + pat.len()..]
                    .chars()
                    .take_while(|&c| !is_punct_char(c))
                    .count();
                if !left_tail.is_empty()
                    && !right_head.is_empty()
                    && (left_clause_len <= 6 || right_clause_len <= 6)
                {
                    let needle = format!("{left_tail}，{right_head}");
                    let repl = format!("{left_tail}{right_head}");
                    if cur.contains(&needle) {
                        cur = cur.replacen(&needle, &repl, 1);
                    }
                }
                search_from = pos + pat.len();
            }
        }
    }

    // 2. Remove mid-word comma leaving a 1-char CJK tail before sentence end (`不，对。` ->
    //    `不对。`) and pause comma after sentence-initial `就是，` (`就是，尤其是...` ->
    //    `就是尤其是...`).
    let chars: Vec<char> = cur.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(cur.len());
    let mut i = 0usize;
    while i < n {
        if chars[i] == '，' {
            // 1-char CJK tail right before terminal punctuation (`不，对。`).
            if i >= 1
                && i + 2 < n
                && is_cjk(chars[i - 1])
                && is_cjk(chars[i + 1])
                && is_sentence_boundary(chars[i + 2])
            {
                i += 1;
                continue;
            }
            // Sentence-initial `就是，` / `但是，` before a short clause (`就是，尤其是...`,
            // `但是，很短的...`): strip the comma when `就是` is at sentence start!
            let at_sent_start_2 = i >= 2
                && (i == 2 || is_sentence_boundary(chars[i - 3]))
                && matches!(chars[i - 2], '就' | '但')
                && chars[i - 1] == '是';
            if at_sent_start_2 && i + 1 < n && is_cjk(chars[i + 1]) {
                i += 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_edit_atoms_preserves_identifiers_and_detaches_trailing_punct() {
        assert_eq!(
            split_edit_atoms("检查一下agents.md和v0.24，再看debug."),
            vec![
                "检",
                "查",
                "一",
                "下",
                "agents.md",
                "和",
                "v0.24",
                "，",
                "再",
                "看",
                "debug",
                "."
            ]
        );
    }

    #[test]
    fn reconstruct_from_tags_handles_entity_sub_filler_del_and_spacing() {
        let atoms = split_edit_atoms("a一百，呃，如果要用post mortem写到clade里面。");
        // [a, 一, 百, ，, 呃, ，, 如, 果, 要, 用, post, mortem, 写, 到, clade, 里, 面, 。]
        let mut acts = vec![ACT_KEEP; atoms.len()];
        let pncs = vec![0; atoms.len()];
        let mut ptrs = vec![0; atoms.len()];
        // a一百 -> A100 (slot 0)
        acts[0] = ACT_SUB_B;
        acts[1] = ACT_SUB_I;
        acts[2] = ACT_SUB_I;
        ptrs[0] = 0;
        // 呃， -> DEL
        acts[4] = ACT_DEL;
        acts[5] = ACT_DEL;
        // post mortem -> postmortem (slot 1)
        acts[10] = ACT_SUB_B;
        acts[11] = ACT_SUB_I;
        ptrs[10] = 1;

        let ents = vec!["A100".to_string(), "postmortem".to_string()];
        let out = reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, &ents);
        assert_eq!(out, "A100，如果要用postmortem写到clade里面。");
    }

    #[test]
    fn post_invariants_prevent_short_comma_spam_and_terminal_downgrade() {
        let draft1 = "继续吧。";
        let atoms1 = split_edit_atoms(draft1);
        assert_eq!(
            apply_structural_post_invariants(draft1, &atoms1, "继，续，吧。"),
            "继续吧。"
        );

        let draft2 = "比如这个。";
        let atoms2 = split_edit_atoms(draft2);
        assert_eq!(
            apply_structural_post_invariants(draft2, &atoms2, "比如这，个，"),
            "比如这个。"
        );
        // Flight-recorder #813/#818/#820: no mid-word commas (`不，对。`), no orphan commas left
        // after deleting short-clause fillers (`那数字，呃，已经很好了。` -> `那数字已经很好了。`,
        // `...句子里的逗号，嗯，不应该存在。` -> `...句子里的逗号不应该存在。`), and no
        // sentence-initial `就是，` / `但是，` pause commas.
        let draft813 = "呃，只能说有些场景还是不对。";
        assert_eq!(
            apply_structural_post_invariants(
                draft813,
                &split_edit_atoms(draft813),
                "只能说有些场景还是不，对。"
            ),
            "只能说有些场景还是不对。"
        );
        let draft818 = "那数字，呃，已经很好了。";
        assert_eq!(
            apply_structural_post_invariants(
                draft818,
                &split_edit_atoms(draft818),
                "那数字，已经很好了。"
            ),
            "那数字已经很好了。"
        );
        let draft820 =
            "就是，尤其是很短的那种句子里的逗号，嗯，不应该存在。但是，很短的中间加个语气助词。";
        assert_eq!(
            apply_structural_post_invariants(
                draft820,
                &split_edit_atoms(draft820),
                "就是，尤其是很短的那种句子里的逗号，不应该存在。但是，很短的中间加个语气助词。"
            ),
            "就是尤其是很短的那种句子里的逗号不应该存在。但是很短的中间加个语气助词。"
        );

        let draft3 = "我在输一些短字的时候，它会加太多的标点。";
        let atoms3 = split_edit_atoms(draft3);
        assert_eq!(
            apply_structural_post_invariants(
                draft3,
                &atoms3,
                "我在输一些短字的时候，它会加太多的标点，"
            ),
            "我在输一些短字的时候，它会加太多的标点。"
        );
        assert_eq!(
            apply_structural_post_invariants(
                draft3,
                &atoms3,
                "我在输一些短字的时候，它会加太多的标点"
            ),
            "我在输一些短字的时候，它会加太多的标点。"
        );

        let draft4 = "UI的话，我希望呃，就是content的部分应该铺满整个screen。";
        let atoms4 = split_edit_atoms(draft4);
        let mut acts4 = vec![ACT_KEEP; atoms4.len()];
        // Simulate bogus DEL across "UI的话，我" and "呃"
        for a in acts4.iter_mut().take(5) {
            *a = ACT_DEL;
        }
        acts4[7] = ACT_DEL; // 呃
        guard_non_filler_content_deletions(draft4, &atoms4, &mut acts4);
        assert_eq!(acts4[0], ACT_KEEP);
        assert_eq!(acts4[4], ACT_KEEP);
        assert_eq!(acts4[7], ACT_DEL);
    }

    #[test]
    fn punct_precedence_lattice_prevents_any_consecutive_or_leading_punct() {
        // Live regression: `怎么办？呃，我觉得` with `DEL(呃)` must collapse `？,` -> `？`
        let atoms1 = split_edit_atoms("未来怎么办？呃，我觉得应该存下来。");
        let mut acts1 = vec![ACT_KEEP; atoms1.len()];
        let del_idx = atoms1.iter().position(|a| a == "呃").unwrap_or(0);
        assert_eq!(atoms1[del_idx], "呃");
        acts1[del_idx] = ACT_DEL;
        let out1 = reconstruct_from_tags(
            &atoms1,
            &acts1,
            &vec![0; atoms1.len()],
            &vec![0; atoms1.len()],
            &[],
        );
        assert_eq!(out1, "未来怎么办？我觉得应该存下来。");

        // Stronger sentence terminator replaces weaker clause comma (`好的，呃。` -> `好的。`)
        let atoms2 = split_edit_atoms("好的，呃。");
        let mut acts2 = vec![ACT_KEEP; atoms2.len()];
        acts2[3] = ACT_DEL; // 呃
        let out2 = reconstruct_from_tags(
            &atoms2,
            &acts2,
            &vec![0; atoms2.len()],
            &vec![0; atoms2.len()],
            &[],
        );
        assert_eq!(out2, "好的。");

        // Leading punctuation left behind after deleting initial filler (`呃，注意看。` ->
        // `注意看。`)
        let atoms3 = split_edit_atoms("呃，注意看。");
        let mut acts3 = vec![ACT_KEEP; atoms3.len()];
        acts3[0] = ACT_DEL; // 呃
        let out3 = reconstruct_from_tags(
            &atoms3,
            &acts3,
            &vec![0; atoms3.len()],
            &vec![0; atoms3.len()],
            &[],
        );
        assert_eq!(out3, "注意看。");
    }

    #[test]
    fn parallel_self_repairs_retract_only_framed_corrections_and_preserve_negations() {
        // Positive 1 (live regression #568): shared prefix `不同的` + shared suffix `下面`
        assert_eq!(
            retract_parallel_self_repairs(
                "一个长文那在不同的输入法下面不是，不同的字体下面怎么样让它能显示的干净漂亮？"
            ),
            "一个长文那在不同的字体下面怎么样让它能显示的干净漂亮？"
        );
        // Positive 2: 1-char shared prefix `在` + 2-char shared suffix `上面`
        assert_eq!(
            retract_parallel_self_repairs("在Mac上面不是，在iPhone上面跑得更快。"),
            "在iPhone上面跑得更快。"
        );
        // Positive 3: 1-char shared prefix `把` + 2-char shared suffix `改大`
        assert_eq!(
            retract_parallel_self_repairs("把宽度改大不对，把高度改大一点。"),
            "把高度改大一点。"
        );
        // Positive 4: pure shared suffix `下面` with short 1..=4 char slot
        assert_eq!(
            retract_parallel_self_repairs("输入法下面不是，字体下面怎么显示？"),
            "字体下面怎么显示？"
        );
        // Positive 5: strong shared prefix `明天下午`
        assert_eq!(
            retract_parallel_self_repairs("明天下午三点不是，明天下午四点半开会。"),
            "明天下午四点半开会。"
        );
        // Positive 6 (#581): explicit `X [的] 不是 X [，] 是 Y` spoken self-correction
        assert_eq!(
            retract_parallel_self_repairs(
                "另一个process诊断说crime的不是crime，是Chime的内存占用很大。"
            ),
            "另一个process诊断说Chime的内存占用很大。"
        );
        assert_eq!(
            retract_parallel_self_repairs("用Python不是Python，是Rust来写。"),
            "用Rust来写。"
        );

        // Negatives: normal Chinese negations MUST remain 100% untouched.
        for neg in [
            "你再看一下debug，我不是这么说的。",
            "同时又不是，就是很多if else。",
            "他不是，我才是。",
            "重点不是这个，重点是那个。",
            "这不是，这是另一个。",
        ] {
            assert_eq!(
                retract_parallel_self_repairs(neg),
                neg,
                "negation altered: {neg}"
            );
        }
    }

    #[test]
    fn coherent_del_margins_keep_discourse_pairs_atomic_and_preserve_repeat_tail() {
        // Atomic 2-char discourse filler `就是`: `就(+3.91)` + `是(+2.11)` -> both DEL, never `是`
        let atoms1 = split_edit_atoms("不是就是很多");
        let raw1 = vec![ACT_KEEP, ACT_KEEP, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP];
        let logits1 = vec![
            5.0, 0.0, 0.0, 0.0, // 不
            5.0, 0.0, 0.0, 0.0, // 是
            3.5, 7.41, 0.0, 0.0, // 就 (+3.91)
            4.92, 7.03, 0.0, 0.0, // 是 (+2.11)
            5.0, 0.0, 0.0, 0.0, // 很
            5.0, 0.0, 0.0, 0.0, // 多
        ];
        let acts1 = apply_coherent_del_margins(&atoms1, &raw1, &logits1);
        assert_eq!(
            acts1,
            vec![ACT_KEEP, ACT_KEEP, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP]
        );

        // Repeated 2-char unit `一个一个长文`: first `一个` DEL, second `一(+2.86) 个(+1.28)` must
        // restore `一` to KEEP so `一个长文` stays intact (never orphaned `个长文`).
        let atoms2 = split_edit_atoms("一个一个长文");
        let raw2 = vec![ACT_DEL, ACT_DEL, ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP];
        let logits2 = vec![
            3.49, 7.33, 0.0, 0.0, // 一 (+3.84)
            3.93, 7.10, 0.0, 0.0, // 个 (+3.17)
            4.12, 6.98, 0.0, 0.0, // 一 (+2.86)
            5.61, 6.89, 0.0, 0.0, // 个 (+1.28)
            5.0, 0.0, 0.0, 0.0, // 长
            5.0, 0.0, 0.0, 0.0, // 文
        ];
        let acts2 = apply_coherent_del_margins(&atoms2, &raw2, &logits2);
        assert_eq!(
            acts2,
            vec![ACT_DEL, ACT_DEL, ACT_KEEP, ACT_KEEP, ACT_KEEP, ACT_KEEP]
        );
    }

    #[test]
    #[ignore = "requires local installed edit_tagger weights"]
    fn edit_tagger_id568_live_weights_regression() {
        let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR").unwrap_or_else(|_| {
            format!(
                "{}/Library/Application Support/Chime/voice-models/edit_tagger",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let Ok(tagger) = BidirEditTagger::load_from_dir(Path::new(&dir)) else {
            return;
        };
        let draft = "就是一个一个长文，那在不同的输入法下面呃，不是呃，\
                     不同的字体下面怎么样让它能显示的干净漂亮？";
        let out = tagger.edit_draft(draft, &[], false);
        assert!(
            matches!(
                out,
                Ok(EditTagDecision::Append(ref s))
                    if s.contains("一个长文")
                        && !s.contains("输入法下面")
                        && s.contains("在不同的字体下面")
            ),
            "unexpected #568 output: {out:?}"
        );
        let neg = "同时又不是，呃，就是很多if else。";
        let out_neg = tagger.edit_draft(neg, &[], false);
        assert!(
            matches!(
                out_neg,
                Ok(EditTagDecision::Append(ref s))
                    if s.contains("同时又不是") && !s.contains("不是是") && s.contains("很多if else")
            ),
            "unexpected negation output: {out_neg:?}"
        );
        // Live regression #572 / #574: unrelated `In` / `Please` in `rag_terms` MUST NEVER
        // overwrite `idea三八零` or `I D R三八零`.
        let id574 = "说的是把idea三八零直接fix掉吧，结果输出来的东西是错的。";
        let out574 = tagger.edit_draft(id574, &["Please".to_string()], false);
        assert!(
            matches!(
                out574,
                Ok(EditTagDecision::Append(ref s))
                    if !s.contains("Please") && s.contains("idea")
            ),
            "unexpected #574 output: {out574:?}"
        );
        let id572 = "把I D R三八零直接fix掉吧。";
        let out572 = tagger.edit_draft(id572, &["In".to_string(), "Please".to_string()], false);
        assert!(
            matches!(
                out572,
                Ok(EditTagDecision::Append(ref s)) if !s.contains("把In") && !s.contains("Please")
            ),
            "unexpected #572 output: {out572:?}"
        );
    }

    #[test]
    fn sub_span_grounding_blocks_digit_drop_and_unrelated_ascii_substitutions() {
        // #574: `idea三八` MUST NOT be replaced by digit-less unrelated `Please`
        let s574: Vec<String> = ["idea", "三", "八"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(!is_sub_span_grounded(&s574, "Please"));
        // #572: `I D R三八零` MUST NOT be replaced by `In`
        let s572: Vec<String> = ["I", "D", "R", "三", "八", "零"]
            .iter()
            .map(|s| (*s).to_string())
            .collect();
        assert!(!is_sub_span_grounded(&s572, "In"));
        // Unrelated single-word ASCII swap (`ML` -> `Colab`) blocked
        assert!(!is_sub_span_grounded(&["ML".to_string()], "Colab"));
        // Valid grounding preserved: `post mortem` -> `postmortem`, `a一百` -> `A100`, `ML
        // Training`
        assert!(is_sub_span_grounded(
            &["post".to_string(), "mortem".to_string()],
            "postmortem"
        ));
        assert!(is_sub_span_grounded(
            &["a".to_string(), "一".to_string(), "百".to_string()],
            "A100"
        ));
        assert!(is_sub_span_grounded(
            &["ML".to_string(), "Training".to_string()],
            "ML Training"
        ));
        // #645: pure-CJK entity (`是要`) MUST NEVER overwrite pure-ASCII (`rewrite`) or an
        // unrelated CJK span (`没有`), while phonetically grounded CJK repairs (`受精体` ->
        // `瘦金体`, `低信原理` -> `第一性原理`) stay allowed.
        assert!(!is_sub_span_grounded(&["rewrite".to_string()], "是要"));
        assert!(!is_sub_span_grounded(
            &["rewrite".to_string(), "呃".to_string()],
            "是要"
        ));
        assert!(!is_sub_span_grounded(
            &["没".to_string(), "有".to_string()],
            "是要"
        ));
        assert!(is_sub_span_grounded(
            &["受".to_string(), "精".to_string(), "体".to_string()],
            "瘦金体"
        ));
        assert!(is_sub_span_grounded(
            &[
                "低".to_string(),
                "信".to_string(),
                "原".to_string(),
                "理".to_string()
            ],
            "第一性原理"
        ));
    }

    #[test]
    fn script_punctuation_and_english_spacing_normalizes_english_without_hurting_cjk() {
        // Pure English utterance with leaked Chinese commas & missing space after `.`
        assert_eq!(
            normalize_script_punctuation_and_spacing(
                r#"My thoughts of the candidate is a "yes".Although I have a little bit concern on the decisions that you use clickhouse，for the work，they do so"#
            ),
            r#"My thoughts of the candidate is a "yes". Although I have a little bit concern on the decisions that you use clickhouse, for the work, they do so"#
        );
        // #644: dotted time/Latin abbreviations (`p.m.`, `a.m.`, `e.g.`) preserve space before
        // words
        assert_eq!(
            normalize_script_punctuation_and_spacing(
                "let's do a meeting at 3 p.m.tomorrow afternoon, no, at 4 p.m."
            ),
            "let's do a meeting at 3 p.m. tomorrow afternoon, no, at 4 p.m."
        );
        assert_eq!(
            normalize_script_punctuation_and_spacing("Meet at 9 a.m.in U.S.A.office, e.g.Room 2."),
            "Meet at 9 a.m. in U.S.A. office, e.g. Room 2."
        );
        // Preserves filenames, versions, acronyms, and normal mixed Chinese punctuation
        assert_eq!(
            normalize_script_punctuation_and_spacing("检查agents.md和v0.27，再看U.S.数据。"),
            "检查agents.md和v0.27，再看U.S.数据。"
        );
        assert_eq!(
            normalize_script_punctuation_and_spacing("你再看一下debug，我不是这么说的。"),
            "你再看一下debug，我不是这么说的。"
        );
        // Algebraic invariant: remove accidental CJK-to-CJK spaces while preserving ASCII spacing
        assert_eq!(
            strip_cjk_inter_char_spaces(
                "可能 agent 做的 越来 越离谱，但是 你 不 去 follow up 的 话，你 可能 最后 只 能 \
                 盲从。"
            ),
            "可能 agent 做的越来越离谱，但是你不去 follow up 的话，你可能最后只能盲从。"
        );
    }

    #[test]
    #[ignore = "requires local installed edit_tagger weights"]
    fn edit_tagger_native_metal_vs_mlx_parity() {
        let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR").unwrap_or_else(|_| {
            format!(
                "{}/Library/Application Support/Chime/voice-models/edit_tagger",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let path = Path::new(&dir);
        let cfg_bytes = fs::read(path.join("config.json")).expect("read edit_tagger config.json");
        let cfg_m: EditTaggerConfig = serde_json::from_slice(&cfg_bytes).expect("parse config");
        let cfg_x: EditTaggerConfig = serde_json::from_slice(&cfg_bytes).expect("parse config");

        let metal = BidirEditTagger::load_from_dir_inner(path, cfg_m, true)
            .expect("load native metal edit_tagger");
        let mlx =
            BidirEditTagger::load_from_dir_inner(path, cfg_x, false).expect("load mlx edit_tagger");
        assert!(metal.is_native_metal());
        assert!(!mlx.is_native_metal());

        let cases: &[(&str, &[&str], bool)] = &[
            ("今天天气不错。", &["天气"], false),
            (
                "就是一个一个长文，那在不同的输入法下面呃，不是呃，\
                 不同的字体下面怎么样让它能显示的干净漂亮？",
                &[],
                false,
            ),
            ("同时又不是，呃，就是很多if else。", &[], false),
            (
                "说的是把idea三八零直接fix掉吧，结果输出来的东西是错的。",
                &["Please", "IDEA-380"],
                false,
            ),
            ("把卡购编译一下，然后运行测验。", &["cargo"], false),
            ("呃，算了。", &[], false),
            ("把这个改成明天下午三点吧。", &[], true),
            (
                "我们用这个可拉得来管理所有的架构文档和设计评审。",
                &["Clade", "RFC-67"],
                false,
            ),
        ];

        let mut metal_total_us = 0u128;
        let mut mlx_total_us = 0u128;
        for (draft, ents, has_prev) in cases {
            let ents_vec: Vec<String> = ents.iter().map(|s| (*s).to_string()).collect();
            let t0 = std::time::Instant::now();
            let out_m = metal
                .edit_draft(draft, &ents_vec, *has_prev)
                .expect("metal edit_draft");
            metal_total_us += t0.elapsed().as_micros();

            let t1 = std::time::Instant::now();
            let out_x = mlx
                .edit_draft(draft, &ents_vec, *has_prev)
                .expect("mlx edit_draft");
            mlx_total_us += t1.elapsed().as_micros();

            assert_eq!(
                out_m, out_x,
                "BidirEditTagger parity mismatch on `{draft}` (ents={ents:?}):\n  \
                 metal={out_m:?}\n  mlx  ={out_x:?}"
            );
        }
        let n = cases.len() as f64;
        eprintln!(
            "BidirEditTagger parity PASS ({}/{} exact match) | Metal avg: {:.2} ms vs MLX avg: \
             {:.2} ms",
            cases.len(),
            cases.len(),
            (metal_total_us as f64) / n / 1000.0,
            (mlx_total_us as f64) / n / 1000.0,
        );
    }
}
