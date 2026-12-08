//! Non-autoregressive Bidirectional Edit-Tagging Pass 2 (`BidirEditTagger`, 6-layer Qwen3-0.6B
//! Full-BPE, 4-bit, `< 10 ms`).
//!
//! Replaces unconstrained free-form autoregressive Pass 2 rewriting for all `[APPEND]` utterances:
//! every draft atom is tagged in ONE unmasked bidirectional forward pass with bounded
//! operations (`KEEP`, `DEL`, `SUB_B`, `SUB_I`), a 7-class trailing-punctuation head, and an
//! open-vocabulary bilinear entity pointer over retrieved `rag_terms`.
//!
//! Because reconstruction can ONLY copy or delete original draft atoms, insert from 6 fixed
//! punctuation marks, or substitute an exact string from `rag_terms`, LLM question-answering
//! fabrication (`#445`), English script wipeout (`#424`), and premature EOS truncation (`#446`,
//! `#411`, `#52`) are structurally impossible.
//!
//! Layering: the network (`TaggerNet`, tensors) is a backend concern; everything in this file --
//! atomization, BPE input encoding, the `DEL`-margin guards, the prosody invariant, reconstruction
//! and the structural post-invariants -- is shared policy compiled once.

use std::{fs, marker::PhantomData, path::Path};

use chime_nn::ByteLevelBpe;
use serde::Deserialize;

use crate::{
    VoiceError,
    backend::{TaggerNet, VoiceBackend},
    phonetic_rag::PhoneticMemoryIndex,
};

const PUNCT_CHARS: [&str; 7] = ["", "，", "。", "？", "！", "、", "；"];
/// Default `train_v29_bidir_edit_tagger.py` `punct_head` training class weights that were NOT
/// baked into the `v0.25.0` safetensors bias (`bayes_action_prior_weights` was baked, while
/// `punct_head` kept its `5.14x` comma-over-NONE odds skew). Subtracting `ln(w)` restores exact
/// Bayes posteriors at zero extra download cost.
/// Legacy `v0.25.0` punctuation class prior weights (see `edit_tagger_mlx.rs`).
pub const LEGACY_V25_PUNCT_PRIOR_WEIGHTS: [f32; 7] = [0.35, 1.8, 2.0, 2.5, 2.5, 2.2, 2.2];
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

/// Decision produced by [`EditTagger::edit_draft`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EditTagDecision {
    /// Cleaned text produced exclusively via bounded copy/delete/punct/entity-sub edits.
    Append(String),
    /// Utterance-level abort/cancel (`"算了"` / pure hesitation fillers).
    AbortNoop,
    /// Explicit cross-sentence rewrite intent (only emitted when `has_prev == true`).
    RewritePrev,
}

#[derive(Debug, Clone, Deserialize)]
/// Quantization block of the edit tagger's `config.json`.
pub struct EditTaggerQuantConfig {
    /// Weight bits of the transformer layers.
    pub bits: i32,
    /// Quantization group size.
    pub group_size: i32,
    /// Optional embedding bits override.
    #[serde(default)]
    pub embed_bits: Option<i32>,
    /// Optional embedding group-size override.
    #[serde(default)]
    pub embed_group_size: Option<i32>,
}

#[derive(Debug, Clone, Deserialize)]
/// `config.json` of an edit-tagger pack (read by the backend's `TaggerNet::load`).
pub struct EditTaggerConfig {
    /// Hidden size.
    pub hidden_size: usize,
    /// `SwiGLU` intermediate size.
    pub intermediate_size: usize,
    /// Layer count.
    pub num_hidden_layers: usize,
    /// Query heads.
    pub num_attention_heads: usize,
    /// KV heads.
    pub num_key_value_heads: usize,
    /// Head dim.
    pub head_dim: usize,
    #[serde(default = "default_rms_eps")]
    /// `RMSNorm` epsilon.
    pub rms_norm_eps: f32,
    #[serde(default = "default_rope_theta")]
    /// `RoPE` base frequency.
    pub rope_theta: f32,
    #[serde(default)]
    /// Quantization block.
    pub quantization: Option<EditTaggerQuantConfig>,
    /// Present when `action_head.2.bias` already had `-ln(w)` baked during export (`v0.25.0+`).
    #[serde(default)]
    /// Baked action prior.
    pub bayes_action_prior_weights: Option<Vec<f32>>,
    /// Present when `punct_head.2.bias` already had `-ln(w)` baked during export (`v2+`).
    #[serde(default)]
    /// Baked punctuation prior.
    pub bayes_punct_prior_weights: Option<Vec<f32>>,
    /// Present when entity pointer includes a learnable `NULL` slot 0 (`v6+`).
    #[serde(default)]
    /// `NULL` entity slot present.
    pub has_null_ent_slot: bool,
    /// Present when the model was trained with `|P:<prev_tail>` cross-sentence context (`v6+`).
    #[serde(default)]
    /// Trained with `|P:` context.
    pub supports_prev_context: bool,
}

const fn default_rms_eps() -> f32 {
    1e-6
}

const fn default_rope_theta() -> f32 {
    1_000_000.0
}

/// 6-layer Bidirectional Qwen3-0.6B Edit-Tagging Pass 2 engine, generic over the compute backend.
#[derive(Debug)]
pub struct EditTagger<B: VoiceBackend> {
    cfg: EditTaggerConfig,
    bpe: ByteLevelBpe,
    bos_id: u32,
    net: B::Tagger,
    _backend: PhantomData<B>,
}

impl<B: VoiceBackend> EditTagger<B> {
    /// Loads a `BidirEditTagger` directory containing `config.json`, `vocab.json`, `merges.txt`,
    /// and `model.safetensors` (4-bit MLX) or `edit_tagger_fp16.safetensors`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if any weight, config, or tokenizer file is missing or malformed.
    pub fn load_from_dir(dir: &Path) -> Result<Self, VoiceError> {
        B::configure(dir);
        let cfg_bytes = fs::read(dir.join("config.json"))?;
        let cfg: EditTaggerConfig = serde_json::from_slice(&cfg_bytes)
            .map_err(|e| VoiceError::Mlx(format!("edit_tagger config.json parse failed: {e}")))?;
        // The tokenizer and the network do not depend on each other: the tokenizer is built on a
        // thread of its own while the backend loads the weights. An error of the tokenizer is
        // the one that is reported when both fail, as when it was built first.
        let (bpe, net) = std::thread::scope(|scope| {
            let bpe = scope.spawn(|| ByteLevelBpe::from_dir(dir));
            let net = B::Tagger::load(dir, &cfg);
            (bpe.join(), net)
        });
        let bpe = match bpe {
            Ok(bpe) => bpe?,
            Err(panic) => std::panic::resume_unwind(panic),
        };
        let bos_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);
        let net = net?;
        let tagger = Self {
            cfg,
            bpe,
            bos_id,
            net,
            _backend: PhantomData,
        };
        // Warm up bidirectional device kernels on a tiny synthetic draft.
        let _ = tagger.edit_draft("今天天气不错。", &["天气".to_string()], false);
        Ok(tagger)
    }

    /// Runs ONE unmasked bidirectional forward pass to tag `draft` against `entities`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if device execution fails.
    pub fn edit_draft(
        &self,
        draft: &str,
        entities: &[String],
        has_prev: bool,
    ) -> Result<EditTagDecision, VoiceError> {
        self.edit_draft_with_prev(draft, entities, None, has_prev)
    }

    /// Runs ONE unmasked bidirectional forward pass to tag `draft` against `entities` and
    /// optional previous committed utterance context (`|P:<prev_tail>` for `v6+` checkpoints).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if device execution fails.
    #[allow(clippy::too_many_lines)]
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
        let (ids, atom_pos, ent_pos) = self.encode_input(&atoms, capped_ents, prev_text);
        let heads = self.net.tag(&ids, &atom_pos, &ent_pos)?;

        let utt_cls = heads.utt_pred;

        if utt_cls == UTT_ABORT {
            return Ok(EditTagDecision::AbortNoop);
        }
        if utt_cls == UTT_REWRITE && has_prev {
            return Ok(EditTagDecision::RewritePrev);
        }

        let act_logits = heads.act_logits.as_slice();
        let pncs: Vec<i32> = heads.punct_pred;
        let raw_acts: Vec<i32> = heads.act_pred;

        let mut acts = apply_coherent_del_margins(&atoms, &raw_acts, act_logits);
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
        let has_null_slot = heads.has_null_slot || self.cfg.has_null_ent_slot;
        let ptrs: Vec<i32> = match heads.ptr_pred {
            Some(pp) => pp
                .iter()
                .map(|&raw| {
                    if has_null_slot {
                        if raw <= 0 { -1 } else { raw - 1 }
                    } else {
                        raw
                    }
                })
                .collect(),
            None => vec![-1; acts.len()],
        };
        let reconstructed = apply_structural_post_invariants(
            draft,
            &atoms,
            &reconstruct_from_tags(&atoms, &acts, &pncs, &ptrs, capped_ents),
        );
        Ok(EditTagDecision::Append(reconstructed))
    }

    fn encode_input(
        &self,
        atoms: &[String],
        entities: &[String],
        prev_text: Option<&str>,
    ) -> (Vec<u32>, Vec<usize>, Vec<usize>) {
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
        (ids, atom_pos, ent_pos)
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
        return true;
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
        } else if ch == '.' && nxt.is_ascii_uppercase() {
            // Insert space after `.` only when preceded by a multi-char ASCII word (`>= 2`
            // alnum) or closing quote/paren (`"`, `'`, `)`) and followed by a TitleCase word
            // (`Uppercase` + `lowercase`, e.g. `"yes".Although` -> `"yes". Although`), so
            // acronyms (`U.S.`), versions (`v0.27`), and filenames (`agents.md`) stay intact.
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

    // Guard 2: ultra-short utterance (`<= 4` non-punct atoms, no internal punct in draft) must not
    // have internal commas injected between adjacent characters (e.g. `"继续吧。"` ->
    // `"继，续，吧。"`).
    let content_atoms = atoms
        .iter()
        .filter(|a| !(a.chars().count() == 1 && a.chars().next().is_some_and(is_punct_char)))
        .count();
    let draft_body = draft_terminal.map_or(draft_trim, |t| {
        draft_trim.strip_suffix(t).unwrap_or(draft_trim)
    });
    let draft_has_internal_punct = draft_body.chars().any(is_punct_char);
    if content_atoms <= 4 && !draft_has_internal_punct {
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

    normalize_script_punctuation_and_spacing(&text)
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

    #[cfg(chime_mlx)]
    #[test]
    #[ignore = "requires local installed edit_tagger weights"]
    fn edit_tagger_id568_live_weights_regression() {
        let dir = std::env::var("CHIME_VOICE_EDIT_TAGGER_DIR").unwrap_or_else(|_| {
            format!(
                "{}/Library/Application Support/Chime/voice-models/edit_tagger",
                std::env::var("HOME").unwrap_or_default()
            )
        });
        let Ok(tagger) = EditTagger::<chime_mlx::MlxBackend>::load_from_dir(Path::new(&dir)) else {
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
        // Preserves filenames, versions, acronyms, and normal mixed Chinese punctuation
        assert_eq!(
            normalize_script_punctuation_and_spacing("检查agents.md和v0.27，再看U.S.数据。"),
            "检查agents.md和v0.27，再看U.S.数据。"
        );
        assert_eq!(
            normalize_script_punctuation_and_spacing("你再看一下debug，我不是这么说的。"),
            "你再看一下debug，我不是这么说的。"
        );
    }

    /// The directory of a tagger pack that `load_from_dir` gets as far as the tokenizer and the
    /// network with: a valid `config.json`, and the files of a byte-level tokenizer over a
    /// 256-symbol vocabulary with no merges only when asked for.
    fn tagger_dir(with_tokenizer: bool) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap_or_else(|_| std::process::abort());
        std::fs::write(
            dir.path().join("config.json"),
            r#"{"hidden_size":16,"intermediate_size":32,"num_hidden_layers":1,
            "num_attention_heads":2,"num_key_value_heads":1,"head_dim":8}"#,
        )
        .unwrap_or_else(|_| std::process::abort());
        if with_tokenizer {
            let vocab: std::collections::HashMap<String, u32> = chime_nn::build_gpt2_byte_encoder()
                .iter()
                .enumerate()
                .map(|(i, c)| (c.to_string(), u32::try_from(i).unwrap_or(0)))
                .collect();
            std::fs::write(
                dir.path().join("vocab.json"),
                serde_json::to_vec(&vocab).unwrap_or_default(),
            )
            .unwrap_or_else(|_| std::process::abort());
            std::fs::write(dir.path().join("merges.txt"), "#version: 0.2\n")
                .unwrap_or_else(|_| std::process::abort());
        }
        dir
    }

    /// The tokenizer is built beside the network, and a tokenizer that does not load is an error
    /// of the load whatever the network does (the mock network loads).
    #[test]
    fn load_reports_the_error_of_the_tokenizer_even_when_the_network_loads() {
        let dir = tagger_dir(false);
        let err = EditTagger::<crate::testing::MockBackend>::load_from_dir(dir.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(err.to_string().contains("vocab.json"), "{err:?}");
    }

    /// With both loaded the tagger is complete: its beginning-of-text id is the default one for
    /// a vocabulary that does not hold the token, and the network answers.
    #[test]
    fn load_returns_the_tagger_when_the_tokenizer_and_the_network_load() {
        let dir = tagger_dir(true);
        let tagger = EditTagger::<crate::testing::MockBackend>::load_from_dir(dir.path())
            .unwrap_or_else(|_| std::process::abort());
        assert_eq!(tagger.bos_id, 151_643);
        assert!(tagger.edit_draft("你好。", &[], false).is_ok());
    }

    /// A backend whose edit-tagging network cannot load: the network of the mock backend always
    /// loads (its device never does), so the order of the two errors needs this one.
    #[derive(Debug, Clone, Copy, Default)]
    struct NetworkThatCannotLoad;

    impl chime_nn::Backend for NetworkThatCannotLoad {
        const KIND: chime_nn::BackendKind = chime_nn::BackendKind::Reference;

        fn configure(_model_dir: &Path) {}

        fn set_cache_limit(_bytes: usize) {}

        fn clear_cache() {}

        fn set_compute_device(_device: chime_nn::ComputeDevice) -> Result<(), chime_nn::NnError> {
            Ok(())
        }
    }

    #[derive(Debug)]
    struct NetworkOfNothing;

    impl TaggerNet for NetworkOfNothing {
        fn load(_dir: &Path, _cfg: &EditTaggerConfig) -> Result<Self, VoiceError> {
            Err(VoiceError::InvalidPack("mock network cannot load".into()))
        }

        fn tag(
            &self,
            _ids: &[u32],
            _atom_pos: &[usize],
            _ent_pos: &[usize],
        ) -> Result<crate::backend::TagHeads, VoiceError> {
            Err(VoiceError::InvalidPack("mock network cannot tag".into()))
        }
    }

    impl VoiceBackend for NetworkThatCannotLoad {
        type Asr = crate::testing::MockDevice;
        type Tagger = NetworkOfNothing;
    }

    /// When the tokenizer and the network both fail, the error of the tokenizer is the one that
    /// comes back, whichever of the two the loader builds first or finishes first.
    #[test]
    fn load_reports_the_error_of_the_tokenizer_when_the_tokenizer_and_the_network_both_fail() {
        let dir = tagger_dir(false);
        let err = EditTagger::<NetworkThatCannotLoad>::load_from_dir(dir.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(err.to_string().contains("vocab.json"), "{err:?}");
    }

    /// With a tokenizer that loads, the error of the network is the one that comes back.
    #[test]
    fn load_reports_the_error_of_the_network_when_only_the_network_fails() {
        let dir = tagger_dir(true);
        let err = EditTagger::<NetworkThatCannotLoad>::load_from_dir(dir.path())
            .err()
            .unwrap_or_else(|| std::process::abort());
        assert!(
            matches!(&err, VoiceError::InvalidPack(m) if m == "mock network cannot load"),
            "{err:?}"
        );
    }
}
