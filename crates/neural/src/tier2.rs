//! Optional Confidence-Gated Two-Tier Local MLX Reranker supporting BOTH:
//! 1. **`BidirListwiseJudge`** (`v0.24` 8-layer `~88 MB` / `v0.26` 4-layer `~45 MB` bidirectional
//!    cross-encoder): compares all top-$K$ candidates jointly in ONE unmasked Metal forward pass
//!    and outputs zero-centered residual score deltas (`+1.12%` net Top-1 gain at `< 4 ms`), and
//! 2. **Causal Qwen3-Base Tier-2** (`1.7B`/`4B` 4-bit MLX): scores top-$K$ candidates in a single
//!    batched Metal forward pass over a shared left-context [`MlxPrefixCache`].
//!
//! Both backends sit behind [`Tier2Engine`] inside [`Tier2Reranker`] and are auto-detected on
//! [`Tier2Reranker::load_dir`] while preserving Tier-1's grammatical `{的, 地, 得}` calibration.

use std::{collections::HashMap, fs, path::Path};

use chime_mlx::{ByteLevelBpe, eval_batch, take_tensor, transpose_2d};
use chime_phonetics::ShuangpinScheme;
use mlx_rs::{Array, Dtype as MlxDtype, nn::silu, ops::indexing::take_axis, transforms::eval};
use serde::{Deserialize, Serialize};

use crate::{
    AttentionMask, CompactVocab, MlxPrefixCache, MlxTransformer, ModelConfig, NeuralBeamCandidate,
    NeuralError, ScoringMode,
};

/// Configuration for confidence-gated Two-Tier local reranking.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tier2Config {
    /// Escalate to Tier-2 only when `cands[0].score - cands[1].score < margin_threshold`.
    pub margin_threshold: f32,
    /// Interpolation weight for causal Tier-2 LM log-probability (`0.45` => `0.55 * T1 + 0.45 *
    /// T2`).
    pub alpha: f32,
    /// Maximum number of top Tier-1 candidates to rescore in one batched GPU forward pass.
    pub top_k: usize,
    /// Right-boundary utterance-closure weight in `ClosedSentence` mode (causal Tier-2 only).
    pub closure_weight: f32,
    /// Preserve Tier-1's grammatical `{的, 地, 得}` decision when candidates differ only in those
    /// three structural particles.
    pub guard_de_di_de: bool,
}

impl Default for Tier2Config {
    fn default() -> Self {
        Self {
            margin_threshold: 2.2,
            alpha: 0.45,
            top_k: 5,
            closure_weight: 0.25,
            guard_de_di_de: true,
        }
    }
}

/// Pure-Rust `HuggingFace` GPT-2 / Qwen3 byte-level BPE tokenizer (`vocab.json` + `merges.txt`)
/// backed by shared zero-alloc integer-ID [`chime_mlx::ByteLevelBpe`].
#[derive(Debug, Clone)]
pub struct HfBpeTokenizer {
    bpe: ByteLevelBpe,
    bos_token_id: u32,
}

impl HfBpeTokenizer {
    /// Loads `vocab.json` and `merges.txt` from a standard `HuggingFace` / `mlx-lm` model
    /// directory.
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if `vocab.json` or `merges.txt` cannot be read or parsed.
    pub fn load_dir(model_dir: &Path) -> Result<Self, NeuralError> {
        let bpe = ByteLevelBpe::from_dir(model_dir)?;
        let bos_token_id = bpe
            .raw_token_id("<|endoftext|>")
            .or_else(|| bpe.raw_token_id("<|im_start|>"))
            .unwrap_or(151_643);
        Ok(Self { bpe, bos_token_id })
    }

    /// Encodes `text` using Qwen3 byte-level BPE pre-tokenization and integer-ID merge ranks.
    #[must_use]
    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.bpe.encode_u32(text)
    }

    /// Looks up a single exact token string (UTF-8 converted via GPT-2 byte mapping).
    #[must_use]
    pub fn encode_single_piece(&self, piece: &str) -> Option<u32> {
        self.bpe.encode_single_piece(piece)
    }

    /// Returns the fallback BOS/EOS token ID.
    #[must_use]
    pub const fn bos_token_id(&self) -> u32 {
        self.bos_token_id
    }
}

/// Returns `true` when `a` and `b` have identical character length, differ in at least one
/// position, and EVERY differing character pair belongs exclusively to `{的, 地, 得}`.
#[must_use]
pub fn is_pure_de_di_de_pair(a: &str, b: &str) -> bool {
    let ac: Vec<char> = a.chars().collect();
    let bc: Vec<char> = b.chars().collect();
    if ac.len() != bc.len() {
        return false;
    }
    let mut diffs = 0usize;
    for (&ca, &cb) in ac.iter().zip(bc.iter()) {
        if ca != cb {
            if matches!(ca, '的' | '地' | '得') && matches!(cb, '的' | '地' | '得') {
                diffs += 1;
            } else {
                return false;
            }
        }
    }
    diffs > 0
}

#[derive(Debug)]
struct CausalTier2 {
    mlx_model: MlxTransformer,
    tokenizer: HfBpeTokenizer,
    kv_cache: MlxPrefixCache,
    closure_token_ids: Vec<u32>,
}

/// Tokenizer backend for [`BidirListwiseJudge`]: either the 36K compact vocabulary
/// (`v0.24`/`v0.26`) or the full Qwen3 byte-level BPE vocabulary (`v0.28` 6-layer Full-BPE judge).
#[derive(Debug)]
enum JudgeTokenizer {
    Compact(CompactVocab),
    FullBpe(Box<HfBpeTokenizer>),
}

impl JudgeTokenizer {
    fn bos_id(&self) -> u32 {
        match self {
            Self::Compact(_) => 0,
            Self::FullBpe(bpe) => bpe.bos_token_id(),
        }
    }

    const fn ctx_tail_chars(&self) -> usize {
        match self {
            Self::Compact(_) => 24,
            Self::FullBpe(_) => 32,
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Compact(vocab) => vocab.encode(text, false),
            Self::FullBpe(bpe) => bpe.encode(text),
        }
    }
}

/// Bidirectional Cross-Encoder Listwise Judge (`v0.24` 8L / `v0.26` 4L Compact, or `v0.28` 6L
/// Full-BPE) matching `tools/train_bidir_judge_v3.py` and
/// `tools/train_v28_keyboard_snlm_bpe_ghost.py` bit-for-bit.
#[derive(Debug)]
struct BidirListwiseJudge {
    mlx_model: MlxTransformer,
    tokenizer: JudgeTokenizer,
    head0_w_t: Array,
    head0_b: Array,
    head2_w_t: Array,
    head2_b: Array,
}

impl BidirListwiseJudge {
    fn load(
        model_dir: &Path,
        model_cfg: &ModelConfig,
        mut raw: HashMap<String, Array>,
    ) -> Result<Self, NeuralError> {
        let tokenizer = if model_dir.join("merges.txt").is_file() {
            JudgeTokenizer::FullBpe(Box::new(HfBpeTokenizer::load_dir(model_dir)?))
        } else {
            JudgeTokenizer::Compact(load_compact_vocab(&model_dir.join("vocab.json"))?)
        };
        let head0_w_t = transpose_2d(&take_tensor(&mut raw, "score_head.0.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        let head0_b = take_tensor(&mut raw, "score_head.0.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        let head2_w_t = transpose_2d(&take_tensor(&mut raw, "score_head.2.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        let head2_b = take_tensor(&mut raw, "score_head.2.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        eval_batch(&[&head0_w_t, &head0_b, &head2_w_t, &head2_b])?;

        let mlx_model = MlxTransformer::from_raw_tensors(model_cfg, &mut raw)?;

        // Warm up bidirectional Metal shaders on a tiny synthetic beam.
        let warm_ids = encode_bidir_judge_input(&tokenizer, "今天", "tianqi", &["天气", "甜气"]);
        let _ = Self::eval_deltas_inner(
            &mlx_model,
            &head0_w_t,
            &head0_b,
            &head2_w_t,
            &head2_b,
            &warm_ids.0,
            &warm_ids.1,
        );

        Ok(Self {
            mlx_model,
            tokenizer,
            head0_w_t,
            head0_b,
            head2_w_t,
            head2_b,
        })
    }

    fn score_deltas(
        &self,
        left_context: &str,
        raw_input: &str,
        cands: &[NeuralBeamCandidate],
    ) -> Result<Vec<f32>, NeuralError> {
        let texts: Vec<&str> = cands.iter().map(|c| c.text.as_str()).collect();
        let (ids, markers) =
            encode_bidir_judge_input(&self.tokenizer, left_context, raw_input, &texts);
        Self::eval_deltas_inner(
            &self.mlx_model,
            &self.head0_w_t,
            &self.head0_b,
            &self.head2_w_t,
            &self.head2_b,
            &ids,
            &markers,
        )
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn eval_deltas_inner(
        mlx_model: &MlxTransformer,
        head0_w_t: &Array,
        head0_b: &Array,
        head2_w_t: &Array,
        head2_b: &Array,
        ids: &[u32],
        markers: &[usize],
    ) -> Result<Vec<f32>, NeuralError> {
        if ids.is_empty() || markers.is_empty() {
            return Ok(vec![0.0; markers.len()]);
        }
        let h_all =
            mlx_model.forward_hidden_sequence_with_mask(ids, AttentionMask::Bidirectional)?;
        let marker_i32: Vec<i32> = markers.iter().map(|&p| p as i32).collect();
        let idx_arr = Array::from_slice(&marker_i32, &[marker_i32.len() as i32]);
        let cand_h = take_axis(&h_all, &idx_arr, 1)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?
            .as_dtype(MlxDtype::Float32)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        let h1 = silu(
            &cand_h
                .matmul(head0_w_t)
                .map_err(|e| NeuralError::Safetensors(e.to_string()))?
                .add(head0_b)
                .map_err(|e| NeuralError::Safetensors(e.to_string()))?,
        )
        .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        let raw_scores = h1
            .matmul(head2_w_t)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?
            .add(head2_b)
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?
            .reshape(&[marker_i32.len() as i32])
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        eval([&raw_scores]).map_err(|e| NeuralError::Safetensors(e.to_string()))?;

        let raw_slice = raw_scores.as_slice::<f32>();
        Ok(center_judge_deltas(raw_slice))
    }
}

/// Centers raw judge logits across valid candidates (`delta[i] = raw[i] - mean(raw)`), matching
/// `train_bidir_judge_v3.py`.
fn center_judge_deltas(raw: &[f32]) -> Vec<f32> {
    if raw.is_empty() {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = raw.iter().copied().sum::<f32>() / (raw.len() as f32);
    raw.iter()
        .map(|&v| {
            let d = v - mean;
            if d.is_finite() { d } else { 0.0 }
        })
        .collect()
}

/// Encodes `(left_context, raw_input, cands)` identically to
/// `tools/train_bidir_judge_v3.py::encode_real_beam_item` (`CompactVocab`: `bos=0`, `ctx[-24:]`)
/// and `tools/train_v28_keyboard_snlm_bpe_ghost.py::encode_bpe_group` (`FullBpe`: `bos=151643`,
/// `ctx[-32:]`), truncated to `250`.
fn encode_bidir_judge_input(
    tokenizer: &JudgeTokenizer,
    left_context: &str,
    raw_input: &str,
    cands: &[&str],
) -> (Vec<u32>, Vec<usize>) {
    let mut ids: Vec<u32> = Vec::with_capacity(96);
    ids.push(tokenizer.bos_id());

    let ctx_chars: Vec<char> = left_context.chars().collect();
    if !ctx_chars.is_empty() {
        let start = ctx_chars.len().saturating_sub(tokenizer.ctx_tail_chars());
        let tail: String = ctx_chars[start..].iter().collect();
        ids.extend(tokenizer.encode(&tail));
    }

    let keys_trunc: String = raw_input.chars().take(48).collect();
    ids.extend(tokenizer.encode(&format!("|{keys_trunc}")));

    let mut markers = Vec::with_capacity(cands.len());
    for (slot_i, cand) in cands.iter().enumerate() {
        markers.push(ids.len());
        ids.extend(tokenizer.encode(&format!("|{}:", slot_i + 1)));
        ids.extend(tokenizer.encode(cand));
    }

    if ids.len() > 250 {
        ids.truncate(250);
    }
    let last_pos = ids.len().saturating_sub(1);
    for pos in &mut markers {
        if *pos > last_pos {
            *pos = last_pos;
        }
    }
    (ids, markers)
}

fn load_compact_vocab(path: &Path) -> Result<CompactVocab, NeuralError> {
    let bytes = fs::read(path)?;
    if let Ok(list) = serde_json::from_slice::<Vec<String>>(&bytes) {
        return Ok(CompactVocab::from_tokens(&list));
    }
    let map: HashMap<String, usize> = serde_json::from_slice(&bytes)?;
    let max_id = map.values().copied().max().unwrap_or(0);
    let mut tokens = vec![String::new(); max_id + 1];
    for (tok, idx) in map {
        if let Some(slot) = tokens.get_mut(idx) {
            *slot = tok;
        }
    }
    Ok(CompactVocab::from_tokens(&tokens))
}

#[derive(Debug)]
enum Tier2Engine {
    CausalLm(Box<CausalTier2>),
    BidirJudge(Box<BidirListwiseJudge>),
}

/// Confidence-gated Tier-2 local MLX reranker supporting either a bidirectional cross-encoder
/// (`BidirListwiseJudge` 8L `~88 MB` / 4L `~45 MB`) or a causal Qwen3-Base model (`1.7B`/`4B`).
#[derive(Debug)]
pub struct Tier2Reranker {
    engine: Tier2Engine,
    config: Tier2Config,
    escalations: u64,
    total_queries: u64,
}

impl Tier2Reranker {
    /// Loads a Tier-2 model directory onto Apple Silicon Metal unified memory, auto-detecting
    /// `BidirListwiseJudge` (`score_head.0.weight` in `model.safetensors` /
    /// `judge_fp16.safetensors`) vs causal `Qwen3-Base` (`vocab.json` + `merges.txt`).
    ///
    /// # Errors
    ///
    /// Returns [`NeuralError`] if loading config, tokenizer, or safetensors weights fails.
    pub fn load_dir(model_dir: &Path, config: Tier2Config) -> Result<Self, NeuralError> {
        let cfg_bytes = fs::read(model_dir.join("config.json"))?;
        let model_cfg: ModelConfig = serde_json::from_slice(&cfg_bytes)?;

        // Check for a single-file bidirectional listwise judge (`judge_fp16.safetensors` or
        // `model.safetensors` containing `score_head.0.weight`, supporting both 36K CompactVocab
        // and Full-BPE Qwen3 tokenizers).
        let judge_candidates = [
            model_dir.join("judge_fp16.safetensors"),
            model_dir.join("model.safetensors"),
        ];
        if let Some(st_path) = judge_candidates.into_iter().find(|p| p.is_file()) {
            let raw = Array::load_safetensors(&st_path).map_err(|e| {
                NeuralError::Safetensors(format!("MLX load_safetensors failed: {e}"))
            })?;
            if raw.contains_key("score_head.0.weight") {
                let judge = BidirListwiseJudge::load(model_dir, &model_cfg, raw)?;
                return Ok(Self {
                    engine: Tier2Engine::BidirJudge(Box::new(judge)),
                    config,
                    escalations: 0,
                    total_queries: 0,
                });
            }
        }

        let tokenizer = HfBpeTokenizer::load_dir(model_dir)?;
        let mlx_model = MlxTransformer::load_safetensors_dir(&model_cfg, model_dir)?;

        let closure_token_ids: Vec<u32> = ["。", "，", "！", "？", "\n"]
            .into_iter()
            .filter_map(|p| tokenizer.encode_single_piece(p))
            .collect();

        let mut kv_cache = MlxPrefixCache::new();
        // Warm up prefix prefill and batched `[K, L]` Metal shaders during load.
        let warm_prefix = tokenizer.encode("。，");
        if !warm_prefix.is_empty() {
            let _ = mlx_model.ensure_prefix_cached_with_scales(&warm_prefix, &[], &mut kv_cache);
            let warm_cands = vec![
                tokenizer.encode("今天天气不错"),
                tokenizer.encode("今天天气不差"),
            ];
            let _ = mlx_model.score_candidates_with_closure(
                &kv_cache,
                &warm_cands,
                &[],
                &closure_token_ids,
                config.closure_weight,
            );
            kv_cache = MlxPrefixCache::new();
        }

        Ok(Self {
            engine: Tier2Engine::CausalLm(Box::new(CausalTier2 {
                mlx_model,
                tokenizer,
                kv_cache,
                closure_token_ids,
            })),
            config,
            escalations: 0,
            total_queries: 0,
        })
    }

    /// Returns `true` if this instance runs a bidirectional listwise cross-encoder judge.
    #[must_use]
    pub const fn is_bidir_judge(&self) -> bool {
        matches!(self.engine, Tier2Engine::BidirJudge(_))
    }

    /// Returns the active [`Tier2Config`].
    #[must_use]
    pub const fn config(&self) -> Tier2Config {
        self.config
    }

    /// Updates [`Tier2Config`] in place without reloading model weights.
    pub const fn set_config(&mut self, config: Tier2Config) {
        self.config = config;
    }

    /// Returns `(escalations, total_queries)` observed by this instance.
    #[must_use]
    pub const fn stats(&self) -> (u64, u64) {
        (self.escalations, self.total_queries)
    }

    /// Returns `true` if Tier-2 should escalate for `cands` based on the configured confidence
    /// margin and `{的, 地, 得}` grammatical guard (microsecond CPU check, zero GPU work).
    #[must_use]
    pub fn should_escalate(&self, cands: &[NeuralBeamCandidate]) -> bool {
        let k = cands.len().min(self.config.top_k);
        if k < 2 {
            return false;
        }
        let margin = cands[0].score - cands[1].score;
        if !margin.is_finite() || margin >= self.config.margin_threshold {
            return false;
        }
        if self.config.guard_de_di_de
            && is_pure_de_di_de_pair(&cands[0].text, &cands[1].text)
            && (k < 3 || cands[0].score - cands[2].score >= self.config.margin_threshold)
        {
            return false;
        }
        true
    }

    /// Conditionally reranks `cands` in place when Tier-1's Top-1/Top-2 margin falls below
    /// `config.margin_threshold`. Returns `true` if Tier-2 ran on this query.
    pub fn rerank_candidates(
        &mut self,
        left_context: &str,
        raw_input: &str,
        scheme: ShuangpinScheme,
        mode: ScoringMode,
        cands: &mut [NeuralBeamCandidate],
    ) -> bool {
        self.total_queries += 1;
        let k = cands.len().min(self.config.top_k);
        if !self.should_escalate(cands) {
            return false;
        }

        let rescored: Vec<(usize, f32, f32)> = match &mut self.engine {
            Tier2Engine::BidirJudge(judge) => {
                let Ok(deltas) = judge.score_deltas(left_context, raw_input, &cands[..k]) else {
                    return false;
                };
                cands[..k]
                    .iter()
                    .zip(deltas.iter())
                    .enumerate()
                    .map(|(idx, (cand, &delta))| (idx, cand.score + delta, cand.lm_log_prob))
                    .collect()
            }
            Tier2Engine::CausalLm(causal) => {
                let Some(t2_lps) = score_causal_tier2(
                    causal,
                    self.config,
                    left_context,
                    raw_input,
                    scheme,
                    mode,
                    &cands[..k],
                ) else {
                    return false;
                };
                let alpha = self.config.alpha.clamp(0.0, 1.0);
                cands[..k]
                    .iter()
                    .zip(t2_lps.iter())
                    .enumerate()
                    .map(|(idx, (cand, &lp2))| {
                        if !lp2.is_finite() {
                            return (idx, cand.score, cand.lm_log_prob);
                        }
                        let extra = cand.score - (cand.lm_log_prob + cand.channel_cost);
                        let new_lm = (1.0 - alpha) * cand.lm_log_prob + alpha * lp2;
                        let new_score = new_lm + cand.channel_cost + extra;
                        (idx, new_score, new_lm)
                    })
                    .collect()
            }
        };

        self.escalations += 1;
        let orig_top1_text = cands[0].text.clone();
        let mut best_idx = 0usize;
        let mut best_score = f32::NEG_INFINITY;
        for &(idx, sc, _) in &rescored {
            if sc > best_score {
                best_score = sc;
                best_idx = idx;
            }
        }
        if self.config.guard_de_di_de
            && best_idx != 0
            && is_pure_de_di_de_pair(&orig_top1_text, &cands[best_idx].text)
        {
            return true;
        }

        for (idx, new_score, new_lm) in rescored {
            cands[idx].score = new_score;
            cands[idx].lm_log_prob = new_lm;
        }
        cands[..k].sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.text.cmp(&b.text))
        });
        true
    }
}

fn score_causal_tier2(
    causal: &mut CausalTier2,
    config: Tier2Config,
    left_context: &str,
    raw_input: &str,
    scheme: ShuangpinScheme,
    mode: ScoringMode,
    cands: &[NeuralBeamCandidate],
) -> Option<Vec<f32>> {
    let trimmed_ctx = left_context.trim();
    let prefix_str = if trimmed_ctx.is_empty() {
        "。，".to_string()
    } else {
        let chars: Vec<char> = trimmed_ctx.chars().collect();
        let start = chars.len().saturating_sub(48);
        let slice: String = chars[start..].iter().collect();
        if slice.starts_with('。') {
            slice
        } else {
            format!("。{slice}")
        }
    };

    let mut prefix_ids = causal.tokenizer.encode(&prefix_str);
    if prefix_ids.is_empty() {
        prefix_ids.push(causal.tokenizer.bos_token_id());
    }
    causal
        .mlx_model
        .ensure_prefix_cached_with_scales(&prefix_ids, &[], &mut causal.kv_cache)
        .ok()?;

    let is_open = mode != ScoringMode::ClosedSentence
        || (!trimmed_ctx.is_empty()
            && (raw_input.len() <= 12
                || (scheme == ShuangpinScheme::Full
                    && !raw_input.contains('\'')
                    && chime_phonetics::is_valid_syllable(&raw_input.to_ascii_lowercase()))));
    let eff_closure_weight = if is_open { 0.0 } else { config.closure_weight };

    let boundary_isolated = prefix_str.chars().last().is_some_and(|ch| {
        matches!(
            ch,
            '。' | '，' | '！' | '？' | '；' | '：' | '、' | '”' | '）' | '】' | '》'
        ) || ch.is_whitespace()
    });
    let mut cand_seqs: Vec<Vec<u32>> = Vec::with_capacity(cands.len());
    for cand in cands {
        let seq = if boundary_isolated {
            causal.tokenizer.encode(&cand.text)
        } else {
            let combined = format!("{prefix_str}{}", cand.text);
            let full_ids = causal.tokenizer.encode(&combined);
            if full_ids.len() > prefix_ids.len() && full_ids[..prefix_ids.len()] == prefix_ids[..] {
                full_ids[prefix_ids.len()..].to_vec()
            } else {
                causal.tokenizer.encode(&cand.text)
            }
        };
        cand_seqs.push(seq);
    }

    causal
        .mlx_model
        .score_candidates_with_closure(
            &causal.kv_cache,
            &cand_seqs,
            &[],
            &causal.closure_token_ids,
            eff_closure_weight,
        )
        .ok()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pure_de_di_de_pair_detects_structural_particles_only() {
        assert!(is_pure_de_di_de_pair("开心地笑了起来", "开心的笑了起来"));
        assert!(is_pure_de_di_de_pair(
            "他说得非常有道理",
            "他说的非常有道理"
        ));
        assert!(!is_pure_de_di_de_pair("开心地笑了起来", "开心地笑了起来"));
        assert!(!is_pure_de_di_de_pair("我的眼镜", "我的眼睛"));
        assert!(!is_pure_de_di_de_pair("急得团团转", "记得团团转"));
    }

    #[test]
    fn bidir_judge_encoding_and_delta_centering_match_training_contract() {
        let tokens: Vec<String> = [
            "<bos>", "<unk>", "|", "1", "2", ":", "t", "q", "今", "天", "气", "甜",
        ]
        .into_iter()
        .map(str::to_owned)
        .collect();
        let vocab = JudgeTokenizer::Compact(CompactVocab::from_tokens(&tokens));
        let (ids, markers) = encode_bidir_judge_input(&vocab, "今天", "tq", &["天气", "甜气"]);
        assert_eq!(ids[0], 0);
        assert_eq!(markers.len(), 2);
        // Each marker points directly at the `|` token beginning `|{slot+1}:`.
        assert_eq!(ids[markers[0]], 2);
        assert_eq!(ids[markers[1]], 2);
        assert!(markers[1] > markers[0]);

        let deltas = center_judge_deltas(&[3.0, 1.0, 2.0]);
        assert!((deltas[0] - 1.0).abs() < 1e-6);
        assert!((deltas[1] - (-1.0)).abs() < 1e-6);
        assert!(deltas[2].abs() < 1e-6);
    }
}
