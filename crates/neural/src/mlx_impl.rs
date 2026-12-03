//! MLX implementation of the neural backend seam.
//!
//! This file is deliberately *forwarding only*: every method calls the inherent method that
//! already exists in `mlx_backend.rs` with the same arguments, so the MLX configuration executes
//! exactly the same op sequence as before the seam existed. The one piece of moved logic is the
//! Tier-2 judge's tensor code (previously `BidirListwiseJudge::{load,eval_deltas_inner}` in
//! `tier2.rs`), relocated here verbatim.

use std::path::Path;

use chime_mlx::{MlxBackend, eval_batch, take_tensor, transpose_2d};
use mlx_rs::{
    Array, Dtype as MlxDtype,
    nn::silu,
    ops::indexing::{TryIndexOp, take_axis},
    transforms::eval,
};

use crate::{
    AttentionMask, CausalLm, EagleGhostHead, GhostDrafter, ListwiseJudge, LoraAdapterInfo,
    LoraMountSpec, MlxBeamKv, MlxPrefixCache, MlxTransformer, ModelConfig, NeuralBackend,
    NeuralError, PrefixCache, SmartPunct, SmartPunctHead,
};

impl NeuralBackend for MlxBackend {
    type Lm = MlxTransformer;
    type SmartPunct = SmartPunctHead;
    type Eagle = EagleGhostHead;
    type Judge = MlxJudge;
}

impl PrefixCache for MlxPrefixCache {
    type BeamKv = MlxBeamKv;

    fn next_token_log_probs(&self) -> &[f32] {
        Self::next_token_log_probs(self)
    }

    fn to_beam_kv(&self) -> MlxBeamKv {
        Self::to_beam_kv(self)
    }
}

impl CausalLm for MlxTransformer {
    type PrefixCache = MlxPrefixCache;
    type BeamKv = MlxBeamKv;
    type Hidden = Array;

    fn load_file(cfg: &ModelConfig, st_path: &Path) -> Result<Self, NeuralError> {
        Self::load_safetensors_file(cfg, st_path)
    }

    fn load_dir(cfg: &ModelConfig, model_dir: &Path) -> Result<Self, NeuralError> {
        Self::load_safetensors_dir(cfg, model_dir)
    }

    fn mount_lora(&mut self, spec: &LoraMountSpec) -> Result<(), NeuralError> {
        self.mount_lora_safetensors(spec)
    }

    fn config(&self) -> &ModelConfig {
        Self::config(self)
    }

    fn lora_adapters(&self) -> impl ExactSizeIterator<Item = LoraAdapterInfo<'_>> {
        self.lora_infos()
    }

    fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut MlxPrefixCache,
    ) -> Result<(), NeuralError> {
        Self::ensure_prefix_cached_with_scales(self, prefix_ids, lora_scales, cache)
    }

    fn score_candidates_with_closure(
        &self,
        cache: &MlxPrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        Self::score_candidates_with_closure(
            self,
            cache,
            cands,
            lora_scales,
            closure_token_ids,
            closure_weight,
        )
    }

    fn step_beams_gather_lps(
        &self,
        beam_parents: &[&MlxBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<MlxBeamKv>), NeuralError> {
        Self::step_beams_gather_lps(
            self,
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
        )
    }

    fn step_beams_gather_lps_no_kv(
        &self,
        beam_parents: &[&MlxBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        Self::step_beams_gather_lps_no_kv(
            self,
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
        )
    }

    fn forward_hidden_sequence(&self, tokens: &[u32]) -> Result<Array, NeuralError> {
        Self::forward_hidden_sequence(self, tokens)
    }
}

impl SmartPunct<MlxTransformer> for SmartPunctHead {
    fn load_safetensors(path: &Path) -> Result<Self, NeuralError> {
        Self::load_safetensors(path)
    }

    fn predict_last(&self, h_seq: &Array) -> Result<(usize, f32), NeuralError> {
        // The slice used to live in `Reranker::predict_post_commit_ghost` (`lib.rs:340-343`).
        let seq_len = h_seq.shape()[1];
        let h_last = h_seq
            .try_index((.., (seq_len - 1)..seq_len, ..))
            .map_err(|e| NeuralError::Safetensors(e.to_string()))?;
        self.predict(&h_last)
    }
}

impl GhostDrafter<MlxTransformer> for EagleGhostHead {
    fn load_dir(model_dir: &Path, base_cfg: &ModelConfig) -> Result<Self, NeuralError> {
        Self::load_dir(model_dir, base_cfg)
    }

    fn draft_phrase(
        &self,
        backbone: &MlxTransformer,
        prompt_ids: &[u32],
        h_seq: &Array,
        vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError> {
        Self::draft_phrase(self, backbone, prompt_ids, h_seq, vocab_tokens)
    }
}

/// MLX Tier-2 bidirectional listwise judge: the tensor half of the former `BidirListwiseJudge`
/// (`tier2.rs`), relocated verbatim. Tokenization, marker encoding and delta centering moved to
/// the backend-neutral `tier2.rs`.
#[derive(Debug)]
pub struct MlxJudge {
    model: MlxTransformer,
    head0_w_t: Array,
    head0_b: Array,
    head2_w_t: Array,
    head2_b: Array,
}

fn st_err(e: impl std::fmt::Display) -> NeuralError {
    NeuralError::Safetensors(e.to_string())
}

impl ListwiseJudge for MlxJudge {
    fn try_load(model_dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>, NeuralError> {
        let judge_candidates = [
            model_dir.join("judge_fp16.safetensors"),
            model_dir.join("model.safetensors"),
        ];
        let Some(st_path) = judge_candidates.into_iter().find(|p| p.is_file()) else {
            return Ok(None);
        };
        // Header-only detection: the old code loaded EVERY tensor of the (possibly 1+ GB) Tier-2
        // bundle with `Array::load_safetensors` just to test one key, then loaded it again.
        if !chime_nn::st_header::has_tensor(&st_path, "score_head.0.weight")? {
            return Ok(None);
        }
        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| NeuralError::Safetensors(format!("MLX load_safetensors failed: {e}")))?;

        let head0_w_t = transpose_2d(&take_tensor(&mut raw, "score_head.0.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(st_err)?;
        let head0_b = take_tensor(&mut raw, "score_head.0.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(st_err)?;
        let head2_w_t = transpose_2d(&take_tensor(&mut raw, "score_head.2.weight")?)?
            .as_dtype(MlxDtype::Float32)
            .map_err(st_err)?;
        let head2_b = take_tensor(&mut raw, "score_head.2.bias")?
            .as_dtype(MlxDtype::Float32)
            .map_err(st_err)?;
        eval_batch(&[&head0_w_t, &head0_b, &head2_w_t, &head2_b])?;

        let model = MlxTransformer::from_raw_tensors(cfg, &mut raw)?;
        Ok(Some(Self {
            model,
            head0_w_t,
            head0_b,
            head2_w_t,
            head2_b,
        }))
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    fn score_markers(&self, ids: &[u32], markers: &[usize]) -> Result<Vec<f32>, NeuralError> {
        let h_all = self
            .model
            .forward_hidden_sequence_with_mask(ids, AttentionMask::Bidirectional)?;
        let marker_i32: Vec<i32> = markers.iter().map(|&p| p as i32).collect();
        let idx_arr = Array::from_slice(&marker_i32, &[marker_i32.len() as i32]);
        let cand_h = take_axis(&h_all, &idx_arr, 1)
            .map_err(st_err)?
            .as_dtype(MlxDtype::Float32)
            .map_err(st_err)?;
        let h1 = silu(
            &cand_h
                .matmul(&self.head0_w_t)
                .map_err(st_err)?
                .add(&self.head0_b)
                .map_err(st_err)?,
        )
        .map_err(st_err)?;
        let raw_scores = h1
            .matmul(&self.head2_w_t)
            .map_err(st_err)?
            .add(&self.head2_b)
            .map_err(st_err)?
            .reshape(&[marker_i32.len() as i32])
            .map_err(st_err)?;
        eval([&raw_scores]).map_err(st_err)?;
        Ok(raw_scores.as_slice::<f32>().to_vec())
    }
}
