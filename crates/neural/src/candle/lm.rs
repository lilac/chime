//! Candle Qwen3 causal LM (ownership: WS-N). Landing skeleton: every method returns an error.
//!
//! To come: affine-quantized `Linear` / `Embedding`, exact and self-normalizing heads, multi-LoRA
//! mounting, prefix reuse through `prefix_plan`, ragged beam steps over arena KV, closure scoring.

use std::path::Path;

use super::{
    not_implemented,
    prefix::{CandleBeamKv, CandlePrefixCache},
};
use crate::{CausalLm, LoraAdapterInfo, LoraMountSpec, ModelConfig, NeuralError};

/// Candle Qwen3 causal LM.
#[derive(Debug)]
pub struct CandleLm {
    cfg: ModelConfig,
}

impl CausalLm for CandleLm {
    type PrefixCache = CandlePrefixCache;
    type BeamKv = CandleBeamKv;
    type Hidden = ();

    fn load_file(_cfg: &ModelConfig, _st_path: &Path) -> Result<Self, NeuralError> {
        not_implemented("CausalLm::load_file")
    }

    fn load_dir(_cfg: &ModelConfig, _model_dir: &Path) -> Result<Self, NeuralError> {
        not_implemented("CausalLm::load_dir")
    }

    fn mount_lora(&mut self, _spec: &LoraMountSpec) -> Result<(), NeuralError> {
        not_implemented("CausalLm::mount_lora")
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn lora_adapters(&self) -> impl ExactSizeIterator<Item = LoraAdapterInfo<'_>> {
        std::iter::empty()
    }

    fn ensure_prefix_cached_with_scales(
        &self,
        _prefix_ids: &[u32],
        _lora_scales: &[f32],
        _cache: &mut CandlePrefixCache,
    ) -> Result<(), NeuralError> {
        not_implemented("ensure_prefix_cached_with_scales")
    }

    fn score_candidates_with_closure(
        &self,
        _cache: &CandlePrefixCache,
        _cands: &[Vec<u32>],
        _lora_scales: &[f32],
        _closure_token_ids: &[u32],
        _closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        not_implemented("score_candidates_with_closure")
    }

    fn step_beams_gather_lps(
        &self,
        _beam_parents: &[&CandleBeamKv],
        _step_tokens: &[u32],
        _allowed_next_ids: &[u32],
        _lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<CandleBeamKv>), NeuralError> {
        not_implemented("step_beams_gather_lps")
    }

    fn step_beams_gather_lps_no_kv(
        &self,
        _beam_parents: &[&CandleBeamKv],
        _step_tokens: &[u32],
        _allowed_next_ids: &[u32],
        _lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        not_implemented("step_beams_gather_lps_no_kv")
    }

    fn forward_hidden_sequence(&self, _tokens: &[u32]) -> Result<(), NeuralError> {
        not_implemented("forward_hidden_sequence")
    }
}
