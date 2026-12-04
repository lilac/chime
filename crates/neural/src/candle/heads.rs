//! Candle smart-punctuation head and EAGLE ghost drafter (ownership: WS-E). Landing skeleton: every
//! method returns an error.

use std::path::Path;

use super::{
    lm::{CandleHidden, CandleLm},
    not_implemented,
};
use crate::{GhostDrafter, ModelConfig, NeuralError, SmartPunct};

/// Candle smart-punctuation head.
#[derive(Debug)]
pub struct CandleSmartPunct;

impl SmartPunct<CandleLm> for CandleSmartPunct {
    fn load_safetensors(_path: &Path) -> Result<Self, NeuralError> {
        not_implemented("SmartPunct::load_safetensors")
    }

    fn predict_last(&self, _h_seq: &CandleHidden) -> Result<(usize, f32), NeuralError> {
        not_implemented("SmartPunct::predict_last")
    }
}

/// Candle EAGLE ghost drafter.
#[derive(Debug)]
pub struct CandleEagle;

impl GhostDrafter<CandleLm> for CandleEagle {
    fn load_dir(_model_dir: &Path, _base_cfg: &ModelConfig) -> Result<Self, NeuralError> {
        not_implemented("GhostDrafter::load_dir")
    }

    fn draft_phrase(
        &self,
        _backbone: &CandleLm,
        _prompt_ids: &[u32],
        _h_seq: &CandleHidden,
        _vocab_tokens: &[String],
    ) -> Result<Option<String>, NeuralError> {
        not_implemented("GhostDrafter::draft_phrase")
    }
}
