//! Candle bidirectional listwise Tier-2 judge (ownership: WS-E). Landing skeleton.

use std::path::Path;

use super::not_implemented;
use crate::{ListwiseJudge, ModelConfig, NeuralError};

/// Candle bidirectional listwise judge.
#[derive(Debug)]
pub struct CandleJudge;

impl ListwiseJudge for CandleJudge {
    fn try_load(_model_dir: &Path, _cfg: &ModelConfig) -> Result<Option<Self>, NeuralError> {
        // Not a judge bundle as far as this skeleton can tell: fall through to the causal path.
        Ok(None)
    }

    fn score_markers(&self, _ids: &[u32], _markers: &[usize]) -> Result<Vec<f32>, NeuralError> {
        not_implemented("ListwiseJudge::score_markers")
    }
}
