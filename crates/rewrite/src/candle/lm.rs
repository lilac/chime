//! Candle Qwen3 Instruct decoder (ownership: WS-R). Landing skeleton: every method returns an
//! error.
//!
//! To come: affine-quantized `Linear` / `Embedding`, the fused rewrite `LoRA` overlay of
//! `rewrite_lora.safetensors`, fused QKV and gate/up projections, device-side greedy argmax and the
//! logits readback feeding `crate::sample_from_host_logits`.

use std::path::Path;

use super::{kv::CandleKv, not_implemented};
use crate::{ChatLm, Qwen3Config, RewriteError, SamplingConfig};

/// Candle Qwen3 Instruct decoder.
#[derive(Debug)]
pub struct CandleChatLm;

impl ChatLm for CandleChatLm {
    type Kv = CandleKv;
    type Logits = ();

    fn load(_model_dir: &Path, _cfg: &Qwen3Config) -> Result<Self, RewriteError> {
        not_implemented("ChatLm::load")
    }

    fn new_kv(&self) -> CandleKv {
        CandleKv
    }

    fn forward_tokens(&self, _tokens: &[i32], _kv: &mut CandleKv) -> Result<(), RewriteError> {
        not_implemented("ChatLm::forward_tokens")
    }

    fn sample_next(
        &self,
        _logits: &(),
        _sampling: &SamplingConfig,
        _rng_state: &mut u64,
    ) -> Result<u32, RewriteError> {
        not_implemented("ChatLm::sample_next")
    }
}
