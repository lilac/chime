//! Candle Qwen3 causal LM (ownership: WS-N): the [`CausalLm`] of the candle backend.
//!
//! A `CandleLm` is the Pinyin reranker (or the Tier-2 Qwen3 base) on candle: the embedding, the
//! `Qwen3Block`s of the kit with fused QKV and gate/up projections over MLX-affine quantized
//! weights, the final norm and the output head, plus the multi-LoRA stack. The files of this
//! directory split the engine the way the MLX engine's single file reads:
//!
//! | file | what |
//! |---|---|
//! | `loader.rs` | config validation, device, `config.json` quantization, weights assembly |
//! | `lora.rs` | mounting and stacking adapters |
//! | `prefix_plan.rs`, `prefix.rs` | the prefix-cache reuse planner and the cache (contract B1) |
//! | `beam.rs` | beam steps, candidate scoring, plain sequence forwards (B2, B3), design note |
//! | `lm.rs` | this type and its [`CausalLm`] implementation |
//!
//! The struct is not `Send`/`Sync` by contract (B6: the reranker lives in its actor thread) but
//! happens to be both, because the kit's tensors and arenas are.

use std::path::Path;

use chime_candle::{
    block::Qwen3Block,
    device::{DType, Device, Tensor},
    embedding::Embedding,
    kv::KvShape,
    loader::RawTensors,
    quant::Linear,
    rope::RopeTables,
};

use super::{
    loader::{self, Source, Weights, err, fail},
    lora::{self, Adapter},
    prefix::{CandleBeamKv, CandlePrefixCache},
};
use crate::{AttentionMask, CausalLm, LoraAdapterInfo, LoraMountSpec, ModelConfig, NeuralError};

/// Number of positions the rotary tables cover. A prompt plus the beam suffix of a Route-A search
/// is tens of tokens; beyond the table a step fails with an error (the kit never clamps).
pub(super) const MAX_POSITIONS: usize = 4096;

/// Candle Qwen3 causal LM.
#[derive(Debug)]
pub struct CandleLm {
    pub(super) cfg: ModelConfig,
    pub(super) device: Device,
    /// Activation dtype: the dtype of the embedding rows (F16 in the packs).
    pub(super) dtype: DType,
    pub(super) embed: Embedding,
    /// The output head of the file; `None` when the head is the tied embedding table.
    pub(super) head: Option<Linear>,
    pub(super) final_norm: Tensor,
    pub(super) blocks: Vec<Qwen3Block>,
    pub(super) rope: RopeTables,
    /// `1 / sqrt(head_dim)`.
    pub(super) attn_scale: f32,
    /// Mounted adapters in mount order (the order of the scale vector).
    pub(super) adapters: Vec<Adapter>,
}

/// Final-normed hidden states `[1, L, hidden]` of [`CausalLm::forward_hidden_sequence`], opaque to
/// the shared code and consumed by the smart-punctuation and EAGLE heads (`heads.rs`).
#[derive(Debug, Clone)]
pub struct CandleHidden {
    tensor: Tensor,
}

impl CandleHidden {
    pub(super) const fn new(tensor: Tensor) -> Self {
        Self { tensor }
    }

    /// The hidden states `[1, L, hidden]`, activation dtype.
    #[must_use]
    pub const fn tensor(&self) -> &Tensor {
        &self.tensor
    }

    /// Number of positions `L`.
    #[must_use]
    pub fn seq_len(&self) -> usize {
        self.tensor.dims().get(1).copied().unwrap_or(0)
    }
}

impl CandleLm {
    /// Builds the model from the loaded weights.
    fn from_weights(cfg: &ModelConfig, weights: Weights) -> Result<Self, NeuralError> {
        let head_dim = cfg.effective_head_dim();
        let rope = RopeTables::new(head_dim, cfg.rope_theta, MAX_POSITIONS, &weights.device)
            .map_err(err)?;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = 1.0 / (head_dim as f32).sqrt();
        Ok(Self {
            cfg: cfg.clone(),
            device: weights.device,
            dtype: weights.dtype,
            embed: weights.embed,
            head: weights.head,
            final_norm: weights.final_norm,
            blocks: weights.blocks,
            rope,
            attn_scale,
            adapters: Vec::new(),
        })
    }

    /// Builds the model from tensors that are already on `device`, consuming the ones it needs
    /// (the Tier-2 judge bundle carries its score head in the same file).
    ///
    /// # Errors
    ///
    /// As [`CausalLm::load_file`].
    #[allow(dead_code)] // the judge of WS-E builds its backbone through this entry point
    pub(super) fn from_raw_tensors(
        cfg: &ModelConfig,
        raw: &mut RawTensors,
        device: &Device,
    ) -> Result<Self, NeuralError> {
        Self::from_weights(cfg, loader::assemble(cfg, raw, device)?)
    }

    /// The geometry of the KV arenas of this model.
    pub(super) fn kv_shape(&self) -> KvShape {
        KvShape {
            layers: self.blocks.len(),
            n_kv: self.cfg.num_key_value_heads,
            head_dim: self.cfg.effective_head_dim(),
            dtype: self.dtype,
        }
    }

    /// Embeds a token sequence `[1, L, hidden]` (ids clamped to the table, like
    /// `MlxTransformer::embed_sequence`): the EAGLE head feeds the embeddings of the drafted ids
    /// back into its own layers.
    ///
    /// # Errors
    ///
    /// Fails on a device error.
    #[allow(dead_code)] // consumed by the EAGLE ghost head (WS-E)
    pub(super) fn embed_sequence(&self, tokens: &[u32]) -> Result<Tensor, NeuralError> {
        self.embed
            .lookup_batch(tokens, 1, tokens.len())
            .map_err(err)
    }

    /// Projects one hidden state `[1, 1, hidden]` through the output head, masks the two special
    /// tokens (ids 0 and 1) and returns `(top1_token_id, top1_softmax_prob)` over the remaining
    /// vocabulary (`MlxTransformer::lm_head_top1`).
    ///
    /// # Errors
    ///
    /// Fails on a device error.
    #[allow(dead_code)] // consumed by the EAGLE ghost head (WS-E)
    pub(super) fn lm_head_top1(&self, h_last: &Tensor) -> Result<(u32, f32), NeuralError> {
        let vocab = self.cfg.vocab_size;
        if vocab <= 2 {
            return Ok((0, 0.0));
        }
        let row = h_last.reshape((1, self.cfg.hidden_size)).map_err(err)?;
        let logits = match &self.head {
            Some(head) => head.forward(&row),
            None => self.embed.project_logits(&row),
        }
        .and_then(|l| l.to_dtype(DType::F32))
        .and_then(|l| l.flatten_all())
        .and_then(|l| l.to_vec1::<f32>())
        .map_err(err)?;
        let valid = &logits[2..];
        let (mut best, mut best_val) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in valid.iter().enumerate() {
            if v > best_val {
                (best, best_val) = (i, v);
            }
        }
        let sum_exp: f32 = valid.iter().map(|&v| (v - best_val).exp()).sum();
        let prob = 1.0 / sum_exp;
        let id = u32::try_from(best + 2).map_err(|_| fail("vocabulary index overflow"))?;
        Ok((id, if prob.is_finite() { prob } else { 0.0 }))
    }
}

impl CausalLm for CandleLm {
    type PrefixCache = CandlePrefixCache;
    type BeamKv = CandleBeamKv;
    type Hidden = CandleHidden;

    fn load_file(cfg: &ModelConfig, st_path: &Path) -> Result<Self, NeuralError> {
        Self::from_weights(cfg, loader::load_weights(cfg, Source::File(st_path))?)
    }

    fn load_dir(cfg: &ModelConfig, model_dir: &Path) -> Result<Self, NeuralError> {
        Self::from_weights(cfg, loader::load_weights(cfg, Source::Dir(model_dir))?)
    }

    fn mount_lora(&mut self, spec: &LoraMountSpec) -> Result<(), NeuralError> {
        let block = loader::block_config(&self.cfg);
        let adapter = lora::load_adapter(spec, &self.cfg, &block, self.dtype, &self.device)?;
        // Re-mounting an id replaces it (and moves it to the end of the mount order). The stacks
        // are built before any block is touched, so a failure leaves the model as it was.
        let mut next: Vec<Adapter> = self
            .adapters
            .iter()
            .filter(|a| a.id != spec.id)
            .cloned()
            .collect();
        next.push(adapter);
        lora::restack(&next, &mut self.blocks)?;
        self.adapters = next;
        Ok(())
    }

    fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    fn lora_adapters(&self) -> impl ExactSizeIterator<Item = LoraAdapterInfo<'_>> {
        self.adapters.iter().map(|a| LoraAdapterInfo {
            id: &a.id,
            base_scale: a.base_scale,
            routing: a.routing,
        })
    }

    fn ensure_prefix_cached_with_scales(
        &self,
        prefix_ids: &[u32],
        lora_scales: &[f32],
        cache: &mut CandlePrefixCache,
    ) -> Result<(), NeuralError> {
        self.ensure_prefix(prefix_ids, lora_scales, cache)
    }

    fn score_candidates_with_closure(
        &self,
        cache: &CandlePrefixCache,
        cands: &[Vec<u32>],
        lora_scales: &[f32],
        closure_token_ids: &[u32],
        closure_weight: f32,
    ) -> Result<Vec<f32>, NeuralError> {
        self.score_candidates(cache, cands, lora_scales, closure_token_ids, closure_weight)
    }

    fn step_beams_gather_lps(
        &self,
        beam_parents: &[&CandleBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<(Vec<f32>, Vec<CandleBeamKv>), NeuralError> {
        self.step_beams(
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
            true,
        )
    }

    fn step_beams_gather_lps_no_kv(
        &self,
        beam_parents: &[&CandleBeamKv],
        step_tokens: &[u32],
        allowed_next_ids: &[u32],
        lora_scales: &[f32],
    ) -> Result<Vec<f32>, NeuralError> {
        self.step_beams(
            beam_parents,
            step_tokens,
            allowed_next_ids,
            lora_scales,
            false,
        )
        .map(|(lps, _)| lps)
    }

    fn forward_hidden_sequence(&self, tokens: &[u32]) -> Result<CandleHidden, NeuralError> {
        self.hidden_sequence(tokens, AttentionMask::Causal)
    }
}
