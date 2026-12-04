//! A real Pinyin model assembled from kit parts (embedding, 12 `Qwen3Block`s, final norm, tied
//! head) with the prefix and beam-step entry points the engine needs: shared by the model-level
//! golden test and by the benchmark example (`#[path]`-included there).

#![allow(
    dead_code,
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_possible_truncation
)]

use chime_candle::{
    block::{BlockConfig, Qwen3Block, StepCtx},
    device::{DType, Device, Tensor, cast},
    embedding::Embedding,
    kv::{BeamKvHandle, KvArena, KvShape, RaggedStep},
    loader::{RawTensors, load_raw_tensors, take},
    norm::rms_norm,
    quant::QuantSpec,
    rope::RopeTables,
};

pub const LAYERS: usize = 12;
pub const CFG: BlockConfig = BlockConfig {
    hidden: 1024,
    n_heads: 16,
    n_kv_heads: 8,
    head_dim: 128,
    intermediate: 3072,
    rms_eps: 1e-6,
};

/// The Pinyin model made of kit parts.
pub struct Model {
    /// Host time of the last `step_beams` until its readback was requested (planning plus the
    /// encoding of every layer: the CPU side of the step).
    pub last_encode: std::cell::Cell<std::time::Duration>,
    pub embed: Embedding,
    pub blocks: Vec<Qwen3Block>,
    pub final_norm: Tensor,
    pub rope: RopeTables,
    pub log_z: f32,
    pub device: Device,
}

impl Model {
    pub fn load(dir: &std::path::Path, device: &Device) -> Self {
        let mut raw: RawTensors =
            load_raw_tensors(&dir.join("model.safetensors"), device).expect("model");
        let embed = Embedding::load(&mut raw, "model.embed_tokens", Some(QuantSpec::new(8, 64)))
            .expect("embed");
        let final_norm = take(&mut raw, "model.norm.weight").expect("norm");
        let blocks = (0..LAYERS)
            .map(|i| {
                Qwen3Block::load(
                    &mut raw,
                    &format!("model.layers.{i}"),
                    CFG,
                    Some(QuantSpec::new(4, 64)),
                )
                .expect("block")
            })
            .collect();
        let config: serde_json::Value =
            serde_json::from_slice(&std::fs::read(dir.join("config.json")).expect("config"))
                .expect("json");
        Self {
            last_encode: std::cell::Cell::new(std::time::Duration::ZERO),
            embed,
            blocks,
            final_norm,
            rope: RopeTables::new(128, 1e6, 1024, device).expect("rope"),
            log_z: config["snlm_log_z"].as_f64().expect("snlm_log_z") as f32,
            device: device.clone(),
        }
    }

    pub fn shape() -> KvShape {
        KvShape {
            layers: LAYERS,
            n_kv: 8,
            head_dim: 128,
            dtype: DType::F16,
        }
    }

    /// Prefills `tokens` in one chunk; returns the embeddings, the residual stream after every
    /// layer and the arena (the prefix cache).
    pub fn prefill(&self, tokens: &[u32]) -> (Tensor, Vec<Tensor>, KvArena) {
        let mut arena =
            KvArena::new(Self::shape(), tokens.len() + 192, &self.device).expect("arena");
        let step = arena.begin(tokens.len()).expect("begin");
        let pos = self.rope.offset(0, 1).expect("pos");
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let emb = self
            .embed
            .lookup_batch(tokens, 1, tokens.len())
            .expect("embed");
        let mut h = emb.clone();
        let mut residuals = Vec::new();
        for (l, block) in self.blocks.iter().enumerate() {
            h = block
                .forward_layer(&h, &ctx, step.layer(l, CFG.attn_scale()))
                .expect("block");
            residuals.push(h.clone());
        }
        arena.commit(step).expect("commit");
        (emb, residuals, arena)
    }

    /// Appends `tokens` to `arena` (one chunk through the layer handles of a [`CachedStep`]) and
    /// returns the residual stream after the last layer, `[1, tokens.len(), hidden]`.
    pub fn extend(&self, arena: &mut KvArena, tokens: &[u32]) -> Tensor {
        let start = arena.offset();
        let step = arena.begin(tokens.len()).expect("begin");
        let pos = self.rope.offset(start, 1).expect("pos");
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let mut h = self
            .embed
            .lookup_batch(tokens, 1, tokens.len())
            .expect("embed");
        for (l, block) in self.blocks.iter().enumerate() {
            h = block
                .forward_layer(&h, &ctx, step.layer(l, CFG.attn_scale()))
                .expect("block");
        }
        arena.commit(step).expect("commit");
        h
    }

    /// Exact log-probabilities after a final-normed hidden row `[rows, d]`: `[rows, vocab]` f32.
    pub fn exact(&self, normed: &Tensor) -> Vec<f32> {
        host_f32(&self.embed.log_probs(normed).expect("log_probs"))
    }
}

/// The default Pinyin pack location relative to `CHIME_MODELS`.
pub const PINYIN_PACK: &str = "base/neural";

impl Model {
    /// One beam step from `parents` with the next `tokens`: returns `(scores [B, M] on the host,
    /// children)`; the SNLM head over `allowed` (`rows_dot - snlm_log_z`).
    pub fn step_beams(
        &self,
        parents: &[&BeamKvHandle],
        tokens: &[u32],
        allowed: &[u32],
        keep: bool,
    ) -> (Vec<f32>, Vec<BeamKvHandle>) {
        let started = std::time::Instant::now();
        let b = parents.len();
        let step = RaggedStep::beams(parents).expect("plan");
        let pos = self.rope.positions(step.positions()).expect("positions");
        let ctx = StepCtx {
            rope: &self.rope,
            positions: &pos,
            lora_scales: &[],
        };
        let mut h = self.embed.lookup_batch(tokens, b, 1).expect("embed");
        for (l, block) in self.blocks.iter().enumerate() {
            h = block
                .forward_layer(&h, &ctx, step.layer(l, CFG.attn_scale()))
                .expect("block");
        }
        let normed = rms_norm(&h, &self.final_norm, 1e-6)
            .expect("norm")
            .reshape((b, CFG.hidden))
            .expect("rows");
        // `cast`, not `to_dtype`: `allowed` may be empty and a cast of an empty tensor panics on
        // Metal.
        let dots = cast(
            &self.embed.rows_dot(&normed, allowed).expect("rows_dot"),
            DType::F32,
        )
        .expect("f32");
        self.last_encode.set(started.elapsed());
        let scores: Vec<f32> = dots
            .flatten_all()
            .expect("flat")
            .to_vec1::<f32>()
            .expect("readback")
            .iter()
            .map(|d| d - self.log_z)
            .collect();
        (scores, step.finish(keep).expect("finish"))
    }
}

/// The values of a tensor on the host as f32.
fn host_f32(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .expect("readback")
}
