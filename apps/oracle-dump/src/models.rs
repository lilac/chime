//! Loads the real engine objects exactly as the product does
//! (`SafetensorsReranker::load_dir_with_loras`).

use std::{
    fs,
    path::{Path, PathBuf},
};

use anyhow::Result;
use chime_neural::{
    CompactVocab, EagleGhostHead, LoraMountSpec, LoraRouting, MlxTransformer, ModelConfig,
    SafetensorsReranker, SmartPunctHead,
};

use crate::util::X;

pub const CLOSURE_WEIGHT: f32 = 1.05; // lib.rs:226

pub struct Paths {
    pub model_dir: PathBuf,
    pub classics: PathBuf,
    pub tech: PathBuf,
    pub golden: PathBuf,
}

pub struct Models {
    pub paths: Paths,
    pub cfg: ModelConfig,
    /// base model, SNLM on (config.json `snlm_log_z`), no LoRA
    pub base: MlxTransformer,
    /// same weights, `snlm_log_z = None` (log-softmax gather path of step_beams)
    pub nosnlm: MlxTransformer,
    /// classics-poetry (classical) + tech-developer (developer), mounted in that order, scale 1.0
    pub lora: MlxTransformer,
    pub vocab: CompactVocab,
    pub vocab_tokens: Vec<String>,
    pub punct: SmartPunctHead,
    pub eagle: EagleGhostHead,
    pub closure_ids: Vec<u32>,
    /// the product object itself (loads its own copy of the model + the product's warm-up)
    pub reranker: SafetensorsReranker,
}

pub fn load_model(cfg: &ModelConfig, dir: &Path) -> Result<MlxTransformer> {
    MlxTransformer::load_safetensors_file(cfg, &dir.join("model.safetensors")).x()
}

pub fn mount_default_loras(m: &mut MlxTransformer, p: &Paths, which: &[&str]) -> Result<()> {
    for w in which {
        let spec = match *w {
            "classics" => LoraMountSpec {
                id: "classics-poetry".into(),
                path: p.classics.clone(),
                scale: 1.0,
                routing: LoraRouting::Classical,
            },
            "tech" => LoraMountSpec {
                id: "tech-developer".into(),
                path: p.tech.clone(),
                scale: 1.0,
                routing: LoraRouting::Developer,
            },
            other => anyhow::bail!("unknown cartridge {other}"),
        };
        m.mount_lora_safetensors(&spec).x()?;
    }
    Ok(())
}

pub fn mount_synth(m: &mut MlxTransformer, p: &Paths) -> Result<()> {
    m.mount_lora_safetensors(&LoraMountSpec {
        id: "synth-r4".into(),
        path: p.golden.join("synth_lora_r4.safetensors"),
        scale: 1.0,
        routing: LoraRouting::Always,
    })
    .x()
}

impl Models {
    pub fn load(paths: Paths) -> Result<Self> {
        let dir = paths.model_dir.clone();
        let cfg: ModelConfig = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let base = load_model(&cfg, &dir)?;
        let mut cfg_nosnlm = cfg.clone();
        cfg_nosnlm.snlm_log_z = None;
        let nosnlm = load_model(&cfg_nosnlm, &dir)?;
        let mut lora = load_model(&cfg, &dir)?;
        mount_default_loras(&mut lora, &paths, &["classics", "tech"])?;
        let vocab_tokens: Vec<String> = serde_json::from_slice(&fs::read(dir.join("vocab.json"))?)?;
        let vocab = CompactVocab::from_tokens(&vocab_tokens);
        let punct =
            SmartPunctHead::load_safetensors(&dir.join("smart_punct_head_fp16.safetensors")).x()?;
        let eagle = EagleGhostHead::load_dir(&dir, &cfg).x()?;
        let closure_ids: Vec<u32> = ["。", "，", "？", "！"]
            .into_iter()
            .filter_map(|p| vocab.token_id(p))
            .collect();
        let reranker = SafetensorsReranker::load_dir(&dir).x()?;
        Ok(Self {
            paths,
            cfg,
            base,
            nosnlm,
            lora,
            vocab,
            vocab_tokens,
            punct,
            eagle,
            closure_ids,
            reranker,
        })
    }

    pub fn d(&self) -> i32 {
        i32::try_from(self.cfg.hidden_size).unwrap_or(0)
    }

    pub fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
}
