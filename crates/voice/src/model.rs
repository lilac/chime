//! MLX (Apple Silicon Metal / Accelerate) implementation of the ASR device seam
//! ([`AsrDevice`]) for `Qwen3-ASR-0.6B` powered by `mlx-rs 0.34`.
//!
//! This is the former `Qwen3AsrEngine` with its policy layer (prompts, retry/recovery,
//! `LocalAgreement-2`, version provenance) moved to the backend-generic `engine.rs`, and its pure
//! speculative-decoding policy moved to `spec_decode.rs`. Every tensor op below is unchanged.
//!
//! Supports arbitrary per-component MLX affine quantization (`4`/`8`/`16`-bit, `group_size=64`)
//! matching the packs produced by `tools/quantize_qwen3_asr.py`.

use std::{collections::HashMap, fs, path::Path};

use chime_mlx::{
    ChunkedKvCache as KvCache, EagleBackboneShape, EagleDraftHead, EagleKvState, Embedding, Linear,
    LoraOverlay, QuantConfig, eval_batch, take_tensor,
};
use mlx_rs::{
    Array, Dtype,
    fast::{
        ScaledDotProductAttentionMask, layer_norm, rms_norm, rope, scaled_dot_product_attention,
    },
    nn::{gelu, silu},
    ops::{
        concatenate, conv2d,
        indexing::{TryIndexOp, argmax_axis},
        pad, stack,
    },
    transforms::{async_eval, eval},
};

use crate::{
    VoiceError,
    backend::{AsrDevice, AsrLoadInfo, AudioCache, DecodeOut},
    mel_mlx::WhisperMelExtractor,
    model_config::{LoraAdapterConfig, PreviewCancel, VoiceModelConfig, parse_lora_tensor_key},
    spec_decode::{
        MAX_SPEC_DRAFT, PreviewVerifyDrafter, PromptLookupDrafter, SpecVerifyOutcome,
        SpeculativeDrafter, detect_repetition_loop, feat_out_len, pack_spec_verify_ids,
    },
};

/// Linear projection backed by shared [`chime_mlx::Linear`] plus optional bias and static FP16
/// `LoRA` overlays.
#[derive(Debug)]
struct LinearWeight {
    inner: Linear,
    bias: Option<Array>,
    loras: Vec<LoraOverlay>,
}

impl LinearWeight {
    fn load(
        raw: &mut HashMap<String, Array>,
        lora_map: &mut HashMap<String, Vec<LoraOverlay>>,
        prefix: &str,
        group_size: i32,
        quant_bits: i32,
    ) -> Result<Self, VoiceError> {
        let qcfg = Some(QuantConfig {
            group_size,
            bits: quant_bits,
        });
        let inner = Linear::load(raw, prefix, qcfg)?;
        let bias = raw.remove(&format!("{prefix}.bias"));
        let loras = lora_map.remove(prefix).unwrap_or_default();
        Ok(Self { inner, bias, loras })
    }

    fn forward(&self, x: &Array) -> Result<Array, VoiceError> {
        Ok(self
            .inner
            .forward_with_bias_and_loras(x, self.bias.as_ref(), &self.loras)?)
    }
}

type LoraOverlayMap = HashMap<String, Vec<LoraOverlay>>;

/// Loads all optional external `LoRA` overlays for a voice pack (`dir/lora.safetensors` plus any
/// sorted `dir/adapters/*.safetensors`, e.g. accent packs, domain packs, and personal on-device
/// MLX `LoRA`) without modifying the base quantized `model.safetensors`.
#[allow(clippy::too_many_lines)]
fn load_lora_overlays(dir: &Path) -> Result<(LoraOverlayMap, Vec<String>), VoiceError> {
    let mut adapter_files: Vec<std::path::PathBuf> = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        adapter_files.push(single);
    }
    let adapters_dir = dir.join("adapters");
    if adapters_dir.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters_dir)
    {
        let mut found: Vec<std::path::PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        adapter_files.extend(found);
    }
    if adapter_files.is_empty() {
        return Ok((HashMap::new(), Vec::new()));
    }

    let mut overlays: HashMap<String, Vec<LoraOverlay>> = HashMap::new();
    let mut loaded_names: Vec<String> = Vec::new();
    for path in adapter_files {
        let cfg_path = path.with_extension("json");
        let fallback_cfg = dir.join("lora_config.json");
        let cfg: LoraAdapterConfig = if cfg_path.is_file() {
            fs::read_to_string(&cfg_path)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else if fallback_cfg.is_file() {
            fs::read_to_string(&fallback_cfg)
                .ok()
                .and_then(|s| serde_json::from_str(&s).ok())
                .unwrap_or_default()
        } else {
            LoraAdapterConfig::default()
        };

        let tensors = Array::load_safetensors(&path)
            .map_err(|e| VoiceError::Mlx(format!("failed loading LoRA {}: {e}", path.display())))?;
        let mut pairs: HashMap<String, (Option<Array>, Option<Array>)> = HashMap::new();
        for (k, v) in tensors {
            if let Some((prefix, is_b)) = parse_lora_tensor_key(&k) {
                let entry = pairs.entry(prefix).or_insert((None, None));
                if is_b {
                    entry.1 = Some(v);
                } else {
                    entry.0 = Some(v);
                }
            }
        }
        let mut adapter_attached = false;
        for (prefix, (a_opt, b_opt)) in pairs {
            if let (Some(a), Some(b)) = (a_opt, b_opt) {
                let rank = a.shape().first().copied().unwrap_or(1).max(1);
                #[allow(clippy::cast_precision_loss)]
                let scale = cfg.scale.unwrap_or_else(|| match (cfg.alpha, cfg.rank) {
                    (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
                    (Some(alpha), None) => alpha / (rank as f32),
                    _ => 1.0,
                });
                let a_t = a
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora A cast failed: {e}")))?
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora A transpose failed: {e}")))?;
                let b_f16 = b
                    .as_dtype(Dtype::Float16)
                    .map_err(|e| VoiceError::Mlx(format!("lora B cast failed: {e}")))?;
                let b_scaled = if (scale - 1.0).abs() > 1e-6 {
                    let s_arr = Array::from_f32(scale)
                        .as_dtype(Dtype::Float16)
                        .map_err(|e| VoiceError::Mlx(format!("lora scale cast failed: {e}")))?;
                    b_f16
                        .multiply(&s_arr)
                        .map_err(|e| VoiceError::Mlx(format!("lora B scale failed: {e}")))?
                } else {
                    b_f16
                };
                let b_t_scaled = b_scaled
                    .transpose_axes(&[1, 0])
                    .map_err(|e| VoiceError::Mlx(format!("lora B transpose failed: {e}")))?;
                overlays
                    .entry(prefix)
                    .or_default()
                    .push(LoraOverlay { a_t, b_t_scaled });
                adapter_attached = true;
            }
        }
        if adapter_attached {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_string();
            loaded_names.push(name);
        }
    }
    // Single batched Metal eval across all loaded LoRA overlays (eliminates ~200 serial barriers!).
    let mut lora_arrays: Vec<&Array> = Vec::new();
    for list in overlays.values() {
        for ov in list {
            lora_arrays.push(&ov.a_t);
            lora_arrays.push(&ov.b_t_scaled);
        }
    }
    eval_batch(&lora_arrays)?;
    Ok((overlays, loaded_names))
}

#[derive(Debug)]
struct AudioLayer {
    attn_ln_w: Array,
    attn_ln_b: Array,
    q_proj: LinearWeight,
    k_proj: LinearWeight,
    v_proj: LinearWeight,
    out_proj: LinearWeight,
    final_ln_w: Array,
    final_ln_b: Array,
    fc1: LinearWeight,
    fc2: LinearWeight,
}

#[derive(Debug)]
struct DecoderLayer {
    input_ln: Array,
    /// Fused `[q_dim + kv_dim + kv_dim, hidden]` base projection (saves 2 Metal GEMMs/layer).
    qkv_proj: Linear,
    q_loras: Vec<LoraOverlay>,
    k_loras: Vec<LoraOverlay>,
    v_loras: Vec<LoraOverlay>,
    o_proj: LinearWeight,
    q_norm: Array,
    k_norm: Array,
    post_ln: Array,
    /// Fused `[2 * intermediate_size, hidden]` `SwiGLU` projection (saves 1 Metal GEMM/layer).
    gate_up_proj: Linear,
    gate_loras: Vec<LoraOverlay>,
    up_loras: Vec<LoraOverlay>,
    down_proj: LinearWeight,
}

/// Device-side per-utterance cache of finalized `AuT` windows (the MLX half of the former
/// `StreamCache`).
#[derive(Debug, Default)]
#[allow(clippy::struct_field_names)]
pub struct MlxAudioCache {
    cached_full_windows: usize,
    cached_mel_max: f32,
    cached_window_feats: Option<Array>,
}

impl AudioCache for MlxAudioCache {
    fn reset(&mut self) {
        self.cached_full_windows = 0;
        self.cached_mel_max = 0.0;
        self.cached_window_feats = None;
    }
}

/// MLX `Qwen3-ASR-0.6B` device: Mel + `AuT` Encoder + Qwen3 Decoder (+ `EAGLE` drafter + `LoRA`).
#[derive(Debug)]
pub struct MlxAsrDevice {
    cfg: VoiceModelConfig,
    mel: WhisperMelExtractor,
    conv_w: [Array; 3],
    conv_b: [Array; 3],
    conv_out: LinearWeight,
    pos_emb: Array, // [max_source_positions, d_model] f16
    audio_layers: Vec<AudioLayer>,
    ln_post_w: Array,
    ln_post_b: Array,
    proj1: LinearWeight,
    proj2: LinearWeight,
    embed: Embedding,
    decoder_layers: Vec<DecoderLayer>,
    final_norm: Array,
    eagle: Option<EagleDraftHead>,
}

impl MlxAsrDevice {
    /// Loads the MLX tensors of a quantized voice pack (`cfg` was parsed by the shared engine).
    #[allow(clippy::too_many_lines)]
    fn load_device(dir: &Path, cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError> {
        let st_path = dir.join("model.safetensors");
        let mel = WhisperMelExtractor::new()?;

        let mut raw = Array::load_safetensors(&st_path)
            .map_err(|e| VoiceError::Mlx(format!("MLX load_safetensors failed: {e}")))?;
        let (mut lora_map, lora_names) = load_lora_overlays(dir)?;

        let gs = cfg.quantization.group_size;
        let abits = cfg.quantization.audio_bits;
        let ebits = cfg.quantization.embed_bits;
        let dbits = cfg.quantization.decoder_bits;

        let conv_w = [
            take_tensor(&mut raw, "audio_tower.conv2d1.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.weight")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.weight")?,
        ];
        let conv_b = [
            take_tensor(&mut raw, "audio_tower.conv2d1.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d2.bias")?,
            take_tensor(&mut raw, "audio_tower.conv2d3.bias")?,
        ];
        let conv_out =
            LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.conv_out", gs, abits)?;

        let mut audio_layers = Vec::with_capacity(cfg.audio.encoder_layers);
        for i in 0..cfg.audio.encoder_layers {
            let p = format!("audio_tower.layers.{i}");
            audio_layers.push(AudioLayer {
                attn_ln_w: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.weight"))?,
                attn_ln_b: take_tensor(&mut raw, &format!("{p}.self_attn_layer_norm.bias"))?,
                q_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.q_proj"),
                    gs,
                    abits,
                )?,
                k_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.k_proj"),
                    gs,
                    abits,
                )?,
                v_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.v_proj"),
                    gs,
                    abits,
                )?,
                out_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.out_proj"),
                    gs,
                    abits,
                )?,
                final_ln_w: take_tensor(&mut raw, &format!("{p}.final_layer_norm.weight"))?,
                final_ln_b: take_tensor(&mut raw, &format!("{p}.final_layer_norm.bias"))?,
                fc1: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc1"), gs, abits)?,
                fc2: LinearWeight::load(&mut raw, &mut lora_map, &format!("{p}.fc2"), gs, abits)?,
            });
        }

        let ln_post_w = take_tensor(&mut raw, "audio_tower.ln_post.weight")?;
        let ln_post_b = take_tensor(&mut raw, "audio_tower.ln_post.bias")?;
        let proj1 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj1", gs, 16)?;
        let proj2 = LinearWeight::load(&mut raw, &mut lora_map, "audio_tower.proj2", gs, 16)?;

        let embed = Embedding::load(
            &mut raw,
            "model.embed_tokens",
            Some(QuantConfig {
                group_size: gs,
                bits: ebits,
            }),
        )?;

        let dec_qcfg = Some(QuantConfig {
            group_size: gs,
            bits: dbits,
        });
        let mut decoder_layers = Vec::with_capacity(cfg.text.num_hidden_layers);
        for i in 0..cfg.text.num_hidden_layers {
            let p = format!("model.layers.{i}");
            let q_p = format!("{p}.self_attn.q_proj");
            let k_p = format!("{p}.self_attn.k_proj");
            let v_p = format!("{p}.self_attn.v_proj");
            let gate_p = format!("{p}.mlp.gate_proj");
            let up_p = format!("{p}.mlp.up_proj");
            let q_lin = Linear::load(&mut raw, &q_p, dec_qcfg)?;
            let k_lin = Linear::load(&mut raw, &k_p, dec_qcfg)?;
            let v_lin = Linear::load(&mut raw, &v_p, dec_qcfg)?;
            let qkv_proj = Linear::concat_outputs_lazy(&[&q_lin, &k_lin, &v_lin])?;
            let gate_lin = Linear::load(&mut raw, &gate_p, dec_qcfg)?;
            let up_lin = Linear::load(&mut raw, &up_p, dec_qcfg)?;
            let gate_up_proj = Linear::concat_outputs_lazy(&[&gate_lin, &up_lin])?;
            decoder_layers.push(DecoderLayer {
                input_ln: take_tensor(&mut raw, &format!("{p}.input_layernorm.weight"))?,
                qkv_proj,
                q_loras: lora_map.remove(&q_p).unwrap_or_default(),
                k_loras: lora_map.remove(&k_p).unwrap_or_default(),
                v_loras: lora_map.remove(&v_p).unwrap_or_default(),
                o_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.self_attn.o_proj"),
                    gs,
                    dbits,
                )?,
                q_norm: take_tensor(&mut raw, &format!("{p}.self_attn.q_norm.weight"))?,
                k_norm: take_tensor(&mut raw, &format!("{p}.self_attn.k_norm.weight"))?,
                post_ln: take_tensor(&mut raw, &format!("{p}.post_attention_layernorm.weight"))?,
                gate_up_proj,
                gate_loras: lora_map.remove(&gate_p).unwrap_or_default(),
                up_loras: lora_map.remove(&up_p).unwrap_or_default(),
                down_proj: LinearWeight::load(
                    &mut raw,
                    &mut lora_map,
                    &format!("{p}.mlp.down_proj"),
                    gs,
                    dbits,
                )?,
            });
        }
        // Single batched Metal eval materializes all fused QKV + GateUp tensors across 28 layers!
        let mut fused_arrays: Vec<&Array> = Vec::with_capacity(decoder_layers.len() * 6);
        for layer in &decoder_layers {
            layer.qkv_proj.collect_arrays(&mut fused_arrays);
            layer.gate_up_proj.collect_arrays(&mut fused_arrays);
        }
        eval_batch(&fused_arrays)?;
        let final_norm = take_tensor(&mut raw, "model.norm.weight")?;

        let pos_emb = build_sinusoidal_pos_emb(cfg.audio.max_source_positions, cfg.audio.d_model)?;

        let eagle = load_optional_eagle_draft(dir, cfg)?;
        let has_eagle = eagle.is_some();

        Ok((
            Self {
                cfg: cfg.clone(),
                mel,
                conv_w,
                conv_b,
                conv_out,
                pos_emb,
                audio_layers,
                ln_post_w,
                ln_post_b,
                proj1,
                proj2,
                embed,
                decoder_layers,
                final_norm,
                eagle,
            },
            AsrLoadInfo {
                lora_names,
                has_eagle,
            },
        ))
    }

    fn encode_audio_cached_impl(
        &self,
        mel: &Array,
        mel_max: f32,
        cache: &mut MlxAudioCache,
    ) -> Result<Array, VoiceError> {
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        let win_mel = self.cfg.audio.n_window_infer;
        let chunk_size = self.cfg.audio.n_window * 2;
        let win_cnn = feat_out_len(chunk_size) * (win_mel / chunk_size).max(1);
        let completed_windows = feat_len.saturating_sub(2) / win_mel;

        if completed_windows == 0 {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
            return self.encode_audio(mel);
        }

        if cache.cached_full_windows > completed_windows
            || (cache.cached_full_windows > 0 && (mel_max - cache.cached_mel_max).abs() > 0.05)
        {
            cache.cached_full_windows = 0;
            cache.cached_window_feats = None;
        }

        if cache.cached_full_windows > 0
            && let Some(cached_feats) = cache.cached_window_feats.as_ref()
        {
            let start_mel = cache.cached_full_windows * win_mel;
            if start_mel < feat_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let tail_mel = mel
                    .try_index((.., (start_mel as i32)..))
                    .map_err(|e| VoiceError::Mlx(format!("tail mel slice failed: {e}")))?;
                let tail_feats = self.encode_audio(&tail_mel)?;
                let full_feats = concatenate(&[cached_feats, &tail_feats], 0).map_err(|e| {
                    VoiceError::Mlx(format!("concat cached audio feats failed: {e}"))
                })?;
                if completed_windows > cache.cached_full_windows {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let keep_rows = (completed_windows * win_cnn) as i32;
                    let prefix = full_feats
                        .try_index((..keep_rows, ..))
                        .map_err(|e| VoiceError::Mlx(format!("slice cached prefix failed: {e}")))?;
                    eval([&prefix])
                        .map_err(|e| VoiceError::Mlx(format!("eval cached prefix failed: {e}")))?;
                    cache.cached_window_feats = Some(prefix);
                    cache.cached_full_windows = completed_windows;
                    cache.cached_mel_max = mel_max;
                }
                return Ok(full_feats);
            }
            return Ok(cached_feats.clone());
        }

        let full_feats = self.encode_audio(mel)?;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let keep_rows = (completed_windows * win_cnn) as i32;
        if full_feats.shape()[0] >= keep_rows {
            let prefix = full_feats
                .try_index((..keep_rows, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice initial cached prefix failed: {e}")))?;
            eval([&prefix])
                .map_err(|e| VoiceError::Mlx(format!("eval initial cached prefix failed: {e}")))?;
            cache.cached_window_feats = Some(prefix);
            cache.cached_full_windows = completed_windows;
            cache.cached_mel_max = mel_max;
        }
        Ok(full_feats)
    }

    fn run_audio_encoder_block(
        &self,
        input: &Array,
        mask: Option<&Array>,
    ) -> Result<Array, VoiceError> {
        let shape = input.shape();
        let (batch_i32, seq_i32, d_model_i32) = (shape[0], shape[1], shape[2]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads_i32 = self.cfg.audio.encoder_attention_heads as i32;
        let head_dim_i32 = d_model_i32 / n_heads_i32;
        #[allow(clippy::cast_precision_loss)]
        let attn_scale = (head_dim_i32 as f32).powf(-0.5);

        let mut h = input.clone();
        for layer in &self.audio_layers {
            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.attn_ln_w), Some(&layer.attn_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio attn layernorm failed: {e}")))?;
            let q = layer
                .q_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio q reshape failed: {e}")))?;
            let k = layer
                .k_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio k reshape failed: {e}")))?;
            let v = layer
                .v_proj
                .forward(&hn)?
                .reshape(&[batch_i32, seq_i32, n_heads_i32, head_dim_i32])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("audio v reshape failed: {e}")))?;

            let attn = scaled_dot_product_attention(
                &q,
                &k,
                &v,
                attn_scale,
                mask.map(ScaledDotProductAttentionMask::Array),
                None,
            )
            .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
            .and_then(|a| a.reshape(&[batch_i32, seq_i32, d_model_i32]))
            .map_err(|e| VoiceError::Mlx(format!("audio sdpa failed: {e}")))?;
            let attn_out = layer.out_proj.forward(&attn)?;
            h = res
                .add(&attn_out)
                .map_err(|e| VoiceError::Mlx(format!("audio attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = layer_norm(&h, Some(&layer.final_ln_w), Some(&layer.final_ln_b), 1e-5)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn layernorm failed: {e}")))?;
            let ff1 = gelu(layer.fc1.forward(&hn)?)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn gelu failed: {e}")))?;
            let ff2 = layer.fc2.forward(&ff1)?;
            h = res
                .add(&ff2)
                .map_err(|e| VoiceError::Mlx(format!("audio ffn residual failed: {e}")))?;
        }

        let h2d = h
            .reshape(&[batch_i32 * seq_i32, d_model_i32])
            .map_err(|e| VoiceError::Mlx(format!("audio unbatch failed: {e}")))?;
        let post = layer_norm(&h2d, Some(&self.ln_post_w), Some(&self.ln_post_b), 1e-5)
            .map_err(|e| VoiceError::Mlx(format!("audio ln_post failed: {e}")))?;
        let p1 = gelu(self.proj1.forward(&post)?)
            .map_err(|e| VoiceError::Mlx(format!("audio proj1 gelu failed: {e}")))?;
        self.proj2.forward(&p1)
    }

    #[allow(clippy::too_many_lines, clippy::many_single_char_names)]
    fn encode_audio(&self, mel: &Array) -> Result<Array, VoiceError> {
        // mel shape: [128, T]
        let feat_len = usize::try_from(mel.shape()[1]).unwrap_or(0);
        if feat_len == 0 {
            return Err(VoiceError::Mlx("empty mel spectrogram".into()));
        }
        let chunk_size = self.cfg.audio.n_window * 2; // 100
        let num_chunks = feat_len.div_ceil(chunk_size);
        let max_chunk_len = if num_chunks > 1 { chunk_size } else { feat_len };

        let mut chunk_lens = Vec::with_capacity(num_chunks);
        let mut padded_chunks = Vec::with_capacity(num_chunks);
        for j in 0..num_chunks {
            let start = j * chunk_size;
            let end = (start + chunk_size).min(feat_len);
            let clen = end - start;
            chunk_lens.push(clen);
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mut slice = mel
                .try_index((.., (start as i32)..(end as i32)))
                .map_err(|e| VoiceError::Mlx(format!("mel chunk slice failed: {e}")))?;
            if clen < max_chunk_len {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let pad_right = (max_chunk_len - clen) as i32;
                let widths: &[(i32, i32)] = &[(0, 0), (0, pad_right)];
                slice = pad(&slice, widths, None, None)
                    .map_err(|e| VoiceError::Mlx(format!("mel chunk pad failed: {e}")))?;
            }
            padded_chunks.push(slice);
        }

        let chunk_refs: Vec<&Array> = padded_chunks.iter().collect();
        let stacked = stack(&chunk_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("stack mel chunks failed: {e}")))?;
        let s = stacked.shape();
        let mut x = stacked
            .reshape(&[s[0], s[1], s[2], 1])
            .and_then(|a| a.as_dtype(Dtype::Float16))
            .map_err(|e| VoiceError::Mlx(format!("mel reshape/cast failed: {e}")))?;

        for ci in 0..3 {
            x = conv2d(&x, &self.conv_w[ci], Some((2, 2)), Some((1, 1)), None, None)
                .and_then(|a| a.add(&self.conv_b[ci]))
                .and_then(|a| gelu(&a))
                .map_err(|e| VoiceError::Mlx(format!("audio conv2d{} failed: {e}", ci + 1)))?;
        }

        let xs = x.shape();
        let (b, f, t, c) = (xs[0], xs[1], xs[2], xs[3]);
        x = x
            .transpose_axes(&[0, 2, 3, 1])
            .and_then(|a| a.reshape(&[b, t, c * f]))
            .map_err(|e| VoiceError::Mlx(format!("audio conv reshape failed: {e}")))?;
        x = self.conv_out.forward(&x)?;

        let pe_slice = self
            .pos_emb
            .try_index((..t, ..))
            .and_then(|a| a.reshape(&[1, t, a.shape()[1]]))
            .map_err(|e| VoiceError::Mlx(format!("pos_emb slice failed: {e}")))?;
        x = x
            .add(&pe_slice)
            .map_err(|e| VoiceError::Mlx(format!("pos_emb add failed: {e}")))?;

        let valid_lens: Vec<usize> = chunk_lens.iter().map(|&cl| feat_out_len(cl)).collect();
        let mut hidden_parts = Vec::with_capacity(valid_lens.len());
        for (idx, &vlen) in valid_lens.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let part = x
                .try_index((idx as i32, ..(vlen as i32), ..))
                .map_err(|e| VoiceError::Mlx(format!("slice valid cnn frames failed: {e}")))?;
            hidden_parts.push(part);
        }
        let part_refs: Vec<&Array> = hidden_parts.iter().collect();
        let hidden = concatenate(&part_refs, 0)
            .map_err(|e| VoiceError::Mlx(format!("concat valid cnn frames failed: {e}")))?;

        let seq_len = usize::try_from(hidden.shape()[0]).unwrap_or(0);
        let max_len_cnn = valid_lens.iter().copied().max().unwrap_or(1);
        let win_cnn = max_len_cnn * (self.cfg.audio.n_window_infer / chunk_size).max(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let d_model_i32 = self.cfg.audio.d_model as i32;

        // Every AuT attention window (`win_cnn` = 104 frames = 8.0 s) is strictly block-diagonal
        // with zero cross-window interaction. Batching ALL windows into a single `[n_win, win_cnn,
        // d_model]` pass reads the 18-layer weights from unified RAM once instead of twice, with a
        // tiny `[n_win, 1, 1, win_cnn]` key mask only when the final window is padded.
        if seq_len <= win_cnn {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let batched = hidden
                .reshape(&[1, seq_len as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio single-window reshape failed: {e}")))?;
            return self.run_audio_encoder_block(&batched, None);
        }

        let n_win = seq_len.div_ceil(win_cnn);
        let padded_len = n_win * win_cnn;
        let pad_frames = padded_len - seq_len;

        let (batched, key_mask) = if pad_frames == 0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = hidden
                .reshape(&[n_win as i32, win_cnn as i32, d_model_i32])
                .map_err(|e| VoiceError::Mlx(format!("audio windows reshape failed: {e}")))?;
            (b, None)
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let widths: &[(i32, i32)] = &[(0, pad_frames as i32), (0, 0)];
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let b = pad(&hidden, widths, None, None)
                .and_then(|a| a.reshape(&[n_win as i32, win_cnn as i32, d_model_i32]))
                .map_err(|e| VoiceError::Mlx(format!("audio windows pad failed: {e}")))?;

            let mut mask_data = vec![0.0_f32; n_win * win_cnn];
            let valid_tail = win_cnn - pad_frames;
            let tail_off = (n_win - 1) * win_cnn;
            for c in valid_tail..win_cnn {
                mask_data[tail_off + c] = -1e4;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let mask_arr = Array::from_slice(&mask_data, &[n_win as i32, 1, 1, win_cnn as i32])
                .as_dtype(Dtype::Float16)
                .map_err(|e| VoiceError::Mlx(format!("audio key mask cast failed: {e}")))?;
            (b, Some(mask_arr))
        };

        let out = self.run_audio_encoder_block(&batched, key_mask.as_ref())?;
        if pad_frames == 0 {
            return Ok(out);
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        out.try_index((..(seq_len as i32), ..))
            .map_err(|e| VoiceError::Mlx(format!("audio trim padded frames failed: {e}")))
    }

    #[allow(clippy::too_many_lines, clippy::too_many_arguments)]
    fn decode_greedy_with_prefix_inner(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<(Vec<i32>, bool, bool), VoiceError> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p_arr = Array::from_slice(prefix_ids, &[prefix_ids.len() as i32]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let s_arr = Array::from_slice(suffix_ids, &[suffix_ids.len() as i32]);

        let p_emb = self.embed.lookup_ids(&p_arr)?;
        let s_emb = self.embed.lookup_ids(&s_arr)?;
        let af = audio_feats
            .as_dtype(p_emb.dtype())
            .map_err(|e| VoiceError::Mlx(format!("audio_feats cast failed: {e}")))?;
        let combined = if forced_prefix.is_empty() {
            concatenate(&[&p_emb, &af, &s_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat prompt embeds failed: {e}")))?
        } else {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            let f_arr = Array::from_slice(forced_prefix, &[forced_prefix.len() as i32]);
            let f_emb = self.embed.lookup_ids(&f_arr)?;
            concatenate(&[&p_emb, &af, &s_emb, &f_emb], 0)
                .map_err(|e| VoiceError::Mlx(format!("concat forced prompt embeds failed: {e}")))?
        };
        let cs = combined.shape();
        let x = combined
            .reshape(&[1, cs[0], cs[1]])
            .map_err(|e| VoiceError::Mlx(format!("prompt batch reshape failed: {e}")))?;
        self.decode_greedy_from_embeds_inner(&x, forced_prefix, verify_draft, max_tokens, cancel)
    }

    fn decode_greedy_from_embeds(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let (ids, hit_loop, _) =
            self.decode_greedy_from_embeds_inner(x, forced_prefix, &[], max_tokens, None)?;
        Ok((ids, hit_loop))
    }

    fn decode_greedy_from_embeds_inner(
        &self,
        x: &Array,
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<(Vec<i32>, bool, bool), VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok((Vec::new(), false, true));
        }
        let n_layers = self.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        let total_cap = forced_prefix.len().saturating_add(max_tokens);
        let mut out_ids = Vec::with_capacity(forced_prefix.len() + max_tokens.min(256));
        out_ids.extend_from_slice(forced_prefix);
        let mut hit_repetition_loop = false;

        // Prefill (including any agreed stable prefix tokens) and obtain token 0.
        let use_eagle = verify_draft.is_empty() && self.eagle.is_some();
        let (mut cur_tok, prefill_normed_h) = if use_eagle {
            let (tok, normed_h) = self.decoder_prefill_with_hidden(x, &mut caches, &mut offset)?;
            (tok, Some(normed_h))
        } else {
            (self.decoder_step(x, &mut caches, &mut offset)?, None)
        };

        // 1. Zero-loss speculative verification via unified `SpeculativeDrafter` trait:
        //    - Final flush with preview (`!verify_draft.is_empty()`): `PreviewVerifyDrafter`.
        //    - Pass 1 with mounted v0.24 `EAGLE-3 2L` draft head: `EagleVoiceDrafter` (`K = 4`).
        if !verify_draft.is_empty() && out_ids.len() < total_cap {
            let mut drafter = PreviewVerifyDrafter::new(verify_draft);
            let next_tok = cur_tok.item_cast::<i32>();
            let outcome = self.run_speculative_verify_loop(
                &mut drafter,
                next_tok,
                &mut out_ids,
                total_cap,
                &mut caches,
                &mut offset,
                cancel,
            )?;
            hit_repetition_loop |= outcome.hit_repetition_loop;
            if outcome.cancelled {
                return Ok((Vec::new(), false, true));
            }
            if outcome.stopped
                || out_ids.len() >= total_cap
                || self.cfg.eos_token_ids.contains(&outcome.next_tok)
            {
                return Ok((out_ids, hit_repetition_loop, false));
            }
            cur_tok = Array::from_int(outcome.next_tok);
        } else if let (Some(eagle), Some(normed_prefill)) = (self.eagle.as_ref(), prefill_normed_h)
            && out_ids.len() < total_cap
        {
            let next_tok = cur_tok.item_cast::<i32>();
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok((out_ids, false, false));
            }
            let mut drafter = EagleVoiceDrafter::new(self, eagle, normed_prefill, x, next_tok)?;
            let outcome = self.run_speculative_verify_loop(
                &mut drafter,
                next_tok,
                &mut out_ids,
                total_cap,
                &mut caches,
                &mut offset,
                cancel,
            )?;
            return Ok((out_ids, outcome.hit_repetition_loop, outcome.cancelled));
        } else {
            async_eval([&cur_tok])
                .map_err(|e| VoiceError::Mlx(format!("prefill async_eval failed: {e}")))?;
        }

        // 2. Double-buffered async pipelining for remaining tail tokens: enqueue step `t+1`
        // directly from the symbolic `cur_tok` Array BEFORE synchronizing `item_cast::<i32>()`,
        // overlapping 28-layer CPU graph construction 100% with Metal GPU execution.
        let remaining_steps = total_cap.saturating_sub(out_ids.len());
        for step in 0..remaining_steps {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok((Vec::new(), false, true));
            }
            let next_tok = if step + 1 < remaining_steps {
                let id_arr = cur_tok
                    .reshape(&[1])
                    .map_err(|e| VoiceError::Mlx(format!("tok reshape failed: {e}")))?;
                let emb = self.embed.lookup_ids(&id_arr)?;
                let step_in = emb
                    .reshape(&[1, 1, emb.shape()[1]])
                    .map_err(|e| VoiceError::Mlx(format!("decode embed reshape failed: {e}")))?;
                let nt = self.decoder_step(&step_in, &mut caches, &mut offset)?;
                async_eval([&nt])
                    .map_err(|e| VoiceError::Mlx(format!("decode async_eval failed: {e}")))?;
                Some(nt)
            } else {
                None
            };

            let tid = cur_tok.item_cast::<i32>();
            if self.cfg.eos_token_ids.contains(&tid) {
                break;
            }
            out_ids.push(tid);
            if let Some(trimmed_len) = detect_repetition_loop(&out_ids) {
                out_ids.truncate(trimmed_len);
                hit_repetition_loop = true;
                break;
            }

            let Some(nt) = next_tok else {
                break;
            };
            cur_tok = nt;
        }
        Ok((out_ids, hit_repetition_loop, false))
    }

    /// Zero-weight Cursor-Guided Prompt-Lookup Speculative Decoding (`PLD`) for Pass 2
    /// `mode: deliver`, powered by the unified [`SpeculativeDrafter`] verification loop.
    fn decode_speculative_from_embeds(
        &self,
        x: &Array,
        prev_ids: &[i32],
        draft_ids: &[i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
        max_tokens: usize,
    ) -> Result<(Vec<i32>, bool), VoiceError> {
        let n_layers = self.decoder_layers.len();
        let mut caches: Vec<KvCache> = (0..n_layers).map(|_| KvCache::new()).collect();
        let mut offset: i32 = 0;

        let first_tok = self.decoder_step(x, &mut caches, &mut offset)?;
        let next_tok = first_tok.item_cast::<i32>();
        let mut out_ids = Vec::with_capacity(max_tokens.min(256));
        let mut drafter = PromptLookupDrafter::new(prev_ids, draft_ids, append_tag, rewrite_tag);
        let outcome = self.run_speculative_verify_loop(
            &mut drafter,
            next_tok,
            &mut out_ids,
            max_tokens,
            &mut caches,
            &mut offset,
            None,
        )?;
        Ok((out_ids, outcome.hit_repetition_loop))
    }

    /// Evaluates one packed verification batch `[anchor, spec_draft...]` through the 28-layer
    /// decoder and returns `(greedy_preds, optional_normed_hidden)`.
    fn eval_verify_batch(
        &self,
        anchor_tok: i32,
        spec_draft: &[i32],
        need_hidden: bool,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Vec<i32>, Option<Array>), VoiceError> {
        let step_ids = pack_spec_verify_ids(anchor_tok, spec_draft);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let id_arr = Array::from_slice(&step_ids, &[step_ids.len() as i32]);
        let emb = self.embed.lookup_ids(&id_arr)?;
        let es = emb.shape();
        let step_in = emb
            .reshape(&[1, es[0], es[1]])
            .map_err(|e| VoiceError::Mlx(format!("spec embed reshape failed: {e}")))?;

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let valid_len = (spec_draft.len() + 1) as i32;
        if need_hidden {
            let (p, h) =
                self.decoder_verify_tokens_with_hidden(&step_in, valid_len, caches, offset)?;
            eval([&p, &h]).map_err(|e| VoiceError::Mlx(format!("spec verify eval failed: {e}")))?;
            Ok((p.as_slice::<i32>().to_vec(), Some(h)))
        } else {
            let p = self.decoder_verify_tokens(&step_in, valid_len, caches, offset)?;
            eval([&p]).map_err(|e| VoiceError::Mlx(format!("spec verify eval failed: {e}")))?;
            Ok((p.as_slice::<i32>().to_vec(), None))
        }
    }

    /// Unified lossless speculative verification loop shared by [`PreviewVerifyDrafter`],
    /// [`PromptLookupDrafter`], and [`EagleVoiceDrafter`].
    #[allow(clippy::too_many_arguments)]
    fn run_speculative_verify_loop<D: SpeculativeDrafter<Array>>(
        &self,
        drafter: &mut D,
        mut next_tok: i32,
        out_ids: &mut Vec<i32>,
        total_cap: usize,
        caches: &mut [KvCache],
        offset: &mut i32,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<SpecVerifyOutcome, VoiceError> {
        while out_ids.len() < total_cap {
            if cancel.is_some_and(PreviewCancel::is_cancelled) {
                return Ok(SpecVerifyOutcome::cancelled(next_tok, false));
            }
            if self.cfg.eos_token_ids.contains(&next_tok) {
                return Ok(SpecVerifyOutcome::stopped(next_tok, false));
            }
            if !drafter.can_accept_anchor(next_tok) {
                return Ok(SpecVerifyOutcome::handoff(next_tok, false));
            }

            let room_after = total_cap.saturating_sub(out_ids.len() + 1);
            let spec_draft = drafter.propose(out_ids, next_tok, room_after.min(MAX_SPEC_DRAFT))?;
            if spec_draft.is_empty() && drafter.stop_when_empty() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, false));
            }

            out_ids.push(next_tok);
            if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                out_ids.truncate(trimmed_len);
                return Ok(SpecVerifyOutcome::stopped(next_tok, true));
            }
            if out_ids.len() >= total_cap {
                return Ok(SpecVerifyOutcome::stopped(next_tok, false));
            }

            let base_offset = *offset;
            let (preds, hidden_opt) = self.eval_verify_batch(
                next_tok,
                &spec_draft,
                drafter.needs_hidden(),
                caches,
                offset,
            )?;

            let mut matched_all = true;
            let mut accepted = 0usize;
            for (j, &expected_tok) in spec_draft.iter().enumerate() {
                let cand = preds[j];
                if self.cfg.eos_token_ids.contains(&cand) {
                    return Ok(SpecVerifyOutcome::stopped(next_tok, false));
                }
                if cand == expected_tok {
                    out_ids.push(cand);
                    accepted += 1;
                    if let Some(trimmed_len) = detect_repetition_loop(out_ids) {
                        out_ids.truncate(trimmed_len);
                        return Ok(SpecVerifyOutcome::stopped(next_tok, true));
                    }
                    if out_ids.len() >= total_cap {
                        return Ok(SpecVerifyOutcome::stopped(next_tok, false));
                    }
                } else {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                    let valid_offset = base_offset + (j as i32) + 1;
                    rewind_kv_caches(caches, offset, valid_offset);
                    next_tok = cand;
                    matched_all = false;
                    break;
                }
            }

            if matched_all {
                #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
                let valid_offset = base_offset + (spec_draft.len() as i32) + 1;
                rewind_kv_caches(caches, offset, valid_offset);
                next_tok = preds[spec_draft.len()];
            }

            drafter.on_verify_result(
                out_ids,
                &spec_draft,
                accepted,
                matched_all,
                next_tok,
                hidden_opt.as_ref(),
            )?;

            if !matched_all && drafter.stop_on_mismatch() {
                return Ok(SpecVerifyOutcome::handoff(next_tok, false));
            }
        }

        Ok(SpecVerifyOutcome::stopped(next_tok, false))
    }

    #[allow(clippy::too_many_lines)]
    fn decoder_forward_hidden(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let shape = inp.shape();
        let (b, l) = (shape[0], shape[1]);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_heads = self.cfg.text.num_attention_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let n_kv = self.cfg.text.num_key_value_heads as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let head_dim = self.cfg.text.head_dim as i32;
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let inter = self.cfg.text.intermediate_size as i32;
        let q_dim = n_heads * head_dim;
        let kv_dim = n_kv * head_dim;
        let eps = self.cfg.text.rms_norm_eps;
        let theta = self.cfg.text.rope_theta;
        #[allow(clippy::cast_precision_loss)]
        let scale = (head_dim as f32).powf(-0.5);

        let mut h = inp.clone();
        for (li, layer) in self.decoder_layers.iter().enumerate() {
            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.input_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder input rms_norm failed: {e}")))?;

            // Single fused QKV quantized/dense GEMM (saves 2 Metal dispatches per layer!).
            let qkv = layer.qkv_proj.forward(&hn)?;
            let mut q_flat = qkv
                .try_index((.., .., ..q_dim))
                .map_err(|e| VoiceError::Mlx(format!("decoder q slice failed: {e}")))?;
            let mut k_flat = qkv
                .try_index((.., .., q_dim..(q_dim + kv_dim)))
                .map_err(|e| VoiceError::Mlx(format!("decoder k slice failed: {e}")))?;
            let mut v_flat = qkv
                .try_index((.., .., (q_dim + kv_dim)..))
                .map_err(|e| VoiceError::Mlx(format!("decoder v slice failed: {e}")))?;
            if !layer.q_loras.is_empty() {
                q_flat = Linear::apply_loras(q_flat, &hn, &layer.q_loras)?;
            }
            if !layer.k_loras.is_empty() {
                k_flat = Linear::apply_loras(k_flat, &hn, &layer.k_loras)?;
            }
            if !layer.v_loras.is_empty() {
                v_flat = Linear::apply_loras(v_flat, &hn, &layer.v_loras)?;
            }

            let q_raw = q_flat
                .reshape(&[b, l, n_heads, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder q reshape failed: {e}")))?;
            let k_raw = k_flat
                .reshape(&[b, l, n_kv, head_dim])
                .map_err(|e| VoiceError::Mlx(format!("decoder k reshape failed: {e}")))?;
            let v_new = v_flat
                .reshape(&[b, l, n_kv, head_dim])
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder v reshape failed: {e}")))?;

            let q_normed = rms_norm(&q_raw, Some(&layer.q_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder q_norm failed: {e}")))?;
            let k_normed = rms_norm(&k_raw, Some(&layer.k_norm), eps)
                .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                .map_err(|e| VoiceError::Mlx(format!("decoder k_norm failed: {e}")))?;

            let q_rope = rope(&q_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder q rope failed: {e}")))?;
            let k_rope = rope(&k_normed, head_dim, false, Some(theta), 1.0, *offset, None)
                .map_err(|e| VoiceError::Mlx(format!("decoder k rope failed: {e}")))?;

            let (k_full, v_full) = caches[li].update_and_fetch(&k_rope, &v_new)?;

            let step_mask = if l > 1 {
                Some(ScaledDotProductAttentionMask::Causal)
            } else {
                None
            };
            let attn =
                scaled_dot_product_attention(&q_rope, &k_full, &v_full, scale, step_mask, None)
                    .and_then(|a| a.transpose_axes(&[0, 2, 1, 3]))
                    .and_then(|a| a.reshape(&[b, l, q_dim]))
                    .map_err(|e| VoiceError::Mlx(format!("decoder sdpa failed: {e}")))?;

            let o_out = layer.o_proj.forward(&attn)?;
            h = res
                .add(&o_out)
                .map_err(|e| VoiceError::Mlx(format!("decoder attn residual failed: {e}")))?;

            let res = h.clone();
            let hn = rms_norm(&h, Some(&layer.post_ln), eps)
                .map_err(|e| VoiceError::Mlx(format!("decoder post rms_norm failed: {e}")))?;
            // Single fused Gate+Up GEMM (saves 1 Metal dispatch per layer!).
            let gate_up = layer.gate_up_proj.forward(&hn)?;
            let mut gate_raw = gate_up
                .try_index((.., .., ..inter))
                .map_err(|e| VoiceError::Mlx(format!("decoder gate slice failed: {e}")))?;
            let mut up_raw = gate_up
                .try_index((.., .., inter..))
                .map_err(|e| VoiceError::Mlx(format!("decoder up slice failed: {e}")))?;
            if !layer.gate_loras.is_empty() {
                gate_raw = Linear::apply_loras(gate_raw, &hn, &layer.gate_loras)?;
            }
            if !layer.up_loras.is_empty() {
                up_raw = Linear::apply_loras(up_raw, &hn, &layer.up_loras)?;
            }
            let gate =
                silu(gate_raw).map_err(|e| VoiceError::Mlx(format!("decoder silu failed: {e}")))?;
            let gated = gate
                .multiply(&up_raw)
                .map_err(|e| VoiceError::Mlx(format!("decoder swiglu mul failed: {e}")))?;
            let down = layer.down_proj.forward(&gated)?;
            h = res
                .add(&down)
                .map_err(|e| VoiceError::Mlx(format!("decoder mlp residual failed: {e}")))?;
        }

        *offset += l;
        Ok(h)
    }

    fn decoder_step(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let last_h = h
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice last hidden failed: {e}")))?;
        let normed = rms_norm(&last_h, Some(&self.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder final norm failed: {e}")))?;
        self.project_argmax_scalar(&normed)
    }

    fn decoder_prefill_with_hidden(
        &self,
        inp: &Array,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Array, Array), VoiceError> {
        let l = inp.shape()[1];
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let normed_all = rms_norm(&h, Some(&self.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder prefill norm failed: {e}")))?;
        let last_normed = normed_all
            .try_index((.., (l - 1)..l, ..))
            .map_err(|e| VoiceError::Mlx(format!("slice prefill last norm failed: {e}")))?;
        let tok = self.project_argmax_scalar(&last_normed)?;
        eval([&tok, &normed_all])
            .map_err(|e| VoiceError::Mlx(format!("prefill hidden eval failed: {e}")))?;
        Ok((tok, normed_all))
    }

    fn project_argmax_scalar(&self, normed_last: &Array) -> Result<Array, VoiceError> {
        let logits = self.embed.project_logits(normed_last)?;
        argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("argmax failed: {e}")))
    }

    fn decoder_verify_tokens(
        &self,
        inp: &Array,
        valid_len: i32,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<Array, VoiceError> {
        let (preds, _) = self.decoder_verify_tokens_with_hidden(inp, valid_len, caches, offset)?;
        Ok(preds)
    }

    fn decoder_verify_tokens_with_hidden(
        &self,
        inp: &Array,
        valid_len: i32,
        caches: &mut [KvCache],
        offset: &mut i32,
    ) -> Result<(Array, Array), VoiceError> {
        let eps = self.cfg.text.rms_norm_eps;
        let h = self.decoder_forward_hidden(inp, caches, offset)?;
        let active_h = if valid_len < h.shape()[1] {
            h.try_index((.., ..valid_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("slice verify hidden failed: {e}")))?
        } else {
            h
        };
        let normed = rms_norm(&active_h, Some(&self.final_norm), eps)
            .map_err(|e| VoiceError::Mlx(format!("decoder verify norm failed: {e}")))?;
        let logits = self.embed.project_logits(&normed)?;
        let preds = argmax_axis(&logits, -1, false)
            .and_then(|a| a.reshape(&[valid_len]))
            .and_then(|a| a.as_dtype(Dtype::Int32))
            .map_err(|e| VoiceError::Mlx(format!("verify argmax failed: {e}")))?;
        Ok((preds, normed))
    }
}

/// Optional auto-loader for a 1L/2L `EAGLE-3` speculative draft head in `dir`.
fn load_optional_eagle_draft(
    dir: &Path,
    cfg: &VoiceModelConfig,
) -> Result<Option<EagleDraftHead>, VoiceError> {
    let candidates = [
        dir.join("eagle_draft_q4.safetensors"),
        dir.join("eagle_draft_fp16.safetensors"),
        dir.join("eagle_draft.safetensors"),
    ];
    let Some(st_path) = candidates.into_iter().find(|p| p.is_file()) else {
        return Ok(None);
    };
    let cfg_path = dir.join("eagle_config.json");
    let backbone = EagleBackboneShape {
        num_attention_heads: cfg.text.num_attention_heads,
        num_key_value_heads: cfg.text.num_key_value_heads,
        head_dim: cfg.text.head_dim,
        rms_norm_eps: cfg.text.rms_norm_eps,
        rope_theta: cfg.text.rope_theta,
    };
    let head = EagleDraftHead::load(
        &st_path,
        cfg_path.is_file().then_some(cfg_path.as_path()),
        backbone,
    )?;
    Ok(Some(head))
}

fn rewind_kv_caches(caches: &mut [KvCache], offset: &mut i32, valid_offset: i32) {
    if *offset != valid_offset {
        *offset = valid_offset;
        for c in caches {
            c.truncate(valid_offset);
        }
    }
}

/// Number of tokens drafted per verification pass by [`EagleVoiceDrafter`] (`v0.24` 2L EAGLE-3
/// achieves `2.744 tok/verify` at `K = 4`).
const EAGLE_DRAFT_K: usize = 4;

/// Lossless 1L/2L `EAGLE-3` speculative drafter for Pass 1 acoustic transcription powered by
/// [`chime_mlx::EagleDraftHead`] with O(1) KV cache rewind on verification divergence.
struct EagleVoiceDrafter<'a> {
    engine: &'a MlxAsrDevice,
    eagle: &'a EagleDraftHead,
    kv: EagleKvState,
    committed_kv_len: i32,
    pending_h: Option<Array>,
    pending_tok_emb: Option<Array>,
}

impl<'a> EagleVoiceDrafter<'a> {
    fn new(
        engine: &'a MlxAsrDevice,
        eagle: &'a EagleDraftHead,
        prefill_normed_h: Array,
        prefill_embeds: &Array,
        first_tok: i32,
    ) -> Result<Self, VoiceError> {
        let p_len = prefill_normed_h.shape()[1];
        let first_arr = Array::from_slice(&[first_tok], &[1]);
        let first_emb = engine.embed.lookup_ids(&first_arr)?;
        let first_emb_3d = first_emb
            .reshape(&[1, 1, first_emb.shape()[1]])
            .map_err(|e| VoiceError::Mlx(format!("eagle first emb reshape failed: {e}")))?;

        let shifted_emb = if p_len > 1 {
            let tail = prefill_embeds
                .try_index((.., 1..p_len, ..))
                .map_err(|e| VoiceError::Mlx(format!("eagle prefill tail slice failed: {e}")))?;
            let tail_cast = if tail.dtype() == first_emb_3d.dtype() {
                tail
            } else {
                tail.as_dtype(first_emb_3d.dtype())
                    .map_err(|e| VoiceError::Mlx(format!("eagle tail cast failed: {e}")))?
            };
            concatenate(&[&tail_cast, &first_emb_3d], 1)
                .map_err(|e| VoiceError::Mlx(format!("eagle prefill concat failed: {e}")))?
        } else {
            first_emb_3d
        };

        Ok(Self {
            engine,
            eagle,
            kv: eagle.new_kv_state(),
            committed_kv_len: 0,
            pending_h: Some(prefill_normed_h),
            pending_tok_emb: Some(shifted_emb),
        })
    }
}

impl SpeculativeDrafter<Array> for EagleVoiceDrafter<'_> {
    fn needs_hidden(&self) -> bool {
        true
    }

    fn propose(
        &mut self,
        _out_ids: &[i32],
        _next_tok: i32,
        max_draft: usize,
    ) -> Result<Vec<i32>, VoiceError> {
        let k_target = max_draft.min(EAGLE_DRAFT_K);
        if k_target == 0 {
            return Ok(Vec::new());
        }
        let (Some(h_in), Some(e_in)) = (self.pending_h.take(), self.pending_tok_emb.take()) else {
            return Ok(Vec::new());
        };

        // Sync EAGLE KV with all newly committed true backbone hidden states first.
        let mut h_hat = self.eagle.step_draft(&h_in, &e_in, &mut self.kv)?;
        self.committed_kv_len = self.kv.offset();

        let mut draft = Vec::with_capacity(k_target);
        for step in 0..k_target {
            let tid = if let Some(short_tid) = self.eagle.project_shortlist_argmax(&h_hat)? {
                short_tid
            } else {
                let tok_arr = self.engine.project_argmax_scalar(&h_hat)?;
                eval([&tok_arr])
                    .map_err(|e| VoiceError::Mlx(format!("eagle draft argmax eval failed: {e}")))?;
                tok_arr.item_cast::<i32>()
            };
            draft.push(tid);
            if self.engine.cfg.eos_token_ids.contains(&tid) || step + 1 == k_target {
                break;
            }
            let id_arr = Array::from_slice(&[tid], &[1]);
            let emb = self.engine.embed.lookup_ids(&id_arr)?;
            let emb_3d = emb
                .reshape(&[1, 1, emb.shape()[1]])
                .map_err(|e| VoiceError::Mlx(format!("eagle rollout emb reshape failed: {e}")))?;
            h_hat = self.eagle.step_draft(&h_hat, &emb_3d, &mut self.kv)?;
        }
        Ok(draft)
    }

    fn on_verify_result(
        &mut self,
        _out_ids: &[i32],
        spec_draft: &[i32],
        accepted: usize,
        _matched_all: bool,
        next_tok: i32,
        verified_hidden: Option<&Array>,
    ) -> Result<(), VoiceError> {
        // Rewind EAGLE KV back to last committed backbone position (O(1) buffer view).
        self.kv.truncate(self.committed_kv_len);
        let Some(vh) = verified_hidden else {
            return Ok(());
        };
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let keep_len = (accepted + 1) as i32;
        let true_h = vh
            .try_index((.., ..keep_len, ..))
            .map_err(|e| VoiceError::Mlx(format!("eagle true_h slice failed: {e}")))?;

        let mut true_toks = Vec::with_capacity(accepted + 1);
        true_toks.extend_from_slice(&spec_draft[..accepted]);
        true_toks.push(next_tok);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let id_arr = Array::from_slice(&true_toks, &[true_toks.len() as i32]);
        let emb = self.engine.embed.lookup_ids(&id_arr)?;
        let es = emb.shape();
        let true_emb = emb
            .reshape(&[1, es[0], es[1]])
            .map_err(|e| VoiceError::Mlx(format!("eagle true_emb reshape failed: {e}")))?;

        self.pending_h = Some(true_h);
        self.pending_tok_emb = Some(true_emb);
        Ok(())
    }
}

fn build_sinusoidal_pos_emb(length: usize, channels: usize) -> Result<Array, VoiceError> {
    let half = channels / 2;
    #[allow(clippy::cast_precision_loss)]
    let log_inc = (10_000.0_f64).ln() / ((half - 1) as f64);
    let mut inv = Vec::with_capacity(half);
    for i in 0..half {
        #[allow(clippy::cast_precision_loss)]
        inv.push((-log_inc * (i as f64)).exp());
    }
    let mut data = vec![0.0_f32; length * channels];
    for pos in 0..length {
        #[allow(clippy::cast_precision_loss)]
        let p = pos as f64;
        let row = pos * channels;
        for (i, &w) in inv.iter().enumerate() {
            let angle = p * w;
            #[allow(clippy::cast_possible_truncation)]
            {
                data[row + i] = angle.sin() as f32;
                data[row + half + i] = angle.cos() as f32;
            }
        }
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
    let arr = Array::from_slice(&data, &[length as i32, channels as i32])
        .as_dtype(Dtype::Float16)
        .map_err(|e| VoiceError::Mlx(format!("pos_emb cast failed: {e}")))?;
    eval([&arr]).map_err(|e| VoiceError::Mlx(format!("pos_emb eval failed: {e}")))?;
    Ok(arr)
}

impl AsrDevice for MlxAsrDevice {
    type Mel = Array;
    type AudioFeats = Array;
    type AudioCache = MlxAudioCache;

    fn load(dir: &Path, cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError> {
        Self::load_device(dir, cfg)
    }

    fn mel_with_max(&self, pcm_16k: &[f32]) -> Result<(Array, f32), VoiceError> {
        self.mel.extract_with_max(pcm_16k)
    }

    fn encode_audio(&self, mel: &Array) -> Result<Array, VoiceError> {
        Self::encode_audio(self, mel)
    }

    fn encode_audio_cached(
        &self,
        mel: &Array,
        mel_max: f32,
        cache: &mut MlxAudioCache,
    ) -> Result<Array, VoiceError> {
        self.encode_audio_cached_impl(mel, mel_max, cache)
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Array,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<DecodeOut, VoiceError> {
        let (ids, hit_loop, cancelled) = self.decode_greedy_with_prefix_inner(
            prefix_ids,
            audio_feats,
            suffix_ids,
            forced_prefix,
            verify_draft,
            max_tokens,
            cancel,
        )?;
        Ok(DecodeOut {
            ids,
            hit_loop,
            cancelled,
        })
    }

    fn deliver_greedy(
        &self,
        prompt_ids: &[i32],
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        let x = self.prompt_embeds(prompt_ids)?;
        let (ids, hit_loop) = self.decode_greedy_from_embeds(&x, &[], max_tokens)?;
        Ok(DecodeOut {
            ids,
            hit_loop,
            cancelled: false,
        })
    }

    fn deliver_speculative(
        &self,
        prompt_ids: &[i32],
        prev_ids: &[i32],
        draft_ids: &[i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        let x = self.prompt_embeds(prompt_ids)?;
        let (ids, hit_loop) = self.decode_speculative_from_embeds(
            &x,
            prev_ids,
            draft_ids,
            append_tag,
            rewrite_tag,
            max_tokens,
        )?;
        Ok(DecodeOut {
            ids,
            hit_loop,
            cancelled: false,
        })
    }
}

impl MlxAsrDevice {
    /// Embeds a tokenized chat prompt into `[1, L, D]` (the first half of the former
    /// `deliver_text_inner`).
    fn prompt_embeds(&self, prompt_ids: &[i32]) -> Result<Array, VoiceError> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let p_arr = Array::from_slice(prompt_ids, &[prompt_ids.len() as i32]);
        let p_emb = self.embed.lookup_ids(&p_arr)?;
        let cs = p_emb.shape();
        p_emb
            .reshape(&[1, cs[0], cs[1]])
            .map_err(|e| VoiceError::Mlx(format!("deliver prompt reshape failed: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dual_path_lora_linear_matches_reference_sum() -> Result<(), Box<dyn std::error::Error>>
    {
        // Base W: [2, 3] = [[1, 0, 0], [0, 1, 0]]; x: [1, 3] = [2, 3, 4] -> base = [2, 3].
        // LoRA: A: [1, 3] = [1, 1, 1], B: [2, 1] = [[0.5], [-0.5]], scale = 2.0
        // -> (x @ A^T) = 9, delta = [9 * 1.0, 9 * -1.0] = [9, -9] -> total = [11, -6].
        let w_t = Array::from_slice(&[1.0_f32, 0.0, 0.0, 1.0, 0.0, 0.0], &[3, 2])
            .as_dtype(Dtype::Float16)?;
        let a_t = Array::from_slice(&[1.0_f32, 1.0, 1.0], &[3, 1]).as_dtype(Dtype::Float16)?;
        let b_t_scaled = Array::from_slice(&[1.0_f32, -1.0], &[1, 2]).as_dtype(Dtype::Float16)?;
        let lin = LinearWeight {
            inner: Linear::Dense { weight_t: w_t },
            bias: None,
            loras: vec![LoraOverlay { a_t, b_t_scaled }],
        };
        let x = Array::from_slice(&[2.0_f32, 3.0, 4.0], &[1, 3]).as_dtype(Dtype::Float16)?;
        let out = lin.forward(&x)?.as_dtype(Dtype::Float32)?;
        eval([&out])?;
        let vals = out.as_slice::<f32>();
        assert!((vals[0] - 11.0).abs() < 1e-2, "got {vals:?}");
        assert!((vals[1] - (-6.0)).abs() < 1e-2, "got {vals:?}");
        Ok(())
    }
}
