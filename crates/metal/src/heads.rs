//! Zero-MLX auxiliary keyboard inference heads (`clade:RFC-66` Stage 2):
//! - [`MetalSmartPunctHead`]: 2-layer FP16 MLP predicting post-commit punctuation & optional
//!   bilingual code-switch probability (`< 0.1 ms` on CPU in FP32, zero GPU dispatch overhead).
//! - [`MetalLoraRouterHead`]: 2-layer FP16 MLP predicting `[p_general, p_classical, p_developer]`
//!   over mean+max pooled token embeddings (`< 0.05 ms` on CPU in FP32).
//! - [`MetalEagleHead`]: 1-layer / 2-layer 4-bit Qwen3 EAGLE ghost-Tab draft head packed into one
//!   unified `MetalBuffer` and executed on `MetalBi12lModel`'s native Metal 3.1 compute pipelines.

use std::{fs, path::Path};

use half::f16;
use memmap2::Mmap;
use safetensors::{Dtype, SafeTensors};
use serde::Deserialize;

use crate::{
    buffer::{MetalBuffer, StorageMode},
    context::MetalContext,
    error::{MetalError, Result},
    loader::{
        ArenaBuilder, MetalModelConfig, MetalQuantConfig, MetalQwen3Layer, QuantLinear, WeightSpan,
        plan_f16_norm, plan_interleaved_gate_up, plan_quant_linear,
    },
};

/// Maximum cached sequence positions inside [`MetalEagleHead`]'s private KV pool (`40 + 4`
/// typical).
pub(crate) const EAGLE_MAX_SEQ: usize = 256;

fn load_f32_tensor(st: &SafeTensors<'_>, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
    let view = st
        .tensor(name)
        .map_err(|_| MetalError::Weights(format!("missing tensor `{name}`")))?;
    let shape = view.shape().to_vec();
    let vals = match view.dtype() {
        Dtype::F16 => view
            .data()
            .as_chunks::<2>()
            .0
            .iter()
            .map(|&c| f16::from_le_bytes(c).to_f32())
            .collect(),
        Dtype::F32 => view
            .data()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| f32::from_le_bytes(c))
            .collect(),
        other => {
            return Err(MetalError::Weights(format!(
                "tensor `{name}` unsupported dtype {other:?}"
            )));
        }
    };
    Ok((shape, vals))
}

#[inline]
fn linear_f32(x: &[f32], w_row_major: &[f32], bias: &[f32], out_dim: usize) -> Vec<f32> {
    let in_dim = x.len();
    let mut out = Vec::with_capacity(out_dim);
    for row in 0..out_dim {
        let w_row = &w_row_major[row * in_dim..(row + 1) * in_dim];
        let mut acc = bias[row];
        for (&xv, &wv) in x.iter().zip(w_row.iter()) {
            acc = xv.mul_add(wv, acc);
        }
        out.push(acc);
    }
    out
}

#[inline]
fn silu_in_place(xs: &mut [f32]) {
    for v in xs {
        *v = *v / (1.0 + (-*v).exp());
    }
}

/// Zero-MLX 2-layer MLP head predicting post-commit punctuation (`NONE, ，, 。, ？, ！, 、, ；`)
/// and optional bilingual ASCII code-switch probability.
#[derive(Debug, Clone)]
pub struct MetalSmartPunctHead {
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc1_out: usize,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
    fc2_out: usize,
    cs_w: Option<Vec<f32>>,
    cs_b: Option<Vec<f32>>,
}

impl MetalSmartPunctHead {
    /// Loads `smart_punct_head_fp16.safetensors` or `smart_punct_v2_fp16.safetensors` without MLX.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if reading or tensor validation fails.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| {
            MetalError::Weights(format!("invalid SmartPunct {}: {e}", path.display()))
        })?;
        let (fc1_shape, fc1_w) = load_f32_tensor(&st, "punct_head.fc1.weight")?;
        let (_, fc1_b) = load_f32_tensor(&st, "punct_head.fc1.bias")?;
        let (fc2_shape, fc2_w) = load_f32_tensor(&st, "punct_head.fc2.weight")?;
        let (_, fc2_b) = load_f32_tensor(&st, "punct_head.fc2.bias")?;
        if fc1_shape.len() != 2 || fc2_shape.len() != 2 {
            return Err(MetalError::Weights(
                "invalid SmartPunct weight rank".to_owned(),
            ));
        }
        let (cs_w, cs_b) = if st.tensor("codeswitch_head.weight").is_ok()
            && st.tensor("codeswitch_head.bias").is_ok()
        {
            let (_, cw) = load_f32_tensor(&st, "codeswitch_head.weight")?;
            let (_, cb) = load_f32_tensor(&st, "codeswitch_head.bias")?;
            (Some(cw), Some(cb))
        } else {
            (None, None)
        };
        Ok(Self {
            fc1_w,
            fc1_b,
            fc1_out: fc1_shape[0],
            fc2_w,
            fc2_b,
            fc2_out: fc2_shape[0],
            cs_w,
            cs_b,
        })
    }

    /// Predicts `(punct_class_idx, punct_prob)` from the backbone's final hidden vector (`[D]`).
    #[must_use]
    pub fn predict(&self, h_last: &[f32]) -> (usize, f32) {
        let (idx, prob, _) = self.predict_with_codeswitch(h_last);
        (idx, prob)
    }

    /// Predicts `(punct_class_idx, punct_prob, optional_codeswitch_prob)` from `[D]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn predict_with_codeswitch(&self, h_last: &[f32]) -> (usize, f32, Option<f32>) {
        let mut h1 = linear_f32(h_last, &self.fc1_w, &self.fc1_b, self.fc1_out);
        silu_in_place(&mut h1);
        let logits = linear_f32(&h1, &self.fc2_w, &self.fc2_b, self.fc2_out);

        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        let sum_exp: f64 = logits.iter().map(|&v| f64::from((v - best_v).exp())).sum();
        let prob = if sum_exp > 0.0 {
            (1.0 / sum_exp) as f32
        } else {
            0.0
        };

        let cs_prob = if let (Some(cw), Some(cb)) = (self.cs_w.as_deref(), self.cs_b.as_deref()) {
            let cs = linear_f32(&h1, cw, cb, 2);
            let diff = f64::from(cs[1] - cs[0]);
            Some((1.0 / (1.0 + (-diff).exp())) as f32)
        } else {
            None
        };
        (best_i, prob, cs_prob)
    }
}

/// Zero-MLX 2-layer semantic domain router (`[mean_pool(E), max_pool(E)] -> 64 -> 3`) predicting
/// `[p_general, p_classical, p_developer]`.
#[derive(Debug, Clone)]
pub struct MetalLoraRouterHead {
    fc1_w: Vec<f32>,
    fc1_b: Vec<f32>,
    fc1_out: usize,
    fc2_w: Vec<f32>,
    fc2_b: Vec<f32>,
}

impl MetalLoraRouterHead {
    /// Loads `lora_router_head_fp16.safetensors` without MLX.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if reading or tensor validation fails.
    pub fn load_safetensors(path: &Path) -> Result<Self> {
        let bytes = fs::read(path)?;
        let st = SafeTensors::deserialize(&bytes).map_err(|e| {
            MetalError::Weights(format!("invalid LoraRouter {}: {e}", path.display()))
        })?;
        let (fc1_shape, fc1_w) = load_f32_tensor(&st, "lora_router.fc1.weight")?;
        let (_, fc1_b) = load_f32_tensor(&st, "lora_router.fc1.bias")?;
        let (_, fc2_w) = load_f32_tensor(&st, "lora_router.fc2.weight")?;
        let (_, fc2_b) = load_f32_tensor(&st, "lora_router.fc2.bias")?;
        if fc1_shape.len() != 2 {
            return Err(MetalError::Weights(
                "invalid LoraRouter weight rank".to_owned(),
            ));
        }
        Ok(Self {
            fc1_w,
            fc1_b,
            fc1_out: fc1_shape[0],
            fc2_w,
            fc2_b,
        })
    }

    /// Predicts `[p_general, p_classical, p_developer]` from flattened FP16 embeddings `[T, D]`.
    #[must_use]
    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    pub fn predict_from_embeddings(&self, emb_f16: &[f16], hidden_size: usize) -> [f32; 3] {
        let t = emb_f16.len() / hidden_size.max(1);
        if t == 0 || hidden_size == 0 {
            return [1.0, 0.0, 0.0];
        }
        let mut feat = vec![0.0_f32; hidden_size * 2];
        for d in 0..hidden_size {
            feat[hidden_size + d] = f32::NEG_INFINITY;
        }
        for step in 0..t {
            let row = &emb_f16[step * hidden_size..(step + 1) * hidden_size];
            for (d, &h) in row.iter().enumerate() {
                let v = h.to_f32();
                feat[d] += v;
                if v > feat[hidden_size + d] {
                    feat[hidden_size + d] = v;
                }
            }
        }
        let inv_t = 1.0_f32 / (t as f32);
        for val in feat.iter_mut().take(hidden_size) {
            *val *= inv_t;
        }

        let mut h1 = linear_f32(&feat, &self.fc1_w, &self.fc1_b, self.fc1_out);
        silu_in_place(&mut h1);
        let v = linear_f32(&h1, &self.fc2_w, &self.fc2_b, 3);
        let m = v[0].max(v[1]).max(v[2]);
        let e0 = f64::from((v[0] - m).exp());
        let e1 = f64::from((v[1] - m).exp());
        let e2 = f64::from((v[2] - m).exp());
        let sum = e0 + e1 + e2;
        if sum > 0.0 && sum.is_finite() {
            [(e0 / sum) as f32, (e1 / sum) as f32, (e2 / sum) as f32]
        } else {
            [1.0, 0.0, 0.0]
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
struct EagleConfigFile {
    #[serde(default = "default_one")]
    num_layers: usize,
    #[serde(default = "default_inter")]
    inter_size: usize,
    #[serde(default)]
    num_attention_heads: Option<usize>,
    #[serde(default)]
    num_key_value_heads: Option<usize>,
    #[serde(default)]
    head_dim: Option<usize>,
    #[serde(default)]
    rms_norm_eps: Option<f32>,
    #[serde(default)]
    rope_theta: Option<f32>,
    #[serde(default)]
    quantization: Option<MetalQuantConfig>,
}

const fn default_one() -> usize {
    1
}
const fn default_inter() -> usize {
    2048
}

impl Default for EagleConfigFile {
    fn default() -> Self {
        Self {
            num_layers: 1,
            inter_size: 2048,
            num_attention_heads: None,
            num_key_value_heads: None,
            head_dim: None,
            rms_norm_eps: None,
            rope_theta: None,
            quantization: None,
        }
    }
}

/// Native Metal 3.1 EAGLE 1L/2L ghost-Tab draft head packed into one unified `MetalBuffer`.
#[derive(Debug)]
pub struct MetalEagleHead {
    pub(crate) weight_arena: MetalBuffer,
    pub(crate) fc: QuantLinear,
    pub(crate) layers: Vec<MetalQwen3Layer>,
    pub(crate) out_norm: WeightSpan,
    pub(crate) kv_pool: MetalBuffer,
    pub(crate) kv_layer_bytes: usize,
    pub(crate) hidden_size: usize,
    pub(crate) inter_size: usize,
    pub(crate) num_attention_heads: usize,
    pub(crate) num_key_value_heads: usize,
    pub(crate) head_dim: usize,
    pub(crate) rms_norm_eps: f32,
    pub(crate) rope_theta: f32,
}

impl MetalEagleHead {
    /// Loads `eagle_ghost.safetensors` (+ optional `eagle_config.json`) onto native Metal 3.1.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if weights are missing, unquantized, or Metal allocation fails.
    pub fn load_dir(
        ctx: &MetalContext,
        model_dir: &Path,
        base_cfg: &MetalModelConfig,
    ) -> Result<Self> {
        let st_path = [
            model_dir.join("eagle_ghost.safetensors"),
            model_dir.join("eagle_draft.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| MetalError::Weights("eagle_ghost.safetensors not found".to_owned()))?;

        let cfg_path = model_dir.join("eagle_config.json");
        let ecfg: EagleConfigFile = if cfg_path.is_file() {
            serde_json::from_slice(&fs::read(&cfg_path)?)
                .map_err(|e| MetalError::Weights(format!("invalid eagle_config.json: {e}")))?
        } else {
            EagleConfigFile::default()
        };
        let qcfg = ecfg
            .quantization
            .unwrap_or_else(|| base_cfg.effective_quant());

        let file = fs::File::open(&st_path)?;
        // SAFETY: Read-only immutable EAGLE safetensors bundle on local disk.
        #[allow(unsafe_code)]
        let mmap = unsafe { Mmap::map(&file)? };
        let st = SafeTensors::deserialize(&mmap)
            .map_err(|e| MetalError::Weights(format!("invalid EAGLE safetensors: {e}")))?;

        let mut builder = ArenaBuilder::new();
        let fc = plan_quant_linear(
            &mut builder,
            &st,
            &["eagle.fc".to_owned()],
            qcfg.bits,
            qcfg.group_size,
        )?;

        let mut layers = Vec::with_capacity(ecfg.num_layers);
        layers.push(plan_eagle_layer(&mut builder, &st, "eagle", qcfg)?);
        for extra_idx in 0..ecfg.num_layers.saturating_sub(1) {
            let prefix = format!("eagle.extra_layers.{extra_idx}");
            if st.tensor(&format!("{prefix}.input_norm.weight")).is_ok() {
                layers.push(plan_eagle_layer(&mut builder, &st, &prefix, qcfg)?);
            }
        }
        let out_norm = plan_f16_norm(&mut builder, &st, "eagle.out_norm.weight")?;
        let (weight_arena, _) = builder.build(ctx)?;

        let num_attention_heads = ecfg
            .num_attention_heads
            .unwrap_or(base_cfg.num_attention_heads);
        let num_key_value_heads = ecfg
            .num_key_value_heads
            .unwrap_or(base_cfg.num_key_value_heads);
        let head_dim = ecfg.head_dim.unwrap_or(base_cfg.head_dim);
        let kv_layer_bytes = EAGLE_MAX_SEQ * num_key_value_heads * head_dim * 2;
        let kv_pool = ctx.alloc_buffer(layers.len() * 2 * kv_layer_bytes, StorageMode::Private)?;

        Ok(Self {
            weight_arena,
            fc,
            layers,
            out_norm,
            kv_pool,
            kv_layer_bytes,
            hidden_size: base_cfg.hidden_size,
            inter_size: ecfg.inter_size,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rms_norm_eps: ecfg.rms_norm_eps.unwrap_or(base_cfg.rms_norm_eps),
            rope_theta: ecfg.rope_theta.unwrap_or(base_cfg.rope_theta),
        })
    }

    /// Number of Transformer layers in this EAGLE draft head (`1` or `2`).
    #[must_use]
    pub const fn num_layers(&self) -> usize {
        self.layers.len()
    }
}

fn plan_eagle_layer<'a>(
    builder: &mut ArenaBuilder<'a>,
    st: &'a SafeTensors<'a>,
    prefix: &str,
    qcfg: MetalQuantConfig,
) -> Result<MetalQwen3Layer> {
    let input_norm = plan_f16_norm(builder, st, &format!("{prefix}.input_norm.weight"))?;
    let qkv_proj = plan_quant_linear(
        builder,
        st,
        &[
            format!("{prefix}.q_proj"),
            format!("{prefix}.k_proj"),
            format!("{prefix}.v_proj"),
        ],
        qcfg.bits,
        qcfg.group_size,
    )?;
    let q_norm = plan_f16_norm(builder, st, &format!("{prefix}.q_norm.weight"))?;
    let k_norm = plan_f16_norm(builder, st, &format!("{prefix}.k_norm.weight"))?;
    let o_proj = plan_quant_linear(
        builder,
        st,
        &[format!("{prefix}.o_proj")],
        qcfg.bits,
        qcfg.group_size,
    )?;
    let post_attn_norm = plan_f16_norm(builder, st, &format!("{prefix}.post_norm.weight"))?;
    let gate_up_proj = plan_interleaved_gate_up(
        builder,
        st,
        &format!("{prefix}.gate_proj"),
        &format!("{prefix}.up_proj"),
        qcfg.bits,
        qcfg.group_size,
    )?;
    let down_proj = plan_quant_linear(
        builder,
        st,
        &[format!("{prefix}.down_proj")],
        qcfg.bits,
        qcfg.group_size,
    )?;
    Ok(MetalQwen3Layer {
        input_norm,
        qkv_proj,
        q_norm,
        k_norm,
        has_qk_norm: true,
        o_proj,
        post_attn_norm,
        gate_up_proj,
        down_proj,
    })
}
