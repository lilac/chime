//! Weight loading for the candle LM (ownership: WS-N): `config.json` validation, the device
//! choice, the quantization specs and the assembly of the embedding, the 12 (or 28, 36, ...)
//! [`Qwen3Block`]s, the final norm and the output head from a safetensors file or directory.
//!
//! It mirrors `MlxTransformer::from_raw_tensors` (`mlx_backend.rs:295-365`) with the kit types:
//!
//! * the embedding is `model.embed_tokens` (8-bit g64 and tied to the output head in the Pinyin
//!   pack, dense in the tiny test bundles), with its own `embed_bits` / `embed_group_size`;
//! * the output head is `lm_head` when the file has one (the `TinyModelBuilder` bundles), else the
//!   embedding table itself; the self-normalizing (SNLM) head always reads the embedding rows;
//! * every layer is a [`Qwen3Block`] with fused QKV and gate/up projections; biases and the q/k
//!   norms are optional (Qwen2.5-style bundles have no q/k norm);
//! * the activation dtype is the dtype of the embedding rows: F16 in the packs, F32 in the dense
//!   test bundles.
//!
//! # Device
//!
//! The model lands on [`chime_candle::device::default_device`]: Metal on Apple targets unless
//! `ComputeDevice::Cpu` was selected through `CandleBackend::set_compute_device`, the CPU
//! elsewhere. The developer knob `CHIME_CANDLE_DEVICE=cpu|gpu` overrides that per process (the
//! gates of `candle-gates` and the benchmark use it to run the same binary on both devices); it
//! selects the device of the engine the caller already chose, never the engine.

use std::path::Path;

use chime_candle::{
    block::{BlockConfig, Qwen3Block},
    device::{
        DType, Device, Error, Tensor, default_device, manifests, prewarm, select, synchronize,
    },
    embedding::Embedding,
    loader::{RawTensors, load_raw_tensors_with, load_sharded_with, take},
    profile,
    quant::{Linear, QuantSpec},
};
use chime_nn::{ComputeDevice, QuantConfig};

use crate::{ModelConfig, NeuralError, QuantizationConfig};

/// Environment variable that overrides the device of a loaded model (`cpu`, `gpu` or `metal`).
pub(super) const DEVICE_ENV: &str = "CHIME_CANDLE_DEVICE";

/// A candle error as the seam's error type (`NnError::Backend { backend: "candle", .. }`).
#[allow(clippy::needless_pass_by_value)] // used as `.map_err(err)`
pub(super) fn err(e: Error) -> NeuralError {
    chime_candle::device::nn_error(e).into()
}

/// A failure that is not a candle error (bad input, impossible state).
pub(super) fn fail(message: impl Into<String>) -> NeuralError {
    NeuralError::Safetensors(message.into())
}

/// Where the weights come from.
#[derive(Debug, Clone, Copy)]
pub(super) enum Source<'a> {
    /// One safetensors file.
    File(&'a Path),
    /// A model directory: `model.safetensors`, or the shards of `model.safetensors.index.json`.
    Dir(&'a Path),
}

/// Everything [`super::lm::CandleLm`] needs from a weights file.
#[derive(Debug)]
pub(super) struct Weights {
    pub device: Device,
    /// Activation dtype (the dtype of the embedding rows).
    pub dtype: DType,
    pub embed: Embedding,
    /// The output head of the file (`lm_head`); `None` when the head is the tied embedding table.
    pub head: Option<Linear>,
    pub final_norm: Tensor,
    pub blocks: Vec<Qwen3Block>,
}

/// What `CHIME_CANDLE_DEVICE` asks for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DeviceChoice {
    /// The kit's policy (Metal on Apple targets unless the CPU was forced, else the CPU).
    Default,
    /// The CPU.
    Cpu,
    /// The GPU (an error when there is none).
    Gpu,
}

/// Parses the value of [`DEVICE_ENV`].
fn parse_device(value: Option<&str>) -> Result<DeviceChoice, NeuralError> {
    match value.map(str::trim) {
        None | Some("") => Ok(DeviceChoice::Default),
        Some(s) if s.eq_ignore_ascii_case("cpu") => Ok(DeviceChoice::Cpu),
        Some(s) if s.eq_ignore_ascii_case("gpu") || s.eq_ignore_ascii_case("metal") => {
            Ok(DeviceChoice::Gpu)
        }
        Some(s) => Err(fail(format!(
            "{DEVICE_ENV}=`{s}`: expected `cpu`, `gpu` or `metal`"
        ))),
    }
}

/// The device a model should be loaded on (see the module docs).
pub(super) fn resolve_device() -> Result<Device, NeuralError> {
    match parse_device(std::env::var(DEVICE_ENV).ok().as_deref())? {
        DeviceChoice::Default => Ok(default_device()),
        DeviceChoice::Cpu => select(ComputeDevice::Cpu).map_err(err),
        DeviceChoice::Gpu => select(ComputeDevice::Gpu).map_err(err),
    }
}

/// The layer hyperparameters of `cfg`.
pub(super) fn block_config(cfg: &ModelConfig) -> BlockConfig {
    BlockConfig {
        hidden: cfg.hidden_size,
        n_heads: cfg.num_attention_heads,
        n_kv_heads: cfg.num_key_value_heads,
        head_dim: cfg.effective_head_dim(),
        intermediate: cfg.intermediate_size,
        rms_eps: cfg.rms_norm_eps,
    }
}

/// Rejects configurations the kernels cannot run (and `config.json` typos) with a message that
/// names the field, instead of a shape error from deep inside a layer.
pub(super) fn validate(cfg: &ModelConfig) -> Result<(), NeuralError> {
    let bad = |what: String| Err(fail(format!("invalid model config: {what}")));
    if cfg.hidden_size == 0
        || cfg.intermediate_size == 0
        || cfg.num_hidden_layers == 0
        || cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || cfg.vocab_size == 0
    {
        return bad(format!(
            "hidden_size {}, intermediate_size {}, num_hidden_layers {}, num_attention_heads {}, \
             num_key_value_heads {} and vocab_size {} must all be positive",
            cfg.hidden_size,
            cfg.intermediate_size,
            cfg.num_hidden_layers,
            cfg.num_attention_heads,
            cfg.num_key_value_heads,
            cfg.vocab_size
        ));
    }
    if !cfg
        .num_attention_heads
        .is_multiple_of(cfg.num_key_value_heads)
    {
        return bad(format!(
            "{} query heads is not a multiple of {} key/value heads",
            cfg.num_attention_heads, cfg.num_key_value_heads
        ));
    }
    let head_dim = cfg.effective_head_dim();
    if head_dim == 0 || !head_dim.is_multiple_of(2) {
        return bad(format!(
            "head dimension {head_dim} must be even and positive"
        ));
    }
    if !(cfg.rms_norm_eps.is_finite() && cfg.rms_norm_eps > 0.0) {
        return bad(format!(
            "rms_norm_eps {} must be positive and finite",
            cfg.rms_norm_eps
        ));
    }
    if !(cfg.rope_theta.is_finite() && cfg.rope_theta > 1.0) {
        return bad(format!(
            "rope_theta {} must be finite and above 1",
            cfg.rope_theta
        ));
    }
    if let Some(z) = cfg.snlm_log_z
        && !z.is_finite()
    {
        return bad(format!("snlm_log_z {z} must be finite"));
    }
    Ok(())
}

/// A `config.json` quantization section as the kit's [`QuantSpec`]s: `(layers, embedding)`.
fn quant_specs(
    q: Option<QuantizationConfig>,
) -> Result<(Option<QuantSpec>, Option<QuantSpec>), NeuralError> {
    let Some(q) = q else {
        return Ok((None, None));
    };
    let spec = |bits: i32, group_size: i32| {
        QuantSpec::try_from(QuantConfig { group_size, bits }).map_err(err)
    };
    let layers = spec(q.bits, q.group_size)?;
    let embed_bits = q.embed_bits.unwrap_or(q.bits);
    // `embed_bits = 16` means "stored dense": the table has no `.scales` tensor and the spec is
    // not used.
    let embed = if embed_bits == 16 {
        None
    } else {
        Some(spec(
            embed_bits,
            q.embed_group_size.unwrap_or(q.group_size),
        )?)
    };
    Ok((Some(layers), embed))
}

/// Reads the tensors of `source` onto `device`.
fn read(source: Source<'_>, device: &Device, layers: usize) -> Result<RawTensors, NeuralError> {
    let options = Qwen3Block::load_options("model.layers", layers);
    match source {
        Source::File(path) => load_raw_tensors_with(path, device, &options),
        Source::Dir(dir) => load_sharded_with(dir, device, &options),
    }
    .map_err(err)
}

/// Loads the model of `cfg` from `source` onto the device of [`resolve_device`].
///
/// # Errors
///
/// Fails on an invalid config, an unreadable or malformed file, a missing tensor, or a tensor
/// whose shape disagrees with the config.
pub(super) fn load_weights(cfg: &ModelConfig, source: Source<'_>) -> Result<Weights, NeuralError> {
    let _profile = profile::scope("neural lm load");
    validate(cfg)?;
    let device = {
        let _span = profile::span("device");
        resolve_device()?
    };
    // The Metal pipelines of a beam step are created on background threads while the weights are
    // read, so the first query does not wait for the GPU compiler one kernel at a time. The
    // handle is dropped on purpose: the warm-up is best effort (a manifest that is out of date,
    // a failed pipeline or no GPU never fails a load), and it sits here and not in
    // `resolve_device` because the heads and the judge resolve the device too and need other
    // pipelines than the LM's.
    drop(prewarm(&device, manifests::PINYIN_LM));
    let mut raw = {
        let _span = profile::span("weights");
        read(source, &device, cfg.num_hidden_layers)?
    };
    let _span = profile::span("assemble");
    assemble(cfg, &mut raw, &device)
}

/// Assembles the model of `cfg` out of tensors that already live on `device`, consuming the ones
/// it uses from `raw` (the Tier-2 judge bundle keeps its score head in the same file).
///
/// # Errors
///
/// As [`load_weights`].
pub(super) fn assemble(
    cfg: &ModelConfig,
    raw: &mut RawTensors,
    device: &Device,
) -> Result<Weights, NeuralError> {
    validate(cfg)?;
    let (layer_spec, embed_spec) = quant_specs(cfg.quantization)?;

    let embed_span = profile::span("embedding");
    let embed = Embedding::load(raw, "model.embed_tokens", embed_spec).map_err(err)?;
    drop(embed_span);
    if embed.vocab_size() != cfg.vocab_size || embed.dim() != cfg.hidden_size {
        return Err(fail(format!(
            "model.embed_tokens is [{}, {}], config.json says vocab_size {} and hidden_size {}",
            embed.vocab_size(),
            embed.dim(),
            cfg.vocab_size,
            cfg.hidden_size
        )));
    }
    let final_norm = take(raw, "model.norm.weight").map_err(err)?;
    let head = if raw.contains_key("lm_head.weight") {
        Some(Linear::load(raw, "lm_head", embed_spec).map_err(err)?)
    } else {
        None
    };
    let block_cfg = block_config(cfg);
    // (no capacity from the count, which `config.json` can set to anything: the loop ends at the
    // first layer that the file lacks)
    let mut blocks = Vec::new();
    let layers_span = profile::span("layers");
    for idx in 0..cfg.num_hidden_layers {
        blocks.push(
            Qwen3Block::load(raw, &format!("model.layers.{idx}"), block_cfg, layer_spec)
                .map_err(err)?,
        );
    }
    drop(layers_span);
    // Materialize the fused projections now: a failure surfaces here, not in the first keystroke.
    let _sync = profile::span("synchronize");
    synchronize(device).map_err(err)?;
    Ok(Weights {
        dtype: embed.row_dtype(),
        device: device.clone(),
        embed,
        head,
        final_norm,
        blocks,
    })
}

#[cfg(test)]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
mod tests {
    use super::*;

    /// A way to break a valid config.
    type Break = fn(&mut ModelConfig);

    fn config() -> ModelConfig {
        ModelConfig {
            hidden_size: 32,
            intermediate_size: 64,
            num_hidden_layers: 2,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: Some(8),
            vocab_size: 48,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            quantization: None,
            conditioning: None,
            snlm_log_z: None,
        }
    }

    #[test]
    fn a_valid_config_passes_and_every_bad_field_is_named() {
        assert!(validate(&config()).is_ok());
        let cases: [(&str, Break); 7] = [
            ("positive", |c| c.num_hidden_layers = 0),
            ("multiple", |c| c.num_key_value_heads = 3),
            ("head dimension", |c| c.head_dim = Some(7)),
            ("rms_norm_eps", |c| c.rms_norm_eps = f32::NAN),
            ("rope_theta", |c| c.rope_theta = 0.5),
            ("snlm_log_z", |c| c.snlm_log_z = Some(f32::INFINITY)),
            ("positive", |c| c.vocab_size = 0),
        ];
        for (needle, break_it) in cases {
            let mut cfg = config();
            break_it(&mut cfg);
            let msg = validate(&cfg).expect_err("must be rejected").to_string();
            assert!(msg.contains(needle), "`{needle}` not in `{msg}`");
        }
    }

    #[test]
    fn the_device_override_is_parsed_strictly() {
        assert_eq!(parse_device(None).ok(), Some(DeviceChoice::Default));
        assert_eq!(parse_device(Some(" ")).ok(), Some(DeviceChoice::Default));
        assert_eq!(parse_device(Some("CPU")).ok(), Some(DeviceChoice::Cpu));
        assert_eq!(parse_device(Some("gpu")).ok(), Some(DeviceChoice::Gpu));
        assert_eq!(parse_device(Some("Metal")).ok(), Some(DeviceChoice::Gpu));
        let msg = parse_device(Some("cuda")).unwrap_err().to_string();
        assert!(
            msg.contains("CHIME_CANDLE_DEVICE") && msg.contains("cuda"),
            "{msg}"
        );
    }

    #[test]
    fn quantization_specs_follow_the_embedding_overrides() {
        assert_eq!(quant_specs(None).unwrap_or_default(), (None, None));
        let q = QuantizationConfig {
            group_size: 64,
            bits: 4,
            embed_bits: Some(8),
            embed_group_size: None,
        };
        let (layers, embed) = quant_specs(Some(q)).unwrap_or_default();
        assert_eq!(layers, Some(QuantSpec::new(4, 64)));
        assert_eq!(embed, Some(QuantSpec::new(8, 64)));
        let dense_embed = QuantizationConfig {
            embed_bits: Some(16),
            ..q
        };
        let (_, embed) = quant_specs(Some(dense_embed)).unwrap_or_default();
        assert_eq!(embed, None, "16 bits means a dense embedding table");
        let bad = QuantizationConfig { bits: 0, ..q };
        assert!(quant_specs(Some(bad)).is_err());
    }
}
