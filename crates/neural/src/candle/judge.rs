//! Candle bidirectional listwise Tier-2 judge (ownership: WS-E): the tensor half of the former
//! `BidirListwiseJudge` (`MlxJudge` in `mlx_impl.rs`).
//!
//! The shared Tier-2 logic (`tier2.rs`: tokenizer choice, `[bos] ctx |keys |1:cand1 |2:cand2 ...`
//! marker encoding, delta centering) hands this type the token ids and the positions of the
//! `|k:` markers; the judge runs ONE unmasked bidirectional forward over all of them and reads a
//! score off every marker position:
//!
//! ```text
//! ids [L] -> embedding (dense or affine-quantized; the judge has no lm_head)
//!         -> n x unmasked Qwen3 block (kit `BidirEncoder`, 4 to 8 layers) -> RMS norm -> [1, L, D]
//! rows at the markers -> f32 -> score_head: silu(x W0^T + b0) W2^T + b2 -> one raw score each
//! ```
//!
//! The backbone computes in the dtype of its embedding rows (F16 in the shipped judge bundles,
//! like the MLX engine); the score head is dense F32 either way, fed with the widened marker rows
//! (`MlpHead`). Detection of a judge bundle is header-only: a plain causal Tier-2 bundle (no
//! `score_head.0.weight`) answers `Ok(None)` without reading a tensor, so the caller falls through
//! to the causal path.
//!
//! No real judge bundle ships with the model packs; the gate is the synthetic one of
//! `conformance::write_synthetic_judge_bundle` (see `tests.rs`, E.3) plus the tests below.

use std::path::Path;

use chime_candle::{
    bidir::{BidirConfig, BidirEncoder, MlpHead, gather_rows},
    device::{Device, synchronize},
    embedding::Embedding,
    loader::{LoadOptions, load_raw_tensors_with},
    quant::QuantSpec,
};
use chime_nn::{QuantConfig, st_header::has_tensor};

use super::{
    lm::MAX_POSITIONS,
    loader::{block_config, err, fail, resolve_device, validate},
};
use crate::{ListwiseJudge, ModelConfig, NeuralError, QuantizationConfig};

/// The files a judge bundle may use, in the order `MlxJudge::try_load` probes them.
const JUDGE_FILES: [&str; 2] = ["judge_fp16.safetensors", "model.safetensors"];

/// Candle bidirectional listwise judge.
#[derive(Debug)]
pub struct CandleJudge {
    embed: Embedding,
    encoder: BidirEncoder,
    /// `score_head`: hidden -> hidden / 2 -> 1, F32.
    head: MlpHead,
}

/// The kit specs of the layers and of the embedding table of a `config.json` quantization
/// section (`embed_bits = 16` means "stored dense").
fn quant_specs(
    q: Option<QuantizationConfig>,
) -> Result<(Option<QuantSpec>, Option<QuantSpec>), NeuralError> {
    let Some(q) = q else {
        return Ok((None, None));
    };
    let spec = |bits: i32, group_size: i32| {
        QuantSpec::try_from(QuantConfig { group_size, bits }).map_err(err)
    };
    let embed_bits = q.embed_bits.unwrap_or(q.bits);
    let embed = if embed_bits == 16 {
        None
    } else {
        Some(spec(
            embed_bits,
            q.embed_group_size.unwrap_or(q.group_size),
        )?)
    };
    Ok((Some(spec(q.bits, q.group_size)?), embed))
}

impl CandleJudge {
    /// Loads the judge of `cfg` out of the safetensors file `path` onto `device`.
    ///
    /// # Errors
    ///
    /// Fails on an invalid config, an unreadable file, a missing tensor, or shapes that disagree
    /// with the config or with a one-score head.
    pub(super) fn load_on(
        path: &Path,
        cfg: &ModelConfig,
        device: &Device,
    ) -> Result<Self, NeuralError> {
        validate(cfg)?;
        let (layer_spec, embed_spec) = quant_specs(cfg.quantization)?;
        let mut raw =
            load_raw_tensors_with(path, device, &LoadOptions::new().with_bounds()).map_err(err)?;
        let head = MlpHead::load(&mut raw, "score_head").map_err(err)?;
        if head.in_features() != cfg.hidden_size || head.out_features() != 1 {
            return Err(fail(format!(
                "score_head is {} -> {}, expected {} -> 1",
                head.in_features(),
                head.out_features(),
                cfg.hidden_size
            )));
        }
        let embed = Embedding::load(&mut raw, "model.embed_tokens", embed_spec).map_err(err)?;
        if embed.vocab_size() != cfg.vocab_size || embed.dim() != cfg.hidden_size {
            return Err(fail(format!(
                "model.embed_tokens is [{}, {}], config.json says vocab_size {} and hidden_size {}",
                embed.vocab_size(),
                embed.dim(),
                cfg.vocab_size,
                cfg.hidden_size
            )));
        }
        let encoder = BidirEncoder::load(
            &mut raw,
            BidirConfig {
                block: block_config(cfg),
                layers: cfg.num_hidden_layers,
                rope_theta: cfg.rope_theta,
                max_positions: MAX_POSITIONS,
            },
            layer_spec,
            embed.row_dtype(),
        )
        .map_err(err)?;
        // Materialize the fused projections now: a failure surfaces at load, not in a keystroke.
        synchronize(device).map_err(err)?;
        Ok(Self {
            embed,
            encoder,
            head,
        })
    }

    /// The dtype the backbone computes in.
    #[cfg(test)]
    pub(super) fn dtype(&self) -> chime_candle::device::DType {
        self.encoder.dtype()
    }
}

impl ListwiseJudge for CandleJudge {
    fn try_load(model_dir: &Path, cfg: &ModelConfig) -> Result<Option<Self>, NeuralError> {
        let Some(st_path) = JUDGE_FILES
            .into_iter()
            .map(|name| model_dir.join(name))
            .find(|p| p.is_file())
        else {
            return Ok(None);
        };
        // Header-only detection: nothing of a (possibly 1+ GB) causal Tier-2 bundle is read.
        if !has_tensor(&st_path, "score_head.0.weight")? {
            return Ok(None);
        }
        Self::load_on(&st_path, cfg, &resolve_device()?).map(Some)
    }

    fn score_markers(&self, ids: &[u32], markers: &[usize]) -> Result<Vec<f32>, NeuralError> {
        if ids.is_empty() {
            return Err(fail("forward_hidden_sequence requires non-empty tokens"));
        }
        if markers.is_empty() {
            return Ok(Vec::new());
        }
        // One embedding gather (ids clamped to the table, like MLX), one multi-layer unmasked pass,
        // one gather of the marker rows (widened to F32) and one read-back of the scores.
        self.embed
            .lookup_batch(ids, 1, ids.len())
            .and_then(|h| self.encoder.forward(&h))
            .and_then(|hidden| gather_rows(&hidden, markers))
            .and_then(|rows| self.head.forward(&rows))
            .and_then(|scores| scores.flatten_all())
            .and_then(|scores| scores.to_vec1::<f32>())
            .map_err(err)
    }
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::too_many_lines
)]
mod tests {
    use std::path::PathBuf;

    use chime_candle::device::{DType, Tensor, name};

    use super::*;
    use crate::{
        TinyModelBuilder,
        candle::heads::test_devices,
        conformance::{JudgeDtype, SyntheticJudge, write_synthetic_judge_bundle},
    };

    fn bundle(dtype: JudgeDtype) -> (tempfile::TempDir, SyntheticJudge) {
        let dir = tempfile::tempdir().unwrap();
        let b = write_synthetic_judge_bundle(dir.path(), 20_261_204, dtype).unwrap();
        (dir, b)
    }

    /// The ids of a sequence of `n` tokens of the synthetic vocabulary.
    fn ids(b: &SyntheticJudge, n: u32, salt: u32) -> Vec<u32> {
        let v = u32::try_from(b.vocab.len()).unwrap();
        (0..n).map(|i| (i * 7 + salt) % v).collect()
    }

    fn max_diff(a: &[f32], b: &[f32]) -> f32 {
        assert_eq!(a.len(), b.len());
        a.iter()
            .zip(b)
            .map(|(x, y)| {
                let d = (x - y).abs();
                assert!(!d.is_nan(), "NaN in {a:?} vs {b:?}");
                d
            })
            .fold(0.0, f32::max)
    }

    /// A safetensors file that is nothing but a header (`entries` is the JSON object): a loader
    /// that read tensor data would fail on it, a header probe cannot tell.
    fn header_only(path: &Path, entries: &str) {
        let mut bytes = (entries.len() as u64).to_le_bytes().to_vec();
        bytes.extend_from_slice(entries.as_bytes());
        std::fs::write(path, bytes).unwrap();
    }

    /// Detection looks at the header of the first candidate file only, never at tensor data.
    #[test]
    fn detection_is_header_only_and_follows_the_probe_order() {
        let (_keep, judge) = bundle(JudgeDtype::F32);
        let cfg = &judge.config;

        // nothing there, a plain causal bundle, a causal-looking file that is only a header
        let empty = tempfile::tempdir().unwrap();
        assert!(CandleJudge::try_load(empty.path(), cfg).unwrap().is_none());
        let causal = tempfile::tempdir().unwrap();
        TinyModelBuilder::write_demo_bundle(causal.path(), &[("端侧", "量化")]).unwrap();
        let causal_cfg: ModelConfig =
            serde_json::from_slice(&std::fs::read(causal.path().join("config.json")).unwrap())
                .unwrap();
        assert!(
            CandleJudge::try_load(causal.path(), &causal_cfg)
                .unwrap()
                .is_none()
        );
        let big = tempfile::tempdir().unwrap();
        header_only(
            &big.path().join("model.safetensors"),
            r#"{"model.embed_tokens.weight": {"dtype": "F32", "shape": [1000000, 1000], "data_offsets": [0, 4000000000]}}"#,
        );
        assert!(
            CandleJudge::try_load(big.path(), cfg).unwrap().is_none(),
            "a 4 GB causal bundle (header only here) must be rejected without reading it"
        );

        // a file that announces a score head but cannot be loaded is an error, not `None`
        let broken = tempfile::tempdir().unwrap();
        header_only(
            &broken.path().join("judge_fp16.safetensors"),
            r#"{"score_head.0.weight": {"dtype": "F32", "shape": [16, 32], "data_offsets": [0, 2048]}}"#,
        );
        assert!(CandleJudge::try_load(broken.path(), cfg).is_err());

        // the judge, under both file names
        let named = |file: &str| {
            let dir = tempfile::tempdir().unwrap();
            std::fs::copy(&judge.weights, dir.path().join(file)).unwrap();
            dir
        };
        for file in JUDGE_FILES {
            let dir = named(file);
            let loaded = CandleJudge::try_load(dir.path(), cfg).unwrap();
            assert!(loaded.is_some(), "{file}");
            assert_eq!(loaded.unwrap().dtype(), DType::F32);
        }
        // like the MLX probe, only the FIRST file that exists is looked at
        let both = named("model.safetensors");
        std::fs::copy(
            causal.path().join("model.safetensors"),
            both.path().join("judge_fp16.safetensors"),
        )
        .unwrap();
        assert!(CandleJudge::try_load(both.path(), cfg).unwrap().is_none());
    }

    /// The scores follow the markers they are asked for: one pass, any subset, any order, repeats,
    /// bitwise repeatable, and the unmasked attention lets the last token move the first marker.
    #[test]
    fn scores_follow_the_markers_and_are_independent_of_the_batch() {
        for device in test_devices() {
            let (_keep, b) = bundle(JudgeDtype::F32);
            let judge = CandleJudge::load_on(&b.weights, &b.config, &device).unwrap();
            let seq = ids(&b, 12, 3);
            let all = judge.score_markers(&seq, &[2, 5, 9]).unwrap();
            assert_eq!(all.len(), 3);
            let tag = name(&device);
            for (i, m) in [2usize, 5, 9].into_iter().enumerate() {
                let one = judge.score_markers(&seq, &[m]).unwrap();
                assert!(max_diff(&one, &all[i..=i]) < 1e-5, "{tag}: marker {m}");
            }
            let rev = judge.score_markers(&seq, &[9, 5, 2]).unwrap();
            assert!(max_diff(&rev, &[all[2], all[1], all[0]]) < 1e-5, "{tag}");
            let dup = judge.score_markers(&seq, &[5, 5]).unwrap();
            assert_eq!(dup[0].to_bits(), dup[1].to_bits());
            let again = judge.score_markers(&seq, &[2, 5, 9]).unwrap();
            assert!(
                all.iter()
                    .zip(&again)
                    .all(|(a, b)| a.to_bits() == b.to_bits()),
                "{tag}: not repeatable"
            );
            assert!(all.iter().all(|s| s.is_finite()));
            let spread = all.iter().copied().fold(f32::MIN, f32::max)
                - all.iter().copied().fold(f32::MAX, f32::min);
            assert!(spread > 1e-2, "{tag}: the markers score alike ({all:?})");

            // bidirectional: changing the LAST token moves the score of marker 0
            let mut flipped = seq.clone();
            let v = u32::try_from(b.vocab.len()).unwrap();
            *flipped.last_mut().unwrap() = (seq[11] + 11) % v;
            let moved = judge.score_markers(&flipped, &[2]).unwrap();
            assert!((moved[0] - all[0]).abs() > 1e-2, "{tag}: a causal pass");

            // ids beyond the vocabulary are clamped to the last row (MLX's rule)
            let mut high = seq.clone();
            high[4] = v + 1000;
            let mut last_row = seq.clone();
            last_row[4] = v - 1;
            assert_eq!(
                judge.score_markers(&high, &[2, 9]).unwrap(),
                judge.score_markers(&last_row, &[2, 9]).unwrap(),
                "{tag}"
            );
        }
    }

    /// A judge never panics: bad requests are errors that say what is wrong.
    #[test]
    fn bad_requests_are_errors() {
        let (_keep, b) = bundle(JudgeDtype::F32);
        let judge = CandleJudge::load_on(&b.weights, &b.config, &Device::Cpu).unwrap();
        let seq = ids(&b, 6, 1);
        let err = judge.score_markers(&[], &[0]).unwrap_err().to_string();
        assert!(err.contains("non-empty"), "{err}");
        assert_eq!(judge.score_markers(&seq, &[]).unwrap(), Vec::<f32>::new());
        for bad in [vec![6], vec![0, 100], vec![usize::MAX]] {
            let err = judge.score_markers(&seq, &bad).unwrap_err().to_string();
            assert!(err.contains("outside the sequence"), "{bad:?}: {err}");
        }
        // longer than the rotary tables: an error, not a clamp
        let long = vec![1u32; MAX_POSITIONS + 1];
        let err = judge.score_markers(&long, &[0]).unwrap_err().to_string();
        assert!(err.contains(&MAX_POSITIONS.to_string()), "{err}");
        // and the judge still works afterwards
        assert_eq!(judge.score_markers(&seq, &[0, 5]).unwrap().len(), 2);
    }

    /// The CPU and the GPU compute the same scores (F32: kernel noise; F16: the rounding of the
    /// activations differs by kernel).
    #[test]
    fn the_devices_agree() {
        // observed on an M5 Max: F32 8e-7, F16 4e-3 (the activations are rounded to half precision
        // by kernels that differ between the devices, and between GPU generations)
        for (dtype, tol) in [(JudgeDtype::F32, 1e-5_f32), (JudgeDtype::F16, 2e-2)] {
            let (_keep, b) = bundle(dtype);
            let seq = ids(&b, 20, 5);
            let markers = [1, 8, 15, 19];
            let mut reference: Option<Vec<f32>> = None;
            for device in test_devices() {
                let judge = CandleJudge::load_on(&b.weights, &b.config, &device).unwrap();
                let want_dtype = if dtype == JudgeDtype::F32 {
                    DType::F32
                } else {
                    DType::F16
                };
                assert_eq!(judge.dtype(), want_dtype, "the backbone follows the file");
                let got = judge.score_markers(&seq, &markers).unwrap();
                if let Some(first) = &reference {
                    let d = max_diff(first, &got);
                    eprintln!("{dtype:?}: {} vs cpu {d:.2e}", name(&device));
                    assert!(d < tol, "{dtype:?} on {}: {d:e}", name(&device));
                } else {
                    reference = Some(got);
                }
            }
        }
    }

    /// Writes `tensors` (U32 or F32) as a safetensors file.
    fn save(tensors: &[(String, Tensor)], path: &Path) {
        use safetensors::{Dtype, tensor::TensorView};

        let owned: Vec<(String, Dtype, Vec<usize>, Vec<u8>)> = tensors
            .iter()
            .map(|(name, t)| {
                let flat = t.flatten_all().unwrap();
                let (dtype, bytes): (Dtype, Vec<u8>) = match t.dtype() {
                    DType::U32 => (
                        Dtype::U32,
                        flat.to_vec1::<u32>()
                            .unwrap()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ),
                    DType::F32 => (
                        Dtype::F32,
                        flat.to_vec1::<f32>()
                            .unwrap()
                            .iter()
                            .flat_map(|v| v.to_le_bytes())
                            .collect(),
                    ),
                    other => panic!("no test file with {other:?}"),
                };
                (name.clone(), dtype, t.dims().to_vec(), bytes)
            })
            .collect();
        let views: Vec<(String, TensorView<'_>)> = owned
            .iter()
            .map(|(n, d, s, b)| (n.clone(), TensorView::new(*d, s.clone(), b).unwrap()))
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }

    /// A QUANTIZED judge (4-bit g32 layers, 8-bit g32 embedding table, as `config.json` says)
    /// against the dense reference holding the dequantized weights: the quantized path of the
    /// judge (specs, packed loading, fused projections, quantized embedding gather) end to end.
    #[test]
    fn a_quantized_judge_equals_the_reference_on_its_dequantized_weights() {
        use chime_candle::quant::AffineQTensor;
        use chime_nn::st_header::read_all_f32;

        use crate::{NeuralBackend, ref_backend::RefBackend};

        let (_keep, b) = bundle(JudgeDtype::F32);
        let mut quantized = Vec::new();
        let mut dequantized = Vec::new();
        for (name, (shape, data)) in read_all_f32(&b.weights).unwrap() {
            let t = Tensor::from_slice(&data, shape.clone(), &Device::Cpu).unwrap();
            let bits = if name == "model.embed_tokens.weight" {
                8
            } else {
                4
            };
            if name.contains("_proj.") || name == "model.embed_tokens.weight" {
                let q = AffineQTensor::quantize(&t, bits, 32).unwrap();
                let stem = name.strip_suffix(".weight").unwrap();
                quantized.push((format!("{stem}.weight"), q.weight().clone()));
                quantized.push((format!("{stem}.scales"), q.scales().clone()));
                quantized.push((format!("{stem}.biases"), q.biases().clone()));
                dequantized.push((name, q.dequantize(DType::F32).unwrap()));
            } else {
                quantized.push((name.clone(), t.clone()));
                dequantized.push((name, t));
            }
        }
        let quant_dir = tempfile::tempdir().unwrap();
        let dense_dir = tempfile::tempdir().unwrap();
        save(&quantized, &quant_dir.path().join("judge_fp16.safetensors"));
        save(
            &dequantized,
            &dense_dir.path().join("judge_fp16.safetensors"),
        );
        let quant_cfg = ModelConfig {
            quantization: Some(QuantizationConfig {
                group_size: 32,
                bits: 4,
                embed_bits: Some(8),
                embed_group_size: None,
            }),
            ..b.config.clone()
        };
        let reference = <<RefBackend as NeuralBackend>::Judge as ListwiseJudge>::try_load(
            dense_dir.path(),
            &b.config,
        )
        .unwrap()
        .expect("the dense reference of the dequantized bundle");
        for device in test_devices() {
            let judge = CandleJudge::load_on(
                &quant_dir.path().join("judge_fp16.safetensors"),
                &quant_cfg,
                &device,
            )
            .unwrap();
            assert_eq!(judge.dtype(), DType::F32, "the backbone follows the scales");
            let mut worst = 0f32;
            for (n, salt, markers) in [
                (12, 3, vec![2usize, 5, 9]),
                (20, 5, vec![1, 8, 19]),
                (4, 17, vec![3]),
            ] {
                let seq = ids(&b, n, salt);
                let got = judge.score_markers(&seq, &markers).unwrap();
                let want = reference.score_markers(&seq, &markers).unwrap();
                worst = worst.max(max_diff(&got, &want));
            }
            eprintln!(
                "quantized judge on {}: worst |d| {worst:.2e}",
                name(&device)
            );
            // observed 2e-6 on both devices (F32 kernels against the dequantized dense weights)
            assert!(worst < 2e-5, "{}: {worst:e}", name(&device));
        }
        // the dense config does not fit the packed file: an error, not garbage
        assert!(
            CandleJudge::load_on(
                &quant_dir.path().join("judge_fp16.safetensors"),
                &b.config,
                &Device::Cpu
            )
            .is_err()
        );
    }

    /// Shapes that do not fit the config are errors that name the tensor.
    #[test]
    fn a_bundle_that_does_not_fit_its_config_is_rejected() {
        let (_keep, b) = bundle(JudgeDtype::F32);
        let load = |cfg: &ModelConfig| CandleJudge::load_on(&b.weights, cfg, &Device::Cpu);
        let mut wide = b.config.clone();
        wide.hidden_size += 8;
        let err = load(&wide).unwrap_err().to_string();
        assert!(err.contains("score_head"), "{err}");
        let mut vocab = b.config.clone();
        vocab.vocab_size += 1;
        let err = load(&vocab).unwrap_err().to_string();
        assert!(err.contains("model.embed_tokens"), "{err}");
        let mut deep = b.config.clone();
        deep.num_hidden_layers += 1;
        let err = load(&deep).unwrap_err().to_string();
        assert!(err.contains("model.layers.2"), "{err}");
        let mut bad = b.config.clone();
        bad.num_key_value_heads = 3;
        assert!(load(&bad).is_err());
        assert!(
            CandleJudge::load_on(
                &PathBuf::from("/nonexistent/judge.safetensors"),
                &b.config,
                &Device::Cpu
            )
            .is_err()
        );
        assert!(load(&b.config).is_ok());
    }

    #[test]
    fn quantization_specs_follow_the_embedding_overrides() {
        assert_eq!(quant_specs(None).unwrap(), (None, None));
        let q = QuantizationConfig {
            group_size: 64,
            bits: 4,
            embed_bits: Some(8),
            embed_group_size: None,
        };
        let (layers, embed) = quant_specs(Some(q)).unwrap();
        assert_eq!(layers, Some(QuantSpec::new(4, 64)));
        assert_eq!(embed, Some(QuantSpec::new(8, 64)));
        let dense_embed = QuantizationConfig {
            embed_bits: Some(16),
            ..q
        };
        assert_eq!(quant_specs(Some(dense_embed)).unwrap().1, None);
        let own_group = QuantizationConfig {
            embed_group_size: Some(32),
            embed_bits: None,
            ..q
        };
        assert_eq!(
            quant_specs(Some(own_group)).unwrap().1,
            Some(QuantSpec::new(4, 32))
        );
        assert!(quant_specs(Some(QuantizationConfig { bits: 0, ..q })).is_err());
    }
}
