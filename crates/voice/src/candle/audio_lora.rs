//! External `LoRA` overlays of the candle audio tower (ownership: WS-V1).
//!
//! The candle twin of `load_lora_overlays` in `model.rs`: a voice pack may carry low-rank
//! adapters next to its quantized `model.safetensors`, `<pack>/lora.safetensors` and every file
//! of `<pack>/adapters/*.safetensors` in sorted order (accent packs, domain packs, personal
//! adapters). The base weights are never modified: each adapter becomes a static overlay
//! (`A^T` `[in, r]`, `B^T * scale` `[r, out]`, both `f16`) that the projection it names adds on
//! top of its quantized matmul, `y = x W^T + sum_i (x A_i^T) (B_i^T s_i) (+ bias)`.
//! The shipped `acoustic_enc_r24` adapter of the Pro pack (rank 24, alpha 24, scale 1.0) touches
//! `audio_tower.layers.16..=23.self_attn.{q,k,v,out}_proj` only (32 modules).
//!
//! # Rules mirrored from the MLX device (`golden/voice/ARCHITECTURE.md` section 4.3)
//!
//! * Key spellings are those of `crate::model_config::parse_lora_tensor_key`: `HuggingFace` PEFT
//!   (`base_model.model.thinker.<p>.lora_A.weight`) and compact MLX (`<p>.lora_a`); a projection
//!   gets an overlay only when both its `A` and its `B` tensor exist.
//! * The scale of an adapter is `<stem>.json` / `lora_config.json` `scale`, else `alpha / rank`
//!   (the json rank when positive, the shape of `A` when the json has none; a json rank of 0 is not
//!   a divisor and gives 1), else 1.
//! * `B` is multiplied by the scale in `f16` (the product of two `f16` values is exact in `f32`, so
//!   this is one rounding, as on the GPU) only when `|scale - 1| > 1e-6`; the scale is then part of
//!   the matrix and the overlay is applied with the factor 1.
//! * Several adapters touching one projection stack in mount order.
//! * An adapter counts as loaded (its file stem joins [`LoadedOverlays::names`], which feeds
//!   `AsrLoadInfo::lora_names` and the model version `<pack>+lora:<stems>`) when it attached at
//!   least one overlay.
//!
//! The matrices are prepared on the host (the `f16` scaling happens in one place whatever the
//! device) and then moved to the device of the projections: `f16` on a GPU, `f32` on the CPU,
//! whose matmul has no half-precision kernel.
//!
//! # For WS-V2
//!
//! [`load_overlays`] takes a prefix filter, so the decoder loader can reuse it as it is
//! (`|p| p.starts_with("model.")`): every adapter file is then read once per call and the
//! overlays are keyed by the projection prefix the decoder asks for (`remove(prefix)`). The
//! decoder's `q`, `k`, `v` (and `gate`, `up`) overlays stay separate because those projections
//! are fused. `AsrLoadInfo::lora_names` is the union of the names of the audio and the decoder
//! calls, in adapter order, without duplicates (an adapter that attached both kinds is listed
//! once, exactly as the MLX device lists it).

// Remove when `CandleAsrDevice` (WS-V2) mounts the audio tower: until then only the tests use it.
#![allow(dead_code)]

use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};

use chime_candle::{
    device::{DType, Device, Result as DeviceResult, Tensor},
    loader::load_raw_tensors,
    lora::LoraOverlay,
};

use crate::{
    VoiceError,
    model_config::{LoraAdapterConfig, parse_lora_tensor_key},
};

/// Overlays by the prefix of the projection they apply to (`audio_tower.layers.16.self_attn.
/// q_proj`), each list in adapter mount order.
pub(super) type OverlayMap = std::collections::HashMap<String, Vec<LoraOverlay>>;

/// A scale closer to 1 than this is not folded into `B` (the MLX device's rule).
const UNIT_SCALE_EPSILON: f32 = 1e-6;

/// What [`load_overlays`] found.
#[derive(Debug, Default)]
pub(super) struct LoadedOverlays {
    /// The overlays that passed the prefix filter, by projection prefix.
    pub(super) overlays: OverlayMap,
    /// File stems of the adapters that attached at least one of them, in mount order.
    pub(super) names: Vec<String>,
}

/// A device or file failure of the adapter loader as the voice engine reports it.
fn lora_err(context: &str, e: impl std::fmt::Display) -> VoiceError {
    VoiceError::Backend {
        backend: "candle",
        message: format!("{context}: {e}"),
    }
}

/// The `LoRA` files of a pack in mount order: `<dir>/lora.safetensors`, then the sorted
/// `<dir>/adapters/*.safetensors` (symbolic links are followed).
pub(super) fn adapter_files(dir: &Path) -> Vec<PathBuf> {
    let mut files = Vec::new();
    let single = dir.join("lora.safetensors");
    if single.is_file() {
        files.push(single);
    }
    let adapters = dir.join("adapters");
    if adapters.is_dir()
        && let Ok(entries) = fs::read_dir(&adapters)
    {
        let mut found: Vec<PathBuf> = entries
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file() && p.extension().is_some_and(|ext| ext == "safetensors"))
            .collect();
        found.sort();
        files.extend(found);
    }
    files
}

/// The scale metadata of the adapter at `path`: its own `<stem>.json` when it exists, else the
/// pack's `lora_config.json`, else the defaults. A file that does not parse counts as absent
/// fields (the MLX device does not fall back to the second file then).
fn adapter_config(dir: &Path, path: &Path) -> LoraAdapterConfig {
    let own = path.with_extension("json");
    let fallback = dir.join("lora_config.json");
    let source = if own.is_file() {
        own
    } else if fallback.is_file() {
        fallback
    } else {
        return LoraAdapterConfig::default();
    };
    fs::read_to_string(source)
        .ok()
        .and_then(|s| serde_json::from_str(&s).ok())
        .unwrap_or_default()
}

/// The factor applied to `B`: the configured `scale`, else `alpha / rank`, else 1.
#[allow(clippy::cast_precision_loss)]
fn adapter_scale(cfg: &LoraAdapterConfig, rank_of_a: usize) -> f32 {
    cfg.scale.unwrap_or(match (cfg.alpha, cfg.rank) {
        (Some(alpha), Some(r)) if r > 0 => alpha / (r as f32),
        (Some(alpha), None) => alpha / (rank_of_a as f32),
        _ => 1.0,
    })
}

/// `B * scale` in `f16` (a plain `f16` copy of `B` for a unit scale).
fn scaled_b(b: &Tensor, scale: f32) -> DeviceResult<Tensor> {
    let b16 = b.to_dtype(DType::F16)?;
    if (scale - 1.0).abs() > UNIT_SCALE_EPSILON {
        let factor = Tensor::new(&[scale], &Device::Cpu)?.to_dtype(DType::F16)?;
        b16.broadcast_mul(&factor)
    } else {
        Ok(b16)
    }
}

/// Reads the adapters of the pack at `dir` and returns the overlays of the projections whose
/// prefix satisfies `keep`, as `act_dtype` matrices on `device`.
///
/// `act_dtype` is the activation dtype of the projections (`F16` on a GPU, `F32` on the CPU).
/// A pack without adapter files yields an empty result.
///
/// # Errors
///
/// Fails when an adapter file cannot be read or holds a tensor that is not a 2-D matrix, when
/// the ranks of a pair disagree, or on a device error.
pub(super) fn load_overlays(
    dir: &Path,
    act_dtype: DType,
    device: &Device,
    keep: impl Fn(&str) -> bool,
) -> Result<LoadedOverlays, VoiceError> {
    let mut loaded = LoadedOverlays::default();
    for path in adapter_files(dir) {
        let cfg = adapter_config(dir, &path);
        let raw = load_raw_tensors(&path, &Device::Cpu)
            .map_err(|e| lora_err(&format!("loading LoRA {}", path.display()), e))?;
        // (A, B) by prefix; the BTreeMap makes the attach order independent of the hash seed.
        let mut pairs: BTreeMap<String, (Option<Tensor>, Option<Tensor>)> = BTreeMap::new();
        for (key, tensor) in raw {
            if let Some((prefix, is_b)) = parse_lora_tensor_key(&key)
                && keep(&prefix)
            {
                let entry = pairs.entry(prefix).or_default();
                if is_b {
                    entry.1 = Some(tensor);
                } else {
                    entry.0 = Some(tensor);
                }
            }
        }
        let mut attached = false;
        for (prefix, pair) in pairs {
            let (Some(a), Some(b)) = pair else {
                continue;
            };
            let context = format!("LoRA {} `{prefix}`", path.display());
            let rank = a.dims().first().copied().unwrap_or(1).max(1);
            let scale = adapter_scale(&cfg, rank);
            let overlay = scaled_b(&b, scale)
                .and_then(|b_scaled| LoraOverlay::from_raw(&a, &b_scaled, act_dtype))
                .and_then(|o| {
                    Ok(LoraOverlay {
                        a_t: o.a_t.to_device(device)?,
                        b_t: o.b_t.to_device(device)?,
                    })
                })
                .map_err(|e| lora_err(&context, e))?;
            loaded.overlays.entry(prefix).or_default().push(overlay);
            attached = true;
        }
        if attached {
            let name = path
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or("lora")
                .to_string();
            loaded.names.push(name);
        }
    }
    Ok(loaded)
}

/// The overlays of the audio tower: the projections under `audio_tower.` (the acoustic-encoder
/// adapter of the Pro pack, accent adapters trained on the encoder).
///
/// # Errors
///
/// As [`load_overlays`].
pub(super) fn load_audio_overlays(
    dir: &Path,
    act_dtype: DType,
    device: &Device,
) -> Result<LoadedOverlays, VoiceError> {
    load_overlays(dir, act_dtype, device, |p| p.starts_with("audio_tower."))
}

#[cfg(test)]
#[allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::float_cmp,
    clippy::too_many_lines
)]
mod tests {
    use chime_candle::{device::select, lora::apply_loras};
    use chime_nn::ComputeDevice;
    use safetensors::{Dtype, tensor::TensorView};

    use super::*;

    /// One adapter tensor: name, shape, values (stored as `f32`, the loader casts to `f16`).
    type Entry<'a> = (&'a str, Vec<usize>, Vec<f32>);

    fn write_adapter(path: &Path, entries: &[Entry<'_>]) {
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let bytes: Vec<Vec<u8>> = entries
            .iter()
            .map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect())
            .collect();
        let views: Vec<(String, TensorView<'_>)> = entries
            .iter()
            .zip(&bytes)
            .map(|((n, s, _), b)| {
                (
                    (*n).to_string(),
                    TensorView::new(Dtype::F32, s.clone(), b).unwrap(),
                )
            })
            .collect();
        safetensors::serialize_to_file(views, None, path).unwrap();
    }

    /// `A [rank, in]` and `B [out, rank]` entries of one projection in PEFT spelling.
    fn peft_pair<'a>(
        names: (&'a str, &'a str),
        (rank, n_in, n_out): (usize, usize, usize),
        seed: f32,
    ) -> [Entry<'a>; 2] {
        let a: Vec<f32> = (0..rank * n_in)
            .map(|i| ((i % 7) as f32 - 3.0) * 0.125 + seed)
            .collect();
        let b: Vec<f32> = (0..n_out * rank)
            .map(|i| ((i % 5) as f32 - 2.0) * 0.25)
            .collect();
        [
            (names.0, vec![rank, n_in], a),
            (names.1, vec![n_out, rank], b),
        ]
    }

    fn devices() -> Vec<Device> {
        let mut v = vec![Device::Cpu];
        if std::env::var("CHIME_TEST_DEVICES").is_ok_and(|s| s == "cpu") {
            return v;
        }
        if let Ok(gpu) = select(ComputeDevice::Gpu) {
            v.push(gpu);
        }
        v
    }

    fn host(t: &Tensor) -> Vec<f32> {
        t.to_device(&Device::Cpu)
            .and_then(|t| t.to_dtype(DType::F32))
            .and_then(|t| t.flatten_all())
            .and_then(|t| t.to_vec1::<f32>())
            .unwrap()
    }

    const Q0: &str = "audio_tower.layers.0.self_attn.q_proj";
    const FC1: &str = "audio_tower.layers.1.fc1";

    #[test]
    fn adapters_are_mounted_in_the_order_of_the_reference_device() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(adapter_files(dir.path()).len(), 0);
        for rel in [
            "adapters/b.safetensors",
            "adapters/a.safetensors",
            "adapters/notes.txt",
            "adapters/c.json",
            "lora.safetensors",
        ] {
            let p = dir.path().join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(p, b"x").unwrap();
        }
        let names: Vec<String> = adapter_files(dir.path())
            .iter()
            .map(|p| p.strip_prefix(dir.path()).unwrap().display().to_string())
            .collect();
        assert_eq!(
            names,
            [
                "lora.safetensors",
                "adapters/a.safetensors",
                "adapters/b.safetensors"
            ]
        );
    }

    #[test]
    fn peft_and_compact_spellings_attach_and_filters_apply() {
        let dir = tempfile::tempdir().unwrap();
        let [a0, b0] = peft_pair(
            (
                "base_model.model.thinker.audio_tower.layers.0.self_attn.q_proj.lora_A.weight",
                "base_model.model.thinker.audio_tower.layers.0.self_attn.q_proj.lora_B.weight",
            ),
            (2, 8, 4),
            0.0,
        );
        let [a1, b1] = peft_pair(
            (
                "audio_tower.layers.1.fc1.lora_a",
                "audio_tower.layers.1.fc1.lora_b",
            ),
            (3, 8, 6),
            0.5,
        );
        let [a2, _] = peft_pair(
            ("audio_tower.layers.2.fc1.lora_A", "unused"),
            (2, 8, 4),
            0.0,
        );
        let [a3, b3] = peft_pair(
            (
                "model.layers.0.self_attn.q_proj.lora_A.weight",
                "model.layers.0.self_attn.q_proj.lora_B.weight",
            ),
            (2, 8, 4),
            0.0,
        );
        let entries = [a0, b0, a1, b1, a2, a3, b3];
        write_adapter(&dir.path().join("adapters/acoustic.safetensors"), &entries);
        for device in devices() {
            let dtype = if device.is_cpu() {
                DType::F32
            } else {
                DType::F16
            };
            let audio = load_audio_overlays(dir.path(), dtype, &device).unwrap();
            let mut keys: Vec<&String> = audio.overlays.keys().collect();
            keys.sort();
            // the lone A of layer 2 and the decoder projection are not attached
            assert_eq!(keys, [&Q0.to_string(), &FC1.to_string()]);
            assert_eq!(audio.names, ["acoustic"]);
            let q = &audio.overlays[Q0][0];
            assert_eq!(
                (
                    q.a_t.dims(),
                    q.b_t.dims(),
                    q.a_t.dtype(),
                    q.rank(),
                    q.in_features(),
                    q.out_features()
                ),
                (&[8, 2][..], &[2, 4][..], dtype, 2, 8, 4)
            );
            assert_eq!(audio.overlays[FC1][0].rank(), 3);
            assert!(q.a_t.device().same_device(&device));

            let decoder =
                load_overlays(dir.path(), dtype, &device, |p| p.starts_with("model.")).unwrap();
            let keys: Vec<&String> = decoder.overlays.keys().collect();
            assert_eq!(keys, [&"model.layers.0.self_attn.q_proj".to_string()]);
            assert_eq!(decoder.names, ["acoustic"]);

            // nothing selected: the adapter is not counted as loaded
            let none = load_overlays(dir.path(), dtype, &device, |_| false).unwrap();
            assert!(none.overlays.is_empty() && none.names.is_empty());
        }
    }

    /// The `B^T` values of the first overlay of `prefix`.
    fn b_values(loaded: &LoadedOverlays, prefix: &str) -> Vec<f32> {
        host(&loaded.overlays[prefix][0].b_t)
    }

    #[test]
    fn the_scale_folds_into_b_by_the_reference_rules() {
        // B^T of the pair below: [rank 2, out 4], values of `peft_pair`.
        let write = |dir: &Path, name: &str| {
            let [a, b] = peft_pair(
                (
                    "audio_tower.layers.0.fc1.lora_A",
                    "audio_tower.layers.0.fc1.lora_B",
                ),
                (2, 8, 4),
                0.0,
            );
            write_adapter(&dir.join(name), &[a, b]);
        };
        let unit = {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), "lora.safetensors");
            b_values(
                &load_audio_overlays(dir.path(), DType::F32, &Device::Cpu).unwrap(),
                "audio_tower.layers.0.fc1",
            )
        };
        let scaled = |config_name: &str, config: &str, adapter: &str| {
            let dir = tempfile::tempdir().unwrap();
            write(dir.path(), adapter);
            fs::write(dir.path().join(config_name), config).unwrap();
            b_values(
                &load_audio_overlays(dir.path(), DType::F32, &Device::Cpu).unwrap(),
                "audio_tower.layers.0.fc1",
            )
        };
        let times = |f: f32| -> Vec<f32> { unit.iter().map(|v| v * f).collect() };
        // `scale` wins over alpha / rank
        assert_eq!(
            scaled(
                "lora.json",
                r#"{"scale": 0.5, "alpha": 8.0, "rank": 2}"#,
                "lora.safetensors"
            ),
            times(0.5)
        );
        // alpha / rank
        assert_eq!(
            scaled(
                "lora.json",
                r#"{"alpha": 8.0, "rank": 4}"#,
                "lora.safetensors"
            ),
            times(2.0)
        );
        // alpha alone divides by the rank of A (2)
        assert_eq!(
            scaled("lora.json", r#"{"alpha": 6.0}"#, "lora.safetensors"),
            times(3.0)
        );
        // a zero rank in the file is not a divisor
        assert_eq!(
            scaled(
                "lora.json",
                r#"{"alpha": 6.0, "rank": 0}"#,
                "lora.safetensors"
            ),
            unit
        );
        // no scale information: untouched
        assert_eq!(
            scaled("lora.json", r#"{"name": "x"}"#, "lora.safetensors"),
            unit
        );
        // the pack-wide `lora_config.json` serves adapters without a json of their own ...
        assert_eq!(
            scaled("lora_config.json", r#"{"scale": 0.25}"#, "lora.safetensors"),
            times(0.25)
        );
        // ... and an own json that does not parse does not fall back to it
        let dir = tempfile::tempdir().unwrap();
        write(dir.path(), "lora.safetensors");
        fs::write(dir.path().join("lora.json"), "{ not json").unwrap();
        fs::write(dir.path().join("lora_config.json"), r#"{"scale": 4.0}"#).unwrap();
        assert_eq!(
            b_values(
                &load_audio_overlays(dir.path(), DType::F32, &Device::Cpu).unwrap(),
                "audio_tower.layers.0.fc1"
            ),
            unit
        );
    }

    #[test]
    fn b_is_multiplied_in_f16_with_one_rounding() {
        let dir = tempfile::tempdir().unwrap();
        // values that are not f16-exact: the f16 rounding of B, the f16 rounding of the scale and
        // of the product are all visible
        let b_vals: Vec<f32> = (0..8).map(|i| 0.3 + 0.07 * i as f32).collect();
        let a_vals = vec![0.5_f32; 2 * 4];
        write_adapter(
            &dir.path().join("lora.safetensors"),
            &[
                ("audio_tower.layers.0.fc1.lora_A", vec![2, 4], a_vals),
                (
                    "audio_tower.layers.0.fc1.lora_B",
                    vec![4, 2],
                    b_vals.clone(),
                ),
            ],
        );
        fs::write(dir.path().join("lora.json"), r#"{"scale": 0.7}"#).unwrap();
        let f16 = |v: f32| -> f32 {
            host(
                &Tensor::new(&[v], &Device::Cpu)
                    .unwrap()
                    .to_dtype(DType::F16)
                    .unwrap(),
            )[0]
        };
        let want: Vec<f32> = b_vals.iter().map(|&b| f16(f16(b) * f16(0.7))).collect();
        let got = load_audio_overlays(dir.path(), DType::F16, &Device::Cpu).unwrap();
        let got = host(&got.overlays["audio_tower.layers.0.fc1"][0].b_t); // [rank 2, out 4]
        // b_t is B transposed: element (r, o) = B[o][r]
        let mut transposed = vec![0.0; 8];
        for o in 0..4 {
            for r in 0..2 {
                transposed[r * 4 + o] = want[o * 2 + r];
            }
        }
        assert_eq!(got, transposed);
    }

    #[test]
    fn several_adapters_stack_in_mount_order() {
        let dir = tempfile::tempdir().unwrap();
        let [a, b] = peft_pair(
            (
                "audio_tower.layers.0.fc1.lora_A",
                "audio_tower.layers.0.fc1.lora_B",
            ),
            (2, 8, 4),
            0.0,
        );
        write_adapter(
            &dir.path().join("lora.safetensors"),
            &[a.clone(), b.clone()],
        );
        let [a2, b2] = peft_pair(
            (
                "audio_tower.layers.0.fc1.lora_A",
                "audio_tower.layers.0.fc1.lora_B",
            ),
            (3, 8, 4),
            1.0,
        );
        write_adapter(&dir.path().join("adapters/zz.safetensors"), &[a2, b2]);
        // an adapter without any audio projection is not listed
        let [a3, b3] = peft_pair(
            (
                "model.layers.0.mlp.up_proj.lora_A",
                "model.layers.0.mlp.up_proj.lora_B",
            ),
            (2, 8, 4),
            0.0,
        );
        write_adapter(&dir.path().join("adapters/aa.safetensors"), &[a3, b3]);
        let loaded = load_audio_overlays(dir.path(), DType::F32, &Device::Cpu).unwrap();
        assert_eq!(loaded.names, ["lora", "zz"]);
        let stack = &loaded.overlays["audio_tower.layers.0.fc1"];
        assert_eq!(
            stack.iter().map(LoraOverlay::rank).collect::<Vec<_>>(),
            [2, 3]
        );
    }

    #[test]
    fn overlays_apply_as_the_low_rank_product() {
        let dir = tempfile::tempdir().unwrap();
        let [a, b] = peft_pair(
            (
                "audio_tower.layers.0.fc1.lora_A",
                "audio_tower.layers.0.fc1.lora_B",
            ),
            (2, 8, 4),
            0.25,
        );
        write_adapter(
            &dir.path().join("lora.safetensors"),
            &[a.clone(), b.clone()],
        );
        fs::write(dir.path().join("lora.json"), r#"{"scale": 0.5}"#).unwrap();
        for device in devices() {
            let dtype = if device.is_cpu() {
                DType::F32
            } else {
                DType::F16
            };
            let loaded = load_audio_overlays(dir.path(), dtype, &device).unwrap();
            let overlays = &loaded.overlays["audio_tower.layers.0.fc1"];
            // x [3, 8] f16-exact values, base output zeros: the result is the LoRA term alone
            let x_vals: Vec<f32> = (0..24)
                .map(|i| ((i * 5 % 11) as f32 - 5.0) * 0.125)
                .collect();
            let x = Tensor::from_slice(&x_vals, (3, 8), &Device::Cpu)
                .unwrap()
                .to_dtype(dtype)
                .unwrap()
                .to_device(&device)
                .unwrap();
            let base = Tensor::zeros((3, 4), dtype, &device).unwrap();
            let y = host(&apply_loras(&base, &x, overlays, &[1.0]).unwrap());
            let (rank, n_in, n_out) = (2, 8, 4);
            for row in 0..3 {
                for o in 0..n_out {
                    let mut acc = 0.0_f64;
                    for r in 0..rank {
                        let low: f64 = (0..n_in)
                            .map(|i| {
                                f64::from(x_vals[row * n_in + i]) * f64::from(a.2[r * n_in + i])
                            })
                            .sum();
                        acc += low * f64::from(b.2[o * rank + r]) * 0.5;
                    }
                    let got = f64::from(y[row * n_out + o]);
                    assert!(
                        (got - acc).abs() <= 2e-2 * acc.abs().max(1.0),
                        "({row},{o}): {got} vs {acc}"
                    );
                }
            }
        }
    }

    #[test]
    fn an_unreadable_adapter_is_an_error_with_its_path() {
        let dir = tempfile::tempdir().unwrap();
        fs::write(dir.path().join("lora.safetensors"), b"not safetensors").unwrap();
        let err = load_audio_overlays(dir.path(), DType::F32, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("lora.safetensors"), "{err}");
        // a rank mismatch between A and B names the projection
        let dir = tempfile::tempdir().unwrap();
        write_adapter(
            &dir.path().join("lora.safetensors"),
            &[
                ("audio_tower.layers.0.fc1.lora_A", vec![2, 4], vec![0.0; 8]),
                ("audio_tower.layers.0.fc1.lora_B", vec![4, 3], vec![0.0; 12]),
            ],
        );
        let err = load_audio_overlays(dir.path(), DType::F32, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("audio_tower.layers.0.fc1") && err.contains("rank"),
            "{err}"
        );
    }
}
