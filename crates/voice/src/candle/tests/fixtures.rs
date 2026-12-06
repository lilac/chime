//! Fixtures of the WS-V2 test arms: the golden dumps of the real engine, the model packs, the 14
//! clips, and the judges that apply the rules of `golden/voice/tolerances.json`.
//!
//! The fixtures come from the environment, as for every backend: `CHIME_VOICE_GOLDEN_DIR` or
//! `CHIME_GOLDEN_DIR` (`golden/voice`, or its sibling `golden/neural`), `CHIME_MODELS` (the packs),
//! `CHIME_AUDIO_DIR` or `CHIME_AUDIO` (the clips). A test whose fixtures are absent prints a SKIP
//! line and passes; `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure.
//! `CHIME_TEST_DEVICES=cpu` restricts the device list to the CPU, `=gpu` to the GPU.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names,
    clippy::type_complexity,
    clippy::many_single_char_names,
    clippy::needless_pass_by_value,
    clippy::missing_panics_doc,
    missing_docs
)]

use std::{
    collections::HashMap,
    fs,
    path::{Path, PathBuf},
    sync::{Arc, Mutex, MutexGuard, OnceLock},
};

use chime_candle::{
    CandleBackend,
    device::{DType, Device, Tensor, select},
    loader::{RawTensors, load_raw_tensors},
};
use chime_nn::ComputeDevice;
use serde_json::Value;

use super::super::asr::CandleAsrDevice;
use crate::{AsrDevice, AsrEngine, Qwen3Tokenizer, VoiceModelConfig};

pub(super) fn require_fixtures() -> bool {
    std::env::var_os("CHIME_REQUIRE_FIXTURES").is_some_and(|v| !v.is_empty() && v != "0")
}

pub(super) fn skip<T>(what: &str) -> Option<T> {
    assert!(
        !require_fixtures(),
        "CHIME_REQUIRE_FIXTURES is set but {what} is unavailable"
    );
    eprintln!("SKIP: {what}");
    None
}

fn env_path(var: &str) -> Option<PathBuf> {
    std::env::var_os(var).map(PathBuf::from)
}

/// Serializes the tests that load model packs or run the big forward passes (one GPU, one memory
/// budget, and timings that mean something).
pub(super) fn serial() -> MutexGuard<'static, ()> {
    static LOCK: Mutex<()> = Mutex::new(());
    LOCK.lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// The devices to test on: the CPU and, unless `CHIME_TEST_DEVICES=cpu`, the GPU. With
/// `CHIME_TEST_DEVICES=gpu` only the GPU.
pub(super) fn devices() -> Vec<Device> {
    let want = std::env::var("CHIME_TEST_DEVICES").unwrap_or_default();
    let mut v = Vec::new();
    if want != "gpu" {
        v.push(Device::Cpu);
    }
    if want != "cpu"
        && let Ok(gpu) = select(ComputeDevice::Gpu)
    {
        v.push(gpu);
    }
    v
}

pub(super) fn device_name(device: &Device) -> &'static str {
    chime_candle::device::name(device)
}

/// The three voice models of the goldens.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum Pack {
    /// The 0.6B Standard pack.
    Base,
    /// The 1.7B Pro pack.
    Pro,
    /// The Pro pack with the acoustic-encoder adapter mounted.
    ProLora,
}

impl Pack {
    pub(super) const ALL: [Self; 3] = [Self::Base, Self::Pro, Self::ProLora];

    /// The tag of the golden files (`asr_<tag>.json`).
    pub(super) const fn tag(self) -> &'static str {
        match self {
            Self::Base => "0.6b",
            Self::Pro => "pro",
            Self::ProLora => "pro-lora",
        }
    }

    /// The pack directory under the models directory.
    pub(super) fn dir(self, models: &Path) -> PathBuf {
        match self {
            Self::Base => models.join("voice-0.6b/qwen3-asr-0.6b-a4e8d4-g64"),
            Self::Pro => models.join("voice-pro-1.7b/pro-1.7b-a4e8d4-g64"),
            Self::ProLora => models.join("voice-pro-1.7b+acoustic-lora"),
        }
    }

    /// The model whose decoder tolerances apply (the adapter touches the encoder only).
    pub(super) const fn decoder_tolerance_tag(self) -> &'static str {
        match self {
            Self::Base => "0.6b",
            Self::Pro | Self::ProLora => "pro",
        }
    }
}

/// Where the fixtures live.
#[derive(Debug)]
pub(super) struct Fixtures {
    /// `golden/voice`.
    pub(super) voice: PathBuf,
    /// The model packs.
    pub(super) models: PathBuf,
    /// The 14 clips.
    pub(super) audio: PathBuf,
}

pub(super) fn fixtures() -> Option<&'static Fixtures> {
    static CELL: OnceLock<Option<Fixtures>> = OnceLock::new();
    CELL.get_or_init(|| {
        let golden = env_path("CHIME_GOLDEN_DIR");
        let voice = [
            env_path("CHIME_VOICE_GOLDEN_DIR"),
            golden.clone(),
            golden.map(|g| g.join("..").join("voice")),
        ]
        .into_iter()
        .flatten()
        .find(|d| d.join("real_engine/asr_0.6b.json").is_file())
        .or_else(|| skip("CHIME_VOICE_GOLDEN_DIR (golden/voice) / CHIME_GOLDEN_DIR"))?;
        let models = [
            env_path("CHIME_MODELS"),
            Some(voice.join("..").join("..").join("models")),
        ]
        .into_iter()
        .flatten()
        .find(|d| d.join("voice-0.6b").is_dir())
        .or_else(|| skip("CHIME_MODELS (the voice packs)"))?;
        let audio = [
            env_path("CHIME_AUDIO_DIR"),
            env_path("CHIME_AUDIO"),
            Some(voice.join("..").join("..").join("audio")),
        ]
        .into_iter()
        .flatten()
        .find(|d| d.join("zh_short_1s.wav").is_file())
        .or_else(|| skip("CHIME_AUDIO_DIR (the 14 wav clips)"))?;
        Some(Fixtures {
            voice,
            models,
            audio,
        })
    })
    .as_ref()
}

impl Fixtures {
    pub(super) fn pack_dir(&self, pack: Pack) -> PathBuf {
        pack.dir(&self.models)
    }

    pub(super) fn has_pack(&self, pack: Pack) -> bool {
        self.pack_dir(pack).join("model.safetensors").is_file()
    }

    pub(super) fn real_engine(&self, name: &str) -> PathBuf {
        self.voice.join("real_engine").join(name)
    }
}

pub(super) fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&fs::read(path).unwrap()).unwrap()
}

/// `golden/voice/tolerances.json`, parsed once.
pub(super) fn tolerances(fx: &Fixtures) -> &'static Value {
    static CELL: OnceLock<Value> = OnceLock::new();
    CELL.get_or_init(|| read_json(&fx.voice.join("tolerances.json")))
}

/// The `asr_<tag>.json` dump of a model, parsed once.
pub(super) fn asr_json(fx: &Fixtures, pack: Pack) -> &'static Value {
    static CELL: OnceLock<Mutex<HashMap<&'static str, &'static Value>>> = OnceLock::new();
    let map = CELL.get_or_init(|| Mutex::new(HashMap::new()));
    let mut map = map.lock().unwrap();
    map.entry(pack.tag()).or_insert_with(|| {
        Box::leak(Box::new(read_json(
            &fx.real_engine(&format!("asr_{}.json", pack.tag())),
        )))
    })
}

/// The names of the 13 clips with a golden decode (`silence_only` has none).
pub(super) fn speech_clips(asr: &Value) -> Vec<String> {
    let mut names: Vec<String> = asr["clips"]
        .as_object()
        .unwrap()
        .iter()
        .filter(|(_, c)| c.get("skipped").is_none())
        .map(|(n, _)| n.clone())
        .collect();
    names.sort();
    names
}

/// The tensors of one safetensors file on `device`, cached per (file, device).
pub(super) fn load_file(path: &Path, device: &Device) -> Arc<RawTensors> {
    static CACHE: OnceLock<Mutex<HashMap<(PathBuf, &'static str), Arc<RawTensors>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (path.to_path_buf(), device_name(device));
    if let Some(hit) = cache.lock().unwrap().get(&key) {
        return Arc::clone(hit);
    }
    let loaded = Arc::new(load_raw_tensors(path, device).unwrap());
    cache.lock().unwrap().insert(key, Arc::clone(&loaded));
    loaded
}

/// The golden tensors of a model (`asr_<tag>.safetensors`) on the CPU.
pub(super) fn asr_tensors(fx: &Fixtures, pack: Pack) -> Arc<RawTensors> {
    load_file(
        &fx.real_engine(&format!("asr_{}.safetensors", pack.tag())),
        &Device::Cpu,
    )
}

/// The values of a tensor on the host as `f32`.
pub(super) fn host(t: &Tensor) -> Vec<f32> {
    t.to_device(&Device::Cpu)
        .and_then(|t| t.to_dtype(DType::F32))
        .and_then(|t| t.flatten_all())
        .and_then(|t| t.to_vec1::<f32>())
        .unwrap()
}

/// The integer values of an `I32` / `U32` tensor on the host.
pub(super) fn host_ints(t: &Tensor) -> Vec<i64> {
    let flat = t.to_device(&Device::Cpu).unwrap().flatten_all().unwrap();
    match flat.dtype() {
        DType::I32 => flat
            .to_vec1::<i32>()
            .unwrap()
            .into_iter()
            .map(i64::from)
            .collect(),
        DType::U32 => flat
            .to_vec1::<u32>()
            .unwrap()
            .into_iter()
            .map(i64::from)
            .collect(),
        DType::I64 => flat.to_vec1::<i64>().unwrap(),
        other => panic!("not an integer tensor: {other:?}"),
    }
}

/// 16 kHz mono 16-bit WAV as `f32` samples `s16 / 32768` (the `RIFF` chunks are walked).
pub(super) fn read_wav(path: &Path) -> Vec<f32> {
    let b = fs::read(path).unwrap();
    assert!(b.len() > 12 && &b[..4] == b"RIFF" && &b[8..12] == b"WAVE");
    let mut pos = 12;
    while pos + 8 <= b.len() {
        let size = u32::from_le_bytes([b[pos + 4], b[pos + 5], b[pos + 6], b[pos + 7]]) as usize;
        let body = &b[pos + 8..(pos + 8 + size).min(b.len())];
        if &b[pos..pos + 4] == b"data" {
            return body
                .as_chunks::<2>()
                .0
                .iter()
                .map(|c| f32::from(i16::from_le_bytes(*c)) / 32768.0)
                .collect();
        }
        pos += 8 + size + (size & 1);
    }
    panic!("{}: no data chunk", path.display());
}

/// The input convention of every per-clip dump: the clip followed by 200 ms of zeros (what
/// `finish_utterance_inner` and the in-process flush append).
pub(super) fn clip_pcm(fx: &Fixtures, name: &str) -> Vec<f32> {
    let mut pcm = read_wav(&fx.audio.join(format!("{name}.wav")));
    pcm.extend(std::iter::repeat_n(0.0, 3200));
    pcm
}

/// The pack's `voice_config.json`.
pub(super) fn voice_config(dir: &Path) -> VoiceModelConfig {
    serde_json::from_slice(&fs::read(dir.join("voice_config.json")).unwrap()).unwrap()
}

/// A loaded candle ASR device of a pack on a device, cached for the process (loading a pack takes
/// a fraction of a second to a few seconds, and the tests share it).
pub(super) fn load_device(fx: &Fixtures, pack: Pack, device: &Device) -> Arc<CandleAsrDevice> {
    static CACHE: OnceLock<Mutex<HashMap<(Pack, &'static str), Arc<CandleAsrDevice>>>> =
        OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (pack, device_name(device));
    if let Some(hit) = cache.lock().unwrap().get(&key) {
        return Arc::clone(hit);
    }
    let dir = fx.pack_dir(pack);
    let cfg = voice_config(&dir);
    let (dev, _) = CandleAsrDevice::load_on(&dir, &cfg, device).unwrap();
    let dev = Arc::new(dev);
    cache.lock().unwrap().insert(key, Arc::clone(&dev));
    dev
}

/// A fresh engine of a pack on a device (its own device load, not the cached one: the engine owns
/// its device).
pub(super) fn engine(fx: &Fixtures, pack: Pack, device: &Device) -> AsrEngine<CandleBackend> {
    let dir = fx.pack_dir(pack);
    let cfg = voice_config(&dir);
    let tokenizer = Qwen3Tokenizer::from_dir(&dir).unwrap();
    let (dev, _) = CandleAsrDevice::load_on(&dir, &cfg, device).unwrap();
    AsrEngine::from_parts(cfg, tokenizer, dev)
}

/// The intended text of a clip (`audio/transcripts.txt`, tab separated: file, category, source,
/// seconds, text).
pub(super) fn intended_text(fx: &Fixtures, name: &str) -> Option<String> {
    let text = fs::read_to_string(fx.audio.join("transcripts.txt")).ok()?;
    text.lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
        .find_map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            (f.first()
                .is_some_and(|n| n.trim_end_matches(".wav") == name))
            .then(|| f.get(4).copied().unwrap_or("").to_string())
        })
}

// ----------------------------------------------------------------------------------------------
// Judges (the rules of `golden/voice/tolerances.json`)
// ----------------------------------------------------------------------------------------------

/// What a comparison measured.
#[derive(Debug, Clone, Copy)]
pub(super) struct Measured {
    /// Largest absolute difference.
    pub(super) max_abs: f64,
    /// Root mean square of the difference.
    pub(super) rms: f64,
    /// Root mean square of the golden.
    pub(super) rms_golden: f64,
}

pub(super) fn measure(got: &[f32], want: &[f32]) -> Measured {
    assert_eq!(got.len(), want.len(), "length mismatch");
    let (mut max_abs, mut sq, mut sq_g) = (0.0_f64, 0.0_f64, 0.0_f64);
    for (&g, &w) in got.iter().zip(want) {
        let d = f64::from(g) - f64::from(w);
        assert!(g.is_finite(), "non-finite output");
        max_abs = max_abs.max(d.abs());
        sq += d * d;
        sq_g += f64::from(w) * f64::from(w);
    }
    let n = got.len().max(1) as f64;
    Measured {
        max_abs,
        rms: (sq / n).sqrt(),
        rms_golden: (sq_g / n).sqrt(),
    }
}

/// The pass rule of `real_data[model].candle_tol[kind]`: `max|C-G| <= max_abs` and
/// `rms(C-G) <= rel_rms * rms(G)`. Returns the measured values and the ratios to the limits.
pub(super) fn judge_real(
    what: &str,
    got: &[f32],
    want: &[f32],
    max_abs: f64,
    rel_rms: f64,
) -> Result<(Measured, f64, f64), String> {
    let m = measure(got, want);
    let limit_rms = rel_rms * m.rms_golden;
    let ratios = (
        m.max_abs / max_abs,
        m.rms / limit_rms.max(f64::MIN_POSITIVE),
    );
    if m.max_abs <= max_abs && m.rms <= limit_rms {
        Ok((m, ratios.0, ratios.1))
    } else {
        Err(format!(
            "{what}: max_abs {:.4e} (limit {max_abs:.4e}), rms {:.4e} (limit {limit_rms:.4e})",
            m.max_abs, m.rms
        ))
    }
}

/// The `candle_tol` of `kind` (`dec.first_logits`, `audio.proj_out`, ...) of a model:
/// `(max_abs, rel_rms)`.
pub(super) fn real_tolerance(fx: &Fixtures, model_tag: &str, kind: &str) -> (f64, f64) {
    let t = &tolerances(fx)["real_data"][model_tag]["candle_tol"][kind];
    (
        t["max_abs"].as_f64().unwrap(),
        t["rel_rms"].as_f64().unwrap(),
    )
}

/// The tolerance of a decode row that has no `candle_tol` entry of its own (`logits_row3`,
/// `logits_row4`): the construction rule of the calibration (`rules.how_candle_tol_is_built`),
/// three times the worst deviation of the real engine from the f32 truth over the calibrated
/// clips of that row, `(max_abs, rel_rms)`.
pub(super) fn derived_row_tolerance(fx: &Fixtures, model_tag: &str, kind: &str) -> (f64, f64) {
    let decoder = tolerances(fx)["real_data"][model_tag]["decoder"]
        .as_object()
        .unwrap();
    let worst = |field: &str| {
        decoder
            .values()
            .filter_map(|clip| clip[kind][field].as_f64())
            .fold(0.0_f64, f64::max)
    };
    (3.0 * worst("max_abs"), 3.0 * worst("rel_rms"))
}

/// `tol_lp` of `rules.parity.asr_decoder` (0.1834 nats).
pub(super) fn tol_lp(fx: &Fixtures) -> f64 {
    tolerances(fx)["rules"]["parity"]["asr_decoder"]["tol_lp"]
        .as_f64()
        .unwrap()
}

/// The top-5 of a row of logits with their `log_softmax` (f64 on the host over the `f32` values of
/// the logits), sorted by logit descending, ties by the lower id (the order of the dumps).
pub(super) fn top5(logits: &[f32]) -> ([i32; 5], [f64; 5]) {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let lse = f64::from(max)
        + logits
            .iter()
            .map(|&x| (f64::from(x) - f64::from(max)).exp())
            .sum::<f64>()
            .ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let mut ids = [0_i32; 5];
    let mut lps = [0.0_f64; 5];
    for (k, &i) in idx.iter().take(5).enumerate() {
        ids[k] = i32::try_from(i).unwrap();
        lps[k] = f64::from(logits[i]) - lse;
    }
    (ids, lps)
}

/// The decoder parity rule (`rules.parity.asr_decoder`) for one row.
///
/// * if `g_lp[0] - g_lp[1] > 2 tol` the candle argmax must equal the golden argmax, otherwise it
///   must be a golden top-5 id whose golden log-probability is within `2 tol` of the top;
/// * every golden id with `lp > lp5 + 2 tol` must be in the candle top-5;
/// * shared top-5 ids have log-probabilities within `tol`.
///
/// Returns the margin of the golden row and whether it was a near-tie (margin below `2 tol`).
pub(super) fn judge_row(
    what: &str,
    candle: &([i32; 5], [f64; 5]),
    golden: &([i32; 5], [f64; 5]),
    tol: f64,
) -> Result<(f64, bool), String> {
    let (c_ids, c_lp) = candle;
    let (g_ids, g_lp) = golden;
    let margin = g_lp[0] - g_lp[1];
    let near_tie = margin <= 2.0 * tol;
    if near_tie {
        // any id within 2 tol of the golden top is acceptable
        let ok = g_ids
            .iter()
            .zip(g_lp)
            .any(|(&id, &lp)| id == c_ids[0] && lp >= g_lp[0] - 2.0 * tol);
        if !ok {
            return Err(format!(
                "{what}: near-tie row (margin {margin:.3}), argmax {} is not within {:.3} nats of \
                 the golden top {:?}",
                c_ids[0],
                2.0 * tol,
                g_ids
            ));
        }
    } else if c_ids[0] != g_ids[0] {
        return Err(format!(
            "{what}: argmax {} but the golden argmax is {} (margin {margin:.3} nats, limit {:.3})",
            c_ids[0],
            g_ids[0],
            2.0 * tol
        ));
    }
    for (&id, &lp) in g_ids.iter().zip(g_lp) {
        if lp > g_lp[4] + 2.0 * tol && !c_ids.contains(&id) {
            return Err(format!(
                "{what}: golden id {id} (lp {lp:.3}) is missing from the candle top-5 {c_ids:?}"
            ));
        }
    }
    for (&id, &lp) in c_ids.iter().zip(c_lp) {
        if let Some(k) = g_ids.iter().position(|&g| g == id)
            && (lp - g_lp[k]).abs() > tol
        {
            return Err(format!(
                "{what}: id {id} has lp {lp:.4} against the golden {:.4} (tolerance {tol:.4})",
                g_lp[k]
            ));
        }
    }
    Ok((margin, near_tie))
}

/// Levenshtein distance between two strings, by `char`.
pub(super) fn levenshtein(a: &[char], b: &[char]) -> usize {
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j + 1] + 1)
                .min(cur[j] + 1)
                .min(prev[j] + usize::from(ca != cb));
        }
        prev = cur;
    }
    prev[b.len()]
}

/// The character error rate of the reference script (`make_transcripts.py`): edits over the
/// characters of the reference, exact (punctuation and spaces count).
pub(super) fn cer_exact(reference: &str, hypothesis: &str) -> f64 {
    let r: Vec<char> = reference.chars().collect();
    let h: Vec<char> = hypothesis.chars().collect();
    if r.is_empty() {
        return 0.0;
    }
    levenshtein(&r, &h) as f64 / r.len() as f64
}

/// Whether the text at `got` equals the golden ids `want`, or differs first at a position whose
/// golden row is a near-tie. Returns `Ok(None)` for equality, `Ok(Some(i))` for a documented
/// near-tie divergence at token `i`.
pub(super) fn ids_equal_up_to_near_tie(
    got: &[i32],
    want: &[i32],
    row_is_near_tie: impl Fn(usize) -> bool,
) -> Result<Option<usize>, String> {
    if got == want {
        return Ok(None);
    }
    let first = got
        .iter()
        .zip(want)
        .position(|(g, w)| g != w)
        .unwrap_or_else(|| got.len().min(want.len()));
    if row_is_near_tie(first) {
        Ok(Some(first))
    } else {
        Err(format!(
            "ids diverge at token {first} (candle {:?}, golden {:?}) where the golden margin is \
             not a near-tie; candle len {}, golden len {}",
            got.get(first),
            want.get(first),
            got.len(),
            want.len()
        ))
    }
}

/// The ids of a JSON array.
pub(super) fn ids_of(v: &Value) -> Vec<i32> {
    v.as_array()
        .unwrap()
        .iter()
        .map(|x| i32::try_from(x.as_i64().unwrap()).unwrap())
        .collect()
}

/// A decode device handle for the tests: the engine pieces most tests need.
pub(super) fn engine_decode(
    dev: &CandleAsrDevice,
    prefix: &[i32],
    feats: &Tensor,
    suffix: &[i32],
    max_tokens: usize,
) -> crate::DecodeOut {
    dev.decode_greedy(prefix, feats, suffix, &[], &[], max_tokens, None)
        .unwrap()
}

/// The prompt embeddings of a clip from the golden features, and its golden ids.
pub(super) fn clip_prompt(
    fx: &Fixtures,
    pack: Pack,
    clip: &str,
    dev: &CandleAsrDevice,
) -> (Tensor, Vec<i32>) {
    let asr = asr_json(fx, pack);
    let c = &asr["clips"][clip];
    let tensors = asr_tensors(fx, pack);
    let feats = tensors[&format!("{clip}.audio.proj_out")]
        .to_device(dev.device())
        .unwrap()
        .to_dtype(dev.decoder().dtype())
        .unwrap();
    let x = dev
        .decoder()
        .prompt_embeds(
            &ids_of(&c["prefix_ids"]),
            &feats,
            &ids_of(&c["suffix_ids"]),
            &[],
        )
        .unwrap();
    (x, ids_of(&c["out_ids"]))
}
