//! Gates V2.1 and V2.2 of WS-V2 (FINAL 6.6): the decoder of the candle ASR device against the
//! dumps of the real Rust-MLX engine (`golden/voice/real_engine/asr_{0.6b,pro,pro-lora}`).
//!
//! * **V2.1** `dec.first_logits` (and the logits of rows 3 and 4) within the `candle_tol` of the
//!   model, and the top-5 lists of EVERY decode row judged by `rules.parity.asr_decoder` (`tol_lp =
//!   0.1834`): the audio features are the golden `audio.proj_out` and the decoder is teacher-forced
//!   with the golden ids, so the rows are defined for the golden prefix and the decoder is judged
//!   alone.
//! * **V2.2** the greedy ids of the whole pipeline (PCM -> host mel -> audio tower -> decoder)
//!   equal `out_ids`, except at a documented near-tie (a golden row whose top-1/top-2 margin is
//!   below `2 tol_lp`); the decoder alone (golden features) is judged the same way.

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

use chime_candle::device::{Device, Tensor};

use super::{
    super::{asr::CandleAsrDevice, decoder::Decoder},
    fixtures::{
        Pack, asr_json, asr_tensors, cer_exact, clip_pcm, derived_row_tolerance, device_name,
        devices, engine, fixtures, host, host_ints, ids_equal_up_to_near_tie, ids_of,
        intended_text, judge_real, judge_row, load_device, read_json, real_tolerance, serial,
        speech_clips, tol_lp, top5,
    },
};
use crate::AsrDevice;

/// The logits of every decode row after the prompt `x`, teacher-forced with `forced` (row 0
/// follows the prompt, row `r + 1` follows `forced[r]`), on the host.
pub(super) fn teacher_forced_rows(dec: &Decoder, x: &Tensor, forced: &[i32]) -> Vec<Vec<f32>> {
    let (_, len, _) = x.dims3().unwrap();
    let mut arena = dec
        .lease(Decoder::arena_positions(len, forced.len() + 1))
        .unwrap();
    let last_logits = |h: &Tensor| {
        let (_, seq, _) = h.dims3().unwrap();
        host(&dec.logits(&h.narrow(1, seq - 1, 1).unwrap()).unwrap())
    };
    let mut rows = Vec::with_capacity(forced.len() + 1);
    let mut h = dec.forward(x, &mut arena).unwrap();
    rows.push(last_logits(&h));
    for &token in forced {
        let step = dec.text_embeds(&[token]).unwrap();
        h = dec.forward(&step, &mut arena).unwrap();
        rows.push(last_logits(&h));
    }
    rows
}

/// The golden features of a clip (`audio.proj_out`) on the device, in the activation dtype of
/// the decoder.
fn golden_features(
    fx: &super::fixtures::Fixtures,
    pack: Pack,
    clip: &str,
    device: &Device,
    dev: &CandleAsrDevice,
) -> Tensor {
    let tensors = asr_tensors(fx, pack);
    tensors[&format!("{clip}.audio.proj_out")]
        .to_device(device)
        .unwrap()
        .to_dtype(dev.decoder().dtype())
        .unwrap()
}

/// The clips a device is judged on: all 13 on a GPU, a short subset on the CPU (its kernels are
/// slow without a GPU; `CHIME_CPU_CLIPS=all` runs every clip).
fn clips_for(device: &Device, all: &[String]) -> Vec<String> {
    if !device.is_cpu() || std::env::var("CHIME_CPU_CLIPS").is_ok_and(|v| v == "all") {
        return all.to_vec();
    }
    ["zh_short_1s", "zh_daily_01", "mixed_codeswitch_01"]
        .iter()
        .filter(|c| all.iter().any(|a| a == *c))
        .map(|c| (*c).to_string())
        .collect()
}

fn run_v2_1(pack: Pack, device: &Device) {
    let Some(fx) = fixtures() else {
        return;
    };
    if !fx.has_pack(pack) {
        eprintln!("SKIP: pack {pack:?}");
        return;
    }
    let _serial = serial();
    let dev = load_device(fx, pack, device);
    let asr = asr_json(fx, pack);
    let tensors = asr_tensors(fx, pack);
    let tol = tol_lp(fx);
    let tag = pack.decoder_tolerance_tag();
    // row 0: the `candle_tol` of the gate; rows 3 and 4: derived by the calibration's own rule
    let limits = [
        (
            0,
            "first_logits",
            real_tolerance(fx, tag, "dec.first_logits"),
        ),
        (
            3,
            "logits_row3",
            derived_row_tolerance(fx, tag, "logits_row3"),
        ),
        (
            4,
            "logits_row4",
            derived_row_tolerance(fx, tag, "logits_row4"),
        ),
    ];
    let (mut worst_abs, mut worst_rms) = (0.0_f64, 0.0_f64);
    let (mut rows_total, mut near_ties) = (0, 0);
    let mut failures = Vec::new();
    for clip in clips_for(device, &speech_clips(asr)) {
        let c = &asr["clips"][clip.as_str()];
        let prefix = ids_of(&c["prefix_ids"]);
        let suffix = ids_of(&c["suffix_ids"]);
        let out_ids = ids_of(&c["out_ids"]);
        let feats = golden_features(fx, pack, &clip, device, &dev);
        let x = dev
            .decoder()
            .prompt_embeds(&prefix, &feats, &suffix, &[])
            .unwrap();
        // the prompt embeddings are exact (dequantized rows and the golden features)
        let want_embeds = host(&tensors[&format!("{clip}.prompt.embeds")]);
        let got_embeds = host(&x);
        if got_embeds != want_embeds {
            let m = super::fixtures::measure(&got_embeds, &want_embeds);
            failures.push(format!(
                "{clip}: prompt embeddings differ from the golden (max {:.3e})",
                m.max_abs
            ));
        }
        // The dump has one row per generated token, the terminal row that predicted the stop, and
        // one more after feeding the stop token: teacher-force the golden argmax of every row but
        // the last (equal to `out_ids` and then the end-of-sequence token).
        let golden_ids = host_ints(&tensors[&format!("{clip}.dec.topk_ids")]);
        let golden_lp = host(&tensors[&format!("{clip}.dec.topk_lp")]);
        let golden_argmax: Vec<i32> = host_ints(&tensors[&format!("{clip}.dec.argmax")])
            .into_iter()
            .map(|v| i32::try_from(v).unwrap())
            .collect();
        assert_eq!(
            golden_argmax.len() * 5,
            golden_ids.len(),
            "{clip}: row count"
        );
        assert_eq!(
            &golden_argmax[..out_ids.len()],
            &out_ids[..],
            "{clip}: argmax is out_ids"
        );
        let forced = &golden_argmax[..golden_argmax.len() - 1];
        let rows = teacher_forced_rows(dev.decoder(), &x, forced);
        assert_eq!(rows.len(), golden_argmax.len(), "{clip}: row count");
        for (r, row) in rows.iter().enumerate() {
            let (c_ids, c_lp) = top5(row);
            let g_ids: [i32; 5] =
                std::array::from_fn(|k| i32::try_from(golden_ids[r * 5 + k]).unwrap());
            let g_lp: [f64; 5] = std::array::from_fn(|k| f64::from(golden_lp[r * 5 + k]));
            match judge_row(
                &format!("{clip} row {r}"),
                &(c_ids, c_lp),
                &(g_ids, g_lp),
                tol,
            ) {
                Ok((_, near_tie)) => near_ties += usize::from(near_tie),
                Err(e) => failures.push(e),
            }
            rows_total += 1;
        }
        for (r, key, (max_abs, rel_rms)) in limits {
            let name = format!("{clip}.dec.{key}");
            let Some(golden) = tensors.get(&name) else {
                continue;
            };
            let want = host(golden);
            let Some(row) = rows.get(r) else {
                continue;
            };
            match judge_real(&name, row, &want, max_abs, rel_rms) {
                Ok((m, ra, rr)) => {
                    if std::env::var_os("CHIME_V2_VERBOSE").is_some() {
                        eprintln!(
                            "  {name}: max_abs {:.4e} ({ra:.3} of the limit), rms {:.4e} ({rr:.3} \
                             of the limit), rms(golden) {:.4}",
                            m.max_abs, m.rms, m.rms_golden
                        );
                    }
                    worst_abs = worst_abs.max(ra);
                    worst_rms = worst_rms.max(rr);
                }
                Err(e) => failures.push(e),
            }
        }
    }
    eprintln!(
        "V2.1 {pack:?} on {}: {rows_total} rows judged, {near_ties} near-tie rows, worst logits \
         ratio to the limit: max_abs {worst_abs:.3}, rms {worst_rms:.3}",
        device_name(device)
    );
    assert!(
        failures.is_empty(),
        "V2.1 {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
}

/// Greedy decode of the golden features (decoder alone) and of the PCM (whole pipeline) against
/// `out_ids`.
fn run_v2_2(pack: Pack, device: &Device) {
    let Some(fx) = fixtures() else {
        return;
    };
    if !fx.has_pack(pack) {
        eprintln!("SKIP: pack {pack:?}");
        return;
    }
    let _serial = serial();
    let dev = load_device(fx, pack, device);
    let asr = asr_json(fx, pack);
    let tensors = asr_tensors(fx, pack);
    let tol = tol_lp(fx);
    let mut failures = Vec::new();
    let (mut exact, mut tied) = (0, 0);
    for clip in clips_for(device, &speech_clips(asr)) {
        let c = &asr["clips"][clip.as_str()];
        let prefix = ids_of(&c["prefix_ids"]);
        let suffix = ids_of(&c["suffix_ids"]);
        let want = ids_of(&c["out_ids"]);
        let golden_lp = host(&tensors[&format!("{clip}.dec.topk_lp")]);
        let near_tie = |row: usize| {
            golden_lp
                .get(row * 5..row * 5 + 2)
                .is_some_and(|lp| f64::from(lp[0] - lp[1]) <= 2.0 * tol)
        };

        // decoder alone, golden features
        let feats = golden_features(fx, pack, &clip, device, &dev);
        let got = super::fixtures::engine_decode(&dev, &prefix, &feats, &suffix, 256);
        match ids_equal_up_to_near_tie(&got.ids, &want, near_tie) {
            Ok(None) => exact += 1,
            Ok(Some(at)) => {
                tied += 1;
                eprintln!("{clip}: decoder alone diverges at token {at}, a documented near-tie");
            }
            Err(e) => failures.push(format!("{clip} (golden features): {e}")),
        }
        assert_eq!(got.hit_loop, c["hit_loop"].as_bool().unwrap(), "{clip}");

        // whole pipeline from the PCM
        let pcm = clip_pcm(fx, &clip);
        let (mel, _) = dev.mel_with_max(&pcm).unwrap();
        let feats = dev.encode_audio(&mel).unwrap();
        let got = super::fixtures::engine_decode(&dev, &prefix, &feats, &suffix, 256);
        match ids_equal_up_to_near_tie(&got.ids, &want, near_tie) {
            Ok(None) => exact += 1,
            Ok(Some(at)) => {
                tied += 1;
                eprintln!("{clip}: pipeline diverges at token {at}, a documented near-tie");
            }
            Err(e) => failures.push(format!("{clip} (pipeline): {e}")),
        }
    }
    eprintln!(
        "V2.2 {pack:?} on {}: {exact} decodes equal the golden ids, {tied} differ first at a \
         documented near-tie",
        device_name(device)
    );
    assert!(
        failures.is_empty(),
        "V2.2 {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
}

macro_rules! per_pack_and_device {
    ($name:ident, $run:ident, $pack:expr) => {
        #[test]
        fn $name() {
            for device in devices() {
                $run($pack, &device);
            }
        }
    };
}

per_pack_and_device!(v2_1_decoder_rows_0_6b, run_v2_1, Pack::Base);
per_pack_and_device!(v2_1_decoder_rows_pro, run_v2_1, Pack::Pro);
per_pack_and_device!(v2_1_decoder_rows_pro_lora, run_v2_1, Pack::ProLora);
per_pack_and_device!(v2_2_greedy_ids_0_6b, run_v2_2, Pack::Base);
per_pack_and_device!(v2_2_greedy_ids_pro, run_v2_2, Pack::Pro);
per_pack_and_device!(v2_2_greedy_ids_pro_lora, run_v2_2, Pack::ProLora);

/// **V2.4** the character error rate of every clip is not above the real engine's, and the
/// per-model mean stays at the summary of `transcripts.json` (0.6B 0.1092, Pro 0.1554, Pro+LoRA
/// 0.162). The text is the raw model output of `AsrEngine::transcribe` (the engine's own API);
/// the references are the intended texts of `audio/transcripts.txt` and the real engine's CER of
/// each clip, computed by `oracle/voice/make_transcripts.py` (edits over the characters of the
/// reference, punctuation and spaces counted).
fn run_v2_4(pack: Pack, device: &Device) {
    let Some(fx) = fixtures() else {
        return;
    };
    if !fx.has_pack(pack) {
        eprintln!("SKIP: pack {pack:?}");
        return;
    }
    let _serial = serial();
    let eng = engine(fx, pack, device);
    let asr = asr_json(fx, pack);
    let transcripts = read_json(&fx.voice.join("transcripts.json"));
    let summary = transcripts["summary"][pack.tag()]["mean_cer_exact_raw_model_output"]
        .as_f64()
        .unwrap();
    let mut failures = Vec::new();
    let (mut sum, mut golden_sum, mut n) = (0.0, 0.0, 0);
    for clip in clips_for(device, &speech_clips(asr)) {
        let Some(intended) = intended_text(fx, &clip).filter(|t| !t.is_empty()) else {
            continue; // noise and silence have no reference text
        };
        let pcm = clip_pcm(fx, &clip);
        let text = eng.transcribe(&pcm, "", 256).unwrap();
        let cer = cer_exact(&intended, &text);
        let golden = transcripts["clips"][clip.as_str()]["models"][pack.tag()]["raw_model_output"]
            ["cer_exact"]
            .as_f64()
            .unwrap();
        if cer > golden + 5e-5 {
            failures.push(format!(
                "{clip}: CER {cer:.4} is above the real engine's {golden:.4}"
            ));
        }
        if text != c_text(asr, &clip) {
            failures.push(format!("{clip}: text {text:?} differs from the dump"));
        }
        sum += cer;
        golden_sum += golden;
        n += 1;
    }
    let mean = sum / f64::from(n);
    eprintln!(
        "V2.4 {pack:?} on {}: mean CER {mean:.4} over {n} clips (the real engine's mean over the \
         same clips {:.4}, summary of all 12 scored clips {summary:.4})",
        device_name(device),
        golden_sum / f64::from(n)
    );
    assert!(
        failures.is_empty(),
        "V2.4 {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
    if n >= 12 {
        assert!(
            mean <= summary + 5e-5,
            "mean CER {mean:.4} above {summary:.4}"
        );
    }
}

fn c_text(asr: &serde_json::Value, clip: &str) -> String {
    asr["clips"][clip]["parsed_text"]
        .as_str()
        .unwrap()
        .to_string()
}

per_pack_and_device!(v2_4_cer_0_6b, run_v2_4, Pack::Base);
per_pack_and_device!(v2_4_cer_pro, run_v2_4, Pack::Pro);
per_pack_and_device!(v2_4_cer_pro_lora, run_v2_4, Pack::ProLora);

/// What `AsrEngine::load_from_dir` reports for provenance: the model version stamp (the manifest
/// plus `+lora:<stems>` of the adapters that attached something), the adapter count and the
/// capability flags, equal to the dumps (`asr_<tag>.json`). `load_from_dir` loads on the
/// process-default device (Metal when there is one), the way the worker does.
#[test]
fn v2_load_reports_the_provenance_of_the_dumps() {
    use chime_candle::CandleBackend;

    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for pack in Pack::ALL {
        if !fx.has_pack(pack) {
            continue;
        }
        let eng = crate::AsrEngine::<CandleBackend>::load_from_dir(&fx.pack_dir(pack)).unwrap();
        let asr = asr_json(fx, pack);
        assert_eq!(
            eng.model_version(),
            asr["model_version"].as_str().unwrap(),
            "{pack:?}"
        );
        assert_eq!(
            eng.active_lora_count() as u64,
            asr["active_lora_count"].as_u64().unwrap(),
            "{pack:?}"
        );
        assert!(
            !eng.has_eagle_drafter(),
            "no shipped pack has an EAGLE head"
        );
        assert!(eng.supports_deliver_mode() && eng.supports_written_style());
    }
}

/// Odd inputs of the device on the real pack: no samples, one sample, less than a frame, a mel of
/// one frame, a zero budget: errors or valid answers, never a panic, and
/// the device decodes normally afterwards.
#[test]
fn v2_edge_inputs_are_errors_or_answers_never_panics() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let pack = Pack::Base;
    if !fx.has_pack(pack) {
        return;
    }
    let asr = asr_json(fx, pack);
    let c = &asr["clips"]["zh_short_1s"];
    let (prefix, suffix, want) = (
        ids_of(&c["prefix_ids"]),
        ids_of(&c["suffix_ids"]),
        ids_of(&c["out_ids"]),
    );
    for device in devices() {
        let dev = load_device(fx, pack, &device);
        // no samples: an empty mel (`[128, 0]`, loudness -10) that the tower refuses with an error
        let (empty, max) = dev.mel_with_max(&[]).unwrap();
        assert_eq!((empty.dims(), max), (&[128, 0][..], -10.0));
        assert!(dev.encode_audio(&empty).is_err());
        for n in [1, 100, 160, 399, 400, 5_000] {
            let pcm: Vec<f32> = (0..n).map(|i| 0.1 * (i as f32 * 0.05).sin()).collect();
            let (mel, max) = dev.mel_with_max(&pcm).unwrap();
            assert!(max.is_finite());
            assert_eq!(mel.dims(), [128, (n / 160).max(1)], "{n} samples");
            let feats = dev.encode_audio(&mel).unwrap();
            let out = dev
                .decode_greedy(&prefix, &feats, &suffix, &[], &[], 8, None)
                .unwrap();
            assert!(out.ids.len() <= 8, "{n} samples: {:?}", out.ids);
            // the cached path on such a short mel does not cache anything
            let mut cache = <CandleAsrDevice as AsrDevice>::AudioCache::default();
            let again = dev.encode_audio_cached(&mel, max, &mut cache).unwrap();
            assert_eq!(again.dims(), feats.dims());
        }
        // a zero budget decodes nothing, a forced prefix alone comes back as it is
        let pcm = clip_pcm(fx, "zh_short_1s");
        let (mel, _) = dev.mel_with_max(&pcm).unwrap();
        let feats = dev.encode_audio(&mel).unwrap();
        let none = dev
            .decode_greedy(&prefix, &feats, &suffix, &[], &[], 0, None)
            .unwrap();
        assert_eq!(none.ids.len(), 0);
        let forced = dev
            .decode_greedy(&prefix, &feats, &suffix, &want[..2], &[], 0, None)
            .unwrap();
        assert_eq!(forced.ids, want[..2]);
        // the device still decodes the clip exactly
        let ok = dev
            .decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, None)
            .unwrap();
        assert_eq!(ok.ids, want, "{}", device_name(&device));
        // a negative id is an error, not an out-of-bounds read
        assert!(
            dev.decode_greedy(&[-5], &feats, &suffix, &[], &[], 4, None)
                .is_err()
        );
        assert!(dev.deliver_greedy(&[], 4).is_err());
        assert!(dev.deliver_greedy(&[-1], 4).is_err());
    }
}
