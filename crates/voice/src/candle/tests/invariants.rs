//! Gates V2.3 and V2.5 of WS-V2 (FINAL 6.6) on the real packs, driven by the dumps of the real
//! Rust-MLX engine.
//!
//! * **V2.3** the invariants of contract B10: `deliver_speculative == deliver_greedy` on every case
//!   of `deliver_{0.6b,pro}.json` (and both equal the dump, pass by pass of the speculative loop);
//!   the streaming final equals the cold decode of the same PCM; a preview-verify draft, however
//!   wrong, gives the cold greedy ids; a cancelled preview returns nothing and leaves the engine
//!   usable (the audio cache is NOT promised untouched: the reference device does not promise it
//!   either, `golden/voice/ARCHITECTURE.md` section 8.2).
//! * **V2.5** the tick sequence of `streaming_{0.6b,pro}_zh_long_15s.json`: the worker's preview
//!   schedule replayed through `AsrEngine<CandleBackend>`; per tick the audio-window cache
//!   transitions (finalized windows and the loudness they were stored under), the forced prefix
//!   (`LocalAgreement-2`), the verification drafts of the final flush and the emitted ids equal the
//!   dump's. The wall clock does not enter the dump (previews depend on sample counts only), so
//!   nothing here is excused for timing.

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
    missing_docs
)]

use std::{
    sync::atomic::{AtomicU64, Ordering},
    thread,
    time::Duration,
};

use chime_candle::{CandleBackend, device::Device};
use serde_json::Value;

use super::{
    super::{
        asr::CandleAsrDevice,
        decoder::Decoder,
        probe::{self, Probe},
    },
    fixtures::{
        Fixtures, Pack, asr_json, asr_tensors, clip_pcm, device_name, devices, engine, fixtures,
        host, ids_of, load_device, read_json, read_wav, serial, speech_clips, tol_lp, top5,
    },
};
use crate::{AsrDevice, AsrStreamCache, PreviewCancel, has_speech_energy};

/// The rows of a dump whose golden top-1/top-2 margin is below `2 tol_lp` (near-ties).
fn near_tie_rows(lp: &[f32], tol: f64) -> impl Fn(usize) -> bool + '_ {
    move |row| {
        lp.get(row * 5..row * 5 + 2)
            .is_some_and(|l| f64::from(l[0] - l[1]) <= 2.0 * tol)
    }
}

// ------------------------------------------------------------------------------------------------
// V2.3: Pass 2 (`deliver`), speculation equals greedy
// ------------------------------------------------------------------------------------------------

fn run_deliver(pack: Pack, device: &Device) {
    let Some(fx) = fixtures() else {
        return;
    };
    if !fx.has_pack(pack)
        || !fx
            .real_engine(&format!("deliver_{}.json", pack.tag()))
            .is_file()
    {
        eprintln!("SKIP: pack {pack:?} or its deliver dump");
        return;
    }
    let _serial = serial();
    let eng = engine(fx, pack, device);
    let golden = read_json(&fx.real_engine(&format!("deliver_{}.json", pack.tag())));
    let tol = tol_lp(fx);
    let mut failures = Vec::new();
    let (mut cases, mut passes) = (0, 0);
    let mut sorted: Vec<(&String, &Value)> = golden["cases"].as_object().unwrap().iter().collect();
    sorted.sort_by_key(|(name, _)| (*name).clone());
    for (name, case) in sorted {
        let system = case["system_prompt"].as_str().unwrap();
        let draft = case["draft"].as_str().unwrap();
        let want_greedy = ids_of(&case["greedy_ids"]);
        let want_pld = ids_of(&case["pld_ids"]);
        assert_eq!(want_greedy, want_pld, "{name}: the dump is lossless");

        probe::start();
        let greedy_text = eng.deliver_text_greedy(system, draft, 160).unwrap();
        let greedy: Probe = probe::finish();
        probe::start();
        let pld_text = eng.deliver_text(system, draft, 160).unwrap();
        let pld: Probe = probe::finish();
        let greedy_ids = &greedy.decode.last().unwrap().ids;
        let pld_ids = &pld.decode.last().unwrap().ids;

        // the invariant: speculation never changes the output
        if greedy_ids != pld_ids || greedy_text != pld_text {
            failures.push(format!(
                "{name}: deliver_text {pld_ids:?} differs from deliver_text_greedy {greedy_ids:?}"
            ));
        }
        // and both are the real engine's ids, up to a near-tie of its own greedy rows
        let lp: Vec<f32> =
            host(&load_golden_tensors(fx, pack, "deliver")[&format!("{name}.topk_lp")]);
        match super::fixtures::ids_equal_up_to_near_tie(
            greedy_ids,
            &want_greedy,
            near_tie_rows(&lp, tol),
        ) {
            Ok(None) => {
                if greedy_text != case["greedy_text"].as_str().unwrap() {
                    failures.push(format!("{name}: same ids, different text {greedy_text:?}"));
                }
            }
            Ok(Some(at)) => eprintln!("{name}: diverges from the dump at token {at}, a near-tie"),
            Err(e) => failures.push(format!("{name}: {e}")),
        }
        // the speculative loop pass by pass (a pure function of the ids, so equal when they are)
        if greedy_ids == &want_greedy {
            let events: Vec<_> = pld
                .verify
                .iter()
                .map(|e| {
                    (
                        e.anchor,
                        e.draft.clone(),
                        e.accepted,
                        e.matched_all,
                        e.next_tok,
                        e.out_len,
                    )
                })
                .collect();
            let want_events: Vec<_> = case["verify_events"]
                .as_array()
                .unwrap()
                .iter()
                .map(|e| {
                    (
                        i32::try_from(e["anchor"].as_i64().unwrap()).unwrap(),
                        ids_of(&e["draft"]),
                        usize::try_from(e["accepted"].as_u64().unwrap()).unwrap(),
                        e["matched_all"].as_bool().unwrap(),
                        i32::try_from(e["next_tok"].as_i64().unwrap()).unwrap(),
                        usize::try_from(e["out_len"].as_u64().unwrap()).unwrap(),
                    )
                })
                .collect();
            if events != want_events {
                failures.push(format!(
                    "{name}: verification passes differ from the dump\n  candle {events:?}\n  \
                     dump   {want_events:?}"
                ));
            }
            passes += events.len();
        }
        cases += 1;
    }
    eprintln!(
        "V2.3 deliver {pack:?} on {}: {cases} cases, {passes} verification passes compared with \
         the dump",
        device_name(device)
    );
    assert!(
        failures.is_empty(),
        "V2.3 deliver {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
}

fn load_golden_tensors(
    fx: &Fixtures,
    pack: Pack,
    kind: &str,
) -> std::sync::Arc<chime_candle::loader::RawTensors> {
    super::fixtures::load_file(
        &fx.real_engine(&format!("{kind}_{}.safetensors", pack.tag())),
        &Device::Cpu,
    )
}

#[test]
fn v2_3_deliver_speculative_equals_greedy_0_6b() {
    for device in devices() {
        run_deliver(Pack::Base, &device);
    }
}

#[test]
fn v2_3_deliver_speculative_equals_greedy_pro() {
    for device in devices() {
        run_deliver(Pack::Pro, &device);
    }
}

// ------------------------------------------------------------------------------------------------
// V2.3: preview verification is lossless, cancellation leaves the engine usable
// ------------------------------------------------------------------------------------------------

/// Drafts for a decode `ids`: the previous preview (a truncated decode of a truncated clip is
/// approximated by the head of the ids), a substitution, an insertion, a deletion, garbage.
fn bad_drafts(ids: &[i32]) -> Vec<Vec<i32>> {
    let n = ids.len();
    let mut out = vec![ids.to_vec(), ids[..n * 2 / 3].to_vec(), vec![51647; 12]];
    let mut sub = ids.to_vec();
    sub[n / 2] = (sub[n / 2] + 17) % 51_000;
    out.push(sub);
    let mut ins = ids.to_vec();
    ins.insert(n / 2, 220);
    out.push(ins);
    let mut del = ids.to_vec();
    del.remove(n / 2);
    out.push(del);
    out.push(ids[3..].to_vec());
    out
}

fn run_preview_verify(pack: Pack, device: &Device) {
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
    let tol = tol_lp(fx);
    let tensors = asr_tensors(fx, pack);
    let clips: Vec<String> = if device.is_cpu() {
        ["zh_short_1s", "zh_daily_01"].map(String::from).to_vec()
    } else {
        speech_clips(asr)
    };
    let mut failures = Vec::new();
    let mut verified = 0;
    for clip in clips {
        let c = &asr["clips"][clip.as_str()];
        let prefix = ids_of(&c["prefix_ids"]);
        let suffix = ids_of(&c["suffix_ids"]);
        let pcm = clip_pcm(fx, &clip);
        let (mel, _) = dev.mel_with_max(&pcm).unwrap();
        let feats = dev.encode_audio(&mel).unwrap();
        let cold = dev
            .decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, None)
            .unwrap();
        // the golden margins excuse a divergence of the verified run from the cold run only at
        // the rows where the cold run itself is within f16 noise of a tie
        let lp = host(&tensors[&format!("{clip}.dec.topk_lp")]);
        let tie = near_tie_rows(&lp, tol);
        for (i, draft) in bad_drafts(&cold.ids).iter().enumerate() {
            let got = dev
                .decode_greedy(&prefix, &feats, &suffix, &[], draft, 256, None)
                .unwrap();
            verified += 1;
            if got.ids != cold.ids || got.hit_loop != cold.hit_loop {
                let at = got
                    .ids
                    .iter()
                    .zip(&cold.ids)
                    .position(|(a, b)| a != b)
                    .unwrap_or(got.ids.len().min(cold.ids.len()));
                failures.push(format!(
                    "{clip} draft {i}: verified ids differ from cold at token {at}{}",
                    if tie(at) {
                        " (a near-tie row)"
                    } else {
                        " (NOT a near-tie)"
                    }
                ));
            }
        }
        // a forced prefix (LocalAgreement-2): the decode continues the forced tokens
        let forced = &cold.ids[..cold.ids.len().min(12)];
        let with_forced = dev
            .decode_greedy(&prefix, &feats, &suffix, forced, &[], 256, None)
            .unwrap();
        if with_forced.ids != cold.ids {
            let at = with_forced
                .ids
                .iter()
                .zip(&cold.ids)
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            failures.push(format!(
                "{clip}: forcing the first {} cold tokens changed the output at token {at}{}",
                forced.len(),
                if tie(at) {
                    " (a near-tie row)"
                } else {
                    " (NOT a near-tie)"
                }
            ));
        }
    }
    eprintln!(
        "V2.3 preview-verify {pack:?} on {}: {verified} verified decodes equal the cold decode",
        device_name(device)
    );
    assert!(
        failures.is_empty(),
        "V2.3 preview-verify {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
}

#[test]
fn v2_3_preview_verification_equals_cold_greedy_0_6b() {
    for device in devices() {
        run_preview_verify(Pack::Base, &device);
    }
}

#[test]
fn v2_3_preview_verification_equals_cold_greedy_pro_lora() {
    for device in devices() {
        run_preview_verify(Pack::ProLora, &device);
    }
}

#[test]
fn v2_3_a_cancelled_preview_returns_nothing_and_the_engine_stays_usable() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for device in devices() {
        let pack = Pack::Base;
        let dev = load_device(fx, pack, &device);
        let asr = asr_json(fx, pack);
        let clip = "zh_long_15s";
        let c = &asr["clips"][clip];
        let prefix = ids_of(&c["prefix_ids"]);
        let suffix = ids_of(&c["suffix_ids"]);
        let want = ids_of(&c["out_ids"]);
        let pcm = clip_pcm(fx, clip);
        let (mel, mel_max) = dev.mel_with_max(&pcm).unwrap();
        let mut cache = <CandleAsrDevice as AsrDevice>::AudioCache::default();
        let feats = dev.encode_audio_cached(&mel, mel_max, &mut cache).unwrap();

        // already stale: nothing is computed
        let generation = AtomicU64::new(1);
        let stale = PreviewCancel::new(&generation, 0);
        for draft in [&[][..], &want[..]] {
            let out = dev
                .decode_greedy(&prefix, &feats, &suffix, &[], draft, 256, Some(stale))
                .unwrap();
            assert!(out.cancelled && out.ids.is_empty());
        }

        // cancelled in the middle of the decode by another thread: with the clip's 42 tokens at
        // a couple of milliseconds each the signal lands inside the loop (retry with an earlier
        // signal until it does, so a slow scheduler cannot make the test flaky)
        let mut observed = false;
        for delay_us in [4_000_u64, 2_000, 1_000, 500, 250, 100, 0] {
            let generation = AtomicU64::new(0);
            let out = thread::scope(|s| {
                let g = &generation;
                s.spawn(move || {
                    thread::sleep(Duration::from_micros(delay_us));
                    g.fetch_add(1, Ordering::Release);
                });
                let token = PreviewCancel::new(&generation, 0);
                dev.decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, Some(token))
                    .unwrap()
            });
            if out.cancelled {
                assert!(out.ids.is_empty(), "a cancelled decode returns no ids");
                observed = true;
                break;
            }
            assert_eq!(out.ids, want, "an uncancelled decode is the golden one");
        }
        assert!(observed, "no cancellation landed inside the decode");

        // the engine and its pooled cache are usable afterwards, with the same audio features
        let again = dev
            .decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, None)
            .unwrap();
        assert_eq!(again.ids, want, "{}", device_name(&device));
    }
}

// ------------------------------------------------------------------------------------------------
// V2.3 and V2.5: streaming
// ------------------------------------------------------------------------------------------------

const SAMPLE_RATE: usize = 16_000;
const FIRST_PREVIEW_MIN_SAMPLES: usize = (SAMPLE_RATE * 28) / 100;
const STREAM_MIN_NEW_SAMPLES: usize = (SAMPLE_RATE * 18) / 100;

fn close(a: f64, b: f64, tol: f64) -> bool {
    (a - b).abs() <= tol
}

fn run_streaming(pack: Pack, device: &Device) {
    let Some(fx) = fixtures() else {
        return;
    };
    let clip_name = "zh_long_15s";
    let path = fx.real_engine(&format!("streaming_{}_{clip_name}.json", pack.tag()));
    if !fx.has_pack(pack) || !path.is_file() {
        eprintln!("SKIP: pack {pack:?} or its streaming dump");
        return;
    }
    let _serial = serial();
    let eng = engine(fx, pack, device);
    let golden = read_json(&path);
    let pcm = read_wav(&fx.audio.join(format!("{clip_name}.wav")));
    assert_eq!(pcm.len() as u64, golden["pcm_len"].as_u64().unwrap());
    let hop = golden["schedule"]["hop_samples"].as_u64().unwrap() as usize;

    let mut failures: Vec<String> = Vec::new();
    let mut cache = AsrStreamCache::<CandleBackend>::default();
    let mut active: Vec<f32> = Vec::new();
    let mut last_preview_samples = 0usize;
    let mut ticks = Vec::new();
    for chunk in pcm.chunks(hop) {
        active.extend_from_slice(chunk);
        let min_required = if last_preview_samples == 0 {
            FIRST_PREVIEW_MIN_SAMPLES
        } else {
            last_preview_samples + STREAM_MIN_NEW_SAMPLES
        };
        if active.len() >= min_required && has_speech_energy(&active) {
            last_preview_samples = active.len();
            let approx_secs = active.len().div_ceil(SAMPLE_RATE);
            let budget = (approx_secs * 10 + 12).clamp(24, 160);
            probe::start();
            let text = eng
                .transcribe_streaming_cancellable(&active, "", budget, &mut cache, false, None)
                .unwrap()
                .unwrap_or_default();
            ticks.push((active.len(), budget, text, probe::finish()));
        }
    }

    let previews = golden["previews"].as_array().unwrap();
    if ticks.len() != previews.len() {
        failures.push(format!(
            "{} previews, the dump has {}",
            ticks.len(),
            previews.len()
        ));
    }
    let mut cache_transitions = 0;
    let mut forced_ticks = 0;
    for (i, ((samples, budget, text, p), g)) in ticks.iter().zip(previews).enumerate() {
        let tag = format!("preview {i}");
        if *samples as u64 != g["active_samples"].as_u64().unwrap()
            || *budget as u64 != g["budget"].as_u64().unwrap()
        {
            failures.push(format!("{tag}: schedule differs"));
            continue;
        }
        let call = &g["stream_call"];
        let first = p.decode.first().unwrap();
        let last = p.decode.last().unwrap();
        let want_ids = ids_of(&call["out_ids"]);
        if first.forced_len as u64 != call["forced_len"].as_u64().unwrap()
            || first.max_tokens as u64 != call["decode_budget"].as_u64().unwrap()
        {
            failures.push(format!(
                "{tag}: forced prefix {} (budget {}), the dump has {} ({})",
                first.forced_len, first.max_tokens, call["forced_len"], call["decode_budget"]
            ));
        }
        forced_ticks += usize::from(first.forced_len > 0);
        if last.ids != want_ids || last.hit_loop != call["hit_loop"].as_bool().unwrap() {
            failures.push(format!("{tag}: ids {:?}\n   dump {:?}", last.ids, want_ids));
        }
        if text != g["text"].as_str().unwrap() {
            failures.push(format!("{tag}: text {text:?}, the dump has {}", g["text"]));
        }
        // the audio-window cache transition
        let ac = &g["audio_cache"];
        let ev = p.cache.first().unwrap();
        let after = &call["cache_after"];
        let ok = ev.feat_len as u64 == ac["feat_len"].as_u64().unwrap()
            && close(f64::from(ev.mel_max), ac["mel_max"].as_f64().unwrap(), 2e-3)
            && ev.windows_before as u64 == ac["cached_full_windows"].as_u64().unwrap()
            && close(
                f64::from(ev.mel_max_before),
                ac["cached_mel_max"].as_f64().unwrap(),
                2e-3,
            )
            && ev.windows_after as u64 == after["cached_full_windows"].as_u64().unwrap()
            && close(
                f64::from(ev.mel_max_after),
                after["cached_mel_max"].as_f64().unwrap(),
                2e-3,
            );
        if !ok {
            failures.push(format!(
                "{tag}: audio cache {ev:?}, the dump has {ac} -> {after}"
            ));
        }
        cache_transitions += usize::from(ev.windows_after != ev.windows_before);
    }

    // the final flush: the last preview is the verification draft
    let mut final_pcm = active.clone();
    final_pcm.resize(final_pcm.len() + SAMPLE_RATE / 5, 0.0);
    let fin = &golden["final"];
    probe::start();
    let streamed = eng
        .transcribe_streaming(&final_pcm, "", 384, &mut cache, true)
        .unwrap();
    let flush = probe::finish();
    probe::start();
    let cold = eng.transcribe(&final_pcm, "", 384).unwrap();
    let cold_probe = probe::finish();
    probe::start();
    let mut fresh = AsrStreamCache::<CandleBackend>::default();
    let fresh_text = eng
        .transcribe_streaming(&final_pcm, "", 384, &mut fresh, true)
        .unwrap();
    let fresh_probe = probe::finish();

    // V2.3: streaming final equals cold final
    if streamed != cold {
        failures.push(format!(
            "final {streamed:?} differs from the cold decode {cold:?}"
        ));
    }
    if fresh_text != cold {
        failures.push(format!(
            "a fresh-cache final {fresh_text:?} differs from the cold {cold:?}"
        ));
    }
    // V2.5: equal to the dump
    let call = &fin["stream_call"];
    let last = flush.decode.last().unwrap();
    if last.ids != ids_of(&call["out_ids"])
        || last.verify_draft_len as u64 != call["verify_draft_len"].as_u64().unwrap()
        || last.forced_len != 0
    {
        failures.push(format!("final decode {last:?}\n   dump {call}"));
    }
    if cold_probe.decode.last().unwrap().ids != ids_of(&fin["cold_ids"]) {
        failures.push("the cold ids differ from the dump".into());
    }
    if streamed != fin["streamed_text"].as_str().unwrap()
        || fresh_text != fin["fresh_cache_final_text"].as_str().unwrap()
    {
        failures.push(format!(
            "final text {streamed:?}, the dump has {}",
            fin["streamed_text"]
        ));
    }
    let events: Vec<_> = flush
        .verify
        .iter()
        .map(|e| {
            (
                e.anchor,
                e.draft.clone(),
                e.accepted,
                e.matched_all,
                e.next_tok,
                e.out_len,
            )
        })
        .collect();
    let want_events: Vec<_> = fin["spec_verify_events"]
        .as_array()
        .unwrap()
        .iter()
        .map(|e| {
            (
                i32::try_from(e["anchor"].as_i64().unwrap()).unwrap(),
                ids_of(&e["draft"]),
                usize::try_from(e["accepted"].as_u64().unwrap()).unwrap(),
                e["matched_all"].as_bool().unwrap(),
                i32::try_from(e["next_tok"].as_i64().unwrap()).unwrap(),
                usize::try_from(e["out_len"].as_u64().unwrap()).unwrap(),
            )
        })
        .collect();
    if events != want_events {
        failures.push(format!(
            "final verification passes differ\n  candle {events:?}\n  dump   {want_events:?}"
        ));
    }
    let _ = fresh_probe;
    eprintln!(
        "V2.5 {pack:?} on {}: {} ticks replayed ({forced_ticks} with a forced prefix, \
         {cache_transitions} cache transitions), final flush {} verification passes (dump {})",
        device_name(device),
        ticks.len(),
        events.len(),
        want_events.len()
    );
    assert!(
        failures.is_empty(),
        "V2.5 {pack:?} on {}:\n{}",
        device_name(device),
        failures.join("\n")
    );
}

#[test]
fn v2_5_streaming_ticks_equal_the_dump_0_6b() {
    // the replay runs 60 decodes of a 15 s clip: on the CPU only when asked for
    for device in devices() {
        if device.is_cpu() && std::env::var("CHIME_CPU_STREAMING").is_err() {
            continue;
        }
        run_streaming(Pack::Base, &device);
    }
}

#[test]
fn v2_5_streaming_ticks_equal_the_dump_pro() {
    for device in devices() {
        if device.is_cpu() && std::env::var("CHIME_CPU_STREAMING").is_err() {
            continue;
        }
        run_streaming(Pack::Pro, &device);
    }
}

#[test]
fn v2_3_preview_verification_equals_cold_greedy_pro() {
    for device in devices() {
        run_preview_verify(Pack::Pro, &device);
    }
}

/// splitmix64 for the stress below.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

/// A random edit of the cold ids: a mix of substitutions, insertions, deletions, truncations and a
/// foreign prefix, the shapes a stale streaming preview takes.
fn random_draft(ids: &[i32], rng: &mut Rng) -> Vec<i32> {
    let mut d = ids.to_vec();
    for _ in 0..=rng.below(4) {
        if d.len() < 4 {
            break;
        }
        let at = rng.below(d.len());
        match rng.below(5) {
            0 => d[at] = i32::try_from(rng.below(51_000)).unwrap(),
            1 => d.insert(at, i32::try_from(rng.below(51_000)).unwrap()),
            2 => {
                d.remove(at);
            }
            3 => d.truncate(at.max(3)),
            _ => {
                let junk: Vec<i32> = (0..=rng.below(6))
                    .map(|_| i32::try_from(rng.below(51_000)).unwrap())
                    .collect();
                d.splice(..0, junk);
            }
        }
    }
    d
}

/// A stress run (not part of the default suite): thousands of random stale drafts on the real
/// packs, each verified decode compared with the cold decode (`CHIME_STRESS_DRAFTS`, default 40
/// per clip). The contract is that a draft never changes the output; the only excused difference
/// is a near-tie of the model itself.
#[test]
#[ignore = "stress: a few minutes on Metal"]
fn stress_random_drafts_never_change_the_output() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    let per_clip: usize = std::env::var("CHIME_STRESS_DRAFTS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(40);
    for device in devices().into_iter().filter(|d| !d.is_cpu()) {
        for pack in Pack::ALL {
            if !fx.has_pack(pack) {
                continue;
            }
            let dev = load_device(fx, pack, &device);
            let asr = asr_json(fx, pack);
            let (mut total, mut equal) = (0_usize, 0_usize);
            let mut rng = Rng(0x00C0_FFEE ^ pack as u64);
            for clip in speech_clips(asr) {
                let c = &asr["clips"][clip.as_str()];
                let prefix = ids_of(&c["prefix_ids"]);
                let suffix = ids_of(&c["suffix_ids"]);
                let pcm = clip_pcm(fx, &clip);
                let (mel, _) = dev.mel_with_max(&pcm).unwrap();
                let feats = dev.encode_audio(&mel).unwrap();
                let cold = dev
                    .decode_greedy(&prefix, &feats, &suffix, &[], &[], 256, None)
                    .unwrap();
                for _ in 0..per_clip {
                    let draft = random_draft(&cold.ids, &mut rng);
                    let got = dev
                        .decode_greedy(&prefix, &feats, &suffix, &[], &draft, 256, None)
                        .unwrap();
                    total += 1;
                    if got.ids == cold.ids && got.hit_loop == cold.hit_loop {
                        equal += 1;
                    } else {
                        eprintln!(
                            "MISMATCH {pack:?} {clip}: draft {draft:?}\n  cold {:?}\n  got  {:?}",
                            cold.ids, got.ids
                        );
                    }
                }
            }
            eprintln!(
                "STRESS {pack:?} on {}: {equal} of {total} verified decodes equal the cold decode",
                device_name(&device)
            );
            assert_eq!(equal, total, "{pack:?}");
        }
    }
}

/// How far a verification row is from the single-step row of the same token: the logits of the
/// `valid` rows of an 8-row verification pass against the logits of the same tokens fed one at a
/// time (same prefix, same cache), on the real packs. The guarantee of the verification loop is
/// "never changes the output"; this measures how much numerical room that rests on (the batch and
/// the single-row kernels of the quantized matmul and of the attention are different kernels).
#[test]
#[ignore = "measurement: prints the logit differences between verification rows and single steps"]
fn measure_verification_rows_against_single_steps() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for device in devices().into_iter().filter(|d| !d.is_cpu()) {
        for pack in Pack::ALL {
            if !fx.has_pack(pack) {
                continue;
            }
            let dev = load_device(fx, pack, &device);
            let dec = dev.decoder();
            let asr = asr_json(fx, pack);
            let tensors = asr_tensors(fx, pack);
            let (mut rows, mut identical, mut worst, mut flips) =
                (0_usize, 0_usize, 0.0_f64, 0_usize);
            for clip in speech_clips(asr) {
                let c = &asr["clips"][clip.as_str()];
                let out_ids = ids_of(&c["out_ids"]);
                if out_ids.len() < 10 {
                    continue;
                }
                let feats = tensors[&format!("{clip}.audio.proj_out")]
                    .to_device(&device)
                    .unwrap()
                    .to_dtype(dec.dtype())
                    .unwrap();
                let x = dec
                    .prompt_embeds(
                        &ids_of(&c["prefix_ids"]),
                        &feats,
                        &ids_of(&c["suffix_ids"]),
                        &[],
                    )
                    .unwrap();
                let (_, len, _) = x.dims3().unwrap();
                // single steps: the logits after each of the first 7 tokens
                let mut arena = dec.lease(Decoder::arena_positions(len, 64)).unwrap();
                let _ = dec.prefill(&x, &mut arena).unwrap();
                let base = arena.offset();
                let mut single = Vec::new();
                for &t in &out_ids[..7] {
                    let e = dec.text_embeds(&[t]).unwrap();
                    let h = dec.forward(&e, &mut arena).unwrap();
                    single.push(host(&dec.logits(&h).unwrap()));
                }
                // one verification pass over the same 7 tokens (padded to 8 rows)
                arena.truncate(base).unwrap();
                let ids = crate::spec_decode::pack_spec_verify_ids(out_ids[0], &out_ids[1..7]);
                let e = dec.text_embeds(&ids).unwrap();
                let h = dec.forward(&e, &mut arena).unwrap();
                let batch = host(&dec.logits(&h.narrow(1, 0, 7).unwrap()).unwrap());
                let vocab = single[0].len();
                for (r, row) in single.iter().enumerate() {
                    let b = &batch[r * vocab..(r + 1) * vocab];
                    let d = row
                        .iter()
                        .zip(b)
                        .map(|(a, b)| f64::from((a - b).abs()))
                        .fold(0.0_f64, f64::max);
                    rows += 1;
                    identical += usize::from(d == 0.0);
                    worst = worst.max(d);
                    flips += usize::from(top5(row).0[0] != top5(b).0[0]);
                }
            }
            eprintln!(
                "VERIFY-ROWS {pack:?} on {}: {identical} of {rows} rows bit-identical to the \
                 single-step logits, worst max|dlogit| {worst:.4}, argmax differs on {flips}",
                device_name(&device)
            );
        }
    }
}
