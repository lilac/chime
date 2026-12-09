//! The memory a long utterance leaves behind (apple targets, on the GPU).
//!
//! The audio tower runs the convolutions of the whole utterance as one batch of its one-second
//! chunks, so its buffers grow with the length of the audio: about 35 MB per second (a 60 s clip
//! peaks at about 2 GB). That is transient; what stayed was the allocator's cache of idle buffers,
//! which the candle fork bounds at one eighth of the device's recommended working set (about 6 GB
//! on a 64 GB Mac): after a long dictation the process kept a few GB that nothing used. The device
//! now caps the cache of its GPU when it loads, and this test is the check: it transcribes a 60 s
//! clip twice through the engine and compares the footprint of the process (`footprint(1)`, which
//! counts the buffers of the GPU too) before, after the first and after the second call.
//!
//! **A footprint is only measured on a calm machine.** `phys_footprint` counts the pages that the
//! kernel has compressed as well, and what it compresses or pages out between two readings moves
//! the number by hundreds of MiB when the machine is short of memory (one run of the lane, under
//! memory pressure level 2 with 18 GB of swap in use, read +187 and +430 MiB against a slack of
//! 128 MiB; the same test alone passes every time). So the test prints `SKIP` and asserts nothing
//! about the footprint when the kernel reports a memory-pressure level above 1
//! (`kern.memorystatus_vm_pressure_level`, which `bin/heavy` of the port reads as well) or less
//! than [`MIN_AVAILABLE`] is available (free, inactive, speculative and purgeable pages, as
//! `bin/heavy` counts them), before the engine is loaded and again after the second call (the
//! pressure may rise during the run). What it pins on a calm machine is unchanged: the same clip
//! gives the same text twice (also checked when the second skip applies, not when the first one
//! does: that one returns before the engine is loaded), the first call leaves at
//! most the cap of the allocator cache plus the slack of 128 MiB behind, and the second call of the
//! same clip grows the footprint by no more than the slack (no leak per call).
//!
//! `CHIME_MEM_SECONDS` sets the length of the clip (default 60), `CHIME_MEM_PACK` the pack (`0.6b`,
//! the default, or `pro`). The first line the test prints is how long the engine takes to load
//! (`CandleAsrDevice::load_on`: the weights, the warm-up of the pipelines, a 1 s and a 12 s silence
//! through the tower and the decoder), which is what a fresh process pays before its first
//! dictation: run it on a fresh copy of the binary with `MTL_SHADER_CACHE_SIZE=0` for the cold
//! start.

#![cfg(target_vendor = "apple")]
#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines,
    clippy::print_stderr,
    missing_docs
)]

use std::process::Command;

use chime_candle::{CandleBackend, device::select};
use chime_nn::{Backend, ComputeDevice};

use super::{
    super::asr::{CACHE_CAP, cache_cap},
    fixtures::{Pack, asr_json, clip_pcm, device_name, engine, fixtures, serial, speech_clips},
};

/// The footprint of this process in bytes, as `footprint(1)` reports it (`phys_footprint`: the
/// dirty memory of the process and the memory of its GPU allocations).
fn footprint() -> u64 {
    let out = Command::new("footprint")
        .args([
            "--noCategories",
            "-f",
            "bytes",
            "-p",
            &std::process::id().to_string(),
        ])
        .output()
        .expect("footprint(1)");
    let text = String::from_utf8_lossy(&out.stdout);
    text.lines()
        .find_map(|l| l.trim().strip_prefix("phys_footprint:"))
        .and_then(|v| v.trim().trim_end_matches('B').trim().parse().ok())
        .unwrap_or_else(|| panic!("no phys_footprint in the output of footprint(1):\n{text}"))
}

fn mib(bytes: u64) -> f64 {
    bytes as f64 / f64::from(1 << 20)
}

/// The kernel's memory-pressure level, which `bin/heavy` of the port reads too: 1 normal, 2
/// warning, 4 critical (`sysctl -n kern.memorystatus_vm_pressure_level`); `None` where it cannot
/// be read.
fn pressure_level() -> Option<u32> {
    let out = Command::new("sysctl")
        .args(["-n", "kern.memorystatus_vm_pressure_level"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout).trim().parse().ok()
}

/// The memory that is available without the kernel having to compress or page out anything, in
/// bytes: the free, inactive, speculative and purgeable pages of `vm_stat`, which is how
/// `bin/heavy` of the port counts it; `None` where it cannot be read.
fn available_bytes() -> Option<u64> {
    let out = Command::new("vm_stat").output().ok()?;
    available_from_vm_stat(&String::from_utf8_lossy(&out.stdout))
}

/// [`available_bytes`] from the text of `vm_stat` (`Mach Virtual Memory Statistics: (page size of
/// 16384 bytes)`, then one `Pages <kind>:  <count>.` line per kind).
fn available_from_vm_stat(text: &str) -> Option<u64> {
    let page: u64 = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split_whitespace()
        .next()?
        .parse()
        .ok()?;
    let pages = |kind: &str| -> Option<u64> {
        text.lines().find_map(|line| {
            line.strip_prefix(kind)?
                .strip_prefix(':')?
                .trim()
                .trim_end_matches('.')
                .parse()
                .ok()
        })
    };
    let kinds = [
        "Pages free",
        "Pages inactive",
        "Pages speculative",
        "Pages purgeable",
    ];
    let mut total = 0_u64;
    for kind in kinds {
        total += pages(kind)?;
    }
    Some(total * page)
}

/// The least memory that a run of the test wants to find available: its own peak (the model, the
/// transient buffers of the tower for a 60 s clip, about 2 GB, and a cache of up to 1 GiB) and room
/// to spare. A candle voice test is declared at 3 to 4 GB to `bin/heavy`, which also keeps 8 GB in
/// reserve for the others.
const MIN_AVAILABLE: u64 = 6 << 30;

/// Why a reading of the footprint of this process is not reliable now, or `None` when the machine
/// is calm: the kernel reports memory pressure (a level above 1), or less than [`MIN_AVAILABLE`]
/// is available. What cannot be read counts as calm, so that the test runs as it always did on a
/// host without `sysctl` or `vm_stat`.
fn why_the_footprint_is_unreliable(level: Option<u32>, available: Option<u64>) -> Option<String> {
    if let Some(level) = level.filter(|level| *level > 1) {
        return Some(format!(
            "the kernel reports memory pressure level {level} (1 is normal)"
        ));
    }
    available
        .filter(|bytes| *bytes < MIN_AVAILABLE)
        .map(|bytes| {
            format!(
                "only {} MiB of memory are available (the test wants {} MiB)",
                bytes >> 20,
                MIN_AVAILABLE >> 20
            )
        })
}

/// [`why_the_footprint_is_unreliable`] for the machine as it is now.
fn why_the_machine_is_not_calm() -> Option<String> {
    why_the_footprint_is_unreliable(pressure_level(), available_bytes())
}

/// `seconds` of speech: the clips of the dumps one after the other.
fn long_pcm(fx: &super::fixtures::Fixtures, seconds: usize, pack: Pack) -> Vec<f32> {
    let clips = speech_clips(asr_json(fx, pack));
    let mut pcm: Vec<f32> = Vec::new();
    let mut i = 0;
    while pcm.len() < seconds * 16_000 {
        pcm.extend(clip_pcm(fx, &clips[i % clips.len()]));
        i += 1;
    }
    pcm.truncate(seconds * 16_000);
    pcm
}

#[test]
fn a_long_utterance_leaves_no_more_than_the_cache_cap_behind() {
    let Some(fx) = fixtures() else { return };
    let pack = match std::env::var("CHIME_MEM_PACK").as_deref() {
        Ok("pro") => Pack::Pro,
        _ => Pack::Base,
    };
    if !fx.has_pack(pack) {
        eprintln!("SKIP: the {} pack", pack.tag());
        return;
    }
    let Ok(gpu) = select(ComputeDevice::Gpu) else {
        eprintln!("SKIP: no GPU");
        return;
    };
    let _serial = serial();
    if let Some(why) = why_the_machine_is_not_calm() {
        eprintln!("SKIP: {why}: the footprint of this process is no measure of the cache now");
        return;
    }
    let seconds: usize = std::env::var("CHIME_MEM_SECONDS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(60);
    let started = std::time::Instant::now();
    let engine = engine(fx, pack, &gpu);
    let loaded = started.elapsed();
    let warmed = std::time::Instant::now();
    engine.warmup();
    eprintln!(
        "MEMORY the {} pack loads in {:.0} ms, the engine's warm-up takes {:.0} ms more",
        pack.tag(),
        loaded.as_secs_f64() * 1e3,
        warmed.elapsed().as_secs_f64() * 1e3
    );
    let pcm = long_pcm(fx, seconds, pack);
    let before = footprint();
    let first = engine.transcribe(&pcm, "", 384).unwrap();
    let after_first = footprint();
    let second = engine.transcribe(&pcm, "", 384).unwrap();
    let after_second = footprint();
    eprintln!(
        "MEMORY {} {seconds} s clip, {} chars: before {:.0} MiB, after the first call {:.0} MiB \
         ({:+.0}), after the second {:.0} MiB ({:+.0})",
        device_name(&gpu),
        first.chars().count(),
        mib(before),
        mib(after_first),
        mib(after_first) - mib(before),
        mib(after_second),
        mib(after_second) - mib(after_first),
    );
    assert_eq!(first, second, "the same clip gives the same text twice");
    // (the pressure may have risen during the run: the numbers above are printed, not judged)
    if let Some(why) = why_the_machine_is_not_calm() {
        eprintln!("SKIP: {why} after the two calls: the footprint is not judged");
        return;
    }
    // What a long dictation leaves behind is bounded by the cap of the allocator cache (not by the
    // length of the clip), and the same clip again does not grow it. The slack is the host side:
    // the samples, the mel, the token ids, the pipelines that the first long clip creates.
    let slack = SLACK;
    // (the bound of the product, or a lower one that the environment asked for: a higher one in the
    // environment is exactly what this test is there to refuse)
    let cap = CACHE_CAP.min(cache_cap());
    assert!(
        after_first <= before + cap as u64 + slack,
        "{} MiB after the first call, {} MiB before, the cap of the cache is {} MiB",
        after_first >> 20,
        before >> 20,
        cap >> 20
    );
    assert!(
        after_second <= after_first + slack,
        "{} MiB after the second call, {} MiB after the first",
        after_second >> 20,
        after_first >> 20
    );
    CandleBackend::clear_cache();
    let cleared = footprint();
    eprintln!(
        "MEMORY after clear_cache: {:.0} MiB ({:+.0} against before)",
        mib(cleared),
        mib(cleared) - mib(before)
    );
}

/// The host-side growth that the test allows besides the cache (see above).
const SLACK: u64 = 128 << 20;

/// The machine is not judged calm when the kernel reports pressure or little memory is available,
/// and is when neither is so (or when neither can be read). A mutant that never skips fails here.
#[test]
fn the_footprint_is_not_judged_under_memory_pressure_or_with_little_memory_available() {
    let gib = 1_u64 << 30;
    assert_eq!(
        why_the_footprint_is_unreliable(Some(1), Some(20 * gib)),
        None
    );
    assert_eq!(
        why_the_footprint_is_unreliable(Some(1), Some(MIN_AVAILABLE)),
        None,
        "exactly the least that the test wants is enough"
    );
    assert_eq!(why_the_footprint_is_unreliable(None, None), None);
    for level in [2, 4] {
        let why = why_the_footprint_is_unreliable(Some(level), Some(20 * gib)).unwrap();
        assert!(why.contains(&format!("pressure level {level}")), "{why}");
        // the pressure decides, whatever else is available or known
        assert!(why_the_footprint_is_unreliable(Some(level), None).is_some());
    }
    let why = why_the_footprint_is_unreliable(Some(1), Some(gib)).unwrap();
    assert!(why.contains("only 1024 MiB"), "{why}");
    assert!(why_the_footprint_is_unreliable(None, Some(gib)).is_some());
}

/// `vm_stat` is read the way `bin/heavy` reads it: free, inactive, speculative and purgeable pages
/// times the page size, and nothing else (`Pages purged` is not `Pages purgeable`).
#[test]
fn the_text_of_vm_stat_gives_the_available_memory() {
    let sample = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                  Pages free:                               1000.\n\
                  Pages active:                             5000.\n\
                  Pages inactive:                           2000.\n\
                  Pages speculative:                         300.\n\
                  Pages throttled:                             0.\n\
                  Pages wired down:                         7777.\n\
                  Pages purgeable:                            40.\n\
                  Pages purged:                             9999.\n";
    assert_eq!(
        available_from_vm_stat(sample),
        Some((1000 + 2000 + 300 + 40) * 16384)
    );
    assert_eq!(available_from_vm_stat("not the output of vm_stat"), None);
    assert_eq!(
        available_from_vm_stat("Mach Virtual Memory Statistics: (page size of 4096 bytes)\n"),
        None,
        "a kind that is missing is no reading"
    );
}

/// The guard sees this machine: both readings work here (otherwise the skip above would be dead
/// and the test would measure under pressure after all, silently).
#[test]
fn the_pressure_and_the_available_memory_of_this_machine_can_be_read() {
    let level = pressure_level().expect("sysctl kern.memorystatus_vm_pressure_level");
    assert!([1, 2, 4].contains(&level), "pressure level {level}");
    let available = available_bytes().expect("vm_stat");
    assert!(available > 0, "{available} bytes available");
}

/// What a cap of the allocator cache costs a dictation: `transcribe` of clips of 5, 15 and 22
/// seconds (the windows of the product are at most 22 s) with several caps. What a call costs
/// depends on what the call before it left in the cache, so every cap is measured in its own
/// block of calls (three that fill the cache, then the measured ones), and the blocks of the caps
/// follow each other in a different order in every round. A measurement, not a gate: run it in
/// release mode under `with-bench-lock`, **with the engine's own ceiling lifted**: the engine caps
/// the allocator cache at 1 GiB when it loads (`CACHE_CAP` of `asr.rs`) and a ceiling only lowers,
/// so without `CHIME_CANDLE_VOICE_CACHE_CAP_MB` the `allocator` arm below (the allocator's own
/// limit, one eighth of the working set) would be the 1 GiB arm again, and the benchmark refuses to
/// run that way:
///
/// ```text
/// CHIME_CANDLE_VOICE_CACHE_CAP_MB=100000 with-bench-lock <test binary> --ignored --exact candle::tests::memory::bench_the_cache_cap --nocapture
/// ```
///
/// `CHIME_BENCH_ITERS` sets the measured calls per block, 8 by default (4 rounds).
#[test]
#[ignore = "a measurement (with-bench-lock, release build)"]
fn bench_the_cache_cap() {
    let Some(fx) = fixtures() else { return };
    let Ok(gpu) = select(ComputeDevice::Gpu) else {
        eprintln!("SKIP: no GPU");
        return;
    };
    let _serial = serial();
    // the `allocator` arm must run with the allocator's own limit (one eighth of the working set,
    // 6 GB on a 64 GB Mac): the engine's ceiling would clamp it to the 1 GiB arm
    assert!(
        cache_cap() > (8 << 30),
        "the engine's own cache ceiling ({} MiB) would clamp the `allocator` arm to the cap of 1 \
         GiB: run with CHIME_CANDLE_VOICE_CACHE_CAP_MB=100000",
        cache_cap() >> 20
    );
    let iters: usize = std::env::var("CHIME_BENCH_ITERS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(8);
    let engine = engine(fx, Pack::Base, &gpu);
    engine.warmup();
    // None = the allocator's own limit (one eighth of the working set)
    let caps: [Option<usize>; 6] = [
        None,
        Some(1024 << 20),
        Some(512 << 20),
        Some(256 << 20),
        Some(64 << 20),
        Some(0),
    ];
    let label =
        |cap: Option<usize>| cap.map_or("allocator".to_string(), |c| format!("{} MiB", c >> 20));
    for seconds in [5usize, 15, 22] {
        let pcm = long_pcm(fx, seconds, Pack::Base);
        let mut samples: Vec<Vec<f64>> = vec![Vec::new(); caps.len()];
        let mut footprints = vec![0u64; caps.len()];
        for round in 0..4 {
            for k in 0..caps.len() {
                let i = (k + round * 2) % caps.len();
                CandleBackend::set_cache_limit(caps[i].unwrap_or(usize::MAX >> 1));
                for call in 0..3 + iters {
                    let t = std::time::Instant::now();
                    engine.transcribe(&pcm, "", 384).unwrap();
                    let ms = t.elapsed().as_secs_f64() * 1e3;
                    if call >= 3 {
                        samples[i].push(ms);
                    }
                }
                footprints[i] = footprints[i].max(footprint());
            }
        }
        for (i, cap) in caps.iter().enumerate() {
            let mut s = samples[i].clone();
            s.sort_by(f64::total_cmp);
            let q = |p: f64| s[((s.len() - 1) as f64 * p).round() as usize];
            eprintln!(
                "BENCH {seconds:>2} s clip, cache cap {:>8}: p10 {:7.2} ms  p50 {:7.2} ms  p90 \
                 {:7.2} ms  (footprint up to {:.0} MiB)",
                label(*cap),
                q(0.1),
                q(0.5),
                q(0.9),
                mib(footprints[i])
            );
        }
    }
}
