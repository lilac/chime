//! A hostile layer count through the engine of the voice crate, on a real pack.
//!
//! `voice_config.json` says how many layers the text decoder has, and a hostile pack can say
//! anything: the contract is that the engine answers with an `Err` at once and with the memory of
//! the file, never a hang and never unbounded memory (the MLX engine's answer is an immediate
//! error: its loop stops at the first layer the file lacks). The synthetic arms of this file's
//! contract are `synthetic::a_hostile_layer_count_is_an_error_at_once` (the decoder) and
//! `tagger::tests::a_hostile_layer_count_is_an_error_at_once` (the edit tagger); this one loads
//! the real 0.6B pack through `CandleAsrDevice::load_on`, which is what a worker's `init` does, on
//! every device of the run: the planner of the loader, the decoder, the thread that builds the KV
//! arena from the configuration while the weights are read, and the audio tower. It needs the
//! fixtures (it skips without them, `CHIME_REQUIRE_FIXTURES=1` turns the skip into a failure).
//!
//! Every load runs in a child process that is killed when it holds more than the file and a GiB,
//! or runs for a minute (`chime_candle::hostile`).

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    missing_docs
)]

use std::time::{Duration, Instant};

use chime_candle::hostile::{self, Limits};

use super::{
    super::asr::CandleAsrDevice,
    fixtures::{Pack, device_name, devices, fixtures, skip, voice_config},
};

/// What the child is told: `<device name>:<layer count>`.
const HOSTILE: &str = "CHIME_VOICE_HOSTILE_PACK";

/// The child: the real 0.6B pack with the layer count of its configuration replaced (nothing in
/// the normal run of the test binary).
#[test]
fn child_loads_the_real_pack_with_a_hostile_layer_count() {
    let Some(told) = hostile::child_value(HOSTILE) else {
        return;
    };
    let (device, count) = told.split_once(':').unwrap();
    let fx = fixtures().expect("the parent found the fixtures");
    let dir = fx.pack_dir(Pack::Base);
    let mut cfg = voice_config(&dir);
    let real = cfg.text.num_hidden_layers;
    cfg.text.num_hidden_layers = count.parse().unwrap();
    let device = devices()
        .into_iter()
        .find(|d| device_name(d) == device)
        .unwrap();
    let started = Instant::now();
    let err = match CandleAsrDevice::load_on(&dir, &cfg, &device) {
        Err(e) => e.to_string(),
        Ok(_) => panic!("a pack of {real} layers loaded with a count of {count}"),
    };
    // the first layer that the file lacks
    assert!(err.contains(&format!("model.layers.{real}")), "{err}");
    eprintln!(
        "HOSTILE {count} layers on {}: `{err}` in {:?}",
        device_name(&device),
        started.elapsed()
    );
}

/// 50 million and 10^9 layers, on every device: the error of the first layer that the file lacks,
/// at once, in a process that never holds more than the file and a GiB.
#[test]
fn a_hostile_layer_count_is_an_error_at_once_on_the_real_pack() {
    let Some(fx) = fixtures() else {
        return;
    };
    if !fx.has_pack(Pack::Base) {
        skip::<()>("the 0.6B voice pack");
        return;
    }
    let file = std::fs::metadata(fx.pack_dir(Pack::Base).join("model.safetensors"))
        .unwrap()
        .len();
    let limits = Limits {
        rss_mib: (file >> 20) + 1024,
        time: Duration::from_secs(60),
    };
    let _serial = super::fixtures::serial();
    for device in devices() {
        for count in ["50000000", "1000000000"] {
            let told = format!("{}:{count}", device_name(&device));
            let run = hostile::run_test(
                "candle::tests::hostile::child_loads_the_real_pack_with_a_hostile_layer_count",
                &[(HOSTILE, told.as_str())],
                limits,
            );
            eprintln!(
                "the 0.6B pack on {}, {count} layers: {run}",
                device_name(&device)
            );
            assert!(run.passed(), "{told}: {run}");
        }
    }
}
