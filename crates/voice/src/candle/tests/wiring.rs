//! What the loader wiring of the voice engine leaves behind (WS-INT5C-POLISH): the results of a
//! load that passes the options of the kit (parallel reads, fused rows, the bounds of the norm
//! check) and one that does not are the same bit for bit, so only what the load asks of the
//! device and what its profile shows can tell them apart.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stderr,
    missing_docs
)]

use std::time::Duration;

use chime_candle::{
    device::DType,
    hostile::{self, Limits},
    ops::norm_readbacks,
    profile::{PhaseRow, parse_tables},
};

use super::{
    super::{asr::CandleAsrDevice, tagger::CandleTaggerNet},
    fixtures::{Pack, device_name, devices, fixtures, serial, skip, voice_config},
};
use crate::edit_tagger::EditTaggerConfig;

/// The real packs, loaded through `CandleAsrDevice::load_on` as a worker's `init` does: nothing is
/// read back from the device for the norm checks of the layers or of the head (the bounds come
/// from the bytes that the load read).
#[test]
fn the_voice_load_reads_nothing_back_for_the_norm_checks() {
    let Some(fx) = fixtures() else {
        return;
    };
    let _serial = serial();
    for pack in Pack::ALL {
        let dir = fx.pack_dir(pack);
        if !fx.has_pack(pack) {
            skip::<()>(&format!("the {} pack", pack.tag()));
            continue;
        }
        let cfg = voice_config(&dir);
        for device in devices() {
            let before = norm_readbacks();
            let loaded = CandleAsrDevice::load_on(&dir, &cfg, &device).unwrap();
            let read_back = norm_readbacks() - before;
            eprintln!(
                "{} on {}: {read_back} tensors read back for the norm checks",
                pack.tag(),
                device_name(&device)
            );
            drop(loaded);
            assert_eq!(
                read_back,
                0,
                "{} on {}: the load asked the device for tensors that its bounds know",
                pack.tag(),
                device_name(&device)
            );
        }
    }
}

// -------------------------------------------------------------------------------------------------
// The profile of a load: what the engine asked the loader for. Each load runs in a child process
// with `CHIME_CANDLE_LOAD_PROFILE=1`, and the table that the engine prints is read from its stderr.
// -------------------------------------------------------------------------------------------------

/// What the child loads: `0.6b` (the voice pack) or `tagger`.
const CHILD: &str = "CHIME_VOICE_WIRING_CHILD";

/// The child: loads the real pack that it is told to, on the best device (nothing in the normal
/// run of the test binary).
#[test]
fn child_loads_a_real_pack() {
    let Some(what) = hostile::child_value(CHILD) else {
        return;
    };
    let fx = fixtures().expect("the parent found the fixtures");
    let device = devices().pop().unwrap();
    match what.as_str() {
        "0.6b" => {
            let dir = fx.pack_dir(Pack::Base);
            CandleAsrDevice::load_on(&dir, &voice_config(&dir), &device).unwrap();
        }
        "tagger" => {
            let dir = fx.models.join("edit-tagger/edit_tagger");
            let cfg: EditTaggerConfig =
                serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
            CandleTaggerNet::load_on(&dir, &cfg, &device, DType::F32).unwrap();
        }
        other => panic!("unknown pack {other}"),
    }
}

/// The table of the profiled load of `pack`, or `None` when the fixture is not there.
fn profiled(pack: &str) -> Option<Vec<PhaseRow>> {
    let fx = fixtures()?;
    let present = match pack {
        "0.6b" => fx.has_pack(Pack::Base),
        _ => fx
            .models
            .join("edit-tagger/edit_tagger/model.safetensors")
            .is_file(),
    };
    if !present {
        return skip(&format!("the {pack} pack"));
    }
    let _serial = serial();
    let run = hostile::run_test(
        "candle::tests::wiring::child_loads_a_real_pack",
        &[(CHILD, pack), ("CHIME_CANDLE_LOAD_PROFILE", "1")],
        Limits {
            rss_mib: 6 * 1024,
            time: Duration::from_secs(120),
        },
    );
    assert!(run.passed(), "{run}");
    Some(parse_tables(&run.stderr))
}

/// What the profile of an engine that loads its weights through the options of the kit shows: the
/// tensors are read on the threads of the loader (`chime-candle-load-*`), the QKV and gate/up
/// projections come fused from the loader (no `fuse` phase in the layers), and the bounds of the
/// norm check are computed from the bytes that were read (a `bounds` phase). The results are the
/// same bit for bit without all of it, so a merge or a refactor that dropped the options of an
/// engine would pass every other test.
fn assert_wired(what: &str, rows: &[PhaseRow]) {
    let phases: Vec<&str> = rows.iter().map(|r| r.phase.as_str()).collect();
    assert!(
        rows.iter().any(|r| r.phase == "read"
            && r.threads
                .iter()
                .any(|t| t.starts_with("chime-candle-load-"))),
        "{what}: no `read` phase on the threads of the loader: {rows:?}"
    );
    assert!(
        phases.contains(&"bounds"),
        "{what}: no `bounds` phase (the options of the load did not ask for the bounds): \
         {phases:?}"
    );
    assert!(
        !phases.contains(&"fuse"),
        "{what}: the layers concatenated projections that the loader should have fused: {phases:?}"
    );
}

#[test]
fn the_voice_load_reads_in_parallel_fuses_in_the_loader_and_computes_the_bounds() {
    if let Some(rows) = profiled("0.6b") {
        assert_wired("the voice engine (0.6B pack)", &rows);
    }
}

#[test]
fn the_tagger_load_reads_in_parallel_fuses_in_the_loader_and_computes_the_bounds() {
    if let Some(rows) = profiled("tagger") {
        assert_wired("the edit tagger", &rows);
    }
}

/// The edit tagger's backbone is the kit's block as well: the real pack loads without a tensor
/// read back from the device for the norm checks.
#[test]
fn the_tagger_load_reads_nothing_back_for_the_norm_checks() {
    let Some(fx) = fixtures() else {
        return;
    };
    let dir = fx.models.join("edit-tagger/edit_tagger");
    if !dir.join("model.safetensors").is_file() {
        skip::<()>("the edit tagger pack");
        return;
    }
    let cfg: EditTaggerConfig =
        serde_json::from_slice(&std::fs::read(dir.join("config.json")).unwrap()).unwrap();
    let _serial = serial();
    for device in devices() {
        let before = norm_readbacks();
        let net = CandleTaggerNet::load_on(&dir, &cfg, &device, DType::F32).unwrap();
        let read_back = norm_readbacks() - before;
        drop(net);
        assert_eq!(
            read_back,
            0,
            "the tagger on {}: the load asked the device for tensors that its bounds know",
            device_name(&device)
        );
    }
}
