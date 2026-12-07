//! What the loader wiring of the rewrite engine leaves behind (WS-INT5C-POLISH): the model that
//! loads through the options of the kit (reads on the threads of the loader, the QKV and gate/up
//! projections fused while they are read) and one that does not are the same bit for bit, so the
//! profile of the load is what tells them apart. The load runs in a child process with
//! `CHIME_CANDLE_LOAD_PROFILE=1` and the table that the engine prints is read from its stderr.
//!
//! The rewrite engine has no `bounds` phase and must not have one: its layer (`RewriteLayer`) is
//! its own and has no fused norm product to guard (the bounds exist for `norm_product_is_safe`,
//! which the kit's `Qwen3Block` asks for), so its load passes `Qwen3Block::fusion_options`, not
//! `load_options`.

use std::time::Duration;

use chime_candle::{
    device,
    hostile::{self, Limits},
    profile::parse_tables,
};

use super::{model_pack, voice_golden_dir};
use crate::{Qwen3Config, candle::lm::CandleChatLm};

/// Set for the child: load the real pack.
const CHILD: &str = "CHIME_REWRITE_WIRING_CHILD";

/// The child: loads the real rewrite pack on the default device (nothing in the normal run of the
/// test binary).
#[test]
fn child_loads_the_real_pack() {
    if hostile::child_value(CHILD).is_none() {
        return;
    }
    let golden = voice_golden_dir().unwrap();
    let pack = model_pack(&golden, "rewrite-run-nolora").unwrap();
    let cfg: Qwen3Config =
        serde_json::from_slice(&std::fs::read(pack.join("config.json")).unwrap()).unwrap();
    CandleChatLm::load_on(&pack, &cfg, &device::default_device()).unwrap();
}

#[test]
fn the_rewrite_load_reads_in_parallel_and_fuses_in_the_loader() {
    let Some(golden) = voice_golden_dir() else {
        return;
    };
    if model_pack(&golden, "rewrite-run-nolora").is_none() {
        return;
    }
    let run = hostile::run_test(
        "candle::tests::wiring::child_loads_the_real_pack",
        &[(CHILD, "1"), ("CHIME_CANDLE_LOAD_PROFILE", "1")],
        Limits {
            rss_mib: 6 * 1024,
            time: Duration::from_secs(120),
        },
    );
    assert!(run.passed(), "{run}");
    let rows = parse_tables(&run.stderr);
    let phases: Vec<&str> = rows.iter().map(|r| r.phase.as_str()).collect();
    assert!(
        rows.iter().any(|r| r.phase == "read"
            && r.threads
                .iter()
                .any(|t| t.starts_with("chime-candle-load-"))),
        "no `read` phase on the threads of the loader: {rows:?}"
    );
    assert!(
        !phases.contains(&"fuse"),
        "the layers concatenated projections that the loader should have fused: {phases:?}"
    );
    assert!(
        !phases.contains(&"bounds"),
        "the rewrite layer has no norm check to guard: the load asked for bounds nobody takes: \
         {phases:?}"
    );
}
