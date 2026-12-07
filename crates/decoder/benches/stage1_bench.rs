//! Lightweight zero-dependency micro-benchmark for Stage-1 incremental lattice decoding
//! (`clade:RFC-64` M5.6).
//!
//! Run with: `cargo bench -p chime-decoder`

use std::{path::Path, time::Instant};

use chime_decoder::{DecodeContext, IncrementalDecodeCache, LatticeDecoder};
use chime_lexicon::{Lexicon, UserStore};

fn main() {
    let mut lexicon = Lexicon::with_builtin_seed();
    let core_path = Path::new("dist/core.imedict");
    if core_path.is_file() {
        let _ = lexicon.mount_compiled_mmap(core_path);
    }
    let user_store = UserStore::new();
    let decoder = LatticeDecoder::new();
    let ctx = DecodeContext::default();

    let inputs = [
        "nihao",
        "woshi",
        "jintiantianqizhenbucuo",
        "womenshishizhegefanganchime",
        "qingbangworeviewzhegepr",
        "zhegeshuruafayueyongyueshunshou",
    ];

    // Warmup
    for &inp in &inputs {
        let mut cache = IncrementalDecodeCache::default();
        for end in 1..=inp.len() {
            let _ =
                decoder.decode_incremental(&inp[..end], &lexicon, &user_store, &ctx, &mut cache);
        }
    }

    let mut latencies_us = Vec::with_capacity(2000);
    let rounds = 25usize;
    let total_start = Instant::now();
    for _ in 0..rounds {
        for &inp in &inputs {
            let mut cache = IncrementalDecodeCache::default();
            for end in 1..=inp.len() {
                let t0 = Instant::now();
                let cands = decoder.decode_incremental(
                    &inp[..end],
                    &lexicon,
                    &user_store,
                    &ctx,
                    &mut cache,
                );
                std::hint::black_box(&cands);
                latencies_us.push(t0.elapsed().as_nanos() as f64 / 1000.0);
            }
        }
    }
    let wall_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    latencies_us.sort_by(f64::total_cmp);
    let n = latencies_us.len();
    let p50 = latencies_us[n / 2];
    let p95 = latencies_us[(n * 95) / 100];
    let p99 = latencies_us[(n * 99) / 100];
    println!(
        "stage1_bench: {n} keystrokes in {wall_ms:.2} ms | p50={p50:.1} us, p95={p95:.1} us, \
         p99={p99:.1} us"
    );
}
