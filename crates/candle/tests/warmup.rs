//! The warm-up manifests (`warmup/*.txt`) list pipelines that exist in the kernels the kit is built
//! with: a stale manifest makes the warm-up skip kernels silently, this makes it loud.

use chime_candle::device::{default_device, is_gpu, manifests, prewarm};

fn lines(manifest: &str) -> usize {
    manifest
        .lines()
        .filter(|l| !l.trim().is_empty() && !l.starts_with('#'))
        .count()
}

#[test]
fn the_manifests_list_pipelines_that_exist() {
    let device = default_device();
    if !is_gpu(&device) {
        eprintln!("SKIP: no GPU");
        return;
    }
    for (name, manifest) in [
        ("pinyin_lm", manifests::PINYIN_LM),
        ("edit_tagger", manifests::EDIT_TAGGER),
        ("audio_tower", manifests::AUDIO_TOWER),
        ("rewrite_lm", manifests::REWRITE_LM),
    ] {
        let summary = prewarm(&device, manifest).wait();
        assert!(summary.requested > 20, "{name}: {summary:?}");
        assert_eq!(
            summary.requested,
            lines(manifest),
            "{name}: lines that cannot be read"
        );
        assert_eq!(
            summary.failed, 0,
            "{name}: pipelines that do not exist: re-record the manifest"
        );
    }
}

#[test]
fn a_second_warm_up_creates_nothing() {
    let device = default_device();
    if !is_gpu(&device) {
        return;
    }
    let first = prewarm(&device, manifests::AUDIO_TOWER).wait();
    let second = prewarm(&device, manifests::AUDIO_TOWER).wait();
    assert_eq!(first.requested, second.requested);
    assert_eq!(second.created, 0, "{first:?} {second:?}");
}
