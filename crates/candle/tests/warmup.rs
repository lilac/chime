//! The warm-up manifests (`warmup/*.txt`) list pipelines that exist in the kernels the kit is built
//! with: a stale manifest makes the warm-up skip kernels silently, this makes it loud.

use chime_candle::device::{
    PrewarmSummary, default_device, is_gpu,
    manifests::{self, pipelines, select},
    prewarm,
};

/// Every manifest, warmed up on this machine: the parts for its kind of GPU exist (nothing failed,
/// nothing was left out by the kernels), and the number of pipelines is what those parts list.
/// (`warmup_parts.rs` runs the other kind of GPU as well.)
#[test]
fn the_manifests_list_pipelines_that_exist() {
    let device = default_device();
    if !is_gpu(&device) {
        eprintln!("SKIP: no GPU");
        return;
    }
    for (name, manifest) in manifests::ALL {
        let summary = prewarm(&device, manifest).wait();
        assert!(summary.requested > 20, "{name}: {summary:?}");
        assert_eq!(
            summary.requested,
            pipelines(&select(manifest, summary.nax)),
            "{name}: lines that cannot be read"
        );
        assert_eq!(
            summary.failed, 0,
            "{name}: pipelines that do not exist: re-record the manifest"
        );
        assert_eq!(
            summary.skipped, 0,
            "{name}: pipelines of the accelerator kernels on a GPU that has none"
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

/// The engines start the warm-up when they load and drop its handle: whatever a manifest holds, it
/// must neither panic nor fail nor block anything. A kernel that no longer exists is counted, the
/// lines that cannot be read are counted in `failed` and not in `requested`, an empty manifest has
/// nothing to do, and with no GPU there is nothing to create.
#[test]
fn a_manifest_that_is_stale_unreadable_or_empty_does_no_harm() {
    let device = default_device();
    let stale = prewarm(
        &device,
        "# candle-metal pipelines v1\nUnary\tno_such_kernel_f16\t\t\n",
    )
    .wait();
    let unreadable = prewarm(&device, "not a manifest\n\u{1}\t\t\tUnary\nUnary\n").wait();
    let empty = prewarm(&device, "").wait();
    if is_gpu(&device) {
        assert_eq!(
            (stale.requested, stale.created, stale.failed),
            (1, 0, 1),
            "{stale:?}"
        );
        // a line that cannot be read is no pipeline of the manifest (not requested) and counts as
        // failed (the three lines above), never created and never an error
        // (`MetalDevice::prewarm_kernels` of the fork)
        assert_eq!(
            (unreadable.requested, unreadable.created, unreadable.failed),
            (0, 0, 3),
            "{unreadable:?}"
        );
        assert_eq!(empty.requested, 0, "{empty:?}");
    } else {
        for summary in [stale, unreadable, empty] {
            assert_eq!(summary, PrewarmSummary::default());
        }
    }
    // a handle that is dropped at once (what the engines do) leaves the thread to run to its end
    drop(prewarm(&device, manifests::EDIT_TAGGER));
}
