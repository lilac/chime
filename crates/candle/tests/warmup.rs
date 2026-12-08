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

/// The pipelines of each part of a manifest: `(common, [nax], [legacy])`.
fn parts(manifest: &str) -> (usize, usize, usize) {
    let (mut counts, mut part) = ([0_usize; 3], 0);
    for line in manifest.lines() {
        match line.trim() {
            manifests::COMMON_MARKER => part = 0,
            manifests::NAX_MARKER => part = 1,
            manifests::LEGACY_MARKER => part = 2,
            _ => {}
        }
        counts[part] += usize::from(!line.trim().is_empty() && !line.starts_with('#'));
    }
    (counts[0], counts[1], counts[2])
}

/// What `warmup/README.md` says about the number of pipelines of a manifest is what the files hold:
/// the table of the five manifests (common, `[nax]`, `[legacy]`) and the sentences that quote one
/// of the counts again. (A README that said 42 legacy pipelines of the ASR decoder where the file
/// has 41, and 4 legacy pipelines of the tagger where it has 5, is what this test is for: the files
/// are the truth, change the README.)
#[test]
#[allow(clippy::unwrap_used, clippy::expect_used, clippy::panic)]
fn the_readme_quotes_the_counts_of_the_manifests() {
    let readme = include_str!("../warmup/README.md");
    let counts: Vec<(&str, (usize, usize, usize))> = manifests::ALL
        .iter()
        .map(|(name, text)| (*name, parts(text)))
        .collect();
    let of = |name: &str| {
        counts
            .iter()
            .find(|(n, _)| *n == name)
            .map_or_else(|| panic!("no manifest {name}"), |(_, c)| *c)
    };
    // the table: one row per manifest, the last three cells are its three parts
    for (name, (common, nax, legacy)) in &counts {
        let key = format!("| `{name}.txt` |");
        let row = readme
            .lines()
            .find(|l| l.starts_with(&key))
            .unwrap_or_else(|| panic!("the table of warmup/README.md has no row `{name}.txt`"));
        let cells: Vec<&str> = row
            .trim()
            .trim_matches('|')
            .split('|')
            .map(str::trim)
            .collect();
        let quoted = &cells[cells.len() - 3..];
        let held = [common.to_string(), nax.to_string(), legacy.to_string()];
        assert!(
            quoted == held,
            "warmup/README.md quotes {quoted:?} (common, [nax], [legacy]) for {name}.txt, the \
             file has {held:?}"
        );
    }
    // the sentences that repeat a count (line breaks of the file do not matter)
    let flat = readme.split_whitespace().collect::<Vec<_>>().join(" ");
    let (_, _, asr_legacy) = of("asr_decoder");
    let (tagger_common, tagger_nax, tagger_legacy) = of("edit_tagger");
    let (rewrite_common, rewrite_nax, rewrite_legacy) = of("rewrite_lm");
    let (asr_common, asr_nax, _) = of("asr_decoder");
    let (_, audio_nax, _) = of("audio_tower");
    let (_, pinyin_nax, _) = of("pinyin_lm");
    for want in [
        format!("does not create the {asr_legacy} legacy pipelines of the ASR decoder"),
        format!(
            "parts of the rewrite model have {rewrite_nax} and {rewrite_legacy} pipelines, those \
             of the tagger {tagger_nax} and {tagger_legacy}"
        ),
        format!("`[nax]` part of `audio_tower.txt` went from 14 to {audio_nax} pipelines"),
        format!("`pinyin_lm.txt` from 18 to {pinyin_nax}"),
        format!("`rewrite_lm.txt` {rewrite_common} + {rewrite_nax} + {rewrite_legacy} ("),
        format!("`edit_tagger.txt` {tagger_common} + {tagger_nax} + {tagger_legacy} ("),
        format!("`asr_decoder.txt` {asr_common} + {asr_nax} + {asr_legacy} ("),
    ] {
        assert!(
            flat.contains(&want),
            "warmup/README.md does not say `{want}`: a count that it quotes is not the one of the \
             file"
        );
    }
}
