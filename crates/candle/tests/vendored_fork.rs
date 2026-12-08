//! What the repository owes the code that it vendors: `vendor/candle` is a copy of three crates of
//! the candle fork (`tools/ci/vendor-fork.sh`, `vendor/candle/PROVENANCE.md`), and a binary of the
//! candle backend carries that code. The tests read files only: no GPU, no build, no model.
//!
//! * the licence files travel with the copy and the manifests say what the licence is;
//! * the repository's `NOTICE`, which the application bundle ships, names every file of the copy
//!   that names Apple Inc. (what the fork ported from MLX), so that a new snapshot of the fork
//!   cannot add one without the notice, and `PROVENANCE.md` (generated) lists the same files;
//! * the copy names no path of a machine.

#![allow(missing_docs, clippy::unwrap_used)]

use std::{
    collections::BTreeSet,
    fs,
    path::{Path, PathBuf},
};

/// The workspace root (this crate's manifest is `crates/candle/Cargo.toml`).
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn vendored() -> PathBuf {
    root().join("vendor").join("candle")
}

/// Every file below `dir`, as the path relative to `base` with `/` separators, and its text (files
/// that are not UTF-8 are not text of a licence or a path: they are skipped).
fn text_files(dir: &Path, base: &Path, out: &mut Vec<(String, String)>) {
    let mut entries: Vec<_> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().path())
        .collect();
    entries.sort();
    for path in entries {
        if path.is_dir() {
            text_files(&path, base, out);
        } else if let Ok(text) = fs::read_to_string(&path) {
            let rel = path.strip_prefix(base).unwrap();
            let rel = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel, text));
        }
    }
}

fn vendored_texts() -> Vec<(String, String)> {
    let base = vendored();
    assert!(
        base.join("PROVENANCE.md").is_file(),
        "{} is not a vendored copy of the fork: tools/ci/vendor-fork.sh makes it",
        base.display()
    );
    let mut out = Vec::new();
    text_files(&base, &base, &mut out);
    out
}

/// The files of the copy that name Apple Inc., except the PROVENANCE.md that lists them.
fn naming_apple(texts: &[(String, String)]) -> BTreeSet<String> {
    texts
        .iter()
        .filter(|(rel, text)| rel != "PROVENANCE.md" && text.contains("Apple Inc"))
        .map(|(rel, _)| rel.clone())
        .collect()
}

#[test]
fn the_licence_files_travel_with_the_copy_and_the_manifests_say_what_the_licence_is() {
    let base = vendored();
    let mit = fs::read_to_string(base.join("LICENSE-MIT")).unwrap();
    assert!(mit.contains("Permission is hereby granted, free of charge"));
    let apache = fs::read_to_string(base.join("LICENSE-APACHE")).unwrap();
    assert!(apache.contains("Apache License") && apache.contains("Version 2.0, January 2004"));
    // the licence that every manifest of the three crates declares (two inherit it from the
    // workspace manifest of the copy, which has it from the fork)
    let workspace = fs::read_to_string(base.join("Cargo.toml")).unwrap();
    assert!(
        workspace.contains("license = \"MIT OR Apache-2.0\""),
        "{workspace}"
    );
    for crate_name in ["candle-core", "candle-nn", "candle-metal-kernels"] {
        let manifest = fs::read_to_string(base.join(crate_name).join("Cargo.toml")).unwrap();
        assert!(
            manifest.contains("license = \"MIT OR Apache-2.0\"")
                || manifest.contains("license.workspace = true"),
            "{crate_name} does not declare the licence of candle:\n{manifest}"
        );
    }
}

#[test]
fn the_notice_names_every_vendored_file_that_names_apple() {
    let notice = fs::read_to_string(root().join("NOTICE")).unwrap();
    assert!(
        notice.matches("Permission is hereby granted").count() >= 2,
        "NOTICE carries the MIT permission text of candle and of MLX"
    );
    assert!(
        notice.contains("Apple Inc."),
        "NOTICE has the copyright line of MLX"
    );
    let apple = naming_apple(&vendored_texts());
    assert!(
        apple.len() >= 15,
        "the copy has fewer files that name Apple Inc. than the snapshot this test was written \
         for (15): {apple:?}"
    );
    for rel in &apple {
        // a Metal source by its name (they are all in one directory), anything else by its path
        // (`mod.rs` says nothing)
        let named = if Path::new(rel).extension().is_some_and(|e| e == "metal") {
            Path::new(rel)
                .file_name()
                .unwrap()
                .to_string_lossy()
                .into_owned()
        } else {
            rel.clone()
        };
        assert!(
            notice.contains(&named),
            "vendor/candle/{rel} names Apple Inc. (code ported from MLX) and NOTICE does not name \
             it ({named}): add it to item 6 of NOTICE"
        );
    }
}

#[test]
fn provenance_lists_the_files_that_name_apple() {
    let texts = vendored_texts();
    let provenance = &texts
        .iter()
        .find(|(rel, _)| rel == "PROVENANCE.md")
        .unwrap()
        .1;
    let listed: BTreeSet<String> = provenance
        .lines()
        .skip_while(|line| !line.contains("name Apple Inc."))
        .filter_map(|line| line.strip_prefix("* `")?.strip_suffix('`'))
        .map(str::to_owned)
        .collect();
    assert_eq!(
        listed,
        naming_apple(&texts),
        "PROVENANCE.md (generated by tools/ci/vendor-fork.sh) does not list the files of the copy \
         that name Apple Inc.: the copy was edited by hand, or the script was not run"
    );
}

#[test]
fn the_copy_names_no_path_of_a_machine() {
    for (rel, text) in vendored_texts() {
        for needle in ["/Users/", "/home/", "/private/var/", "chime-port"] {
            assert!(
                !text.contains(needle),
                "vendor/candle/{rel} contains {needle:?}: a path of a machine does not belong in \
                 a tracked file"
            );
        }
    }
}
