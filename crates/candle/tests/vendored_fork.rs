//! What the repository owes the code that it vendors: `vendor/candle` is a copy of three crates of
//! the candle fork (`tools/ci/vendor-fork.sh`, `vendor/candle/PROVENANCE.md`), and a binary of the
//! candle backend carries that code. The tests read files only: no GPU, no build, no model.
//!
//! * the licence files travel with the copy and the manifests say what the licence is;
//! * the repository's `NOTICE`, which the application bundle ships, names every file of the copy
//!   that names Apple Inc. (what the fork ported from MLX; whole names: `sdpa_ragged.metal` is not
//!   named by `qk_rope_sdpa_ragged.metal`), so that a new snapshot of the fork cannot add one
//!   without the notice, and `PROVENANCE.md` (generated) lists the same files;
//! * `NOTICE` carries the copyright line of each licence block it has for the code of the copy:
//!   item 5 candle (its licence files have no copyright line, and say so), item 6 MLX (`Copyright ©
//!   <years> Apple Inc.`, the years being those of the headers of the copy), item 7 what candle
//!   ports from others (the `YaRN` line is the one of the source file, the ggml line has no source
//!   line to follow: it is pinned as it stands);
//! * the copy names no path of a machine.

#![allow(missing_docs, clippy::expect_used, clippy::unwrap_used)]

use std::{
    collections::{BTreeMap, BTreeSet},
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

/// The numbered items of `NOTICE` (`5. huggingface/candle ...`): the number and the text up to the
/// next item or heading. The items of the first section (the open data) are in the map too.
fn notice_items(notice: &str) -> BTreeMap<u32, String> {
    let lines: Vec<&str> = notice.lines().collect();
    let mut items: BTreeMap<u32, String> = BTreeMap::new();
    let mut current = None;
    for (i, line) in lines.iter().enumerate() {
        let is_heading = lines
            .get(i + 1)
            .is_some_and(|next| next.len() >= 3 && next.chars().all(|c| c == '-'));
        if is_heading {
            current = None;
            continue;
        }
        if let Some((number, rest)) = line.split_once(". ")
            && let Ok(number) = number.parse::<u32>()
        {
            current = Some(number);
            items.insert(number, format!("{rest}\n"));
        } else if let Some(number) = current {
            let text = items.get_mut(&number).unwrap();
            text.push_str(line);
            text.push('\n');
        }
    }
    items
}

/// The item `number` of `NOTICE`, or a failure that says which one is missing.
fn notice_item(items: &BTreeMap<u32, String>, number: u32) -> &str {
    assert!(
        items.contains_key(&number),
        "NOTICE has no item {number}: the notices of vendor/candle are its items 5 (candle), 6 \
         (MLX) and 7"
    );
    &items[&number]
}

/// Whether `text` names the file `name` as a whole: `sdpa_ragged.metal` is not named by
/// `qk_rope_sdpa_ragged.metal` (a longer name that ends with it), nor `mod.rs` by `mod.rsx`.
fn names_file(text: &str, name: &str) -> bool {
    let part_of_a_name = |c: char| c.is_ascii_alphanumeric() || c == '_' || c == '-';
    text.match_indices(name).any(|(at, _)| {
        let before = text[..at].chars().next_back();
        let after = text[at + name.len()..].chars().next();
        !before.is_some_and(part_of_a_name) && !after.is_some_and(part_of_a_name)
    })
}

/// Whether the line is a copyright notice (`Copyright (c) 2023 Someone`, `Copyright © 2023-2026
/// Someone`, `Copyright 2023 Someone`), and not a sentence of the MIT text that has the word ("The
/// above copyright notice and this permission notice ...", "... COPYRIGHT HOLDERS BE LIABLE ...").
fn is_copyright_notice(line: &str) -> bool {
    line.trim_start()
        .strip_prefix("Copyright")
        .is_some_and(|rest| {
            let rest = rest.trim_start();
            rest.starts_with("(c)")
                || rest.starts_with('©')
                || rest.starts_with(|c: char| c.is_ascii_digit())
        })
}

/// The first and the last year of the copyright notices that name Apple Inc. in the copy
/// (`Copyright © 2023-2024 Apple Inc.`, `Copyright (c) 2023-2026 Apple Inc.`, `Copyright © 2024
/// Apple Inc.`), or `None` when it has none. `PROVENANCE.md` only names the company.
fn apple_copyright_years(texts: &[(String, String)]) -> Option<(u32, u32)> {
    let mut years: Option<(u32, u32)> = None;
    for (rel, text) in texts {
        if rel == "PROVENANCE.md" {
            continue;
        }
        for line in text.lines() {
            let Some((before, _)) = line.split_once("Apple Inc") else {
                continue;
            };
            let tokens: Vec<&str> = before.split_whitespace().collect();
            let [.., "Copyright", sign, spec] = tokens.as_slice() else {
                continue;
            };
            if !matches!(*sign, "©" | "(c)") {
                continue;
            }
            let (first, last) = spec.split_once('-').unwrap_or((*spec, *spec));
            if let (Ok(first), Ok(last)) = (first.parse::<u32>(), last.parse::<u32>()) {
                years = Some(years.map_or((first, last), |(a, b)| (a.min(first), b.max(last))));
            }
        }
    }
    years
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
    let items = notice_items(&notice);
    let mlx = notice_item(&items, 6);
    assert!(
        notice.matches("Permission is hereby granted").count() >= 2,
        "NOTICE carries the MIT permission text of candle and of MLX"
    );
    let apple = naming_apple(&vendored_texts());
    assert!(
        !apple.is_empty(),
        "the copy has no file that names Apple Inc.: the fork ports MLX kernels, so this test \
         would check nothing"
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
            names_file(mlx, &named),
            "vendor/candle/{rel} names Apple Inc. (code ported from MLX) and item 6 of NOTICE \
             does not name it ({named}): add it there"
        );
    }
}

#[test]
fn the_notice_has_the_copyright_line_of_mlx_with_the_years_of_the_headers() {
    let notice = fs::read_to_string(root().join("NOTICE")).unwrap();
    let items = notice_items(&notice);
    let (first, last) = apple_copyright_years(&vendored_texts()).expect(
        "the copy has no `Copyright (c) <years> Apple Inc.` header: the fork ports MLX kernels, \
         so this test would check nothing",
    );
    let years = if first == last {
        first.to_string()
    } else {
        format!("{first}-{last}")
    };
    let line = format!("Copyright © {years} Apple Inc.");
    assert!(
        notice_item(&items, 6).lines().any(|l| l.trim() == line),
        "item 6 of NOTICE (MLX) has no line `{line}`: the MIT licence wants the copyright notice \
         with the permission text, and the years are those of the headers of vendor/candle \
         ({first} to {last})"
    );
}

#[test]
fn the_notice_names_candle_and_says_what_its_licence_files_say_about_the_copyright() {
    let notice = fs::read_to_string(root().join("NOTICE")).unwrap();
    let items = notice_items(&notice);
    let candle = notice_item(&items, 5);
    assert!(
        candle.contains("huggingface/candle")
            && candle.contains("MIT License OR Apache License 2.0"),
        "item 5 of NOTICE names candle and its licence (MIT OR Apache-2.0, as its manifests \
         say):\n{candle}"
    );
    assert!(
        candle.contains("By Hugging Face and the candle contributors"),
        "item 5 of NOTICE says whose code it is:\n{candle}"
    );
    // the MIT text of the fork has no copyright line (the Apache text only has the template of its
    // appendix): NOTICE says so, and must carry the line the day a snapshot has one
    let mit = fs::read_to_string(vendored().join("LICENSE-MIT")).unwrap();
    let lines: Vec<&str> = mit
        .lines()
        .map(str::trim)
        .filter(|l| is_copyright_notice(l))
        .collect();
    if lines.is_empty() {
        assert!(
            candle.contains("carry no copyright line"),
            "item 5 of NOTICE says what the licence files of candle say about the \
             copyright:\n{candle}"
        );
    } else {
        for line in lines {
            assert!(
                candle.lines().any(|l| l.trim() == line),
                "vendor/candle/LICENSE-MIT has the line `{line}` and item 5 of NOTICE does not"
            );
        }
    }
}

#[test]
fn the_notice_has_the_copyright_lines_of_the_code_that_candle_ports_from_others() {
    let notice = fs::read_to_string(root().join("NOTICE")).unwrap();
    let items = notice_items(&notice);
    let ported = notice_item(&items, 7);
    // ggml and llama.cpp: the sources of the copy only name the projects (URLs), so there is no
    // line to follow here: this pins the line of NOTICE as it stands. (The LICENSE of llama.cpp and
    // of ggml reads `Copyright (c) 2023-2026 The ggml authors` on 2026-12-09, a fuller form than
    // NOTICE's.)
    assert!(
        ported.contains("ggml-org/llama.cpp") && ported.contains("Copyright (c) the ggml authors"),
        "item 7 of NOTICE has no `Copyright (c) the ggml authors` for llama.cpp:\n{ported}"
    );
    // YaRN: the notice stands in a source file of the copy, and NOTICE has its words
    let texts = vendored_texts();
    let yarn = texts
        .iter()
        .filter(|(rel, _)| rel != "PROVENANCE.md")
        .flat_map(|(_, text)| text.lines())
        .find(|line| line.contains("Jeffrey Quesnelle"))
        .and_then(|line| line.split_once("Copyright"))
        .map(|(_, rest)| format!("Copyright{}", rest.trim_end().trim_end_matches('.')));
    let yarn = yarn.expect(
        "the copy has no YaRN notice (`Copyright (c) <year> Jeffrey Quesnelle and Bowen Peng`) \
         any more: take its bullet out of item 7 of NOTICE and this test",
    );
    assert!(
        ported.contains(&yarn),
        "item 7 of NOTICE has no `{yarn}` (the notice of the YaRN code in the Metal sources of \
         vendor/candle):\n{ported}"
    );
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
