//! The safetensors loader against corrupt, hostile and odd files.
//!
//! The reference is the `safetensors` crate (`SafeTensors::deserialize`), and the contract of the
//! loader is, for every input:
//!
//! 1. it never panics (nor aborts), whatever the bytes;
//! 2. when the crate rejects the file the loader returns an `Err` (never a tensor);
//! 3. when the loader accepts a file the crate accepts it too, and every tensor is byte for byte
//!    what the crate reads (shape, dtype, data);
//! 4. when the crate accepts a file and the loader does not, the loader says why, and the reason is
//!    one of the documented, deliberate strictnesses (a duplicate tensor name, a header that does
//!    not start with `{`, a field other than `dtype`, `shape` and `data_offsets` in a tensor entry,
//!    a dtype candle cannot hold, more than 32 dimensions, a zero-size tensor whose strides would
//!    overflow).
//!
//! The first part is a corpus of crafted headers with an explicit expectation each; the second is
//! a deterministic fuzz: thousands of mutations (bit flips, deletions and insertions, length
//! prefixes, offsets, huge numbers, dtype names, duplicated entries, truncation, trailing bytes) of
//! valid files, plus randomly generated valid files that must load identically. Each case runs on
//! the CPU; the GPU gets the accepted files and a share of the others.

#![allow(
    clippy::unwrap_used,
    clippy::expect_used,
    clippy::panic,
    clippy::print_stdout,
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::too_many_lines,
    clippy::type_complexity
)]

mod common;

use std::{
    collections::BTreeMap,
    panic::{AssertUnwindSafe, catch_unwind},
    path::{Path, PathBuf},
    sync::atomic::{AtomicUsize, Ordering},
};

use chime_candle::{
    device::{Device, Tensor, name},
    loader::{MAX_HEADER_BYTES, load_raw_tensors, load_sharded, read_header},
};
use common::{Seen, devices, reference, seen_from_loaded};
use safetensors::{Dtype, tensor::TensorView};

// ---------------------------------------------------------------------------------------------
// helpers

/// A scratch directory removed when dropped.
struct Scratch(PathBuf);

impl Scratch {
    fn new(label: &str) -> Self {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "chime-candle-corrupt-{}-{}-{label}",
            std::process::id(),
            NEXT.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn path(&self, file: &str) -> PathBuf {
        self.0.join(file)
    }
}

impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// `SplitMix64`: a tiny deterministic generator, so that every run mutates the same bytes.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n.max(1) as u64) as usize
    }

    fn pick<'a, T>(&mut self, items: &'a [T]) -> &'a T {
        &items[self.below(items.len())]
    }
}

/// What the loader said about one file.
struct Verdict {
    /// `read_header`: `Err(message)` or the number of tensors.
    header: Result<usize, String>,
    /// `load_raw_tensors` on the device.
    load: Result<Vec<Seen>, String>,
}

/// Runs `f`; a panic of the loader is a test failure naming the file.
fn no_panic<T>(what: &str, device: &Device, label: &str, f: impl FnOnce() -> T) -> T {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(v) => v,
        Err(payload) => {
            let text = payload
                .downcast_ref::<String>()
                .cloned()
                .or_else(|| payload.downcast_ref::<&str>().map(|s| (*s).to_string()))
                .unwrap_or_default();
            panic!(
                "the loader panicked in {what} on {} for {label}: {text}",
                name(device)
            );
        }
    }
}

/// Runs the loader on `bytes` (written to `path`) on `device`; a panic is a test failure.
fn run_loader(path: &Path, bytes: &[u8], device: &Device, label: &str) -> Verdict {
    std::fs::write(path, bytes).unwrap();
    let header = no_panic("read_header", device, label, || read_header(path))
        .map(|v| v.len())
        .map_err(|e| e.to_string());
    let load = no_panic("load_raw_tensors", device, label, || {
        load_raw_tensors(path, device)
    })
    .map(|raw| seen_from_loaded(&raw))
    .map_err(|e| e.to_string());
    Verdict { header, load }
}

/// The reasons of the documented strictnesses (see the module docs).
const STRICTER: [&str; 6] = [
    "duplicate tensor name",
    "unknown field",
    "does not start with `{`",
    "unsupported safetensors dtype",
    "dimensions, at most",
    "overflows",
];

/// Checks the four rules for `bytes` on every device; returns whether the loader accepted the file
/// (identically to the crate) and whether it rejected it for one of the deliberate strictnesses.
fn check(bytes: &[u8], path: &Path, devices: &[&Device], label: &str) -> (bool, bool) {
    let want = catch_unwind(AssertUnwindSafe(|| reference(bytes)))
        .unwrap_or_else(|_| Err("the reference panicked".to_string()));
    let mut accepted = false;
    let mut stricter = false;
    for device in devices {
        let got = run_loader(path, bytes, device, label);
        // `read_header` and `load_raw_tensors` agree on whether the file is acceptable
        assert_eq!(
            got.header.is_ok(),
            got.load.is_ok(),
            "{label}: read_header says {:?}, load_raw_tensors says {:?}",
            got.header.as_ref().map(|_| ()),
            got.load.as_ref().map(|_| ())
        );
        match (&want, &got.load) {
            (Err(_), Ok(_)) => panic!("{label}: the loader accepted a file the crate rejects"),
            (Ok(want), Ok(have)) => {
                assert_eq!(want, have, "{label}: tensors differ on {}", name(device));
                assert_eq!(got.header, Ok(want.len()), "{label}: header size");
                accepted = true;
            }
            (Ok(_), Err(why)) => {
                assert!(
                    STRICTER.iter().any(|r| why.contains(r)),
                    "{label}: the loader rejects a valid file for no documented reason: {why}"
                );
                stricter = true;
            }
            (Err(_), Err(_)) => {}
        }
    }
    (accepted, stricter)
}

/// A file with this exact header text and data (no padding added).
fn file(header: &str, data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header.as_bytes());
    bytes.extend_from_slice(data);
    bytes
}

/// As [`file`], with the header padded with spaces to a multiple of 8 bytes like the writers do.
fn padded(header: &str, data: &[u8]) -> Vec<u8> {
    let mut h = header.to_string();
    while !h.len().is_multiple_of(8) {
        h.push(' ');
    }
    file(&h, data)
}

/// A valid file written by the `safetensors` crate.
fn written(specs: &[(&str, Dtype, Vec<usize>)], meta: bool, rng: &mut Rng) -> Vec<u8> {
    let data: Vec<Vec<u8>> = specs
        .iter()
        .map(|(_, d, s)| {
            let n: usize = s.iter().product();
            (0..n * d.bitsize() / 8)
                .map(|_| (rng.next() % 256) as u8)
                .collect()
        })
        .collect();
    let views: Vec<(String, TensorView<'_>)> = specs
        .iter()
        .zip(&data)
        .map(|((n, d, s), b)| ((*n).to_string(), TensorView::new(*d, s.clone(), b).unwrap()))
        .collect();
    let info = meta.then(|| {
        [("format".to_string(), "pt".to_string())]
            .into_iter()
            .collect()
    });
    safetensors::serialize(views, info).unwrap()
}

// ---------------------------------------------------------------------------------------------
// the corpus

enum Expect {
    /// The crate and the loader accept it, with identical tensors.
    Valid,
    /// The crate rejects it, and so does the loader.
    Rejected,
    /// The crate accepts it and the loader rejects it for a documented reason (substring).
    Stricter(&'static str),
}

fn corpus() -> Vec<(String, Vec<u8>, Expect)> {
    use Expect::{Rejected, Stricter, Valid};
    let u8t = |name: &str, shape: &str, begin: u64, end: u64| {
        format!(r#""{name}":{{"dtype":"U8","shape":{shape},"data_offsets":[{begin},{end}]}}"#)
    };
    let one = format!("{{{}}}", u8t("a", "[4]", 0, 4));
    let two = format!("{{{},{}}}", u8t("a", "[4]", 0, 4), u8t("b", "[2]", 4, 6));
    let d4 = [1u8, 2, 3, 4];
    let d6 = [1u8, 2, 3, 4, 5, 6];
    let mut c: Vec<(String, Vec<u8>, Expect)> = Vec::new();
    let mut add = |label: &str, bytes: Vec<u8>, expect: Expect| {
        c.push((label.to_string(), bytes, expect));
    };

    // ----- valid files
    add("empty header object", file("{}", &[]), Valid);
    add("empty header object, padded", padded("{}", &[]), Valid);
    add("one tensor", file(&one, &d4), Valid);
    add("one tensor, padded", padded(&one, &d4), Valid);
    add("two tensors", padded(&two, &d6), Valid);
    add(
        "two tensors, keys in reverse offset order",
        padded(
            &format!("{{{},{}}}", u8t("b", "[2]", 4, 6), u8t("a", "[4]", 0, 4)),
            &d6,
        ),
        Valid,
    );
    add(
        "pretty printed header",
        file(
            "{\n  \"a\": {\n    \"dtype\": \"U8\",\n    \"shape\": [ 4 ],\n    \"data_offsets\": \
             [ 0 , 4 ]\n  }\n}\n   ",
            &d4,
        ),
        Valid,
    );
    add(
        "metadata",
        padded(
            &format!(
                r#"{{"__metadata__":{{"format":"mlx","k":"v"}},{}}}"#,
                &one[1..one.len() - 1]
            ),
            &d4,
        ),
        Valid,
    );
    add(
        "null metadata",
        padded(
            &format!(r#"{{"__metadata__":null,{}}}"#, &one[1..one.len() - 1]),
            &d4,
        ),
        Valid,
    );
    add(
        "empty metadata",
        padded(
            &format!(r#"{{"__metadata__":{{}},{}}}"#, &one[1..one.len() - 1]),
            &d4,
        ),
        Valid,
    );
    add(
        "escaped and unicode names",
        padded(
            &format!(
                "{{{},{},{},{}}}",
                u8t("w\\u00e9ight", "[1]", 0, 1),
                u8t("a\\\"b", "[1]", 1, 2),
                u8t("c\\\\d\\n", "[1]", 2, 3),
                u8t("\u{4e2d}\u{6587}", "[1]", 3, 4)
            ),
            &d4,
        ),
        Valid,
    );
    add(
        "an empty name",
        padded(&format!("{{{}}}", u8t("", "[4]", 0, 4)), &d4),
        Valid,
    );
    add(
        "scalars",
        padded(
            r#"{"s":{"dtype":"F32","shape":[],"data_offsets":[0,4]},"t":{"dtype":"U8","shape":[],"data_offsets":[4,5]}}"#,
            &[0, 0, 0xc0, 0x3f, 7],
        ),
        Valid,
    );
    add(
        "zero-size tensors at the start, the middle and the end",
        padded(
            &format!(
                "{{{},{},{},{},{}}}",
                u8t("z0", "[0]", 0, 0),
                u8t("a", "[2]", 0, 2),
                u8t("z1", "[3,0]", 2, 2),
                u8t("b", "[2]", 2, 4),
                u8t("z2", "[0,5,0]", 4, 4)
            ),
            &d4,
        ),
        Valid,
    );
    add(
        "only zero-size tensors",
        padded(
            &format!(
                "{{{},{}}}",
                u8t("z0", "[0]", 0, 0),
                u8t("z1", "[7,0]", 0, 0)
            ),
            &[],
        ),
        Valid,
    );
    add(
        "all supported dtypes",
        padded(
            concat!(
                r#"{"a":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"#,
                r#""b":{"dtype":"BF16","shape":[1],"data_offsets":[2,4]},"#,
                r#""c":{"dtype":"F32","shape":[1],"data_offsets":[4,8]},"#,
                r#""d":{"dtype":"F64","shape":[1],"data_offsets":[8,16]},"#,
                r#""e":{"dtype":"I16","shape":[1],"data_offsets":[16,18]},"#,
                r#""f":{"dtype":"I32","shape":[1],"data_offsets":[18,22]},"#,
                r#""g":{"dtype":"I64","shape":[1],"data_offsets":[22,30]},"#,
                r#""h":{"dtype":"U32","shape":[1],"data_offsets":[30,34]},"#,
                r#""i":{"dtype":"U8","shape":[1],"data_offsets":[34,35]}}"#
            ),
            &(0u8..35).collect::<Vec<_>>(),
        ),
        Valid,
    );
    add(
        "a long run of trailing header spaces",
        file(&format!("{one}{}", " ".repeat(5000)), &d4),
        Valid,
    );
    add(
        "32 dimensions",
        padded(
            &format!(
                r#"{{"a":{{"dtype":"U8","shape":[{}4],"data_offsets":[0,4]}}}}"#,
                "1,".repeat(31)
            ),
            &d4,
        ),
        Valid,
    );

    // ----- the length prefix and the file size
    for len in 0..8usize {
        add(
            &format!("a file of only {len} bytes"),
            vec![0x7b; len],
            Rejected,
        );
    }
    let ok = padded(&one, &d4);
    let prefix = |p: u64, rest: &[u8]| {
        let mut b = p.to_le_bytes().to_vec();
        b.extend_from_slice(rest);
        b
    };
    let body = ok[8..].to_vec();
    for p in [
        (body.len() as u64) + 1,
        u64::MAX,
        1 << 63,
        (1 << 63) - 1,
        1 << 32,
        MAX_HEADER_BYTES,
        MAX_HEADER_BYTES + 1,
        u64::MAX - 7,
        u64::MAX - 8,
    ] {
        add(
            &format!("a header length of {p} for a file of {} bytes", ok.len()),
            prefix(p, &body),
            Rejected,
        );
    }
    add("a header length of 0", prefix(0, &body), Rejected);
    add(
        "a header length that cuts the JSON",
        prefix(7, &body),
        Rejected,
    );
    add(
        "a header length that swallows the data",
        prefix(body.len() as u64, &body),
        Rejected,
    );

    // ----- the header text
    let h = |text: &str| file(text, &d4);
    add("a header of spaces", h("        "), Rejected);
    add("a header that is not JSON", h("hello world"), Rejected);
    add("a JSON array", h("[]"), Rejected);
    add("a JSON string", h(r#""abc""#), Rejected);
    add("a JSON number", h("42"), Rejected);
    add("JSON null", h("null"), Rejected);
    add("an unterminated object", h(&one[..one.len() - 1]), Rejected);
    add(
        "a trailing comma",
        h(&format!("{}{}", &one[..one.len() - 1], ",}")),
        Rejected,
    );
    add("single quotes", h(&one.replace('"', "'")), Rejected);
    add(
        "trailing garbage after the object",
        h(&format!("{one} x")),
        Rejected,
    );
    add("a second object", h(&format!("{one}{one}")), Rejected);
    add(
        "NUL padding after the object",
        h(&format!("{one}\0\0\0")),
        Rejected,
    );
    add(
        "NaN where a number is expected",
        h(r#"{"a":{"dtype":"U8","shape":[NaN],"data_offsets":[0,4]}}"#),
        Rejected,
    );
    add("a comment", h(&format!("{{/* x */{}", &one[1..])), Rejected);
    let mut bom = vec![0xef, 0xbb, 0xbf];
    bom.extend_from_slice(one.as_bytes());
    add("a byte order mark", file_bytes(&bom, &d4), Rejected);
    let mut bad_utf8 = one.as_bytes().to_vec();
    bad_utf8[3] = 0xff;
    add(
        "invalid UTF-8 inside a name",
        file_bytes(&bad_utf8, &d4),
        Rejected,
    );
    let mut bad_utf8 = one.as_bytes().to_vec();
    bad_utf8.insert(1, 0xc3);
    add(
        "a truncated UTF-8 sequence",
        file_bytes(&bad_utf8, &d4),
        Rejected,
    );
    add(
        "a lone surrogate escape in a name",
        h(&format!("{{{}}}", u8t("\\ud800", "[4]", 0, 4))),
        Rejected,
    );

    // ----- tensor entries
    for (label, text) in [
        ("an entry that is a number", r#"{"a":5}"#),
        ("an entry that is null", r#"{"a":null}"#),
        ("an entry that is a string", r#"{"a":"U8"}"#),
        ("an entry that is an empty object", r#"{"a":{}}"#),
        (
            "a missing dtype",
            r#"{"a":{"shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "a missing shape",
            r#"{"a":{"dtype":"U8","data_offsets":[0,4]}}"#,
        ),
        ("missing offsets", r#"{"a":{"dtype":"U8","shape":[4]}}"#),
        (
            "an unknown dtype",
            r#"{"a":{"dtype":"F17","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "a lower-case dtype",
            r#"{"a":{"dtype":"u8","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "an empty dtype",
            r#"{"a":{"dtype":"","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "a numeric dtype",
            r#"{"a":{"dtype":8,"shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "a negative dimension",
            r#"{"a":{"dtype":"U8","shape":[-4],"data_offsets":[0,4]}}"#,
        ),
        (
            "a fractional dimension",
            r#"{"a":{"dtype":"U8","shape":[4.0],"data_offsets":[0,4]}}"#,
        ),
        (
            "a string dimension",
            r#"{"a":{"dtype":"U8","shape":["4"],"data_offsets":[0,4]}}"#,
        ),
        (
            "a null shape",
            r#"{"a":{"dtype":"U8","shape":null,"data_offsets":[0,4]}}"#,
        ),
        (
            "a numeric shape",
            r#"{"a":{"dtype":"U8","shape":4,"data_offsets":[0,4]}}"#,
        ),
        (
            "a nested shape",
            r#"{"a":{"dtype":"U8","shape":[[4]],"data_offsets":[0,4]}}"#,
        ),
        (
            "a dimension beyond u64",
            r#"{"a":{"dtype":"U8","shape":[18446744073709551616],"data_offsets":[0,4]}}"#,
        ),
        (
            "one offset",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0]}}"#,
        ),
        (
            "three offsets",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,2,4]}}"#,
        ),
        (
            "string offsets",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":["0","4"]}}"#,
        ),
        (
            "negative offsets",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[-4,0]}}"#,
        ),
        (
            "fractional offsets",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4.5]}}"#,
        ),
        (
            "an offset beyond u64",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,18446744073709551616]}}"#,
        ),
        (
            "reversed offsets",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[4,0]}}"#,
        ),
        (
            "offsets of the wrong size (short)",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,3]}}"#,
        ),
        (
            "offsets of the wrong size (long)",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,5]}}"#,
        ),
        (
            "offsets of an empty range for a full tensor",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,0]}}"#,
        ),
        (
            "a range for an empty tensor",
            r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[0,4]}}"#,
        ),
        (
            "offsets that miss the element size",
            r#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,2]}}"#,
        ),
        (
            "offsets past the end of the data",
            r#"{"a":{"dtype":"U8","shape":[8],"data_offsets":[0,8]}}"#,
        ),
        (
            "a first offset that is not 0",
            r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[1,4]}}"#,
        ),
        (
            "a duplicate field in an entry",
            r#"{"a":{"dtype":"U8","dtype":"U8","shape":[4],"data_offsets":[0,4]}}"#,
        ),
        (
            "an overflowing element count",
            r#"{"a":{"dtype":"U8","shape":[4294967296,4294967296],"data_offsets":[0,0]}}"#,
        ),
        (
            "an overflowing element count in bytes",
            r#"{"a":{"dtype":"F32","shape":[4611686018427387904],"data_offsets":[0,0]}}"#,
        ),
        (
            "the largest element count",
            r#"{"a":{"dtype":"U8","shape":[18446744073709551615],"data_offsets":[0,4]}}"#,
        ),
        (
            "an overflow before a zero dimension",
            r#"{"a":{"dtype":"U8","shape":[4294967296,4294967296,0],"data_offsets":[0,0]}}"#,
        ),
        (
            "an offset at the top of the range",
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[18446744073709551615,18446744073709551615]}}"#,
        ),
        (
            "offsets that overflow when added",
            r#"{"a":{"dtype":"U8","shape":[0],"data_offsets":[18446744073709551615,18446744073709551615]}}"#,
        ),
    ] {
        add(label, padded(text, &d4), Rejected);
    }

    // ----- layout: gaps, overlaps, holes, trailing and missing bytes
    let two_with = |a: (u64, u64), b: (u64, u64)| {
        padded(
            &format!(
                "{{{},{}}}",
                u8t("a", &format!("[{}]", a.1 - a.0), a.0, a.1),
                u8t("b", &format!("[{}]", b.1 - b.0), b.0, b.1)
            ),
            &d6,
        )
    };
    add(
        "a gap between two tensors",
        two_with((0, 2), (4, 6)),
        Rejected,
    );
    add("overlapping tensors", two_with((0, 4), (2, 6)), Rejected);
    add(
        "two tensors on the same range",
        two_with((0, 4), (0, 4)),
        Rejected,
    );
    add("a hole at the start", two_with((1, 3), (3, 6)), Rejected);
    add(
        "data after the last tensor",
        two_with((0, 2), (2, 4)),
        Rejected,
    );
    add(
        "a zero-size tensor in the middle of another range",
        padded(
            &format!(
                "{{{},{},{}}}",
                u8t("a", "[4]", 0, 4),
                u8t("z", "[0]", 2, 2),
                u8t("b", "[2]", 4, 6)
            ),
            &d6,
        ),
        Rejected,
    );
    add(
        "a zero-size tensor beyond the data",
        padded(
            &format!("{{{},{}}}", u8t("a", "[4]", 0, 4), u8t("z", "[0]", 6, 6)),
            &d4,
        ),
        Rejected,
    );
    add(
        "JSON nested beyond the parser's recursion limit inside an ignored field",
        padded(
            &format!(
                r#"{{"a":{{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":{}{}}}}}"#,
                "[".repeat(1000),
                "]".repeat(1000)
            ),
            &d4,
        ),
        Rejected,
    );
    add("the data is truncated", padded(&one, &d4[..3]), Rejected);
    add("the data is missing", padded(&one, &[]), Rejected);
    add(
        "one byte of trailing data",
        padded(&one, &[1, 2, 3, 4, 5]),
        Rejected,
    );
    add("a lot of trailing data", padded(&one, &[0; 4096]), Rejected);
    add(
        "tensors listed twice under different names on one range",
        padded(
            &format!("{{{},{}}}", u8t("a", "[4]", 0, 4), u8t("a2", "[4]", 0, 4)),
            &d4,
        ),
        Rejected,
    );

    // ----- metadata
    for (label, meta) in [
        ("metadata that is a number", r#""__metadata__":5"#),
        ("metadata that is a string", r#""__metadata__":"x""#),
        ("metadata that is an array", r#""__metadata__":["a"]"#),
        ("metadata with a numeric value", r#""__metadata__":{"a":1}"#),
        ("metadata with a null value", r#""__metadata__":{"a":null}"#),
        (
            "metadata with a nested value",
            r#""__metadata__":{"a":{"b":"c"}}"#,
        ),
        (
            "a duplicate metadata key",
            r#""__metadata__":{},"__metadata__":{}"#,
        ),
    ] {
        add(
            label,
            padded(&format!("{{{meta},{}}}", &one[1..one.len() - 1]), &d4),
            Rejected,
        );
    }

    // ----- accepted by the crate, refused by the loader on purpose
    add(
        "a duplicated tensor name (the crate keeps the last one)",
        padded(
            &format!("{{{},{}}}", u8t("a", "[4]", 0, 4), u8t("a", "[4]", 0, 4)),
            &d4,
        ),
        Stricter("duplicate tensor name"),
    );
    add(
        "an unknown field in an entry (the crate ignores it)",
        padded(
            r#"{"a":{"dtype":"U8","shape":[4],"data_offsets":[0,4],"note":[1,{"x":null}]}}"#,
            &d4,
        ),
        Stricter("unknown field"),
    );
    add(
        "JSON nested 100 levels deep in an unknown field",
        padded(
            &format!(
                r#"{{"a":{{"dtype":"U8","shape":[4],"data_offsets":[0,4],"x":{}{}}}}}"#,
                "[".repeat(100),
                "]".repeat(100)
            ),
            &d4,
        ),
        Stricter("unknown field"),
    );
    add(
        "a tensor name repeated through an escape (the crate keeps the last one)",
        padded(
            &format!(
                "{{{},{}}}",
                u8t("a", "[4]", 0, 4),
                u8t("\\u0061", "[4]", 0, 4)
            ),
            &d4,
        ),
        Stricter("duplicate tensor name"),
    );
    add(
        "a header with leading whitespace",
        file(&format!(" {one}"), &d4),
        Stricter("does not start with `{`"),
    );
    add(
        "a header with a leading newline",
        file(&format!("\n{one}"), &d4),
        Stricter("does not start with `{`"),
    );
    for (dtype, size) in [
        ("I8", 1u64),
        ("U16", 2),
        ("U64", 8),
        ("BOOL", 1),
        ("F8_E4M3", 1),
        ("F8_E5M2", 1),
        ("F8_E8M0", 1),
        ("C64", 8),
    ] {
        add(
            &format!("the dtype {dtype}, which candle cannot hold"),
            padded(
                &format!(r#"{{"a":{{"dtype":"{dtype}","shape":[1],"data_offsets":[0,{size}]}}}}"#),
                &vec![0u8; size as usize],
            ),
            Stricter("unsupported safetensors dtype"),
        );
    }
    add(
        "33 dimensions",
        padded(
            &format!(
                r#"{{"a":{{"dtype":"U8","shape":[{}4],"data_offsets":[0,4]}}}}"#,
                "1,".repeat(32)
            ),
            &d4,
        ),
        Stricter("33 dimensions"),
    );
    add(
        "a zero-size tensor whose strides would overflow",
        padded(
            r#"{"a":{"dtype":"U8","shape":[0,4294967296,4294967296],"data_offsets":[0,0]}}"#,
            &[],
        ),
        Stricter("overflows"),
    );
    add(
        "a zero in the middle of an overflowing shape",
        padded(
            r#"{"a":{"dtype":"U8","shape":[4294967296,0,4294967296,4294967296],"data_offsets":[0,0]}}"#,
            &[],
        ),
        Stricter("overflows"),
    );
    c
}

/// A file with a header given as bytes.
fn file_bytes(header: &[u8], data: &[u8]) -> Vec<u8> {
    let mut bytes = (header.len() as u64).to_le_bytes().to_vec();
    bytes.extend_from_slice(header);
    bytes.extend_from_slice(data);
    bytes
}

#[test]
fn the_crafted_corpus_is_judged_like_the_crate() {
    let dir = Scratch::new("corpus");
    let path = dir.path("case.safetensors");
    let devs = devices();
    let devs: Vec<&Device> = devs.iter().collect();
    let corpus = corpus();
    let (mut valid, mut rejected, mut stricter) = (0, 0, 0);
    for (label, bytes, expect) in &corpus {
        let want = reference(bytes);
        let (accepted, strict) = check(bytes, &path, &devs, label);
        match expect {
            Expect::Valid => {
                assert!(want.is_ok(), "{label}: the crate must accept it: {want:?}");
                assert!(accepted && !strict, "{label}: the loader must accept it");
                valid += 1;
            }
            Expect::Rejected => {
                assert!(want.is_err(), "{label}: the crate must reject it");
                assert!(!accepted, "{label}: the loader must reject it");
                rejected += 1;
            }
            Expect::Stricter(reason) => {
                assert!(want.is_ok(), "{label}: the crate must accept it: {want:?}");
                assert!(strict && !accepted, "{label}: the loader must reject it");
                let got = run_loader(&path, bytes, devs[0], label);
                let why = got.load.err().unwrap();
                assert!(why.contains(reason), "{label}: `{why}` lacks `{reason}`");
                stricter += 1;
            }
        }
    }
    println!(
        "{} crafted files: {valid} valid, {rejected} rejected by both, {stricter} stricter than \
         the crate, on {:?}",
        corpus.len(),
        devs.iter().map(|d| name(d)).collect::<Vec<_>>()
    );
    assert!(corpus.len() >= 120, "the corpus shrank");
}

#[test]
fn a_header_length_above_the_cap_is_refused_before_it_is_read() {
    use std::{
        fs::OpenOptions,
        io::{Seek, SeekFrom, Write},
    };
    // A sparse file larger than the cap: the length prefix alone must decide.
    let dir = Scratch::new("cap");
    let path = dir.path("huge.safetensors");
    std::fs::File::create(&path)
        .unwrap()
        .set_len(MAX_HEADER_BYTES + 4096)
        .unwrap();
    let set_prefix = |len: u64| {
        let mut f = OpenOptions::new().write(true).open(&path).unwrap();
        f.seek(SeekFrom::Start(0)).unwrap();
        f.write_all(&len.to_le_bytes()).unwrap();
    };
    for len in [MAX_HEADER_BYTES + 1, u64::MAX, 1 << 40] {
        set_prefix(len);
        let err = read_header(&path).unwrap_err().to_string();
        assert!(err.contains("exceeds the"), "{len}: {err}");
        let err = load_raw_tensors(&path, &Device::Cpu)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds the"), "{len}: {err}");
    }
    // exactly at the cap the length prefix is acceptable: the header is read, and the zeros it
    // holds are not JSON
    set_prefix(MAX_HEADER_BYTES);
    let err = read_header(&path).unwrap_err().to_string();
    assert!(!err.contains("exceeds the"), "{err}");
    assert!(err.contains("does not start with"), "{err}");
}

// ---------------------------------------------------------------------------------------------
// the fuzz

/// The valid files that get mutated.
fn base_files(rng: &mut Rng) -> Vec<(&'static str, Vec<u8>)> {
    let sample: Vec<(&str, Dtype, Vec<usize>)> = vec![
        ("w.u32", Dtype::U32, vec![3, 5]),
        ("w.f16", Dtype::F16, vec![2, 7]),
        ("w.bf16", Dtype::BF16, vec![4]),
        ("w.f32", Dtype::F32, vec![2, 2, 3]),
        ("w.i32", Dtype::I32, vec![6]),
        ("w.u8", Dtype::U8, vec![9]),
        ("w.empty", Dtype::F16, vec![0, 4]),
    ];
    let odd: Vec<(&str, Dtype, Vec<usize>)> = vec![
        ("scalar", Dtype::F32, vec![]),
        ("i16", Dtype::I16, vec![3]),
        ("i64", Dtype::I64, vec![2]),
        ("f64", Dtype::F64, vec![2, 1]),
        ("e.a", Dtype::U32, vec![0]),
        ("e.b", Dtype::F16, vec![5, 0, 3]),
        ("e.c", Dtype::U8, vec![0, 0]),
    ];
    let many: Vec<(String, Dtype, Vec<usize>)> = (0..24)
        .map(|i| {
            (
                format!("model.layers.{i}.weight"),
                [Dtype::F16, Dtype::U32, Dtype::BF16, Dtype::U8][i % 4],
                vec![1 + i % 5, 1 + i % 3],
            )
        })
        .collect();
    let many_refs: Vec<(&str, Dtype, Vec<usize>)> = many
        .iter()
        .map(|(n, d, s)| (n.as_str(), *d, s.clone()))
        .collect();
    vec![
        ("sample", written(&sample, false, rng)),
        ("sample with metadata", written(&sample, true, rng)),
        ("odd dtypes and empty tensors", written(&odd, false, rng)),
        ("24 tensors", written(&many_refs, true, rng)),
        (
            "hand-written, unpadded",
            file(
                r#"{"a":{"dtype":"U8","shape":[3],"data_offsets":[0,3]},"b":{"dtype":"F16","shape":[2],"data_offsets":[3,7]},"c":{"dtype":"U8","shape":[0],"data_offsets":[7,7]}}"#,
                &[1, 2, 3, 4, 5, 6, 7],
            ),
        ),
        ("no tensor at all", file("{}", &[])),
    ]
}

/// Mutations per base file of the fuzz.
const PER_BASE: usize = 700;

const JSONISH: &[u8] = b"{}[],:\"0123456789-. eE\\u+\tnrt/*";

const NUMBERS: [&str; 20] = [
    "0",
    "1",
    "2",
    "3",
    "7",
    "8",
    "255",
    "65536",
    "4294967295",
    "4294967296",
    "9223372036854775807",
    "9223372036854775808",
    "18446744073709551615",
    "18446744073709551616",
    "340282366920938463463374607431768211456",
    "-1",
    "1.5",
    "1e3",
    "00",
    "007",
];

const DTYPES: [&str; 12] = [
    "U8", "F16", "BF16", "F32", "F64", "I64", "I8", "U16", "BOOL", "u8", "F17", "",
];

/// The position of `needle` in `hay`.
fn find(hay: &[u8], needle: &[u8]) -> Option<usize> {
    hay.windows(needle.len()).position(|w| w == needle)
}

/// The spans of the digit runs of `text`.
fn digit_runs(text: &[u8]) -> Vec<(usize, usize)> {
    let mut runs = Vec::new();
    let mut i = 0;
    while i < text.len() {
        if text[i].is_ascii_digit() {
            let start = i;
            while i < text.len() && text[i].is_ascii_digit() {
                i += 1;
            }
            runs.push((start, i));
        } else {
            i += 1;
        }
    }
    runs
}

/// Rewrites the 8-byte length prefix to describe a header of `header_len` bytes.
fn set_prefix(bytes: &mut [u8], header_len: u64) {
    bytes[..8].copy_from_slice(&header_len.to_le_bytes());
}

/// The header span of a (possibly already mutated) file, clamped to the file.
fn header_span(bytes: &[u8]) -> (usize, usize) {
    let claimed = bytes
        .get(..8)
        .map_or(0, |p| u64::from_le_bytes(p.try_into().unwrap()));
    let end = usize::try_from(claimed)
        .unwrap_or(usize::MAX)
        .saturating_add(8)
        .min(bytes.len());
    (8.min(bytes.len()), end)
}

/// One mutation of `bytes`; returns what it did (for the statistics).
fn mutate(bytes: &mut Vec<u8>, rng: &mut Rng) -> &'static str {
    let (hs, he) = header_span(bytes);
    let in_header = |rng: &mut Rng| {
        if he > hs { hs + rng.below(he - hs) } else { 0 }
    };
    match rng.below(20) {
        0 if bytes.len() > hs => {
            let i = in_header(rng);
            bytes[i] ^= 1 << rng.below(8);
            "flip a header bit"
        }
        1 if !bytes.is_empty() => {
            let i = rng.below(bytes.len());
            bytes[i] ^= 1 << rng.below(8);
            "flip a file bit"
        }
        2 if he > hs => {
            let i = in_header(rng);
            bytes[i] = rng.next() as u8;
            "random header byte"
        }
        3 if he > hs => {
            let i = in_header(rng);
            bytes[i] = *rng.pick(JSONISH);
            "structural header byte"
        }
        4 if he > hs => {
            let i = in_header(rng);
            bytes.remove(i);
            "delete a header byte"
        }
        5 if he > hs => {
            let i = in_header(rng);
            bytes.remove(i);
            set_prefix(bytes, (he - hs - 1) as u64);
            "delete a header byte, fix the length"
        }
        6 if he > hs => {
            let i = in_header(rng);
            bytes.insert(i, *rng.pick(JSONISH));
            "insert a header byte"
        }
        7 if he > hs => {
            let i = in_header(rng);
            bytes.insert(i, *rng.pick(JSONISH));
            set_prefix(bytes, (he - hs + 1) as u64);
            "insert a header byte, fix the length"
        }
        8 if bytes.len() >= 8 => {
            let file_len = bytes.len() as u64;
            let header_len = (he - hs) as u64;
            let choices = [
                header_len + 1,
                header_len.wrapping_sub(1),
                header_len + 7,
                header_len.wrapping_sub(7),
                header_len + 8,
                header_len.wrapping_sub(8),
                0,
                1,
                7,
                8,
                file_len,
                file_len.wrapping_sub(8),
                file_len + 1,
                u64::from(u32::MAX),
                1 << 32,
                1 << 40,
                1 << 63,
                u64::MAX,
                MAX_HEADER_BYTES,
                MAX_HEADER_BYTES + 1,
                rng.next(),
            ];
            set_prefix(bytes, *rng.pick(&choices));
            "change the length prefix"
        }
        9 => {
            let to = rng.below(bytes.len() + 1);
            bytes.truncate(to);
            "truncate the file"
        }
        10 => {
            for _ in 0..=rng.below(16) {
                bytes.push(rng.next() as u8);
            }
            "append bytes"
        }
        11 | 12 if he > hs => {
            let runs = digit_runs(&bytes[hs..he]);
            if runs.is_empty() {
                return "no number to replace";
            }
            let (a, b) = *rng.pick(&runs);
            let literal = *rng.pick(&NUMBERS);
            let fix = rng.below(2) == 0;
            bytes.splice(hs + a..hs + b, literal.bytes());
            if fix {
                let len = he - hs - (b - a) + literal.len();
                set_prefix(bytes, len as u64);
                "replace a number, fix the length"
            } else {
                "replace a number"
            }
        }
        13 if he > hs => {
            // `"data_offsets":[a,b]`: shift the first bound by a small or a large amount
            let Some(at) = find(&bytes[hs..he], b"data_offsets") else {
                return "no offsets";
            };
            let runs = digit_runs(&bytes[hs + at..he]);
            let Some(&(a, b)) = runs.first() else {
                return "no offsets";
            };
            let (a, b) = (hs + at + a, hs + at + b);
            let value: u64 = String::from_utf8_lossy(&bytes[a..b]).parse().unwrap_or(0);
            let delta = *rng.pick(&[1u64, 2, 4, 8, 1 << 20]);
            let new = if rng.below(2) == 0 {
                value.wrapping_add(delta)
            } else {
                value.wrapping_sub(delta)
            };
            bytes.splice(a..b, new.to_string().bytes());
            let len = he - hs - (b - a) + new.to_string().len();
            set_prefix(bytes, len as u64);
            "shift an offset"
        }
        14 | 15 if he > hs => {
            let text = &bytes[hs..he];
            let starts: Vec<usize> = (0..text.len())
                .filter(|&i| text[i..].starts_with(b"\"dtype\":\""))
                .map(|i| i + 9)
                .collect();
            if starts.is_empty() {
                return "no dtype";
            }
            let a = *rng.pick(&starts);
            let Some(len) = text[a..].iter().position(|&c| c == b'"') else {
                return "no dtype";
            };
            let new = *rng.pick(&DTYPES);
            bytes.splice(hs + a..hs + a + len, new.bytes());
            let total = he - hs - len + new.len();
            set_prefix(bytes, total as u64);
            "change a dtype"
        }
        16 if he > hs => {
            // duplicate one tensor entry (a top-level `"name":{...}` run) in place
            let text = &bytes[hs..he];
            let mut spans = Vec::new();
            let (mut depth, mut start) = (0i32, None);
            let mut in_string = false;
            let mut i = 0;
            while i < text.len() {
                match text[i] {
                    b'\\' if in_string => i += 1,
                    b'"' => in_string = !in_string,
                    b'{' if !in_string => {
                        depth += 1;
                        if depth == 2 {
                            // the entry started at the preceding key
                            let key_start = text[..i].iter().rposition(|&c| c == b',' || c == b'{');
                            start = key_start.map(|k| k + 1);
                        }
                    }
                    b'}' if !in_string => {
                        if depth == 2
                            && let Some(s) = start.take()
                        {
                            spans.push((s, i + 1));
                        }
                        depth -= 1;
                    }
                    _ => {}
                }
                i += 1;
            }
            if spans.is_empty() {
                return "no entry";
            }
            let (s, e) = *rng.pick(&spans);
            let mut copy = b",".to_vec();
            copy.extend_from_slice(&bytes[hs + s..hs + e]);
            let at = hs + e;
            for (k, b) in copy.iter().enumerate() {
                bytes.insert(at + k, *b);
            }
            set_prefix(bytes, (he - hs + copy.len()) as u64);
            "duplicate an entry"
        }
        17 if he > hs + 1 => {
            let (i, j) = (in_header(rng), in_header(rng));
            bytes.swap(i, j);
            "swap header bytes"
        }
        18 if he > hs => {
            let i = in_header(rng);
            let n = (1 + rng.below(8)).min(he - i);
            bytes[i..i + n].fill(*rng.pick(&[0u8, b' ', b'{', b'}']));
            "overwrite a run"
        }
        _ => {
            // the whole header replaced by a small constant text
            let texts = ["{}", "{ }", "{\"a\":{}}", "[]", "", "{\"__metadata__\":{}}"];
            let t = *rng.pick(&texts);
            let data = bytes[he.min(bytes.len())..].to_vec();
            *bytes = file(t, &data);
            "replace the header"
        }
    }
}

#[test]
fn thousands_of_mutated_files_never_panic_and_never_pass_what_the_crate_rejects() {
    let dir = Scratch::new("fuzz");
    let path = dir.path("m.safetensors");
    let devs = devices();
    let cpu: Vec<&Device> = vec![&devs[0]];
    let both: Vec<&Device> = devs.iter().collect();
    let mut rng = Rng(0xC0FF_EE00_D15E_A5E5);
    let bases = base_files(&mut rng);
    // the unmutated bases are valid
    for (label, bytes) in &bases {
        let (accepted, _) = check(bytes, &path, &both, label);
        assert!(accepted, "base file {label}");
    }
    let (mut total, mut accepted, mut stricter) = (0usize, 0usize, 0usize);
    let mut kinds: BTreeMap<&'static str, usize> = BTreeMap::new();
    for (label, base) in &bases {
        for i in 0..PER_BASE {
            let mut bytes = base.clone();
            // one to three stacked mutations
            let mut what = "";
            for _ in 0..=rng.below(3) {
                what = mutate(&mut bytes, &mut rng);
                *kinds.entry(what).or_default() += 1;
            }
            let tag = format!("{label} #{i} ({what})");
            // the GPU gets every file the CPU accepts plus every eighth of the others
            let on = if i % 8 == 0 { &both } else { &cpu };
            let (ok, strict) = check(&bytes, &path, on, &tag);
            if ok && on.len() == 1 {
                // accepted on the CPU: the GPU must accept it, identically
                let (ok_gpu, _) = check(&bytes, &path, &both, &tag);
                assert!(ok_gpu, "{tag}: accepted on the CPU, rejected with the GPU");
            }
            total += 1;
            accepted += usize::from(ok);
            stricter += usize::from(strict);
        }
    }
    println!(
        "{total} mutated files: {accepted} accepted (identical to the crate), {stricter} rejected \
         for a documented strictness, {} rejected by both; mutations applied: {kinds:?}",
        total - accepted - stricter
    );
    assert!(total >= 2000, "at least 2000 mutations");
    // the mutator must reach both outcomes in numbers, or the test proves nothing
    assert!(
        accepted >= total / 50,
        "too few mutants stay valid: {accepted}"
    );
    assert!(
        total - accepted - stricter >= total / 4,
        "too few mutants are rejected"
    );
    // a poisoned device would fail here
    for device in &devs {
        let t = Tensor::ones(4, chime_candle::device::DType::F32, device).unwrap();
        assert_eq!(t.sum_all().unwrap().to_scalar::<f32>().unwrap(), 4.0);
    }
}

/// A random valid file: any mix of dtypes, ranks and zero dimensions, in random name order.
fn random_valid_file(rng: &mut Rng) -> Vec<u8> {
    let dtypes = [
        Dtype::U8,
        Dtype::I16,
        Dtype::F16,
        Dtype::BF16,
        Dtype::U32,
        Dtype::I32,
        Dtype::F32,
        Dtype::I64,
        Dtype::F64,
    ];
    let count = rng.below(9);
    let specs: Vec<(String, Dtype, Vec<usize>)> = (0..count)
        .map(|i| {
            let rank = rng.below(5);
            let shape: Vec<usize> = (0..rank)
                .map(|_| {
                    if rng.below(6) == 0 {
                        0
                    } else {
                        1 + rng.below(5)
                    }
                })
                .collect();
            (
                format!("t{i}.{}", rng.below(1000)),
                *rng.pick(&dtypes),
                shape,
            )
        })
        .collect();
    let refs: Vec<(&str, Dtype, Vec<usize>)> = specs
        .iter()
        .map(|(n, d, s)| (n.as_str(), *d, s.clone()))
        .collect();
    written(&refs, rng.below(2) == 0, rng)
}

#[test]
fn random_valid_files_load_identically_on_every_device() {
    let dir = Scratch::new("valid");
    let path = dir.path("v.safetensors");
    let devs = devices();
    let both: Vec<&Device> = devs.iter().collect();
    let mut rng = Rng(0x1234_5678_9ABC_DEF0);
    let mut tensors = 0;
    for i in 0..400 {
        let bytes = random_valid_file(&mut rng);
        let (accepted, strict) = check(&bytes, &path, &both, &format!("valid file {i}"));
        assert!(accepted && !strict, "valid file {i} must load");
        tensors += reference(&bytes).unwrap().len();
    }
    println!("400 random valid files, {tensors} tensors, identical to the crate");
    assert!(tensors > 400);
}

#[test]
fn files_modified_while_loading_are_errors_not_panics() {
    // A file that shrinks between the size query and the reads is an I/O error. This cannot be
    // timed reliably, so the same states are produced directly: a header that promises more
    // than the file has, with the tail removed at every length.
    let dir = Scratch::new("shrink");
    let path = dir.path("s.safetensors");
    let mut rng = Rng(7);
    let good = written(
        &[
            ("a", Dtype::F32, vec![3, 3]),
            ("b", Dtype::U8, vec![5]),
            ("c", Dtype::F16, vec![0, 2]),
        ],
        false,
        &mut rng,
    );
    for cut in 0..good.len() {
        std::fs::write(&path, &good[..cut]).unwrap();
        assert!(read_header(&path).is_err(), "cut at {cut}");
        assert!(
            load_raw_tensors(&path, &Device::Cpu).is_err(),
            "cut at {cut}"
        );
    }
    std::fs::write(&path, &good).unwrap();
    assert_eq!(read_header(&path).unwrap().len(), 3);
}

#[test]
fn sharded_directories_with_corrupt_shards_are_errors() {
    let dir = Scratch::new("shards");
    let mut rng = Rng(11);
    let a = written(&[("a", Dtype::F32, vec![2])], false, &mut rng);
    let b = written(&[("b", Dtype::U8, vec![3])], false, &mut rng);
    std::fs::write(dir.path("one.safetensors"), &a).unwrap();
    std::fs::write(dir.path("two.safetensors"), &b).unwrap();
    std::fs::write(
        dir.path("model.safetensors.index.json"),
        r#"{"weight_map":{"a":"one.safetensors","b":"two.safetensors"}}"#,
    )
    .unwrap();
    assert_eq!(load_sharded(&dir.0, &Device::Cpu).unwrap().len(), 2);
    // every corruption of one shard is an error for the whole directory, never a panic
    for cut in 0..b.len() {
        std::fs::write(dir.path("two.safetensors"), &b[..cut]).unwrap();
        let r = catch_unwind(AssertUnwindSafe(|| load_sharded(&dir.0, &Device::Cpu)));
        assert!(matches!(r, Ok(Err(_))), "shard cut at {cut}");
    }
    for _ in 0..200 {
        let mut bytes = b.clone();
        for _ in 0..=rng.below(3) {
            mutate(&mut bytes, &mut rng);
        }
        std::fs::write(dir.path("two.safetensors"), &bytes).unwrap();
        let verdict = reference(&bytes);
        let r = catch_unwind(AssertUnwindSafe(|| load_sharded(&dir.0, &Device::Cpu)))
            .expect("load_sharded panicked");
        if verdict.is_err() {
            assert!(r.is_err(), "a shard the crate rejects was accepted");
        }
    }
}
