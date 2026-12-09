//! How the workspace gets the candle fork the kit needs (it uses APIs that the crates.io release of
//! candle does not have, see `README.md`), and the build checks that go with it:
//!
//! * **the vendored default**: a checkout whose `.cargo/config.local.toml` does not patch the
//!   crates (it has none, or only the optimized dependencies) takes `candle-core`, `candle-nn` and
//!   `candle-metal-kernels` from `vendor/candle` through the `[patch.crates-io]` of the root
//!   manifest, never from the registry;
//! * **the lock**: `Cargo.lock` is what cargo resolves from the manifests of the workspace and of
//!   `vendor/candle`, and a dependency or a version that a manifest has and the lock lacks (a new
//!   snapshot of the fork brings such changes, a release bump too) is noticed by **`--locked` on
//!   the command line, not by a test**. A plain `cargo test` (the line `release.yml` runs) resolves
//!   the workspace before the first test starts and rewrites a stale lock, so whatever a test then
//!   asks cargo about the lock of the checkout it runs in, the answer is "current"; and `cargo test
//!   --locked` stops before any test runs ("cannot update the lock file ... because --locked was
//!   passed to prevent this", the words of cargo 1.100). `.github/workflows/portable.yml` says
//!   `--locked` in every cargo command it runs, and tests pin that
//!   (`the_portable_workflow_says_locked_in_every_cargo_command`, and for the jobs whose cargo runs
//!   go through `make` or a script, which start with `cargo update --workspace --locked`,
//!   `the_portable_jobs_that_run_make_or_a_script_start_with_a_locked_cargo_command`);
//!   `release.yml` and the recipes of the `Makefile` do not say it (a stale lock is rewritten there
//!   and shows as a modified `Cargo.lock`). What the tests of this file prove is that the gate
//!   **would fire**: a scratch copy of the fork whose manifest has a dependency that the lock lacks
//!   is refused by `cargo update --workspace --offline --locked`
//!   (`a_lock_that_a_manifest_outgrew_is_refused`), and the lock holds with another checkout of the
//!   fork in the place of the vendored copy (the override below);
//! * **the external override**: a `[patch.crates-io]` of the cargo configuration (what
//!   `tools/ci/fork-config.sh` writes into the untracked `.cargo/config.local.toml`; here the same
//!   table comes from `--config`) takes the three crates from another checkout of the fork, all
//!   three (cargo refuses a mixture), and the lock still holds;
//! * **the Metal compiler**: a release build of the kit on a machine whose selected developer
//!   directory has no Metal compiler stops at the build script with the steps to take
//!   (`CHIME_CANDLE_AOT=off` is the way out), instead of producing a binary that compiles its GPU
//!   kernels in every process.
//!
//! The first three only ask cargo (a few hundred milliseconds, nothing is downloaded or built). The
//! fourth builds the candle dependencies in a scratch target directory (minutes), so it is ignored
//! by default: `cargo test -p chime-candle --test build_gate -- --ignored --test-threads=1`. It
//! needs the registry, not a Metal compiler.
//!
//! # What is asked of cargo, and why these two commands
//!
//! The tests ask cargo about checkouts that they make themselves (a scratch copy of the fork given
//! by `--config`), never about the one they run in: see the lock above.
//!
//! * `cargo update --workspace --offline --locked` makes cargo RESOLVE the whole workspace the way
//!   a build does (every member, every platform and feature, the manifests of `vendor/candle`
//!   included) with the lock frozen: it fails and says what would change when a manifest asks for
//!   something that `Cargo.lock` lacks, and it fails ("package collision in the lockfile") for a
//!   `[patch]` of some of the three crates only. It reads the index entries of the registry that
//!   every cargo run that resolved this workspace online left in the cargo home, and no package: it
//!   works in the cargo home that `cargo test -p chime-candle` leaves (the 148 crates of the kit),
//!   in the one of `make BACKEND=candle test` (193 crates, none of the MLX ones) and in any bigger
//!   one, and it downloads nothing. A cargo home that never resolved the workspace has no index:
//!   the command then fails with "no matching package named" (the tests say so); a test run is
//!   never in that state, because the build that precedes it fills the index in. `cargo update
//!   --dry-run` is no substitute: with it cargo does not enforce `--locked`. The same command
//!   without `--offline` (`cargo update --workspace --locked`) is what the jobs of
//!   `.github/workflows/portable.yml` that only go through `make` or a script run first.
//! * `cargo pkgid` says which source and directory each of the three crates has. It DECODES
//!   `Cargo.lock` against the `[patch]` tables (the root manifest's and the cargo configuration's)
//!   and does not resolve anything, so it needs no registry data, and by itself it cannot see that
//!   the lock is stale (a dependency added to a manifest without the lock passes it) or that a
//!   patch of one crate is refused (it prints the vendored paths of all three then).
//!
//! `cargo metadata` is the wrong tool for the first question: it lists every package of every
//! platform and downloads the ones that the cargo home lacks, and offline it stops on a runner
//! whose cargo home holds only what its own build downloaded ("failed to download `anstream`" after
//! `cargo test -p chime-candle`, "failed to download `anstyle-wincon`" after `make BACKEND=candle
//! test`, and "failed to download `bindgen`", a build dependency of `mlx-sys` that the candle
//! recipes never build, with `--filter-platform` too). A machine whose registry holds every crate
//! of every platform (a developer's) cannot see the difference: a change to these tests is checked
//! by a test run in a checkout exported with `git archive` and a fresh `CARGO_HOME`.

#![allow(missing_docs, clippy::unwrap_used, clippy::panic, clippy::print_stdout)]

use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// The workspace root (this crate's manifest is `crates/candle/Cargo.toml`).
fn root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .unwrap()
        .to_path_buf()
}

fn cargo() -> Command {
    let mut cmd = Command::new(std::env::var_os("CARGO").unwrap_or_else(|| "cargo".into()));
    cmd.current_dir(root());
    cmd
}

const FORK_CRATES: [&str; 3] = ["candle-core", "candle-nn", "candle-metal-kernels"];

/// The source and the directory that a package id (what `cargo pkgid` prints) names. A path crate
/// is `path+file:///dir/of/the/crate#0.11.1` (the fragment is `name@version` when the directory is
/// not named like the package), one of the registry is `registry+<index url>#candle-core@0.11.1`,
/// one of git `git+<url>?rev=<rev>#candle-core@0.11.1`. The source is `""` for a path and the
/// directory is then the path with its URL encoding undone; for the others the source is the URL
/// before the fragment and the directory is empty.
fn parse_pkgid(id: &str) -> (String, PathBuf) {
    let source = id.trim().split('#').next().unwrap_or_default();
    match source
        .strip_prefix("path+file://")
        .or_else(|| source.strip_prefix("file://"))
    {
        Some(path) => (String::new(), PathBuf::from(percent_decode(path))),
        None => (source.to_owned(), PathBuf::new()),
    }
}

/// `%20` is a space: cargo puts the path of a package into its id as a URL.
fn percent_decode(text: &str) -> String {
    let bytes = text.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let escaped = bytes
            .get(i + 1..i + 3)
            .and_then(|hex| std::str::from_utf8(hex).ok())
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        match (bytes[i], escaped) {
            (b'%', Some(byte)) => {
                out.push(byte);
                i += 3;
            }
            (byte, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Where cargo takes the three candle crates from, with the extra `--config` arguments given: for
/// each the source (`""` for a path, else the registry or git URL) and, for a path, its directory
/// as the file system has it (symbolic links resolved: `/var` of a macOS temporary directory is
/// `/private/var`). `cargo pkgid` decodes the lock against the `[patch]` tables and resolves
/// nothing (module documentation): whether the lock is current is `lock_problem`'s question.
fn candle_crates(config: &[String]) -> Vec<(String, String, PathBuf)> {
    let mut found = Vec::new();
    for name in FORK_CRATES {
        let mut cmd = cargo();
        // `--offline`: nothing here may go to the network, whatever a later cargo does with pkgid
        cmd.args(["pkgid", "--offline", "--package", name]);
        for c in config {
            cmd.args(["--config", c]);
        }
        let out = cmd.output().unwrap();
        assert!(
            out.status.success(),
            "cargo pkgid {name} failed. The root Cargo.toml patches {FORK_CRATES:?} with the copy \
             in vendor/candle and Cargo.lock names them as path packages (`git checkout \
             Cargo.toml Cargo.lock` if either was edited); a `[patch]` of the cargo configuration \
             must name all three crates:\n{}",
            String::from_utf8_lossy(&out.stderr)
        );
        let (source, dir) = parse_pkgid(&String::from_utf8_lossy(&out.stdout));
        let dir = dir.canonicalize().unwrap_or(dir);
        found.push((name.to_owned(), source, dir));
    }
    found.sort();
    found
}

/// Why cargo cannot resolve the whole workspace and leave `Cargo.lock` as it is, with the extra
/// `--config` arguments given (cargo's stderr), or `None` when it can: `cargo update --workspace
/// --offline --locked`, see the module documentation. `--locked` makes cargo refuse to change the
/// lock, so this never writes it; `--workspace` asks for no update of any dependency.
fn lock_problem(config: &[String]) -> Option<String> {
    let mut cmd = cargo();
    cmd.args(["update", "--workspace", "--offline", "--locked"]);
    for c in config {
        cmd.args(["--config", c]);
    }
    let out = cmd.output().unwrap();
    (!out.status.success()).then(|| String::from_utf8_lossy(&out.stderr).into_owned())
}

/// `lock_problem` as the CONTROL of a test that follows: the case must resolve with the lock
/// frozen, so that the refusal the test is about is the case's and not the lock's. A failure says
/// what to do.
fn assert_lock_is_current(config: &[String]) {
    let problem = lock_problem(config);
    assert!(
        problem.is_none(),
        "the control of this test failed: `cargo update --workspace --offline --locked`, which \
         changes nothing, was refused where it must pass. Either Cargo.lock is not what cargo \
         resolves from the manifests of this checkout (a manifest of the workspace or of \
         vendor/candle changed a dependency or a version without the lock; a `cargo test` without \
         `--locked` refreshes the lock before the first test starts, so this means that the test \
         binary was started by hand): run `cargo update --workspace` (online) and commit \
         Cargo.lock with the change. Or this cargo home has no registry index entry for a crate \
         that the manifests name (the command runs offline: any online cargo command that \
         resolves the workspace, `cargo fetch` for one, fills the index in). Cargo said:\n{}",
        problem.unwrap_or_default()
    );
}

#[test]
fn a_package_id_tells_a_path_from_the_registry() {
    assert_eq!(
        parse_pkgid("path+file:///work/chime/vendor/candle/candle-core#0.11.1\n"),
        (
            String::new(),
            PathBuf::from("/work/chime/vendor/candle/candle-core")
        )
    );
    // a directory that is not named like the package gets the name in the fragment, and a path
    // with a space is a URL
    assert_eq!(
        parse_pkgid("path+file:///my%20work/fork/core#candle-core@0.11.1"),
        (String::new(), PathBuf::from("/my work/fork/core"))
    );
    assert_eq!(
        parse_pkgid("registry+https://github.com/rust-lang/crates.io-index#candle-core@0.11.1"),
        (
            "registry+https://github.com/rust-lang/crates.io-index".to_owned(),
            PathBuf::new()
        )
    );
    assert_eq!(
        parse_pkgid("git+https://example.invalid/candle?rev=abc#candle-nn@0.11.1"),
        (
            "git+https://example.invalid/candle?rev=abc".to_owned(),
            PathBuf::new()
        )
    );
}

/// Whether the untracked `.cargo/config.local.toml` (a developer's, or the one that
/// `tools/ci/fork-config.sh <fork>` writes) has a `[patch]`: such a checkout consumes a fork of its
/// own. One that only optimizes the dependencies (`fork-config.sh --optimize-dependencies`, which
/// the arm64 Linux job of portable.yml runs) consumes the vendored copy like every other.
fn local_config_patches_the_crates() -> bool {
    fs::read_to_string(root().join(".cargo").join("config.local.toml")).is_ok_and(|text| {
        text.lines()
            .map(str::trim)
            .any(|line| !line.starts_with('#') && line.contains("patch"))
    })
}

fn copy_dir(from: &Path, to: &Path) {
    fs::create_dir_all(to).unwrap();
    for entry in fs::read_dir(from).unwrap() {
        let entry = entry.unwrap();
        let target = to.join(entry.file_name());
        if entry.file_type().unwrap().is_dir() {
            copy_dir(&entry.path(), &target);
        } else {
            fs::copy(entry.path(), target).unwrap();
        }
    }
}

/// A copy of the vendored fork in a scratch directory (removed when it goes out of scope): a
/// stand-in for a checkout of the fork that a developer works on (it has the layout
/// `fork-config.sh` wants: the three crates side by side).
struct ForkCopy {
    dir: PathBuf,
}

impl ForkCopy {
    fn new(purpose: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("chime-fork-{purpose}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        copy_dir(&root().join("vendor").join("candle"), &dir);
        Self { dir }
    }

    /// The directory as the file system has it (symbolic links resolved).
    fn real_dir(&self) -> PathBuf {
        self.dir.canonicalize().unwrap()
    }

    /// The `--config` arguments that patch the given crates of the cargo configuration with this
    /// copy (what `fork-config.sh` writes, for all three).
    fn patch(&self, crates: &[&str]) -> Vec<String> {
        crates
            .iter()
            .map(|name| {
                format!(
                    "patch.crates-io.{name}.path={:?}",
                    self.dir.join(name).to_string_lossy()
                )
            })
            .collect()
    }
}

impl Drop for ForkCopy {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.dir);
    }
}

#[test]
fn a_checkout_with_no_local_config_consumes_the_vendored_fork() {
    if local_config_patches_the_crates() {
        println!("SKIP: .cargo/config.local.toml points this checkout at a fork of its own");
        return;
    }
    let vendored = root().join("vendor").join("candle").canonicalize().unwrap();
    for (name, source, dir) in candle_crates(&[]) {
        assert_eq!(
            source, "",
            "{name} comes from the registry ({source}), not from vendor/candle"
        );
        assert_eq!(dir, vendored.join(&name), "{name} is not the vendored copy");
    }
}

#[test]
fn a_patch_of_the_cargo_configuration_takes_the_crates_from_another_checkout_of_the_fork() {
    let fork = ForkCopy::new("override");
    // the three crates, as `fork-config.sh` writes them (all or none: the crates of the fork depend
    // on each other by path, and cargo refuses two copies of `candle-core`)
    let config = fork.patch(&FORK_CRATES);
    if !local_config_patches_the_crates() {
        // the lock holds with the other checkout in it as well (same dependencies, and a path
        // package carries no path in the lock): `fork-config.sh` leaves `Cargo.lock` as committed
        assert_lock_is_current(&config);
    }
    let fork_dir = fork.real_dir();
    for (name, source, dir) in &candle_crates(&config) {
        assert_eq!(source, "", "{name}: a path, not the registry");
        assert_eq!(
            dir,
            &fork_dir.join(name),
            "{name} does not come from the checkout of the fork"
        );
    }
}

#[test]
fn a_patch_of_some_of_the_three_crates_only_is_refused() {
    if local_config_patches_the_crates() {
        println!("SKIP: .cargo/config.local.toml points this checkout at a fork of its own");
        return;
    }
    let fork = ForkCopy::new("partial");
    // the control: all three resolve, so that the refusals below are the mixture's and not the
    // lock's
    assert_lock_is_current(&fork.patch(&FORK_CRATES));
    // every proper non-empty subset of the three
    for mask in 1..(1_u8 << FORK_CRATES.len()) - 1 {
        let some: Vec<&str> = FORK_CRATES
            .iter()
            .enumerate()
            .filter(|(i, _)| (mask >> i) & 1 == 1)
            .map(|(_, name)| *name)
            .collect();
        assert!(
            lock_problem(&fork.patch(&some)).is_some(),
            "cargo resolves a patch of {some:?} only: the crates of the fork depend on each other \
             by path, so a mixture of two checkouts must be refused (crates/candle/README.md says \
             it is)"
        );
    }
}

/// A crate that the lock names (so that the cargo home has its index entry, whatever it holds) and
/// that candle-core does not depend on: the dependency that the test below adds to a manifest.
const EXTRA: &str = "itoa";

/// The gate must be able to fire: a dependency that a manifest of the fork copy has and the lock
/// does not is what a new snapshot of the fork brings (and what `cargo pkgid` cannot see). This is
/// the proof that `--locked` on a command line notices a stale lock; it has to make the lock stale
/// on a scratch copy, because a `cargo test` has refreshed the lock of the checkout it runs in
/// (module documentation). A mutant of `lock_problem` that drops `--locked` (cargo then rewrites
/// `Cargo.lock` and says nothing) fails it.
#[test]
fn a_lock_that_a_manifest_outgrew_is_refused() {
    if local_config_patches_the_crates() {
        println!("SKIP: .cargo/config.local.toml points this checkout at a fork of its own");
        return;
    }
    let lock = fs::read_to_string(root().join("Cargo.lock")).unwrap();
    assert!(
        lock.contains(&format!("name = \"{EXTRA}\"")),
        "pick another crate of Cargo.lock for this test: {EXTRA} is gone from it"
    );
    let fork = ForkCopy::new("outgrown");
    let config = fork.patch(&FORK_CRATES);
    // the control: the copy as vendored resolves, so that the refusal below is the dependency's
    assert_lock_is_current(&config);
    let manifest = fork.dir.join("candle-core").join("Cargo.toml");
    let text = fs::read_to_string(&manifest).unwrap();
    assert!(
        !text.contains(&format!("\n{EXTRA} =")) && text.contains("\n[dependencies]\n"),
        "pick another crate: candle-core has {EXTRA} already (or no [dependencies] table)"
    );
    fs::write(
        &manifest,
        text.replacen(
            "\n[dependencies]\n",
            &format!("\n[dependencies]\n{EXTRA} = \"1\"\n"),
            1,
        ),
    )
    .unwrap();
    let problem = lock_problem(&config).unwrap_or_else(|| {
        panic!(
            "a dependency of a manifest that Cargo.lock lacks was not noticed: `--locked` does \
             not gate anything"
        )
    });
    // the refusal is the lock's (cargo's own words), not another failure of the resolution
    assert!(problem.contains("--locked was passed"), "{problem}");
}

/// The subcommands of cargo that do **not** resolve the workspace (they never read its lock). Every
/// other `cargo <subcommand>` of a workflow counts as one that does (`build`, `check`, `clippy`,
/// `test`, `doc`, `run`, `tree`, `metadata`, `update`, but also `rustc`, which rewrites a stale
/// lock before it compiles anything, `nextest` and the plugins this list does not know): it is
/// unlocked until it says `--locked`.
const NON_RESOLVING: [&str; 9] = [
    "fmt",
    "clean",
    "install",
    "uninstall",
    "version",
    "help",
    "search",
    "login",
    "logout",
];

/// What a workflow file says about `--locked`: how many commands of cargo that resolve the
/// workspace it has, and the lines (number, text) of those that pass neither `--locked` nor
/// `--frozen` (which includes it) to cargo itself: a flag after a bare `--` belongs to the tool
/// (`cargo clippy -- --locked` is no gate). A command is a line of the file that has the word
/// `cargo` (quotes around a word are ignored, so that `run: "cargo test"` and `bash -c 'cargo
/// test'` are seen), a toolchain (`+nightly`) or global flags perhaps, and a subcommand that is not
/// in [`NON_RESOLVING`]; comments (`#`) are skipped. What the scan does **not** see: what `make` or
/// a script starts (the second scan below is about that), the flags of a command that continue on
/// the next line (such a command counts as unlocked: write the flags on the line of the command),
/// and what a step does around the command (`continue-on-error: true` on a lock step would hide
/// its failure).
fn cargo_commands(workflow: &str) -> (usize, Vec<(usize, String)>) {
    let bare = |w: &str| w.trim_matches(['"', '\'', '`']).to_owned();
    let (mut resolving, mut unlocked) = (0, Vec::new());
    for (i, line) in workflow.lines().enumerate() {
        let line = line.trim();
        if line.starts_with('#') {
            continue;
        }
        let words: Vec<String> = line.split_whitespace().map(bare).collect();
        for (at, _) in words.iter().enumerate().filter(|(_, w)| *w == "cargo") {
            let own: Vec<&str> = words[at + 1..]
                .iter()
                .map(String::as_str)
                .take_while(|w| *w != "--")
                .collect();
            let Some(subcommand) = own.iter().find(|w| !w.starts_with(['+', '-'])) else {
                continue;
            };
            if NON_RESOLVING.contains(subcommand) {
                continue;
            }
            resolving += 1;
            if !own.iter().any(|w| matches!(*w, "--locked" | "--frozen")) {
                unlocked.push((i + 1, line.to_owned()));
            }
        }
    }
    (resolving, unlocked)
}

#[test]
fn a_cargo_command_that_resolves_without_locked_is_found() {
    let workflow = "\
steps:
  - name: Cache cargo
    run: cargo check --locked --workspace --all-targets
  - run: cargo --locked clippy --workspace --lib --bins -- -D warnings
  - run: cargo +nightly fmt --all -- --check
  - run: cargo test --workspace --no-fail-fast
  - run: cargo clippy --workspace -- --locked
  # run: cargo build
  - run: make test BACKEND=candle
  - run: |
      cargo update --workspace --locked
      cargo tree -e normal
  - run: cargo rustc -p chime-candle --lib
  - run: bash -c 'cargo nextest run --workspace'
  - run: \"cargo test --workspace --lib --locked\"
";
    let (resolving, unlocked) = cargo_commands(workflow);
    assert_eq!(
        resolving, 9,
        "check, clippy, test, clippy, update, tree, rustc, nextest, test"
    );
    let lines: Vec<usize> = unlocked.iter().map(|(n, _)| *n).collect();
    assert_eq!(
        lines,
        [6, 7, 12, 13, 14],
        "a plain `cargo test`, a `--locked` that belongs to the tool of `cargo clippy --`, a \
         `cargo tree`, a `cargo rustc` and a quoted `cargo nextest` (the list of subcommands that \
         do not resolve is the short one): {unlocked:?}"
    );
    // `--frozen` includes it, and `fmt` never needed it
    let (resolving, unlocked) = cargo_commands("run: cargo test --frozen\nrun: cargo fmt --all\n");
    assert_eq!((resolving, unlocked.len()), (1, 0));
}

/// What notices a stale `Cargo.lock` in CI is `--locked` on the command line (module
/// documentation), so every cargo command that `portable.yml` runs says it. A mutant that takes
/// the flag off one of them fails this test, and so does a workflow that has no cargo command left
/// to look at (the scan has gone blind). `release.yml` and the Makefile are the maintainer's and
/// are not asked: the jobs of this workflow that go through `make` or a script start with
/// `cargo update --workspace --locked`, which is one of the commands seen here, and
/// `the_portable_jobs_that_run_make_or_a_script_start_with_a_locked_cargo_command` pins that.
#[test]
fn the_portable_workflow_says_locked_in_every_cargo_command() {
    let path = root()
        .join(".github")
        .join("workflows")
        .join("portable.yml");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| {
        panic!(
            "{}: {e} (this test pins the --locked of that workflow: update it when the file moves)",
            path.display()
        )
    });
    let (resolving, unlocked) = cargo_commands(&text);
    assert!(
        resolving >= 5,
        "{resolving} cargo commands found in portable.yml: the scan has gone blind"
    );
    assert!(
        unlocked.is_empty(),
        "these cargo commands of portable.yml do not say `--locked`, so that a stale Cargo.lock \
         would be rewritten silently instead of failing the job: {unlocked:#?}"
    );
}

/// The jobs of a workflow that run `make` or `tools/ci/ab-neural.sh` (which call cargo themselves,
/// without `--locked`) before any cargo command of the job that says `--locked`: `(how many lines
/// of that kind the workflow has, those that come too early as (job, line number, line))`. A job
/// is a key of two spaces of indentation under the top-level `jobs:`.
fn unguarded_runs_through_make(workflow: &str) -> (usize, Vec<(String, usize, String)>) {
    let (mut in_jobs, mut job, mut guarded) = (false, String::new(), false);
    let (mut through, mut early) = (0, Vec::new());
    for (i, raw) in workflow.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if !raw.starts_with(' ') {
            in_jobs = line == "jobs:";
            continue;
        }
        if !in_jobs {
            continue;
        }
        if raw.starts_with("  ") && !raw.starts_with("   ") && line.ends_with(':') {
            line.trim_end_matches(':').clone_into(&mut job);
            guarded = false;
            continue;
        }
        let (resolving, unlocked) = cargo_commands(line);
        guarded |= resolving > 0 && unlocked.is_empty();
        let goes_through = line
            .split_whitespace()
            .any(|w| w == "make" || w.ends_with("ab-neural.sh"));
        if goes_through {
            through += 1;
            if !guarded {
                early.push((job.clone(), i + 1, line.to_owned()));
            }
        }
    }
    (through, early)
}

#[test]
fn a_job_that_goes_through_make_without_a_locked_cargo_command_before_it_is_found() {
    let workflow = "\
name: x
on:
  workflow_dispatch:
jobs:
  guarded:
    steps:
      - run: cargo update --workspace --locked
      - run: make lint
  linux:
    steps:
      - run: cargo check --locked --workspace
      - run: make test-portable
  early:
    steps:
      # make lint
      - run: make lint BACKEND=candle
      - run: cargo update --workspace --locked
  scripted:
    steps:
      - run: cargo update --workspace
      - run: tools/ci/ab-neural.sh --out x
";
    let (through, early) = unguarded_runs_through_make(workflow);
    assert_eq!(through, 4, "{early:?}");
    let found: Vec<(&str, usize)> = early.iter().map(|(j, n, _)| (j.as_str(), *n)).collect();
    assert_eq!(found, [("early", 16), ("scripted", 21)], "{early:?}");
}

/// The jobs of `portable.yml` that go through `make` or a script (the recipes of the Makefile and
/// `tools/ci/ab-neural.sh` do not say `--locked` themselves) start with a cargo command that does,
/// so that a stale lock fails the job there and is not rewritten by what comes next. A mutant that
/// takes `cargo update --workspace --locked` out of one of those jobs fails this test.
#[test]
fn the_portable_jobs_that_run_make_or_a_script_start_with_a_locked_cargo_command() {
    let path = root()
        .join(".github")
        .join("workflows")
        .join("portable.yml");
    let text = fs::read_to_string(&path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    let (through, early) = unguarded_runs_through_make(&text);
    assert!(
        through >= 4,
        "{through} lines of portable.yml run make or a script: the scan has gone blind"
    );
    assert!(
        early.is_empty(),
        "these lines of portable.yml run make or a script before any `--locked` cargo command of \
         their job, so that a stale Cargo.lock would be rewritten silently instead of failing the \
         job (start the job with `cargo update --workspace --locked`): {early:#?}"
    );
}

/// `cargo check` of the kit in the release profile with the Command Line Tools selected (they have
/// the C toolchain that the build scripts link with and no Metal compiler: `xcrun -f metal` fails
/// there), in a target directory of its own; returns (success, stderr).
#[cfg(target_vendor = "apple")]
fn check_release_without_the_metal_compiler(extra_env: &[(&str, &str)]) -> (bool, String) {
    let target = std::env::var_os("CARGO_TARGET_DIR")
        .map_or_else(|| root().join("target"), PathBuf::from)
        .join("build-gate");
    let mut cmd = cargo();
    cmd.args(["check", "--offline", "--release", "-p", "chime-candle"])
        .env("CARGO_TARGET_DIR", target)
        .env("DEVELOPER_DIR", "/Library/Developer/CommandLineTools")
        // a build that does not compile Metal libraries itself: the environment of the developer
        // (`require`, which would fail in the kernels' own build script) is not what is tested
        .env("CANDLE_METAL_AOT", "on")
        .env_remove("CHIME_CANDLE_AOT")
        .env_remove("CHIME_REQUIRE_AOT");
    for (k, v) in extra_env {
        cmd.env(k, v);
    }
    let out = cmd.output().unwrap();
    (
        out.status.success(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

#[test]
#[ignore = "checks the candle dependencies in a scratch target directory (minutes)"]
#[cfg(target_vendor = "apple")]
fn a_release_build_of_the_kit_without_the_metal_compiler_stops_with_the_steps_to_take() {
    let tools = "/Library/Developer/CommandLineTools";
    let has_compiler = Command::new("xcrun")
        .args(["--sdk", "macosx", "-f", "metal"])
        .env("DEVELOPER_DIR", tools)
        .output()
        .is_ok_and(|o| o.status.success());
    if !Path::new(tools).is_dir() || has_compiler {
        println!("SKIP: no developer directory without the Metal compiler on this machine");
        return;
    }
    let (ok, stderr) = check_release_without_the_metal_compiler(&[]);
    assert!(!ok, "a release build without the Metal compiler must stop");
    assert!(stderr.contains("needs the Metal compiler"), "{stderr}");
    assert!(
        stderr.contains("CHIME_CANDLE_AOT=off"),
        "the way out is named:\n{stderr}"
    );
    // the way out: a build that is only used to measure something
    let (ok, stderr) = check_release_without_the_metal_compiler(&[("CHIME_CANDLE_AOT", "off")]);
    assert!(
        ok,
        "CHIME_CANDLE_AOT=off builds without the compiler:\n{stderr}"
    );
    assert!(!stderr.contains("needs the Metal compiler"), "{stderr}");
}

/// `tools/ci/fork-config.sh --force` keeps the config it replaces as
/// `.cargo/config.local.toml.bak`, which holds a path of the machine: git must not offer it for a
/// commit (`git add -A`).
#[test]
fn the_backup_of_the_fork_config_is_ignored_by_git() {
    if !root().join(".git").exists() {
        println!("SKIP: not a git checkout");
        return;
    }
    for name in [".cargo/config.local.toml", ".cargo/config.local.toml.bak"] {
        let ignored = Command::new("git")
            .current_dir(root())
            .args(["check-ignore", "-q", name])
            .status()
            .unwrap()
            .success();
        assert!(ignored, "{name} is not ignored by git");
    }
}
