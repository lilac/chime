#!/usr/bin/env bash
# Tests of tools/ci/vendor-fork.sh, its destination guard above all (and that it still copies, from the commit
# and not from the working tree, and only reads the fork): no real fork and no network are needed. A scratch repository gets a copy of the script (so that its root is the scratch one), a
# stand-in fork of three tiny crates in a scratch git repository, and a stand-in for `rm` that only records
# what it was asked to remove, so that a refusal that failed to refuse would not delete anything either
# (the cases include `/` and the home directory).
#
#   usage: tools/ci/vendor-fork-test.sh        (exit 0: every case passed)
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT
REPO=$SCRATCH/repo
FORK=$SCRATCH/fork
SHIM=$SCRATCH/shim
CALLS=$SCRATCH/rm.calls
mkdir -p "$REPO/tools/ci" "$FORK" "$SHIM"
cp "$SRC/vendor-fork.sh" "$REPO/tools/ci/vendor-fork.sh"
: >"$CALLS"
printf '#!/bin/sh\necho "$@" >> "%s"\n' "$CALLS" >"$SHIM/rm"
chmod +x "$SHIM/rm"

# --- a stand-in fork: the three crates (a manifest and a source file each), the files the script reads
cat >"$FORK/Cargo.toml" <<'TOML'
[workspace]
members = ["candle-core", "candle-nn", "candle-metal-kernels"]
[workspace.package]
version = "0.11.1"
edition = "2021"
license = "MIT OR Apache-2.0"
[workspace.dependencies]
half = "2"
TOML
for crate in candle-core candle-nn candle-metal-kernels; do
  mkdir -p "$FORK/$crate/src"
  printf '[package]\nname = "%s"\nversion.workspace = true\nedition.workspace = true\n[dependencies]\nhalf = { workspace = true }\n' "$crate" >"$FORK/$crate/Cargo.toml"
  echo "// $crate" >"$FORK/$crate/src/lib.rs"
done
mkdir -p "$FORK/candle-nn/src/affine"
echo "// affine" >"$FORK/candle-nn/src/affine/mod.rs"
echo "MIT" >"$FORK/LICENSE-MIT"
echo "Apache" >"$FORK/LICENSE-APACHE"
git -C "$FORK" init -q
git -C "$FORK" add -A
git -C "$FORK" -c user.name=test -c user.email=test@test commit -q -m "a stand-in fork"

fail=0
ok() { echo "ok:   $1"; }
bad() {
  echo "FAIL: $1" >&2
  fail=1
}

# a case that must be refused: status 2, the message names the rule, nothing was removed, the canary is there
refused() { # name, rule that the message must name, canary (or empty), then the arguments of the script
  local name=$1 rule=$2 canary=$3
  shift 3
  : >"$CALLS"
  local status=0 out
  out=$(PATH="$SHIM:$PATH" HOME=${CASE_HOME:-$SCRATCH/home} "$REPO/tools/ci/vendor-fork.sh" "$@" 2>&1) || status=$?
  if [ "$status" != 2 ]; then bad "$name: status $status, not 2 ($out)"; return; fi
  case "$out" in *"$rule"*) ;; *) bad "$name: the message does not say '$rule': $out"; return ;; esac
  if [ -s "$CALLS" ]; then bad "$name: rm was called: $(cat "$CALLS")"; return; fi
  if [ -n "$canary" ] && [ ! -e "$canary" ]; then bad "$name: the canary $canary is gone"; return; fi
  ok "$name"
}

mkdir -p "$SCRATCH/home" "$SCRATCH/outside/victim" "$REPO/crates/candle" "$REPO/crates/other" "$REPO/vendor"
echo keep >"$SCRATCH/outside/victim/canary"
echo keep >"$SCRATCH/home/canary"
echo keep >"$REPO/crates/candle/canary"
echo keep >"$REPO/crates/other/canary"
echo keep >"$REPO/file"
ln -s "$SCRATCH/outside/victim" "$REPO/vendor/outlink"
ln -s "$REPO/crates/other" "$REPO/vendor/inlink"

refused "a directory outside the repository" "not below the root" "$SCRATCH/outside/victim/canary" "$FORK" "$SCRATCH/outside/victim"
refused "the root of the file system" "root of the file system" "" "$FORK" /
refused "the home directory" "the home directory" "$SCRATCH/home/canary" "$FORK" "$SCRATCH/home"
CASE_HOME=$REPO/crates/candle refused "a home directory inside the repository" "the home directory" "$REPO/crates/candle/canary" "$FORK" crates/candle
refused "the root of the repository" "not below the root" "$REPO/crates/other/canary" "$FORK" "$REPO"
refused "a parent of the repository" "not below the root" "$SCRATCH/outside/victim/canary" "$FORK" "$SCRATCH"
refused "dots that leave the repository" "not below the root" "$SCRATCH/outside/victim/canary" "$FORK" vendor/../../outside/victim
refused "a symbolic link to a directory outside the repository" "not below the root" "$SCRATCH/outside/victim/canary" "$FORK" vendor/outlink
refused "a symbolic link to a directory inside the repository" "symbolic link" "$REPO/crates/other/canary" "$FORK" vendor/inlink
refused "a file" "not a directory" "$REPO/file" "$FORK" file
refused "another directory of the repository" "named like the default" "$REPO/crates/other/canary" "$FORK" crates/other
refused "a directory named like the default that is not a vendored copy (the kit)" "not a vendored copy" "$REPO/crates/candle/canary" "$FORK" crates/candle

# --- and what is allowed still works: a fresh default destination, then the replacement of that copy by
# the same bytes, an empty directory, and a fresh destination of another name
export PATH="$PATH" HOME=$SCRATCH/home
"$REPO/tools/ci/vendor-fork.sh" "$FORK" >"$SCRATCH/first.out" 2>&1 || {
  cat "$SCRATCH/first.out" >&2
  bad "the default destination was refused"
}
if [ -f "$REPO/vendor/candle/PROVENANCE.md" ] && [ -f "$REPO/vendor/candle/candle-nn/src/affine/mod.rs" ]; then ok "a fresh default destination is copied"; else bad "nothing was copied"; fi
# the lock follows the copy (the manifests of the copy are part of the dependency graph): the closing message
# and the Updating section of PROVENANCE.md say to refresh it and to commit it with the copy
if grep -q 'cargo update --workspace' "$SCRATCH/first.out" &&
  grep -q '^cargo update --workspace ' "$REPO/vendor/candle/PROVENANCE.md" &&
  grep -q '^git add vendor/candle Cargo.lock' "$REPO/vendor/candle/PROVENANCE.md"; then
  ok "the closing message and PROVENANCE.md say to refresh Cargo.lock and commit it with the copy"
else
  bad "the lock is not mentioned in the closing message or in the Updating section of PROVENANCE.md"
fi
cp -R "$REPO/vendor/candle" "$SCRATCH/first-copy"
echo "stale" >"$REPO/vendor/candle/stale-file"
"$REPO/tools/ci/vendor-fork.sh" "$FORK" >/dev/null 2>&1 || bad "a vendored copy was not replaced"
if [ ! -e "$REPO/vendor/candle/stale-file" ] && diff -r "$SCRATCH/first-copy" "$REPO/vendor/candle" >/dev/null; then ok "a vendored copy is replaced by the same bytes"; else bad "the replacement differs from the first copy"; fi
mkdir -p "$REPO/empty/candle"
if "$REPO/tools/ci/vendor-fork.sh" "$FORK" empty/candle >/dev/null 2>&1; then
  ok "an empty directory named like the default is filled"
else
  bad "an empty directory was refused"
fi
if "$REPO/tools/ci/vendor-fork.sh" "$FORK" third-party/anything >/dev/null 2>&1; then
  ok "a fresh destination of another name"
else
  bad "a fresh destination was refused"
fi

# --- what the copy is made of: the commit, not the working tree of the fork
echo "scratch build output" >"$FORK/candle-core/untracked.txt"
if "$REPO/tools/ci/vendor-fork.sh" "$FORK" third-party/untracked >/dev/null 2>&1 && [ ! -e "$REPO/third-party/untracked/candle-core/untracked.txt" ]; then
  ok "an untracked file of the fork is not copied"
else
  bad "an untracked file of the fork was copied (or the copy failed)"
fi
rm "$FORK/candle-core/untracked.txt"
echo "// local edit" >>"$FORK/candle-core/src/lib.rs"
status=0
out=$("$REPO/tools/ci/vendor-fork.sh" "$FORK" third-party/dirty 2>&1) || status=$?
if [ "$status" = 1 ] && [ ! -e "$REPO/third-party/dirty" ] && case "$out" in *"local changes"*) true ;; *) false ;; esac; then
  ok "a fork with local changes is refused before anything is written"
else
  bad "a fork with local changes: status $status, $out"
fi
git -C "$FORK" checkout -q -- candle-core/src/lib.rs

# --- the fork is only read: not even the refresh of its index that `git status` writes (the stat data of a
# file that was touched). The control shows that this test can tell: a plain `git status` does write it.
index_sum() { shasum -a 256 "$(git -C "$FORK" rev-parse --absolute-git-dir)/index" | cut -d' ' -f1; }
touch -t 202001010000 "$FORK/candle-core/src/lib.rs"
before=$(index_sum)
GIT_OPTIONAL_LOCKS=1 git -C "$FORK" status --porcelain >/dev/null
if [ "$(index_sum)" != "$before" ]; then
  ok "control: a plain git status refreshes the index of the fork"
else
  bad "control: git status did not write the index (the next case proves nothing)"
fi
touch -t 202001020000 "$FORK/candle-core/src/lib.rs"
before=$(index_sum)
"$REPO/tools/ci/vendor-fork.sh" "$FORK" third-party/readonly >/dev/null 2>&1 || bad "the copy failed"
if [ "$(index_sum)" = "$before" ]; then ok "the index of the fork is not written"; else bad "the script wrote the index of the fork"; fi

# --- the files that name Apple Inc. are listed in PROVENANCE.md: none in the stand-in so far, then one
if grep -q '^\* (none)$' "$REPO/vendor/candle/PROVENANCE.md"; then ok "PROVENANCE.md says that no file names Apple Inc."; else bad "PROVENANCE.md: no '(none)' line"; fi
mkdir -p "$FORK/candle-metal-kernels/src/metal_src"
printf '// ported from MLX, Copyright 2024 Apple Inc.\n' >"$FORK/candle-metal-kernels/src/metal_src/ported.metal"
git -C "$FORK" add -A
git -C "$FORK" -c user.name=test -c user.email=test@test commit -q -m "a ported kernel"
"$REPO/tools/ci/vendor-fork.sh" "$FORK" third-party/apple >/dev/null 2>&1 || bad "the copy with an Apple file failed"
# shellcheck disable=SC2016  # the backticks are markdown
if grep -qF '* `candle-metal-kernels/src/metal_src/ported.metal`' "$REPO/third-party/apple/PROVENANCE.md" &&
  ! grep -q '(none)' "$REPO/third-party/apple/PROVENANCE.md"; then
  ok "PROVENANCE.md lists the files that name Apple Inc."
else
  bad "PROVENANCE.md does not list the ported kernel"
fi

[ "$fail" = 0 ] && echo "vendor-fork-test: all cases passed"
exit "$fail"
