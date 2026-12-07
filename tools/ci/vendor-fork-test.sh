#!/usr/bin/env bash
# Tests of the destination guard of tools/ci/vendor-fork.sh (and that it still copies): no real fork and no
# network are needed. A scratch repository gets a copy of the script (so that its root is the scratch one), a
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

[ "$fail" = 0 ] && echo "vendor-fork-test: all cases passed"
exit "$fail"
