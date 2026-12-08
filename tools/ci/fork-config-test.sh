#!/usr/bin/env bash
# Tests of tools/ci/fork-config.sh: no real fork, no registry and no cargo run are needed. A scratch repository
# gets a copy of the script (so that its root is the scratch one) and a stand-in for `cargo` that prints the
# `cargo metadata` of each case (the candle-nn that cargo resolves comes from the vendored copy, from a checkout
# of the fork elsewhere, from the registry, from git, or not at all). The stand-in also keeps the one rule of
# cargo that `--check` has to respect: a resolution that differs from Cargo.lock REWRITES it unless `--locked`
# is given, in which case cargo refuses and says so. Every case that runs the script checks that the lock of
# the scratch repository is as it was.
#
#   usage: tools/ci/fork-config-test.sh        (exit 0: every case passed; needs jq, like the script)
set -euo pipefail

SRC=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
SCRATCH=$(mktemp -d)
trap 'rm -rf "$SCRATCH"' EXIT
REPO=$SCRATCH/repo
FORK=$SCRATCH/fork
SHIM=$SCRATCH/shim
mkdir -p "$REPO/tools/ci" "$REPO/vendor/candle" "$REPO/.cargo" "$FORK" "$SHIM"
cp "$SRC/fork-config.sh" "$REPO/tools/ci/fork-config.sh"
# shellcheck disable=SC2016  # the backticks are markdown
printf '# The candle fork, vendored\n\n| | |\n|---|---|\n| fork commit | `0123456789abcdef0123456789abcdef01234567` |\n' >"$REPO/vendor/candle/PROVENANCE.md"
echo "# tracked settings" >"$REPO/.cargo/config.toml"
REPO_REAL=$(cd "$REPO" && pwd -P)

# the stand-in for cargo: STUB_SOURCE says what `cargo metadata` reports for candle-nn; every call is recorded
CALLS=$SCRATCH/cargo.calls
LOCK=$REPO/Cargo.lock
printf '# the committed lock\n' >"$LOCK"
LOCK_SUM=$(shasum -a 256 "$LOCK" | cut -d' ' -f1)
cat >"$SHIM/cargo" <<'EOF'
#!/bin/sh
echo "$*" >>"$STUB_CALLS"
[ "$1" = metadata ] || exit 2
locked=no
for a in "$@"; do [ "$a" = --locked ] && locked=yes; done
case "$STUB_SOURCE" in
  fail)
    echo "error: package collision in the lockfile: packages candle-core v0.11.1 (/a) and candle-core v0.11.1 (/b) are different" >&2
    exit 101 ;;
  stale)
    # the manifests and the lock disagree (the [patch.crates-io] lines are gone, say): with --locked cargo refuses, without it
    # cargo rewrites the lock and resolves candle-nn from the registry
    if [ "$locked" = yes ]; then
      echo "error: cannot update the lock file $STUB_REPO/Cargo.lock because --locked was passed to prevent this" >&2
      echo "help: to generate the lock file without accessing the network, remove the --locked flag and use --offline instead." >&2
      exit 101
    fi
    echo "# rewritten by cargo" >>"$STUB_REPO/Cargo.lock"
    echo '{"packages":[{"name":"candle-nn","source":"registry+https://github.com/rust-lang/crates.io-index","manifest_path":"/registry/candle-nn/Cargo.toml"}]}' ;;
  vendored) echo '{"packages":[{"name":"candle-nn","source":null,"manifest_path":"'"$STUB_REPO"'/vendor/candle/candle-nn/Cargo.toml"}]}' ;;
  external) echo '{"packages":[{"name":"candle-nn","source":null,"manifest_path":"/elsewhere/fork/candle-nn/Cargo.toml"}]}' ;;
  registry) echo '{"packages":[{"name":"candle-nn","source":"registry+https://github.com/rust-lang/crates.io-index","manifest_path":"/registry/candle-nn/Cargo.toml"}]}' ;;
  git) echo '{"packages":[{"name":"candle-nn","source":"git+https://example.invalid/candle#abc","manifest_path":"/git/candle-nn/Cargo.toml"}]}' ;;
  none) echo '{"packages":[{"name":"other","source":null,"manifest_path":"/x/Cargo.toml"}]}' ;;
esac
EOF
chmod +x "$SHIM/cargo"

# a stand-in checkout of the fork: the three crates and the file that tells the fork from stock candle
for crate in candle-core candle-nn candle-metal-kernels; do
  mkdir -p "$FORK/$crate"
  echo "[package]" >"$FORK/$crate/Cargo.toml"
done
mkdir -p "$FORK/candle-nn/src/affine"
echo "// affine" >"$FORK/candle-nn/src/affine/mod.rs"

fail=0
ok() { echo "ok:   $1"; }
bad() {
  echo "FAIL: $1" >&2
  fail=1
}
run() { # source, then the arguments of the script; sets $status and $out
  local source=$1
  shift
  status=0
  : >"$CALLS"
  out=$(PATH="$SHIM:$PATH" STUB_SOURCE=$source STUB_CALLS=$CALLS STUB_REPO=$REPO_REAL "$REPO/tools/ci/fork-config.sh" "$@" 2>&1) || status=$?
}
lock_untouched() { [ "$(shasum -a 256 "$LOCK" | cut -d' ' -f1)" = "$LOCK_SUM" ]; }
expect() { # name, status, text that the output must contain
  if [ "$status" = "$2" ] && case "$out" in *"$3"*) true ;; *) false ;; esac; then ok "$1"; else bad "$1: status $status (want $2), output: $out"; fi
}

run vendored --check
expect "--check: the vendored copy (and the commit of PROVENANCE.md)" 0 "vendored copy (vendor/candle, fork commit 0123456789abcdef0123456789abcdef01234567)"
run external --check
expect "--check: a checkout of the fork elsewhere" 0 "/elsewhere/fork/candle-nn, a checkout of the fork"
run git --check
expect "--check: a git dependency" 0 "git dependency"
run registry --check
expect "--check: the crates.io release stops with the way back" 1 "git checkout Cargo.toml Cargo.lock"
run none --check
expect "--check: no candle-nn at all" 1 "cannot tell where candle-nn comes from"
run fail --check
expect "--check: cargo metadata fails" 1 "cannot tell where candle-nn comes from"
expect "--check: cargo metadata fails, and cargo's own words are shown" 1 "package collision in the lockfile"

# --check is a question and never an edit: it runs cargo with --locked, so a lock that cargo would have to rewrite
# (here: the state with the [patch.crates-io] lines gone) is reported as it is and left as it was
run stale --check
expect "--check: a lock that cargo would have to rewrite is reported, with cargo's words" 1 "cannot update the lock file"
expect "--check: ... says that nothing was written" 1 "Cargo.lock was left as it is"
expect "--check: ... says the way back" 1 "git checkout Cargo.toml Cargo.lock"
expect "--check: ... and the other ways it can happen" 1 "cargo update --workspace"
if lock_untouched; then ok "--check: Cargo.lock is as it was after the stale-lock check"; else bad "--check rewrote Cargo.lock: $(cat "$LOCK")"; fi
if [ "$(wc -l <"$CALLS" | tr -d ' ')" = 1 ]; then ok "--check: a stale lock does not go to the network (one offline call)"; else bad "--check asked cargo $(wc -l <"$CALLS" | tr -d ' ') times: $(cat "$CALLS")"; fi
for source in vendored external registry git none fail stale; do
  run $source --check
  if lock_untouched && ! grep -v -e '--locked' "$CALLS" | grep -q .; then
    ok "--check ($source): every cargo call says --locked and Cargo.lock is untouched"
  else
    bad "--check ($source): Cargo.lock changed or a cargo call lacks --locked: $(cat "$CALLS")"
    printf '%s\n' "# the committed lock" >"$LOCK"
  fi
done

# writing the patch: refusals first (nothing is written), then the file
run vendored "$SCRATCH/not-a-directory"
expect "a directory that does not exist" 2 "is not a directory"
run vendored "$SCRATCH"
expect "a directory that is not a fork" 2 "not a checkout of the candle fork"
mkdir -p "$SCRATCH/stock/candle-core" "$SCRATCH/stock/candle-nn/src" "$SCRATCH/stock/candle-metal-kernels"
for crate in candle-core candle-nn candle-metal-kernels; do echo "[package]" >"$SCRATCH/stock/$crate/Cargo.toml"; done
run vendored "$SCRATCH/stock"
expect "stock candle (no candle_nn::affine)" 2 "not the candle fork the kit needs"
if [ ! -e "$REPO/.cargo/config.local.toml" ]; then ok "nothing was written by the refusals"; else bad "a refusal wrote the config"; fi

run external "$FORK"
expect "a checkout of the fork is written and checked" 0 "cargo resolves the candle crates from the fork now"
config=$REPO/.cargo/config.local.toml
FORK_REAL=$(cd "$FORK" && pwd -P)
if [ -f "$config" ] && grep -qF "candle-core = { path = \"$FORK_REAL/candle-core\" }" "$config" &&
  grep -qF "candle-nn = { path = \"$FORK_REAL/candle-nn\" }" "$config" &&
  grep -qF "candle-metal-kernels = { path = \"$FORK_REAL/candle-metal-kernels\" }" "$config" &&
  grep -q '^\[profile.dev.package."\*"\]' "$config" && grep -q '^\[profile.dev.package.chime-candle\]' "$config"; then
  ok "the file has the three patches and the optimized dependencies"
else
  bad "the written config is wrong: $(cat "$config" 2>/dev/null)"
fi
run external "$FORK"
expect "an existing config stays as it is without --force" 1 "use --force"
echo "# my own line" >>"$config"
run external "$FORK" --force
expect "--force replaces it" 0 "wrote"
if grep -q "my own line" "$config.bak" && ! grep -q "my own line" "$config"; then ok "--force keeps the old file as .bak"; else bad "--force did not keep the old file"; fi

# a fork with other dependencies than the vendored copy: cargo has to rewrite the lock, which the check does not do
run stale "$FORK" --force
expect "a fork that needs another lock: the config is written, the lock is not rewritten by the script" 0 "the config is written, but Cargo.lock is not what cargo resolves with it"
if lock_untouched; then ok "writing the config leaves Cargo.lock as it was"; else bad "the script rewrote Cargo.lock"; fi

# the optimization alone: the vendored copy stays, no patch
rm -f "$config" "$config.bak"
run vendored --optimize-dependencies
expect "--optimize-dependencies writes the file" 0 "the fork stays the vendored copy"
if ! grep -q '^\[patch' "$config" && grep -q '^\[profile.dev.package."\*"\]' "$config" && grep -q "opt-level = 3" "$config"; then
  ok "--optimize-dependencies has the profile and no patch"
else
  bad "--optimize-dependencies wrote: $(cat "$config" 2>/dev/null)"
fi
run vendored --optimize-dependencies
expect "--optimize-dependencies does not replace a file without --force" 1 "use --force"

run vendored --no-such-option
expect "an unknown option prints the usage" 2 "usage: tools/ci/fork-config.sh"
run vendored --help
expect "--help prints the usage" 2 "--optimize-dependencies"

[ "$fail" = 0 ] && echo "fork-config-test: all cases passed"
exit "$fail"
