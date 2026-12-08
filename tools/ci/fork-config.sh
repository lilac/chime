#!/usr/bin/env bash
# Point this checkout at a clone of the candle fork instead of the vendored copy, or say which fork it consumes.
#
#   usage: tools/ci/fork-config.sh <path-to-candle-fork-checkout> [--force]   write .cargo/config.local.toml
#          tools/ci/fork-config.sh --optimize-dependencies [--force]          write it with the optimized dependencies only
#          tools/ci/fork-config.sh --check                                    which fork does cargo consume? (exit 0 or 1)
#
# The candle backend (crates/candle, the `candle` features of the engine crates) needs APIs that the
# crates.io release of candle does not have: `candle_nn::affine` (MLX-affine quantized matrices), the
# ragged attention, `rope_rows`, the neural-accelerator kernels. This repository VENDORS the fork:
# `vendor/candle` (tools/ci/vendor-fork.sh replaces it, vendor/candle/PROVENANCE.md names the commit) and a
# tracked `[patch.crates-io]` of relative paths in the root Cargo.toml, so a clean checkout needs nothing from
# this script: `cargo test --workspace --all-features` and `make BACKEND=candle <target>` work as they are.
#
# This script is for a checkout that works on the fork itself, in a clone of its own. It writes
# `.cargo/config.local.toml`, which `.cargo/config.toml` includes when it exists and whose `[patch.crates-io]`
# takes precedence over the tracked one: the three crates then come from the clone (all three, from one
# checkout: they depend on each other by path). `rm .cargo/config.local.toml` goes back to the vendored copy.
# That file is NOT tracked (it names a path of this machine): never commit it. The lock names no path, so
# `Cargo.lock` stays as committed while the clone has the dependencies of the vendored copy; one that has
# others makes cargo rewrite it, and that lock is not to be committed either (`git checkout Cargo.lock`).
# Fork changes are made in the fork and the copy is replaced when they are done: never edit vendor/candle.
#
# `--optimize-dependencies` writes the file with the optimization of the dependencies and no patch (a checkout
# that keeps the vendored copy): what a build on aarch64 Linux needs in the debug profile (gemm-common
# fails to assemble there unoptimized: "instruction requires: fullfp16"), and what makes candle's CPU kernels
# fast enough for the kit's tests. The CI job on an arm64 runner (.github/workflows/portable.yml) runs it.
#
# `--check` says which copy cargo takes the candle crates from: the vendored one, a checkout of the fork
# somewhere else, or (status 1) the crates.io release, which the kit cannot be built with: the root
# Cargo.toml has lost the `[patch.crates-io]` paths into vendor/candle (`git checkout Cargo.toml Cargo.lock`).
# It never writes: cargo runs with `--locked`, so a Cargo.lock that is not what cargo resolves from the
# manifests (the `[patch.crates-io]` lines gone from the root manifest, a manifest changed without `cargo
# update --workspace`, a new snapshot of vendor/candle with other dependencies) is reported as it is, with
# cargo's own words and status 1, and left as it was (without `--locked` cargo rewrites it and the check
# would have changed the file that it complains about). It asks `cargo metadata`: offline first, then
# online for the packages that the cargo home lacks.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd -P)
CONFIG="$ROOT/.cargo/config.local.toml"
VENDORED="$ROOT/vendor/candle"

usage() {
  sed -n '2,/^set -u/p' "$0" | sed -e '/^set -u/d' -e 's/^# \{0,1\}//' >&2
  exit 2
}

# Where does cargo take candle-nn from? The first line says: "registry", "vendored", "path:<dir>", "git",
# "stale" (cargo would have to rewrite Cargo.lock to answer) or "none"; for the last two the lines after it are
# what cargo said (stderr). `--locked`: this is a question, not an edit, and cargo rewrites the lock whenever
# it disagrees with the manifests (the `[patch.crates-io]` lines gone from the root manifest are such a case).
candle_nn_source() {
  local meta src dir err
  err=$(mktemp "${TMPDIR:-/tmp}/fork-config.XXXXXX") || {
    echo none
    echo "mktemp failed in ${TMPDIR:-/tmp}"
    return
  }
  if ! meta=$(cd "$ROOT" && cargo metadata --format-version 1 --offline --locked 2>"$err"); then
    # a stale lock is stale online too: no reason to go to the network for it
    if ! grep -q -e '--locked was passed' "$err"; then
      meta=$(cd "$ROOT" && cargo metadata --format-version 1 --locked 2>"$err") || meta=""
    fi
  fi
  if [ -z "$meta" ]; then
    if grep -q -e '--locked was passed' "$err"; then echo stale; else echo none; fi
    head -n 12 "$err"
    rm -f "$err"
    return
  fi
  rm -f "$err"
  src=$(printf '%s' "$meta" | jq -r '[.packages[] | select(.name == "candle-nn") | (.source // "path")] | first // "none"') || src=none
  case "$src" in
    registry*) echo registry ;;
    git*) echo git ;;
    path)
      dir=$(printf '%s' "$meta" | jq -r '[.packages[] | select(.name == "candle-nn") | .manifest_path] | first | sub("/Cargo.toml$"; "")') || dir=""
      if [ "$dir" = "$VENDORED/candle-nn" ]; then echo vendored; else echo "path:$dir"; fi
      ;;
    *) echo none ;;
  esac
}

# Status 0: said which copy cargo takes (vendored, a checkout of the fork, git); 1: the crates.io release, or cargo
# could not say; 3: the lock is stale (nothing was written).
check() {
  local out source detail commit
  out=$(candle_nn_source)
  source=${out%%$'\n'*}
  detail=""
  case "$out" in *$'\n'*) detail=${out#*$'\n'} ;; esac
  case "$source" in
    vendored)
      # shellcheck disable=SC2016  # the backticks are markdown in PROVENANCE.md
      commit=$(sed -n 's/^| fork commit | `\([0-9a-f]*\)` |$/\1/p' "$VENDORED/PROVENANCE.md" 2>/dev/null | head -n 1)
      echo "fork-config: cargo takes the candle crates from the vendored copy (vendor/candle, fork commit ${commit:-unknown})"
      ;;
    path:*)
      echo "fork-config: cargo takes the candle crates from ${source#path:}, a checkout of the fork (the patch of a cargo configuration, normally $CONFIG; \`rm\` it to go back to the vendored copy)"
      ;;
    git)
      echo "fork-config: cargo takes the candle crates from a git dependency (not the vendored copy)"
      ;;
    registry)
      cat >&2 <<EOF
candle backend: this checkout resolves candle-nn from crates.io, and the kit needs the candle fork
(candle_nn::affine, the ragged attention, rope_rows, ...: not in the crates.io release).
The repository vendors the fork (vendor/candle) and patches crates.io with it in the root Cargo.toml:
that [patch.crates-io] is gone or does not apply. Restore it with \`git checkout Cargo.toml Cargo.lock\`
(crates/candle/README.md has the details). Without it \`cargo\` fails in chime-candle with unresolved
imports or missing methods.
EOF
      return 1
      ;;
    stale)
      {
        echo "candle backend: Cargo.lock is not what cargo resolves from the manifests and the patches of this checkout, so"
        echo "cargo would have to rewrite it to say where candle-nn comes from. A check does not: Cargo.lock was left as it is."
        echo "Cargo said:"
        printf '%s\n' "$detail" | sed 's/^/  /'
        cat <<EOF
What it can mean, and the way back:
  * the [patch.crates-io] lines of the root Cargo.toml (the three candle crates, into vendor/candle) are gone or
    edited, so candle-nn would come from crates.io, which the kit cannot be built with:
    \`git checkout Cargo.toml Cargo.lock\`;
  * a manifest was changed on purpose, or the vendored copy was replaced: \`cargo update --workspace\`, and commit
    Cargo.lock together with the change;
  * .cargo/config.local.toml points at a fork that has other dependencies than the vendored copy: cargo rewrites
    the lock the next time it runs, and that lock is not to be committed (\`git checkout Cargo.lock\`).
EOF
      } >&2
      return 3
      ;;
    *)
      echo "candle backend: cannot tell where candle-nn comes from (cargo metadata failed in $ROOT)" >&2
      if [ -n "$detail" ]; then
        echo "Cargo said:" >&2
        printf '%s\n' "$detail" | sed 's/^/  /' >&2
      fi
      return 1
      ;;
  esac
}

# The settings of the dependencies' optimization, shared by both ways of writing the file.
profile_settings() {
  cat <<'EOF'
# Test speed, and what aarch64 Linux needs: optimize every dependency (candle's CPU kernels are very slow
# unoptimized, and gemm-common does not assemble there without it).
[profile.dev.package."*"]
opt-level = 3

# The kit's own tests loop over hundreds of millions of elements (real model packs).
[profile.dev.package.chime-candle]
opt-level = 3
EOF
}

# `write <fork or ""> <force 0|1>`: the patch only when a fork is given.
write() {
  local fork=$1 force=$2 member status
  if [ -n "$fork" ]; then
    fork=$(cd "$fork" 2>/dev/null && pwd -P) || {
      echo "fork-config: $1 is not a directory" >&2
      exit 2
    }
    for member in candle-core candle-nn candle-metal-kernels; do
      if [ ! -f "$fork/$member/Cargo.toml" ]; then
        echo "fork-config: $fork has no $member/Cargo.toml: not a checkout of the candle fork" >&2
        exit 2
      fi
    done
    if [ ! -f "$fork/candle-nn/src/affine/mod.rs" ]; then
      echo "fork-config: $fork/candle-nn has no src/affine: this is not the candle fork the kit needs (a checkout of huggingface/candle itself will not do)" >&2
      exit 2
    fi
  fi
  if [ -e "$CONFIG" ] && [ "$force" != 1 ]; then
    echo "fork-config: $CONFIG exists; it stays as it is (use --force to replace it, the old one goes to $CONFIG.bak)" >&2
    exit 1
  fi
  mkdir -p "$ROOT/.cargo"
  if [ -e "$CONFIG" ]; then cp "$CONFIG" "$CONFIG.bak"; fi
  if [ -n "$fork" ]; then
    {
      cat <<EOF
# UNTRACKED (listed in .gitignore): written by tools/ci/fork-config.sh. This checkout consumes the candle
# fork at the path below INSTEAD OF the vendored copy (vendor/candle); \`rm\` this file to go back to it.
# Never commit this file (it names a path of this machine), nor a Cargo.lock that cargo rewrote for a
# clone with other dependencies than the vendored copy (run \`git checkout Cargo.lock\` before a commit).
[patch.crates-io]
candle-core = { path = "$fork/candle-core" }
candle-nn = { path = "$fork/candle-nn" }
candle-metal-kernels = { path = "$fork/candle-metal-kernels" }

EOF
      profile_settings
    } >"$CONFIG"
    echo "fork-config: wrote $CONFIG (fork at $fork)"
    status=0
    check || status=$?
    case "$status" in
      0) echo "fork-config: cargo resolves the candle crates from the fork now" ;;
      3)
        # the config is fine; it is the lock that cargo has to rewrite (a fork with other dependencies does that)
        echo "fork-config: the config is written, but Cargo.lock is not what cargo resolves with it (see above): cargo rewrites it the next time it runs, and then --check tells which fork is taken" >&2
        ;;
      *)
        echo "fork-config: the config is written but cargo does not use it; check the paths above" >&2
        exit 1
        ;;
    esac
  else
    {
      cat <<EOF
# UNTRACKED (listed in .gitignore): written by tools/ci/fork-config.sh --optimize-dependencies. The
# vendored candle fork is consumed as it is (no patch here); this file only optimizes the dependencies.
EOF
      profile_settings
    } >"$CONFIG"
    echo "fork-config: wrote $CONFIG (the dependencies are optimized in the dev profile; the fork stays the vendored copy)"
  fi
}

force=0
for arg in "$@"; do
  [ "$arg" = --force ] && force=1
done
case "${1:-}" in
  "" | -h | --help) usage ;;
  --check) check || exit 1 ;;
  --optimize-dependencies) write "" "$force" ;;
  -*) usage ;;
  *) write "$1" "$force" ;;
esac
