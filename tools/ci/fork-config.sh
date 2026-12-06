#!/usr/bin/env bash
# Point this checkout at a local checkout of the candle fork, or check that it is pointed at one.
#
#   usage: tools/ci/fork-config.sh <path-to-candle-fork-checkout> [--force]   write .cargo/config.local.toml
#          tools/ci/fork-config.sh --check                                    is the fork consumed? (exit 0 or 1)
#
# The candle backend (crates/candle, the `candle` features of the engine crates) needs APIs that the
# crates.io release of candle does not have: `candle_nn::affine` (MLX-affine quantized matrices), the
# ragged attention, `rope_rows`, the neural-accelerator kernels. Until the fork is vendored or released,
# a checkout consumes it through `[patch.crates-io]` in `.cargo/config.local.toml`, which `.cargo/config.toml`
# includes when it exists. That file is NOT tracked (it names a path of this machine); this script writes
# it. Never commit it, and never commit a `Cargo.lock` that names the fork's path: cargo rewrites the lock
# while the patch is active, so run `git checkout Cargo.lock` before a commit.
#
# Without the fork the commands of the default (MLX) build still work: it resolves and compiles from a
# clean checkout, and the kit (`chime-candle`) is empty there (see crates/candle/README.md). Whatever
# turns the candle backend on needs the fork (the `candle` features of the engine crates stop with a
# message that names this script), and so do `--all-features` and `--all-targets` commands (`make lint`
# and `make test` of the MLX backend, `cargo test --workspace --all-features` of release.yml), which
# fail on a clean checkout.
#
# `make BACKEND=candle <target>` runs `--check` first, so that a missing fork is reported as what it is
# and not as the compile errors of the kit that follow.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
CONFIG="$ROOT/.cargo/config.local.toml"

usage() {
  sed -n '2,/^set -u/p' "$0" | sed -e '/^set -u/d' -e 's/^# \{0,1\}//' >&2
  exit 2
}

# Where does cargo take candle-nn from? "registry", "path" (the patch of a local checkout), "git" or "none".
candle_nn_source() {
  local meta src
  meta=$(cd "$ROOT" && cargo metadata --format-version 1 --offline 2>/dev/null) ||
    meta=$(cd "$ROOT" && cargo metadata --format-version 1 2>/dev/null) || {
    echo none
    return
  }
  src=$(printf '%s' "$meta" | jq -r '[.packages[] | select(.name == "candle-nn") | (.source // "path")] | first // "none"') || src=none
  case "$src" in
    registry*) echo registry ;;
    git*) echo git ;;
    path) echo path ;;
    *) echo none ;;
  esac
}

check() {
  case "$(candle_nn_source)" in
    path | git) return 0 ;;
    registry)
      cat >&2 <<EOF
candle backend: this checkout resolves candle-nn from crates.io, and the kit needs the candle fork
(candle_nn::affine, the ragged attention, rope_rows, ...: not in the crates.io release).
Point the checkout at a checkout of the fork once:

    tools/ci/fork-config.sh /path/to/candle-fork

(it writes .cargo/config.local.toml, which is not tracked; crates/candle/README.md has the details).
Without it \`cargo\` goes on to fail in chime-candle with unresolved imports or missing methods.
EOF
      return 1
      ;;
    *)
      echo "candle backend: cannot tell where candle-nn comes from (cargo metadata failed in $ROOT)" >&2
      return 1
      ;;
  esac
}

write() {
  local fork=$1 force=$2 member
  fork=$(cd "$fork" 2>/dev/null && pwd) || {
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
  if [ -e "$CONFIG" ] && [ "$force" != 1 ]; then
    echo "fork-config: $CONFIG exists; it stays as it is (use --force to replace it, the old one goes to $CONFIG.bak)" >&2
    exit 1
  fi
  mkdir -p "$ROOT/.cargo"
  if [ -e "$CONFIG" ]; then cp "$CONFIG" "$CONFIG.bak"; fi
  cat >"$CONFIG" <<EOF
# UNTRACKED (listed in .gitignore): written by tools/ci/fork-config.sh. This checkout consumes the candle
# fork at the path below. Never commit this file, nor a Cargo.lock that names these paths
# (run \`git checkout Cargo.lock\` before a commit).
[patch.crates-io]
candle-core = { path = "$fork/candle-core" }
candle-nn = { path = "$fork/candle-nn" }
candle-metal-kernels = { path = "$fork/candle-metal-kernels" }

# Test speed only: optimize every dependency (candle's CPU kernels are very slow unoptimized).
[profile.dev.package."*"]
opt-level = 3

# The kit's own tests loop over hundreds of millions of elements (real model packs).
[profile.dev.package.chime-candle]
opt-level = 3
EOF
  echo "fork-config: wrote $CONFIG (fork at $fork)"
  if check; then
    echo "fork-config: cargo resolves candle-nn from the fork now"
  else
    echo "fork-config: the config is written but cargo does not use it; check the paths above" >&2
    exit 1
  fi
}

case "${1:-}" in
  "" | -h | --help) usage ;;
  --check) check ;;
  -*) usage ;;
  *) write "$1" "$([ "${2:-}" = --force ] && echo 1 || echo 0)" ;;
esac
