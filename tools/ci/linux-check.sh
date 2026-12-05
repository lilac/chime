#!/usr/bin/env bash
# Type-check and lint the whole workspace for Linux x86_64 and aarch64, from any host (no Linux machine).
#
#   usage: tools/ci/linux-check.sh [WORKSPACE_ROOT]        (default: the repository this script lives in)
#          make linux-check
#
# What it proves: a plain `cargo check/clippy --workspace` for Linux resolves and compiles WITHOUT mlx-rs
# (MLX is Apple-only and structurally absent off Apple; the leaf crates force the candle engine there),
# also with `--all-features --all-targets`, for both architectures. `cargo check` compiles Rust only: it
# proves the cfg / feature gating and the type-checking of the Linux code paths, not linking or running.
# Linking needs a Linux linker and `libsqlite3-dev` (rusqlite has no `bundled` feature); the `linux` job of
# .github/workflows/portable.yml, and the container recipe in the header of that file, do build, link and
# run the tests.
# libsqlite3-sys falls back to a bare `-lsqlite3` for `check`, so this script needs no libsqlite3.
#
# Toolchain: `rustc` must carry the standard library of both Linux targets (rust-std).
#   * with rustup:      rustup target add x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu
#   * without rustup:   clone a toolchain prefix once, add the two official rust-std components to the
#                       clone and point LINUX_TOOLCHAIN at it (the original is never modified):
#         LINUX_TOOLCHAIN=$HOME/rust-linux-check
#         cp -Rc "$(dirname "$(dirname "$(command -v rustc)")")" "$LINUX_TOOLCHAIN"   # -c = APFS clone; use -R elsewhere
#         v=$(rustc --version | cut -d' ' -f2)
#         for t in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
#           curl -fLO "https://static.rust-lang.org/dist/rust-std-$v-$t.tar.xz" && tar xf "rust-std-$v-$t.tar.xz"
#           "rust-std-$v-$t/install.sh" --prefix="$LINUX_TOOLCHAIN" --disable-ldconfig
#         done
#         LINUX_TOOLCHAIN=$LINUX_TOOLCHAIN tools/ci/linux-check.sh
#
# Environment: LINUX_TOOLCHAIN (see above), CARGO_TARGET_DIR (default <root>/target/linux-check, kept apart
# from the host target dir so the check never waits for a host build), CARGO_NET_OFFLINE=true to forbid
# network access once the registry cache is warm, LINUX_CHECK_LOGS (default $TMPDIR/chime-linux-check) for
# the full cargo output of every step.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${1:-$(cd "$HERE/../.." && pwd)}
cd "$ROOT" || exit 2

if [ -n "${LINUX_TOOLCHAIN:-}" ]; then
  export PATH="$LINUX_TOOLCHAIN/bin:$PATH"
fi
export CARGO_TARGET_DIR=${CARGO_TARGET_DIR:-$ROOT/target/linux-check}
LOGS=${LINUX_CHECK_LOGS:-${TMPDIR:-/tmp}/chime-linux-check}
mkdir -p "$LOGS"

missing=0
for t in x86_64-unknown-linux-gnu aarch64-unknown-linux-gnu; do
  libdir=$(rustc --print target-libdir --target "$t" 2>/dev/null)
  if [ -z "$libdir" ] || [ ! -d "$libdir" ]; then
    echo "linux-check: rustc ($(command -v rustc)) has no standard library for $t" >&2
    missing=1
  fi
done
if [ "$missing" = 1 ]; then
  echo "linux-check: install the targets (rustup target add ...) or set LINUX_TOOLCHAIN; see the header of $0" >&2
  exit 2
fi

rc=0
step=0
run() { # cargo-args...
  step=$((step + 1))
  local log="$LOGS/step$step.log"
  echo "### cargo $*"
  nice -n 10 cargo "$@" > "$log" 2>&1
  local status=$?
  grep -E '^(warning: unused|error)|Finished|could not compile' "$log" | sort | uniq -c
  if [ "$status" != 0 ]; then
    rc=1
    echo "    FAILED (exit $status), full output: $log"
  fi
}

X=x86_64-unknown-linux-gnu
A=aarch64-unknown-linux-gnu
run check  --target "$X" --workspace
run check  --target "$X" --workspace --all-features --all-targets
run check  --target "$A" --workspace --all-targets
run clippy --target "$X" --workspace --lib --bins -- -D warnings
run clippy --target "$A" --workspace --lib --bins -- -D warnings

if [ "$rc" = 0 ]; then echo "LINUX CHECK: ok"; else echo "LINUX CHECK: FAILED"; fi
exit "$rc"
