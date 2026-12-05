#!/usr/bin/env bash
# Dependency-graph guard for the backend feature plan (MLX is Apple-only and opt-in, candle is portable).
#
#   usage: tools/ci/graph-guard.sh [WORKSPACE_ROOT]        (default: the repository this script lives in)
#          make graph-guard
#
# Resolution only: `cargo tree`, no compilation, seconds. Run it on every change to a Cargo.toml.
# Every row states whether `mlx-rs` and `candle-core` must be IN the dependency graph (P) or ABSENT (A)
# of one build selection; the Linux rows also assert that no Apple-only crate sneaks in. The exit status
# is 0 only if all 20 rows match, so a manifest edit that lets MLX leak into a candle-only graph (or the
# default macOS build lose it) fails here before any compiler runs.
#
# Notes:
#  * `cargo tree -i PKG` exits 0 with "nothing to print" for a package that is in the lockfile but filtered
#    out for the target, so presence is decided by NON-EMPTY stdout, never by the exit status.
#  * No network is needed once the registry cache is warm: `export CARGO_NET_OFFLINE=true` to forbid it.
#  * Needs only `cargo` on PATH (any toolchain that can read the workspace manifests, rust >= 1.100). It does
#    not need the Apple or Linux standard libraries: the targets are only names for `--target`.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=${1:-$(cd "$HERE/../.." && pwd)}
cd "$ROOT" || exit 2

APPLE=aarch64-apple-darwin
IOS=aarch64-apple-ios
LX=x86_64-unknown-linux-gnu
LA=aarch64-unknown-linux-gnu
fail=0

present() { # target pkg cargo-tree-args...  -> status 0 when pkg is in the graph
  local tgt=$1 pkg=$2 out
  shift 2
  out=$(cargo tree -e normal --target "$tgt" "$@" -i "$pkg" 2>/dev/null) && [ -n "$out" ]
}

row() { # label target mlx(P|A) candle(P|A) extra-absent-pkgs-csv|- cargo-tree-args...
  local label=$1 tgt=$2 want_mlx=$3 want_candle=$4 extra=$5 got_mlx got_candle bad="" p
  shift 5
  if present "$tgt" mlx-rs "$@"; then got_mlx=P; else got_mlx=A; fi
  if present "$tgt" candle-core "$@"; then got_candle=P; else got_candle=A; fi
  [ "$got_mlx" = "$want_mlx" ] || bad="$bad mlx-rs:$got_mlx(want $want_mlx)"
  [ "$got_candle" = "$want_candle" ] || bad="$bad candle-core:$got_candle(want $want_candle)"
  if [ "$extra" != "-" ]; then
    local IFS=,
    for p in $extra; do
      present "$tgt" "$p" "$@" && bad="$bad $p:present(want absent)"
    done
  fi
  if [ -z "$bad" ]; then
    printf 'ok    %-58s %-26s mlx:%s candle:%s\n' "$label" "$tgt" "$got_mlx" "$got_candle"
  else
    printf 'FAIL  %-58s %-26s%s\n' "$label" "$tgt" "$bad"
    fail=1
  fi
}

APPLE_ONLY=objc2,candle-metal-kernels,accelerate-src

row "macOS app default (today: MLX only)"                $APPLE P A - -p chime-ffi
row "macOS CLI default"                                  $APPLE P A - -p chime-cli
row "macOS CLI candle-only"                              $APPLE A P - -p chime-cli --no-default-features --features candle
row "macOS FFI candle-only, 3 engines"                   $APPLE A P - -p chime-ffi --no-default-features --features neural-candle,voice-candle,rewrite-candle
row "macOS neural candle-only"                           $APPLE A P - -p chime-neural --no-default-features --features candle
row "macOS voice candle-only"                            $APPLE A P - -p chime-voice --no-default-features --features candle
row "macOS rewrite candle-only"                          $APPLE A P - -p chime-rewrite --no-default-features --features candle
row "macOS core candle-only"                             $APPLE A P - -p chime-core --no-default-features --features backend-candle
row "macOS A/B (MLX + candle in one binary)"             $APPLE P P - -p chime-cli --features candle
row "no backend at all (shared logic + RefBackend)"      $APPLE A A - -p chime-neural --no-default-features
row "iOS IME xcframework (ios/Scripts/build_xcframework.sh)"   $IOS   A A - -p chime-ffi --no-default-features
row "iOS voice xcframework (ios/Scripts/build_xcframework.sh)" $IOS   P A - -p chime-ffi --no-default-features --features voice-mlx
for T in $LX $LA; do
  row "Linux workspace, no flags"                         "$T" A P $APPLE_ONLY --workspace
  row "Linux workspace --all-features"                    "$T" A P $APPLE_ONLY --workspace --all-features
  row "Linux CLI default (candle forced by target table)" "$T" A P $APPLE_ONLY -p chime-cli
  row "Linux FFI default"                                 "$T" A P $APPLE_ONLY -p chime-ffi
done

if [ "$fail" = 0 ]; then echo "GRAPH GUARD: all rows ok"; else echo "GRAPH GUARD: FAILED"; fi
exit "$fail"
