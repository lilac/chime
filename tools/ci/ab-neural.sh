#!/usr/bin/env bash
# Product-level A/B of the two neural engines in ONE binary: MLX against candle on the same data.
#
#   usage: tools/ci/ab-neural.sh --dict core.imedict --neural MODEL_DIR [--suite benchmarks/X.tsv]
#                                [--beam-width 8] [--out DIR] [--backends "mlx candle"]
#
# Builds `chime` with both engines (`--features candle` on top of the default MLX build), runs
# `chime bench --route-a --dump-cands` once per backend on the suite and judges the LAST backend's
# per-query Top-5 against the FIRST one's with `chime-parity` (per-candidate score tolerance, Top-1 and
# Top-5 rules, Acc@1 / Hit@3 / MRR within 0.3 points; see crates/golden/src/parity.rs). The default
# suite is the 60-query contextual_open_suite; pass a bigger one (dev_suite, test_holdout) for the full
# gate. Needs an Apple Silicon Mac (the MLX leg). The candle leg alone also runs on Linux:
# `--backends candle` skips the judge and only dumps the candidates.
#
# This is a numerics A/B, not a timing run: it never takes a benchmark lock and its latency lines mean
# nothing. Exit status 0 only when the judge passes.
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)
DICT="" NEURAL="" SUITE="$ROOT/benchmarks/contextual_open_suite.tsv" BEAM=8 OUT="" BACKENDS="mlx candle"
while [ $# -gt 0 ]; do
  case "$1" in
    --dict) DICT=$2; shift 2 ;;
    --neural) NEURAL=$2; shift 2 ;;
    --suite) SUITE=$2; shift 2 ;;
    --beam-width) BEAM=$2; shift 2 ;;
    --out) OUT=$2; shift 2 ;;
    --backends) BACKENDS=$2; shift 2 ;;
    -h | --help) sed -n '2,17p' "$0"; exit 0 ;;
    *) echo "ab-neural: unknown option $1 (see --help)" >&2; exit 2 ;;
  esac
done
[ -f "$DICT" ] || { echo "ab-neural: --dict must name a compiled core.imedict" >&2; exit 2; }
[ -f "$NEURAL/model.safetensors" ] || { echo "ab-neural: --neural must name a model directory (model.safetensors)" >&2; exit 2; }
[ -f "$SUITE" ] || { echo "ab-neural: suite $SUITE not found" >&2; exit 2; }
OUT=${OUT:-$(mktemp -d "${TMPDIR:-/tmp}/chime-ab-neural.XXXXXX")}
mkdir -p "$OUT"
cd "$ROOT" || exit 2

# MLX needs the metallib directory at build and run time; candle needs nothing.
if [ "$(uname -s)" = Darwin ]; then
  export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-14.0} CMAKE_OSX_DEPLOYMENT_TARGET=${CMAKE_OSX_DEPLOYMENT_TARGET:-14.0}
  export MLX_RS_METAL_PATH=${MLX_RS_METAL_PATH:-${TMPDIR:-/tmp}/chime-mlx-metallib}
  mkdir -p "$MLX_RS_METAL_PATH"
fi

TARGET_DIR=$(cargo metadata --format-version 1 --no-deps | python3 -c 'import json,sys; print(json.load(sys.stdin)["target_directory"])')
case " $BACKENDS " in
  *" mlx "*" candle "* | *" candle "*" mlx "*) FEATURES=(--features candle) ;;                    # both engines
  *" candle "*) FEATURES=(--no-default-features --features candle) ;;                             # candle only
  *) FEATURES=() ;;                                                                                # mlx only
esac
echo "### building chime ($BACKENDS) and chime-parity"
cargo build --release -p chime-cli ${FEATURES[@]+"${FEATURES[@]}"} || exit 1
cargo build --release -p chime-golden --bin chime-parity || exit 1
BIN=$TARGET_DIR/release/chime
PARITY=$TARGET_DIR/release/chime-parity

first="" last=""
for b in $BACKENDS; do
  echo "### chime bench --backend $b on $(basename "$SUITE")"
  "$BIN" bench "$SUITE" --route-a --beam-width "$BEAM" --dict "$DICT" --neural "$NEURAL" \
    --backend "$b" --dump-cands "$OUT/$b.jsonl" > "$OUT/$b.txt" 2>&1 || { echo "ab-neural: bench --backend $b failed:"; tail -5 "$OUT/$b.txt"; exit 1; }
  grep -E 'Overall Hits|TOTAL / OVERALL' "$OUT/$b.txt" | sed "s/^/  [$b] /"
  [ -n "$first" ] || first=$b
  last=$b
done

if [ "$first" = "$last" ]; then
  echo "ab-neural: one backend only ($first): candidates dumped to $OUT/$first.jsonl, nothing to judge"
  exit 0
fi
echo "### chime-parity: $last against $first"
"$PARITY" --reference "$OUT/$first.jsonl" --vocab "$NEURAL" "$OUT/$last.jsonl" | tee "$OUT/parity.txt" | tail -25
rc=${PIPESTATUS[0]}
if [ "$rc" = 0 ]; then echo "NEURAL A/B: $last reproduces $first (logs in $OUT)"; else echo "NEURAL A/B: DIFFERENCES (logs in $OUT)"; fi
exit "$rc"
