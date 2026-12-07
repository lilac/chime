#!/usr/bin/env bash
# Vendor the candle fork into this repository: copy what cargo needs of a checkout of the fork (the three
# crates the candle backend consumes, with their licenses) and a minimal workspace manifest for them.
#
#   usage: tools/ci/vendor-fork.sh <path-to-candle-fork-checkout> [<dest> (default: vendor/candle)]
#
# The kit (crates/candle) and the engines need candle-core, candle-nn and candle-metal-kernels of the
# fork (candle_nn::affine, the ragged attention, the neural-accelerator kernels, ...: not in the crates.io
# release). Instead of every checkout pointing at a local clone (tools/ci/fork-config.sh), the repository
# can carry them: the root Cargo.toml has a tracked `[patch.crates-io]` with relative paths into <dest>
# and `[workspace] exclude = ["vendor/candle"]` (a path dependency inside the workspace directory would
# become a member of it, and the vendored crates inherit their manifests from the workspace of their own).
#
# What is copied (from the files git tracks in the fork, so that nothing of a build or a scratch run of the
# checkout ends up here):
#   * per crate: Cargo.toml, build.rs, README.md, LICENSE* and NAX_BOUNDS.md where they exist, src/, and the
#     directories that the manifest declares targets in ([[bench]], [[example]]: cargo refuses a manifest
#     whose declared target files are missing). Tests, test data, undeclared examples and the rest of the
#     fork (the other crates, the book, the wasm examples, ...) are left out;
#   * the fork's LICENSE-APACHE and LICENSE-MIT;
#   * Cargo.toml: a workspace of the three crates with the [workspace.package] of the fork and exactly the
#     [workspace.dependencies] that their manifests use;
#   * PROVENANCE.md: the commit of the fork this copy is, the upstream base, what is third-party and how to
#     update it.
# The copy is reproducible: the same checkout gives the same bytes. It refuses a checkout with local changes
# (the commit named in PROVENANCE.md must be the tree that is copied).
#
# The destination is replaced wholesale (`rm -rf`), so it is checked before anything is touched, and the
# script stops with status 2 and a message that names the rule when the destination
#   * is not strictly below the root of this repository (after `..` and symbolic links are resolved), or
#     is `/` or the home directory;
#   * exists and is a symbolic link or not a directory, or is a directory that is not named like the default
#     (`candle`);
#   * exists, is not empty and has no PROVENANCE.md of this script (what the script replaces is a vendored
#     copy of the fork, never another directory of the repository such as crates/candle).
# `tools/ci/vendor-fork-test.sh` tests the refusals (a scratch repository, a stand-in for `rm`).
set -euo pipefail

CRATES=(candle-core candle-nn candle-metal-kernels)
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
ROOT=$(cd "$HERE/../.." && pwd)

usage() {
  sed -n '2,/^set -euo/p' "$0" | sed -e '/^set -euo/d' -e 's/^# \{0,1\}//' >&2
  exit 2
}
[ $# -ge 1 ] && [ "$1" != -h ] && [ "$1" != --help ] || usage
FORK=$(cd "$1" 2>/dev/null && pwd) || {
  echo "vendor-fork: $1 is not a directory" >&2
  exit 2
}
DEFAULT_DEST=vendor/candle
DEST_ARG=${2:-$DEFAULT_DEST}
case "$DEST_ARG" in
  /*) DEST=$DEST_ARG ;;
  *) DEST=$ROOT/$DEST_ARG ;;
esac

# `$1` as an absolute path with `..` and symbolic links resolved (the path need not exist).
resolve() {
  python3 -c 'import os, sys; print(os.path.realpath(sys.argv[1]))' "$1"
}
refuse() {
  echo "vendor-fork: refusing to replace $DEST_ARG: $1" >&2
  exit 2
}
# Refuses a destination that `rm -rf` must not touch (see the header). Nothing has been touched yet.
check_dest() {
  local root real
  root=$(resolve "$ROOT")
  real=$(resolve "$DEST")
  if [ "$real" = / ]; then refuse "that is the root of the file system"; fi
  if [ -n "${HOME:-}" ] && [ "$real" = "$(resolve "$HOME")" ]; then refuse "that is the home directory"; fi
  case "$real" in
    "$root"/?*) ;;
    *) refuse "$real is not below the root of this repository ($root)" ;;
  esac
  if [ -L "$DEST" ]; then refuse "it is a symbolic link"; fi
  if [ -e "$DEST" ]; then
    [ -d "$DEST" ] || refuse "it exists and is not a directory"
    [ "$(basename "$real")" = "$(basename "$DEFAULT_DEST")" ] ||
      refuse "it exists and is not a directory named like the default ($(basename "$DEFAULT_DEST"))"
    if [ -n "$(ls -A "$DEST")" ] && ! grep -qs '^# The candle fork, vendored' "$DEST/PROVENANCE.md"; then
      refuse "it is not empty and is not a vendored copy (no PROVENANCE.md of this script)"
    fi
  fi
}
check_dest

for member in "${CRATES[@]}"; do
  [ -f "$FORK/$member/Cargo.toml" ] || {
    echo "vendor-fork: $FORK has no $member/Cargo.toml: not a checkout of the candle fork" >&2
    exit 2
  }
done
[ -f "$FORK/candle-nn/src/affine/mod.rs" ] || {
  echo "vendor-fork: $FORK/candle-nn has no src/affine: not the candle fork the kit needs" >&2
  exit 2
}
git -C "$FORK" rev-parse --git-dir >/dev/null 2>&1 || {
  echo "vendor-fork: $FORK is not a git checkout (the commit of the copy has to be known)" >&2
  exit 2
}
if [ -n "$(git -C "$FORK" status --porcelain --untracked-files=no -- "${CRATES[@]}" LICENSE-APACHE LICENSE-MIT Cargo.toml)" ]; then
  echo "vendor-fork: $FORK has local changes in what would be copied: commit them first (the copy is named by the commit)" >&2
  exit 1
fi
COMMIT=$(git -C "$FORK" rev-parse HEAD)
SUBJECT=$(git -C "$FORK" log -1 --format=%s)

rm -rf "$DEST"
mkdir -p "$DEST"

# The files of one crate: the manifest's own files, src/, and the target directories its manifest declares.
crate_files() {
  local crate=$1
  git -C "$FORK" ls-files -- "$crate" | while IFS= read -r f; do
    rel=${f#"$crate"/}
    case "$rel" in
      Cargo.toml | build.rs | README.md | LICENSE* | NAX_BOUNDS.md | src/*) echo "$f" ;;
      benches/*) if grep -q '^\[\[bench\]\]' "$FORK/$crate/Cargo.toml"; then echo "$f"; fi ;;
      examples/*) if grep -q '^\[\[example\]\]' "$FORK/$crate/Cargo.toml"; then echo "$f"; fi ;;
    esac
  done
}
for crate in "${CRATES[@]}"; do
  crate_files "$crate" | while IFS= read -r f; do
    mkdir -p "$DEST/$(dirname "$f")"
    git -C "$FORK" show "HEAD:$f" >"$DEST/$f"
  done
done
for f in LICENSE-APACHE LICENSE-MIT; do
  git -C "$FORK" show "HEAD:$f" >"$DEST/$f"
done

# The minimal workspace manifest: the [workspace.package] of the fork and the [workspace.dependencies]
# that the three manifests inherit (a `workspace = true` dependency of any table, optional or not).
python3 - "$FORK" "$DEST" "$COMMIT" "${CRATES[@]}" <<'PY'
import sys, tomllib

fork, dest, commit, *crates = sys.argv[1:]


def load(path):
    with open(path, "rb") as f:
        return tomllib.load(f)


root = load(f"{fork}/Cargo.toml")
wanted = set()


def collect(tables):
    for table in tables:
        for name, spec in table.items():
            if isinstance(spec, dict) and spec.get("workspace") is True:
                wanted.add(name)


for crate in crates:
    manifest = load(f"{fork}/{crate}/Cargo.toml")
    tables = [manifest.get(k, {}) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
    for target in manifest.get("target", {}).values():
        tables += [target.get(k, {}) for k in ("dependencies", "dev-dependencies", "build-dependencies")]
    collect(tables)

declared = root["workspace"]["dependencies"]
missing = sorted(wanted - set(declared))
if missing:
    sys.exit(f"vendor-fork: the fork's workspace does not declare {missing}")


def value(v):
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, str):
        return '"' + v.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(v, list):
        return "[" + ", ".join(value(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{ " + ", ".join(f"{k} = {value(x)}" for k, x in v.items()) + " }"
    raise TypeError(v)


out = [
    "# GENERATED by tools/ci/vendor-fork.sh: do not edit. A workspace of the three crates of the candle fork",
    f"# (commit {commit}) that the candle backend of Chime consumes; see PROVENANCE.md.",
    "[workspace]",
    "members = [" + ", ".join(f'"{c}"' for c in crates) + "]",
    'resolver = "2"',
    "",
    "[workspace.package]",
]
for key, v in root["workspace"]["package"].items():
    out.append(f"{key} = {value(v)}")
out += ["", "[workspace.dependencies]"]
for name in sorted(wanted | {c for c in crates if c in declared}):
    out.append(f"{name} = {value(declared[name])}")
with open(f"{dest}/Cargo.toml", "w", encoding="utf-8") as f:
    f.write("\n".join(out) + "\n")
PY

cat >"$DEST/PROVENANCE.md" <<EOF
# The candle fork, vendored

**Third-party code.** This directory is a copy of three crates of a fork of
[huggingface/candle](https://github.com/huggingface/candle) (MIT OR Apache-2.0: \`LICENSE-MIT\`,
\`LICENSE-APACHE\`; the Metal kernels that were ported from MLX keep the MIT notice of Apple Inc. in the
headers of their files). It is generated, not edited: change the fork and copy again.

| | |
|---|---|
| fork commit | \`$COMMIT\` |
| subject | $SUBJECT |
| crates | \`candle-core\`, \`candle-nn\`, \`candle-metal-kernels\` (the three that \`crates/candle\` consumes) |
| left out | tests and test data, undeclared examples, the other crates of the fork |

The root \`Cargo.toml\` consumes it through \`[patch.crates-io]\` with relative paths and excludes the
directory from the Chime workspace (the crates inherit their manifests from the workspace of
\`Cargo.toml\` here).

## Updating

\`\`\`sh
tools/ci/vendor-fork.sh /path/to/candle-fork        # a clean checkout of the commit to vendor
git add vendor/candle && git commit
\`\`\`

The script refuses a checkout with local changes and prints what it copied; the same commit always gives
the same bytes. The tests of the fork stay in the fork (\`cargo test\` there, with the candle workspace).
EOF
n=$(find "$DEST" -type f | wc -l | tr -d ' ')
size=$(du -sk "$DEST" | cut -f1)
echo "vendor-fork: copied $n files ($size KiB) of $COMMIT into $DEST"
