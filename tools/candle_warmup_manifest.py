#!/usr/bin/env python3
"""Builds a warm-up manifest of the candle engines (`crates/candle/warmup/*.txt`) from recordings.

    tools/candle_warmup_manifest.py --on REC... --off REC... [--skip-on REC...] [--skip-off REC...] > manifest.txt
    tools/candle_warmup_manifest.py --self-test

A recording is the file that `CANDLE_METAL_RECORD_PIPELINES=<file>` makes a process write (one line
per pipeline it created: source, function, function constants, definitions, tab separated). The
manifest says which pipelines a GPU creates when it loads an engine (`chime_candle::device::prewarm`),
and a GPU has one of two kinds (see `crates/candle/warmup/README.md`):

* `--on`: recordings of runs on a GPU with the neural accelerators of the M5 (macOS 26.2 or later:
  the default on such a machine). They have the pipelines of the `*_nax` kernels.
* `--off`: recordings of the same workloads with `CANDLE_METAL_DISABLE_NAX=1`, which is what every
  other GPU does. They have the pipelines of the kernels that the accelerators replace.

The manifest has the pipelines of both sets in three parts: the lines both kinds of GPU create (first,
no marker), `# [nax]` for the ones only the accelerators' GPUs create and `# [legacy]` for the ones only
the other GPUs create. The parts are told apart by the comment lines, which the tools of the candle
fork read as comments.

Two more things are done to the recordings, which are never complete (the quantized matrix products
and the attention pick another kernel by the number of rows and by the alignment of the dimensions,
so a workload that was not recorded finds variants):

* the alignment variants of the dense matrix products (`Gemm`: function constants 200, 201 and 202,
  the dimensions M, N and K being multiples of the tile), of the tiled attention (`Sdpa` functions
  `steel_attention_*`: constants 200 and 201, the lengths of the queries and keys) and of the kernels
  of the neural accelerators (`AffineQuantizedNax` `affine_qmm_t_nax_*`: constants 5 and 6, whole row
  and column tiles; `GemmNax` `gemm_nax_*`: constants 0 and 1) are ENUMERATED: every
  combination is listed for every kernel that was recorded with one of them, because creating one
  costs about a millisecond from the precompiled library, and a missing one costs the first
  dictation that needs it;
* `--skip-on` / `--skip-off` name the recordings of another manifest that is warmed up first (the audio
  tower's, for the text decoder of the same engine): their pipelines are left out.
"""

import argparse
import itertools
import sys

HEADER = "# candle-metal pipelines v1"
NAX_MARKER = "# [nax]"
LEGACY_MARKER = "# [legacy]"

# (source, prefix of the function) -> the function constants that are alignments of the dimensions
ALIGNMENT_CONSTANTS = {
    ("Gemm", "gemm_"): (200, 201, 202),
    ("Sdpa", "steel_attention_"): (200, 201),
    # the kernels of the neural accelerators: whole row tiles and whole column tiles of the quantized
    # product (`2=h:..,3=b:bias,4=b:residual,5=b:aligned rows,6=b:aligned columns`), and the dense
    # product's aligned dimensions. A clip of 25 s or longer made an unlisted pipeline of the first.
    ("AffineQuantizedNax", "affine_qmm_t_nax_"): (5, 6),
    ("GemmNax", "gemm_nax_"): (0, 1),
}


def read(files):
    """The pipeline lines of the recordings (in the order of first appearance), without comments."""
    seen, lines = set(), []
    for name in files:
        with open(name, encoding="utf-8") as f:
            for raw in f:
                line = raw.rstrip("\n")
                if not line.strip() or line.startswith("#") or line in seen:
                    continue
                seen.add(line)
                lines.append(line)
    return lines


def alignment_variants(line):
    """`line` and the lines that differ only by an alignment constant (all combinations)."""
    fields = line.split("\t")
    if len(fields) < 3:
        return [line]
    source, function, constants = fields[0], fields[1], fields[2]
    wanted = next(
        (idx for (src, prefix), idx in ALIGNMENT_CONSTANTS.items() if source == src and function.startswith(prefix)),
        None,
    )
    if wanted is None:
        return [line]
    items = [c for c in constants.split(",") if c]
    present = {int(c.split("=")[0]): k for k, c in enumerate(items)}
    free = [i for i in wanted if i in present]
    if not free:
        return [line]
    out = []
    for combo in itertools.product(("b:0", "b:1"), repeat=len(free)):
        changed = list(items)
        for index, value in zip(free, combo):
            changed[present[index]] = f"{index}={value}"
        out.append("\t".join([source, function, ",".join(changed), *fields[3:]]))
    # the recorded line first, so the order of the recording is kept
    out.remove(line)
    return [line, *out]


def expand(lines):
    seen, out = set(), []
    for line in lines:
        for variant in alignment_variants(line):
            if variant not in seen:
                seen.add(variant)
                out.append(variant)
    return out


def manifest(on, off, skip_on=(), skip_off=()):
    """The text of the manifest of the recordings (lists of lines)."""
    # (the other manifest has its alignment variants enumerated too)
    skip_on, skip_off = set(expand(skip_on)), set(expand(skip_off))
    on = [line for line in expand(on) if line not in skip_on]
    off = [line for line in expand(off) if line not in skip_off]
    in_on, in_off = set(on), set(off)
    common = [line for line in on if line in in_off]
    nax = [line for line in on if line not in in_off]
    legacy = [line for line in off if line not in in_on]
    text = [HEADER, *common]
    if nax:
        text += [NAX_MARKER, *nax]
    if legacy:
        text += [LEGACY_MARKER, *legacy]
    return "\n".join(text) + "\n"


def self_test():
    gemm = "Gemm\tgemm_nn_f16_f16_32_32_16_2_2\t10=b:0,100=b:0,110=b:0,200=b:0,201=b:0,202=b:1,300=b:0\t"
    variants = alignment_variants(gemm)
    assert len(variants) == 8 and variants[0] == gemm and len(set(variants)) == 8, variants
    assert all(v.split("\t")[2].startswith("10=b:0,100=b:0,110=b:0,") and v.endswith(",300=b:0\t") for v in variants)
    attn = "Sdpa\tsteel_attention_float16_bq32_bk16_bd128_wm4_wn1_maskfloat16\t200=b:0,201=b:1,300=b:0,301=b:1"
    variants = alignment_variants(attn)
    assert len(variants) == 4 and variants[0] == attn, variants
    assert {v.split("\t")[2] for v in variants} == {
        f"200=b:{a},201=b:{b},300=b:0,301=b:1" for a in (0, 1) for b in (0, 1)
    }
    vector = "Sdpa\tsdpa_vector_float16_t_128\t20=b:0,22=b:0"
    assert alignment_variants(vector) == [vector]
    # the accelerators' kernels: the constants 5 and 6 of the quantized product, 0 and 1 of the dense
    nax_q = "AffineQuantizedNax\taffine_qmm_t_nax_32x64\t2=h:0,3=b:1,4=b:1,5=b:0,6=b:1\t#define AFFINE_BITS 4\n"
    variants = alignment_variants(nax_q)
    assert len(variants) == 4 and variants[0] == nax_q and len(set(variants)) == 4, variants
    assert {v.split("\t")[2] for v in variants} == {
        f"2=h:0,3=b:1,4=b:1,5=b:{a},6=b:{b}" for a in (0, 1) for b in (0, 1)
    }
    assert all(v.endswith("\t#define AFFINE_BITS 4\n") for v in variants)
    nax_g = "GemmNax\tgemm_nax_nt_64x32_w2x1\t0=b:0,1=b:1\t#define GEMM_T half\n"
    variants = alignment_variants(nax_g)
    assert len(variants) == 4 and variants[0] == nax_g, variants
    assert {v.split("\t")[2] for v in variants} == {f"0=b:{a},1=b:{b}" for a in (0, 1) for b in (0, 1)}
    # only the listed constants vary: the flags of the bias and of the residual stay as recorded
    assert all(v.split("\t")[2].startswith("2=h:0,3=b:1,4=b:1,") for v in alignment_variants(nax_q))
    plain = "Unary\tsilu_f16\t\t"
    assert alignment_variants(plain) == [plain]
    affine = "AffineQuantized\taffine_qmv_mma_wk8_tm2\t0=b:0\t#define AFFINE_BITS 4"
    assert alignment_variants(affine) == [affine]
    # parts: both kinds of GPU, only the accelerators, only the others; the recorded order is kept
    a, b, c, d = "Unary\ta\t\t", "Unary\tb\t\t", "GemmNax\tn\t\t", "AffineQuantized\tl\t\t"
    text = manifest([a, c, b], [b, d, a])
    assert text.splitlines() == [HEADER, a, b, NAX_MARKER, c, LEGACY_MARKER, d], text
    # nothing for the accelerators: no markers
    assert manifest([a, b], [b, a]).splitlines() == [HEADER, a, b]
    # the pipelines of another manifest are left out of the matching kind
    assert manifest([a, b], [a, b], skip_on=[a], skip_off=[a]).splitlines() == [HEADER, b]
    assert manifest([a, b], [a, b], skip_on=[a]).splitlines() == [HEADER, b, LEGACY_MARKER, a]
    # ... also the alignment variants of what is left out
    skipped = manifest([gemm], [gemm], skip_on=[gemm], skip_off=[gemm])
    assert skipped.splitlines() == [HEADER], skipped
    print("candle_warmup_manifest: self-test ok")


def main(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--on", nargs="+", default=[], metavar="REC", help="recordings with the accelerators")
    parser.add_argument("--off", nargs="+", default=[], metavar="REC", help="recordings with CANDLE_METAL_DISABLE_NAX=1")
    parser.add_argument("--skip-on", nargs="+", default=[], metavar="REC", help="pipelines to leave out (accelerators)")
    parser.add_argument("--skip-off", nargs="+", default=[], metavar="REC", help="pipelines to leave out (without)")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args(argv)
    if args.self_test:
        self_test()
        return 0
    if not args.on or not args.off:
        parser.error("both --on and --off recordings are needed")
    sys.stdout.write(manifest(read(args.on), read(args.off), read(args.skip_on), read(args.skip_off)))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
