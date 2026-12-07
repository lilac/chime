#!/usr/bin/env python3
"""Constructs mid-sentence fragment-distribution distillation data matching real IME typing
statistics (`clade:RFC-64` M2.1).

Real typing distribution measured in RFC-64:
  - 28% 1-char commits
  - 55% 2-char commits
  - 12% 3-4-char phrases
  -  5% 5+-char clauses/sentences
  - ~89% with left context, ~11% standalone short fragments (eliminates the 6-point no-context
    1-2 char inversion vs pure lexicon!)

Input: JSONL or plain text corpus (one sentence per line, `{"text": "..."}` or raw UTF-8 line).
Output: JSONL records `{"left_ctx": "...", "target": "...", "stratum": "..."}` for downstream
GPU teacher distillation (`colt`).
"""
from __future__ import annotations

import argparse
import json
import pathlib
import random
from typing import Iterator, List


def iter_sentences(path: pathlib.Path) -> Iterator[str]:
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            if s.startswith("{"):
                try:
                    obj = json.loads(s)
                    s = (obj.get("text") or obj.get("surface") or "").strip()
                except json.JSONDecodeError:
                    pass
            if len(s) >= 2:
                yield s


def is_cjk(ch: str) -> bool:
    return "\u4e00" <= ch <= "\u9fff"


def sample_length(rng: random.Random) -> int:
    u = rng.random()
    if u < 0.28:
        return 1
    if u < 0.83:
        return 2
    if u < 0.95:
        return rng.choice([3, 4])
    return rng.randint(5, 10)


def slice_fragments(
    sentences: Iterator[str],
    max_records: int,
    standalone_prob: float = 0.15,
    seed: int = 20261206,
) -> List[dict]:
    rng = random.Random(seed)
    out: List[dict] = []
    for sent in sentences:
        cjk_positions = [i for i, c in enumerate(sent) if is_cjk(c)]
        if len(cjk_positions) < 2:
            continue
        target_len = sample_length(rng)
        if len(sent) < target_len:
            continue
        start_idx = rng.randint(0, max(0, len(sent) - target_len))
        target = sent[start_idx : start_idx + target_len].strip()
        if not target or not any(is_cjk(c) for c in target):
            continue
        if rng.random() < standalone_prob or start_idx == 0:
            left_ctx = ""
            stratum = f"standalone_{min(len(target), 5)}"
        else:
            left_ctx = sent[max(0, start_idx - 48) : start_idx]
            stratum = f"contextual_{min(len(target), 5)}"
        out.append({"left_ctx": left_ctx, "target": target, "stratum": stratum})
        if len(out) >= max_records:
            break
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--input", type=pathlib.Path, required=True)
    ap.add_argument("--output", type=pathlib.Path, required=True)
    ap.add_argument("--max-records", type=int, default=200_000)
    ap.add_argument("--standalone-prob", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    rows = slice_fragments(
        iter_sentences(args.input),
        max_records=args.max_records,
        standalone_prob=args.standalone_prob,
        seed=args.seed,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"Wrote {len(rows)} fragment-distribution records to {args.output}")


if __name__ == "__main__":
    main()
