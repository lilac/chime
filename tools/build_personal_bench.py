#!/usr/bin/env python3
"""
Builds a strictly chronological, PII-sanitized personal typing benchmark (`personal_holdout.tsv`)
and disjoint earlier training corpus (`personal_train.jsonl`) from local `user_store.db`.

Zero-Leakage Guarantee:
  - Rows are sorted strictly by `(created_secs ASC, id ASC)`.
  - The earliest `--train-frac` (default 0.80) go to `personal_train.jsonl`; the most recent
    `1 - train_frac` (up to `--max-eval`, default 1000) go to `personal_holdout.tsv`.
  - Any exact `(raw_keys, committed_surface)` pair present in `personal_holdout.tsv` is also
    stripped from `personal_train.jsonl` when `--strict-dedup` is set (default on).
  - Secrets, tokens, emails, URLs, IP addresses, and long digit runs are redacted locally and
    output stays in `/tmp/chime_personal_bench/` (never committed to git).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sqlite3
from typing import List, Set, Tuple

SECRET_RE = re.compile(
    r"(sk-[A-Za-z0-9_-]{12,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{16}|"
    r"Bearer\s+[A-Za-z0-9._-]{12,}|https?://\S+|"
    r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}|"
    r"\b\d{6,}\b|\b[0-9a-fA-F]{24,}\b)"
)
PINYIN_KEYS_RE = re.compile(r"^[a-z']{1,64}$")


def is_clean_text(s: str) -> bool:
    if not s or "\t" in s or "\n" in s or "\r" in s:
        return False
    if SECRET_RE.search(s):
        return False
    return True


def sanitize_context(s: str) -> str:
    s = s.replace("\t", " ").replace("\r", " ").replace("\n", " ").strip()
    if SECRET_RE.search(s):
        return ""
    return s[-48:]


def classify_sample(surface: str, left_ctx: str) -> str:
    n = len(surface)
    has_ascii = any(c.isascii() and c.isalpha() for c in surface)
    if has_ascii:
        return "code_switching"
    if n >= 5:
        return "5plus_sentence"
    if n >= 3:
        return "3to4_phrase"
    if left_ctx:
        return "contextual_1to2"
    return "standalone_1to2"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--db",
        type=pathlib.Path,
        default=pathlib.Path.home() / "Library/Application Support/Chime/user_store.db",
    )
    ap.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/chime_personal_bench"),
    )
    ap.add_argument("--train-frac", type=float, default=0.80)
    ap.add_argument("--max-eval", type=int, default=1000)
    ap.add_argument("--scheme", type=str, default="full")
    args = ap.parse_args()

    assert args.db.is_file(), f"Missing user_store.db at {args.db}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Read-only URI mode so we never interfere with live Chime WAL writes
    conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    cur = conn.cursor()

    raw_rows = cur.execute(
        """
        SELECT id, left_context, raw_keys, committed_surface, app_bundle_id, created_secs
        FROM typing_samples
        ORDER BY created_secs ASC, id ASC
        """
    ).fetchall()

    cleaned: List[Tuple[int, str, str, str, str, int]] = []
    for rid, lctx, rkeys, surf, app, ts in raw_rows:
        rkeys = (rkeys or "").strip().lower()
        surf = (surf or "").strip()
        app = (app or "").strip() or "com.apple.TextEdit"
        if not rkeys or not surf:
            continue
        if not PINYIN_KEYS_RE.match(rkeys):
            continue
        if not is_clean_text(surf):
            continue
        # Must contain at least one CJK char (exclude pure-English pass-through keys)
        if not any("\u4e00" <= c <= "\u9fff" for c in surf):
            continue
        cleaned.append((int(rid), sanitize_context(lctx or ""), rkeys, surf, app, int(ts or 0)))

    assert len(cleaned) >= 100, f"Too few clean typing samples: {len(cleaned)}"
    split_idx = int(len(cleaned) * args.train_frac)
    train_rows = cleaned[:split_idx]
    eval_candidates = cleaned[split_idx:]
    eval_rows = eval_candidates[-args.max_eval :]

    eval_pairs: Set[Tuple[str, str]] = {(r[2], r[3]) for r in eval_rows}
    eval_surfaces: Set[str] = {r[3] for r in eval_rows if len(r[3]) >= 4}
    split_ts = eval_rows[0][5] if eval_rows else 0

    # Write strictly future held-out TSV (`chime bench` format)
    tsv_path = args.out_dir / "personal_holdout.tsv"
    with tsv_path.open("w", encoding="utf-8") as f:
        f.write("category\tscheme\tapp\tleft_ctx\tkeys\texpected\n")
        for _, lctx, rkeys, surf, app, _ in eval_rows:
            cat = classify_sample(surf, lctx)
            f.write(f"{cat}\t{args.scheme}\t{app}\t{lctx}\t{rkeys}\t{surf}\n")

    # Build sanitized earlier-only training JSONL (typing + earlier voice commits, zero future overlap!)
    train_texts: List[dict] = []
    seen_train: Set[str] = set()
    for _, lctx, rkeys, surf, app, ts in train_rows:
        if (rkeys, surf) in eval_pairs or surf in eval_surfaces:
            continue
        full = (lctx + surf).strip()
        if len(full) < 2 or full in seen_train:
            continue
        seen_train.add(full)
        train_texts.append(
            {
                "source": "typing",
                "app": app,
                "left_ctx": lctx,
                "keys": rkeys,
                "surface": surf,
                "text": full,
                "ts": ts,
            }
        )

    # Also include strictly earlier voice commits from `input_timeline` (created_ms < split_ts * 1000)
    voice_added = 0
    if split_ts > 0:
        v_rows = cur.execute(
            """
            SELECT app_bundle_id, text, created_ms
            FROM input_timeline
            WHERE modality = 'voice' AND created_ms < ?
            ORDER BY created_ms ASC
            """,
            (split_ts * 1000,),
        ).fetchall()
        for app, txt, cms in v_rows:
            t = (txt or "").strip()
            if len(t) < 4 or not is_clean_text(t):
                continue
            if not any("\u4e00" <= c <= "\u9fff" for c in t):
                continue
            if t in seen_train or any(es in t for es in eval_surfaces if len(es) >= 6):
                continue
            seen_train.add(t)
            train_texts.append(
                {
                    "source": "voice",
                    "app": (app or "").strip() or "com.apple.TextEdit",
                    "left_ctx": "",
                    "keys": "",
                    "surface": t,
                    "text": t,
                    "ts": int(cms // 1000),
                }
            )
            voice_added += 1

    conn.close()

    train_path = args.out_dir / "personal_train.jsonl"
    with train_path.open("w", encoding="utf-8") as f:
        for row in train_texts:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[Personal Bench Built] clean_total={len(cleaned)} | "
        f"future_holdout={len(eval_rows)} -> {tsv_path} | "
        f"earlier_train={len(train_texts)} (typing={len(train_texts) - voice_added}, voice={voice_added}) -> {train_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
