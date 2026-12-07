#!/usr/bin/env python3
"""Measure Chime multi-process RSS lifecycle on macOS (clade:RFC-64 M4.6).

Samples RSS (via `ps -axo pid,rss,args`) of the main `Chime` IMK host,
`--voice-worker`, and `--rewrite-worker` processes over a configurable duration
and emits peak, median, and final resident memory summaries (MiB) as JSON.

Usage:
  python3 tools/measure_rss_lifecycle.py --duration 75 --interval 1.0 --out /tmp/chime_rss.json
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from typing import Dict, List


def classify_process(args_line: str) -> str | None:
    if "--voice-worker" in args_line and "Chime" in args_line:
        return "voice_worker"
    if "--rewrite-worker" in args_line and "Chime" in args_line:
        return "rewrite_worker"
    if "/Chime.app/Contents/MacOS/Chime" in args_line or (
        "ChimeIME" in args_line and "measure_rss_lifecycle" not in args_line
    ):
        return "chime_host"
    return None


def sample_once() -> Dict[str, float]:
    out = subprocess.check_output(
        ["ps", "-axo", "pid=,rss=,args="], text=True, errors="replace"
    )
    totals_kb: Dict[str, float] = {
        "chime_host": 0.0,
        "voice_worker": 0.0,
        "rewrite_worker": 0.0,
    }
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        _pid_s, rss_s, cmd = parts
        role = classify_process(cmd)
        if role is None:
            continue
        try:
            totals_kb[role] += float(rss_s)
        except ValueError:
            continue
    return {k: round(v / 1024.0, 2) for k, v in totals_kb.items()}


def summarize(series: List[float]) -> Dict[str, float]:
    if not series:
        return {"min_mib": 0.0, "p50_mib": 0.0, "peak_mib": 0.0, "final_mib": 0.0}
    return {
        "min_mib": round(min(series), 2),
        "p50_mib": round(statistics.median(series), 2),
        "peak_mib": round(max(series), 2),
        "final_mib": round(series[-1], 2),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Sample Chime host + voice/rewrite worker RSS lifecycle (MiB)."
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=10.0,
        help="Total sampling window in seconds (default: 10.0; use 75+ for idle-trim lifecycle).",
    )
    parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Sampling interval in seconds (default: 1.0).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Optional JSON output path.",
    )
    args = parser.parse_args()

    samples: List[Dict[str, float]] = []
    start = time.monotonic()
    while True:
        now = time.monotonic() - start
        row = sample_once()
        row["t_sec"] = round(now, 2)
        row["total_mib"] = round(
            row["chime_host"] + row["voice_worker"] + row["rewrite_worker"], 2
        )
        samples.append(row)
        if now >= args.duration:
            break
        sleep_for = min(args.interval, max(0.0, args.duration - now))
        if sleep_for > 0:
            time.sleep(sleep_for)

    report = {
        "duration_sec": args.duration,
        "sample_count": len(samples),
        "summary": {
            "chime_host": summarize([s["chime_host"] for s in samples]),
            "voice_worker": summarize([s["voice_worker"] for s in samples]),
            "rewrite_worker": summarize([s["rewrite_worker"] for s in samples]),
            "total": summarize([s["total_mib"] for s in samples]),
        },
        "samples": samples,
    }
    encoded = json.dumps(report, indent=2)
    if args.out:
        with open(args.out, "w", encoding="utf-8") as fh:
            fh.write(encoded + "\n")
    print(json.dumps(report["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
