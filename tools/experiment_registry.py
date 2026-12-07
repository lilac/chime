#!/usr/bin/env python3
"""Unified experiment registry for Chime training, distillation & tuning runs (clade:RFC-64 M5.5).

Records reproducible provenance (`script_sha256`, `data_sha256`, `git_rev`, `config`, `metrics`,
`model_tag`, `timestamp_utc`) into `benchmarks/experiments.jsonl` so every experiment is traceable
and comparable without scanning ad-hoc Colab logs.

Usage:
  python3 tools/experiment_registry.py record \
      --name rfc64-p3-fusion \
      --script tools/fit_fusion_weights.py \
      --data /tmp/chime_bench_replay/p3_train_features.jsonl \
      --config /tmp/chime_bench_replay/p3_fusion_safe.toml \
      --metrics '{"personal_top1": 0.8620, "standalone_1to2": 0.8442, "dev_suite_top1": 0.9539}' \
      --model-tag base-bi12l-v0.30.0
  python3 tools/experiment_registry.py list --limit 10
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List


DEFAULT_REGISTRY = Path("benchmarks/experiments.jsonl")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_git_rev() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short=12", "HEAD"], text=True
        ).strip()
    except Exception:
        return "unknown"


def cmd_record(args: argparse.Namespace) -> int:
    registry = Path(args.registry)
    registry.parent.mkdir(parents=True, exist_ok=True)

    metrics: Dict[str, Any] = json.loads(args.metrics)
    entry: Dict[str, Any] = {
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "name": args.name,
        "git_rev": current_git_rev(),
        "model_tag": args.model_tag,
        "script": args.script,
        "script_sha256": sha256_file(Path(args.script)) if args.script and Path(args.script).is_file() else "",
        "data_sha256": sha256_file(Path(args.data)) if args.data and Path(args.data).is_file() else "",
        "config_sha256": sha256_file(Path(args.config)) if args.config and Path(args.config).is_file() else "",
        "metrics": metrics,
        "notes": args.notes,
    }
    with registry.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
    print(json.dumps(entry, ensure_ascii=False, indent=2))
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    registry = Path(args.registry)
    if not registry.is_file():
        print("No experiments recorded yet.")
        return 0
    rows: List[Dict[str, Any]] = []
    for line in registry.read_text("utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    for row in rows[-args.limit :]:
        m_str = ", ".join(f"{k}={v}" for k, v in row.get("metrics", {}).items())
        print(
            f"{row.get('timestamp_utc','')}  {row.get('git_rev','')}  "
            f"{row.get('name',''):24s}  [{row.get('model_tag','')}]  {m_str}"
        )
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Chime experiment provenance registry.")
    parser.add_argument("--registry", default=str(DEFAULT_REGISTRY), help="JSONL registry path.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_rec = sub.add_parser("record", help="Append a new experiment entry.")
    p_rec.add_argument("--name", required=True)
    p_rec.add_argument("--script", default="")
    p_rec.add_argument("--data", default="")
    p_rec.add_argument("--config", default="")
    p_rec.add_argument("--metrics", required=True, help="JSON object of aggregate metrics.")
    p_rec.add_argument("--model-tag", default="")
    p_rec.add_argument("--notes", default="")
    p_rec.set_defaults(func=cmd_record)

    p_ls = sub.add_parser("list", help="List recent experiment entries.")
    p_ls.add_argument("--limit", type=int, default=20)
    p_ls.set_defaults(func=cmd_list)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
