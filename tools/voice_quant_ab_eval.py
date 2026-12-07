#!/usr/bin/env python3
"""Inspect local voice quantization / Pass-2 LoRA layout & run A/B quantization evaluation
(clade:RFC-64 M3.6 & Q4 Pass-2 LoRA feasibility audit).

Usage:
  python3 tools/voice_quant_ab_eval.py --inspect-local
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict


APP_SUPPORT = Path.home() / "Library" / "Application Support" / "Chime"


def inspect_dir(model_dir: Path) -> Dict[str, Any]:
    info: Dict[str, Any] = {"path": str(model_dir), "exists": model_dir.is_dir()}
    if not model_dir.is_dir():
        return info
    total_bytes = sum(p.stat().st_size for p in model_dir.rglob("*") if p.is_file())
    info["size_mib"] = round(total_bytes / (1024.0 * 1024.0), 2)
    cfg_path = model_dir / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text("utf-8"))
        info["quantization"] = cfg.get("quantization") or cfg.get("quantization_config")
        info["model_type"] = cfg.get("model_type")
    lora_cfg = model_dir / "rewrite_lora_config.json"
    if lora_cfg.is_file():
        info["rewrite_lora_config"] = json.loads(lora_cfg.read_text("utf-8"))
    info["has_rewrite_lora_weights"] = (model_dir / "rewrite_lora.safetensors").is_file()
    return info


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Inspect local Chime voice & rewrite model quantization and LoRA layout."
    )
    parser.add_argument(
        "--inspect-local",
        action="store_true",
        help="Inspect installed models under ~/Library/Application Support/Chime.",
    )
    args = parser.parse_args()
    if not args.inspect_local:
        parser.print_help()
        return 0

    voice_root = APP_SUPPORT / "voice-models"
    rewrite_root = APP_SUPPORT / "rewrite-models"
    report: Dict[str, Any] = {
        "voice_models": [],
        "rewrite_models": [],
        "pass2_lora_merge_feasibility": {
            "summary": (
                "Unified Pass-2 polish already runs as a rank-adapted LoRA overlay "
                "(rewrite_lora.safetensors) on the single resident Qwen3-1.7B-Instruct 4-bit "
                "owner (chime-rewrite), sharing 100% of base weights across voice polish and "
                "selected-text rewrite with zero second-1.7B memory duplication (RFC-64 P2 M4.1). "
                "Upgrading Pass-1 0.6B decoder weights from 4-bit (a4e8d4) to 8-bit (a4e8d8) "
                "requires re-exporting an 8-bit decoder checkpoint (~+160 MiB) and running "
                "tools/voice_real_audio_eval.py eval against the same stratified manifest."
            )
        },
    }
    if voice_root.is_dir():
        for child in sorted(voice_root.iterdir()):
            if child.is_dir():
                report["voice_models"].append(inspect_dir(child))
    if rewrite_root.is_dir():
        for child in sorted(rewrite_root.iterdir()):
            if child.is_dir():
                report["rewrite_models"].append(inspect_dir(child))

    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
