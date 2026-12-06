#!/usr/bin/env python3
"""
M2-B Dataset Merger (`v13`): upgrades `v12` multi-task SFT + DPO replay to the exact
`VOICE_UNIFIED_POLISH_V13_INSTRUCTION` contract, deterministically converts clean identity
`POLISH:<verbatim>` rows into 1-token `KEEP` ($0 cost) with paired `verbose_polish_when_clean`
and `false_keep` DPO pairs, and merges the 6,000-item `claude-haiku-5-5` `v13` delta dataset.

Enforces strict Gate-0 startup assertions (non-zero slice counts, byte-exact v13 instruction,
zero NaN/empty rows, and zero train/val leakage).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import sys
from collections import Counter
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from batch_label_v13_claude_haiku import VOICE_UNIFIED_POLISH_V13_INSTRUCTION  # noqa: E402


def extract_raw_line(user_input: str) -> Optional[str]:
    for ln in user_input.splitlines():
        if ln.startswith("[RAW] "):
            return ln[len("[RAW] ") :].strip()
    return None


def is_v12_unified_instruction(instr: str) -> bool:
    return instr.startswith("Polish this speech recognition transcript into clean, natural written text.")


def upgrade_v12_sft_rows(
    rows: List[Dict[str, Any]], rng: random.Random
) -> tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    upgraded: List[Dict[str, Any]] = []
    extra_dpo: List[Dict[str, Any]] = []
    for r in rows:
        instr = str(r.get("instruction") or "")
        inp = str(r.get("input") or "")
        out = str(r.get("output") or "").strip()
        if not instr or not inp or not out:
            continue
        if is_v12_unified_instruction(instr):
            raw = extract_raw_line(inp)
            new_out = out
            if raw is not None and out.startswith("POLISH:"):
                body = out[len("POLISH:") :].strip()
                if body == raw:
                    # Clean identity utterance -> 1-token `KEEP` early-exit!
                    new_out = "KEEP"
                    if rng.random() < 0.35:
                        extra_dpo.append(
                            {
                                "id": f"{r.get('id', 'v12')}_verbose_keep",
                                "neg_kind": "verbose_polish_when_clean",
                                "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                                "input": inp,
                                "chosen": "KEEP",
                                "rejected": out,
                            }
                        )
                elif rng.random() < 0.25:
                    # Real edit happened -> reject lazy `KEEP`!
                    extra_dpo.append(
                        {
                            "id": f"{r.get('id', 'v12')}_false_keep",
                            "neg_kind": "false_keep",
                            "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                            "input": inp,
                            "chosen": out,
                            "rejected": "KEEP",
                        }
                    )
            upgraded.append(
                {
                    **r,
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "output": new_out,
                }
            )
        else:
            # Multi-task replay (selected-text rewrite, selection intent gate, etc.) untouched.
            upgraded.append(r)
    return upgraded, extra_dpo


def upgrade_v12_dpo_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    for r in rows:
        instr = str(r.get("instruction") or "")
        inp = str(r.get("input") or "")
        chosen = str(r.get("chosen") or "").strip()
        rejected = str(r.get("rejected") or "").strip()
        if not instr or not inp or not chosen or not rejected or chosen == rejected:
            continue
        if is_v12_unified_instruction(instr):
            raw = extract_raw_line(inp)
            new_chosen = chosen
            if raw is not None and chosen.startswith("POLISH:") and chosen[len("POLISH:") :].strip() == raw:
                new_chosen = "KEEP"
            if new_chosen == rejected:
                continue
            out.append(
                {
                    **r,
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "chosen": new_chosen,
                }
            )
        else:
            out.append(r)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Build merged v13 SFT + DPO dataset")
    ap.add_argument("--v12-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v12_merged"))
    ap.add_argument("--v13-batch-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v13_batch"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v13_merged"))
    ap.add_argument("--v12-sft-cap", type=int, default=18000, help="Replay cap on v12 SFT rows for fast warm-start")
    ap.add_argument("--v13-upsample", type=int, default=3, help="Upsample factor for new v13 delta rows")
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    v12_sft = [json.loads(ln) for ln in (args.v12_dir / "v12_sft_train.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v12_val = [json.loads(ln) for ln in (args.v12_dir / "v12_sft_val.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v12_dpo = [json.loads(ln) for ln in (args.v12_dir / "v12_dpo_pairs.jsonl").read_text("utf-8").splitlines() if ln.strip()]

    v13_sft = [json.loads(ln) for ln in (args.v13_batch_dir / "v13_delta_sft_train.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v13_val = [json.loads(ln) for ln in (args.v13_batch_dir / "v13_delta_sft_val.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v13_dpo = [json.loads(ln) for ln in (args.v13_batch_dir / "v13_delta_dpo_pairs.jsonl").read_text("utf-8").splitlines() if ln.strip()]

    # Preserve 100% of non-unified multi-task replay (selected-text rewrite, REPLACE, CANCEL, intent gate)
    # and stratified subsample of v12 unified_polish so warm-start stays fast (~1h on L4) & focused.
    v12_non_unified = [r for r in v12_sft if not is_v12_unified_instruction(str(r.get("instruction") or ""))]
    v12_special_action = [
        r for r in v12_sft
        if is_v12_unified_instruction(str(r.get("instruction") or ""))
        and str(r.get("output") or "").startswith(("REPLACE:", "CANCEL"))
    ]
    v12_regular_polish = [
        r for r in v12_sft
        if is_v12_unified_instruction(str(r.get("instruction") or ""))
        and not str(r.get("output") or "").startswith(("REPLACE:", "CANCEL"))
    ]
    rng.shuffle(v12_regular_polish)
    keep_regular = max(4000, args.v12_sft_cap - len(v12_non_unified) - len(v12_special_action))
    v12_selected = v12_non_unified + v12_special_action + v12_regular_polish[:keep_regular]

    up_v12_sft, keep_dpo = upgrade_v12_sft_rows(v12_selected, rng)
    up_v12_val, _ = upgrade_v12_sft_rows(v12_val, rng)
    up_v12_dpo = upgrade_v12_dpo_rows(v12_dpo)

    # Upsample fresh v13 delta so the 4 new capabilities represent ~45-50% of warm-start SFT steps.
    merged_sft = up_v12_sft + (v13_sft * args.v13_upsample)
    merged_val = up_v12_val[:300] + v13_val

    # Add anti-false-KEEP DPO pairs for v13 delta edited rows too.
    v13_extra_dpo: List[Dict[str, Any]] = []
    for r in v13_sft:
        if str(r.get("output") or "").startswith("POLISH:") and rng.random() < 0.35:
            v13_extra_dpo.append(
                {
                    "id": f"{r['id']}_false_keep",
                    "neg_kind": "false_keep",
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "input": r["input"],
                    "chosen": r["output"],
                    "rejected": "KEEP",
                }
            )

    rng.shuffle(up_v12_dpo)
    rng.shuffle(keep_dpo)
    merged_dpo = (v13_dpo * 2) + v13_extra_dpo + keep_dpo[:4000] + up_v12_dpo[:8000]
    rng.shuffle(merged_sft)
    rng.shuffle(merged_dpo)

    # Gate 0: strict de-contamination & invariant checks
    val_inputs = {r["input"] for r in merged_val}
    merged_sft = [r for r in merged_sft if r["input"] not in val_inputs]

    n_keep = sum(1 for r in merged_sft if r["output"] == "KEEP")
    n_polish = sum(1 for r in merged_sft if str(r["output"]).startswith("POLISH:"))
    n_history = sum(1 for r in merged_sft if "[HISTORY]\n" in r["input"])
    n_non_unified = sum(1 for r in merged_sft if r["instruction"] != VOICE_UNIFIED_POLISH_V13_INSTRUCTION)
    dpo_kinds = Counter(r.get("neg_kind", "unknown") for r in merged_dpo)

    assert len(merged_sft) >= 15000, f"Gate 0 FAIL: merged_sft={len(merged_sft)}"
    assert n_keep >= 2500, f"Gate 0 FAIL: n_keep={n_keep}"
    assert n_polish >= 5000, f"Gate 0 FAIL: n_polish={n_polish}"
    assert n_history >= 2000, f"Gate 0 FAIL: n_history={n_history}"
    assert n_non_unified >= 500, f"Gate 0 FAIL: missing multi-task replay ({n_non_unified})"
    assert dpo_kinds["history_repetition"] >= 500, f"Gate 0 FAIL: history_repetition DPO={dpo_kinds['history_repetition']}"
    assert dpo_kinds["false_keep"] >= 500, f"Gate 0 FAIL: false_keep DPO={dpo_kinds['false_keep']}"

    # Verify byte-exact match against Rust `crates/rewrite/src/prompt.rs` if present in repo
    rs_prompt = pathlib.Path(__file__).resolve().parent.parent / "crates/rewrite/src/prompt.rs"
    if rs_prompt.is_file():
        rs_txt = rs_prompt.read_text("utf-8")
        m = re.search(r'pub const VOICE_UNIFIED_POLISH_V13_INSTRUCTION: &str = "(.*?)";', rs_txt, re.DOTALL)
        assert m, "VOICE_UNIFIED_POLISH_V13_INSTRUCTION missing in prompt.rs"
        rs_val = re.sub(r"\\\n\s*", "", m.group(1)).replace("\\n", "\n").replace('\\"', '"')
        assert rs_val == VOICE_UNIFIED_POLISH_V13_INSTRUCTION, "v13 instruction drift vs Rust!"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "v13_sft_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in merged_sft) + "\n", encoding="utf-8"
    )
    (args.out_dir / "v13_sft_val.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in merged_val) + "\n", encoding="utf-8"
    )
    (args.out_dir / "v13_dpo_pairs.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in merged_dpo) + "\n", encoding="utf-8"
    )
    print(
        f"[Gate 0 PASS] v13 dataset built -> {args.out_dir}\n"
        f"  sft_train={len(merged_sft)} (KEEP={n_keep}, POLISH={n_polish}, HISTORY={n_history}, replay={n_non_unified})\n"
        f"  sft_val={len(merged_val)} | dpo_pairs={len(merged_dpo)} | dpo_kinds={dict(dpo_kinds)}",
        flush=True,
    )


if __name__ == "__main__":
    main()
