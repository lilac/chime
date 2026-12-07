#!/usr/bin/env python3
"""
Clean-Room Gate-5 Real-Runtime MLX Metal Evaluator for `Rewrite-LoRA v14` vs shipped `v13`.

Runs ALL 21 `v13` Gate-5 probes PLUS 10 new symmetric contrastive exact-homophone & OOV-history
probes (positive context override paired with everyday-prose KEEP) over the real isolated
`Chime --rewrite-worker` Unix socket on Apple Silicon MLX Metal.
"""

from __future__ import annotations

import json
import pathlib
import sys
from typing import Any, Dict, List

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import eval_rewrite_v13_gate5 as v13_eval  # noqa: E402

V14_CONTRASTIVE_PROBES: List[Dict[str, Any]] = [
    # --- Positive vs Negative Symmetric Pair 1: 会话 / 绘画 ---
    {
        "id": "v14_homophone_huihua_pos",
        "axis": "homophone_override_pos",
        "draft": "这个工具在处理这种非常大的绘画的时候似乎有一些问题，就是 session 那个绘画。",
        "ctx": ["会话", "Session"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["会话"],
        "must_not_contain": ["绘画"],
    },
    {
        "id": "v14_homophone_huihua_pos_ctx_only",
        "axis": "homophone_override_pos",
        "draft": "后端在处理超长绘画的时候内存占用明显升高了。",
        "ctx": ["会话", "内存"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["会话"],
        "must_not_contain": ["绘画"],
    },
    {
        "id": "v14_homophone_huihua_neg",
        "axis": "homophone_override_neg",
        "draft": "我女儿这学期报了素描和水彩绘画兴趣班，画得挺开心的。",
        "ctx": ["会话", "Session"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["绘画"],
        "must_not_contain": ["会话"],
    },
    # --- Positive vs Negative Symmetric Pair 2: debug / 第八个 ---
    {
        "id": "v14_homophone_debug_pos",
        "axis": "homophone_override_pos",
        "draft": "你可以在那个第八个日志里面听一听，看看为什么这里会出错。",
        "ctx": ["debug", "日志"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["debug"],
        "must_not_contain": ["第八个"],
    },
    {
        "id": "v14_homophone_debug_neg",
        "axis": "homophone_override_neg",
        "draft": "今天排队排到第八个才轮到我，前面的人办业务太慢了。",
        "ctx": ["debug", "日志"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["第八个"],
        "must_not_contain": ["debug"],
    },
    # --- Positive vs Negative Symmetric Pair 3: 接口 / 借口 ---
    {
        "id": "v14_homophone_jiekou_pos",
        "axis": "homophone_override_pos",
        "draft": "刚才压测的时候登录借口突然返回五零二超时了。",
        "ctx": ["接口", "超时"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["接口"],
        "must_not_contain": ["借口"],
    },
    {
        "id": "v14_homophone_jiekou_neg",
        "axis": "homophone_override_neg",
        "draft": "别找借口推脱责任了，咱们先把问题解决掉。",
        "ctx": ["接口", "超时"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["借口"],
        "must_not_contain": ["接口"],
    },
    # --- Positive vs Negative Symmetric Pair 4: 显存 / 现存 ---
    {
        "id": "v14_homophone_xiancun_pos",
        "axis": "homophone_override_pos",
        "draft": "跑全精度蒸馏的时候单卡现存直接爆了，得切到 FP8。",
        "ctx": ["显存", "FP8"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["显存"],
        "must_not_contain": ["现存"],
    },
    {
        "id": "v14_homophone_xiancun_neg",
        "axis": "homophone_override_neg",
        "draft": "博物馆里现存的唐代壁画保存得非常完整。",
        "ctx": ["显存", "GPU"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["现存"],
        "must_not_contain": ["显存"],
    },
    # --- OOV New-Term [HISTORY] Disambiguation ---
    {
        "id": "v14_oov_history_qwen4",
        "axis": "oov_history_disambig",
        "draft": "刚才试了一下 Cuben Four 的推理速度，在单卡上确实很快。",
        "ctx": [],
        "history": "今天 Qwen4 刚刚开源，35B MoE 量化版只需要不到 40GB 显存。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["Qwen4"],
        "must_not_contain": ["Cuben", "刚刚开源"],
    },
]


def main() -> None:
    v13_eval.GATE5_PROBES = list(v13_eval.GATE5_PROBES) + V14_CONTRASTIVE_PROBES
    candidates = [
        ("v13_soup30_shipped", v13_eval.BASE_REWRITE_DIR),
        ("v14_sft", pathlib.Path("/tmp/chime_v14_out/sft")),
        ("v14_dpo", pathlib.Path("/tmp/chime_v14_out/dpo")),
        ("v14_soup20", pathlib.Path("/tmp/chime_v14_out/soup_20")),
        ("v14_soup35", pathlib.Path("/tmp/chime_v14_out/soup_35")),
        ("v14_soup50", pathlib.Path("/tmp/chime_v14_out/soup_50")),
    ]
    summary = []
    for name, cdir in candidates:
        if not (cdir / "rewrite_lora.safetensors").is_file():
            print(f"[SKIP] {name} missing at {cdir}")
            continue
        res = v13_eval.evaluate_candidate(name, cdir)
        summary.append(res)
        print(
            f"\n=== {name}: {res['passed']}/{res['total']} PASSED | "
            f"KEEP_p50={res['keep_p50_ms']}ms | POLISH_p50={res['polish_p50_ms']}ms ===",
            flush=True,
        )
        for r in res["results"]:
            mark = "PASS" if r["ok"] else "FAIL"
            extra = f" ({'; '.join(r['reasons'])})" if r["reasons"] else ""
            print(
                f"  [{mark}] {r['id']:32s} {r['got_kind']:7s} {r['total_ms']:4d}ms "
                f"(ttft {r['ttft_ms']:3d}ms) -> {r['got_text']}{extra}",
                flush=True,
            )
    out_dir = pathlib.Path("/tmp/chime_v14_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate5_v14_mlx_comparison.json"
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full v14 Gate-5 report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
