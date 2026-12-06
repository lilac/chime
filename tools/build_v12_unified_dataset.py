#!/usr/bin/env python3
"""Stage 2B.3b: Canonical Multi-Task Dataset Merger & Gate-0 Leakage Auditor for Rewrite-LoRA v12.

Combines:
  1. Claude Haiku Batch API Unified Polish (`POLISH:<cleaned>`) SFT & DPO rows from both public
     real-speech (`--public-dir`) and adversarial bilingual/acronym/repair (`--adv-dir`) batches.
  2. Canonical Multi-Task Replay (~18-22% of SFT mix, upsampled cleanly so zero forgetting occurs):
     - Unified `VOICE_UNIFIED_POLISH_INSTRUCTION` cross-sentence `REPLACE:` and spoken `CANCEL`
     - Legacy `VOICE_SELF_REPAIR_INSTRUCTION` (`KEEP` / `EDIT:` / `REPLACE:` / `CANCEL`)
     - Selected-Text Inline Rewrite (bilingual translate, polish, summarize, formalize, list, code-safe)
     - 1-Token Selection Intent Gate (`COMMAND` vs `INSERT`)
  3. Zero-leakage Gate-0 guard against held-out flight-recorder & Gate-5 benchmark sentences.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import random
import re
import sys
from typing import Any, Dict, List, Tuple

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from batch_label_v12_claude_haiku import (  # noqa: E402
    VOICE_UNIFIED_POLISH_INSTRUCTION,
    format_student_payload,
)
from kaggle_train_rewrite_lora_v10 import (  # noqa: E402
    HELD_OUT_FINGERPRINTS,
    SELECTION_INTENT_INSTRUCTION,
    VOICE_SELF_REPAIR_INSTRUCTION,
    build_targeted_dataset,
    norm_fp,
)
from train_rewrite_lora_v11_mlx import build_v11_english_and_hardneg_dataset  # noqa: E402


EXTRA_REWRITE_REPLAY: List[Tuple[str, str, str]] = [
    (
        "我们下周二下午三点开一个架构评审会，主要讨论 `crates/rewrite/src/model.rs` 的推测解码方案。",
        "翻译成自然专业的英文，保留代码路径",
        "Let's hold an architecture review next Tuesday at 3 p.m. to discuss the speculative decoding plan for `crates/rewrite/src/model.rs`.",
    ),
    (
        "The cache hit rate dropped from 94.2% to 71.8% after we enabled the new eviction policy in https://status.example.com/inc/42.",
        "翻译成简洁流畅的中文，保留数字和链接",
        "在 https://status.example.com/inc/42 启用新的淘汰策略后，缓存命中率从 94.2% 降到了 71.8%。",
    ),
    (
        "不好意思刚才系统出了点小状况导致数据同步晚了十分钟，现在已经全部恢复正常了，大家可以继续用。",
        "改写得更正式专业，适合发给客户",
        "抱歉，系统刚才出现短暂波动导致数据同步延迟约 10 分钟，目前服务已完全恢复正常，您可以放心继续使用。",
    ),
    (
        "第一点是启动内存太高了大概两百兆，第二点是冷启动要等两秒钟，第三点是切换窗口偶尔会闪一下。",
        "整理成清晰的要点列表",
        "- 启动内存占用偏高（约 200 MB）\n- 冷启动耗时约 2 秒\n- 切换窗口时偶发闪烁",
    ),
    (
        "Please make sure to run `cargo test --workspace --lib` and `cargo clippy -- -D warnings` before opening the pull request.",
        "Make it shorter and punchier while keeping commands intact.",
        "Run `cargo test --workspace --lib` and `cargo clippy -- -D warnings` before opening the PR.",
    ),
    (
        "我今天下午可能赶不回来了，晚上的饭局你们先吃吧，不用等我了，实在抱歉。",
        "语气更礼貌温和一点",
        "实在不好意思，我今天下午可能赶不回来了。晚上的聚餐大家先开始吧，不用等我，祝大家吃得开心！",
    ),
    (
        "We migrated 14 microservices from Go 1.21 to Rust 1.85, cutting p99 latency from 48ms down to 6.3ms and halving EC2 spend.",
        "总结成一句中文亮点",
        "将 14 个微服务从 Go 1.21 迁移至 Rust 1.85，p99 延迟从 48ms 降至 6.3ms，EC2 成本减半。",
    ),
    (
        "这个功能先不要上线，等测试团队把 iOS 18.4 和 macOS 15.3 上的兼容问题都确认完再发。",
        "Rewrite in clear English for an engineering standup.",
        "Let's hold off on shipping this feature until QA verifies compatibility on both iOS 18.4 and macOS 15.3.",
    ),
    (
        "API_TIMEOUT_MS=3000 需要改大一点，因为海外节点高峰期偶尔会到 4.5 秒。",
        "润色得更书面简洁，保留环境变量",
        "建议调高 `API_TIMEOUT_MS=3000`，海外节点高峰期偶发 4.5 秒响应。",
    ),
    (
        "Can you check why the webhook returned HTTP 429 on retry #3? Let me know if we need exponential backoff.",
        "翻译成自然简洁的中文",
        "能帮我看下为什么 webhook 在第 3 次重试时返回了 HTTP 429 吗？如果需要加指数退避告诉我一声。",
    ),
]

EXTRA_INTENT_REPLAY: List[Tuple[str, str, str]] = [
    ("这份设计文档还需要补充压测数据。", "帮我翻译成英文", "COMMAND"),
    ("We shipped the patch to staging an hour ago.", "把语气改得更正式一点", "COMMAND"),
    ("SELECT * FROM users WHERE active = 1;", "加上简要中文注释说明含义", "COMMAND"),
    ("明天早上九点半开产品例会，记得带上周数据。", "精简成 15 字以内", "COMMAND"),
    ("The latency spiked after enabling TLS 1.3.", "Rewrite more concisely.", "COMMAND"),
    ("第一版界面太挤了，需要留更多边距。", "扩写成一段完整的评审意见", "COMMAND"),
    ("TODO: fill summary", "本次优化将冷启动延迟从 420ms 降至 110ms。", "INSERT"),
    ("untitled_doc", "第三季度多端离线语音引擎演进规划", "INSERT"),
    ("placeholder text", "我觉得可以直接把推测解码作为默认路径。", "INSERT"),
    ("old_title", "First-Principles Voice Dictation Architecture", "INSERT"),
    ("待补充", "下周四下午两点在会议室同步上线清单。", "INSERT"),
    ("foo_bar", "请帮我检查一下今天的构建日志有没有报错。", "INSERT"),
]


def load_jsonl(path: pathlib.Path) -> List[Dict[str, Any]]:
    if not path.is_file():
        return []
    out: List[Dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                out.append(json.loads(ln))
    return out


def build_unified_replay_rows(seed: int = 20261205) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Builds canonical multi-task replay SFT rows + extra counterfactual DPO pairs."""
    rng = random.Random(seed)
    v10_rows = build_targeted_dataset(seed=seed)
    v11_rows = build_v11_english_and_hardneg_dataset(seed=seed + 1)

    sft_replay: List[Dict[str, Any]] = []
    dpo_extra: List[Dict[str, Any]] = []

    # 1. Unified Polish contract equivalents of REPLACE: / CANCEL / bilingual self-repairs
    for idx, (inp, ins, tgt) in enumerate(v10_rows + v11_rows):
        if ins == VOICE_SELF_REPAIR_INSTRUCTION:
            # Keep legacy self-repair contract too (zero backward-compat break)
            sft_replay.append({
                "id": f"replay_legacy_sr_{idx}",
                "source": "replay_legacy_sr",
                "task": "legacy_self_repair",
                "instruction": ins,
                "input": inp,
                "output": tgt,
            })
            # Also mirror into Unified Polish (`VOICE_UNIFIED_POLISH_INSTRUCTION`)!
            if tgt.startswith("REPLACE:") and inp.startswith("[PREV] ") and "\n[CURR] " in inp:
                prev_part, curr_part = inp[len("[PREV] ") :].split("\n[CURR] ", 1)
                sft_replay.append({
                    "id": f"replay_uni_rep_{idx}",
                    "source": "replay_unified_replace",
                    "task": "unified_polish",
                    "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                    "input": format_student_payload(curr_part, [], prev_commit=prev_part),
                    "output": tgt,
                })
            elif tgt == "CANCEL":
                sft_replay.append({
                    "id": f"replay_uni_can_{idx}",
                    "source": "replay_unified_cancel",
                    "task": "unified_polish",
                    "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                    "input": format_student_payload(inp, []),
                    "output": "CANCEL",
                })
            elif tgt.startswith("EDIT:"):
                body = tgt[len("EDIT:") :].strip()
                sft_replay.append({
                    "id": f"replay_uni_edit_{idx}",
                    "source": "replay_unified_self_repair",
                    "task": "unified_polish",
                    "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                    "input": format_student_payload(inp, []),
                    "output": f"POLISH:{body}",
                })
            elif tgt == "KEEP" and not inp.startswith("[PREV] "):
                sft_replay.append({
                    "id": f"replay_uni_keep_{idx}",
                    "source": "replay_unified_keep",
                    "task": "unified_polish",
                    "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                    "input": format_student_payload(inp, []),
                    "output": f"POLISH:{inp.strip()}",
                })
        elif ins == SELECTION_INTENT_INSTRUCTION:
            sft_replay.append({
                "id": f"replay_intent_{idx}",
                "source": "replay_selection_intent",
                "task": "selection_intent",
                "instruction": ins,
                "input": inp,
                "output": tgt,
            })
        else:
            sft_replay.append({
                "id": f"replay_rw_{idx}",
                "source": "replay_selected_rewrite",
                "task": "selected_rewrite",
                "instruction": ins,
                "input": inp,
                "output": tgt,
            })

    # 2. Extra rich bilingual selected-text rewrite & intent anchors (balanced ~12% replay mass)
    for rep in range(160):
        for j, (src, ins, tgt) in enumerate(EXTRA_REWRITE_REPLAY):
            sft_replay.append({
                "id": f"extra_rw_{rep}_{j}",
                "source": "replay_selected_rewrite",
                "task": "selected_rewrite",
                "instruction": ins,
                "input": src,
                "output": tgt,
            })
        for j, (sel, spk, lbl) in enumerate(EXTRA_INTENT_REPLAY):
            sft_replay.append({
                "id": f"extra_int_{rep}_{j}",
                "source": "replay_selection_intent",
                "task": "selection_intent",
                "instruction": SELECTION_INTENT_INSTRUCTION,
                "input": f"[SELECTED] {sel}\n[SPOKEN] {spk}",
                "output": lbl,
            })

    # 3. Upsample cross-sentence REPLACE & CANCEL + legacy self-repair so every mode has strong mass
    uni_specials = [r for r in sft_replay if r["source"] in ("replay_unified_replace", "replay_unified_cancel")]
    for rep in range(25):
        for r in uni_specials:
            sft_replay.append({**r, "id": f"{r['id']}_u{rep}"})
    legacy_sr = [r for r in sft_replay if r["task"] == "legacy_self_repair"]
    for rep in range(2):
        for r in legacy_sr:
            sft_replay.append({**r, "id": f"{r['id']}_l{rep}"})

    # 4. Counterfactual anti-deletion DPO pairs (choices/reasons that must NEVER be truncated!)
    cf_pairs = [
        (
            "帮我看一下这个服务部署在 Staging 还是 Production，还是说两个环境都要同步更新？",
            "两个环境都要同步更新？",
        ),
        (
            "现在单节点吞吐量不够，Redis 显然不太适合，我们想把持久化队列迁到 Postgres 里面去。",
            "我们想把持久化队列迁到 Postgres 里面去。",
        ),
        (
            "不光是登录页的加载速度，整体的缓存命中率和内存占用也需要一起排查一下。",
            "整体的缓存命中率和内存占用也需要一起排查一下。",
        ),
        (
            "你是打算先把后端 API 切到 gRPC 呢，还是先保持 REST 不动等下个版本再切？",
            "还是先保持 REST 不动等下个版本再切？",
        ),
        (
            "我觉得这个方案不是技术上做不到，只是目前工期太紧，优先级需要重新排一下。",
            "优先级需要重新排一下。",
        ),
    ]
    for k, (full_txt, trunc_txt) in enumerate(cf_pairs):
        for rep in range(8):
            dpo_extra.append({
                "id": f"cf_dpo_{k}_{rep}",
                "neg_kind": "clause_deletion",
                "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                "input": format_student_payload(full_txt, []),
                "chosen": f"POLISH:{full_txt}",
                "rejected": f"POLISH:{trunc_txt}",
            })

    rng.shuffle(sft_replay)
    return sft_replay, dpo_extra


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge Haiku Batch SFT/DPO + Canonical Multi-Task Replay for v12")
    ap.add_argument("--public-dir", type=pathlib.Path, required=True)
    ap.add_argument("--adv-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-dir", type=pathlib.Path, required=True)
    ap.add_argument("--adv-upsample", type=int, default=2, help="Upsample factor for adversarial SFT rows")
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        sft_r, dpo_e = build_unified_replay_rows()
        tasks = collections.Counter(r["task"] for r in sft_r)
        assert tasks["unified_polish"] > 200 and tasks["selected_rewrite"] > 150 and tasks["selection_intent"] > 150
        assert len(dpo_e) >= 40
        print(f"[SMOKE PASS] replay_sft={len(sft_r)} tasks={dict(tasks)} extra_dpo={len(dpo_e)}")
        return

    rng = random.Random(20261205)
    pub_train = load_jsonl(args.public_dir / "v12_sft_train.jsonl")
    pub_val = load_jsonl(args.public_dir / "v12_sft_val.jsonl")
    pub_dpo = load_jsonl(args.public_dir / "v12_dpo_pairs.jsonl")

    adv_train: List[Dict[str, Any]] = []
    adv_val: List[Dict[str, Any]] = []
    adv_dpo: List[Dict[str, Any]] = []
    if args.adv_dir is not None:
        adv_train = load_jsonl(args.adv_dir / "v12_sft_train.jsonl")
        adv_val = load_jsonl(args.adv_dir / "v12_sft_val.jsonl")
        adv_dpo = load_jsonl(args.adv_dir / "v12_dpo_pairs.jsonl")

    replay_sft, replay_dpo = build_unified_replay_rows(seed=20261205)

    # Upsample adversarial bilingual/repair rows so they have strong ~25% representation
    adv_train_up: List[Dict[str, Any]] = []
    for k in range(max(1, args.adv_upsample)):
        for r in adv_train:
            adv_train_up.append({**r, "id": f"{r['id']}_a{k}"})

    all_train = pub_train + adv_train_up + replay_sft
    all_val = pub_val + adv_val
    all_dpo = pub_dpo + adv_dpo + adv_dpo + replay_dpo

    # Gate-0 zero-leakage check
    for row in all_train + all_dpo:
        fp = norm_fp(row.get("input", ""))
        if any(bad in fp for bad in HELD_OUT_FINGERPRINTS):
            raise RuntimeError(f"Gate 0 LEAKAGE FAIL in {row.get('id')}: {row.get('input')[:80]}")

    rng.shuffle(all_train)
    rng.shuffle(all_val)
    rng.shuffle(all_dpo)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    for fname, rows in (
        ("v12_sft_train.jsonl", all_train),
        ("v12_sft_val.jsonl", all_val),
        ("v12_dpo_pairs.jsonl", all_dpo),
    ):
        p = args.out_dir / fname
        with p.open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    task_dist = collections.Counter(r.get("task", "unknown") for r in all_train)
    dpo_dist = collections.Counter(r.get("neg_kind", "unknown") for r in all_dpo)
    print(
        f"[Merged v12 Dataset] train={len(all_train)} val={len(all_val)} dpo={len(all_dpo)}\n"
        f"  tasks={dict(task_dist)}\n"
        f"  dpo_kinds={dict(dpo_dist)}\n"
        f"  out={args.out_dir}"
    )


if __name__ == "__main__":
    main()
