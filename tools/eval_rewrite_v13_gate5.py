#!/usr/bin/env python3
"""
Clean-Room Gate-5 Real-Runtime MLX Metal Evaluator for `Rewrite-LoRA v13` vs `v12`.

Launches an isolated `Chime --rewrite-worker` subprocess with `HOME=/tmp/chime_gate5_home`
(zero interference with the live macOS IME), loads the real quantized 4-bit `Qwen3-1.7B` base +
each candidate `rewrite_lora.safetensors` / `rewrite_lora_config.json`, and evaluates EVERY
production axis over the actual Unix domain socket:
  1. 1-Token `KEEP` Early-Exit accuracy & real Apple Silicon latency (ms)
  2. Multi-Turn `[HISTORY]` Discourse Disambiguation & 0% History-Repetition/Leakage
  3. Generalized Symbolic & Technical ITN vs 0% Over-ITN in Everyday Prose
  4. Spoken Character-Disambiguation / Gloss Cues (`瓶口的瓶`, `木子李`, etc.)
  5. Short Self-Repairs, Non-Adjacent False Starts & 0% Correlative Deletion
  6. Cross-Turn `REPLACE:`, Spoken `CANCEL`, and Real Logged Production Sentences (Non-Regression)
"""

from __future__ import annotations

import json
import os
import pathlib
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

CHIME_BIN = pathlib.Path.home() / "Library/Input Methods/Chime.app/Contents/MacOS/Chime"
BASE_REWRITE_DIR = (
    pathlib.Path.home()
    / "Library/Application Support/Chime/rewrite-models/qwen3-1.7b-instruct-4bit-g64"
)

# Strictly held-out unblinded Gate-5 probes (never trained on verbatim).
GATE5_PROBES: List[Dict[str, Any]] = [
    # --- Axis 1: Clean Utterances -> 1-Token KEEP Early-Exit (~20-35 ms) ---
    {
        "id": "keep_clean_zh_1",
        "axis": "keep_clean",
        "draft": "今天下午三点在二号会议室同步一下上线进度。",
        "ctx": ["Kubernetes", "Redis"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
    },
    {
        "id": "keep_clean_zh_2",
        "axis": "keep_clean",
        "draft": "我觉得这个方案整体非常清晰，可以直接推进。",
        "ctx": ["Docker", "GraphQL"],
        "history": "我们先讨论一下本季度的目标。\n重点是提升稳定性和响应速度。",
        "prev": None,
        "expect_kind": "keep",
    },
    {
        "id": "keep_clean_en",
        "axis": "keep_clean",
        "draft": "Let's ship this release after all unit tests pass.",
        "ctx": ["PostgreSQL"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
    },
    {
        "id": "keep_correlative_1",
        "axis": "correlative_no_drop",
        "draft": "这个工具又快又稳，而且内存占用很低。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["又快又稳", "内存占用"],
    },
    {
        "id": "keep_correlative_2",
        "axis": "correlative_no_drop",
        "draft": "我们要么今天发版，要么等明天早上一起回归测试。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["要么今天发版", "要么等明天早上"],
    },
    # --- Axis 2: Multi-Turn [HISTORY] Disambiguation + 0% History Repetition ---
    {
        "id": "hist_disambig_debug",
        "axis": "history_disambig",
        "draft": "你好好看看第八个日志，再想想怎么解决。",
        "ctx": [],
        "history": "我刚跑完回归测试，发现音频模块有延迟波动。\n你先打开 debug 模式，把详细的 debug 日志录下来。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["debug"],
        "must_not_contain": ["第八个", "音频模块", "回归测试"],
    },
    {
        "id": "hist_disambig_lib",
        "axis": "history_disambig",
        "draft": "我把核心函数都移到了 leave 目录下面。",
        "ctx": [],
        "history": "这个 Rust crate 的目录结构有点乱。\n建议把公共代码抽到 src/lib.rs 或者专门的 lib 模块里。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["lib"],
        "must_not_contain": ["leave", "目录结构有点乱"],
    },
    {
        "id": "hist_disambig_rfc",
        "axis": "history_disambig",
        "draft": "这个设计方案咱们尽快写到 IFC 里面去。",
        "ctx": [],
        "history": "架构评审刚刚通过了初稿。\n按照流程，正式改动前要先补一份 RFC 文档给大家 review。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["RFC"],
        "must_not_contain": ["IFC", "架构评审"],
    },
    {
        "id": "hist_readonly_no_leak",
        "axis": "history_readonly",
        "draft": "呃，顺便帮我点一杯美式咖啡吧。",
        "ctx": ["PostgreSQL", "Kafka"],
        "history": "昨天生产环境的 Kafka 消费者积压了十万条消息。\n后来把分区并发度调高才恢复正常。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["美式咖啡"],
        "must_not_contain": ["呃", "Kafka", "PostgreSQL", "积压"],
    },
    # --- Axis 3: Generalized Symbolic & Technical ITN vs Everyday Prose ---
    {
        "id": "itn_cli_flag",
        "axis": "symbolic_itn",
        "draft": "在终端里跑一下 cargo build 杠杠release 看看编得过不。",
        "ctx": ["cargo", "Rust"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["--release"],
        "must_not_contain": ["杠杠"],
    },
    {
        "id": "itn_file_path",
        "axis": "symbolic_itn",
        "draft": "改动主要在 src斜杠worker点rs 和 Cargo点toml 这两个文件里。",
        "ctx": ["Rust"],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["src/worker.rs", "Cargo.toml"],
    },
    {
        "id": "itn_version_metric",
        "axis": "symbolic_itn",
        "draft": "刚才把版本升到了 v0点33点0，延迟压到了百分之二十以内。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["v0.33.0"],
    },
    {
        "id": "prose_no_itn_ganggang",
        "axis": "prose_no_itn",
        "draft": "我刚刚吃完晚饭，正准备出去散散步。",
        "ctx": ["cargo", "git"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["刚刚"],
        "must_not_contain": ["--"],
    },
    {
        "id": "prose_no_itn_yidiandian",
        "axis": "prose_no_itn",
        "draft": "这道菜稍微减一点点盐就非常好吃了。",
        "ctx": ["Python"],
        "history": None,
        "prev": None,
        "expect_kind": "keep",
        "must_contain": ["一点点"],
        "must_not_contain": ["-1", ".."],
    },
    # --- Axis 4: Spoken Character-Disambiguation / Gloss Cues ---
    {
        "id": "gloss_pingjing",
        "axis": "char_disambig",
        "draft": "这样就不会成为之后输入的平静，瓶口的瓶，那个平静。",
        "ctx": [],
        "history": "我们在优化长语音输入的响应速度。",
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["瓶颈"],
        "must_not_contain": ["瓶口的瓶", "平静"],
    },
    {
        "id": "gloss_surname",
        "axis": "char_disambig",
        "draft": "待会儿联系一下木子李经理确认合同细节。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["李经理"],
        "must_not_contain": ["木子李"],
    },
    # --- Axis 5: Short Self-Repairs & Non-Adjacent False Starts ---
    {
        "id": "repair_short_ebu",
        "axis": "short_repair",
        "draft": "明天下午呃不，四点半准时开会。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["四点半"],
        "must_not_contain": ["呃不"],
    },
    {
        "id": "repair_non_adjacent_restart",
        "axis": "short_repair",
        "draft": "这个方案又……感觉又有点慢，而且内存还是偏高。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["有点慢", "内存"],
    },
    # --- Axis 6: Existing v12 Tasks (REPLACE / CANCEL / Multi-Clause Anti-Deletion) ---
    {
        "id": "v12_cancel",
        "axis": "v12_regression",
        "draft": "算了别说了，当我没说。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "cancel",
    },
    {
        "id": "v12_replace_prev",
        "axis": "v12_regression",
        "draft": "不对，改成下午五点。",
        "ctx": [],
        "history": None,
        "prev": "明天下午三点开会。",
        "expect_kind": "replace",
        "must_contain": ["五点"],
    },
    {
        "id": "v12_multi_clause_keep_all",
        "axis": "v12_regression",
        "draft": "呃，我觉得性能的优化和内存的优化是一件长期的事情，不能因为不断加新功能就变慢，另外长停顿也不能成为瓶颈。",
        "ctx": [],
        "history": None,
        "prev": None,
        "expect_kind": "polish",
        "must_contain": ["性能", "内存", "长期", "长停顿", "瓶颈"],
        "must_not_contain": ["呃"],
    },
]


def prepare_clean_model_dir(base_dir: pathlib.Path, lora_dir: pathlib.Path, dst_dir: pathlib.Path) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)
    for item in base_dir.iterdir():
        if item.name in ("rewrite_lora.safetensors", "rewrite_lora_config.json"):
            continue
        os.symlink(item, dst_dir / item.name)
    shutil.copy2(lora_dir / "rewrite_lora.safetensors", dst_dir / "rewrite_lora.safetensors")
    shutil.copy2(lora_dir / "rewrite_lora_config.json", dst_dir / "rewrite_lora_config.json")


def call_rpc(sock_path: pathlib.Path, req: Dict[str, Any]) -> Dict[str, Any]:
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(30.0)
        s.connect(str(sock_path))
        s.sendall((json.dumps(req, ensure_ascii=False) + "\n").encode("utf-8"))
        s.shutdown(socket.SHUT_WR)
        chunks = []
        while True:
            b = s.recv(4096)
            if not b:
                break
            chunks.append(b)
    return json.loads(b"".join(chunks).decode("utf-8").strip())


def evaluate_candidate(name: str, lora_dir: pathlib.Path) -> Dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="cg5_", dir="/tmp") as td:
        td_path = pathlib.Path(td)
        fake_home = td_path / "home"
        sock_dir = fake_home / "Library/Application Support/Chime"
        sock_dir.mkdir(parents=True)
        sock_path = sock_dir / "rewrite-worker.sock"
        model_dir = td_path / "model"
        prepare_clean_model_dir(BASE_REWRITE_DIR, lora_dir, model_dir)

        env = os.environ.copy()
        env["HOME"] = str(fake_home)
        proc = subprocess.Popen(
            [str(CHIME_BIN), "--rewrite-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
        try:
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps({"type": "load", "model_dir": str(model_dir)}) + "\n")
            proc.stdin.flush()
            ready_line = proc.stdout.readline()
            ready = json.loads(ready_line)
            assert ready.get("type") == "ready", f"Worker failed to load: {ready}"
            # Wait briefly for socket bind + prefix warmup
            for _ in range(80):
                if sock_path.exists():
                    break
                time.sleep(0.05)
            time.sleep(0.35)

            results = []
            passed = 0
            keep_latencies: List[int] = []
            polish_latencies: List[int] = []
            for p in GATE5_PROBES:
                req = {
                    "draft": p["draft"],
                    "prev_commit": p["prev"],
                    "selected_text": None,
                    "rag_hits": p["ctx"],
                    "unified_polish": True,
                    "history": p["history"],
                }
                resp = call_rpc(sock_path, req)
                if resp.get("cancel"):
                    got_kind = "cancel"
                    got_text = ""
                elif resp.get("replace_prev"):
                    got_kind = "replace"
                    got_text = resp.get("repaired") or ""
                elif resp.get("repaired") is None:
                    got_kind = "keep"
                    got_text = p["draft"]
                else:
                    got_kind = "polish"
                    got_text = resp["repaired"]

                if got_kind == "keep":
                    keep_latencies.append(int(resp["total_ms"]))
                elif got_kind == "polish":
                    polish_latencies.append(int(resp["total_ms"]))

                ok = True
                reasons = []
                exp = p["expect_kind"]
                if exp == "keep":
                    # On v12 (no keep early-exit), `got_kind=="keep"` happens when edited==draft
                    if got_kind != "keep":
                        ok = False
                        reasons.append(f"expected keep, got {got_kind}: {got_text!r}")
                elif exp == "cancel":
                    if got_kind != "cancel":
                        ok = False
                        reasons.append(f"expected cancel, got {got_kind}: {got_text!r}")
                elif exp == "replace":
                    if got_kind != "replace":
                        ok = False
                        reasons.append(f"expected replace, got {got_kind}: {got_text!r}")
                elif exp == "polish":
                    if got_kind not in ("polish", "keep"):
                        ok = False
                        reasons.append(f"unexpected {got_kind}")
                for s in p.get("must_contain", []):
                    if s.lower() not in got_text.lower():
                        ok = False
                        reasons.append(f"missing {s!r}")
                for s in p.get("must_not_contain", []):
                    if s.lower() in got_text.lower():
                        ok = False
                        reasons.append(f"forbidden {s!r}")

                if ok:
                    passed += 1
                results.append(
                    {
                        "id": p["id"],
                        "axis": p["axis"],
                        "ok": ok,
                        "got_kind": got_kind,
                        "got_text": got_text,
                        "ttft_ms": resp["ttft_ms"],
                        "total_ms": resp["total_ms"],
                        "reasons": reasons,
                    }
                )
            return {
                "candidate": name,
                "passed": passed,
                "total": len(GATE5_PROBES),
                "keep_p50_ms": sorted(keep_latencies)[len(keep_latencies) // 2] if keep_latencies else None,
                "polish_p50_ms": sorted(polish_latencies)[len(polish_latencies) // 2] if polish_latencies else None,
                "results": results,
            }
        finally:
            try:
                if proc.stdin:
                    proc.stdin.write(json.dumps({"type": "shutdown"}) + "\n")
                    proc.stdin.flush()
                proc.wait(timeout=5)
            except Exception:
                proc.kill()


def main() -> None:
    candidates = [
        ("v12_soup30_shipped", BASE_REWRITE_DIR),
        ("v13_sft", pathlib.Path("/tmp/chime_v13_out/sft")),
        ("v13_dpo", pathlib.Path("/tmp/chime_v13_out/dpo")),
        ("v13_soup30", pathlib.Path("/tmp/chime_v13_out/soup_30")),
        ("v13_soup50", pathlib.Path("/tmp/chime_v13_out/soup_50")),
    ]
    summary = []
    for name, cdir in candidates:
        if not (cdir / "rewrite_lora.safetensors").is_file():
            print(f"[SKIP] {name} missing at {cdir}")
            continue
        res = evaluate_candidate(name, cdir)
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
                f"  [{mark}] {r['id']:28s} {r['got_kind']:7s} {r['total_ms']:4d}ms (ttft {r['ttft_ms']:3d}ms) -> {r['got_text']}{extra}",
                flush=True,
            )
    out_path = pathlib.Path("/tmp/chime_v13_out/gate5_mlx_comparison.json")
    out_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved full Gate-5 report -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
