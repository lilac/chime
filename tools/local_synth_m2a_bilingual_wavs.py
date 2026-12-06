#!/usr/bin/env python3
"""
M2-A Zero-CU local multi-voice bilingual short-English-tech-word & context-following
audio synthesizer for `Qwen3-ASR-1.7B a8e4d4` Pass 1 LoRA.

Targets the exact acoustic failure class observed on real voice recordings:
  - Short 1-2 syllable English technical words inside Mandarin speech (`debug`, `lib`, `git`,
    `sql`, `cli`, `diff`, `mock`, `hook`, `flag`, `sync`, `clippy`, `cargo`, `rust`, `swift`, ...)
    misheard by base ASR as Chinese homophones (`第八个`, `bug个`, `leave`, `clipping`).
  - Context-prompt following: 60% with the true term in `ctx_terms` + distractors, 25% with
    zero prompt hint (pure intrinsic bilingual acoustics), 15% everyday Chinese with pure
    distractor terms (enforces 0% distractor hallucination).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np
import soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from colab_synth_adversarial_pass1_v12 import (  # noqa: E402
    EN_VOICES,
    ZH_VOICES,
    augment_mic_audio,
    synth_one_edge_tts,
)

SHORT_TECH_TERMS: Tuple[str, ...] = (
    "debug", "lib", "git", "sql", "cli", "ssh", "api", "sdk", "diff", "mock",
    "hook", "flag", "sync", "vim", "env", "log", "bug", "tag", "ref", "dev",
    "ops", "mac", "ios", "web", "app", "cpu", "gpu", "ram", "ssd", "url",
    "uri", "dns", "tls", "tcp", "udp", "jwt", "zip", "tar", "csv", "xml",
    "toml", "yaml", "json", "rust", "go", "node", "bun", "npm", "pip", "uv",
    "brew", "make", "lint", "test", "build", "push", "pull", "merge", "stash",
    "branch", "commit", "rebase", "deploy", "docker", "redis", "kafka", "nginx",
    "proxy", "cache", "token", "chunk", "batch", "quant", "lora", "clippy",
    "cargo", "swift", "xcode", "metal", "kernel", "socket", "daemon", "worker",
    "thread", "mutex", "async", "await", "stream", "buffer", "prefix", "suffix",
    "schema", "struct", "enum", "trait", "crate", "module", "import", "export",
    "config", "status", "metric", "trace", "panic", "error", "crash", "stack",
    "heap", "frame", "pixel", "audio", "voice", "codec", "pitch", "noise",
    "pause", "flush", "reset", "drain", "probe", "route", "queue", "event",
    "state", "scope", "layer", "index", "query", "parse", "fetch", "patch",
    "draft", "score", "guard", "check", "clean", "strip", "split", "join",
    "slice", "clone", "retry", "limit", "quota", "cloud", "local", "linux",
    "shell", "bash", "zsh", "grep", "curl", "http", "https", "oauth", "grpc",
    "rest", "graph", "table", "field", "model", "prompt", "output", "input",
    "input", "target", "script", "binary", "bundle", "plugin", "client", "server",
    "release", "version", "feature", "hotfix", "review", "format", "minify", "render",
)

BILINGUAL_TEMPLATES: Tuple[str, ...] = (
    "你帮我看一下这个 {t1} 的日志到底报了什么错。",
    "刚才跑 {t1} 的时候卡住了，顺便查一下 {t2} 的配置。",
    "我觉得可以把 {t1} 这一块拆出来，单独放到 {t2} 里面。",
    "先把 {t1} 的改动提交一下，然后再用 {t2} 验证一遍。",
    "这里有个很奇怪的问题，{t1} 在本地正常，但切到 {t2} 就超时了。",
    "我打开 {t1} 看了一下，发现 {t2} 里面的参数没传进去。",
    "待会儿我们一起排查一下 {t1} 内存占用偏高的原因。",
    "你试着在终端里重新跑一下 {t1}，看看 {t2} 还会不会报警。",
    "这个功能依赖最新的 {t1} 接口，旧版本的 {t2} 已经不兼容了。",
    "把 {t1} 里面的缓存清掉之后，{t2} 的响应速度明显快多了。",
    "我们在 {t1} 分支上把 {t2} 的单元测试都补齐了。",
    "你看 {t1} 返回的数据结构，是不是少了一个 {t2} 字段？",
    "如果 {t1} 这一步失败了，就自动回退到默认的 {t2} 逻辑。",
    "明天上线前记得把 {t1} 的开关打开，同时盯紧 {t2} 监控。",
    "这一段代码写得很干净，直接过 {t1} 和 {t2} 检查就行。",
    "我刚把 {t1} 升级到了最新版本，{t2} 编译一次就通过了。",
    "能不能给 {t1} 加一个开关，默认跳过 {t2} 的耗时步骤？",
    "刚才复现了那个 {t1} 崩溃，堆栈正好停在 {t2} 那一行。",
)

SINGLE_TERM_TEMPLATES: Tuple[str, ...] = (
    "你好好看看 {t1} 日志，再想想怎么解决。",
    "先把 {t1} 跑通，其他优化放到下一步。",
    "我在 {t1} 目录下新建了一个测试文件。",
    "今天下午重点把 {t1} 的性能瓶颈压下来。",
    "这个问题其实是 {t1} 默认配置引起的。",
    "刚拉完代码，跑了一下 {t1} 全绿通过。",
    "能不能在 {t1} 里加一条更清晰的错误提示？",
    "把 {t1} 的超时时间稍微调大一点再试试。",
)

EVERYDAY_DISTRACTOR_SENTENCES: Tuple[str, ...] = (
    "今天下午天气还不错，吃完午饭出去散散步吧。",
    "明天早上九点半开会，记得提前五分钟到会议室。",
    "这家咖啡店的拿铁味道很醇厚，下次可以再点一杯。",
    "周末打算把书房收拾一下，顺便整理一下旧书架。",
    "刚才看了一下高铁票，周五晚上那班已经快卖完了。",
    "最近晚上降温比较明显，出门记得多穿一件外套。",
    "这份方案的逻辑很清晰，再补充两个案例就更完整了。",
    "你帮我确认一下快递到了没有，前台说刚才签收了。",
    "昨天那场电影节奏很紧凑，结尾的反转出乎意料。",
    "先把紧急的事情处理完，不着急的可以留到明天再做。",
)


def build_m2a_scripts(total: int, seed: int = 20261206) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    terms = list(dict.fromkeys(SHORT_TECH_TERMS))
    out: List[Dict[str, Any]] = []
    n_with_ctx = int(round(total * 0.60))
    n_no_ctx = int(round(total * 0.25))
    n_distractor = total - n_with_ctx - n_no_ctx

    for i in range(n_with_ctx):
        t1, t2 = rng.sample(terms, 2)
        if i % 3 == 0:
            text = rng.choice(SINGLE_TERM_TEMPLATES).format(t1=t1)
            true_terms = [t1]
        else:
            text = rng.choice(BILINGUAL_TEMPLATES).format(t1=t1, t2=t2)
            true_terms = [t1, t2]
        distractors = [t for t in rng.sample(terms, 6) if t not in true_terms][: rng.randint(2, 4)]
        ctx = true_terms + distractors
        rng.shuffle(ctx)
        out.append(
            {
                "id": f"m2a_ctx_{i:05d}",
                "category": "bilingual_ctx_follow",
                "lang": "Chinese",
                "spoken_script": text,
                "clean_target": text,
                "ctx_terms": ctx,
                "has_true_ctx": True,
            }
        )

    for i in range(n_no_ctx):
        t1, t2 = rng.sample(terms, 2)
        if i % 3 == 0:
            text = rng.choice(SINGLE_TERM_TEMPLATES).format(t1=t1)
        else:
            text = rng.choice(BILINGUAL_TEMPLATES).format(t1=t1, t2=t2)
        out.append(
            {
                "id": f"m2a_bare_{i:05d}",
                "category": "bilingual_bare_acoustic",
                "lang": "Chinese",
                "spoken_script": text,
                "clean_target": text,
                "ctx_terms": [],
                "has_true_ctx": False,
            }
        )

    for i in range(n_distractor):
        text = rng.choice(EVERYDAY_DISTRACTOR_SENTENCES)
        distractors = rng.sample(terms, rng.randint(3, 5))
        out.append(
            {
                "id": f"m2a_dist_{i:05d}",
                "category": "distractor_immunity",
                "lang": "Chinese",
                "spoken_script": text,
                "clean_target": text,
                "ctx_terms": distractors,
                "has_true_ctx": False,
            }
        )
    rng.shuffle(out)
    return out


async def run_all(args: argparse.Namespace) -> None:
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / "manifest.jsonl"
    seen: set[str] = set()
    if manifest.is_file():
        for ln in manifest.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    seen.add(json.loads(ln)["id"])
                except Exception:
                    pass

    scripts = build_m2a_scripts(args.total, seed=args.seed)
    pending = [s for s in scripts if s["id"] not in seen]
    print(
        f"[M2A-Synth] total={len(scripts)} resumed={len(seen)} pending={len(pending)} conc={args.concurrency}",
        flush=True,
    )
    if not pending:
        return

    queue: asyncio.Queue[Dict[str, Any] | None] = asyncio.Queue()
    for it in pending:
        queue.put_nowait(it)
    for _ in range(args.concurrency):
        queue.put_nowait(None)

    sem = asyncio.Semaphore(args.concurrency)
    t0 = time.perf_counter()
    resumed = len(seen)
    stats = {"done": resumed, "failed": 0, "written_since_log": 0}
    mf = manifest.open("a", encoding="utf-8")

    async def worker(wid: int) -> None:
        rng = random.Random(args.seed + wid * 7919)
        rng_np = np.random.default_rng(args.seed + wid * 7919)
        while True:
            it = await queue.get()
            if it is None:
                queue.task_done()
                return
            voice = rng.choice(EN_VOICES if it["lang"] == "English" else ZH_VOICES)
            rate = rng.choice(("-5%", "+0%", "+0%", "+8%", "+15%"))
            try:
                w = await asyncio.wait_for(
                    synth_one_edge_tts(it["spoken_script"], voice, rate, sem),
                    timeout=18.0,
                )
            except Exception:
                w = None
            if w is None or w.size < 1600:
                stats["failed"] += 1
            else:
                aug = augment_mic_audio(w, rng_np)
                fname = f"{it['id']}.flac"
                sf.write(str(args.out_dir / fname), aug, 16000, format="FLAC", subtype="PCM_16")
                rec = {**it, "audio_file": fname, "audio_ms": int(round(aug.size * 1000.0 / 16000.0))}
                mf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                stats["done"] += 1
                stats["written_since_log"] += 1
                if stats["written_since_log"] >= 100:
                    mf.flush()
                    stats["written_since_log"] = 0
                    el = time.perf_counter() - t0
                    rate_s = (stats["done"] - resumed) / max(0.1, el)
                    print(
                        f"  [M2A-Synth] done={stats['done']}/{args.total} failed={stats['failed']} "
                        f"rate={rate_s:.1f} clips/s elapsed={el/60:.1f}m",
                        flush=True,
                    )
            queue.task_done()

    try:
        await asyncio.gather(*(worker(i) for i in range(args.concurrency)))
    finally:
        mf.flush()
        mf.close()

    el = time.perf_counter() - t0
    print(
        f"[M2A-Synth COMPLETE] done={stats['done']} failed={stats['failed']} in {el/60:.1f}m -> {args.out_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_m2a_adv_audio"))
    ap.add_argument("--total", type=int, default=3600)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--seed", type=int, default=20261206)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
