#!/usr/bin/env python3
"""Zero-CU local residential multi-voice adversarial audio synthesizer for Chime Stage 2B.

Reuses `build_adversarial_scripts` & `augment_mic_audio` from `colab_synth_adversarial_pass1_v12.py`
to render universal bilingual/acronym/stutter/self-repair/homophone 16 kHz mono FLAC clips
on the local Mac (0 Colab CU, $0), using a streaming asyncio worker pool so a single slow
websocket never stalls the batch.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import sys
import time
from typing import Any, Dict

import numpy as np
import soundfile as sf

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from colab_synth_adversarial_pass1_v12 import (  # noqa: E402
    EN_VOICES,
    ZH_VOICES,
    augment_mic_audio,
    build_adversarial_scripts,
    synth_one_edge_tts,
)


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

    scripts = build_adversarial_scripts(args.total, seed=args.seed)
    pending = [s for s in scripts if s["id"] not in seen]
    print(
        f"[LocalSynth] total={len(scripts)} resumed={len(seen)} pending={len(pending)} conc={args.concurrency}",
        flush=True,
    )
    if not pending:
        print(f"[LocalSynth COMPLETE] already have {len(seen)} clips in {args.out_dir}", flush=True)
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
        rng = random.Random(args.seed + wid * 9973)
        rng_np = np.random.default_rng(args.seed + wid * 9973)
        while True:
            it = await queue.get()
            if it is None:
                queue.task_done()
                return
            voice = rng.choice(EN_VOICES if it["lang"] == "English" else ZH_VOICES)
            rate = rng.choice(("-8%", "+0%", "+0%", "+8%", "+15%"))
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
                        f"  [LocalSynth] done={stats['done']}/{args.total} failed={stats['failed']} "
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
        f"[LocalSynth COMPLETE] done={stats['done']} failed={stats['failed']} "
        f"in {el/60:.1f}m -> {args.out_dir}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v12_adv_audio"))
    ap.add_argument("--total", type=int, default=6000)
    ap.add_argument("--concurrency", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20261205)
    args = ap.parse_args()
    asyncio.run(run_all(args))


if __name__ == "__main__":
    main()
