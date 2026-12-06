#!/usr/bin/env python3
"""Zero-CU local Apple Silicon Metal Pass-1 Empirical Noise Collector.

Drives the ACTUAL production `Chime --voice-worker` binary (`Qwen3-ASR-1.7B a8e4d4` on Metal MLX)
over all pre-rendered adversarial FLAC clips in `/tmp/chime_v12_adv_audio/manifest.jsonl`, emitting
100% hardware-exact empirical Pass-1 drafts (`pass1_adversarial_v12.jsonl`) ready for Claude Haiku
Batch API labeling.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import struct
import subprocess
import sys
import time
from typing import Any, Dict, List

import numpy as np
import soundfile as sf

TAG_JSON = 1
TAG_PCM = 2
CHIME_APP_BIN = pathlib.Path.home() / "Library/Input Methods/Chime.app/Contents/MacOS/Chime"
DEFAULT_MODEL = pathlib.Path.home() / "Library/Application Support/Chime/voice-models/qwen3-asr-0.6b-a4e8d4-g64"


def write_json_frame(pipe: Any, obj: Dict[str, Any]) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    pipe.write(struct.pack("<BI", TAG_JSON, len(payload)) + payload)
    pipe.flush()


def write_pcm_frame(pipe: Any, samples: np.ndarray) -> None:
    if samples.size == 0:
        return
    raw = np.ascontiguousarray(samples, dtype="<f4").tobytes()
    pipe.write(struct.pack("<BI", TAG_PCM, len(raw)) + raw)
    pipe.flush()


def read_json_frame(pipe: Any) -> Dict[str, Any] | None:
    hdr = pipe.read(5)
    if not hdr or len(hdr) < 5:
        return None
    tag, length = struct.unpack("<BI", hdr)
    if tag != TAG_JSON:
        raise RuntimeError(f"unexpected frame tag: {tag}")
    body = pipe.read(length)
    if len(body) < length:
        raise RuntimeError("truncated frame")
    return json.loads(body.decode("utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v12_adv_audio"))
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v12_batch/pass1_adversarial_v12.jsonl"))
    ap.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL)
    ap.add_argument("--chime-bin", type=pathlib.Path, default=CHIME_APP_BIN)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()

    manifest_path = args.manifest_dir / "manifest.jsonl"
    assert manifest_path.is_file(), f"Missing {manifest_path}"
    items = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if args.limit > 0:
        items = items[: args.limit]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    if args.out.is_file():
        for ln in args.out.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                try:
                    seen.add(json.loads(ln)["id"])
                except Exception:
                    pass
    pending = [it for it in items if it["id"] not in seen]
    print(f"[LocalPass1MLX] total={len(items)} resumed={len(seen)} pending={len(pending)} model={args.model_dir}", flush=True)
    if not pending:
        print(f"[LocalPass1MLX COMPLETE] already collected {len(seen)} rows -> {args.out}", flush=True)
        return

    rng = random.Random(20261205)
    proc = subprocess.Popen(
        [str(args.chime_bin), "--voice-worker"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None
    sid = 0
    written = len(seen)
    t0 = time.perf_counter()

    try:
        with args.out.open("a", encoding="utf-8") as out_f:
            for it in pending:
                ap_file = args.manifest_dir / it["audio_file"]
                if not ap_file.is_file():
                    continue
                wav, sr = sf.read(str(ap_file), dtype="float32")
                if wav.ndim > 1:
                    wav = wav.mean(axis=1)
                if sr != 16000 or wav.size < 1600:
                    continue

                sid += 1
                inject_ctx = rng.random() < 0.50
                ctx_terms = it.get("ctx_terms") or []
                sys_prompt = f"terms: {', '.join(ctx_terms)}" if (inject_ctx and ctx_terms) else ""
                write_json_frame(
                    proc.stdin,
                    {
                        "type": "init",
                        "session_id": sid,
                        "model_dir": str(args.model_dir),
                        "system_prompt": sys_prompt,
                        "live_preview": False,
                        "max_record_secs": 180,
                        "output_style": "raw",
                        "prev_commit": "",
                    },
                )
                while True:
                    msg = read_json_frame(proc.stdout)
                    if msg is None:
                        raise RuntimeError("voice-worker exited during init")
                    if msg.get("type") == "ready" and msg.get("session_id") == sid:
                        break
                    if msg.get("type") == "error":
                        raise RuntimeError(f"worker init error: {msg}")

                for i in range(0, wav.size, 16000):
                    write_pcm_frame(proc.stdin, wav[i : i + 16000])
                write_json_frame(proc.stdin, {"type": "flush"})

                draft = ""
                pass1_ms = 0
                while True:
                    msg = read_json_frame(proc.stdout)
                    if msg is None:
                        raise RuntimeError("voice-worker exited during flush")
                    mtype = msg.get("type")
                    if mtype == "final":
                        dbg = msg.get("debug") or {}
                        draft = (dbg.get("pass1_draft") or msg.get("text") or "").strip()
                        pass1_ms = int(dbg.get("pass1_ms") or 0)
                        break
                    if mtype == "error":
                        raise RuntimeError(f"worker flush error: {msg}")

                if not draft:
                    continue
                rec = {
                    "id": it["id"],
                    "source": it["category"],
                    "lang": it["lang"],
                    "reference": it["clean_target"],
                    "spoken_script": it["spoken_script"],
                    "pass1_draft": draft,
                    "ctx_terms": ctx_terms,
                    "has_true_ctx": it["has_true_ctx"],
                    "inject_ctx_p1": inject_ctx,
                    "wav_file": it["audio_file"],
                    "audio_ms": it.get("audio_ms", int(round(wav.size * 1000.0 / 16000.0))),
                    "pass1_ms": pass1_ms,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
                if written % 200 == 0:
                    out_f.flush()
                    el = time.perf_counter() - t0
                    done_now = written - len(seen)
                    print(
                        f"  [LocalPass1MLX] written={written}/{len(items)} "
                        f"rate={done_now/max(0.1, el):.1f} utt/s last_p1={pass1_ms}ms elapsed={el/60:.1f}m",
                        flush=True,
                    )
            out_f.flush()
    finally:
        try:
            write_json_frame(proc.stdin, {"type": "shutdown"})
            proc.wait(timeout=5)
        except Exception:
            proc.kill()

    el = time.perf_counter() - t0
    print(f"[LocalPass1MLX COMPLETE] written={written}/{len(items)} in {el/60:.1f}m -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
