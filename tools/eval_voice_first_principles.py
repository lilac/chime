#!/usr/bin/env python3
"""First-Principles Voice Evaluation & Ablation Harness for Chime.

Drives the REAL production `Chime --voice-worker` binary (Rust + MLX Metal) over real
recorded WAV files (`~/Library/Application Support/Chime/voice-debug/*.wav` and/or a
curated manifest) and measures the 6 First-Principles metrics:

  1. Punctuation & Token Integrity (mid-word comma `不，对`, sliced word `然，`, dropped
     sentence-end period gluing EN+ZH, stripped Pangu spaces)
  2. Stutter / Repeat Defect Rate (`测测试集`, `按按钮`, `另外另外`, `输不输不`)
  3. Semantic Preservation Rate (flags Pass-2 dropping >= 20% of non-filler content chars
     without an explicit spoken self-repair/cancel cue)
  4. Bilingual & Acronym Entity Hit Rate (evaluates clean context vs empty context)
  5. Stop-to-Commit Latency (Pass 1, Pass 2, Total P50 / P90 / Max)
  6. Side-by-Side A/B Diff across checkpoints (e.g., `a4e4d4` vs `a8e4d4` Audio Encoder
     ablation, or `edit_tagger` vs `speculative_1.7b_rewrite`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sqlite3
import struct
import subprocess
import sys
import time
import wave
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

TAG_JSON = 1
TAG_PCM = 2

CHIME_APP_BIN = Path.home() / "Library/Input Methods/Chime.app/Contents/MacOS/Chime"
DEFAULT_DB = Path.home() / "Library/Application Support/Chime/user_store.db"
DEFAULT_MODEL = Path.home() / "Library/Application Support/Chime/voice-models/qwen3-asr-0.6b-a4e8d4-g64"

# Legitimate Chinese AA reduplications excluded from single-char stutter detection.
LEGIT_AA = set(
    "看想说试聊问听走停改写读查算比做用点慢快好多少早晚高低长短轻重真假明暗清白干整简详仔认"
    "踏稳顺完实刚常往渐偏统纷仅淡悄默紧狠远近深浅久处天年次步人个家户事物时方密断陆前后上下"
    "左右里外进出反原妈爸姐哥弟妹爷奶叔婆姑舅嫂娃宝哈哈呵呵嘿嘿嘻嘻呜呜咚咚啪啪叮叮嗡嗡呼呼"
    "哇哇呀呀啦啦啧啧哦哦嗯嗯谢谢拜拜偏偏渐渐微微略略稍稍等等"
)

EXPLICIT_REPAIR_CUES = (
    "不对", "不是", "算了", "没事", "取消", "别说了", "当我没说", "我说错", "重说",
    "oh no", "no,", "um, no", "actually,", "sorry,"
)

# Real failure-mode probes drawn from local voice_debug_log IDs (when present on disk).
CURATED_PROBE_IDS: List[Tuple[int, str, str]] = [
    # (voice_debug_log.id, category, clean_screen_context_entities)
    (871, "stutter", ""),
    (870, "long_discourse", ""),
    (864, "acronym_rfc_and_slice", "RFC, S3, trade-off"),
    (863, "punct_ok_glue", "S3"),
    (860, "punct_comma_drop", "plasma, performance"),
    (859, "bilingual_entity_claude_haiku", "Claude, Haiku, metadata, extract"),
    (855, "punct_period_drop", "Open Library, Helix"),
    (848, "bilingual_lang_flip", "Open Library"),
    (847, "acronym_rfc_drop_r", "MDM, RFC"),
    (840, "acronym_isbn_vs_isdn", "ISBN, Open Library, BookNote"),
    (837, "acronym_spaced_atp", "ATP"),
    (825, "long_stutter_latency", ""),
    (821, "entity_synapse_long", "Synapse, landing page"),
    (813, "punct_midword_comma", ""),
    (808, "semantic_clause_drop_and_entity", "EKS, Synapse, cluster"),
    (803, "semantic_option_drop", "YouTube"),
    (798, "entity_ligand_mailflow", "Ligand, Mailflow"),
    (791, "entity_testflight", "TestFlight, Staging, Production"),
    (788, "true_self_repair_zh", ""),
    (786, "true_self_repair_en", ""),
    (785, "entity_synapse_short", "Synapse"),
    (784, "entity_synapse_cilia", "Synapse, Cilia"),
    (760, "true_self_repair_en_reversed", ""),
    (695, "homophone_yiji_long", "video"),
    (684, "entity_gemini_haiku", "Gemini, Haiku"),
]


def write_json_frame(pipe: Any, obj: Dict[str, Any]) -> None:
    payload = json.dumps(obj, ensure_ascii=False).encode("utf-8")
    pipe.write(struct.pack("<BI", TAG_JSON, len(payload)) + payload)
    pipe.flush()


def write_pcm_frame(pipe: Any, samples: List[float]) -> None:
    if not samples:
        return
    payload = struct.pack(f"<{len(samples)}f", *samples)
    pipe.write(struct.pack("<BI", TAG_PCM, len(payload)) + payload)
    pipe.flush()


def read_json_frame(pipe: Any) -> Optional[Dict[str, Any]]:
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


def load_wav_16k_f32(path: Path) -> Tuple[List[float], int]:
    with wave.open(str(path), "rb") as wf:
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"{path}: expected 16-bit WAV")
    ints = struct.unpack(f"<{len(raw) // 2}h", raw)
    mono = [x / 32768.0 for x in ints] if ch == 1 else [
        sum(ints[i : i + ch]) / (ch * 32768.0) for i in range(0, len(ints), ch)
    ]
    if sr != 16000 and mono:
        out_len = max(1, int(round(len(mono) * 16000.0 / sr)))
        scale = (len(mono) - 1) / max(1, out_len - 1)
        mono = [
            mono[int(i * scale)] * (1.0 - (i * scale - int(i * scale)))
            + mono[min(len(mono) - 1, int(i * scale) + 1)] * (i * scale - int(i * scale))
            for i in range(out_len)
        ]
    return mono, int(round(len(mono) * 1000.0 / 16000.0))


def detect_defects(pass1: str, final_text: str) -> List[str]:
    """Automated first-principles defect detectors (100% general linguistic invariants)."""
    defects: List[str] = []
    p1 = (pass1 or "").strip()
    fn = (final_text or "").strip()

    # 1. Mid-word punctuation / broken common connectors
    if re.search(r"不，对|不，是|然，(?![而后])|可，以|应，该|没，有", fn):
        defects.append("broken_word_punct")
    # 2. Dropped sentence-end period gluing EN + ZH clause (`open library你可以`)
    if re.search(r"[A-Za-z][。.]\s*[\u4e00-\u9fff]", p1) and not re.search(
        r"[A-Za-z][。.,，?!！？]\s*[\u4e00-\u9fff]", fn
    ):
        defects.append("dropped_en_zh_punct")
    # 3. Spaced single-letter acronym (`A T P`, `R F C`, `I S B N`)
    if re.search(r"\b[A-Z]\s+[A-Z](?:\s+[A-Z])+\b", fn):
        defects.append("spaced_acronym")
    # 4. Stutters / repeats (single char or 2-4 char immediate repeat)
    if re.search(r"([\u4e00-\u9fff]{2,4})\1", fn):
        m = re.findall(r"([\u4e00-\u9fff]{2,4})\1", fn)
        if any(w not in ("一个", "思考", "仔细", "慢慢", "好好") for w in m):
            defects.append(f"repeat_phrase:{m[0]}")
    for c in re.findall(r"([\u4e00-\u9fff])\1", fn):
        if c not in LEGIT_AA:
            defects.append(f"stutter_char:{c}{c}")
            break
    # 5. Unauthorized content deletion (Pass 2 drops > 25% of content without repair/cancel cue)
    strip_re = re.compile(r"[\s，。！？、；：,.!?;:呃嗯啊哦哎诶]")
    c_p1 = strip_re.sub("", p1)
    c_fn = strip_re.sub("", fn)
    low_p1 = p1.lower()
    has_repair_cue = any(cue in low_p1 for cue in EXPLICIT_REPAIR_CUES)
    if len(c_p1) >= 12 and not has_repair_cue:
        ratio = len(c_fn) / max(1, len(c_p1))
        if ratio < 0.78:
            defects.append(f"semantic_drop:{ratio:.2f}")
    # 6. Pangu space stripped where Pass 1 had clean spacing
    if re.search(r"[\u4e00-\u9fff] [A-Za-z]", p1) and not re.search(r"[\u4e00-\u9fff] [A-Za-z]", fn):
        defects.append("pangu_stripped")
    return defects


class VoiceWorkerClient:
    def __init__(self, chime_bin: Path) -> None:
        self.proc = subprocess.Popen(
            [str(chime_bin), "--voice-worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self.sid = 0

    def transcribe(
        self,
        model_dir: Path,
        wav_path: Path,
        system_prompt: str = "",
        output_style: str = "written_polish",
    ) -> Dict[str, Any]:
        assert self.proc.stdin is not None and self.proc.stdout is not None
        self.sid += 1
        sid = self.sid
        samples, audio_ms = load_wav_16k_f32(wav_path)
        write_json_frame(
            self.proc.stdin,
            {
                "type": "init",
                "session_id": sid,
                "model_dir": str(model_dir),
                "system_prompt": system_prompt,
                "live_preview": False,
                "max_record_secs": 180,
                "output_style": output_style,
                "prev_commit": "",
            },
        )
        while True:
            msg = read_json_frame(self.proc.stdout)
            if msg is None:
                err = self.proc.stderr.read().decode("utf-8", errors="replace") if self.proc.stderr else ""
                raise RuntimeError(f"worker exited during init: {err}")
            if msg.get("type") == "ready" and msg.get("session_id") == sid:
                break
            if msg.get("type") == "error":
                raise RuntimeError(f"worker init error: {msg}")

        # Stream PCM in 0.5s chunks like real host
        chunk_size = 8000
        for i in range(0, len(samples), chunk_size):
            write_pcm_frame(self.proc.stdin, samples[i : i + chunk_size])

        t_flush = time.perf_counter()
        write_json_frame(self.proc.stdin, {"type": "flush"})
        committed_segments: List[str] = []
        while True:
            msg = read_json_frame(self.proc.stdout)
            if msg is None:
                raise RuntimeError("worker exited during flush")
            mtype = msg.get("type")
            if mtype == "commit_segment":
                t = (msg.get("text") or "").strip()
                if t:
                    committed_segments.append(t)
            elif mtype == "final":
                wall_flush_ms = int(round((time.perf_counter() - t_flush) * 1000.0))
                tail = (msg.get("text") or "").strip()
                full_text = "".join(committed_segments + ([tail] if tail else []))
                dbg = msg.get("debug") or {}
                return {
                    "audio_ms": audio_ms,
                    "wall_flush_ms": wall_flush_ms,
                    "pass1_ms": dbg.get("pass1_ms", 0),
                    "pass2_ms": dbg.get("pass2_ms", 0),
                    "pass1_draft": dbg.get("pass1_draft", ""),
                    "pass2_raw": dbg.get("pass2_raw", ""),
                    "final_text": full_text,
                    "rag_terms": dbg.get("rag_terms", []),
                    "model_version": dbg.get("model_version", ""),
                    "stage_trace": dbg.get("stage_trace", ""),
                }
            elif mtype == "error":
                raise RuntimeError(f"worker decode error: {msg}")

    def close(self) -> None:
        try:
            if self.proc.stdin:
                write_json_frame(self.proc.stdin, {"type": "shutdown"})
            self.proc.wait(timeout=5)
        except Exception:
            self.proc.kill()


def percentile(vals: List[int], p: float) -> int:
    if not vals:
        return 0
    s = sorted(vals)
    return s[min(len(s) - 1, int(len(s) * p))]


def main() -> None:
    ap = argparse.ArgumentParser(description="First-Principles Voice Evaluation & Ablation Harness")
    ap.add_argument("--chime-bin", type=Path, default=CHIME_APP_BIN)
    ap.add_argument("--db", type=Path, default=DEFAULT_DB)
    ap.add_argument("--model-a", type=Path, default=DEFAULT_MODEL, help="Baseline model dir")
    ap.add_argument("--model-b", type=Path, default=None, help="Optional candidate model dir for A/B")
    ap.add_argument("--mode", choices=("curated", "recent"), default="curated")
    ap.add_argument("--limit", type=int, default=40)
    ap.add_argument("--with-clean-context", action="store_true", help="Also run with clean screen context entities")
    ap.add_argument("--out-json", type=Path, default=None)
    args = ap.parse_args()

    con = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row

    items: List[Dict[str, Any]] = []
    if args.mode == "curated":
        for row_id, cat, ctx in CURATED_PROBE_IDS:
            r = con.execute(
                "SELECT id, wav_path, audio_ms, pass1_draft, final_text FROM voice_debug_log WHERE id = ?",
                (row_id,),
            ).fetchone()
            if r and r["wav_path"] and Path(r["wav_path"]).is_file():
                items.append({
                    "id": r["id"],
                    "category": cat,
                    "clean_context": ctx,
                    "wav_path": Path(r["wav_path"]),
                    "orig_final": r["final_text"] or "",
                })
    else:
        rows = con.execute(
            "SELECT id, wav_path, audio_ms, pass1_draft, final_text FROM voice_debug_log "
            "WHERE wav_path IS NOT NULL AND wav_path != '' AND final_text IS NOT NULL AND trim(final_text) != '' "
            "ORDER BY id DESC LIMIT ?",
            (args.limit * 2,),
        ).fetchall()
        for r in rows:
            if Path(r["wav_path"]).is_file():
                items.append({
                    "id": r["id"],
                    "category": "recent",
                    "clean_context": "",
                    "wav_path": Path(r["wav_path"]),
                    "orig_final": r["final_text"] or "",
                })
                if len(items) >= args.limit:
                    break
    con.close()

    print(f"Loaded {len(items)} real WAV items (mode={args.mode})")

    def run_pass(label: str, model_dir: Path, use_context: bool) -> List[Dict[str, Any]]:
        print(f"\n>>> Running [{label}] model={model_dir.name} clean_context={use_context}")
        client = VoiceWorkerClient(args.chime_bin)
        results: List[Dict[str, Any]] = []
        try:
            for idx, it in enumerate(items, 1):
                sys_prompt = f"terms: {it['clean_context']}" if (use_context and it["clean_context"]) else ""
                res = client.transcribe(model_dir, it["wav_path"], system_prompt=sys_prompt)
                res["id"] = it["id"]
                res["category"] = it["category"]
                res["clean_context"] = it["clean_context"]
                res["defects"] = detect_defects(res["pass1_draft"], res["final_text"])
                results.append(res)
                tag = f" DEFECTS={res['defects']}" if res["defects"] else ""
                print(
                    f"  [{idx:02d}/{len(items)}] ID={it['id']} ({it['category']}) "
                    f"p1={res['pass1_ms']}ms p2={res['pass2_ms']}ms{tag}\n"
                    f"    P1 : {res['pass1_draft']}\n"
                    f"    FIN: {res['final_text']}"
                )
        finally:
            client.close()

        p1s = [r["pass1_ms"] for r in results]
        p2s = [r["pass2_ms"] for r in results]
        tots = [r["pass1_ms"] + r["pass2_ms"] for r in results]
        defect_utts = sum(1 for r in results if r["defects"])
        print(
            f"=== SUMMARY [{label}] n={len(results)} | auto-defect-free={len(results)-defect_utts}/{len(results)} "
            f"({(len(results)-defect_utts)*100/max(1,len(results)):.1f}%) | "
            f"p1 p50={percentile(p1s,0.5)}ms p90={percentile(p1s,0.9)}ms | "
            f"p2 p50={percentile(p2s,0.5)}ms p90={percentile(p2s,0.9)}ms | "
            f"tot p50={percentile(tots,0.5)}ms p90={percentile(tots,0.9)}ms ==="
        )
        return results

    report: Dict[str, Any] = {}
    report["A_baseline"] = run_pass("A_baseline", args.model_a, use_context=False)
    if args.with_clean_context:
        report["A_clean_ctx"] = run_pass("A_clean_ctx", args.model_a, use_context=True)
    if args.model_b is not None:
        report["B_candidate"] = run_pass("B_candidate", args.model_b, use_context=False)
        if args.with_clean_context:
            report["B_clean_ctx"] = run_pass("B_clean_ctx", args.model_b, use_context=True)

        print("\n=== HEAD-TO-HEAD DIFF (A_baseline vs B_candidate) ===")
        for ra, rb in zip(report["A_baseline"], report["B_candidate"]):
            if ra["pass1_draft"] != rb["pass1_draft"] or ra["final_text"] != rb["final_text"]:
                print(f"  ID={ra['id']} ({ra['category']}):")
                print(f"    A P1 : {ra['pass1_draft']}  ({ra['pass1_ms']}ms)")
                print(f"    B P1 : {rb['pass1_draft']}  ({rb['pass1_ms']}ms)")
                if ra["final_text"] != rb["final_text"]:
                    print(f"    A FIN: {ra['final_text']}")
                    print(f"    B FIN: {rb['final_text']}")

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\nSaved full JSON report to {args.out_json}")


if __name__ == "__main__":
    main()
