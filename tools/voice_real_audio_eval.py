#!/usr/bin/env python3
"""Real-audio offline voice evaluation harness with stratified sampling and bootstrap 95% CIs
(`clade:RFC-64` M0.6).

Privacy guarantee:
  - Reads `user_store.db` in strict read-only URI mode and local `voice-debug/*.wav` /
    `voice-golden/` clips.
  - Writes manifests and per-utterance outputs strictly to local `/tmp/chime_voice_eval/` (never
    committed to git or uploaded). Only aggregate summary metrics belong in release gates.

Subcommands:
  1. `sample`: Build a stratified manifest from local flight-recorder clips + golden clips.
     Supports optional `--teacher-cmd` for offline pseudo-labeling while preserving separate
     `teacher_ref` and `verified_ref` fields so human review can track teacher error rate.
  2. `eval`: Evaluate a JSONL manifest (using existing `hyp` / live `voice_debug_log` outputs or an
     offline inference runner command) and report:
       - CER (character error rate) with bootstrap 95% CI, overall and per stratum
       - Hotword recall with bootstrap 95% CI
       - Distractor false-insertion rate with bootstrap 95% CI
       - Swallow rate (empty/severely truncated output on non-empty reference) with bootstrap 95% CI
       - Pass-2 latency p50 / p90 / p99 and release gate pass/fail
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import re
import sqlite3
import subprocess
import sys
import wave
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_DB = pathlib.Path.home() / "Library/Application Support/Chime/user_store.db"
DEFAULT_DEBUG_DIR = pathlib.Path.home() / "Library/Application Support/Chime/voice-debug"
DEFAULT_GOLDEN_DIR = pathlib.Path.home() / "Library/Application Support/Chime/voice-golden"
DEFAULT_OUT_DIR = pathlib.Path("/tmp/chime_voice_eval")

DISTRACTOR_TERMS = ("A100", "G5", "GPU", "clade", "agents.md", "Kubernetes", "PostgreSQL")


def norm_cer(s: str) -> str:
    s = s.lower().strip()
    return re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\-]+", "", s)


def edit_distance(a: str, b: str) -> int:
    m, n = len(a), len(b)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        ac = a[i - 1]
        for j in range(1, n + 1):
            cost = 0 if ac == b[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n]


def cer_pair(ref: str, hyp: str) -> Tuple[int, int]:
    r, h = norm_cer(ref), norm_cer(hyp)
    if not r:
        return (len(h), 0)
    return (edit_distance(r, h), len(r))


def wav_rms_and_duration_ms(wav_path: pathlib.Path) -> Tuple[float, int]:
    try:
        with wave.open(str(wav_path), "rb") as wf:
            nframes = wf.getnframes()
            sr = wf.getframerate() or 16000
            sw = wf.getsampwidth()
            raw = wf.readframes(min(nframes, sr * 60))
            dur_ms = int(round(1000.0 * nframes / sr))
            if sw == 2 and raw:
                import array

                samples = array.array("h")
                samples.frombytes(raw)
                if samples:
                    sq = sum((x / 32768.0) ** 2 for x in samples)
                    return (math.sqrt(sq / len(samples)), dur_ms)
            return (0.0, dur_ms)
    except Exception:
        return (0.0, 0)


def classify_stratum(text: str, audio_ms: int, rms: float) -> Dict[str, str]:
    has_cjk = any("\u4e00" <= c <= "\u9fff" for c in text)
    has_en = bool(re.search(r"[A-Za-z]{2,}", text))
    if has_cjk and has_en:
        lang = "code_switch"
    elif has_en:
        lang = "english"
    else:
        lang = "mandarin"

    if audio_ms < 3000:
        dur = "short_lt3s"
    elif audio_ms < 12000:
        dur = "medium_3_12s"
    else:
        dur = "long_ge12s"

    snr = "quiet_low_rms" if rms < 0.015 else ("loud_rms" if rms >= 0.06 else "normal_rms")
    return {"lang": lang, "duration": dur, "acoustic": snr}


def bootstrap_ci(
    values: Sequence[float],
    weights: Optional[Sequence[float]] = None,
    n_boot: int = 1000,
    seed: int = 20261206,
) -> Dict[str, float]:
    n = len(values)
    if n == 0:
        return {"mean": 0.0, "ci95_low": 0.0, "ci95_high": 0.0}
    if weights is None:
        point = sum(values) / n
    else:
        wsum = sum(weights)
        point = (sum(values) / wsum) if wsum > 0 else 0.0
    if n == 1:
        return {"mean": round(point, 4), "ci95_low": round(point, 4), "ci95_high": round(point, 4)}
    rng = random.Random(seed)
    boots: List[float] = []
    for _ in range(n_boot):
        idxs = [rng.randrange(n) for _ in range(n)]
        if weights is None:
            boots.append(sum(values[i] for i in idxs) / n)
        else:
            ws = sum(weights[i] for i in idxs)
            boots.append((sum(values[i] for i in idxs) / ws) if ws > 0 else 0.0)
    boots.sort()
    lo = boots[int(0.025 * n_boot)]
    hi = boots[min(n_boot - 1, int(0.975 * n_boot))]
    return {"mean": round(point, 4), "ci95_low": round(lo, 4), "ci95_high": round(hi, 4)}


def cmd_sample(args: argparse.Namespace) -> None:
    out_dir: pathlib.Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = out_dir / "manifest.jsonl"

    records: List[dict] = []
    seen_wavs = set()

    # 1. Include golden clips first if present
    golden_meta = args.golden_dir / "manifest.jsonl"
    if golden_meta.is_file():
        for line in golden_meta.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            wav = pathlib.Path(obj.get("wav_path", ""))
            if not wav.is_absolute():
                wav = args.golden_dir / wav
            if wav.is_file():
                seen_wavs.add(str(wav.resolve()))
                rms, dur_ms = wav_rms_and_duration_ms(wav)
                ref = (obj.get("verified_ref") or obj.get("ref") or obj.get("expected") or "").strip()
                records.append(
                    {
                        "id": f"golden_{len(records)}",
                        "source": "golden",
                        "wav_path": str(wav.resolve()),
                        "audio_ms": dur_ms,
                        "rms": round(rms, 5),
                        "stratum": classify_stratum(ref, dur_ms, rms),
                        "hotwords": obj.get("hotwords", []),
                        "distractors": list(DISTRACTOR_TERMS),
                        "pass1_draft": obj.get("pass1_draft", ""),
                        "final_text": obj.get("final_text", ""),
                        "pass1_ms": obj.get("pass1_ms", 0),
                        "pass2_ms": obj.get("pass2_ms", 0),
                        "teacher_ref": obj.get("teacher_ref", ""),
                        "verified_ref": ref,
                        "user_edited": False,
                    }
                )

    # 2. Sample flight-recorder entries with existing WAV files from read-only user_store.db
    if args.db.is_file():
        conn = sqlite3.connect(f"file:{args.db}?mode=ro", uri=True)
        cur = conn.cursor()
        # Check if user edited voice commits in input_timeline (highest-signal review priority)
        edited_ids = set()
        try:
            for (vlid,) in cur.execute(
                "SELECT voice_log_id FROM input_timeline WHERE voice_log_id > 0 AND diff_old != '' AND diff_new != ''"
            ).fetchall():
                edited_ids.add(int(vlid))
        except sqlite3.OperationalError:
            pass

        rows = cur.execute(
            """
            SELECT id, audio_ms, pass1_ms, pass2_ms, pass1_draft, rag_terms, final_text, wav_path
            FROM voice_debug_log
            WHERE wav_path != ''
            ORDER BY id DESC
            LIMIT ?
            """,
            (args.max_samples * 3,),
        ).fetchall()
        conn.close()

        for row in rows:
            if len(records) >= args.max_samples:
                break
            rid, audio_ms, p1_ms, p2_ms, p1_draft, rag_terms, final_text, wav_raw = row
            wav = pathlib.Path(wav_raw)
            if not wav.is_file():
                alt = args.debug_dir / wav.name
                if alt.is_file():
                    wav = alt
                else:
                    continue
            key = str(wav.resolve())
            if key in seen_wavs:
                continue
            seen_wavs.add(key)
            rms, measured_ms = wav_rms_and_duration_ms(wav)
            eff_ms = int(audio_ms or measured_ms)
            text_for_strat = (final_text or p1_draft or "").strip()
            hotwords = [t.strip() for t in (rag_terms or "").split(",") if t.strip()]
            rec = {
                "id": f"fr_{rid}",
                "source": "flight_recorder",
                "wav_path": key,
                "audio_ms": eff_ms,
                "rms": round(rms, 5),
                "stratum": classify_stratum(text_for_strat, eff_ms, rms),
                "hotwords": hotwords,
                "distractors": list(DISTRACTOR_TERMS),
                "pass1_draft": p1_draft or "",
                "final_text": final_text or "",
                "pass1_ms": int(p1_ms or 0),
                "pass2_ms": int(p2_ms or 0),
                "teacher_ref": "",
                "verified_ref": "",
                "user_edited": int(rid) in edited_ids,
            }
            records.append(rec)

    # Prioritize user-edited clips first for human verification
    records.sort(key=lambda r: (0 if r["source"] == "golden" else (1 if r["user_edited"] else 2), -r["audio_ms"]))
    records = records[: args.max_samples]

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Print strictly non-PII aggregate summary
    by_lang: Dict[str, int] = {}
    by_dur: Dict[str, int] = {}
    edited_cnt = sum(1 for r in records if r["user_edited"])
    for r in records:
        by_lang[r["stratum"]["lang"]] = by_lang.get(r["stratum"]["lang"], 0) + 1
        by_dur[r["stratum"]["duration"]] = by_dur.get(r["stratum"]["duration"], 0) + 1
    summary = {
        "manifest_path": str(manifest_path),
        "total_clips": len(records),
        "user_edited_clips": edited_cnt,
        "by_lang": by_lang,
        "by_duration": by_dur,
    }
    print(json.dumps(summary, ensure_ascii=False, indent=2))


def cmd_eval(args: argparse.Namespace) -> None:
    manifest_path: pathlib.Path = args.manifest
    assert manifest_path.is_file(), f"Manifest not found: {manifest_path}"
    rows = [json.loads(ln) for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]

    cer_edits: List[float] = []
    cer_lens: List[float] = []
    swallow_flags: List[float] = []
    hw_hits: List[float] = []
    hw_totals: List[float] = []
    dist_false_flags: List[float] = []
    p1_lat: List[int] = []
    p2_lat: List[int] = []
    by_lang_edits: Dict[str, Tuple[List[float], List[float]]] = {}
    teacher_edits: List[float] = []
    teacher_lens: List[float] = []

    evaluated = 0
    for r in rows:
        ref = (r.get("verified_ref") or r.get("teacher_ref") or "").strip()
        if not ref and args.allow_final_as_proxy_ref:
            ref = (r.get("final_text") or "").strip()
        if not ref:
            continue

        if args.runner_cmd:
            proc = subprocess.run(
                args.runner_cmd.format(wav=r["wav_path"]),
                shell=True,
                capture_output=True,
                text=True,
                check=False,
            )
            hyp = proc.stdout.strip()
        else:
            hyp = (r.get(args.hyp_field) or "").strip()

        evaluated += 1
        ed, rl = cer_pair(ref, hyp)
        cer_edits.append(float(ed))
        cer_lens.append(float(max(rl, 1)))

        lang = r.get("stratum", {}).get("lang", "unknown")
        by_lang_edits.setdefault(lang, ([], []))
        by_lang_edits[lang][0].append(float(ed))
        by_lang_edits[lang][1].append(float(max(rl, 1)))

        # Swallow: non-empty ref (>= 4 chars) reduced to empty or < 35% of reference chars
        ref_n = norm_cer(ref)
        hyp_n = norm_cer(hyp)
        swallowed = 1.0 if (len(ref_n) >= 4 and (not hyp_n or len(hyp_n) * 100 < len(ref_n) * 35)) else 0.0
        swallow_flags.append(swallowed)

        # Hotword recall: among hotwords actually present in ref, how many appear in hyp
        ref_low = ref.lower()
        hyp_low = hyp.lower()
        for hw in r.get("hotwords", []):
            hw_l = hw.lower().strip()
            if hw_l and hw_l in ref_low:
                hw_totals.append(1.0)
                hw_hits.append(1.0 if hw_l in hyp_low else 0.0)

        # Distractor false insertion: distractor NOT in ref but inserted into hyp
        false_ins = 0.0
        for dt in r.get("distractors", DISTRACTOR_TERMS):
            dt_l = dt.lower().strip()
            if dt_l and dt_l not in ref_low and dt_l in hyp_low:
                false_ins = 1.0
                break
        dist_false_flags.append(false_ins)

        if r.get("pass1_ms", 0) > 0:
            p1_lat.append(int(r["pass1_ms"]))
        if r.get("pass2_ms", 0) > 0:
            p2_lat.append(int(r["pass2_ms"]))

        if r.get("verified_ref") and r.get("teacher_ref"):
            ted, trl = cer_pair(r["verified_ref"], r["teacher_ref"])
            teacher_edits.append(float(ted))
            teacher_lens.append(float(max(trl, 1)))

    def pct_quantiles(xs: List[int]) -> Dict[str, int]:
        if not xs:
            return {"p50": 0, "p90": 0, "p99": 0}
        s = sorted(xs)
        n = len(s)
        return {
            "p50": s[n // 2],
            "p90": s[min(n - 1, (n * 90) // 100)],
            "p99": s[min(n - 1, (n * 99) // 100)],
        }

    cer_ci = bootstrap_ci(cer_edits, cer_lens, n_boot=args.bootstrap_samples)
    hw_ci = bootstrap_ci(hw_hits, hw_totals, n_boot=args.bootstrap_samples)
    dist_ci = bootstrap_ci(dist_false_flags, None, n_boot=args.bootstrap_samples)
    swallow_ci = bootstrap_ci(swallow_flags, None, n_boot=args.bootstrap_samples)

    per_lang = {
        k: bootstrap_ci(v[0], v[1], n_boot=args.bootstrap_samples)
        for k, v in sorted(by_lang_edits.items())
    }

    gate_passed = (
        evaluated > 0
        and (cer_ci["mean"] * 100.0 <= args.max_cer_pct)
        and (dist_ci["mean"] * 100.0 <= args.max_distractor_pct)
        and (swallow_ci["mean"] * 100.0 <= args.max_swallow_pct)
    )

    report = {
        "evaluated_clips": evaluated,
        "hyp_field": args.hyp_field,
        "cer": cer_ci,
        "cer_by_lang": per_lang,
        "hotword_recall": hw_ci,
        "hotword_ref_occurrences": int(sum(hw_totals)),
        "distractor_false_insertion_rate": dist_ci,
        "swallow_rate": swallow_ci,
        "teacher_cer_vs_verified": bootstrap_ci(teacher_edits, teacher_lens, n_boot=args.bootstrap_samples)
        if teacher_edits
        else None,
        "pass1_ms": pct_quantiles(p1_lat),
        "pass2_ms": pct_quantiles(p2_lat),
        "gate_passed": gate_passed,
    }
    text = json.dumps(report, ensure_ascii=False, indent=2)
    print(text)
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text + "\n", encoding="utf-8")
    if args.enforce_gate and not gate_passed:
        sys.exit(1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    sp = sub.add_parser("sample", help="Build a local stratified real-audio evaluation manifest")
    sp.add_argument("--db", type=pathlib.Path, default=DEFAULT_DB)
    sp.add_argument("--debug-dir", type=pathlib.Path, default=DEFAULT_DEBUG_DIR)
    sp.add_argument("--golden-dir", type=pathlib.Path, default=DEFAULT_GOLDEN_DIR)
    sp.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT_DIR)
    sp.add_argument("--max-samples", type=int, default=600)
    sp.set_defaults(func=cmd_sample)

    ep = sub.add_parser("eval", help="Evaluate manifest with bootstrap 95%% CIs and release gate")
    ep.add_argument("--manifest", type=pathlib.Path, default=DEFAULT_OUT_DIR / "manifest.jsonl")
    ep.add_argument("--hyp-field", type=str, default="final_text")
    ep.add_argument("--runner-cmd", type=str, default="")
    ep.add_argument("--allow-final-as-proxy-ref", action="store_true")
    ep.add_argument("--bootstrap-samples", type=int, default=1000)
    ep.add_argument("--max-cer-pct", type=float, default=12.0)
    ep.add_argument("--max-distractor-pct", type=float, default=2.0)
    ep.add_argument("--max-swallow-pct", type=float, default=1.0)
    ep.add_argument("--out-json", type=pathlib.Path, default=None)
    ep.add_argument("--enforce-gate", action="store_true")
    ep.set_defaults(func=cmd_eval)

    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
