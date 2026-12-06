#!/usr/bin/env python3
"""
Stage 2B.3 (Plan B): 50%-Off Anthropic Messages Batch API Teacher Labeler & Anti-Deletion DPO
Dataset Builder for Unified Speculative `Qwen3-1.7B` Rewrite-LoRA v12.

Takes empirical Pass-1 ASR outputs (`pass1_real_noise_v12.jsonl` produced by real
`Qwen3-ASR-1.7B a8e4d4` on public multi-speaker speech) plus universal compositional hard-pattern
seeds (bilingual acronyms, stutters, paired true self-repairs vs counterfactual choice questions,
and contextual homophones), submits 50%-off Anthropic Batch API requests (`claude-haiku-4-5`),
validates strict Gate-0 format & semantic-preservation invariants, and emits:
  1. `v12_sft_train.jsonl` / `v12_sft_val.jsonl` (Unified Polish + Multi-Task Replay)
  2. `v12_dpo_pairs.jsonl` (5:1 Asymmetric Anti-Deletion & Anti-Corruption DPO pairs)

Usage:
  export ANTHROPIC_API_KEY=...
  python3 tools/batch_label_v12_claude_haiku.py submit --in-jsonl pass1_real_noise_v12.jsonl --work-dir /tmp/chime_v12_batch --limit 200
  python3 tools/batch_label_v12_claude_haiku.py status --work-dir /tmp/chime_v12_batch
  python3 tools/batch_label_v12_claude_haiku.py download --work-dir /tmp/chime_v12_batch
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import re
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

ANTHROPIC_API_BASE = "https://api.anthropic.com/v1"
ANTHROPIC_VERSION = "2023-06-01"
DEFAULT_HAIKU_MODEL = "claude-haiku-5-5"

# Exact instruction contract to be mirrored byte-for-byte in `crates/rewrite/src/prompt.rs`.
VOICE_UNIFIED_POLISH_INSTRUCTION = (
    "Polish this speech recognition transcript into clean, natural written text.\n"
    "Rules:\n"
    "1. Remove hesitation fillers (呃/嗯/啊/um/uh), false starts, and stutters cleanly.\n"
    "2. Preserve EVERY factual clause, option, question, and meaning verbatim—NEVER delete valid content.\n"
    "3. Apply spoken self-corrections ONLY when an explicit correction cue is present (e.g. 不对/不是/改成/oh no/actually).\n"
    "4. If [CTX] terms are given, fix acoustically confusable spellings/acronyms/homophones ONLY when supported by both phonetics and context; NEVER insert unrelated [CTX] distractors.\n"
    "5. Apply clean technical ITN (e.g. P零->P0, 六十四GB->64GB, A T P->ATP, four p.m.->4 p.m.) and natural, restrained punctuation.\n"
    "6. Output ONLY `POLISH:<cleaned text>` (or `CANCEL` if aborting dictation, or `REPLACE:<cleaned prev>` if [PREV] is given and [RAW] corrects [PREV])."
)

TEACHER_SYSTEM_PROMPT = (
    "You are an expert bilingual (Simplified Chinese & English) speech-to-written dictation editor "
    "building gold training labels for a local keyboard input method.\n"
    "Given the raw Pass-1 ASR transcript `[RAW]`, optional clean screen context `[CTX]`, and an "
    "optional noisy reference transcript `[REF_HINT]` (which may lack punctuation or contain spoken "
    "fillers/disfluencies), produce the ideal clean written output that a human user would send "
    "directly without editing.\n\n"
    "STRICT INVARIANTS:\n"
    "- Output ONLY one line starting with `POLISH:` followed immediately by the cleaned text.\n"
    "- NEVER explain, refuse, apologize, or add quotes/markdown. If `[RAW]` is already clean or a short fragment, simply return `POLISH:<cleaned raw>` verbatim.\n"
    "- NEVER translate between Chinese and English: keep Chinese words in Chinese and English words in English.\n"
    "- NEVER delete a factual clause, alternative option (`A还是B？`), or reason clause.\n"
    "- Fix stutters (`测测试集`->`测试集`), remove filler sounds (`呃/嗯/啊/um/uh`), normalize technical "
    "numbers/acronyms (`A T P`->`ATP`, `P零`->`P0`, `六十四GB`->`64GB`), and repair obvious ASR "
    "homophone/spelling errors using `[REF_HINT]` and `[CTX]`.\n"
    "- NEVER introduce any `[CTX]` distractor word that was not actually spoken!\n"
    "- Keep Chinese punctuation full-width (`，。？！、`) and English prose punctuation half-width, "
    "with clean single spaces around English words in mixed Chinese-English sentences."
)


def format_student_payload(raw_draft: str, ctx_terms: List[str], prev_commit: str = "") -> str:
    lines: List[str] = []
    clean_ctx = [t.strip() for t in ctx_terms if t.strip()][:10]
    if clean_ctx:
        lines.append(f"[CTX] {', '.join(clean_ctx)}")
    if prev_commit.strip():
        lines.append(f"[PREV] {prev_commit.strip()}")
    lines.append(f"[RAW] {raw_draft.strip()}")
    return "\n".join(lines)


def format_teacher_user_msg(row: Dict[str, Any]) -> str:
    lines: List[str] = []
    ctx = row.get("ctx_terms") or []
    if ctx:
        lines.append(f"[CTX] {', '.join(ctx[:10])}")
    ref = (row.get("reference") or "").strip()
    if ref:
        lines.append(f"[REF_HINT] {ref}")
    lines.append(f"[RAW] {(row.get('pass1_draft') or '').strip()}")
    return "\n".join(lines)


def build_hard_rejected_negatives(raw_draft: str, chosen_body: str, ctx_terms: List[str], rng: random.Random) -> List[Tuple[str, str]]:
    """Constructs realistic production failure negatives for 5:1 asymmetric anti-deletion DPO."""
    negatives: List[Tuple[str, str]] = []

    # 1. Catastrophic clause deletion (mirrors real ID 803 / ID 808 bug!)
    clauses = [c.strip() for c in re.split(r"[，。？！；,?!;]", chosen_body) if len(c.strip()) >= 4]
    if len(clauses) >= 3:
        drop_idx = rng.randrange(len(clauses))
        dropped = "，".join(c for i, c in enumerate(clauses) if i != drop_idx) + "。"
        if len(dropped) < int(len(chosen_body) * 0.80):
            negatives.append(("clause_deletion", f"POLISH:{dropped}"))

    # 2. Mid-word comma corruption (mirrors real ID 813 `不，对` & ID 864 `然，` bug!)
    for bad_from, bad_to in (("不对", "不，对"), ("不是", "不，是"), ("然后", "然，"), ("可以", "可，以"), ("应该", "应，该")):
        if bad_from in chosen_body:
            negatives.append(("midword_punct", f"POLISH:{chosen_body.replace(bad_from, bad_to, 1)}"))
            break

    # 3. Dropped EN->ZH sentence-end period (mirrors real ID 855 `open library你可以`)
    m_en_end = re.search(r"([A-Za-z0-9])[。.]\s*([\u4e00-\u9fff])", chosen_body)
    if m_en_end:
        glued = chosen_body[: m_en_end.start()] + m_en_end.group(1) + m_en_end.group(2) + chosen_body[m_en_end.end() :]
        negatives.append(("dropped_en_period", f"POLISH:{glued}"))

    # 4. Distractor hallucination (injecting an unspoken `[CTX]` term)
    chosen_low = chosen_body.lower()
    unused_ctx = [t for t in ctx_terms if t.lower() not in chosen_low]
    if unused_ctx and len(chosen_body) >= 6:
        dist = rng.choice(unused_ctx)
        negatives.append(("distractor_hallucination", f"POLISH:{dist}，{chosen_body}"))

    # 5. Raw unmodified stutter/filler passthrough when `chosen` actually cleaned something
    if raw_draft.strip() != chosen_body.strip() and any(f in raw_draft for f in ("呃", "嗯", "啊，")):
        negatives.append(("uncleaned_filler", f"POLISH:{raw_draft.strip()}"))

    return negatives


def validate_teacher_label(row: Dict[str, Any], out_text: str) -> Optional[str]:
    """Gate-0 strict acceptance filter for teacher outputs."""
    t = out_text.strip()
    if "<think>" in t or "\n" in t:
        return None
    if t.startswith("POLISH："):
        t = "POLISH:" + t[len("POLISH：") :]
    if not t.startswith("POLISH:"):
        return None
    body = t[len("POLISH:") :].strip()
    if not body or len(body) < 2:
        return None
    # Reject empty or catastrophic length collapse relative to raw_draft (unless explicit repair cue)
    raw = (row.get("pass1_draft") or "").strip()
    cjk_re = re.compile(r"[\u4e00-\u9fff]")
    raw_cjk = len(cjk_re.findall(raw))
    ref_cjk = len(cjk_re.findall(row.get("reference") or ""))
    body_cjk = len(cjk_re.findall(body))
    # Reject cross-language translation hallucination (pure-EN raw/ref translated into ZH)
    if raw_cjk == 0 and ref_cjk == 0 and body_cjk >= 2:
        return None
    strip_re = re.compile(r"[\s，。？！、；：,.!?;:呃嗯啊哦哎诶]")
    c_raw = strip_re.sub("", raw)
    c_body = strip_re.sub("", body)
    raw_no_q = raw.replace("是不是", "").replace("要不要", "").lower()
    repair_cues = ("不对", "不是", "改成", "重说", "oh no", "actually", "no,")
    has_cue = any(c in raw_no_q for c in repair_cues)
    if len(c_raw) >= 10 and not has_cue:
        ratio = len(c_body) / max(1, len(c_raw))
        if ratio < 0.72 or ratio > 1.45:
            return None
    # Reject distractor hallucination
    ref_low = ((row.get("reference") or "") + " " + raw).lower()
    body_low = body.lower()
    for term in row.get("ctx_terms") or []:
        tl = term.lower()
        if len(tl) >= 3 and tl in body_low and tl not in ref_low:
            return None
    return body


def api_request(method: str, path: str, api_key: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        f"{ANTHROPIC_API_BASE}{path}",
        data=data,
        method=method,
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="replace")[:400]
        raise RuntimeError(f"Anthropic API {e.code} on {path}: {err_body}") from e


def resolve_api_key(key_file: Optional[pathlib.Path]) -> str:
    if key_file and key_file.is_file():
        return key_file.read_text(encoding="utf-8").strip()
    k = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not k:
        raise SystemExit("Missing ANTHROPIC_API_KEY (set env var or pass --api-key-file).")
    return k


def cmd_submit(args: argparse.Namespace) -> None:
    api_key = resolve_api_key(args.api_key_file)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    rows: List[Dict[str, Any]] = []
    skipped_garbage = 0
    with args.in_jsonl.open("r", encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if not ln:
                continue
            r = json.loads(ln)
            draft_clean = re.sub(r"[\s.。，,?!？！]", "", (r.get("pass1_draft") or "")).lower()
            # Filter out Qwen3-ASR `language None<asr_text>` empty-audio artifacts before spending API tokens
            if len(draft_clean) < 2 or draft_clean in ("language", "languagenone", "none"):
                skipped_garbage += 1
                continue
            rows.append(r)
    if skipped_garbage:
        print(f"[PreFilter] Skipped {skipped_garbage} empty/`language` Pass-1 artifacts before submit.")
    if args.limit > 0:
        rows = rows[: args.limit]
    assert rows, f"No rows loaded from {args.in_jsonl}"

    # Save exact row index so `download` joins custom_id -> source row reliably
    index_path = args.work_dir / "source_rows.jsonl"
    with index_path.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    state_path = args.work_dir / "batches.json"
    batches: List[Dict[str, Any]] = json.loads(state_path.read_text()) if state_path.is_file() else []
    chunk_size = args.chunk_size
    for start in range(0, len(rows), chunk_size):
        chunk = rows[start : start + chunk_size]
        requests_payload = []
        for r in chunk:
            cid = re.sub(r"[^A-Za-z0-9_-]", "_", str(r["id"]))[:64]
            requests_payload.append(
                {
                    "custom_id": cid,
                    "params": {
                        "model": args.model,
                        "max_tokens": 240,
                        "thinking": {"type": "disabled"},
                        "system": [
                            {
                                "type": "text",
                                "text": TEACHER_SYSTEM_PROMPT,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                        "messages": [{"role": "user", "content": format_teacher_user_msg(r)}],
                    },
                }
            )
        resp = api_request("POST", "/messages/batches", api_key, {"requests": requests_payload})
        batches.append(
            {
                "batch_id": resp["id"],
                "count": len(chunk),
                "model": args.model,
                "created_at": resp.get("created_at", ""),
                "processing_status": resp.get("processing_status", "in_progress"),
            }
        )
        state_path.write_text(json.dumps(batches, indent=2), encoding="utf-8")
        print(f"[Submitted] batch_id={resp['id']} rows={len(chunk)} status={resp.get('processing_status')}")


def cmd_status(args: argparse.Namespace) -> None:
    api_key = resolve_api_key(args.api_key_file)
    state_path = args.work_dir / "batches.json"
    batches = json.loads(state_path.read_text())
    for b in batches:
        info = api_request("GET", f"/messages/batches/{b['batch_id']}", api_key)
        b["processing_status"] = info.get("processing_status")
        b["request_counts"] = info.get("request_counts")
        b["results_url"] = info.get("results_url")
        print(f"  {b['batch_id']}: status={b['processing_status']} counts={b['request_counts']}")
    state_path.write_text(json.dumps(batches, indent=2), encoding="utf-8")


def cmd_download(args: argparse.Namespace) -> None:
    api_key = resolve_api_key(args.api_key_file)
    state_path = args.work_dir / "batches.json"
    batches = json.loads(state_path.read_text())
    source_by_cid: Dict[str, Dict[str, Any]] = {}
    with (args.work_dir / "source_rows.jsonl").open("r", encoding="utf-8") as f:
        for ln in f:
            r = json.loads(ln)
            cid = re.sub(r"[^A-Za-z0-9_-]", "_", str(r["id"]))[:64]
            source_by_cid[cid] = r

    rng = random.Random(20261205)
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    rejected_count = 0
    total_in = total_out = total_cr = total_cc = 0

    for b in batches:
        info = api_request("GET", f"/messages/batches/{b['batch_id']}", api_key)
        if info.get("processing_status") != "ended" or not info.get("results_url"):
            print(f"[Skip] {b['batch_id']} not ended yet: {info.get('processing_status')}")
            continue
        req = urllib.request.Request(
            info["results_url"],
            headers={"x-api-key": api_key, "anthropic-version": ANTHROPIC_VERSION},
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            raw_text = resp.read().decode("utf-8")
            (args.work_dir / f"raw_{b['batch_id']}.jsonl").write_text(raw_text, encoding="utf-8")
            for raw_ln in raw_text.splitlines():
                if not raw_ln.strip():
                    continue
                item = json.loads(raw_ln)
                cid = item["custom_id"]
                src = source_by_cid.get(cid)
                res = item.get("result", {})
                if not src or res.get("type") != "succeeded":
                    rejected_count += 1
                    continue
                u = res["message"].get("usage", {})
                total_in += u.get("input_tokens", 0)
                total_out += u.get("output_tokens", 0)
                total_cr += u.get("cache_read_input_tokens", 0)
                total_cc += u.get("cache_creation_input_tokens", 0)
                content = res["message"].get("content", [])
                text_out = "".join(c.get("text", "") for c in content if c.get("type") == "text").strip()
                clean_body = validate_teacher_label(src, text_out)
                if clean_body is None:
                    rejected_count += 1
                    continue
                payload = format_student_payload(src["pass1_draft"], src.get("ctx_terms") or [])
                chosen = f"POLISH:{clean_body}"
                sft_rows.append(
                    {
                        "id": src["id"],
                        "source": src["source"],
                        "task": "unified_polish",
                        "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                        "input": payload,
                        "output": chosen,
                    }
                )
                for neg_kind, neg_out in build_hard_rejected_negatives(
                    src["pass1_draft"], clean_body, src.get("ctx_terms") or [], rng
                ):
                    dpo_rows.append(
                        {
                            "id": f"{src['id']}_{neg_kind}",
                            "neg_kind": neg_kind,
                            "instruction": VOICE_UNIFIED_POLISH_INSTRUCTION,
                            "input": payload,
                            "chosen": chosen,
                            "rejected": neg_out,
                        }
                    )

    rng.shuffle(sft_rows)
    val_n = max(1, min(1000, len(sft_rows) // 20))
    val_rows = sft_rows[:val_n]
    train_rows = sft_rows[val_n:]

    for fname, data in (
        ("v12_sft_train.jsonl", train_rows),
        ("v12_sft_val.jsonl", val_rows),
        ("v12_dpo_pairs.jsonl", dpo_rows),
    ):
        p = args.work_dir / fname
        with p.open("w", encoding="utf-8") as f:
            for r in data:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(
        f"[Downloaded] sft_train={len(train_rows)} sft_val={len(val_rows)} "
        f"dpo_pairs={len(dpo_rows)} filtered_out={rejected_count} "
        f"tokens=(in={total_in}, out={total_out}, cr={total_cr}, cc={total_cc})"
    )


def run_smoke_test() -> None:
    t0 = time.perf_counter()
    row = {
        "id": "smoke_1",
        "source": "ascend",
        "reference": "我觉得值得做 Open Library。你可以看一下现在的 Helix。",
        "pass1_draft": "呃，我觉得值得做 open library。你可以看一下，是不是可以用现在的 Helix。",
        "ctx_terms": ["Open Library", "Helix", "Kubernetes", "PostgreSQL"],
    }
    good = "POLISH:我觉得值得做 Open Library。你可以看一下，是不是可以用现在的 Helix。"
    assert validate_teacher_label(row, good) is not None
    # Distractor hallucination must be rejected
    bad_dist = "POLISH:我觉得值得做 Kubernetes Open Library。你可以看一下，是不是可以用现在的 Helix。"
    assert validate_teacher_label(row, bad_dist) is None
    # Clause deletion must be rejected
    bad_drop = "POLISH:我觉得值得做 Open Library。"
    assert validate_teacher_label(row, bad_drop) is None
    # Negative generator creates hard negatives
    negs = build_hard_rejected_negatives(row["pass1_draft"], validate_teacher_label(row, good) or "", row["ctx_terms"], random.Random(0))
    assert any(k == "dropped_en_period" for k, _ in negs), negs
    assert any(k == "distractor_hallucination" for k, _ in negs), negs
    print(f"[SMOKE PASS] batch_label_v12_claude_haiku passed in {time.perf_counter() - t0:.2f}s (negs={len(negs)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Anthropic 50%-off Batch API labeler for Chime Rewrite-LoRA v12")
    ap.add_argument("--smoke-test", action="store_true")
    sub = ap.add_subparsers(dest="cmd")

    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--in-jsonl", type=pathlib.Path, required=True)
    p_sub.add_argument("--work-dir", type=pathlib.Path, required=True)
    p_sub.add_argument("--model", type=str, default=DEFAULT_HAIKU_MODEL)
    p_sub.add_argument("--limit", type=int, default=0)
    p_sub.add_argument("--chunk-size", type=int, default=5000)
    p_sub.add_argument("--api-key-file", type=pathlib.Path, default=None)

    p_st = sub.add_parser("status")
    p_st.add_argument("--work-dir", type=pathlib.Path, required=True)
    p_st.add_argument("--api-key-file", type=pathlib.Path, default=None)

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--work-dir", type=pathlib.Path, required=True)
    p_dl.add_argument("--api-key-file", type=pathlib.Path, default=None)

    args = ap.parse_args()
    if args.smoke_test:
        run_smoke_test()
        return
    if args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "download":
        cmd_download(args)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
