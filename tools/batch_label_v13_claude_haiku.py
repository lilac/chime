#!/usr/bin/env python3
"""
M2-B (v13): 50%-Off Anthropic Messages Batch API Teacher Generator & Labeler for
`Rewrite-LoRA v13` (`Qwen3-1.7B` 4-bit MLX).

Generates 6,000 diverse, 100% universal bilingual dictation examples covering the 4 new
first-principles neural capabilities in `v13`:
  1. Multi-turn `[HISTORY]` discourse disambiguation + strict read-only non-repetition (2,000)
  2. Generalized Symbolic & Technical ITN + paired everyday-prose anti-trigger negatives (1,800)
  3. Universal Chinese spoken character-disambiguation / gloss cues + literal negatives (1,100)
  4. Short self-repairs, non-adjacent false starts + paired legitimate correlative `KEEP` (1,100)

Each Batch request produces BOTH a gold SFT example (exact `VOICE_UNIFIED_POLISH_V13_INSTRUCTION`
contract) AND a tailored hard-negative DPO pair (`history_repetition`, `over_itn_in_prose`,
`clause_deletion`, `false_keep`, `missed_disambiguation`, `missed_repair`).

Usage:
  ANTHROPIC_API_KEY=$(cat ~/Documents/chime-claude.txt) \
    python3 tools/batch_label_v13_claude_haiku.py submit --work-dir /tmp/chime_v13_batch --total 6000
  python3 tools/batch_label_v13_claude_haiku.py status --work-dir /tmp/chime_v13_batch
  python3 tools/batch_label_v13_claude_haiku.py download --work-dir /tmp/chime_v13_batch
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

# Exact instruction contract mirrored byte-for-byte in `crates/rewrite/src/prompt.rs`.
VOICE_UNIFIED_POLISH_V13_INSTRUCTION = (
    "Polish this speech recognition transcript into clean, natural written text.\n"
    "Rules:\n"
    "1. [HISTORY] is read-only prior session context for topic/terminology "
    "disambiguation—NEVER repeat, merge, or replace [HISTORY].\n"
    "2. Remove hesitation fillers (呃/嗯/啊/um/uh), stutters, and spoken false starts (including "
    "non-adjacent restarts) while preserving legitimate correlative structures.\n"
    "3. Preserve EVERY factual clause, option, question, and meaning—NEVER delete valid content.\n"
    "4. Apply spoken self-corrections (including short cues like 不/呃不 and character-disambiguation "
    "cues like 瓶口的瓶) cleanly.\n"
    "5. Use [HISTORY] and [CTX] to fix acoustically confusable spellings, acronyms, and cross-lingual "
    "homophones ONLY when supported by both phonetics and context; NEVER insert unrelated distractors.\n"
    "6. Apply generalized symbolic & technical ITN (numbers, versions, CLI flags/operators, code "
    "identifiers, paths, URLs, emails, math symbols) when the local linguistic frame or context is "
    "technical, while staying strictly conservative in everyday prose.\n"
    "7. Output ONLY `KEEP` if [RAW] is already clean written text, `POLISH:<cleaned text>` if edited, "
    "`CANCEL` if aborting dictation, or `REPLACE:<cleaned prev>` if [PREV] is given and [RAW] corrects [PREV]."
)

TEACHER_SYSTEM_PROMPT = (
    "You are a senior dataset architect creating high-precision bilingual (Simplified Chinese & English) "
    "speech-to-written dictation training pairs for an offline keyboard input method.\n"
    "Given a task specification, synthesize ONE realistic, natural, never-cliched ASR dictation example "
    "and output ONLY a single valid JSON object (no markdown fences, no commentary) with keys:\n"
    '  "history": string (optional 1-5 short prior turns separated by \\n, or "" if unused),\n'
    '  "ctx": array of 0-5 short context strings (optional),\n'
    '  "raw": string (the raw Pass-1 ASR transcript of the CURRENT turn ONLY),\n'
    '  "decision": string (EXACTLY "KEEP" if raw is already clean written text requiring zero edits, '
    'otherwise "POLISH:<cleaned current turn text>"),\n'
    '  "hard_neg": string (a realistic WRONG model output for DPO rejection, starting with "KEEP" or "POLISH:").\n\n'
    "HARD INVARIANTS:\n"
    "- NEVER repeat, merge, or summarize `history` inside `decision` — `decision` MUST reflect ONLY `raw`.\n"
    "- NEVER translate between Chinese and English.\n"
    "- NEVER delete any valid factual clause, question, or option.\n"
    "- When `decision` is \"KEEP\", `raw` MUST already have clean punctuation, zero fillers, zero typos, "
    "and zero needed ITN.\n"
    "- When `decision` starts with \"POLISH:\", the cleaned text MUST differ meaningfully from `raw` "
    "(do not emit `POLISH:<identical raw>` — emit `KEEP` instead!).\n"
    "- Keep each example concise (raw 8-65 chars; history 0-350 chars) and 100% natural real-world speech."
)

DOMAINS: Tuple[str, ...] = (
    "software engineering & CLI debugging",
    "cloud infrastructure & DevOps",
    "machine learning & data science",
    "mobile app development (iOS/Android)",
    "frontend web development & UI design",
    "database & backend API architecture",
    "finance, accounting & startup operations",
    "product management & team collaboration",
    "academic writing & research papers",
    "medicine & clinical healthcare notes",
    "legal & contract review",
    "everyday life, travel & dining",
    "education, reading & language learning",
    "hardware, audio & photography",
    "e-commerce, logistics & customer support",
)

HISTORY_DISAMBIG_PATTERNS: Tuple[str, ...] = (
    "English technical word misheard as Chinese homophone in [RAW] (e.g. debug->第八个/bug个, lib->leave/live, cache->卡住/开水, mock->墨克, diff->地府, git->给它, hook->胡克, sync->思考, build->表的, lint->林特, branch->布兰奇, route->肉特, token->头肯, batch->白尺) that is clearly established in [HISTORY] 2-4 turns earlier",
    "Chinese domain homophone in [RAW] (e.g. 瓶颈/平静, 阈值/于资源, 幂等/密等, 灰度/回度, 召回/找回, 蒸馏/真留, 链路/连路, 兜底/都底, 复用/副用, 索引/所引, 并发/病发, 阻塞/组塞) disambiguated cleanly by [HISTORY] topic",
    "Acronym or proper technical name misheard/split in [RAW] (e.g. RFC->IFC/FC, ISBN->ISDN, SQL->死抠/S Q L, CLI->C L I, SSH->S S H, JWT->J W T, JSON->杰森, YAML->亚木, REST->瑞斯特, gRPC->G R P C, CUDA->库达, Metal->麦头, Docker->道客) established earlier in [HISTORY]",
    "Mixed bilingual multi-turn follow-up where [HISTORY] mentions a framework/tool/concept and [RAW] refers to it with phonetic ASR noise plus a spoken filler (呃/那个/就是)",
)

HISTORY_READONLY_PATTERNS: Tuple[str, ...] = (
    "[HISTORY] has 2-4 rich turns on a topic, and [RAW] is a clean, already-punctuated continuation sentence requiring ZERO edits -> decision MUST be `KEEP`, and `hard_neg` MUST wrongly repeat/merge a line from [HISTORY] into `POLISH:...`",
    "[HISTORY] has 2-4 turns with technical terms, and [RAW] is an everyday conversational sentence with 1 hesitation filler (呃/嗯) -> decision MUST be `POLISH:<cleaned RAW only>`, and `hard_neg` MUST wrongly insert an unrelated term from [HISTORY] or repeat [HISTORY]",
    "[HISTORY] has 3 turns discussing one project/topic, and [RAW] switches to a completely unrelated clean question -> decision MUST be `KEEP`, and `hard_neg` MUST wrongly inject a [HISTORY] distractor term into `POLISH:...`",
)

SYMBOLIC_ITN_PATTERNS: Tuple[str, ...] = (
    "Spoken CLI flags and shell commands in Chinese/English tech speech (e.g. 杠杠release -> --release, 杠杠version -> --version, 减m -> -m, 减f -> -f, 减rf -> -rf, 杠p -> -p, 杠杠all-targets -> --all-targets, 管道符/竖线 -> |, 重定向大于号 -> >, 两个与号 -> &&)",
    "Spoken file paths, extensions, and directory paths (e.g. src斜杠lib点rs -> src/lib.rs, Cargo点toml -> Cargo.toml, package点json -> package.json, docs斜杠README点md -> docs/README.md, 波浪号斜杠点config -> ~/.config, 点斜杠scripts斜杠build点sh -> ./scripts/build.sh)",
    "Spoken code identifiers, operators, and punctuation in technical context (e.g. 下划线 -> _, 箭头 -> ->, 胖箭头 -> =>, 双冒号 -> ::, 双等号 -> ==, 不等于 -> !=, 大于等于 -> >=, 小于等于 -> <=, 泛型尖括号, snake_case identifiers)",
    "Spoken URLs, domains, email addresses, ports, and semantic versions (e.g. https冒号双斜杠api点example点com斜杠v2, localhost冒号8080, 名字at公司点com, v0点33点0 -> v0.33.0, Python三点十二 -> Python 3.12)",
    "Spoken technical numbers, units, complexity, and math expressions (e.g. 十六GB -> 16GB, 三百五十毫秒 -> 350ms, 百分之九十九点九 -> 99.9%, O括号n log n括号 -> O(n log n), 二的十次方 -> 2^10, 一比五 -> 1:5)",
)

PROSE_NO_ITN_PATTERNS: Tuple[str, ...] = (
    "Everyday Chinese prose containing '刚刚' (just now), '减一减/减少', '一点点', '竖线', '横线', '下划线', '箭头', '斜杠', '冒号', '括号' used in literal non-code everyday meaning -> MUST stay natural Chinese prose (`KEEP` if clean, or `POLISH:` only fixing fillers/punct), and `hard_neg` MUST wrongly convert the Chinese word into ASCII symbols like `--`, `-`, `.`, `->`, `|`",
    "Everyday Chinese prose containing spoken small numbers or idioms ('一个人', '两三天', '三五好友', '一下子', '十分开心', '百分之百同意', '第一时间', '一举两得') -> MUST stay Chinese characters (`KEEP`), and `hard_neg` MUST wrongly turn them into Arabic digits (`1个人`, `23天`, `1下子`)",
)

CHAR_DISAMBIG_PATTERNS: Tuple[str, ...] = (
    "Spoken radical/component character gloss for a common Chinese word or homophone (e.g. '瓶口的瓶，那个平静' -> '瓶颈', '三点水那个清，清澈的清', '提手旁那个打', '走之底那个通', '言字旁那个谈', '竖心旁那个情', '单人旁那个做', '绞丝旁那个统', '草字头那个落', '竹字头那个管') where the speaker glosses the intended character right before or after an ASR-misheard homophone -> decision resolves to the clean intended word and drops the spoken gloss cleanly",
    "Spoken surname or name disambiguation cue (e.g. '木子李', '双人徐', '言午许', '立早章', '弓长张', '耳东陈', '口天吴', '古月胡', '草头黄', '三横王', '禾火秋', '双木林', '文刀刘') in natural speech (e.g. '联系一下木子李总' or '他姓言午许，不是徐') -> resolve naturally without breaking meaning",
    "Spoken word-level example gloss correcting an ASR homophone (e.g. '就是那个苹果的苹，屏显' or '不是那个安静的静，是瓶颈的颈' or '是那个效率的效，不是笑话的笑') -> resolve to clean target word while dropping the meta-explanation cleanly",
    "Literal meta-linguistic discussion where the speaker is genuinely talking ABOUT character structure or teaching kids (e.g. '今天语文课讲了木子李和口天吴这两个拆字谜语。') -> MUST preserve the literal text (`KEEP`), and `hard_neg` wrongly collapses/deletes it",
)

REPAIR_AND_CORRELATIVE_PATTERNS: Tuple[str, ...] = (
    "Non-adjacent spoken false start or stutter restart (e.g. '又...感觉又有点慢了', '如果...如果明天不下雨的话我们就出发', '先把那个...先把接口文档补齐', '我觉得可以...可以再测一轮') -> cleanly remove the aborted start while keeping 100% of the intended clause",
    "Short explicit intra-utterance self-correction with brief cues ('呃不', '不对', '哦不', '不是', '改成', 'sorry I mean', 'wait no') e.g. '下午呃不，四点开会' -> '下午四点开会', '发给张三不对李四' -> '发给李四', 'run on Monday wait no Tuesday' -> 'Run on Tuesday.'",
    "Multi-clause hesitation fillers (呃/嗯/啊/就是/那个/um/uh/like) embedded in a natural 2-sentence utterance -> remove fillers cleanly while keeping EVERY clause intact, `hard_neg` deletes the second clause or leaves fillers uncleaned",
    "Legitimate Chinese/English correlative or parallel structure that MUST NOT be treated as a false start or self-correction (e.g. '又快又稳', '既便宜又好用', '一边开会一边记笔记', '越说越顺', '如果不行那就换方案', '不是A就是B', '不但没变慢反而更快了', '是先发版还是先测一下？') -> MUST output `KEEP`, and `hard_neg` wrongly deletes one half of the correlative or turns a choice question into a correction",
)


def build_v13_prompts(total: int, seed: int = 20261206) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    n_hist_pos = int(round(total * 0.20))      # 1200 @ 6000
    n_hist_ro = int(round(total * 0.1333))     # 800  @ 6000
    n_itn_pos = int(round(total * 0.1833))     # 1100 @ 6000
    n_itn_neg = int(round(total * 0.1167))     # 700  @ 6000
    n_gloss = int(round(total * 0.1833))       # 1100 @ 6000
    n_repair = int(round(total * 0.1167))      # 700  @ 6000
    n_correl = total - (n_hist_pos + n_hist_ro + n_itn_pos + n_itn_neg + n_gloss + n_repair)

    specs: List[Tuple[str, int, Tuple[str, ...], str]] = [
        (
            "history_disambig",
            n_hist_pos,
            HISTORY_DISAMBIG_PATTERNS,
            "Generate a multi-turn [HISTORY] (2-5 turns separated by \\n) + noisy [RAW] where [HISTORY] "
            "disambiguates an acoustic error in [RAW]. `decision` MUST be `POLISH:<cleaned RAW only>` "
            "(NEVER repeating [HISTORY]). `hard_neg` should either repeat a [HISTORY] line OR fail to fix the homophone.",
        ),
        (
            "history_readonly",
            n_hist_ro,
            HISTORY_READONLY_PATTERNS,
            "Generate a multi-turn [HISTORY] (2-4 turns) + independent [RAW]. Follow the pattern strictly: "
            "either `KEEP` (when [RAW] is clean) or `POLISH:<cleaned RAW only>`. `hard_neg` MUST demonstrate "
            "history leakage (repeating [HISTORY] or injecting an unrelated [HISTORY] term).",
        ),
        (
            "symbolic_itn",
            n_itn_pos,
            SYMBOLIC_ITN_PATTERNS,
            "Generate a technical dictation turn (optionally with 1-2 turns of technical [HISTORY] or 1-3 [CTX] terms) "
            "where spoken symbolic/CLI/path/code/URL/math expressions in [RAW] convert cleanly to written technical notation "
            "in `POLISH:...`. `hard_neg` should leave the spoken words un-normalized OR corrupt a valid word.",
        ),
        (
            "prose_no_itn",
            n_itn_neg,
            PROSE_NO_ITN_PATTERNS,
            "Generate an everyday non-technical prose utterance containing words that sound like symbols/numbers. "
            "Keep natural prose (prefer `KEEP` when [RAW] is clean). `hard_neg` MUST wrongly apply technical ITN "
            "(e.g. turning 刚刚->--, 减->-, 一点点->1..).",
        ),
        (
            "char_disambig",
            n_gloss,
            CHAR_DISAMBIG_PATTERNS,
            "Generate a natural Chinese dictation utterance with a spoken character-disambiguation/gloss cue "
            "(or literal meta-discussion when specified by the pattern). Ensure 100% realistic ASR noise and "
            "natural target output. `hard_neg` leaves the raw misheard word+gloss unfixed OR over-deletes valid context.",
        ),
        (
            "short_repair_restart",
            n_repair,
            REPAIR_AND_CORRELATIVE_PATTERNS[:3],
            "Generate a realistic bilingual spoken utterance with non-adjacent false starts, short explicit self-repairs, "
            "or multi-clause fillers. `decision` MUST be `POLISH:<cleaned text>` preserving EVERY valid clause. "
            "`hard_neg` either deletes a valid clause OR outputs `KEEP` leaving the stutter/error uncleaned.",
        ),
        (
            "correlative_keep",
            n_correl,
            (REPAIR_AND_CORRELATIVE_PATTERNS[3],),
            "Generate a clean, already-punctuated utterance containing a legitimate correlative, parallel, or choice "
            "structure (optionally with 1-3 [CTX] distractors or 1-2 [HISTORY] turns). `decision` MUST be `KEEP`. "
            "`hard_neg` MUST wrongly delete half the structure or emit a broken `POLISH:...`.",
        ),
    ]

    items: List[Dict[str, Any]] = []
    seq = 0
    styles = (
        "casual colleague chat",
        "concise engineering note",
        "thoughtful voice memo",
        "polite email/message",
        "spoken question to an AI assistant",
        "quick mobile reply",
    )
    for bucket, count, patterns, guidance in specs:
        for i in range(count):
            seq += 1
            dom = rng.choice(DOMAINS)
            pat = patterns[i % len(patterns)]
            sty = rng.choice(styles)
            lang_hint = rng.choice(
                ("Simplified Chinese with natural English tech terms", "Simplified Chinese", "Bilingual ZH/EN code-switching")
                if bucket not in ("char_disambig", "prose_no_itn")
                else ("Simplified Chinese",)
            )
            prompt = (
                f"Bucket: {bucket}\n"
                f"Domain: {dom}\n"
                f"Style: {sty}\n"
                f"Language: {lang_hint}\n"
                f"Pattern: {pat}\n"
                f"Requirement: {guidance}\n"
                f"Variation seed: #{seq} (make topic, wording, and entities completely fresh and realistic)."
            )
            items.append(
                {
                    "id": f"v13_{bucket}_{i:05d}",
                    "bucket": bucket,
                    "domain": dom,
                    "prompt": prompt,
                }
            )
    rng.shuffle(items)
    return items


def format_v13_input(
    raw_draft: str,
    ctx_terms: List[str],
    history: str = "",
    prev_commit: str = "",
) -> str:
    """Byte-identical to `crates/rewrite/src/prompt.rs::format_voice_unified_polish_input_with_history`."""
    lines: List[str] = []
    hist = history.strip()
    if hist:
        lines.append(f"[HISTORY]\n{hist}")
    clean_ctx = [t.strip() for t in ctx_terms if t and t.strip()]
    if clean_ctx:
        lines.append(f"[CTX] {', '.join(clean_ctx)}")
    prev = prev_commit.strip()
    if prev:
        lines.append(f"[PREV] {prev}")
    lines.append(f"[RAW] {raw_draft.strip()}")
    return "\n".join(lines)


def _api_request(
    method: str,
    url: str,
    api_key: str,
    payload: Optional[Dict[str, Any]] = None,
    timeout: int = 120,
) -> Any:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        method=method,
        headers={
            "x-api-key": api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "content-type": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8")
            return raw if url.endswith("/results") else json.loads(raw)
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"Anthropic HTTP {e.code} on {method} {url}: {body[:600]}") from e


def cmd_submit(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is required")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    items = build_v13_prompts(args.total, seed=args.seed)
    (args.work_dir / "source_specs.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in items) + "\n",
        encoding="utf-8",
    )

    batches_meta: List[Dict[str, Any]] = []
    chunk_size = args.chunk_size
    for off in range(0, len(items), chunk_size):
        chunk = items[off : off + chunk_size]
        requests_payload = []
        for it in chunk:
            requests_payload.append(
                {
                    "custom_id": it["id"],
                    "params": {
                        "model": args.model,
                        "max_tokens": 420,
                        "thinking": {"type": "disabled"},
                        "system": [
                            {
                                "type": "text",
                                "text": TEACHER_SYSTEM_PROMPT,
                                "cache_control": {"type": "ephemeral"},
                            }
                        ],
                        "messages": [{"role": "user", "content": it["prompt"]}],
                    },
                }
            )
        resp = _api_request(
            "POST",
            f"{ANTHROPIC_API_BASE}/messages/batches",
            api_key,
            {"requests": requests_payload},
        )
        batch_id = resp["id"]
        print(
            f"[Submit] batch={batch_id} count={len(chunk)} status={resp.get('processing_status')}",
            flush=True,
        )
        batches_meta.append(
            {
                "batch_id": batch_id,
                "count": len(chunk),
                "model": args.model,
                "created_at": resp.get("created_at"),
                "processing_status": resp.get("processing_status"),
            }
        )
    (args.work_dir / "batches.json").write_text(
        json.dumps(batches_meta, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[Submit COMPLETE] submitted {len(items)} items across {len(batches_meta)} batch(es) -> {args.work_dir}",
        flush=True,
    )


def cmd_status(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is required")
    meta_path = args.work_dir / "batches.json"
    batches = json.loads(meta_path.read_text(encoding="utf-8"))
    all_ended = True
    for b in batches:
        resp = _api_request("GET", f"{ANTHROPIC_API_BASE}/messages/batches/{b['batch_id']}", api_key)
        b["processing_status"] = resp.get("processing_status")
        b["request_counts"] = resp.get("request_counts")
        b["results_url"] = resp.get("results_url")
        print(
            f"  batch={b['batch_id']} status={b['processing_status']} counts={b['request_counts']}",
            flush=True,
        )
        if b["processing_status"] != "ended":
            all_ended = False
    meta_path.write_text(json.dumps(batches, indent=2) + "\n", encoding="utf-8")
    print(f"[Status] all_ended={all_ended}", flush=True)


def extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        obj = json.loads(s)
        return obj if isinstance(obj, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            return None
        try:
            obj = json.loads(m.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None


def validate_v13_record(
    cid: str, bucket: str, obj: Dict[str, Any]
) -> Optional[Tuple[Dict[str, Any], Optional[Dict[str, Any]]]]:
    raw = str(obj.get("raw") or "").strip()
    decision = str(obj.get("decision") or "").strip()
    history = str(obj.get("history") or "").strip()
    hard_neg = str(obj.get("hard_neg") or "").strip()
    ctx_raw = obj.get("ctx") or []
    ctx = [str(x).strip() for x in ctx_raw if str(x).strip()][:5] if isinstance(ctx_raw, list) else []

    if len(raw) < 4 or len(raw) > 220 or "\n" in raw:
        return None
    if decision == "KEEP":
        clean_out = raw
    elif decision.startswith("POLISH:"):
        clean_out = decision[len("POLISH:") :].strip()
        if not clean_out or "\n" in clean_out:
            return None
        if clean_out == raw:
            decision = "KEEP"
        # Anti-history-repetition Gate-0 check: clean_out must never swallow a full history line.
        if history:
            for hline in history.splitlines():
                hl = hline.strip()
                if len(hl) >= 10 and hl in clean_out and hl not in raw:
                    return None
        # Basic length sanity against hallucinated essays or empty drops.
        if len(clean_out) > len(raw) * 2 + 24:
            return None
    else:
        return None

    user_input = format_v13_input(raw, ctx, history=history)
    sft_row = {
        "id": cid,
        "source": f"v13_{bucket}",
        "task": "unified_polish_v13",
        "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
        "input": user_input,
        "output": decision,
    }

    dpo_row: Optional[Dict[str, Any]] = None
    if hard_neg and (hard_neg == "KEEP" or hard_neg.startswith("POLISH:")) and hard_neg != decision:
        neg_kind_map = {
            "history_disambig": "history_repetition",
            "history_readonly": "history_repetition",
            "symbolic_itn": "missed_symbolic_itn",
            "prose_no_itn": "over_itn_in_prose",
            "char_disambig": "missed_disambiguation",
            "short_repair_restart": "clause_deletion",
            "correlative_keep": "clause_deletion",
        }
        dpo_row = {
            "id": f"{cid}_hardneg",
            "neg_kind": neg_kind_map.get(bucket, "v13_hard_neg"),
            "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
            "input": user_input,
            "chosen": decision,
            "rejected": hard_neg,
        }
    return sft_row, dpo_row


def cmd_download(args: argparse.Namespace) -> None:
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key:
        raise SystemExit("ANTHROPIC_API_KEY is required")

    specs_by_id: Dict[str, Dict[str, Any]] = {}
    for ln in (args.work_dir / "source_specs.jsonl").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            rec = json.loads(ln)
            specs_by_id[rec["id"]] = rec

    batches = json.loads((args.work_dir / "batches.json").read_text(encoding="utf-8"))
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []
    stats = {"total": 0, "ok": 0, "parse_fail": 0, "gate0_drop": 0, "keep": 0, "polish": 0}
    usage_totals = {"in": 0, "cache_read": 0, "cache_create": 0, "out": 0}

    for b in batches:
        resp = _api_request("GET", f"{ANTHROPIC_API_BASE}/messages/batches/{b['batch_id']}", api_key)
        if resp.get("processing_status") != "ended":
            raise SystemExit(f"Batch {b['batch_id']} not ended yet: {resp.get('processing_status')}")
        results_url = resp["results_url"]
        raw_jsonl = _api_request("GET", results_url, api_key, timeout=300)
        raw_path = args.work_dir / f"raw_{b['batch_id']}.jsonl"
        raw_path.write_text(raw_jsonl, encoding="utf-8")

        for ln in raw_jsonl.splitlines():
            if not ln.strip():
                continue
            stats["total"] += 1
            row = json.loads(ln)
            cid = row.get("custom_id", "")
            res = row.get("result") or {}
            if res.get("type") != "succeeded":
                stats["parse_fail"] += 1
                continue
            msg = res.get("message") or {}
            u = msg.get("usage") or {}
            usage_totals["in"] += int(u.get("input_tokens", 0))
            usage_totals["cache_read"] += int(u.get("cache_read_input_tokens", 0))
            usage_totals["cache_create"] += int(u.get("cache_creation_input_tokens", 0))
            usage_totals["out"] += int(u.get("output_tokens", 0))
            txt = "".join(c.get("text", "") for c in msg.get("content", []) if c.get("type") == "text")
            obj = extract_json_object(txt)
            if obj is None:
                stats["parse_fail"] += 1
                continue
            bucket = specs_by_id.get(cid, {}).get("bucket", "unknown")
            validated = validate_v13_record(cid, bucket, obj)
            if validated is None:
                stats["gate0_drop"] += 1
                continue
            sft_r, dpo_r = validated
            sft_rows.append(sft_r)
            if dpo_r is not None:
                dpo_rows.append(dpo_r)
            stats["ok"] += 1
            if sft_r["output"] == "KEEP":
                stats["keep"] += 1
            else:
                stats["polish"] += 1

    rng = random.Random(20261206)
    rng.shuffle(sft_rows)
    n_val = max(60, int(len(sft_rows) * 0.05))
    val_rows = sft_rows[:n_val]
    train_rows = sft_rows[n_val:]

    (args.work_dir / "v13_delta_sft_train.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in train_rows) + "\n", encoding="utf-8"
    )
    (args.work_dir / "v13_delta_sft_val.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in val_rows) + "\n", encoding="utf-8"
    )
    (args.work_dir / "v13_delta_dpo_pairs.jsonl").write_text(
        "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_rows) + "\n", encoding="utf-8"
    )

    # Exact batch cost report (50% off list $1/$5 + cache read $0.05).
    batch_cost = (
        usage_totals["in"] * 0.50
        + usage_totals["cache_create"] * 0.625
        + usage_totals["cache_read"] * 0.05
        + usage_totals["out"] * 2.50
    ) / 1e6
    print(
        f"[Download COMPLETE] stats={stats} train={len(train_rows)} val={len(val_rows)} "
        f"dpo={len(dpo_rows)} usage={usage_totals} est_batch_cost=${batch_cost:.2f}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_sub = sub.add_parser("submit")
    p_sub.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v13_batch"))
    p_sub.add_argument("--total", type=int, default=6000)
    p_sub.add_argument("--chunk-size", type=int, default=6000)
    p_sub.add_argument("--model", type=str, default=DEFAULT_HAIKU_MODEL)
    p_sub.add_argument("--seed", type=int, default=20261206)

    p_st = sub.add_parser("status")
    p_st.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v13_batch"))

    p_dl = sub.add_parser("download")
    p_dl.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_v13_batch"))

    args = ap.parse_args()
    if args.cmd == "submit":
        cmd_submit(args)
    elif args.cmd == "status":
        cmd_status(args)
    elif args.cmd == "download":
        cmd_download(args)


if __name__ == "__main__":
    main()
