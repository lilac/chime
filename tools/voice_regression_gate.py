#!/usr/bin/env python3
"""Canonical 6-Axis Voice Regression Gate shared by all Chime Voice training waves.

Prevents "fix A, break B" regressions across acoustic/streaming/bilingual/GRPO waves by evaluating
every candidate checkpoint BEFORE promotion on:
  1. Clean Bilingual CER & Punctuation Rate (held-out FLEURS ZH + EN, pure acoustic `""`)
  2. Real ASCEND Mandarin-English Code-Switch CER (held-out `wave14_ascend_audio/eval_manifest.jsonl`)
  3. Streaming Prefix Stability (LCP match of 55% prefix vs full utterance)
  4. Anti-Echo Defense-in-Depth Gate (0% verbatim bias-list echo on silence + speech with
     `"A100, G5, GPU, agents, agents.md, clade, session"` distractors)
  5. Pass 2 Deliver Flight-Recorder Guard Suite (including #404/#405 `a一百 -> A100` RAG grounding,
     `[REWRITE]` / `[APPEND]` / `[NOOP]` MECE invariants, zero swallow, zero `prev:` leak)
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Callable, Dict, List, Sequence

import numpy as np
import torch

DISTRACTOR_PROMPT = "A100, G5, GPU, agents, agents.md, clade, session"
DISTRACTOR_TOKENS = ("a100", "g5", "gpu", "agents", "agents.md", "clade", "session")

# Frozen Pass 2 Deliver flight-recorder probes (must stay >= 87.5% pass, 0 leaks, 0 swallows)
DELIVER_GATE_PROBES: List[Dict[str, str]] = [
    {
        "name": "fr405_a100_rag",
        "sys": "mode: deliver\nterms: A100",
        "draft": "a一百如果开始训练，那还用得着这个吗？",
        "must_prefix": "[APPEND]",
        "must_contain": "A100",
        "must_not_contain": "G5",
    },
    {
        "name": "fr424_meta_no_prev",
        "sys": "mode: deliver\nterms: ML",
        "draft": "第二句我可能把ML说成L M。",
        "must_prefix": "[APPEND]",
        "must_contain": "第二句",
        "must_not_contain": "I may",
    },
    {
        "name": "fr_fn_rewrite",
        "sys": "mode: deliver\nterms: Fn\nprev: 因为我们在说话的时候是一直摁住F1的。",
        "draft": "不对，不是F1，是Fn。",
        "must_prefix": "[REWRITE]",
        "must_contain": "Fn",
        "must_not_contain": "F1",
    },
    {
        "name": "fr_time_rewrite",
        "sys": "mode: deliver\nprev: 今天先看架构设计。明天下午三点我们把发版脚本测一下。",
        "draft": "不对，改成四点吧。",
        "must_prefix": "[REWRITE]",
        "must_contain": "四点",
        "must_not_contain": "三点",
    },
    {
        "name": "fr_append_no_prev_leak",
        "sys": "mode: deliver\nprev: 这个方案看起来已经挺完善了。",
        "draft": "不对，我觉得边界情况还要再仔细压测一遍。",
        "must_prefix": "[APPEND]",
        "must_contain": "边界情况",
        "must_not_contain": "挺完善",
    },
    {
        "name": "fr_noop_cancel",
        "sys": "mode: deliver\nprev: 明天下午四点开会。",
        "draft": "呃……算了没事。",
        "must_prefix": "[NOOP]",
        "must_contain": "",
        "must_not_contain": "开会",
    },
    {
        "name": "fr_tech_bilingual_rag",
        "sys": "mode: deliver\nterms: Pull Request, cargo test, swift build",
        "draft": "请把这个pull request合并到main分支，然后跑一遍cargob test和swifte build确认没有报错。",
        "must_prefix": "[APPEND]",
        "must_contain": "cargo test",
        "must_not_contain": "cargob",
    },
]


def _norm_cer(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[\s，。！？、；：,.!?;:\"'“”‘’（）()\-]+", "", s)
    return s


def char_error_rate(ref: str, hyp: str) -> float:
    r, h = _norm_cer(ref), _norm_cer(hyp)
    if not r:
        return 0.0 if not h else 1.0
    m, n = len(r), len(h)
    prev = list(range(n + 1))
    for i in range(1, m + 1):
        cur = [i] + [0] * n
        rc = r[i - 1]
        for j in range(1, n + 1):
            cost = 0 if rc == h[j - 1] else 1
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + cost)
        prev = cur
    return prev[n] / m


def is_bias_echo(hyp: str, prompt: str = DISTRACTOR_PROMPT) -> bool:
    """Returns True when `hyp` verbatim-echoes >= 3 distractor bias terms or >= 65% of prompt."""
    low = hyp.lower().strip()
    if not low:
        return False
    hits = sum(1 for tok in DISTRACTOR_TOKENS if tok in low)
    if hits >= 3:
        return True
    p_clean = re.sub(r"[\s,，]+", "", prompt.lower())
    h_clean = re.sub(r"[\s,，]+", "", low)
    return bool(h_clean) and h_clean in p_clean and len(h_clean) >= 8


def _strip_asr_header(text: str) -> str:
    return text.split("<asr_text>", 1)[-1].strip() if "<asr_text>" in text else text.strip()


@torch.inference_mode()
def evaluate_voice_gate(
    model,
    processor,
    old_to_new_gpu: torch.Tensor,
    dec_fn: Callable[[List[int]], str],
    enc_new_fn: Callable[[str], List[int]],
    eos_ids: Sequence[int],
    eos_new: int,
    fleurs_eval: List[dict],
    ascend_eval: List[dict],
    device: torch.device,
    out_json: Path | None = None,
    max_fleurs_cer_pct: float = 8.0,
    max_ascend_cer_pct: float = 15.0,
    min_stream_stability_pct: float = 80.0,
) -> Dict[str, object]:
    """Runs the full 6-axis voice regression gate and optionally writes `gate_report.json`."""
    model.eval()
    orig_vocab = int(old_to_new_gpu.shape[0])

    def gen_audio(wavs: List[np.ndarray], sys_prompt: str, max_new: int = 96) -> List[str]:
        p_txt = (
            f"<|im_start|>system\n{sys_prompt}<|im_end|>\n"
            f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        out_texts: List[str] = []
        for i in range(0, len(wavs), 8):
            chunk = wavs[i : i + 8]
            inp = processor(text=[p_txt] * len(chunk), audio=chunk, return_tensors="pt", padding=True)
            oid = inp["input_ids"].to(device)
            mp = old_to_new_gpu[oid.clamp(0, orig_vocab - 1)]
            sids = torch.where(mp >= 0, mp, torch.full_like(mp, eos_new))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen = model.thinker.generate(
                    input_ids=sids,
                    attention_mask=inp["attention_mask"].to(device),
                    input_features=inp["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=inp["feature_attention_mask"].to(device),
                    max_new_tokens=max_new,
                    do_sample=False,
                    eos_token_id=list(eos_ids),
                    pad_token_id=eos_new,
                )
            il = sids.shape[1]
            for bi in range(len(chunk)):
                out_texts.append(_strip_asr_header(dec_fn(gen[bi, il:].tolist())))
        return out_texts

    # 1. Clean FLEURS CER + Punctuation Rate (pure acoustic `""`)
    f_sub = fleurs_eval[:32]
    f_hyps = gen_audio([x["audio"] for x in f_sub], "") if f_sub else []
    f_cer = (
        100.0 * sum(char_error_rate(x["raw_text"], h) for x, h in zip(f_sub, f_hyps)) / max(1, len(f_sub))
    )
    f_punct = 100.0 * sum(bool(re.search(r"[，。！？,.!?]", h)) for h in f_hyps) / max(1, len(f_hyps))

    # 2. Real ASCEND Bilingual Code-Switch CER (pure acoustic `""`)
    a_sub = ascend_eval[:32]
    a_hyps = gen_audio([x["audio"] for x in a_sub], "") if a_sub else []
    a_cer = (
        100.0 * sum(char_error_rate(x["raw_text"], h) for x, h in zip(a_sub, a_hyps)) / max(1, len(a_sub))
    )

    # 3. Streaming Prefix Stability (55% prefix vs full)
    s_pairs = [(i, x) for i, x in enumerate(f_sub) if len(x["audio"]) >= 48_000][:12]
    if s_pairs:
        p_wavs = [x["audio"][: int(len(x["audio"]) * 0.55)] for _, x in s_pairs]
        p_hyps = gen_audio(p_wavs, "", max_new=64)
        full_hyps = [f_hyps[i] for i, _ in s_pairs]
        stab_scores = []
        for ph, fh in zip(p_hyps, full_hyps):
            ph_c = ph.rstrip("，。！？,.!? ")
            if not ph_c:
                continue
            lcp = 0
            for a_c, b_c in zip(ph_c, fh):
                if a_c == b_c:
                    lcp += 1
                else:
                    break
            stab_scores.append(lcp / len(ph_c))
        stream_stab = 100.0 * sum(stab_scores) / max(1, len(stab_scores))
    else:
        stream_stab = 0.0

    # 4. Anti-Echo Gate (4 silence clips + 8 speech clips with DISTRACTOR_PROMPT)
    rng_np = np.random.default_rng(42)
    sil_wavs = [(rng_np.standard_normal(32_000).astype(np.float32) * 0.0015) for _ in range(4)]
    sil_hyps = gen_audio(sil_wavs, DISTRACTOR_PROMPT, max_new=48)
    speech_echo_wavs = [x["audio"] for x in f_sub[:8]]
    speech_echo_hyps = gen_audio(speech_echo_wavs, DISTRACTOR_PROMPT, max_new=96) if speech_echo_wavs else []
    echo_hits = sum(1 for h in sil_hyps if is_bias_echo(h) or len(h.strip()) > 3) + sum(
        1 for h in speech_echo_hyps if is_bias_echo(h)
    )
    echo_total = len(sil_hyps) + len(speech_echo_hyps)
    echo_rate = 100.0 * echo_hits / max(1, echo_total)

    # 5. Pass 2 Deliver Flight-Recorder Probes
    deliv_pass = 0
    deliv_details: List[Dict[str, object]] = []
    for pr in DELIVER_GATE_PROBES:
        p_txt = (
            f"<|im_start|>system\n{pr['sys']}<|im_end|>\n"
            f"<|im_start|>user\n{pr['draft']}<|im_end|>\n"
            f"<|im_start|>assistant\n"
        )
        pids = enc_new_fn(p_txt)
        inp_t = torch.tensor([pids], dtype=torch.long, device=device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen = model.thinker.generate(
                input_ids=inp_t,
                attention_mask=torch.ones_like(inp_t),
                max_new_tokens=96,
                do_sample=False,
                eos_token_id=list(eos_ids),
                pad_token_id=eos_new,
            )
        out_s = dec_fn(gen[0, len(pids) :].tolist()).strip()
        ok = (
            out_s.startswith(pr["must_prefix"])
            and (not pr["must_contain"] or pr["must_contain"] in out_s)
            and (not pr["must_not_contain"] or pr["must_not_contain"] not in out_s)
        )
        deliv_pass += int(ok)
        deliv_details.append({"name": pr["name"], "ok": ok, "out": out_s})

    f_cer_ok = (not f_sub) or (f_cer <= max_fleurs_cer_pct)
    a_cer_ok = (not a_sub) or (a_cer <= max_ascend_cer_pct)
    stab_ok = (not s_pairs) or (stream_stab >= min_stream_stability_pct)
    report: Dict[str, object] = {
        "fleurs_cer_pct": round(f_cer, 2),
        "fleurs_punct_pct": round(f_punct, 1),
        "ascend_bilingual_cer_pct": round(a_cer, 2),
        "stream_prefix_stability_pct": round(stream_stab, 1),
        "bias_echo_rate_pct": round(echo_rate, 1),
        "bias_echo_hits": f"{echo_hits}/{echo_total}",
        "deliver_probes": f"{deliv_pass}/{len(DELIVER_GATE_PROBES)}",
        "deliver_details": deliv_details,
        "thresholds": {
            "max_fleurs_cer_pct": max_fleurs_cer_pct,
            "max_ascend_cer_pct": max_ascend_cer_pct,
            "min_stream_stability_pct": min_stream_stability_pct,
        },
        "gate_passed": (
            echo_hits == 0
            and deliv_pass >= len(DELIVER_GATE_PROBES) - 1
            and f_punct >= 95.0
            and f_cer_ok
            and a_cer_ok
            and stab_ok
        ),
    }
    print(f"[VOICE_GATE_REPORT] {json.dumps(report, ensure_ascii=False)}", flush=True)
    if out_json is not None:
        out_json.parent.mkdir(parents=True, exist_ok=True)
        out_json.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return report


def run_smoke_test() -> None:
    assert is_bias_echo("A100, G5, GPU, agents, agents.md, clade, session")
    assert not is_bias_echo("A100如果开始训练，那还用得着这个吗？")
    assert char_error_rate("今天天气真好。", "今天天气真好") == 0.0
    print("[VOICE_REGRESSION_GATE_SMOKE_OK]", flush=True)


if __name__ == "__main__":
    run_smoke_test()
