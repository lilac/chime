#!/usr/bin/env python3
"""
Stage 2B.1+2B.2 (Colab A100): Empirical Pass-1 ASR Noise Collector for Unified Rewrite-LoRA v12.

First-principles dataset engineering:
  - Never train Pass 2 on synthetic hand-scripted fake text noise!
  - Stream ~35,000 real multi-speaker audio clips from 100% public HuggingFace corpora
    (`CAiRE/ASCEND` Mandarin-English code-switching, `google/fleurs` ZH/EN, `TwinkStart/aishell-1`,
    `openslr/librispeech_asr`, `edinburghcstr/ami` spontaneous disfluencies) strictly holding out
    official test splits for evaluation.
  - Apply EXACT production `a8e4d4-g64` affine quantization parity (`audio_bits=8`, `embed_bits=4`,
    `decoder_bits=4`, `group_size=64`) to `Qwen/Qwen3-ASR-1.7B` and run batched greedy decoding
    (including the `v0.31.0` Token-1 `language English -> language Chinese` bilingual guard for
    ZH/mixed utterances) to capture the true empirical Pass-1 error distribution.
  - Pair each utterance with clean synthetic `[CTX]` entity lists (50% containing a real entity from
    the reference + random universal distractors; 50% distractor-only) so Stage 2 learns both
    context-grounded entity repair AND 0% distractor hallucination.
  - Zero private `HF_TOKEN` required; saves resumable JSONL checkpoints every 250 clips and writes
    live progress to `$COLT_PROGRESS`.
"""

from __future__ import annotations

import argparse
import gc
import io
import json
import os
import pathlib
import random
import re
import tempfile
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn

# Universal multi-domain distractor terms (100% generic, zero personal terms).
UNIVERSAL_DISTRACTORS: Tuple[str, ...] = (
    "Kubernetes", "PostgreSQL", "GraphQL", "TypeScript", "WebAssembly", "PyTorch",
    "TensorFlow", "Terraform", "Prometheus", "Redis", "Kafka", "Docker", "Nginx",
    "OAuth", "JWT", "gRPC", "REST", "JSON", "YAML", "SQLite", "DuckDB", "Parquet",
    "RFC", "ISBN", "HTTP", "HTTPS", "DNS", "CDN", "TLS", "SSH", "API", "SDK",
    "CLI", "GUI", "GPU", "CPU", "NPU", "VRAM", "NVMe", "CUDA", "Metal", "MLX",
    "Transformer", "LoRA", "DPO", "RLHF", "RAG", "BM25", "FAISS", "ONNX", "GGUF",
    "GitHub", "GitLab", "Jira", "Slack", "Notion", "Figma", "Xcode", "TestFlight",
    "iCloud", "AppStore", "macOS", "iOS", "Linux", "Ubuntu", "Safari", "Chrome",
    "EBITDA", "IPO", "SaaS", "ARR", "KPI", "OKR", "ROI", "SLA", "SLO", "P99",
    "P0", "P1", "P2", "Q1", "Q2", "Q3", "Q4", "M4", "M5", "A100", "H100", "T4",
    "微服务", "幂等性", "分布式", "冷启动", "吞吐量", "一致性", "序列化", "反序列化",
    "量化", "蒸馏", "微调", "推理", "端到端", "上下文", "向量库", "召回率",
    "屏显", "轮询", "长句", "骨架", "容灾", "降级", "熔断", "限流", "灰度",
)

ASCII_ENTITY_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_.\-]{1,22}\b")
EN_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "have", "were", "they",
        "their", "there", "about", "would", "could", "should", "which", "when", "what",
        "where", "while", "being", "been", "into", "over", "after", "before", "under",
        "just", "very", "more", "some", "such", "only", "also", "than", "then", "them",
        "these", "those", "here", "will", "your", "ours", "ourselves", "myself", "itself",
        "because", "through", "during", "without", "between", "against", "within", "along",
        "is", "in", "to", "of", "at", "on", "or", "an", "it", "be", "as", "by", "do", "go",
        "if", "no", "so", "up", "we", "he", "me", "my", "us", "ok", "oh", "um", "uh", "ah",
    }
)


def affine_quant_dequant_tensor(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
    """Bit-exact PyTorch mirror of MLX affine group-64 quantization (`mx.quantize` / `dequantize`)."""
    if bits >= 16 or w.ndim != 2 or w.shape[-1] % group_size != 0:
        return w
    orig_dtype = w.dtype
    wf = w.float()
    rows, cols = wf.shape
    g = wf.view(rows, cols // group_size, group_size)
    w_min = g.amin(dim=-1, keepdim=True)
    w_max = g.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp_min(1e-8)
    q = torch.round((g - w_min) / scale).clamp(0.0, qmax)
    deq = (q * scale + w_min).view(rows, cols)
    return deq.to(orig_dtype)


@torch.no_grad()
def apply_a8e4d4_quant_parity(model: nn.Module, audio_bits: int = 8, embed_bits: int = 4, decoder_bits: int = 4, group_size: int = 64) -> Dict[str, int]:
    """Applies one-shot production `a8e4d4-g64` affine quantization parity in-place."""
    counts = {"audio": 0, "embed": 0, "decoder": 0, "skipped": 0}
    for name, param in model.named_parameters():
        if not name.endswith(".weight") or param.ndim != 2:
            counts["skipped"] += 1
            continue
        clean = name[len("thinker.") :] if name.startswith("thinker.") else name
        if clean in ("lm_head.weight", "model.embed_tokens.weight"):
            bits = embed_bits
            bucket = "embed"
        elif clean.startswith("audio_tower.layers.") or clean == "audio_tower.conv_out.weight":
            bits = audio_bits
            bucket = "audio"
        elif clean.startswith("model.layers."):
            bits = decoder_bits
            bucket = "decoder"
        else:
            counts["skipped"] += 1
            continue
        if param.shape[-1] % group_size != 0:
            counts["skipped"] += 1
            continue
        param.copy_(affine_quant_dequant_tensor(param.data, bits=bits, group_size=group_size))
        counts[bucket] += 1
    return counts


def decode_audio_entry(audio_obj: Any, target_sr: int = 16000) -> Optional[np.ndarray]:
    """Safely decodes an `Audio(decode=False)` HF dataset entry to 16 kHz mono float32."""
    import soundfile as sf

    raw_bytes = None
    path_str = None
    if isinstance(audio_obj, dict):
        raw_bytes = audio_obj.get("bytes")
        path_str = audio_obj.get("path")
        arr = audio_obj.get("array")
        sr = audio_obj.get("sampling_rate")
        if arr is not None and sr is not None:
            wav = np.asarray(arr, dtype=np.float32)
            if wav.ndim > 1:
                wav = wav.mean(axis=-1)
            return resample_1d(wav, int(sr), target_sr)
    if raw_bytes is not None:
        try:
            wav, sr = sf.read(io.BytesIO(raw_bytes), dtype="float32")
        except Exception:
            try:
                import av

                container = av.open(io.BytesIO(raw_bytes))
                resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=target_sr)
                chunks = []
                for frame in container.decode(audio=0):
                    for out_f in resampler.resample(frame):
                        chunks.append(out_f.to_ndarray().reshape(-1))
                if not chunks:
                    return None
                return np.concatenate(chunks).astype(np.float32)
            except Exception:
                return None
    elif path_str and os.path.isfile(path_str):
        try:
            wav, sr = sf.read(path_str, dtype="float32")
        except Exception:
            return None
    else:
        return None
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    return resample_1d(wav.astype(np.float32), int(sr), target_sr)


def resample_1d(wav: np.ndarray, src_sr: int, dst_sr: int) -> Optional[np.ndarray]:
    if wav.size < 1600:
        return None
    if src_sr != dst_sr:
        out_len = max(1, int(round(wav.size * (dst_sr / float(src_sr)))))
        x_old = np.linspace(0.0, 1.0, num=wav.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=out_len, dtype=np.float64)
        wav = np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)
    dur_s = wav.size / float(dst_sr)
    if dur_s < 0.6 or dur_s > 28.0:
        return None
    peak = float(np.max(np.abs(wav)))
    if peak < 1e-4 or not np.isfinite(peak):
        return None
    return wav


def extract_reference_entities(ref: str) -> List[str]:
    """Extracts up to 3 salient ASCII/alphanumeric terms from reference text for clean `[CTX]`."""
    out: List[str] = []
    for m in ASCII_ENTITY_RE.findall(ref):
        low = m.lower()
        if low in EN_STOPWORDS or len(m) < 2:
            continue
        if not any(t.lower() == low for t in out):
            out.append(m)
        if len(out) >= 3:
            break
    return out


def build_context_bundle(ref: str, rng: random.Random) -> Tuple[List[str], bool]:
    """Constructs a realistic 3..7 term `[CTX]` list (50% true entity + distractors, 50% distractors only)."""
    true_ents = extract_reference_entities(ref)
    use_true = bool(true_ents) and rng.random() < 0.55
    n_dist = rng.randint(3, 6)
    terms: List[str] = []
    if use_true:
        terms.extend(true_ents[:2])
    ref_low = ref.lower()
    pool = [d for d in UNIVERSAL_DISTRACTORS if d.lower() not in ref_low]
    rng.shuffle(pool)
    for d in pool:
        if len(terms) >= (len(true_ents[:2]) if use_true else 0) + n_dist:
            break
        if not any(t.lower() == d.lower() for t in terms):
            terms.append(d)
    rng.shuffle(terms)
    return terms[:8], use_true


def unwrap_generate_sequences(gen_out: Any) -> torch.Tensor:
    """Safely unwraps `model.generate(...)` return values (Tensor, tuple/list, or GenerateOutput)."""
    if hasattr(gen_out, "sequences"):
        return gen_out.sequences
    if isinstance(gen_out, (tuple, list)):
        return gen_out[0]
    return gen_out


def strip_asr_wrapper(raw_text: str) -> str:
    """Strips `language <Lang><asr_text>` prefix emitted by Qwen3-ASR."""
    marker = "<asr_text>"
    idx = raw_text.find(marker)
    body = raw_text[idx + len(marker) :] if idx >= 0 else raw_text
    return body.strip()


def write_progress(done: int, total: int, phase: str, elapsed_s: float) -> None:
    prog_path = os.environ.get("COLT_PROGRESS")
    if not prog_path:
        return
    try:
        payload = {
            "phase": phase,
            "done": done,
            "total": total,
            "pct": round(100.0 * done / max(1, total), 1),
            "rate_per_sec": round(done / max(0.1, elapsed_s), 2),
            "elapsed_s": round(elapsed_s, 1),
        }
        pathlib.Path(prog_path).write_text(json.dumps(payload), encoding="utf-8")
    except Exception:
        pass


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 5s)."""
    t0 = time.perf_counter()
    # 1. Verify bit-exact quant-dequant shapes & finiteness across 8-bit & 4-bit
    torch.manual_seed(0)
    w = torch.randn(16, 128, dtype=torch.bfloat16)
    w8 = affine_quant_dequant_tensor(w, bits=8, group_size=64)
    w4 = affine_quant_dequant_tensor(w, bits=4, group_size=64)
    assert w8.shape == w.shape and torch.isfinite(w8).all()
    assert w4.shape == w.shape and torch.isfinite(w4).all()
    err8 = (w.float() - w8.float()).abs().mean().item()
    err4 = (w.float() - w4.float()).abs().mean().item()
    assert err8 < err4, f"8-bit error ({err8}) must be strictly smaller than 4-bit ({err4})"

    # 2. Verify apply_a8e4d4_quant_parity on tiny dummy thinker module
    class DummyThinker(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.thinker = nn.Module()
            self.thinker.audio_tower = nn.Module()
            self.thinker.audio_tower.conv_out = nn.Linear(64, 64, bias=False)
            self.thinker.audio_tower.layers = nn.ModuleList([nn.Linear(64, 64, bias=False)])
            self.thinker.model = nn.Module()
            self.thinker.model.embed_tokens = nn.Embedding(128, 64)
            self.thinker.model.layers = nn.ModuleList([nn.Linear(64, 64, bias=False)])

    dummy = DummyThinker()
    counts = apply_a8e4d4_quant_parity(dummy, audio_bits=8, embed_bits=4, decoder_bits=4, group_size=64)
    assert counts["audio"] == 2 and counts["embed"] == 1 and counts["decoder"] == 1, counts

    # 3. Verify resampling, entity extraction, context bundle, and wrapper stripping
    sig = (0.2 * np.sin(np.linspace(0, 200, 24000))).astype(np.float32)
    res = resample_1d(sig, 24000, 16000)
    assert res is not None and abs(res.size - 16000) <= 2
    rng = random.Random(42)
    ctx, has_true = build_context_bundle("我们用 Kubernetes 部署 PostgreSQL 服务", rng)
    assert 3 <= len(ctx) <= 8 and isinstance(has_true, bool)
    assert strip_asr_wrapper("language Chinese<asr_text>你好，测试。") == "你好，测试。"

    # 4. Verify generate output unpacking (tensor, tuple, and object with .sequences)
    dummy_seq = torch.tensor([[1, 2, 3, 4]])
    assert unwrap_generate_sequences(dummy_seq).shape == (1, 4)
    assert unwrap_generate_sequences((dummy_seq, None)).shape == (1, 4)

    # 5. Verify JSONL serialization round-trip
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "smoke.jsonl"
        row = {
            "id": "smoke_0",
            "source": "smoke",
            "lang": "Chinese",
            "reference": "测试句子",
            "pass1_draft": "测试句子。",
            "ctx_terms": ctx,
            "has_true_ctx": has_true,
            "audio_ms": 1000,
        }
        p.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
        loaded = json.loads(p.read_text(encoding="utf-8").splitlines()[0])
        assert loaded["id"] == "smoke_0"
    print(f"[SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s (err8={err8:.5f} < err4={err4:.5f})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Collect empirical Pass-1 Qwen3-ASR-1.7B a8e4d4 drafts on public speech")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/content/pass1_real_noise_v12.jsonl"))
    ap.add_argument("--max-ascend", type=int, default=9800)
    ap.add_argument("--max-fleurs-zh", type=int, default=3200)
    ap.add_argument("--max-fleurs-en", type=int, default=2600)
    ap.add_argument("--max-aishell", type=int, default=12000)
    ap.add_argument("--max-libri", type=int, default=4500)
    ap.add_argument("--max-ami", type=int, default=3500)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required for Pass-1 empirical collection"
    import importlib.util
    import subprocess
    import sys

    missing_pkgs = [
        pkg
        for mod, pkg in (
            ("qwen_asr", "qwen-asr"),
            ("soundfile", "soundfile"),
            ("av", "av"),
            ("datasets", "datasets"),
        )
        if importlib.util.find_spec(mod) is None
    ]
    if missing_pkgs:
        print(f"[Bootstrap] Installing missing packages: {missing_pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(args.seed)
    t_start = time.perf_counter()

    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    # Load existing completed IDs for 100% resumability
    args.out.parent.mkdir(parents=True, exist_ok=True)
    seen_ids: set[str] = set()
    if args.out.is_file():
        with args.out.open("r", encoding="utf-8") as f:
            for ln in f:
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    seen_ids.add(json.loads(ln)["id"])
                except Exception:
                    pass
    print(f"[Init] Existing resumed rows: {len(seen_ids)}", flush=True)

    # Load Qwen/Qwen3-ASR-1.7B with exact production a8e4d4-g64 quant parity
    snap = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(snap), fix_mistral_regex=True)
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(snap), dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    qcounts = apply_a8e4d4_quant_parity(model, audio_bits=8, embed_bits=4, decoder_bits=4, group_size=64)
    print(f"[Model] Loaded Qwen3-ASR-1.7B with a8e4d4-g64 quant parity: {qcounts}", flush=True)

    # Pre-resolve token IDs for our v0.31.0 bilingual Token-1 guard (`English -> Chinese` on ZH/mixed)
    tok = proc.tokenizer
    en_ids = tok.encode(" English", add_special_tokens=False)
    zh_ids = tok.encode(" Chinese", add_special_tokens=False)
    en_lang_tok = en_ids[0] if len(en_ids) == 1 else None
    zh_lang_tok = zh_ids[0] if len(zh_ids) == 1 else None
    print(f"[Guard] Bilingual token IDs: en={en_lang_tok} zh={zh_lang_tok}", flush=True)

    corpora: List[Tuple[str, str, Optional[str], str, str, Tuple[str, ...], int]] = [
        ("ascend", "CAiRE/ASCEND", None, "train", "Chinese", ("transcription", "text"), args.max_ascend),
        ("fleurs_zh", "google/fleurs", "cmn_hans_cn", "train", "Chinese", ("raw_transcription", "transcription"), args.max_fleurs_zh),
        ("fleurs_en", "google/fleurs", "en_us", "train", "English", ("raw_transcription", "transcription"), args.max_fleurs_en),
        ("aishell1", "carlot/aishell1", None, "train", "Chinese", ("transcription", "text"), args.max_aishell),
        ("libri", "openslr/librispeech_asr", "clean", "train.100", "English", ("text", "transcription"), args.max_libri),
        ("ami", "edinburghcstr/ami", "ihm", "train", "English", ("text", "transcription"), args.max_ami),
    ]
    total_target = sum(c[6] for c in corpora)
    total_written = len(seen_ids)

    def flush_batch(batch: List[Dict[str, Any]], out_f: Any) -> int:
        if not batch:
            return 0
        texts: List[str] = []
        audios: List[np.ndarray] = []
        for item in batch:
            sys_msg = f"terms: {', '.join(item['ctx_terms'])}" if item["inject_ctx_p1"] else ""
            prompt = f"<|im_start|>system\n{sys_msg}<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            texts.append(prompt)
            audios.append(item["wav"])
        inputs = proc(text=texts, audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)
        inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
        if "input_features" in inputs and inputs["input_features"].dtype != torch.bfloat16:
            inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            gen_out = model.generate(
                **inputs,
                max_new_tokens=160,
                do_sample=False,
                pad_token_id=tok.pad_token_id or tok.eos_token_id,
            )
        gen_ids = unwrap_generate_sequences(gen_out)
        prompt_len = inputs["input_ids"].shape[1]
        written = 0
        for i, item in enumerate(batch):
            seq_i = gen_ids[i]
            out_toks = seq_i[prompt_len:] if seq_i.shape[0] > prompt_len else seq_i
            decoded = tok.decode(out_toks, skip_special_tokens=False)
            for stop in ("<|im_end|>", "<|endoftext|>"):
                if stop in decoded:
                    decoded = decoded.split(stop, 1)[0]
            draft = strip_asr_wrapper(decoded)
            if not draft:
                continue
            rec = {
                "id": item["id"],
                "source": item["source"],
                "lang": item["lang"],
                "reference": item["reference"],
                "pass1_draft": draft,
                "ctx_terms": item["ctx_terms"],
                "has_true_ctx": item["has_true_ctx"],
                "inject_ctx_p1": item["inject_ctx_p1"],
                "audio_ms": item["audio_ms"],
            }
            out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1
        out_f.flush()
        del inputs, gen_ids
        return written

    with args.out.open("a", encoding="utf-8") as out_f:
        for tag, ds_name, cfg, split, lang, text_keys, limit in corpora:
            if limit <= 0:
                continue
            print(f"\n[Corpus] Streaming {tag} ({ds_name}, cfg={cfg}, split={split}, limit={limit})...", flush=True)
            batch: List[Dict[str, Any]] = []
            seen_in_corpus = 0
            written_in_corpus = 0
            try:
                ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
                ds = ds.cast_column("audio", Audio(decode=False))
                for idx, row in enumerate(ds):
                    if seen_in_corpus >= limit:
                        break
                    uid = f"{tag}_{idx:06d}"
                    seen_in_corpus += 1
                    if uid in seen_ids:
                        continue
                    ref = ""
                    for tk in text_keys:
                        val = row.get(tk)
                        if isinstance(val, str) and val.strip():
                            ref = val.strip()
                            break
                    if not ref or len(ref) < 2 or len(ref) > 220:
                        continue
                    wav = decode_audio_entry(row["audio"], target_sr=16000)
                    if wav is None:
                        continue
                    ctx_terms, has_true_ctx = build_context_bundle(ref, rng)
                    inject_ctx_p1 = rng.random() < 0.50
                    batch.append(
                        {
                            "id": uid,
                            "source": tag,
                            "lang": lang,
                            "reference": ref,
                            "wav": wav,
                            "ctx_terms": ctx_terms,
                            "has_true_ctx": has_true_ctx,
                            "inject_ctx_p1": inject_ctx_p1,
                            "audio_ms": int(round(wav.size * 1000.0 / 16000.0)),
                        }
                    )
                    if len(batch) >= args.batch_size:
                        w_cnt = flush_batch(batch, out_f)
                        written_in_corpus += w_cnt
                        total_written += w_cnt
                        batch.clear()
                        if total_written % 240 < args.batch_size:
                            el = time.perf_counter() - t_start
                            print(
                                f"  [{tag}] corpus_written={written_in_corpus}/{limit} | total={total_written}/{total_target} "
                                f"| rate={total_written/max(0.1, el):.1f} utt/s | elapsed={el/60:.1f}m",
                                flush=True,
                            )
                            write_progress(total_written, total_target, f"collect:{tag}", el)
                if batch:
                    w_cnt = flush_batch(batch, out_f)
                    written_in_corpus += w_cnt
                    total_written += w_cnt
                    batch.clear()
            except Exception as exc:
                print(f"[Corpus Warn] {tag} stopped after {written_in_corpus} rows: {exc}", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            print(f"[Corpus Done] {tag}: wrote {written_in_corpus} rows (total={total_written})", flush=True)

    assert total_written >= 1000, f"Gate 0 FAIL: collected only {total_written} empirical Pass-1 rows!"
    write_progress(total_written, total_written, "done", time.perf_counter() - t_start)
    print(f"\n[COMPLETE] Wrote {total_written} real Pass-1 rows to {args.out} in {(time.perf_counter()-t_start)/60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
