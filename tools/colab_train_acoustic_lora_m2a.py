#!/usr/bin/env python3
"""
M2-A (Colab L4): Frozen `Qwen3-ASR-1.7B a8e4d4-g64` + Dual-Locus Bilingual Acoustic &
Context-Prompt Following LoRA (`~4.5 MB` FP16, single `.safetensors` with uniform `scale=1.0`).

Targets BOTH root causes proven by real-WAV ablation (`ID=949, 950, 953, 954`):
  1. `audio_tower.layers.{16..23}.self_attn.{q_proj,k_proj,v_proj,out_proj}` (Rank-24, alpha=24):
     sharpens acoustic embeddings for short English technical words embedded in Mandarin speech
     (`debug`, `lib`, `git`, `sql`, `clippy`, ...).
  2. `model.layers.{20..27}.self_attn.{q_proj,v_proj,o_proj}` (Rank-8, alpha=8):
     strengthens cross-modal `system_prompt` context-following when a matching term appears in
     Line-1 bias (`term1, term2, ...`) while strictly ignoring distractors & silence.

Both loci share `scale = alpha / rank = 1.0`, matching `crates/voice/src/model.rs` bit-for-bit!
Canonical Multi-Task Replay Mix:
  - 45% real multi-speaker public speech (`CAiRE/ASCEND`, `FLEURS ZH/EN`, `carlot/aishell1`)
  - 40% combined adversarial + M2-A bilingual short-tech-word + context-following/distractor WAVs
  - 15% silence + 1/f pink noise with adversarial distractor prompts (`language None<asr_text>`)
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import io
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

UNIVERSAL_DISTRACTORS: Tuple[str, ...] = (
    "Kubernetes", "PostgreSQL", "GraphQL", "TypeScript", "WebAssembly", "PyTorch",
    "TensorFlow", "Terraform", "Prometheus", "Redis", "Kafka", "Docker", "Nginx",
    "OAuth", "JWT", "gRPC", "REST", "JSON", "YAML", "SQLite", "DuckDB", "Parquet",
    "RFC", "ISBN", "HTTP", "HTTPS", "DNS", "CDN", "TLS", "SSH", "API", "SDK",
    "CLI", "GUI", "GPU", "CPU", "NPU", "VRAM", "NVMe", "CUDA", "Metal", "MLX",
    "Transformer", "LoRA", "DPO", "RLHF", "RAG", "BM25", "FAISS", "ONNX", "GGUF",
    "GitHub", "GitLab", "Jira", "Slack", "Notion", "Figma", "Xcode", "TestFlight",
    "debug", "lib", "git", "sql", "clippy", "cargo", "rust", "swift", "diff", "mock",
    "微服务", "幂等性", "分布式", "冷启动", "吞吐量", "一致性", "序列化", "反序列化",
    "量化", "蒸馏", "微调", "推理", "端到端", "上下文", "向量库", "召回率",
)

ENCODER_LORA_LAYERS: Tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)
ENCODER_LORA_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")
DECODER_LORA_LAYERS: Tuple[int, ...] = (20, 21, 22, 23, 24, 25, 26, 27)
DECODER_LORA_PROJS: Tuple[str, ...] = ("q_proj", "v_proj", "o_proj")


def resample_1d(wav: np.ndarray, orig_sr: int, target_sr: int = 16000) -> Optional[np.ndarray]:
    if wav.size < 160 or orig_sr <= 0:
        return None
    if orig_sr == target_sr:
        out = wav.astype(np.float32, copy=False)
    else:
        n_out = max(1, int(round(wav.size * float(target_sr) / float(orig_sr))))
        x_old = np.linspace(0.0, 1.0, num=wav.size, dtype=np.float64)
        x_new = np.linspace(0.0, 1.0, num=n_out, dtype=np.float64)
        out = np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)
    if out.size < int(0.35 * target_sr) or out.size > int(22.0 * target_sr):
        return None
    return np.clip(out, -1.0, 1.0).astype(np.float32)


def affine_quant_dequant_tensor(w: torch.Tensor, bits: int, group_size: int = 64) -> torch.Tensor:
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
    return (q * scale + w_min).view(rows, cols).to(orig_dtype)


@torch.no_grad()
def apply_a8e4d4_quant_parity(
    model: nn.Module, audio_bits: int = 8, embed_bits: int = 4, decoder_bits: int = 4, group_size: int = 64
) -> Dict[str, int]:
    counts = {"audio": 0, "embed": 0, "decoder": 0, "skipped": 0}
    for name, param in model.named_parameters():
        if not name.endswith(".weight") or param.ndim != 2:
            counts["skipped"] += 1
            continue
        clean = name[len("thinker.") :] if name.startswith("thinker.") else name
        if clean in ("lm_head.weight", "model.embed_tokens.weight"):
            bits, bucket = embed_bits, "embed"
        elif clean.startswith("audio_tower.layers.") or clean == "audio_tower.conv_out.weight":
            bits, bucket = audio_bits, "audio"
        elif clean.startswith("model.layers."):
            bits, bucket = decoder_bits, "decoder"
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
                return resample_1d(np.concatenate(chunks).astype(np.float32), target_sr, target_sr) if chunks else None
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


class QuantParityLoraLinear(nn.Module):
    """Frozen quantized Linear + trainable FP32 LoRA (`scale = alpha / rank = 1.0`)."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), dtype=torch.float32, device=dev))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), dtype=torch.float32, device=dev))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_dual_locus_lora(
    model: nn.Module,
    enc_rank: int = 24,
    dec_rank: int = 8,
) -> Tuple[int, int]:
    """Attaches Rank-24 (scale=1.0) on top-8 audio encoder + Rank-8 (scale=1.0) on top-8 decoder attn."""
    for p in model.parameters():
        p.requires_grad_(False)
    enc_attached = 0
    for idx in ENCODER_LORA_LAYERS:
        for proj in ENCODER_LORA_PROJS:
            for prefix in ("thinker.audio_tower", "audio_tower"):
                parent_path = f"{prefix}.layers.{idx}.self_attn"
                try:
                    parent = model.get_submodule(parent_path)
                except AttributeError:
                    continue
                if hasattr(parent, proj) and isinstance(getattr(parent, proj), nn.Linear):
                    setattr(parent, proj, QuantParityLoraLinear(getattr(parent, proj), rank=enc_rank, alpha=float(enc_rank)))
                    enc_attached += 1
                    break

    dec_attached = 0
    if dec_rank > 0:
        for idx in DECODER_LORA_LAYERS:
            for proj in DECODER_LORA_PROJS:
                for prefix in ("thinker.model", "model"):
                    parent_path = f"{prefix}.layers.{idx}.self_attn"
                    try:
                        parent = model.get_submodule(parent_path)
                    except AttributeError:
                        continue
                    if hasattr(parent, proj) and isinstance(getattr(parent, proj), nn.Linear):
                        setattr(parent, proj, QuantParityLoraLinear(getattr(parent, proj), rank=dec_rank, alpha=float(dec_rank)))
                        dec_attached += 1
                        break
    return enc_attached, dec_attached


def export_m2a_lora(
    model: nn.Module,
    out_dir: pathlib.Path,
    enc_rank: int,
    dec_rank: int,
    meta: Dict[str, Any],
) -> Tuple[pathlib.Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, QuantParityLoraLinear):
            clean = name[len("thinker.") :] if name.startswith("thinker.") else name
            assert clean.startswith(("audio_tower.layers.", "model.layers.")), f"Unexpected LoRA key: {clean}"
            for bad in (".orig.", ".inner.", ".base."):
                assert bad not in clean, f"Wrapper prefix leaked into LoRA key: {clean}"
            tensors[f"{clean}.lora_A.weight"] = mod.lora_A.detach().to(dtype=torch.float16, device="cpu").contiguous()
            tensors[f"{clean}.lora_B.weight"] = mod.lora_B.detach().to(dtype=torch.float16, device="cpu").contiguous()
    assert tensors, "Exported zero LoRA tensors!"
    st_path = out_dir / "acoustic_enc_a8e4d4_r24.safetensors"
    save_file(tensors, str(st_path))
    cfg = {
        "name": "acoustic_enc_a8e4d4_r24",
        "encoder_rank": enc_rank,
        "decoder_rank": dec_rank,
        "scale": 1.0,
        "num_modules": len(tensors) // 2,
        "base_model": "Qwen/Qwen3-ASR-1.7B",
        "quant_parity": "a8e4d4-g64",
        **meta,
    }
    (out_dir / "acoustic_enc_a8e4d4_r24.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path, len(tensors)


def build_response_labels_from_im_start(input_ids: torch.Tensor, im_start_id: int, pad_id: int) -> torch.Tensor:
    """Derives exact response mask from the LAST `<|im_start|>` token (+3 skips `<|im_start|>assistant\\n`)."""
    labels = torch.full_like(input_ids, -100)
    bsz, seqlen = input_ids.shape
    for b in range(bsz):
        row = input_ids[b]
        starts = (row == im_start_id).nonzero(as_tuple=False).view(-1)
        if starts.numel() == 0:
            continue
        resp_start = int(starts[-1].item()) + 3
        if resp_start < seqlen:
            valid = row[resp_start:] != pad_id
            labels[b, resp_start:] = torch.where(valid, row[resp_start:], torch.full_like(row[resp_start:], -100))
    return labels


def synth_silence_or_pink(rng: np.random.Generator, secs: float = 2.0) -> np.ndarray:
    n = int(round(secs * 16000))
    if rng.random() < 0.4:
        return np.zeros(n, dtype=np.float32)
    w = rng.standard_normal(n).astype(np.float32)
    pink = np.cumsum(w * 0.05).astype(np.float32)
    pink -= np.mean(pink)
    peak = float(np.max(np.abs(pink)) + 1e-8)
    return (pink / peak * float(rng.uniform(0.0005, 0.006))).astype(np.float32)


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 5s)."""
    t0 = time.perf_counter()
    torch.manual_seed(0)

    class TinyEncLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.out_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)
            return x + self.self_attn.out_proj(a)

    class TinyDecLayer(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.k_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            a = self.self_attn.q_proj(x) + self.self_attn.k_proj(x) + self.self_attn.v_proj(x)
            return x + self.self_attn.o_proj(a)

    class TinyAsr(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.thinker = nn.Module()
            self.thinker.audio_tower = nn.Module()
            self.thinker.audio_tower.layers = nn.ModuleList([TinyEncLayer(d) for _ in range(24)])
            self.thinker.model = nn.Module()
            self.thinker.model.embed_tokens = nn.Embedding(128, d)
            self.thinker.model.layers = nn.ModuleList([TinyDecLayer(d) for _ in range(28)])
            self.thinker.lm_head = nn.Linear(d, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for layer in self.thinker.audio_tower.layers:
                h = layer(h)
            for layer in self.thinker.model.layers:
                h = layer(h)
            return self.thinker.lm_head(h)

    m = TinyAsr()
    n_enc, n_dec = attach_dual_locus_lora(m, enc_rank=24, dec_rank=8)
    assert n_enc == 32 and n_dec == 24, f"Expected (32, 24), got ({n_enc}, {n_dec})"
    trainable = [p for p in m.parameters() if p.requires_grad]
    frozen = [p for p in m.parameters() if not p.requires_grad]
    assert len(trainable) == (32 + 24) * 2 and len(frozen) > 0

    opt = torch.optim.AdamW(trainable, lr=1e-3)
    x = torch.randn(2, 6, 64)
    y = torch.randint(0, 128, (2, 6))
    logits = m(x)
    loss = F.cross_entropy(logits.reshape(-1, 128), y.reshape(-1))
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert all(p.grad is None for p in frozen)
    opt.step()

    ids = torch.tensor([[10, 1, 2, 3, 10, 5, 6, 7, 8, 9, 0]])
    lbs = build_response_labels_from_im_start(ids, im_start_id=10, pad_id=0)
    assert (lbs[0, :7] == -100).all() and (lbs[0, 7:10] == torch.tensor([7, 8, 9])).all() and lbs[0, 10] == -100

    with tempfile.TemporaryDirectory() as td:
        st_path, n_keys = export_m2a_lora(m, pathlib.Path(td), enc_rank=24, dec_rank=8, meta={"step": 1})
        assert n_keys == 112
        sd = load_file(str(st_path))
        assert len(sd) == 112
        enc_keys = [k for k in sd if k.startswith("audio_tower.layers.")]
        dec_keys = [k for k in sd if k.startswith("model.layers.")]
        assert len(enc_keys) == 64 and len(dec_keys) == 48
        for k, v in sd.items():
            assert k.endswith((".lora_A.weight", ".lora_B.weight"))
            assert v.dtype == torch.float16 and torch.isfinite(v).all()
    print(f"[SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s (loss={loss.item():.3f})")


def write_progress(step: int, total: int, loss: float) -> None:
    p = os.environ.get("COLT_PROGRESS")
    if not p:
        return
    try:
        pathlib.Path(p).write_text(
            json.dumps({"phase": "m2a_dual_locus_lora", "step": step, "total": total, "loss": round(loss, 4)}),
            encoding="utf-8",
        )
    except Exception:
        pass


def load_audio_pool_from_tar_or_dir(src: pathlib.Path, extract_tag: str) -> List[Dict[str, Any]]:
    manifest_path: Optional[pathlib.Path] = None
    wav_dir: Optional[pathlib.Path] = None
    if src.is_dir():
        manifests = list(src.rglob("manifest.jsonl"))
        if manifests:
            manifest_path = manifests[0]
            wav_dir = manifest_path.parent
    elif src.is_file():
        extract_root = pathlib.Path(f"/tmp/adv_extracted_{extract_tag}")
        extract_root.mkdir(parents=True, exist_ok=True)
        print(f"[Extract] Unpacking {src} -> {extract_root}", flush=True)
        with tarfile.open(src, "r:*") as tf:
            tf.extractall(extract_root)
        manifests = list(extract_root.rglob("manifest.jsonl"))
        assert manifests, f"No manifest.jsonl found after extracting {src}"
        manifest_path = manifests[0]
        wav_dir = manifest_path.parent
    if not manifest_path or not wav_dir:
        return []
    pool: List[Dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as f:
        for ln in f:
            if not ln.strip():
                continue
            r = json.loads(ln)
            rel = r.get("wav_file") or r.get("audio_file") or ""
            wp = wav_dir / rel
            ref_txt = r.get("reference") or r.get("clean_target") or ""
            cat = r.get("source") or r.get("category") or ""
            if wp.is_file() and r.get("spoken_script"):
                use_ref = bool(
                    ref_txt
                    and cat
                    in (
                        "bilingual_acronym_itn",
                        "zh_homophone_context",
                        "short_bilingual_guard",
                        "bilingual_ctx_follow",
                        "bilingual_bare_acoustic",
                        "distractor_immunity",
                    )
                )
                pool.append(
                    {
                        "wav_path": wp,
                        "lang": "Chinese" if r.get("lang") != "English" else "English",
                        "target_text": ref_txt if use_ref else r["spoken_script"],
                        "ctx_terms": r.get("ctx_terms") or [],
                        "category": cat,
                    }
                )
    return pool


def format_pass1_bias_prompt(terms: List[str], rng: random.Random) -> str:
    """Matches `crates/core/src/voice_bridge.rs` (85% bare comma-separated, 15% `terms:` compat)."""
    if not terms:
        return ""
    joined = ", ".join(terms)
    return f"terms: {joined}" if rng.random() < 0.15 else joined


def main() -> None:
    ap = argparse.ArgumentParser(description="Train M2-A Dual-Locus LoRA on frozen Qwen3-ASR-1.7B a8e4d4")
    ap.add_argument("--v12-adv-tar", type=pathlib.Path, default=pathlib.Path("/content/chime_v12_adv_audio.tar"))
    ap.add_argument("--m2a-adv-tar", type=pathlib.Path, default=pathlib.Path("/content/chime_m2a_adv_audio.tar"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_m2a_acoustic_lora"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.0e-4)
    ap.add_argument("--enc-rank", type=int, default=24)
    ap.add_argument("--dec-rank", type=int, default=8)
    ap.add_argument("--max-public-per-ds", type=int, default=1800)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    missing_pkgs = [
        pkg
        for mod, pkg in (("qwen_asr", "qwen-asr"), ("soundfile", "soundfile"), ("av", "av"), ("datasets", "datasets"))
        if importlib.util.find_spec(mod) is None
    ]
    if missing_pkgs:
        print(f"[Bootstrap] Installing {missing_pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261206)
    rng_np = np.random.default_rng(20261206)

    import soundfile as sf
    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    v12_pool = load_audio_pool_from_tar_or_dir(args.v12_adv_tar, "v12") if args.v12_adv_tar.exists() else []
    m2a_pool = load_audio_pool_from_tar_or_dir(args.m2a_adv_tar, "m2a") if args.m2a_adv_tar.exists() else []
    print(f"[Gate 0] Loaded v12_adv={len(v12_pool)} | m2a_bilingual={len(m2a_pool)}", flush=True)
    assert len(m2a_pool) >= 500, f"Gate 0 FAIL: m2a_pool={len(m2a_pool)} < 500"

    public_pool: List[Dict[str, Any]] = []
    for ds_name, cfg, split, lang, keys in (
        ("CAiRE/ASCEND", None, "train", "Chinese", ("transcription", "text")),
        ("google/fleurs", "cmn_hans_cn", "train", "Chinese", ("raw_transcription", "transcription")),
        ("google/fleurs", "en_us", "train", "English", ("raw_transcription", "transcription")),
        ("carlot/aishell1", None, "train", "Chinese", ("transcription", "text")),
    ):
        cnt = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row in ds:
                if cnt >= args.max_public_per_ds:
                    break
                txt = next((row[k].strip() for k in keys if isinstance(row.get(k), str) and row[k].strip()), "")
                if len(txt) < 2 or len(txt) > 180:
                    continue
                wav = decode_audio_entry(row["audio"], target_sr=16000)
                if wav is None:
                    continue
                public_pool.append({"wav": wav, "lang": lang, "target_text": txt, "ctx_terms": []})
                cnt += 1
        except Exception as exc:
            print(f"[Warn] {ds_name} stopped at {cnt}: {exc}", flush=True)
        print(f"[Corpus] {ds_name}: loaded {cnt} real clips", flush=True)

    assert len(public_pool) >= 500, f"Gate 0 FAIL: public_pool={len(public_pool)} < 500"

    rng.shuffle(public_pool)
    rng.shuffle(v12_pool)
    rng.shuffle(m2a_pool)
    val_pub, train_pub = public_pool[:40], public_pool[40:]
    val_m2a, train_m2a = m2a_pool[:50], m2a_pool[50:]
    train_v12 = v12_pool

    snap = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(snap), fix_mistral_regex=True)
    tok = proc.tokenizer
    im_start_id = int(tok.convert_tokens_to_ids("<|im_start|>"))
    pad_id = int(tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    print(f"[GPU] {torch.cuda.get_device_name(0)} | amp_dtype={amp_dtype}", flush=True)

    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(snap), dtype=amp_dtype).to(device)
    if hasattr(model, "thinker") and hasattr(model.thinker, "config"):
        model.thinker.config.use_cache = False
    apply_a8e4d4_quant_parity(model, audio_bits=8, embed_bits=4, decoder_bits=4, group_size=64)
    n_enc, n_dec = attach_dual_locus_lora(model, enc_rank=args.enc_rank, dec_rank=args.dec_rank)
    assert n_enc == 32 and n_dec == 24, f"Expected (32, 24) LoRA modules, got ({n_enc}, {n_dec})"
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(
        f"[Model] Frozen a8e4d4-g64 + {n_enc} Enc-R{args.enc_rank} + {n_dec} Dec-R{args.dec_rank} LoRA modules (scale=1.0)",
        flush=True,
    )

    def sample_training_item() -> Tuple[np.ndarray, str, str]:
        u = rng.random()
        if u < 0.15:
            # 15% silence / pink noise + adversarial distractor prompt -> `language None<asr_text>`
            wav = synth_silence_or_pink(rng_np, secs=float(rng.uniform(1.0, 3.0)))
            dist = rng.sample(UNIVERSAL_DISTRACTORS, rng.randint(4, 8))
            return wav, format_pass1_bias_prompt(dist, rng), "language None<asr_text>"
        if u < 0.43:
            # 28% M2-A bilingual short-English-tech-word + context-following / bare / distractor clips
            it = rng.choice(train_m2a)
            wav, _ = sf.read(str(it["wav_path"]), dtype="float32")
            sys_p = format_pass1_bias_prompt(it["ctx_terms"], rng) if it["ctx_terms"] else ""
            return wav.astype(np.float32), sys_p, f"language {it['lang']}<asr_text>{it['target_text']}"
        if u < 0.55 and train_v12:
            # 12% v12 adversarial clips (acronyms, homophones, stutters)
            it = rng.choice(train_v12)
            wav, _ = sf.read(str(it["wav_path"]), dtype="float32")
            sys_p = format_pass1_bias_prompt(it["ctx_terms"], rng) if (it["ctx_terms"] and rng.random() < 0.50) else ""
            return wav.astype(np.float32), sys_p, f"language {it['lang']}<asr_text>{it['target_text']}"
        # 45% real multi-speaker public speech (with 20% random distractor prompts for extra immunity!)
        it = rng.choice(train_pub)
        sys_p = (
            format_pass1_bias_prompt(rng.sample(UNIVERSAL_DISTRACTORS, rng.randint(3, 6)), rng)
            if rng.random() < 0.20
            else ""
        )
        return it["wav"], sys_p, f"language {it['lang']}<asr_text>{it['target_text']}"

    def eval_nll(items: List[Dict[str, Any]], is_adv: bool) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for it in items:
                wav = sf.read(str(it["wav_path"]), dtype="float32")[0].astype(np.float32) if is_adv else it["wav"]
                sys_p = ", ".join(it["ctx_terms"]) if (is_adv and it["ctx_terms"]) else ""
                full_text = (
                    f"<|im_start|>system\n{sys_p}<|im_end|>\n"
                    f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
                    f"<|im_start|>assistant\nlanguage {it['lang']}<asr_text>{it['target_text']}<|im_end|>"
                )
                inp = proc(text=[full_text], audio=[wav], sampling_rate=16000, return_tensors="pt", padding=True)
                inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
                if "input_features" in inp:
                    inp["input_features"] = inp["input_features"].to(amp_dtype)
                lbs = build_response_labels_from_im_start(inp["input_ids"], im_start_id, pad_id)
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model.thinker(**inp)
                    ls = F.cross_entropy(
                        out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                        lbs[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                if torch.isfinite(ls):
                    losses.append(float(ls.item()))
        return float(np.mean(losses)) if losses else 99.0

    base_pub_nll = eval_nll(val_pub, is_adv=False)
    base_m2a_nll = eval_nll(val_m2a, is_adv=True)
    print(f"[Baseline NLL] public={base_pub_nll:.4f} | m2a_bilingual={base_m2a_nll:.4f}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.05)

    model.train()
    opt.zero_grad()
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        step_loss = 0.0
        for _ in range(args.grad_accum):
            wavs, texts = [], []
            for _ in range(args.batch_size):
                wav, sys_p, target = sample_training_item()
                full_text = (
                    f"<|im_start|>system\n{sys_p}<|im_end|>\n"
                    f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n"
                    f"<|im_start|>assistant\n{target}<|im_end|>"
                )
                wavs.append(wav)
                texts.append(full_text)
            inp = proc(text=texts, audio=wavs, sampling_rate=16000, return_tensors="pt", padding=True)
            inp = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inp.items()}
            if "input_features" in inp:
                inp["input_features"] = inp["input_features"].to(amp_dtype)
            lbs = build_response_labels_from_im_start(inp["input_ids"], im_start_id, pad_id)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model.thinker(**inp)
                loss = F.cross_entropy(
                    out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                    lbs[:, 1:].reshape(-1),
                    ignore_index=-100,
                ) / args.grad_accum
            scaler.scale(loss).backward()
            step_loss += float(loss.item())
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        opt.zero_grad()

        if step <= 5 or step % 50 == 0 or step == args.steps:
            el = time.perf_counter() - t0
            print(
                f"[Step {step:4d}/{args.steps}] loss={step_loss:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={el/60:.1f}m",
                flush=True,
            )
            write_progress(step, args.steps, step_loss)

    final_pub_nll = eval_nll(val_pub, is_adv=False)
    final_m2a_nll = eval_nll(val_m2a, is_adv=True)
    meta = {
        "step": args.steps,
        "base_public_val_nll": round(base_pub_nll, 5),
        "base_m2a_val_nll": round(base_m2a_nll, 5),
        "final_public_val_nll": round(final_pub_nll, 5),
        "final_m2a_val_nll": round(final_m2a_nll, 5),
        "public_delta": round(final_pub_nll - base_pub_nll, 5),
        "m2a_delta": round(final_m2a_nll - base_m2a_nll, 5),
    }
    st_path, n_keys = export_m2a_lora(model, args.out_dir, enc_rank=args.enc_rank, dec_rank=args.dec_rank, meta=meta)
    print(f"\n[COMPLETE] Exported {n_keys} FP16 tensors -> {st_path} | offline pre-check: {meta}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
