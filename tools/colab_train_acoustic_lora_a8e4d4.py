#!/usr/bin/env python3
"""
Stage 2B Task #2 (Colab A100): Frozen `Qwen3-ASR-1.7B a8e4d4-g64` + Top-8 Audio-Encoder-Only
Rank-24 Bilingual/Acronym Acoustic LoRA (`~3.1 MB` FP16, 64 tensors).

Strictly obeys `ml-training` Gates 0-5:
  - Frozen `Qwen/Qwen3-ASR-1.7B` at exact production `a8e4d4-g64` affine quant parity
    (`audio_bits=8`, `embed_bits=4`, `decoder_bits=4`, `group_size=64`).
  - Only `audio_tower.layers.{16..23}.self_attn.{q_proj,k_proj,v_proj,out_proj}` receive trainable
    Rank-24 LoRA adapters (ZERO decoder weights touched -> zero LM catastrophic forgetting).
  - Canonical Multi-Task Mix:
      * 50% real multi-speaker public speech (`CAiRE/ASCEND`, `FLEURS ZH/EN`, `carlot/aishell1`)
      * 35% Task #1 adversarial bilingual/acronym/homophone WAVs (`/content/adv_wavs_15k`)
      * 15% silence + 1/f pink noise with adversarial distractor bias prompts (`language None<asr_text>`)
  - Exact special-token boundary loss masking (`<|im_start|>assistant\n` -> `<|im_end|>`).
  - Exports clean unwrapped FP16 `acoustic_enc_a8e4d4_r24.{safetensors,json}` matching Chime's
    `crates/voice/src/model.rs` `adapters/*.safetensors` auto-discovery contract bit-for-bit.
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
    "iCloud", "AppStore", "macOS", "iOS", "Linux", "Ubuntu", "Safari", "Chrome",
    "EBITDA", "IPO", "SaaS", "ARR", "KPI", "OKR", "ROI", "SLA", "SLO", "P99",
    "P0", "P1", "P2", "Q1", "Q2", "Q3", "Q4", "M4", "M5", "A100", "H100", "T4",
    "微服务", "幂等性", "分布式", "冷启动", "吞吐量", "一致性", "序列化", "反序列化",
    "量化", "蒸馏", "微调", "推理", "端到端", "上下文", "向量库", "召回率",
    "屏显", "轮询", "长句", "骨架", "容灾", "降级", "熔断", "限流", "灰度",
)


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

ENCODER_LORA_LAYERS: Tuple[int, ...] = (16, 17, 18, 19, 20, 21, 22, 23)
ENCODER_LORA_PROJS: Tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "out_proj")


class AudioEncoderLoraLinear(nn.Module):
    """Frozen quantized audio-encoder Linear + trainable FP32 Rank-24 LoRA (`scale = alpha / rank`)."""

    def __init__(self, base: nn.Linear, rank: int = 24, alpha: float = 24.0) -> None:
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


def attach_audio_encoder_lora(model: nn.Module, layers: Tuple[int, ...] = ENCODER_LORA_LAYERS, rank: int = 24, alpha: float = 24.0) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    attached = 0
    for idx in layers:
        for proj in ENCODER_LORA_PROJS:
            # Support both `thinker.audio_tower.layers.{i}` and bare `audio_tower.layers.{i}`
            for prefix in ("thinker.audio_tower", "audio_tower"):
                parent_path = f"{prefix}.layers.{idx}.self_attn"
                try:
                    parent = model.get_submodule(parent_path)
                except AttributeError:
                    continue
                if hasattr(parent, proj) and isinstance(getattr(parent, proj), nn.Linear):
                    setattr(parent, proj, AudioEncoderLoraLinear(getattr(parent, proj), rank=rank, alpha=alpha))
                    attached += 1
                    break
    return attached


def export_audio_encoder_lora(
    model: nn.Module,
    out_dir: pathlib.Path,
    rank: int,
    alpha: float,
    meta: Dict[str, Any],
) -> Tuple[pathlib.Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, AudioEncoderLoraLinear):
            clean = name[len("thinker.") :] if name.startswith("thinker.") else name
            assert clean.startswith("audio_tower.layers."), f"Unexpected LoRA key: {clean}"
            tensors[f"{clean}.lora_A.weight"] = mod.lora_A.detach().to(dtype=torch.float16, device="cpu").contiguous()
            tensors[f"{clean}.lora_B.weight"] = mod.lora_B.detach().to(dtype=torch.float16, device="cpu").contiguous()
    assert tensors, "Exported zero audio-encoder LoRA tensors!"
    st_path = out_dir / "acoustic_enc_a8e4d4_r24.safetensors"
    save_file(tensors, str(st_path))
    cfg = {
        "name": "acoustic_enc_a8e4d4_r24",
        "rank": rank,
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "num_modules": len(tensors) // 2,
        "base_model": "Qwen/Qwen3-ASR-1.7B",
        "quant_parity": "a8e4d4-g64",
        **meta,
    }
    (out_dir / "acoustic_enc_a8e4d4_r24.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path, len(tensors)


def build_response_labels_from_im_start(input_ids: torch.Tensor, im_start_id: int, pad_id: int) -> torch.Tensor:
    """Derives exact response mask from the LAST `<|im_start|>` token (+2 skips `<|im_start|>assistant\\n`)."""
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

    class TinyAsr(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.thinker = nn.Module()
            self.thinker.audio_tower = nn.Module()
            self.thinker.audio_tower.layers = nn.ModuleList([TinyEncLayer(d) for _ in range(24)])
            self.thinker.model = nn.Module()
            self.thinker.model.embed_tokens = nn.Embedding(128, d)
            self.thinker.lm_head = nn.Linear(d, 128, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = x
            for layer in self.thinker.audio_tower.layers:
                h = layer(h)
            return self.thinker.lm_head(h)

    m = TinyAsr()
    n_att = attach_audio_encoder_lora(m, layers=ENCODER_LORA_LAYERS, rank=24, alpha=24.0)
    assert n_att == 32, f"Expected 32 audio-encoder LoRA modules, got {n_att}"
    trainable = [p for p in m.parameters() if p.requires_grad]
    frozen = [p for p in m.parameters() if not p.requires_grad]
    assert len(trainable) == 64 and len(frozen) > 0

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

    # Mask test
    ids = torch.tensor([[10, 1, 2, 3, 10, 5, 6, 7, 8, 9, 0]])
    lbs = build_response_labels_from_im_start(ids, im_start_id=10, pad_id=0)
    assert (lbs[0, :7] == -100).all() and (lbs[0, 7:10] == torch.tensor([7, 8, 9])).all() and lbs[0, 10] == -100

    # Export -> reload contract
    with tempfile.TemporaryDirectory() as td:
        st_path, n_keys = export_audio_encoder_lora(m, pathlib.Path(td), rank=24, alpha=24.0, meta={"step": 1})
        assert n_keys == 64
        sd = load_file(str(st_path))
        assert len(sd) == 64
        for k, v in sd.items():
            assert k.startswith("audio_tower.layers.") and k.endswith((".lora_A.weight", ".lora_B.weight"))
            assert v.dtype == torch.float16 and torch.isfinite(v).all()
    print(f"[SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s (loss={loss.item():.3f})")


def write_progress(step: int, total: int, loss: float) -> None:
    p = os.environ.get("COLT_PROGRESS")
    if not p:
        return
    try:
        pathlib.Path(p).write_text(
            json.dumps({"phase": "acoustic_lora_r24", "step": step, "total": total, "loss": round(loss, 4)}),
            encoding="utf-8",
        )
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Top-8 Audio-Encoder Rank-24 LoRA on frozen Qwen3-ASR-1.7B a8e4d4")
    ap.add_argument("--adv-jsonl", type=pathlib.Path, default=pathlib.Path("/content/pass1_adversarial_15k_v12.jsonl"))
    ap.add_argument("--adv-wav-dir", type=pathlib.Path, default=pathlib.Path("/content/adv_wavs_15k"))
    ap.add_argument("--adv-tar", type=pathlib.Path, default=None, help="Optional tarball containing chime_v12_adv_audio/manifest.jsonl + *.flac")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/out_acoustic_lora_a8e4d4"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1.2e-4)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--max-public-per-ds", type=int, default=1800)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    missing_pkgs = [pkg for mod, pkg in (("qwen_asr", "qwen-asr"), ("soundfile", "soundfile"), ("av", "av"), ("datasets", "datasets")) if importlib.util.find_spec(mod) is None]
    if missing_pkgs:
        print(f"[Bootstrap] Installing {missing_pkgs}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing_pkgs])

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261205)
    rng_np = np.random.default_rng(20261205)

    import soundfile as sf
    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    if args.adv_tar is not None and args.adv_tar.exists():
        if args.adv_tar.is_dir():
            manifests = list(args.adv_tar.rglob("manifest.jsonl"))
            if manifests:
                args.adv_jsonl = manifests[0]
                args.adv_wav_dir = manifests[0].parent
            else:
                tars = list(args.adv_tar.rglob("*.tar")) + list(args.adv_tar.rglob("*.tar.gz"))
                assert tars, f"No manifest.jsonl or .tar found under {args.adv_tar}"
                args.adv_tar = tars[0]
        if args.adv_tar.is_file():
            extract_root = pathlib.Path("/tmp/adv_extracted")
            extract_root.mkdir(parents=True, exist_ok=True)
            print(f"[Extract] Unpacking {args.adv_tar} -> {extract_root}", flush=True)
            with tarfile.open(args.adv_tar, "r:*") as tf:
                tf.extractall(extract_root)
            manifests = list(extract_root.rglob("manifest.jsonl"))
            assert manifests, f"No manifest.jsonl found after extracting {args.adv_tar}"
            args.adv_jsonl = manifests[0]
            args.adv_wav_dir = manifests[0].parent

    # 1. Load Task #1 adversarial synthesized clips (35% mix)
    adv_pool: List[Dict[str, Any]] = []
    if args.adv_jsonl.is_file():
        with args.adv_jsonl.open("r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                rel = r.get("wav_file") or r.get("audio_file") or ""
                wp = args.adv_wav_dir / rel
                ref_txt = r.get("reference") or r.get("clean_target") or ""
                cat = r.get("source") or r.get("category") or ""
                if wp.is_file() and r.get("spoken_script"):
                    adv_pool.append({
                        "wav_path": wp,
                        "lang": "Chinese" if r.get("lang") != "English" else "English",
                        "target_text": ref_txt if (ref_txt and cat in ("bilingual_acronym_itn", "zh_homophone_context", "short_bilingual_guard")) else r["spoken_script"],
                        "ctx_terms": r.get("ctx_terms") or [],
                    })
    print(f"[Gate 0] Loaded adversarial WAV pool: {len(adv_pool)}", flush=True)

    # 2. Load real multi-speaker public speech (50% mix — zero catastrophic forgetting!)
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
    assert len(adv_pool) >= 500, f"Gate 0 FAIL: adv_pool={len(adv_pool)} < 500"

    # Hold out 40 clean public + 40 adversarial clips for unblinded NLL check
    rng.shuffle(public_pool)
    rng.shuffle(adv_pool)
    val_pub = public_pool[:40]
    train_pub = public_pool[40:]
    val_adv = adv_pool[:40]
    train_adv = adv_pool[40:]

    # 3. Load frozen Qwen3-ASR-1.7B with exact a8e4d4-g64 quant parity + attach Rank-24 Encoder LoRA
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
    n_att = attach_audio_encoder_lora(model, layers=ENCODER_LORA_LAYERS, rank=args.rank, alpha=args.alpha)
    assert n_att == 32, f"Expected 32 LoRA modules, got {n_att}"
    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"[Model] Frozen a8e4d4-g64 + {n_att} trainable Audio-Encoder Rank-{args.rank} LoRA modules", flush=True)

    def sample_training_item() -> Tuple[np.ndarray, str, str]:
        u = rng.random()
        if u < 0.15:
            # 15% silence / pink noise + adversarial distractor prompt -> `language None<asr_text>`
            wav = synth_silence_or_pink(rng_np, secs=float(rng.uniform(1.0, 3.0)))
            dist = rng.sample(UNIVERSAL_DISTRACTORS, rng.randint(4, 8))
            return wav, f"terms: {', '.join(dist)}", "language None<asr_text>"
        if u < 0.50:
            # 35% adversarial bilingual/acronym/homophone WAV
            it = rng.choice(train_adv)
            wav, _ = sf.read(str(it["wav_path"]), dtype="float32")
            sys_p = f"terms: {', '.join(it['ctx_terms'])}" if (it["ctx_terms"] and rng.random() < 0.50) else ""
            # Enforce bilingual `Chinese` tag for ZH/mixed utterances (matches v0.31.0 runtime!)
            return wav.astype(np.float32), sys_p, f"language {it['lang']}<asr_text>{it['target_text']}"
        # 50% real multi-speaker public speech
        it = rng.choice(train_pub)
        return it["wav"], "", f"language {it['lang']}<asr_text>{it['target_text']}"

    def eval_nll(items: List[Dict[str, Any]], is_adv: bool) -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for it in items:
                wav = sf.read(str(it["wav_path"]), dtype="float32")[0].astype(np.float32) if is_adv else it["wav"]
                sys_p = f"terms: {', '.join(it['ctx_terms'])}" if (is_adv and it["ctx_terms"]) else ""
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
    base_adv_nll = eval_nll(val_adv, is_adv=True)
    print(f"[Baseline NLL] public={base_pub_nll:.4f} | adv={base_adv_nll:.4f}", flush=True)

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
            print(f"[Step {step:4d}/{args.steps}] loss={step_loss:.4f} lr={sched.get_last_lr()[0]:.2e} elapsed={el/60:.1f}m", flush=True)
            write_progress(step, args.steps, step_loss)

    final_pub_nll = eval_nll(val_pub, is_adv=False)
    final_adv_nll = eval_nll(val_adv, is_adv=True)
    meta = {
        "step": args.steps,
        "base_public_val_nll": round(base_pub_nll, 5),
        "base_adv_val_nll": round(base_adv_nll, 5),
        "final_public_val_nll": round(final_pub_nll, 5),
        "final_adv_val_nll": round(final_adv_nll, 5),
        "public_delta": round(final_pub_nll - base_pub_nll, 5),
        "adv_delta": round(final_adv_nll - base_adv_nll, 5),
    }
    st_path, n_keys = export_audio_encoder_lora(model, args.out_dir, rank=args.rank, alpha=args.alpha, meta=meta)
    print(f"\n[COMPLETE] Exported {n_keys} FP16 tensors -> {st_path} | offline pre-check: {meta}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
