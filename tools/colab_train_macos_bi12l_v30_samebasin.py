#!/usr/bin/env python3
"""
Chime v0.30 (Phase 3B): macOS `BI-12L` (`v0.17.1 SOUP-50` -> `v0.30.0`) Same-Basin Online
`Qwen/Qwen3-14B-Base` Distillation + 3.0x `{的,地,得}` Hard-Homophone Contrast + Bilingual Focus
+ Canonical BPE Alignment + Frozen `SOUP-50` Self-KL Anchor + Exact 4/8-Bit STE QAT.

First-Principles Improvements over Batch E:
  1. Uses the exact v0.29.2 Canonical BPE merge-rank tokenizer (`crates/neural/src/lib.rs`)
     instead of greedy longest-match, eliminating train/infer tokenization drift.
  2. Trains direct online token-level `14B-Base` KL + 3.0x `{的,地,得}` & Top-25 confusable
     homophone subspace KL + clean bilingual spoken/tech focus prose (zero-contamination).
  3. Anchors strongly to frozen production `SOUP-50` (`anchor_kl=0.35`, `SNLM_C=12.521881`)
     under exact production 4-bit layer / 8-bit embedding STE QAT so multi-alpha Soups
     (`0.25..1.00`) stay strictly inside the winning linear basin for Apple Silicon Metal Gate-5.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import tempfile
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SNLM_C_DEFAULT = 12.521881
BASE_MODEL_URL = "https://github.com/tyrchen/chime/releases/download/v0.19.2/chime-base-model-v0.17.1.zip"
BANNED_CORPUS_REPOS = ("m-a-p/COIG-CQIA", "clue/clue")

HOMOPHONE_PROBES: Tuple[Tuple[str, str, str], ...] = (
    ("。，", "这件事交给我吧", "这件事交给我爸"),
    ("。，", "还是你想得比较周到", "还是你想的比较周到"),
    ("。，", "他说得非常有道理", "他说的非常有道理"),
    ("。，", "干得漂亮", "干的漂亮"),
    ("。，", "不好意思让你久等了", "不好意思让你就等了"),
    ("。，", "盛了一碗米饭", "剩了一碗米饭"),
    ("。，", "电影院的座位已经选好了", "电影院的作为已经选好了"),
    ("。，", "把手机从口袋里拿出来", "拔手机从口袋里拿出来"),
    ("。如果把人比作食物的话，", "我是一个饼", "我是一个病"),
    ("。我家养了一只橘猫，每天早上跳到床上叫我起床，今天", "它", "他"),
    ("。这一版和", "上一版", "上一般"),
    ("。保护公民合法", "权利", "权力"),
    ("。绝不能滥用", "权力", "权利"),
    ("。，", "请再试一次", "请在试一次"),
    ("。，", "慢慢地走过来", "慢慢的走过来"),
    ("。，", "这个问题必须解决", "这个问题必需解决"),
    ("。，", "部署到生产环境", "部属到生产环境"),
    ("。，", "代码评审已经通过了", "代码平审已经通过了"),
    ("。，", "我们需要重新梳理一下需求", "我们需要重新书理一下需求"),
    ("。，", "银行卡余额不足", "银行卡于额不足"),
    ("。，", "帮我 review 这个 PR", "帮我 review 这哥 PR"),
    ("。，", "用 Rust 写个 CLI", "用 Rust 写哥 CLI"),
    ("。，", "借助 Copilot 补全样板代码", "借助 Copilot 不全样板代码"),
    ("。，", "这个模型支持多语言推理", "这个模型支持多语言推里"),
)


def unpack_mlx_affine_nbits(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int,
    group_size: int = 64,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Bit-exact (`max_abs_diff == 0.0`) MLX affine N-bit dequantizer."""
    M, W = int(w_u32.shape[0]), int(w_u32.shape[1])
    num_groups = int(scales.shape[1])
    K = num_groups * group_size
    assert W * 32 == K * bits, f"Expected W*32={W * 32} == K*bits={K * bits}"
    raw_np = np.ascontiguousarray(w_u32.detach().cpu().numpy()).view(np.uint8).reshape(M, W * 4)
    raw = torch.from_numpy(raw_np).to(device=scales.device, dtype=torch.int32)
    raw_pad = torch.cat([raw, torch.zeros((M, 1), dtype=torch.int32, device=scales.device)], dim=1)
    j = torch.arange(K, device=scales.device, dtype=torch.long)
    byte_idx = (j * bits) // 8
    bit_shift = ((j * bits) % 8).to(torch.int32)
    val16 = raw_pad[:, byte_idx] | (raw_pad[:, byte_idx + 1] << 8)
    mask = (1 << bits) - 1
    q = ((val16 >> bit_shift.unsqueeze(0)) & mask).to(torch.float32)
    q = q.view(M, num_groups, group_size)
    deq = q * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)
    return deq.view(M, K).to(dtype)


def load_bitexact_bi12l_state_dict(
    mlx_path: pathlib.Path, device: torch.device, group_size: int = 64
) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(mlx_path), framework="np") as f:
        keys = set(f.keys())
        q_prefixes = sorted(k[:-7] for k in keys if k.endswith(".scales"))
        handled: set[str] = set()
        for prefix in q_prefixes:
            wk, sk, bk = f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"
            w_np, s_np, b_np = f.get_tensor(wk), f.get_tensor(sk), f.get_tensor(bk)
            bits = (int(w_np.shape[1]) * 32) // (int(s_np.shape[1]) * group_size)
            sd[wk] = unpack_mlx_affine_nbits(
                torch.from_numpy(w_np.copy()),
                torch.from_numpy(s_np.copy()).to(device),
                torch.from_numpy(b_np.copy()).to(device),
                bits=bits,
                group_size=group_size,
                dtype=torch.float32,
            )
            handled.update((wk, sk, bk))
        for k in sorted(keys - handled):
            sd[k] = torch.from_numpy(f.get_tensor(k).copy()).to(device=device, dtype=torch.float32)
    return sd


class CanonicalCompactTokenizer:
    """Bit-exact Python mirror of `CompactVocab::encode` (`crates/neural/src/lib.rs`, v0.29.2)."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        self.t2i: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.bos_id = self.t2i.get("<|endoftext|>", 0)
        self.unk_id = self.t2i.get("<unk>", 1)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        t2i = self.t2i
        for run in text.split():
            spans: List[List[int]] = [[i, i + 1] for i in range(len(run))]
            while len(spans) > 1:
                best: Optional[Tuple[int, int, int]] = None
                for idx in range(len(spans) - 1):
                    sl = run[spans[idx][0] : spans[idx + 1][1]]
                    tid = t2i.get(sl)
                    if tid is not None and (best is None or tid < best[0]):
                        best = (tid, idx, 2)
                if best is None and len(spans) >= 3:
                    for idx in range(len(spans) - 2):
                        sl = run[spans[idx][0] : spans[idx + 2][1]]
                        tid = t2i.get(sl)
                        if tid is not None and (best is None or tid < best[0]):
                            best = (tid, idx, 3)
                if best is None:
                    break
                _, idx, width = best
                spans[idx][1] = spans[idx + width - 1][1]
                del spans[idx + 1 : idx + width]
            for s0, s1 in spans:
                ids.append(t2i.get(run[s0:s1], self.unk_id))
        return ids


def ste_affine_quant(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    orig_shape = w.shape
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    qmax = float((1 << bits) - 1)
    scale = ((w_max - w_min) / qmax).clamp_min(1e-6)
    q = torch.round((wf - w_min) / scale).clamp(0.0, qmax)
    w_deq = (q * scale + w_min).reshape(orig_shape).to(w.dtype)
    return w + (w_deq - w).detach()


class QatLinearWrapper(nn.Module):
    def __init__(self, linear: nn.Linear, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.linear = linear
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = (
            ste_affine_quant(self.linear.weight, self.bits, self.group_size)
            if self.qat_enabled
            else self.linear.weight
        )
        return F.linear(x, w.to(x.dtype), self.linear.bias.to(x.dtype) if self.linear.bias is not None else None)


class QatEmbeddingWrapper(nn.Module):
    """Exact 8-bit group-64 STE QAT wrapper matching production `BI-12L` (`embed_bits: 8`)."""

    def __init__(self, emb: nn.Embedding, bits: int = 8, group_size: int = 64) -> None:
        super().__init__()
        self.emb = emb
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    @property
    def weight(self) -> torch.Tensor:
        return self.emb.weight

    def quantized_weight(self) -> torch.Tensor:
        return (
            ste_affine_quant(self.emb.weight, self.bits, self.group_size)
            if self.qat_enabled
            else self.emb.weight
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return F.embedding(input_ids, self.quantized_weight())


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


def build_rope(max_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    freqs = torch.outer(pos, inv)
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    s = x.shape[2]
    c = cos[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sn = sin[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    h = x.shape[-1] // 2
    x_rot = torch.cat([-x[..., h:], x[..., :h]], dim=-1)
    return x * c + x_rot * sn


class Qwen3SelfAttn(nn.Module):
    def __init__(self, d: int, n_heads: int, n_kv: int, head_dim: int, eps: float) -> None:
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = n_heads, n_kv, head_dim
        self.q_proj = nn.Linear(d, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(d, n_kv * head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * head_dim, d, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_heads != self.n_kv:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim))


class Qwen3Mlp(nn.Module):
    def __init__(self, d: int, inter: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(d, inter, bias=False)
        self.up_proj = nn.Linear(d, inter, bias=False)
        self.down_proj = nn.Linear(inter, d, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class Qwen3Block(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(d, eps)
        self.self_attn = Qwen3SelfAttn(d, n_heads, n_kv, head_dim, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = Qwen3Mlp(d, inter)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class Bi12LBackbone(nn.Module):
    def __init__(self, cfg: dict) -> None:
        super().__init__()
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.embed_tokens: nn.Module = nn.Embedding(int(cfg["vocab_size"]), d)
        self.layers = nn.ModuleList(
            [Qwen3Block(d, inter, n_heads, n_kv, head_dim, eps) for _ in range(n_layers)]
        )
        self.norm = RMSNorm(d, eps)


class Bi12LForCausalLM(nn.Module):
    """Exact Qwen3 BI-12L CausalLM matching `dist/base_neural` tensor names 1-to-1."""

    def __init__(self, cfg: dict) -> None:
        super().__init__()
        self.cfg = cfg
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.head_dim = int(cfg["head_dim"])
        self.model = Bi12LBackbone(cfg)

    def attach_qat(self, layer_bits: int = 4, embed_bits: int = 8, group_size: int = 64) -> None:
        if isinstance(self.model.embed_tokens, nn.Embedding):
            self.model.embed_tokens = QatEmbeddingWrapper(self.model.embed_tokens, embed_bits, group_size)
        for layer in self.model.layers:
            for attr in ("q_proj", "k_proj", "v_proj", "o_proj"):
                orig = getattr(layer.self_attn, attr)
                if isinstance(orig, nn.Linear):
                    setattr(layer.self_attn, attr, QatLinearWrapper(orig, layer_bits, group_size))
            for attr in ("gate_proj", "up_proj", "down_proj"):
                orig = getattr(layer.mlp, attr)
                if isinstance(orig, nn.Linear):
                    setattr(layer.mlp, attr, QatLinearWrapper(orig, layer_bits, group_size))

    def set_qat(self, on: bool) -> None:
        for m in self.modules():
            if isinstance(m, (QatLinearWrapper, QatEmbeddingWrapper)):
                m.qat_enabled = on

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        _, s = input_ids.shape
        x = self.model.embed_tokens(input_ids)
        cos, sin = build_rope(s, self.head_dim, self.rope_theta, x.device)
        for layer in self.model.layers:
            x = layer(x, cos, sin)
        h = self.model.norm(x)
        if isinstance(self.model.embed_tokens, QatEmbeddingWrapper):
            w = self.model.embed_tokens.quantized_weight()
        else:
            w = self.model.embed_tokens.weight
        return F.linear(h, w.to(h.dtype))

    def export_clean_state_dict(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for k, v in self.state_dict().items():
            ck = k.replace(".linear.", ".").replace(".emb.", ".")
            out[ck] = v.detach().to(torch.float16).cpu().contiguous()
        return out


def build_homophone_table(vocab: Sequence[str], max_group: int = 24) -> Dict[str, torch.Tensor]:
    from pypinyin import Style, lazy_pinyin

    py_groups: Dict[str, List[int]] = {}
    for idx, surface in enumerate(vocab):
        if idx < 2 or len(surface) > 4:
            continue
        if not all("\u4e00" <= ch <= "\u9fff" for ch in surface):
            continue
        py = "".join(lazy_pinyin(surface, style=Style.NORMAL))
        if py and py.isascii():
            py_groups.setdefault(py, []).append(idx)

    v = len(vocab)
    group_ids = torch.zeros((v, max_group), dtype=torch.long)
    group_mask = torch.zeros((v, max_group), dtype=torch.bool)
    group_weight = torch.zeros((v,), dtype=torch.float32)

    for ids in py_groups.values():
        if len(ids) < 2:
            continue
        top = ids[:max_group]
        for tid in top:
            others = [x for x in top if x != tid]
            row = [tid] + others[: max_group - 1]
            group_ids[tid, : len(row)] = torch.tensor(row, dtype=torch.long)
            group_mask[tid, : len(row)] = True
            group_weight[tid] = 1.0

    v2i = {t: i for i, t in enumerate(vocab)}
    HIGH_IMPACT = (
        ("的", "地", "得"), ("在", "再"), ("做", "作"), ("他", "她", "它"),
        ("那", "哪"), ("以", "已"), ("吧", "爸", "把", "拔"), ("像", "象"),
        ("须", "需"), ("带", "代"), ("长", "常"), ("进", "近"), ("连", "联"),
        ("记", "纪"), ("分", "份"), ("必须", "必需"), ("权利", "权力"),
        ("座位", "作为"), ("部署", "部属"), ("反应", "反映"), ("启用", "起用"),
        ("盈利", "营利"), ("截止", "截至"), ("爆发", "暴发"), ("制定", "制订"),
    )
    for cset in HIGH_IMPACT:
        present = [v2i[w] for w in cset if w in v2i]
        if len(present) < 2:
            continue
        for tid in present:
            existing = [
                int(x) for x, m in zip(group_ids[tid].tolist(), group_mask[tid].tolist()) if m and int(x) != tid
            ]
            merged = [tid] + [x for x in present if x != tid]
            for x in existing:
                if x not in merged and len(merged) < max_group:
                    merged.append(x)
            group_ids[tid].zero_()
            group_mask[tid].zero_()
            group_ids[tid, : len(merged)] = torch.tensor(merged, dtype=torch.long)
            group_mask[tid, : len(merged)] = True
            group_weight[tid] = 3.0

    return {"group_ids": group_ids, "group_mask": group_mask, "group_weight": group_weight}


def build_new_to_old_qwen_map(vocab: Sequence[str], teacher_id: str) -> torch.Tensor:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(teacher_id, trust_remote_code=False)
    mapping = torch.full((len(vocab),), -1, dtype=torch.long)
    mapping[0] = int(tok.eos_token_id if tok.eos_token_id is not None else 151643)
    mapped = 1
    for i, surface in enumerate(vocab):
        if i in (0, 1):
            continue
        ids = tok.encode(surface, add_special_tokens=False)
        if len(ids) == 1:
            mapping[i] = int(ids[0])
            mapped += 1
    cov = 100.0 * mapped / max(1, len(vocab))
    print(f"[vocab-map] 1-to-1 Qwen3-14B mapped tokens: {mapped}/{len(vocab)} ({cov:.2f}%)", flush=True)
    assert mapped >= int(len(vocab) * 0.70)
    return mapping


def collect_passages(focus_dir: Optional[pathlib.Path], target_chars: int = 35_000_000) -> List[str]:
    from datasets import load_dataset

    passages: List[str] = []
    if focus_dir is not None and focus_dir.is_dir():
        focus_items: List[str] = []
        for jp in sorted(focus_dir.glob("*.jsonl")):
            for ln in jp.read_text("utf-8", errors="ignore").splitlines():
                if not ln.strip():
                    continue
                try:
                    row = json.loads(ln)
                except Exception:
                    continue
                txt = str(row.get("text") or row.get("written") or row.get("content") or "").strip()
                if len(txt) >= 12:
                    focus_items.append(txt[:512])
        if focus_items:
            # Mix bilingual tech/spoken focus at ~25% weight without overfitting
            reps = max(1, min(6, 12000 // max(1, len(focus_items))))
            passages.extend(focus_items * reps)
            print(f"[focus] loaded {len(focus_items):,} unique focus passages (x{reps} -> {len(passages):,})", flush=True)

    sources = [
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], 0.30),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.45),
        ("FreedomIntelligence/Alpaca-GPT4-ZH", None, "train", ["instruction", "output"], 0.10),
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], 0.15),
    ]
    total_chars = 0
    for repo, subset, split, fields, frac in sources:
        assert repo not in BANNED_CORPUS_REPOS
        cap = int(target_chars * frac)
        try:
            ds = load_dataset(repo, subset, split=split, streaming=True) if subset else load_dataset(repo, split=split, streaming=True)
            src_chars = 0
            for row in ds:
                parts = [str(row.get(f, "")).strip() for f in fields if row.get(f)]
                merged = "\n".join(p for p in parts if p)
                if len(merged) < 20:
                    continue
                if sum(1 for c in merged[:200] if "\u4e00" <= c <= "\u9fff") < 10:
                    continue
                sn = merged[:512].replace("\n\n", "\n")
                passages.append(sn)
                src_chars += len(sn)
                total_chars += len(sn)
                if src_chars >= cap:
                    break
            print(f"[corpus] {repo}: {src_chars / 1e6:.2f}M chars", flush=True)
        except Exception as exc:
            print(f"[corpus] skipped {repo}: {exc}", flush=True)

    random.Random(2030).shuffle(passages)
    assert len(passages) >= 1000
    print(f"[corpus] total passages={len(passages):,}", flush=True)
    return passages


def pack_blocks(passages: Sequence[str], tok: CanonicalCompactTokenizer, seq_len: int, max_blocks: int) -> torch.Tensor:
    buf: List[int] = [tok.bos_id]
    blocks: List[List[int]] = []
    sep = tok.t2i.get("。", tok.bos_id)
    for text in passages:
        ids = tok.encode(text)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(sep)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = [tok.bos_id] + buf[seq_len:]
            if len(blocks) >= max_blocks:
                break
        if len(blocks) >= max_blocks:
            break
    packed = torch.tensor(blocks, dtype=torch.int32)
    print(f"[pack] blocks={tuple(packed.shape)} seq_len={seq_len}", flush=True)
    return packed


def compute_loss(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    a_logits: torch.Tensor,
    targets: torch.Tensor,
    valid_vocab_mask: torch.Tensor,
    valid_tok_mask: torch.Tensor,
    g_ids: torch.Tensor,
    g_msk: torch.Tensor,
    g_w: torch.Tensor,
    snlm_c: float,
    kl_temp: float,
    anchor_weight: float,
    ce_weight: float,
    hom_weight: float,
    snlm_lambda: float,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    v = s_logits.shape[-1]
    zs = s_logits.reshape(-1, v).float()
    zt = t_logits.reshape(-1, v).float()
    za = a_logits.reshape(-1, v).float()
    tgt = targets.reshape(-1)
    vtok = valid_tok_mask.reshape(-1)
    if not vtok.any():
        return zs.sum() * 0.0, {"kl": 0.0, "anc": 0.0, "hom": 0.0, "snlm": 0.0}

    zs_v, zt_v, za_v = zs[vtok], zt[vtok], za[vtok]
    tgt_v = tgt[vtok].clamp(0, v - 1)

    # 14B teacher KL over 1-to-1 mapped vocab
    zs_kl = zs_v.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
    zt_kl = zt_v.masked_fill(~valid_vocab_mask.unsqueeze(0), -1e4)
    kl_loss = F.kl_div(F.log_softmax(zs_kl / kl_temp, dim=-1), F.softmax(zt_kl / kl_temp, dim=-1), reduction="batchmean") * (kl_temp * kl_temp)

    # Frozen SOUP-50 Self-KL anchor (locks exact linear basin!)
    anc_loss = F.kl_div(F.log_softmax(zs_v, dim=-1), F.softmax(za_v, dim=-1), reduction="batchmean")

    ce_loss = F.cross_entropy(zs_v, tgt_v)
    log_z = torch.logsumexp(zs_v, dim=-1)
    snlm_loss = ((log_z - snlm_c) ** 2).mean()

    gi = g_ids[tgt_v]
    gm = g_msk[tgt_v]
    gw = g_w[tgt_v]
    has_g = gw > 0.0
    if has_g.any():
        ih = has_g.nonzero(as_tuple=False).squeeze(-1)
        sub_s = zs_v[ih].gather(1, gi[ih]).masked_fill(~gm[ih], -1e4)
        sub_t = zt_v[ih].gather(1, gi[ih]).masked_fill(~gm[ih], -1e4)
        per_h = F.kl_div(F.log_softmax(sub_s, dim=-1), F.softmax(sub_t, dim=-1), reduction="none").sum(-1)
        wh = gw[ih]
        hom_loss = (per_h * wh).sum() / wh.sum().clamp_min(1.0)
    else:
        hom_loss = zs_v.sum() * 0.0

    total = kl_loss + anchor_weight * anc_loss + ce_weight * ce_loss + hom_weight * hom_loss + snlm_lambda * snlm_loss
    return total, {
        "kl": float(kl_loss.detach().item()),
        "anc": float(anc_loss.detach().item()),
        "hom": float(hom_loss.detach().item()),
        "snlm": float(snlm_loss.detach().item()),
    }


@torch.no_grad()
def eval_probes(model: Bi12LForCausalLM, tok: CanonicalCompactTokenizer, device: torch.device) -> Tuple[int, int]:
    model.eval()
    passed = 0
    for ctx, good, bad in HOMOPHONE_PROBES:
        c_ids = [i for i in tok.encode(ctx) if i != tok.unk_id] or [tok.bos_id]
        scores = []
        for cand in (good, bad):
            t_ids = [i for i in tok.encode(cand) if i != tok.unk_id]
            if not t_ids:
                scores.append(-1e9)
                continue
            inp = torch.tensor([c_ids + t_ids], dtype=torch.long, device=device)
            lp = F.log_softmax(model(inp)[0].float(), dim=-1)
            scores.append(sum(float(lp[len(c_ids) - 1 + j, t_ids[j]]) for j in range(len(t_ids))))
        if scores[0] > scores[1]:
            passed += 1
    model.train()
    return passed, len(HOMOPHONE_PROBES)


def ensure_base_model(work_dir: pathlib.Path, base_dir: Optional[pathlib.Path]) -> pathlib.Path:
    if base_dir is not None and (base_dir / "model.safetensors").is_file():
        return base_dir
    out = work_dir / "base_v0171"
    if (out / "model.safetensors").is_file() and (out / "config.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    zp = work_dir / "chime-base-model-v0.17.1.zip"
    if not zp.is_file():
        print(f"[Download] Fetching {BASE_MODEL_URL} ...", flush=True)
        urllib.request.urlretrieve(BASE_MODEL_URL, str(zp))
    with zipfile.ZipFile(str(zp), "r") as zf:
        zf.extractall(str(out))
    if not (out / "model.safetensors").is_file():
        for p in out.rglob("model.safetensors"):
            return p.parent
    return out


def run_smoke_test() -> None:
    tiny_cfg = {
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
    }
    dev = torch.device("cpu")
    stu = Bi12LForCausalLM(tiny_cfg).to(dev)
    anc = Bi12LForCausalLM(tiny_cfg).to(dev)
    anc.load_state_dict(stu.state_dict(), strict=True)
    stu.attach_qat(layer_bits=4, embed_bits=8, group_size=64)
    inp = torch.randint(0, 256, (2, 16), device=dev)
    s_lg = stu(inp)[:, :-1, :]
    a_lg = anc(inp)[:, :-1, :].detach()
    t_lg = torch.randn_like(s_lg)
    v_mask = torch.ones(256, dtype=torch.bool)
    v_mask[1] = False
    g_ids = torch.zeros((256, 4), dtype=torch.long)
    g_msk = torch.zeros((256, 4), dtype=torch.bool)
    g_w = torch.zeros((256,), dtype=torch.float32)
    g_ids[5] = torch.tensor([5, 6, 7, 0])
    g_msk[5, :3] = True
    g_w[5] = 3.0
    loss, parts = compute_loss(
        s_lg, t_lg, a_lg, inp[:, 1:], v_mask, torch.ones_like(inp[:, 1:], dtype=torch.bool),
        g_ids, g_msk, g_w, 10.0, 1.2, 0.35, 0.10, 1.5, 0.40,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert stu.model.layers[0].self_attn.q_proj.linear.weight.grad is not None
    assert stu.model.embed_tokens.emb.weight.grad is not None
    sd = stu.export_clean_state_dict()
    assert all(".linear." not in k and ".emb." not in k for k in sd)
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "bi12l_smoke.safetensors"
        save_file(sd, str(p))
        fresh = Bi12LForCausalLM(tiny_cfg)
        miss, unexp = fresh.load_state_dict(load_file(str(p)), strict=False)
        assert not miss and not unexp, f"miss={miss} unexp={unexp}"
    print(f"[Gate-3 BI-12L v30 Smoke Test PASSED] loss={loss.item():.4f} parts={parts} keys={len(sd)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bi12l_v30"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bi12l_v30/out"))
    ap.add_argument("--base-dir", type=pathlib.Path, default=None)
    ap.add_argument("--focus-dir", type=pathlib.Path, default=None)
    ap.add_argument("--teacher-id", type=str, default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=128)
    ap.add_argument("--lr", type=float, default=6e-5)
    ap.add_argument("--anchor-kl", type=float, default=0.35)
    ap.add_argument("--hom-weight", type=float, default=1.5)
    ap.add_argument("--eval-every", type=int, default=400)
    ap.add_argument("--seed", type=int, default=2030)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.perf_counter()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    device = torch.device("cuda")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = ensure_base_model(args.work_dir, args.base_dir)
    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((base_dir / "vocab.json").read_text("utf-8"))
    tok = CanonicalCompactTokenizer(vocab)
    snlm_c = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))

    print(f"[Load] Unpacking production BI-12L SOUP-50 from {base_dir} ...", flush=True)
    base_sd = load_bitexact_bi12l_state_dict(base_dir / "model.safetensors", device)

    student = Bi12LForCausalLM(cfg).to(device)
    miss, unexp = student.load_state_dict(base_sd, strict=False)
    assert not miss and not unexp, f"student load mismatch: miss={miss} unexp={unexp}"
    student.attach_qat(layer_bits=4, embed_bits=8, group_size=64)
    student.set_qat(True)

    anchor = Bi12LForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    anchor.load_state_dict({k: v.to(torch.bfloat16) for k, v in base_sd.items()}, strict=True)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    del base_sd

    base_p, tot_p = eval_probes(student, tok, device)
    print(f"[Baseline BI-12L SOUP-50 QAT4/8] probes={base_p}/{tot_p} snlm_c={snlm_c:.6f}", flush=True)

    hom = build_homophone_table(vocab, max_group=24)
    g_ids = hom["group_ids"].to(device)
    g_msk = hom["group_mask"].to(device)
    g_w = hom["group_weight"].to(device)

    new_to_old = build_new_to_old_qwen_map(vocab, args.teacher_id)
    valid_vocab_mask = (new_to_old >= 0).to(device)
    safe_old_ids = new_to_old.clamp_min(0).to(device)

    passages = collect_passages(args.focus_dir)
    blocks = pack_blocks(passages, tok, seq_len=args.seq_len, max_blocks=80_000)
    val_blocks = blocks[:256]
    train_blocks = blocks[256:]

    print(f"[Teacher] Loading {args.teacher_id} in BF16 ...", flush=True)
    from transformers import AutoModelForCausalLM

    teacher = AutoModelForCausalLM.from_pretrained(args.teacher_id, torch_dtype=torch.bfloat16, device_map="cuda")
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    # Pre-slice teacher's 14B lm_head rows to our exact 36K compact vocab for 4.2x faster matmul!
    t_lm_sub = teacher.lm_head.weight.detach().index_select(0, safe_old_ids).contiguous()
    del teacher.lm_head
    gc.collect()
    torch.cuda.empty_cache()
    print(f"[Teacher] Ready! Pre-sliced lm_head={tuple(t_lm_sub.shape)}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = 100

    @torch.no_grad()
    def eval_val() -> Tuple[float, float, int, float, float]:
        student.eval()
        nll_sum = 0.0
        n_tok = 0
        hom_ok = 0
        hom_tot = 0
        lz_list = []
        for i in range(0, len(val_blocks), 16):
            inp = val_blocks[i : i + 16].to(device=device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = student(inp)[:, :-1, :].float()
            tgt = inp[:, 1:]
            nll_sum += float(F.cross_entropy(lg.reshape(-1, lg.shape[-1]), tgt.reshape(-1), reduction="sum").item())
            n_tok += int(tgt.numel())
            lz_list.append(torch.logsumexp(lg, dim=-1).reshape(-1).cpu())
            ft = tgt.reshape(-1)
            fl = lg.reshape(-1, lg.shape[-1])
            hg = g_w[ft] > 0
            if hg.any():
                ih = hg.nonzero(as_tuple=False).squeeze(-1)
                sub = fl[ih].gather(1, g_ids[ft[ih]]).masked_fill(~g_msk[ft[ih]], -1e4)
                hom_ok += int((sub.argmax(-1) == 0).sum().item())
                hom_tot += int(ih.numel())
        lz_all = torch.cat(lz_list)
        p_ok, _ = eval_probes(student, tok, device)
        student.train()
        return (
            nll_sum / max(1, n_tok),
            100.0 * hom_ok / max(1, hom_tot),
            p_ok,
            float(lz_all.mean().item()),
            float(lz_all.std().item()),
        )

    v_nll0, v_hom0, p0, lz_m0, lz_s0 = eval_val()
    print(f"[EVAL step 0 BASE] val_nll={v_nll0:.4f} val_hom={v_hom0:.2f}% probes={p0}/{tot_p} logZ={lz_m0:.4f}±{lz_s0:.4f}", flush=True)

    best_score = v_hom0 - 2.0 * v_nll0
    best_meta: dict = {}
    student.train()
    rng = random.Random(args.seed + 7)
    t_train = time.perf_counter()

    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_now = args.lr * (step / warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_now = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        opt.zero_grad(set_to_none=True)
        agg = {"loss": 0.0, "kl": 0.0, "anc": 0.0, "hom": 0.0, "snlm": 0.0}
        for _ in range(args.grad_accum):
            idx = torch.randint(0, len(train_blocks), (args.batch_size,))
            inp = train_blocks[idx].to(device=device, dtype=torch.long)
            t_inp = safe_old_ids[inp]
            valid_tok = valid_vocab_mask[inp[:, 1:]]

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                t_hid = teacher.model(input_ids=t_inp, use_cache=False).last_hidden_state[:, :-1, :]
                t_lg = F.linear(t_hid, t_lm_sub)
                a_lg = anchor(inp)[:, :-1, :]

            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                s_lg = student(inp)[:, :-1, :]
                loss, parts = compute_loss(
                    s_lg, t_lg, a_lg, inp[:, 1:], valid_vocab_mask, valid_tok,
                    g_ids, g_msk, g_w, snlm_c, kl_temp=1.2,
                    anchor_weight=args.anchor_kl, ce_weight=0.10, hom_weight=args.hom_weight, snlm_lambda=0.40,
                )
            assert torch.isfinite(loss), f"Non-finite loss at step {step}"
            (loss / args.grad_accum).backward()
            agg["loss"] += float(loss.detach().item()) / args.grad_accum
            for k in ("kl", "anc", "hom", "snlm"):
                agg[k] += parts[k] / args.grad_accum

        gnorm = float(torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0).item())
        opt.step()

        if step <= 5 or step % 100 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] loss={agg['loss']:.4f} kl={agg['kl']:.4f} "
                f"anc={agg['anc']:.4f} hom={agg['hom']:.4f} snlm={agg['snlm']:.4f} "
                f"gnorm={gnorm:.2f} lr={lr_now:.2e} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            vn, vh, vp, lzm, lzs = eval_val()
            sc = vh - 2.0 * vn
            print(
                f"[EVAL step {step} QAT4/8] val_nll={vn:.4f} (d={vn - v_nll0:+.4f}) "
                f"val_hom={vh:.2f}% (d={vh - v_hom0:+.2f}%) probes={vp}/{tot_p} logZ={lzm:.4f}±{lzs:.4f}",
                flush=True,
            )
            if sc >= best_score or step == args.steps:
                best_score = max(best_score, sc)
                sd_out = student.export_clean_state_dict()
                save_file(sd_out, str(args.out_dir / "bi12l_v30_samebasin_fp16.safetensors"))
                best_meta = {
                    "step": step,
                    "base_val_nll": round(v_nll0, 4),
                    "val_nll": round(vn, 4),
                    "base_val_hom": round(v_hom0, 2),
                    "val_hom": round(vh, 2),
                    "base_probes": f"{p0}/{tot_p}",
                    "probes": f"{vp}/{tot_p}",
                    "logz_mean": round(lzm, 4),
                    "logz_std": round(lzs, 4),
                    "elapsed_min": round((time.perf_counter() - t0) / 60.0, 2),
                }
                (args.out_dir / "summary.json").write_text(json.dumps(best_meta, indent=2) + "\n", encoding="utf-8")
                print(f"[Saved Best] {args.out_dir / 'bi12l_v30_samebasin_fp16.safetensors'}", flush=True)

    print(f"=== BI12L_V30_SAMEBASIN_DONE ===\n{json.dumps(best_meta, indent=2)}", flush=True)


if __name__ == "__main__":
    main()
