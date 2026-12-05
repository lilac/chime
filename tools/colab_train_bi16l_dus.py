#!/usr/bin/env python3
"""
Chime G1-A (Colab A100-80GB): `BI-16L` Zero-Init Depth Up-Scaling (Net2DeeperNet / Solar DUS)
from Shipped `BI-12L SOUP-50` (`92.18%` Holdout-1010) + Online `Qwen/Qwen3-14B-Base` Distillation
+ Canonical BPE + 3.5x `{的,地,得}` Homophone Subspace KL + Frozen `SOUP-50` Self-KL Anchor
+ Production 4-Bit Layer / 8-Bit Embedding STE QAT + SNLM `logZ=12.521881` Lock.

First-Principles Theorem:
  - Previous attempts to fine-tune `BI-12L` hit the 12-layer 4-bit capacity ceiling (`92.18%`).
  - Training `BI-16L` from scratch would waste tens of thousands of steps just re-learning `SOUP-50`.
  - Solution: unpack shipped `BI-12L SOUP-50` (`0..11`) bit-exactly and insert 4 new residual
    layers at positions `[3, 7, 11, 14]` initialized from the preceding `SOUP-50` layer with
    `o_proj.weight = 0` and `down_proj.weight = 0`.
  - At Step 0, `BI-16L(x) === BI-12L SOUP-50(x)` bit-for-bit (`max_abs_diff = 0.0`, `92.18%`
    starting accuracy!). Every optimization step strictly adds capacity above `SOUP-50`.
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


BASE_MODEL_URL = "https://github.com/tyrchen/chime/releases/download/v0.30.0/chime-base-model-v0.30.0.zip"
BANNED_CORPUS_REPOS = ("m-a-p/COIG-CQIA", "clue/clue")
SNLM_C_DEFAULT = 12.521881

# 12 -> 16 layer mapping: (src_bi12_layer_idx, is_new_zero_init_layer)
DUS_12_TO_16_MAP: Tuple[Tuple[int, bool], ...] = (
    (0, False),
    (1, False),
    (2, False),
    (2, True),   # new layer 3
    (3, False),
    (4, False),
    (5, False),
    (5, True),   # new layer 7
    (6, False),
    (7, False),
    (8, False),
    (8, True),   # new layer 11
    (9, False),
    (10, False),
    (10, True),  # new layer 14
    (11, False),
)

DE_PARTICLES = ("的", "地", "得")
HIGH_IMPACT_CONFUSABLES = (
    ("的", "地", "得"),
    ("在", "再"),
    ("做", "作", "座", "坐"),
    ("他", "她", "它"),
    ("那", "哪"),
    ("像", "象", "向", "项"),
    ("以", "已"),
    ("因", "应"),
    ("须", "需"),
    ("即", "既"),
    ("账", "帐"),
    ("度", "渡"),
    ("带", "戴", "代"),
    ("密", "秘"),
    ("练", "炼"),
    ("融", "溶", "熔"),
    ("报", "抱", "暴"),
    ("常", "长"),
    ("进", "近", "尽"),
    ("期", "齐", "其"),
    ("制", "治", "置", "致"),
    ("事", "是", "式", "试", "市"),
    ("实", "时", "识", "十"),
    ("意", "义", "易", "艺", "亿"),
    ("建", "见", "件", "健", "键"),
    ("指", "只", "止", "纸", "质"),
    ("权", "全", "泉"),
    ("效", "校", "笑"),
    ("评", "平", "屏"),
)

HOMOPHONE_PROBES: Tuple[Tuple[str, str, str], ...] = (
    ("他跑", "得很快", "的很快"),
    ("认真", "地思考问题", "的思考问题"),
    ("这是我", "的新电脑", "得新电脑"),
    ("请", "再说一遍", "在说一遍"),
    ("我们", "在开会", "再开会"),
    ("这个方案", "需要重新评估", "须要重新评估"),
    ("帮我", "做一下测试", "作一下测试"),
    ("这个问题", "已经解决了", "以经解决了"),
    ("代码", "评审已经通过", "平审已经通过"),
    ("模型", "推理延迟很低", "推里延迟很低"),
    ("帮我 review", "一下这个 PR", "一夏这个 PR"),
    ("在 Xcode 里", "编译真机包", "变译真机包"),
)


def unpack_mlx_affine_nbits(w_u32: np.ndarray, scales: np.ndarray, biases: np.ndarray, group_size: int = 64) -> np.ndarray:
    m, w_cols = int(w_u32.shape[0]), int(w_u32.shape[1])
    num_groups = int(scales.shape[1])
    k = num_groups * group_size
    bits = (w_cols * 32) // k
    assert w_cols * 32 == k * bits, f"Shape mismatch: W={w_cols}, K={k}, bits={bits}"
    raw = np.ascontiguousarray(w_u32).view(np.uint8).reshape(m, w_cols * 4).astype(np.int32)
    raw_pad = np.concatenate([raw, np.zeros((m, 1), dtype=np.int32)], axis=1)
    j = np.arange(k, dtype=np.int64)
    byte_idx = (j * bits) // 8
    bit_shift = ((j * bits) % 8).astype(np.int32)
    val16 = raw_pad[:, byte_idx] | (raw_pad[:, byte_idx + 1] << 8)
    mask = (1 << bits) - 1
    q = ((val16 >> bit_shift[None, :]) & mask).astype(np.float32).reshape(m, num_groups, group_size)
    deq = q * scales.astype(np.float32)[:, :, None] + biases.astype(np.float32)[:, :, None]
    return deq.reshape(m, k).astype(np.float32)


def load_dequantized_mlx_safetensors(st_path: pathlib.Path, group_size: int = 64) -> Dict[str, torch.Tensor]:
    sd: Dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="np") as f:
        keys = set(f.keys())
        handled: set[str] = set()
        for k in sorted(keys):
            if not k.endswith(".scales"):
                continue
            prefix = k[: -len(".scales")]
            wk, sk, bk = f"{prefix}.weight", f"{prefix}.scales", f"{prefix}.biases"
            deq = unpack_mlx_affine_nbits(f.get_tensor(wk), f.get_tensor(sk), f.get_tensor(bk), group_size=group_size)
            sd[wk] = torch.from_numpy(deq)
            handled.update((wk, sk, bk))
        for k in sorted(keys - handled):
            sd[k] = torch.from_numpy(f.get_tensor(k).astype(np.float32).copy())
    return sd


class CanonicalCompactTokenizer:
    """Bit-exact Python mirror of Rust `CompactVocab::encode` (`crates/neural/src/lib.rs`, v0.29.2)."""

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


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, std=0.02)
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_affine_quant(self.weight, self.bits, self.group_size) if self.qat_enabled else self.weight
        return F.linear(x, w.to(x.dtype))


class Qwen3CompactLayer(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float) -> None:
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim = n_heads, n_kv, head_dim
        self.input_layernorm = RMSNorm(d, eps)
        self.self_attn = nn.Module()
        self.self_attn.q_proj = QatLinear(d, n_heads * head_dim, bits=4)
        self.self_attn.k_proj = QatLinear(d, n_kv * head_dim, bits=4)
        self.self_attn.v_proj = QatLinear(d, n_kv * head_dim, bits=4)
        self.self_attn.o_proj = QatLinear(n_heads * head_dim, d, bits=4)
        self.self_attn.q_norm = RMSNorm(head_dim, eps)
        self.self_attn.k_norm = RMSNorm(head_dim, eps)
        self.post_attention_layernorm = RMSNorm(d, eps)
        self.mlp = nn.Module()
        self.mlp.gate_proj = QatLinear(d, inter, bits=4)
        self.mlp.up_proj = QatLinear(d, inter, bits=4)
        self.mlp.down_proj = QatLinear(inter, d, bits=4)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = self.input_layernorm(x)
        q = self.self_attn.q_norm(self.self_attn.q_proj(h).view(b, s, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.self_attn.k_norm(self.self_attn.k_proj(h).view(b, s, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.self_attn.v_proj(h).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        c = cos[:s].unsqueeze(0).unsqueeze(0).to(q.dtype)
        sn = sin[:s].unsqueeze(0).unsqueeze(0).to(q.dtype)
        hd = self.head_dim // 2
        q = q * c + torch.cat([-q[..., hd:], q[..., :hd]], dim=-1) * sn
        k = k * c + torch.cat([-k[..., hd:], k[..., :hd]], dim=-1) * sn
        if self.n_heads != self.n_kv:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim)
        x = x + self.self_attn.o_proj(attn)

        xm = self.post_attention_layernorm(x)
        x = x + self.mlp.down_proj(F.silu(self.mlp.gate_proj(xm)) * self.mlp.up_proj(xm))
        return x


class Qwen3CompactSNLM(nn.Module):
    """Exact match to `crates/neural/src/mlx_backend.rs` (`model.embed_tokens`, `model.layers.{i}`, `model.norm`)."""

    def __init__(self, cfg: dict, num_layers: int, qat_enabled: bool = True) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        self.cfg["num_hidden_layers"] = num_layers
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_h = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        hd = int(cfg["head_dim"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        theta = float(cfg.get("rope_theta", 1_000_000.0))
        v = int(cfg["vocab_size"])

        self.model = nn.Module()
        self.model.embed_tokens = nn.Embedding(v, d)
        self.model.layers = nn.ModuleList([Qwen3CompactLayer(d, inter, n_h, n_kv, hd, eps) for _ in range(num_layers)])
        self.model.norm = RMSNorm(d, eps)
        self.embed_qat_enabled = qat_enabled
        self.set_qat(qat_enabled)

        inv = 1.0 / (theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        pos = torch.arange(256, dtype=torch.float32)
        emb = torch.cat([torch.outer(pos, inv), torch.outer(pos, inv)], dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def set_qat(self, enabled: bool) -> None:
        self.embed_qat_enabled = enabled
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat_enabled = enabled

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        ew = ste_affine_quant(self.model.embed_tokens.weight, bits=8, group_size=64) if self.embed_qat_enabled else self.model.embed_tokens.weight
        x = F.embedding(input_ids, ew)
        for lyr in self.model.layers:
            x = lyr(x, self.rope_cos, self.rope_sin)
        h = self.model.norm(x)
        return F.linear(h, ew.to(h.dtype))

    def load_bi12_exact(self, sd12: Dict[str, torch.Tensor]) -> None:
        missing, unexpected = self.load_state_dict(sd12, strict=False)
        assert not missing, f"Missing keys loading BI-12L: {missing}"

    def init_bi16_from_bi12_zero_dus(self, sd12: Dict[str, torch.Tensor]) -> List[int]:
        """Exact Zero-Init Depth Up-Scaling (`BI-12L` -> `BI-16L`): Step 0 === BI-12L bit-for-bit!"""
        new_sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": sd12["model.embed_tokens.weight"].clone(),
            "model.norm.weight": sd12["model.norm.weight"].clone(),
        }
        new_layer_indices: List[int] = []
        for dst_i, (src_i, is_new) in enumerate(DUS_12_TO_16_MAP):
            if is_new:
                new_layer_indices.append(dst_i)
            src_p = f"model.layers.{src_i}."
            dst_p = f"model.layers.{dst_i}."
            for k, t in sd12.items():
                if not k.startswith(src_p):
                    continue
                suffix = k[len(src_p) :]
                cloned = t.clone()
                if is_new and suffix in ("self_attn.o_proj.weight", "mlp.down_proj.weight"):
                    cloned.zero_()
                new_sd[dst_p + suffix] = cloned
        missing, unexpected = self.load_state_dict(new_sd, strict=True)
        assert not missing and not unexpected
        return new_layer_indices

    def export_fp16(self, out_dir: pathlib.Path, vocab: Sequence[str], token_pinyin_path: Optional[pathlib.Path], snlm_log_z: float, meta: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in self.state_dict().items()}
        for k, t in sd.items():
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite exported tensor: {k}")
        save_file(sd, str(out_dir / "model.safetensors"))
        cfg = dict(self.cfg)
        cfg["snlm_log_z"] = round(float(snlm_log_z), 6)
        cfg["bi16l_dus_meta"] = meta
        cfg.pop("quantization", None)
        (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        (out_dir / "vocab.json").write_text(json.dumps(list(vocab), ensure_ascii=False), encoding="utf-8")
        if token_pinyin_path and token_pinyin_path.is_file():
            (out_dir / "token_pinyin.json").write_bytes(token_pinyin_path.read_bytes())


def build_confusable_table(vocab: Sequence[str], max_k: int = 8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = len(vocab)
    t2i = {t: i for i, t in enumerate(vocab)}
    group_ids = torch.zeros((v, max_k), dtype=torch.long)
    group_mask = torch.zeros((v, max_k), dtype=torch.bool)
    group_weight = torch.zeros(v, dtype=torch.float32)

    for grp in HIGH_IMPACT_CONFUSABLES:
        ids = [t2i[c] for c in grp if c in t2i]
        if len(ids) < 2:
            continue
        w = 3.5 if grp == DE_PARTICLES else 2.2
        for tid in ids:
            for j, cand in enumerate(ids[:max_k]):
                group_ids[tid, j] = cand
                group_mask[tid, j] = True
            group_weight[tid] = w

    try:
        from pypinyin import Style, lazy_pinyin  # type: ignore[import-not-found]

        py_buckets: Dict[str, List[int]] = {}
        for idx, tok in enumerate(vocab):
            if 1 <= len(tok) <= 2 and all("\u4e00" <= c <= "\u9fff" for c in tok):
                key = "".join(lazy_pinyin(tok, style=Style.NORMAL))
                if key:
                    py_buckets.setdefault(key, []).append(idx)
        for members in py_buckets.values():
            if len(members) < 2:
                continue
            top_m = members[:max_k]
            for tid in top_m:
                if group_weight[tid] > 0:
                    continue
                for j, cand in enumerate(top_m):
                    group_ids[tid, j] = cand
                    group_mask[tid, j] = True
                group_weight[tid] = 1.0
    except Exception:
        pass
    print(f"[homophone] active confusable tokens={(group_weight > 0).sum().item()}/{v}", flush=True)
    return group_ids, group_mask, group_weight


def build_vocab_alignment(student_vocab: Sequence[str], teacher_tok) -> Tuple[torch.Tensor, torch.Tensor]:
    n = len(student_vocab)
    s2t = torch.full((n,), -1, dtype=torch.long)
    eos_t = int(teacher_tok.eos_token_id or 151643)
    s2t[0] = eos_t
    matched = 1
    for i in range(2, n):
        ids = teacher_tok.encode(student_vocab[i], add_special_tokens=False)
        if len(ids) == 1:
            s2t[i] = int(ids[0])
            matched += 1
    print(f"[align] {matched}/{n} ({100.0*matched/n:.1f}%) 1-to-1 aligned to Qwen3-14B-Base", flush=True)
    return s2t, s2t >= 0


def collect_zero_contamination_passages(target_chars: int = 60_000_000) -> List[str]:
    from datasets import load_dataset

    sources = [
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], 0.34),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.38),
        ("FreedomIntelligence/Alpaca-GPT4-ZH", None, "train", ["instruction", "output"], 0.12),
        ("wikimedia/wikipedia", "20231101.zh", "train", ["text"], 0.16),
    ]
    for repo, _, _, _, _ in sources:
        assert repo not in BANNED_CORPUS_REPOS

    passages: List[str] = []
    total_chars = 0
    for repo, subset, split, fields, frac in sources:
        if total_chars >= target_chars:
            break
        cap = int(target_chars * frac)
        try:
            print(f"[corpus] streaming {repo} (cap={cap/1e6:.1f}M chars)...", flush=True)
            ds = load_dataset(repo, subset, split=split, streaming=True) if subset else load_dataset(repo, split=split, streaming=True)
            src_chars = 0
            taken = 0
            for row in ds:
                parts = [str(row.get(f, "")).strip() for f in fields if row.get(f)]
                merged = "\n".join(p for p in parts if p)
                if len(merged) < 20:
                    continue
                if sum(1 for c in merged[:200] if "\u4e00" <= c <= "\u9fff") < 8:
                    continue
                snip = merged[:480].replace("\n\n", "\n")
                passages.append(snip)
                total_chars += len(snip)
                src_chars += len(snip)
                taken += 1
                if src_chars >= cap or total_chars >= target_chars:
                    break
            print(f"  -> {taken:,} passages ({src_chars/1e6:.2f}M chars)", flush=True)
        except Exception as exc:
            print(f"  -> skipped {repo}: {exc}", flush=True)
    assert len(passages) >= 1_000
    random.Random(20261205).shuffle(passages)
    return passages


def pack_blocks(passages: Sequence[str], tok: CanonicalCompactTokenizer, seq_len: int = 64, max_blocks: int = 160_000) -> torch.Tensor:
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
    print(f"[pack] blocks={tuple(packed.shape)} (Canonical BPE)", flush=True)
    return packed


@torch.no_grad()
def eval_probes(model: Qwen3CompactSNLM, tok: CanonicalCompactTokenizer, device: torch.device) -> Tuple[int, int]:
    model.eval()
    passed = 0
    for ctx, good, bad in HOMOPHONE_PROBES:
        ctx_ids = [tok.bos_id] + tok.encode(ctx)
        scores = []
        for cand in (good, bad):
            c_ids = tok.encode(cand)
            full = torch.tensor([ctx_ids + c_ids], dtype=torch.long, device=device)
            lp = F.log_softmax(model(full).float()[0], dim=-1)
            s = sum(float(lp[len(ctx_ids) - 1 + j, c_ids[j]]) for j in range(len(c_ids)))
            scores.append(s)
        if scores[0] > scores[1]:
            passed += 1
    model.train()
    return passed, len(HOMOPHONE_PROBES)


def run_smoke_test() -> None:
    print("[smoke] running Gate-3 Zero-Init Depth Up-Scaling (12L -> 16L) exactness check...", flush=True)
    cfg = {
        "model_type": "qwen3",
        "vocab_size": 256,
        "hidden_size": 128,
        "intermediate_size": 256,
        "num_hidden_layers": 12,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 32,
        "rms_norm_eps": 1e-6,
        "rope_theta": 1_000_000.0,
        "tie_word_embeddings": True,
    }
    m12 = Qwen3CompactSNLM(cfg, num_layers=12, qat_enabled=True)
    sd12 = {k: v.detach().clone() for k, v in m12.state_dict().items()}
    m16 = Qwen3CompactSNLM(cfg, num_layers=16, qat_enabled=True)
    new_idxs = m16.init_bi16_from_bi12_zero_dus(sd12)
    assert new_idxs == [3, 7, 11, 14]

    ids = torch.randint(0, 256, (2, 20))
    with torch.no_grad():
        lg12 = m12(ids).float()
        lg16 = m16(ids).float()
    max_diff = float(torch.max(torch.abs(lg16 - lg12)).item())
    assert max_diff < 1e-5, f"Zero-Init DUS failed exact identity invariant: max_diff={max_diff}"
    print(f"[smoke] Step-0 Identity Theorem PASS! (max_abs_diff={max_diff:.8f}, new_layers={new_idxs})", flush=True)

    # Verify gradients flow cleanly into BOTH new zero-init layers (o_proj/down_proj) AND inherited layers!
    opt = torch.optim.AdamW(m16.parameters(), lr=1e-3)
    losses = []
    for _ in range(3):
        opt.zero_grad()
        lg = m16(ids).float()
        loss = F.cross_entropy(lg[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
        loss.backward()
        assert m16.model.layers[3].self_attn.o_proj.weight.grad is not None
        assert float(m16.model.layers[3].self_attn.o_proj.weight.grad.abs().sum().item()) > 0.0
        assert float(m16.model.layers[3].mlp.down_proj.weight.grad.abs().sum().item()) > 0.0
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    with tempfile.TemporaryDirectory() as td:
        m16.export_fp16(pathlib.Path(td) / "bi16", [f"t{i}" for i in range(256)], None, SNLM_C_DEFAULT, {"smoke": True})
        out_sd = load_file(str(pathlib.Path(td) / "bi16" / "model.safetensors"))
        assert "model.layers.15.mlp.down_proj.weight" in out_sd
        assert out_sd["model.embed_tokens.weight"].dtype == torch.float16
    print(f"[smoke] PASS! losses={[round(x, 4) for x in losses]} tensors={len(out_sd)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/work_bi16l_dus"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_bi16l_dus"))
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr-new", type=float, default=3.0e-4)
    ap.add_argument("--lr-base", type=float, default=3.5e-5)
    ap.add_argument("--anchor-kl", type=float, default=0.30)
    ap.add_argument("--hom-weight", type=float, default=1.80)
    ap.add_argument("--snlm-weight", type=float, default=0.15)
    ap.add_argument("--corpus-chars", type=int, default=55_000_000)
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-14B-Base")
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")
    print(f"[init] GPU={torch.cuda.get_device_name(0)} steps={args.steps} bs={args.batch_size}", flush=True)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download & bit-exact unpack shipped BI-12L SOUP-50 from GitHub Releases
    base_zip = args.work_dir / "base_model.zip"
    if not base_zip.is_file():
        print(f"[download] {BASE_MODEL_URL}", flush=True)
        urllib.request.urlretrieve(BASE_MODEL_URL, base_zip)
    base_dir = args.work_dir / "base_unpacked"
    with zipfile.ZipFile(base_zip) as zf:
        zf.extractall(base_dir)
    st_path = next(base_dir.rglob("model.safetensors"))
    model_root = st_path.parent
    cfg = json.loads((model_root / "config.json").read_text("utf-8"))
    vocab = json.loads((model_root / "vocab.json").read_text("utf-8"))
    tp_path = model_root / "token_pinyin.json"
    snlm_c_val = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))

    print(f"[unpack] dequantizing shipped BI-12L SOUP-50 from {st_path}...", flush=True)
    sd12 = load_dequantized_mlx_safetensors(st_path, group_size=64)

    # Frozen BI-12L SOUP-50 anchor in BF16 (only ~300 MB VRAM!)
    anchor12 = Qwen3CompactSNLM(cfg, num_layers=12, qat_enabled=True).to(device)
    anchor12.load_bi12_exact(sd12)
    anchor12.eval()
    for p in anchor12.parameters():
        p.requires_grad_(False)

    # Trainable BI-16L initialized via Exact Zero-Init Depth Up-Scaling
    student16 = Qwen3CompactSNLM(cfg, num_layers=16, qat_enabled=True).to(device)
    new_layer_idxs = student16.init_bi16_from_bi12_zero_dus(sd12)
    del sd12
    gc.collect()

    # Step-0 exactness gate on GPU
    probe_ids = torch.tensor([[0, 10, 20, 30, 40, 50]], dtype=torch.long, device=device)
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        diff0 = float(torch.max(torch.abs(student16(probe_ids).float() - anchor12(probe_ids).float())).item())
    assert diff0 < 1e-3, f"GPU Step-0 identity check failed: diff={diff0}"
    print(f"[DUS Gate] BI-16L Step-0 === BI-12L SOUP-50 PASS (max_diff={diff0:.6f}, new_layers={new_layer_idxs})", flush=True)

    # 2. Canonical BPE tokenization + confusable homophone table + zero-contamination corpus
    tok = CanonicalCompactTokenizer(vocab)
    g_ids, g_mask, g_weight = build_confusable_table(vocab, max_k=8)
    g_ids, g_mask, g_weight = g_ids.to(device), g_mask.to(device), g_weight.to(device)

    blocks_cache = args.work_dir / "blocks_bi16l_seq64.pt"
    if blocks_cache.is_file():
        packed = torch.load(blocks_cache, weights_only=True)
        print(f"[pack] reused {blocks_cache}: {tuple(packed.shape)}", flush=True)
    else:
        passages = collect_zero_contamination_passages(target_chars=args.corpus_chars)
        packed = pack_blocks(passages, tok, seq_len=64, max_blocks=160_000)
        torch.save(packed, blocks_cache)
        del passages
        gc.collect()
    val_blocks = packed[:256]
    train_blocks = packed[256:]

    # 3. Load frozen online teacher (auto-fits L4 24GB with Qwen3-8B-Base or A100/G4/H100 with Qwen3-14B-Base)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
    teacher_name = args.teacher_model
    if vram_gb < 36.0 and "14B" in teacher_name:
        teacher_name = "Qwen/Qwen3-8B-Base"
        print(f"[teacher] GPU VRAM={vram_gb:.1f}GB < 36GB; auto-selecting {teacher_name} (BF16) to fit cleanly", flush=True)

    t_tok = AutoTokenizer.from_pretrained(teacher_name)
    s2t, valid_v_mask = build_vocab_alignment(vocab, t_tok)
    s2t_gpu = s2t.to(device)
    s2t_safe_gather = s2t.clamp_min(0).to(device)
    valid_v_gpu = valid_v_mask.to(device)

    print(f"[teacher] loading {teacher_name} in bfloat16 (GPU VRAM={vram_gb:.1f}GB)...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        teacher_name,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 4. Differential LR: fast wake-up for 4 new DUS layers, gentle refinement for 12 SOUP-50 layers
    new_params: List[nn.Parameter] = []
    base_params: List[nn.Parameter] = []
    for name, p in student16.named_parameters():
        if any(name.startswith(f"model.layers.{li}.") for li in new_layer_idxs):
            new_params.append(p)
        else:
            base_params.append(p)
    print(
        f"[params] new_dus_params={sum(p.numel() for p in new_params)/1e6:.2f}M "
        f"base_soup_params={sum(p.numel() for p in base_params)/1e6:.2f}M",
        flush=True,
    )

    opt = torch.optim.AdamW(
        [
            {"params": new_params, "lr": args.lr_new, "weight_decay": 0.01},
            {"params": base_params, "lr": args.lr_base, "weight_decay": 0.01},
        ],
        betas=(0.9, 0.95),
        fused=True,
    )

    @torch.no_grad()
    def eval_model(m: Qwen3CompactSNLM) -> Tuple[float, float, int, int]:
        m.eval()
        tot_nll = 0.0
        tot_tok = 0
        tot_lz = 0.0
        for i in range(0, len(val_blocks), 32):
            b = val_blocks[i : i + 32].to(device, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                lg = m(b[:, :-1]).float()
            tgt = b[:, 1:]
            lz = torch.logsumexp(lg, dim=-1)
            nll = F.cross_entropy(lg.reshape(-1, len(vocab)), tgt.reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int(tgt.numel())
            tot_lz += float(((lz - snlm_c_val) ** 2).mean().item())
        p_ok, p_tot = eval_probes(m, tok, device)
        m.train()
        return tot_nll / max(1, tot_tok), math.sqrt(tot_lz / max(1, len(val_blocks) // 32)), p_ok, p_tot

    base_nll, base_lz, base_pok, base_ptot = eval_model(anchor12)
    print(f"[val-SOUP50-base] val_nll={base_nll:.4f} logz_rmse={base_lz:.4f} probes={base_pok}/{base_ptot}", flush=True)

    best_nll = base_nll
    warmup = max(80, args.steps // 15)
    rng = random.Random(args.seed + 11)
    t1 = time.perf_counter()
    acc_kd = acc_ak = acc_hom = acc_snlm = 0.0
    n_log = 0

    student16.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            mult = step / float(warmup)
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            mult = 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr_new * mult
        opt.param_groups[1]["lr"] = args.lr_base * mult
        opt.zero_grad(set_to_none=True)

        idx = [rng.randrange(len(train_blocks)) for _ in range(args.batch_size)]
        batch = train_blocks[idx].to(device, dtype=torch.long)
        s_in = batch[:, :-1]
        s_tgt = batch[:, 1:]
        t_in = s2t_gpu[s_in]
        t_valid = (t_in >= 0) & (s2t_gpu[s_tgt] >= 0)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            t_full = teacher(input_ids=t_in.clamp_min(0), use_cache=False).logits
            t_lg = t_full.index_select(-1, s2t_safe_gather).float()
            del t_full
            a_lg = anchor12(s_in).float()

        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            s_lg = student16(s_in).float()

        neg_inf = torch.tensor(-1e4, device=device, dtype=torch.float32)
        t_lg_m = torch.where(valid_v_gpu.view(1, 1, -1), t_lg, neg_inf)

        # 1. Exact full-vocab-normalized Online 14B/8B Top-64 KL (T=1.15)
        temp = 1.15
        t_lz_t = torch.logsumexp(t_lg_m / temp, dim=-1, keepdim=True)
        s_lz_t = torch.logsumexp(s_lg / temp, dim=-1, keepdim=True)
        top_t = torch.topk(t_lg_m, k=64, dim=-1).indices
        t_lp = t_lg_m.gather(-1, top_t) / temp - t_lz_t
        s_lp_t = s_lg.gather(-1, top_t) / temp - s_lz_t
        kd_pos = (t_lp.exp() * (t_lp - s_lp_t)).sum(dim=-1) * (temp * temp)
        kd_loss = (kd_pos * t_valid.float()).sum() / t_valid.float().sum().clamp_min(1.0)

        # 1b. Full-vocab hard-target CE anchor
        ce_loss = F.cross_entropy(s_lg.reshape(-1, len(vocab)), s_tgt.reshape(-1))

        # 2. Exact full-vocab-normalized Frozen SOUP-50 Self-KL Anchor (Top-64 support)
        a_lz = torch.logsumexp(a_lg, dim=-1, keepdim=True)
        lz = torch.logsumexp(s_lg, dim=-1)
        top_a = torch.topk(a_lg, k=64, dim=-1).indices
        a_lp = a_lg.gather(-1, top_a) - a_lz
        s_lp_a = s_lg.gather(-1, top_a) - lz.unsqueeze(-1)
        anchor_kl = (a_lp.exp() * (a_lp - s_lp_a)).sum(dim=-1).mean()

        # 3. 3.5x {的,地,得} & confusable homophone subspace KL from teacher
        flat_tgt = s_tgt.reshape(-1)
        hw = g_weight[flat_tgt]
        active = (hw > 0) & t_valid.reshape(-1)
        if active.any():
            a_tgt = flat_tgt[active]
            c_ids = g_ids[a_tgt]
            c_m = g_mask[a_tgt]
            a_s = s_lg.reshape(-1, len(vocab))[active].gather(-1, c_ids).masked_fill(~c_m, -1e4)
            a_t = t_lg_m.reshape(-1, len(vocab))[active].gather(-1, c_ids).masked_fill(~c_m, -1e4)
            h_kl = (F.softmax(a_t, dim=-1) * (F.log_softmax(a_t, dim=-1) - F.log_softmax(a_s, dim=-1))).sum(dim=-1)
            hom_loss = (h_kl * hw[active]).sum() / hw[active].sum().clamp_min(1.0)
        else:
            hom_loss = torch.tensor(0.0, device=device)

        # 4. SNLM logZ calibration lock
        snlm_loss = ((lz - snlm_c_val) ** 2).mean()

        loss = 0.75 * kd_loss + 0.25 * ce_loss + args.anchor_kl * anchor_kl + args.hom_weight * hom_loss + args.snlm_weight * snlm_loss
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student16.parameters(), 1.0)
        opt.step()

        acc_kd += float(kd_loss.item())
        acc_ak += float(anchor_kl.item())
        acc_hom += float(hom_loss.item())
        acc_snlm += float(snlm_loss.item())
        n_log += 1

        if step <= 5 or step % 100 == 0 or step == args.steps:
            print(
                f"[BI-16L {step:4d}/{args.steps}] kd={acc_kd/n_log:.3f} anchor_kl={acc_ak/n_log:.3f} "
                f"hom={acc_hom/n_log:.3f} snlm={acc_snlm/n_log:.3f} lr_new={args.lr_new*mult:.2e} "
                f"({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_kd = acc_ak = acc_hom = acc_snlm = 0.0
            n_log = 0

        if step % 600 == 0 or step == args.steps:
            v_nll, v_lz, p_ok, p_tot = eval_model(student16)
            print(
                f"[eval step {step}] val_nll={v_nll:.4f} (SOUP50={base_nll:.4f}, delta={v_nll - base_nll:+.4f}) "
                f"logz_rmse={v_lz:.4f} probes={p_ok}/{p_tot}",
                flush=True,
            )
            if v_nll < best_nll:
                best_nll = v_nll
                student16.export_fp16(
                    args.out_dir / "best",
                    vocab,
                    tp_path,
                    snlm_c_val,
                    {
                        "step": step,
                        "val_nll": round(v_nll, 4),
                        "soup50_val_nll": round(base_nll, 4),
                        "logz_rmse": round(v_lz, 4),
                        "probes": f"{p_ok}/{p_tot}",
                        "new_layers": new_layer_idxs,
                    },
                )

    student16.export_fp16(
        args.out_dir / "final",
        vocab,
        tp_path,
        snlm_c_val,
        {
            "step": args.steps,
            "best_val_nll": round(best_nll, 4),
            "soup50_val_nll": round(base_nll, 4),
            "new_layers": new_layer_idxs,
        },
    )
    print(
        f"COLAB_BI16L_DUS_DONE best_val_nll={best_nll:.4f} vs soup50={base_nll:.4f} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
