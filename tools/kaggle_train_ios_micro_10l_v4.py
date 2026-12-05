#!/usr/bin/env python3
"""
Chime G3 (Kaggle Free T4x2 Dual-GPU, 0 CU): `iOS 10L Micro-SNLM v4` (`d=384`, `10L`, `16,384` vocab,
~11.2 MB CoreML Int4-LUT) with Online `Qwen/Qwen3-4B-Base` Distillation + 3.5x `{的,地,得}` &
Homophone Hard-Subspace KL + Open-Prefix Mid-Sentence Weighting + Exact 4-Bit Group-64 QAT + SNLM.

Dual-T4x2 Placement (zero OOM, 100% Turing sm_75 FP16 safe):
  - `cuda:1`: Frozen `Qwen/Qwen3-4B-Base` in FP16 (~8.0 GB VRAM) computing exact aligned teacher logits.
  - `cuda:0`: Trainable `ChimeIOS10L` student (~23M params, <1.5 GB VRAM) with `GradScaler` + STE QAT4.
  - Strictly matches `ios/ChimeKeyboard/CoreMLMicroReranker.swift` (`GreedyCompactTokenizer`,
    `max_seq_len=48`) and `tools/export_ios_coreml_ane.py` export schema.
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
from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


BASE_MODEL_URL = "https://github.com/tyrchen/chime/releases/download/v0.30.0/chime-base-model-v0.30.0.zip"
BANNED_CORPUS_REPOS = ("m-a-p/COIG-CQIA", "clue/clue")

# High-impact homophone confusion groups explicitly boosted (3.5x on `{的,地,得}` + common pairs)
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
    ("提", "题", "体"),
    ("改", "该", "概"),
    ("需", "虚", "序"),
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
    ("请把", "配置文件改一下", "陪置文件改一下"),
    ("用 Rust 写", "一个命令行工具", "一哥命令行工具"),
)


@dataclass
class ChimeIOSMicroConfig:
    model_type: str = "chime_ios_4l"
    architectures: Tuple[str, ...] = ("ChimeIOS4LForCausalLM",)
    vocab_size: int = 16_384
    hidden_size: int = 384
    num_hidden_layers: int = 10
    num_attention_heads: int = 6
    num_key_value_heads: int = 2
    head_dim: int = 64
    intermediate_size: int = 1024
    max_position_embeddings: int = 64
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000.0
    tie_word_embeddings: bool = True
    pad_token_id: int = 0
    bos_token_id: int = 0
    eos_token_id: int = 0
    unk_token_id: int = 1
    snlm_log_z: float = 12.2642


def curate_16k_vocab(base_vocab_36k: Sequence[str], target_size: int = 16_384) -> List[str]:
    """Exact mirror of `tools/colab_train_ios_micro_14b.py::curate_16k_vocab`."""
    selected: List[str] = []
    seen: set[str] = set()

    def add(tok: str) -> None:
        if tok not in seen and len(selected) < target_size:
            seen.add(tok)
            selected.append(tok)

    add("<|endoftext|>")
    add("<unk>")
    add(" ")
    for t in base_vocab_36k[:128]:
        add(t)
    for code in range(33, 127):
        add(chr(code))
    cjk_singles = [t for t in base_vocab_36k[:24_000] if len(t) == 1 and "\u4e00" <= t <= "\u9fff"]
    for t in cjk_singles[:4_500]:
        add(t)
    en_clean = [
        t
        for t in base_vocab_36k
        if t.isascii() and any(c.isalpha() for c in t) and 2 <= len(t) <= 14 and all(c.isalnum() or c in " -_." for c in t)
    ]
    for t in en_clean[:2_000]:
        add(t)
    for t in base_vocab_36k[:24_000]:
        add(t)
    for t in base_vocab_36k:
        add(t)
    assert len(selected) == target_size, f"Expected {target_size}, got {len(selected)}"
    return selected


class GreedyCompactTokenizer:
    """Exact mirror of `ios/ChimeKeyboard/CoreMLMicroReranker.swift::MicroVocab`."""

    def __init__(self, vocab: Sequence[str]) -> None:
        self.vocab = list(vocab)
        self.t2i: Dict[str, int] = {t: i for i, t in enumerate(self.vocab)}
        self.bos_id = 0
        self.unk_id = 1
        self.max_len = min(14, max((len(t) for t in self.vocab[2:]), default=1))

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        i = 0
        n = len(text)
        t2i = self.t2i
        max_len = self.max_len
        while i < n:
            matched_id: Optional[int] = None
            matched_len = 0
            lim = min(max_len, n - i)
            for L in range(lim, 0, -1):
                tid = t2i.get(text[i : i + L])
                if tid is not None:
                    matched_id = tid
                    matched_len = L
                    break
            if matched_id is not None:
                ids.append(matched_id)
                i += matched_len
            else:
                ids.append(self.unk_id)
                i += 1
        return ids


def fake_quant_affine_g64(w: torch.Tensor, bits: int = 4, group_size: int = 64) -> torch.Tensor:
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


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bits: int = 4, group_size: int = 64) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)
        self.bits = bits
        self.group_size = group_size
        self.qat_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = fake_quant_affine_g64(self.weight, self.bits, self.group_size) if self.qat_enabled else self.weight
        return F.linear(x, w.to(x.dtype))


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)).to(x.dtype) * self.weight.to(x.dtype)


class MicroAttention(nn.Module):
    def __init__(self, cfg: ChimeIOSMicroConfig) -> None:
        super().__init__()
        self.n_heads = cfg.num_attention_heads
        self.n_kv = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_proj = QatLinear(cfg.hidden_size, self.n_heads * self.head_dim)
        self.k_proj = QatLinear(cfg.hidden_size, self.n_kv * self.head_dim)
        self.v_proj = QatLinear(cfg.hidden_size, self.n_kv * self.head_dim)
        self.o_proj = QatLinear(self.n_heads * self.head_dim, cfg.hidden_size)
        self.q_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, cfg.rms_norm_eps)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        q = self.q_norm(self.q_proj(x).view(b, s, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(b, s, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(x).view(b, s, self.n_kv, self.head_dim).transpose(1, 2)
        c = cos[:s].unsqueeze(0).unsqueeze(0).to(q.dtype)
        sn = sin[:s].unsqueeze(0).unsqueeze(0).to(q.dtype)
        h = self.head_dim // 2
        q = q * c + torch.cat([-q[..., h:], q[..., :h]], dim=-1) * sn
        k = k * c + torch.cat([-k[..., h:], k[..., :h]], dim=-1) * sn
        if self.n_heads != self.n_kv:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim))


class MicroMLP(nn.Module):
    def __init__(self, cfg: ChimeIOSMicroConfig) -> None:
        super().__init__()
        self.gate_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
        self.up_proj = QatLinear(cfg.hidden_size, cfg.intermediate_size)
        self.down_proj = QatLinear(cfg.intermediate_size, cfg.hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MicroLayer(nn.Module):
    def __init__(self, cfg: ChimeIOSMicroConfig) -> None:
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = MicroAttention(cfg)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MicroMLP(cfg)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.self_attn(self.input_layernorm(x), cos, sin)
        x = x + self.mlp(self.post_attention_layernorm(x))
        return x


class ChimeIOSMicroLM(nn.Module):
    """Exact state-dict match to `tools/export_ios_coreml_ane.py` (`embed_tokens`, `layers.{i}.*`, `norm`)."""

    def __init__(self, cfg: ChimeIOSMicroConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        nn.init.normal_(self.embed_tokens.weight, mean=0.0, std=0.02)
        self.layers = nn.ModuleList([MicroLayer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        inv = 1.0 / (cfg.rope_theta ** (torch.arange(0, cfg.head_dim, 2, dtype=torch.float32) / cfg.head_dim))
        pos = torch.arange(cfg.max_position_embeddings, dtype=torch.float32)
        emb = torch.cat([torch.outer(pos, inv), torch.outer(pos, inv)], dim=-1)
        self.register_buffer("rope_cos", emb.cos(), persistent=False)
        self.register_buffer("rope_sin", emb.sin(), persistent=False)

    def set_qat(self, enabled: bool) -> None:
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat_enabled = enabled

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.embed_tokens(input_ids)
        for lyr in self.layers:
            x = lyr(x, self.rope_cos, self.rope_sin)
        h = self.norm(x)
        return F.linear(h, self.embed_tokens.weight.to(h.dtype))

    def export_bundle(self, out_dir: pathlib.Path, vocab: Sequence[str], snlm_log_z: float, meta: dict) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd = {k: v.detach().to(torch.float16).cpu().contiguous() for k, v in self.state_dict().items()}
        for k, t in sd.items():
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite exported tensor: {k}")
        save_file(sd, str(out_dir / "model.safetensors"))
        cfg_d = asdict(self.cfg)
        cfg_d["architectures"] = list(self.cfg.architectures)
        cfg_d["snlm_log_z"] = round(float(snlm_log_z), 4)
        cfg_d["training_meta"] = meta
        (out_dir / "config.json").write_text(json.dumps(cfg_d, indent=2) + "\n", encoding="utf-8")
        (out_dir / "vocab.json").write_text(json.dumps(list(vocab), ensure_ascii=False), encoding="utf-8")


def build_confusable_table(vocab: Sequence[str], max_k: int = 8) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    v = len(vocab)
    t2i = {t: i for i, t in enumerate(vocab)}
    group_ids = torch.zeros((v, max_k), dtype=torch.long)
    group_mask = torch.zeros((v, max_k), dtype=torch.bool)
    group_weight = torch.zeros(v, dtype=torch.float32)

    # 1. High-impact explicit confusables (3.5x on {的,地,得}, 2.0x on key homophones)
    for grp in HIGH_IMPACT_CONFUSABLES:
        ids = [t2i[c] for c in grp if c in t2i]
        if len(ids) < 2:
            continue
        w = 3.5 if grp == DE_PARTICLES else 2.0
        for tid in ids:
            for j, cand in enumerate(ids[:max_k]):
                group_ids[tid, j] = cand
                group_mask[tid, j] = True
            group_weight[tid] = w

    # 2. Optional pypinyin expansion for broad homophone subspace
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
    """Maps each student token id -> single Qwen3 teacher token id (`-1` if multi-token)."""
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
    valid_mask = s2t >= 0
    print(f"[align] {matched}/{n} ({100.0*matched/n:.1f}%) 1-to-1 aligned to Qwen3 teacher vocab", flush=True)
    return s2t, valid_mask


def collect_zero_contamination_passages(target_chars: int = 36_000_000) -> List[str]:
    from datasets import load_dataset

    sources = [
        ("BelleGroup/train_0.5M_CN", None, "train", ["instruction", "output"], 0.34),
        ("opencsg/FineWeb-Edu-Chinese-V2.1", None, "train", ["text"], 0.36),
        ("FreedomIntelligence/Alpaca-GPT4-ZH", None, "train", ["instruction", "output"], 0.14),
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
                snip = merged[:400].replace("\n\n", "\n")
                passages.append(snip)
                total_chars += len(snip)
                src_chars += len(snip)
                taken += 1
                if src_chars >= cap or total_chars >= target_chars:
                    break
            print(f"  -> {taken:,} passages ({src_chars/1e6:.2f}M chars)", flush=True)
        except Exception as exc:
            print(f"  -> skipped {repo}: {exc}", flush=True)
    assert len(passages) >= 500
    random.Random(20261205).shuffle(passages)
    return passages


def pack_blocks(passages: Sequence[str], tok: GreedyCompactTokenizer, seq_len: int = 48, max_blocks: int = 120_000) -> torch.Tensor:
    buf: List[int] = [0]
    blocks: List[List[int]] = []
    sep = tok.t2i.get("。", 0)
    for text in passages:
        ids = tok.encode(text)
        if not ids:
            continue
        buf.extend(ids)
        buf.append(sep)
        while len(buf) >= seq_len:
            blocks.append(buf[:seq_len])
            buf = [0] + buf[seq_len:]
            if len(blocks) >= max_blocks:
                break
        if len(blocks) >= max_blocks:
            break
    packed = torch.tensor(blocks, dtype=torch.int32)
    print(f"[pack] blocks={tuple(packed.shape)}", flush=True)
    return packed


@torch.no_grad()
def eval_probes(student: ChimeIOSMicroLM, tok: GreedyCompactTokenizer, device: torch.device) -> Tuple[int, int]:
    student.eval()
    passed = 0
    for ctx, good, bad in HOMOPHONE_PROBES:
        ctx_ids = [0] + tok.encode(ctx)
        scores = []
        for cand in (good, bad):
            c_ids = tok.encode(cand)
            full = torch.tensor([ctx_ids + c_ids], dtype=torch.long, device=device)
            lp = F.log_softmax(student(full).float()[0], dim=-1)
            s = sum(float(lp[len(ctx_ids) - 1 + j, c_ids[j]]) for j in range(len(c_ids)))
            scores.append(s)
        if scores[0] > scores[1]:
            passed += 1
    student.train()
    return passed, len(HOMOPHONE_PROBES)


def run_smoke_test() -> None:
    print("[smoke] running Gate-3 synthetic CPU smoke test for iOS 10L Micro-SNLM v4...", flush=True)
    cfg = ChimeIOSMicroConfig(vocab_size=256, hidden_size=128, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2, head_dim=32, intermediate_size=256)
    m = ChimeIOSMicroLM(cfg)
    m.set_qat(True)
    ids = torch.randint(0, 256, (2, 24))
    lg = m(ids).float()
    loss = F.cross_entropy(lg[:, :-1].reshape(-1, 256), ids[:, 1:].reshape(-1))
    assert torch.isfinite(loss).item()
    loss.backward()
    with tempfile.TemporaryDirectory() as td:
        m.export_bundle(pathlib.Path(td) / "out", [f"t{i}" for i in range(256)], 12.26, {"smoke": True})
        sd = load_file(str(pathlib.Path(td) / "out" / "model.safetensors"))
        assert "embed_tokens.weight" in sd and "layers.0.self_attn.q_proj.weight" in sd and "norm.weight" in sd
        assert sd["embed_tokens.weight"].dtype == torch.float16
    print(f"[smoke] PASS! loss={loss.item():.4f} tensors={len(sd)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/work_ios10l"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/out"))
    ap.add_argument("--layers", type=int, default=10)
    ap.add_argument("--steps", type=int, default=2600)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--corpus-chars", type=int, default=32_000_000)
    ap.add_argument("--teacher-model", type=str, default="Qwen/Qwen3-4B-Base")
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

    n_gpus = torch.cuda.device_count()
    s_dev = torch.device("cuda:0")
    t_dev = torch.device("cuda:1" if n_gpus >= 2 else "cuda:0")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    print(
        f"[init] n_gpus={n_gpus} student_dev={s_dev} teacher_dev={t_dev} "
        f"amp_dtype={amp_dtype} layers={args.layers} steps={args.steps}",
        flush=True,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Curate exact 16,384 bilingual vocab from shipped Chime base vocab
    base_zip = args.work_dir / "base_model.zip"
    if not base_zip.is_file():
        print(f"[download] {BASE_MODEL_URL}", flush=True)
        urllib.request.urlretrieve(BASE_MODEL_URL, base_zip)
    base_dir = args.work_dir / "base_unpacked"
    with zipfile.ZipFile(base_zip) as zf:
        zf.extractall(base_dir)
    vocab_36k_path = next(base_dir.rglob("vocab.json"))
    base_vocab_36k = json.loads(vocab_36k_path.read_text("utf-8"))
    vocab = curate_16k_vocab(base_vocab_36k, target_size=16_384)
    tok = GreedyCompactTokenizer(vocab)

    # 2. Build confusable homophone table + clean zero-contamination corpus blocks
    g_ids, g_mask, g_weight = build_confusable_table(vocab, max_k=8)
    g_ids = g_ids.to(s_dev)
    g_mask = g_mask.to(s_dev)
    g_weight = g_weight.to(s_dev)

    passages = collect_zero_contamination_passages(target_chars=args.corpus_chars)
    packed = pack_blocks(passages, tok, seq_len=48, max_blocks=100_000)
    del passages
    gc.collect()
    val_blocks = packed[:256]
    train_blocks = packed[256:]

    # 3. Load frozen teacher on `cuda:1` (keeps `cuda:0` 100% free for fast student QAT!)
    from transformers import AutoModelForCausalLM, AutoTokenizer

    t_tok = AutoTokenizer.from_pretrained(args.teacher_model)
    s2t, valid_v_mask = build_vocab_alignment(vocab, t_tok)
    s2t_tdev = s2t.clamp_min(0).to(t_dev)
    valid_v_sdev = valid_v_mask.to(s_dev)
    s2t_sdev = s2t.to(s_dev)

    print(f"[teacher] loading {args.teacher_model} on {t_dev} ({amp_dtype})...", flush=True)
    teacher = AutoModelForCausalLM.from_pretrained(
        args.teacher_model,
        torch_dtype=amp_dtype,
        attn_implementation="sdpa",
    ).to(t_dev)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    # 4. Initialize 10-layer Micro-SNLM student on `cuda:0`
    cfg = ChimeIOSMicroConfig(num_hidden_layers=args.layers)
    student = ChimeIOSMicroLM(cfg).to(s_dev)
    snlm_c = nn.Parameter(torch.tensor(12.2642, device=s_dev))
    n_params = sum(p.numel() for p in student.parameters())
    print(f"[student] ChimeIOS-{args.layers}L params={n_params/1e6:.2f}M", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": list(student.parameters()), "weight_decay": 0.02},
            {"params": [snlm_c], "weight_decay": 0.0, "lr": args.lr * 0.5},
        ],
        lr=args.lr,
        betas=(0.9, 0.95),
    )

    # Precompute open-prefix position weighting: 1.5x on mid-sentence positions [4..32]
    pos_w = torch.ones(47, device=s_dev, dtype=torch.float32)
    pos_w[4:32] = 1.5
    pos_w = pos_w / pos_w.mean()

    qat_start = int(args.steps * 0.65)
    warmup = max(80, args.steps // 15)
    rng = random.Random(args.seed + 7)

    @torch.no_grad()
    def eval_val() -> Tuple[float, float, int, int]:
        student.eval()
        tot_nll = 0.0
        tot_tok = 0
        tot_lz = 0.0
        for i in range(0, len(val_blocks), 32):
            b = val_blocks[i : i + 32].to(s_dev, dtype=torch.long)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg = student(b[:, :-1]).float()
            tgt = b[:, 1:]
            lz = torch.logsumexp(lg, dim=-1)
            nll = F.cross_entropy(lg.reshape(-1, cfg.vocab_size), tgt.reshape(-1), reduction="sum")
            tot_nll += float(nll.item())
            tot_tok += int(tgt.numel())
            tot_lz += float(((lz - snlm_c) ** 2).mean().item())
        p_ok, p_tot = eval_probes(student, tok, s_dev)
        student.train()
        return tot_nll / max(1, tot_tok), math.sqrt(tot_lz / max(1, len(val_blocks) // 32)), p_ok, p_tot

    best_nll = 999.0
    t1 = time.perf_counter()
    acc_kl = acc_ce = acc_hom = acc_snlm = 0.0
    n_log = 0

    student.train()
    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        student.set_qat(in_qat)
        if step <= warmup:
            lr_cur = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_cur = args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_cur
        opt.param_groups[1]["lr"] = lr_cur * 0.5
        opt.zero_grad(set_to_none=True)

        idx = [rng.randrange(len(train_blocks)) for _ in range(args.batch_size)]
        batch = train_blocks[idx].to(s_dev, dtype=torch.long)
        s_in = batch[:, :-1]
        s_tgt = batch[:, 1:]

        # Map input ids to teacher vocab for live teacher forward on `cuda:1`
        t_in_s = s2t_sdev[s_in]
        t_valid_pos = (t_in_s >= 0) & (s2t_sdev[s_tgt] >= 0)
        t_in_safe = t_in_s.clamp_min(0).to(t_dev)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            t_out = teacher(input_ids=t_in_safe, use_cache=False).logits  # [B, 47, V_teacher]
            # Gather exact 16,384 aligned teacher logits on `cuda:1`, then move tiny FP16 tensor to `cuda:0`
            t_aligned = t_out.index_select(-1, s2t_tdev).to(s_dev, non_blocking=True)
            del t_out

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            s_lg = student(s_in).float()

        t_lg = t_aligned.float()
        # Mask unaligned student tokens cleanly in FP32 (NEVER FP16 -1e9!)
        neg_inf = torch.tensor(-1e4, device=s_dev, dtype=torch.float32)
        t_lg_masked = torch.where(valid_v_sdev.view(1, 1, -1), t_lg, neg_inf)

        # 1. Exact full-vocab-normalized online KL (top-64 teacher support per position, T=1.25) with open-prefix weighting
        temp = 1.25
        t_lz_t = torch.logsumexp(t_lg_masked / temp, dim=-1, keepdim=True)
        s_lz_t = torch.logsumexp(s_lg / temp, dim=-1, keepdim=True)
        top_idx = torch.topk(t_lg_masked, k=64, dim=-1).indices
        t_top_lp = t_lg_masked.gather(-1, top_idx) / temp - t_lz_t
        s_top_lp = s_lg.gather(-1, top_idx) / temp - s_lz_t
        kl_pos = (t_top_lp.exp() * (t_top_lp - s_top_lp)).sum(dim=-1) * (temp * temp)  # [B, 47]
        pw = pos_w.unsqueeze(0) * t_valid_pos.float()
        kl_loss = (kl_pos * pw).sum() / pw.sum().clamp_min(1.0)

        # 2. Hard-target CE with open-prefix weighting
        ce_pos = F.cross_entropy(s_lg.reshape(-1, cfg.vocab_size), s_tgt.reshape(-1), reduction="none").view_as(s_tgt)
        ce_loss = (ce_pos * pos_w.unsqueeze(0)).sum() / (args.batch_size * 47.0)

        # 3. 3.5x `{的,地,得}` & confusable homophone subspace KL
        flat_tgt = s_tgt.reshape(-1)
        hw = g_weight[flat_tgt]
        active = (hw > 0) & t_valid_pos.reshape(-1)
        if active.any():
            a_tgt = flat_tgt[active]
            cand_ids = g_ids[a_tgt]  # [M, K]
            cand_m = g_mask[a_tgt]
            a_s = s_lg.reshape(-1, cfg.vocab_size)[active].gather(-1, cand_ids)
            a_t = t_lg_masked.reshape(-1, cfg.vocab_size)[active].gather(-1, cand_ids)
            a_s = a_s.masked_fill(~cand_m, -1e4)
            a_t = a_t.masked_fill(~cand_m, -1e4)
            h_kl = (F.softmax(a_t, dim=-1) * (F.log_softmax(a_t, dim=-1) - F.log_softmax(a_s, dim=-1))).sum(dim=-1)
            hom_loss = (h_kl * hw[active]).sum() / hw[active].sum().clamp_min(1.0)
        else:
            hom_loss = torch.tensor(0.0, device=s_dev)

        # 4. SNLM self-normalization logZ lock
        lz = torch.logsumexp(s_lg, dim=-1)
        snlm_loss = ((lz - snlm_c) ** 2).mean()

        loss = 0.72 * kl_loss + 0.28 * ce_loss + 1.80 * hom_loss + 0.12 * snlm_loss
        assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()

        acc_kl += float(kl_loss.item())
        acc_ce += float(ce_loss.item())
        acc_hom += float(hom_loss.item())
        acc_snlm += float(snlm_loss.item())
        n_log += 1

        if step <= 5 or step % 100 == 0 or step == args.steps:
            print(
                f"[iOS-{args.layers}L {step:4d}/{args.steps}] {'QAT4' if in_qat else 'FP16'} "
                f"kl={acc_kl/n_log:.3f} ce={acc_ce/n_log:.3f} hom={acc_hom/n_log:.3f} "
                f"snlm={acc_snlm/n_log:.3f} c={float(snlm_c.item()):.2f} lr={lr_cur:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_kl = acc_ce = acc_hom = acc_snlm = 0.0
            n_log = 0

        if step % 650 == 0 or step == args.steps:
            val_nll, lz_rmse, p_ok, p_tot = eval_val()
            print(
                f"[eval step {step}] val_nll={val_nll:.4f} logz_rmse={lz_rmse:.4f} "
                f"probes={p_ok}/{p_tot} c={float(snlm_c.item()):.4f}",
                flush=True,
            )
            if val_nll < best_nll and (in_qat or step == args.steps):
                best_nll = val_nll
                student.export_bundle(
                    args.out_dir,
                    vocab,
                    float(snlm_c.item()),
                    {
                        "step": step,
                        "val_nll": round(val_nll, 4),
                        "logz_rmse": round(lz_rmse, 4),
                        "probes": f"{p_ok}/{p_tot}",
                        "teacher": args.teacher_model,
                    },
                )

    print(
        f"KAGGLE_IOS_MICRO_{args.layers}L_V4_DONE best_val_nll={best_nll:.4f} elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
