#!/usr/bin/env python3
"""
Chime Phase 2 — `BidirEditTagger v10` + `SelectionIntentRouter` (Kaggle T4x2 FP16 / Colab A100 BF16).

First-Principles Multi-Task Upgrade on FROZEN-Basin `BidirEditTagger v9b` (v0.28.4, 244/250 = 97.6%):
  1. Fetches production `chime-voice-edit-tagger-v0.28.4.zip` (78 MB, 51,648 BPE vocab, Q4 BF16)
     from GitHub Releases (or loads `--base-ckpt` locally) and unpacks all 84 tensors bit-exact
     (`max_abs_diff == 0.0`).
  2. **Stage 1 (Hygiene Graduation on `v9b` top-2 layers + `action_head`/`utt_head`)**:
     - Preserves `v9b`'s calibrated Bayes prior in `action_head.2.bias` (uniform `[1,1,1,1]` weights,
       strong Frozen-`v9b` Self-KL anchor `anchor_kl = 3.0`, zero double-shift on export).
     - Graduates remaining `deliver_hygiene.rs` `[MODEL-GRADUATION SCAFFOLD]` gaps:
       * Code-switched ASCII-adjacent hesitation fillers (`phase two呃还有` -> `phase two还有`,
         `H1呃A100` -> `H1 A100`)
       * Comma-wrapped filler comma preservation (`发一版吧，呃，备用` -> `发一版吧，备用`, never
         double-deleting both flanking commas)
       * Preserves `13/13` Flight-Recorder + `8/8` EN discourse negatives.
  3. **Stage 2 (`SelectionIntentRouter` — 2.25 MB head on FROZEN `v10` backbone)**:
     - Freezes all 84 `v10` backbone/tagger tensors bit-for-bit (ZERO regression guarantee!).
     - Trains a 1-layer Bidirectional Self-Attention + 4-probe attention-pooling binary router
       (`intent_router.*`, exact same tensor schema as `RepairRouterHead` in `edit_tagger.rs`)
       on `S:<selected>|U:<spoken>` to distinguish **REWRITE (1)** vs **DIRECT_REPLACE (0)**
       across Zh / En / Mixed — targeting >= 58/60 on strictly held-out `selection_intent_eval_60.jsonl`
       so the legacy 750-line hardcoded `crates/rewrite/src/intent.rs` can be retired!

Supports BOTH Kaggle T4 (FP16 + GradScaler, 0 CU) and Colab A100/L4 (BF16).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import sys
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

EDIT_TAGGER_V284_URL = (
    "https://github.com/tyrchen/chime/releases/download/v0.28.4/"
    "chime-voice-edit-tagger-v0.28.4.zip"
)

ACT_KEEP = 0
ACT_DEL = 1
ACT_SUB_B = 2
ACT_SUB_I = 3

UTT_APPEND = 0
UTT_ABORT = 1
UTT_REWRITE = 2

MAX_SEQ_LEN = 512
MAX_ROUTER_POS = 256


# ---------------------------------------------------------------------------
# Bit-exact MLX 4-bit unpacker (identical to Rust/MLX affine quantization)
# ---------------------------------------------------------------------------
def unpack_mlx_affine_4bit(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    M, W = int(w_u32.shape[0]), int(w_u32.shape[1])
    num_groups = int(scales.shape[1])
    K = num_groups * group_size
    assert W * 32 == K * bits, f"Shape mismatch: W*32={W * 32} != K*bits={K * bits}"
    raw_np = np.ascontiguousarray(w_u32.detach().cpu().numpy()).view(np.uint8).reshape(M, W * 4)
    raw = torch.from_numpy(raw_np).to(device=scales.device, dtype=torch.int32)
    raw_pad = torch.cat([raw, torch.zeros((M, 1), dtype=torch.int32, device=scales.device)], dim=1)
    j = torch.arange(K, device=scales.device, dtype=torch.long)
    bit_pos = j * bits
    byte_idx = bit_pos // 8
    bit_shift = (bit_pos % 8).to(torch.int32)
    val16 = raw_pad[:, byte_idx] | (raw_pad[:, byte_idx + 1] << 8)
    q = ((val16 >> bit_shift.unsqueeze(0)) & ((1 << bits) - 1)).to(torch.float32)
    q = q.view(M, num_groups, group_size)
    return (q * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).view(M, K)


def load_bitexact_mlx_state_dict(
    st_path: pathlib.Path, device: torch.device, group_size: int = 64
) -> Dict[str, torch.Tensor]:
    raw: Dict[str, torch.Tensor] = {}
    with safe_open(str(st_path), framework="pt", device="cpu") as f:
        for k in f.keys():
            raw[k] = f.get_tensor(k)

    out: Dict[str, torch.Tensor] = {}
    consumed = set()
    for k in list(raw.keys()):
        if k.endswith(".scales"):
            prefix = k[: -len(".scales")]
            w_key = f"{prefix}.weight"
            b_key = f"{prefix}.biases"
            if w_key in raw and b_key in raw:
                w_u32 = raw[w_key]
                k_dim = int(raw[k].shape[1]) * group_size
                w_bits_total = int(w_u32.shape[1]) * 32
                assert w_bits_total % k_dim == 0, f"Cannot infer bits for {prefix}: W*32={w_bits_total}, K={k_dim}"
                bits = w_bits_total // k_dim
                w_fp32 = unpack_mlx_affine_4bit(
                    w_u32, raw[k], raw[b_key], bits=bits, group_size=group_size
                )
                out[w_key] = w_fp32.to(device)
                consumed.update([w_key, k, b_key])
    for k, v in raw.items():
        if k not in consumed:
            out[k] = v.float().to(device)
    return out


# ---------------------------------------------------------------------------
# Lightweight self-contained BPE tokenizer (GPT-2 byte-level, matching vocab.json + merges.txt)
# ---------------------------------------------------------------------------
def _bytes_to_unicode() -> Dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


class ByteBpeTokenizer:
    def __init__(self, vocab_path: pathlib.Path, merges_path: pathlib.Path):
        self.vocab: Dict[str, int] = json.loads(vocab_path.read_text("utf-8"))
        self.byte_enc = _bytes_to_unicode()
        merges_lines = [
            l.strip()
            for l in merges_path.read_text("utf-8").splitlines()
            if l.strip() and not l.startswith("#")
        ]
        self.bpe_ranks: Dict[Tuple[str, str], int] = {
            tuple(l.split()[:2]): i for i, l in enumerate(merges_lines) if len(l.split()) >= 2
        }
        self.cache: Dict[str, List[int]] = {}
        self.unk_id = self.vocab.get("<|endoftext|>", 0)

    def _bpe(self, token: str) -> List[str]:
        word = list(token)
        if len(word) <= 1:
            return word
        while True:
            best_pair = None
            best_rank = 10**9
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                r = self.bpe_ranks.get(pair)
                if r is not None and r < best_rank:
                    best_rank = r
                    best_pair = pair
            if best_pair is None:
                break
            a, b = best_pair
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == a and word[i + 1] == b:
                    new_word.append(a + b)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
            if len(word) <= 1:
                break
        return word

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        cached = self.cache.get(text)
        if cached is not None:
            return list(cached)
        # Split into small chunks (whitespace-prefixed / CJK chars) matching Qwen2/3 BPE behavior
        ids: List[int] = []
        for piece in re.findall(r"\s+|\w+|[^\s\w]", text):
            b_str = "".join(self.byte_enc[b] for b in piece.encode("utf-8"))
            for tok in self._bpe(b_str):
                tid = self.vocab.get(tok)
                if tid is not None:
                    ids.append(tid)
                else:
                    for ch in tok:
                        ids.append(self.vocab.get(ch, self.unk_id))
        if len(self.cache) < 20000:
            self.cache[text] = list(ids)
        return ids


# ---------------------------------------------------------------------------
# Bidirectional EditTagger backbone + SelectionIntentRouter head
# ---------------------------------------------------------------------------
def build_rope(seq_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    pos = torch.arange(seq_len, device=device, dtype=torch.float32)
    inv_freq = 1.0 / (theta ** (torch.arange(0, head_dim, 2, device=device, dtype=torch.float32) / head_dim))
    freqs = torch.outer(pos, inv_freq)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, T, D]
    d2 = x.shape[-1] // 2
    x1, x2 = x[..., :d2], x[..., d2:]
    c = cos.unsqueeze(0).unsqueeze(0).to(x.dtype)
    s = sin.unsqueeze(0).unsqueeze(0).to(x.dtype)
    return torch.cat([x1 * c - x2 * s, x1 * s + x2 * c], dim=-1)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        inv = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (xf * inv).to(x.dtype) * self.weight.to(x.dtype)


class BidirSelfAttn(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv: int, head_dim: int, eps: float):
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.q_proj = nn.Linear(d_model, n_heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
        self.v_proj = nn.Linear(d_model, n_kv * head_dim, bias=False)
        self.q_norm = RMSNorm(head_dim, eps)
        self.k_norm = RMSNorm(head_dim, eps)
        self.o_proj = nn.Linear(n_heads * head_dim, d_model, bias=False)

    def forward(self, hn: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        B, T, _ = hn.shape
        q = self.q_norm(self.q_proj(hn).view(B, T, self.n_heads, self.head_dim)).transpose(1, 2)
        k = self.k_norm(self.k_proj(hn).view(B, T, self.n_kv, self.head_dim)).transpose(1, 2)
        v = self.v_proj(hn).view(B, T, self.n_kv, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_kv != self.n_heads:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, T, self.n_heads * self.head_dim)
        return self.o_proj(attn)


class BidirMlp(nn.Module):
    def __init__(self, d_model: int, inter: int):
        super().__init__()
        self.gate_proj = nn.Linear(d_model, inter, bias=False)
        self.up_proj = nn.Linear(d_model, inter, bias=False)
        self.down_proj = nn.Linear(inter, d_model, bias=False)

    def forward(self, hn: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(hn)) * self.up_proj(hn))


class BidirLayer(nn.Module):
    def __init__(self, d_model: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float):
        super().__init__()
        self.input_layernorm = RMSNorm(d_model, eps)
        self.self_attn = BidirSelfAttn(d_model, n_heads, n_kv, head_dim, eps)
        self.post_attention_layernorm = RMSNorm(d_model, eps)
        self.mlp = BidirMlp(d_model, inter)

    def forward(self, h: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, attn_mask: Optional[torch.Tensor]) -> torch.Tensor:
        h = h + self.self_attn(self.input_layernorm(h), cos, sin, attn_mask)
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class BidirBackbone(nn.Module):
    def __init__(self, cfg: dict):
        super().__init__()
        d = int(cfg["hidden_size"])
        inter = int(cfg["intermediate_size"])
        n_layers = int(cfg["num_hidden_layers"])
        n_heads = int(cfg["num_attention_heads"])
        n_kv = int(cfg["num_key_value_heads"])
        head_dim = int(cfg["head_dim"])
        vocab_size = int(cfg["vocab_size"])
        eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.embed_tokens = nn.Embedding(vocab_size, d)
        self.layers = nn.ModuleList([
            BidirLayer(d, inter, n_heads, n_kv, head_dim, eps) for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d, eps)


class BidirEditTaggerV10(nn.Module):
    def __init__(
        self,
        cfg: dict,
        action_hidden: int = 320,
        punct_hidden: int = 256,
        punct_classes: int = 7,
        utt_hidden: int = 256,
        ent_dim: int = 256,
    ):
        super().__init__()
        self.cfg = cfg
        d = int(cfg["hidden_size"])
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))
        self.model = BidirBackbone(cfg)

        # Matches production 84-tensor layout & `crates/voice/src/edit_tagger.rs::MlpHead` (SiLU!) bit-for-bit
        self.action_head = nn.Sequential(nn.Linear(d, action_hidden), nn.SiLU(), nn.Linear(action_hidden, 4))
        self.punct_head = nn.Sequential(nn.Linear(d, punct_hidden), nn.SiLU(), nn.Linear(punct_hidden, punct_classes))
        self.utt_head = nn.Sequential(nn.Linear(d, utt_hidden), nn.SiLU(), nn.Linear(utt_hidden, 3))
        self.ent_q = nn.Linear(d, ent_dim)
        self.ent_k = nn.Linear(d, ent_dim)

    @classmethod
    def from_state_dict_shapes(cls, cfg: dict, sd: Dict[str, torch.Tensor]) -> "BidirEditTaggerV10":
        return cls(
            cfg,
            action_hidden=int(sd["action_head.0.weight"].shape[0]),
            punct_hidden=int(sd["punct_head.0.weight"].shape[0]),
            punct_classes=int(sd["punct_head.2.weight"].shape[0]),
            utt_hidden=int(sd["utt_head.0.weight"].shape[0]),
            ent_dim=int(sd["ent_q.weight"].shape[0]),
        )

    def encode_hidden(self, input_ids: torch.Tensor, pad_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        B, T = input_ids.shape
        h = self.model.embed_tokens(input_ids)
        cos, sin = build_rope(T, int(self.cfg["head_dim"]), self.rope_theta, h.device)
        attn_mask = None
        if pad_mask is not None:
            attn_mask = pad_mask[:, None, None, :].expand(B, 1, T, T)
        for layer in self.model.layers:
            h = layer(h, cos, sin, attn_mask)
        return self.model.norm(h)


class SelectionIntentRouter(nn.Module):
    """Exact same 1-layer Transformer + 4-probe attention-pooling architecture as `RepairRouterHead`
    in `crates/voice/src/edit_tagger.rs` so Rust loads `intent_router.*` with ZERO new kernels!"""

    def __init__(self, d_in: int = 1024, d_r: int = 256, n_heads: int = 4, n_probes: int = 4, max_pos: int = MAX_ROUTER_POS):
        super().__init__()
        self.d_r = d_r
        self.n_heads = n_heads
        self.head_dim = d_r // n_heads
        self.in_proj = nn.Linear(d_in, d_r)
        self.pos_emb = nn.Parameter(torch.zeros(max_pos, d_r))
        nn.init.normal_(self.pos_emb, std=0.02)
        self.norm1 = RMSNorm(d_r)
        self.qkv = nn.Linear(d_r, d_r * 3)
        self.o_proj = nn.Linear(d_r, d_r)
        self.norm2 = RMSNorm(d_r)
        self.ff1 = nn.Linear(d_r, d_r * 2)
        self.ff2 = nn.Linear(d_r * 2, d_r)
        self.probes = nn.Parameter(torch.randn(n_probes, d_r) * 0.02)
        self.drop = nn.Dropout(0.15)
        self.fc1 = nn.Linear(n_probes * d_r, d_r)
        self.fc2 = nn.Linear(d_r, 1)

    def forward(self, h: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        # h: [B, T, d_in], valid_mask: [B, T] bool
        B, T, _ = h.shape
        T = min(T, self.pos_emb.shape[0])
        h = h[:, :T, :]
        valid_mask = valid_mask[:, :T]

        x = self.in_proj(h) + self.pos_emb[:T].unsqueeze(0).to(h.dtype)
        xn = self.norm1(x)
        qkv = self.qkv(xn).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        attn_mask = valid_mask[:, None, None, :].expand(B, 1, T, T)
        attn = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, is_causal=False)
        attn = attn.transpose(1, 2).contiguous().view(B, T, self.d_r)
        x = x + self.drop(self.o_proj(attn))
        x = x + self.drop(self.ff2(F.silu(self.ff1(self.norm2(x)))))

        # 4-probe attention pooling (strict FP32 so FP16 autocast never overflows mask fill)
        with torch.amp.autocast(device_type=x.device.type, enabled=False):
            scores = torch.einsum("btd,pd->bpt", x.float(), self.probes.float()) / math.sqrt(self.d_r)
            scores = scores.masked_fill(~valid_mask.unsqueeze(1), -1e9)
            w = torch.softmax(scores, dim=-1)
            pooled = torch.einsum("bpt,btd->bpd", w, x.float()).reshape(B, -1)
        out = self.fc2(self.drop(F.silu(self.fc1(pooled.to(x.dtype)))))
        return out.squeeze(-1)


# ---------------------------------------------------------------------------
# Synthetic Selection Intent Training & Validation Corpus (ZERO overlap with eval_60!)
# ---------------------------------------------------------------------------
def build_selection_intent_dataset(
    forbidden_spokens: set[str], seed: int = 2026
) -> Tuple[List[Tuple[str, str, int]], List[Tuple[str, str, int]]]:
    rng = random.Random(seed)

    zh_selected_pool = [
        "我们下周一开始灰度发布新版本，覆盖百分之十的用户。",
        "这个接口在高并发下会出现连接池耗尽的问题，需要尽快排查。",
        "感谢各位同事这周的辛苦付出，项目已经按期交付。",
        "当前缓存命中率只有六成，主要原因是热点键频繁失效。",
        "请确认一下明天的客户演示材料是否已经定稿。",
        "我打算周末把核心引擎的并发锁全部重构一遍。",
        "这条 SQL 在千万级表上走了全表扫描，响应超过三秒。",
        "新版客户端在离线模式下也能保持毫秒级首字响应。",
        "关于预算审批流程，财务部门希望补充更细的拆分说明。",
        "这段文案读起来有点生硬，不太适合放到首页横幅上。",
        "模型量化到 4-bit 后显存减半，但长句标点准确率略微下降。",
        "会议纪要已经整理完毕，请大家在今天下班前确认各自的任务。",
        "函数接收一个字节切片并返回去重后的词频哈希表。",
        "下午两点在大会议室同步第三季度的技术路线图。",
        "如果用户拒绝授予麦克风权限，界面应该给出清晰的引导提示。",
        "旧版配置项",
        "临时占位文本",
        "需要补充说明",
        "待确认",
        "这里写标题",
    ]
    en_selected_pool = [
        "We shipped the offline speech engine with sub-20ms tail latency on Apple Silicon.",
        "This PR refactors the ring buffer to avoid heap allocations on the audio callback thread.",
        "Thanks for reviewing the proposal; let me know if any section needs more benchmarks.",
        "The database migration timed out because the composite index was built synchronously.",
        "Please send over the updated slide deck before Thursday morning.",
        "I think we might want to possibly delay the rollout until the crash rate drops.",
        "Your implementation completely broke backwards compatibility with older manifests.",
        "def compute_score(xs): return sum(xs) / len(xs)",
        "The service returns HTTP 503 whenever the upstream token cache expires.",
        "Draft placeholder text",
        "TODO: write summary here",
        "Meeting notes from Monday",
    ]

    # REWRITE commands (label = 1): rich zh / en / mixed covering explicit, implicit tone, concise,
    # translate, format, audience, slot-edit, code-edit, short-tag, expand, title, etc.
    zh_rewrite_cmds = [
        # Explicit & polish
        "润色一下", "帮我改写得更专业", "优化一下这段表达", "让语言更通顺自然", "精炼一下这段话",
        "改成书面语", "改成更地道的技术表达", "修正里面的错别字和语法问题", "理顺一下逻辑和标点",
        "帮我重新组织一下句式", "提升一下表达的说服力", "改得更像产品发布公告", "润色成周报口吻",
        # Implicit tone / audience
        "语气太生硬了，缓和一点", "说得更委婉客气些", "太官方了，口语化一点", "像平时微信聊天一样自然",
        "语气更坚定直接一点", "写得更热情友好一点", "太啰嗦了，删掉废话", "压短一半", "缩成一句话总结",
        "用大白话讲给非技术同事听", "写给老板看，突出核心收益", "发邮件用，加上得体的开头和结尾",
        "发给外部客户看，注意礼貌", "改成谦虚谨慎的语气", "语气再轻松幽默一点",
        # Translate & short tags
        "翻译成英文", "翻成地道的美式英语", "翻成中文", "翻成简体中文", "翻成日语", "简体中文", "英文",
        "改成双语对照", "用英文重写一遍", "翻成适合发 GitHub Issue 的英文",
        # Format & structure
        "整理成条目列表", "拆成三个要点", "改成 Markdown 表格", "提炼成三条核心结论",
        "整理成标准的需求背景与方案格式", "转成清晰的行动清单", "加上小标题分段",
        "起一个简短抓眼球的标题", "生成三个备选标题", "扩写得更详细一些", "补充一段风险提示",
        # Slot edit & code edit
        "把时间改成下周三下午两点", "把百分之十改成百分之三十", "把里面的周一换成周五",
        "把语气里的否定词去掉", "末尾补一句请大家及时反馈", "开头加上问候语",
        "去掉过于绝对的表述", "加上详细的类型标注和注释", "补充一段异常处理说明",
        "改成异步函数写法", "补上单元测试说明", "把数值单位统一换算成毫秒",
    ]
    en_rewrite_cmds = [
        # Explicit & polish
        "Rewrite this more clearly.", "Polish the phrasing.", "Fix grammar and spelling.",
        "Make this sound more natural.", "Clean up the wording.", "Tighten this paragraph.",
        "Improve the flow and punctuation.", "Make it read like an engineering RFC.",
        "Can you polish this sentence?", "Could you rephrase that more smoothly?",
        # Implicit tone / length / audience
        "Too verbose, cut it in half.", "Summarize in one sentence.", "Shorten this for Slack.",
        "Sounds too blunt, make it friendlier.", "Soften the tone a bit.", "More formal please.",
        "More casual and conversational.", "More concise.", "More direct and confident.",
        "Could you make this sound warmer?", "Can you make this a little nicer?",
        "Could you soften that wording?", "Could you tone that down a bit?",
        "Make it warmer and less abrupt.", "Sounds way too stiff, loosen it up.",
        "Explain this simply for a non-technical reader.", "Rewrite for an executive update.",
        "Make it polite for an external customer email.",
        # Translate & short tags
        "Translate to Chinese.", "Translate into idiomatic Mandarin.", "Chinese please.",
        "In English please.", "To English please.", "Spanish please.", "Japanese please.",
        "English.", "Bulleted list.", "Three bullet points.", "TL;DR.", "Formal email.",
        "GitHub PR description.", "Release notes style.", "In Mandarin please.",
        # Slot / code edit
        "Change Monday to Wednesday.", "Replace Thursday with Friday afternoon.",
        "Swap 503 with 429 and mention retry backoff.", "Add a closing call to action.",
        "Remove the hedging words.", "Add type hints and a short docstring.",
        "Convert this into a numbered checklist.", "Give it a punchy title.",
        "Expand with two concrete examples.", "Turn this into a concise bug report.",
    ]
    # Compositional polite EN/ZH rewrite templates (hundreds of unique surface variations!)
    en_polite_frames = [
        "Could you make this {adj}?", "Can you make that a bit {adj}?",
        "Please make it {adj}.", "Try making this sound {adj}.",
        "Rewrite this to be {adj}.", "Make the tone {adj}.",
    ]
    en_adjs = [
        "more concise", "more polite", "more professional", "warmer", "less harsh",
        "more diplomatic", "clearer", "more persuasive", "simpler", "more engaging",
        "shorter", "less wordy", "more upbeat", "more respectful", "more technical",
    ]
    for frame in en_polite_frames:
        for adj in en_adjs:
            en_rewrite_cmds.append(frame.format(adj=adj))
    for lang_tag in ["English", "Chinese", "Mandarin", "Japanese", "French", "German", "Korean"]:
        for pat in ["In {L} please.", "Translate to {L}.", "Into {L}."]:
            en_rewrite_cmds.append(pat.format(L=lang_tag))

    mixed_rewrite_cmds = [
        "语气更 polite 一点", "改成英文的 changelog 风格", "整理成 3 个 bullet points",
        "加上 type hints 和中文注释", "写得更 concise，发到 Slack 群里", "改成更专业的 PR summary",
        "把里面的 latency 数据突出一下", "翻成英文发到 GitHub discussion", "用更友好的 tone 回复",
        "拆成 background 和 next steps 两段", "顺便 fix 一下语法和标点", "缩短成一句 TL;DR",
    ]

    # DIRECT_REPLACE utterances (label = 0): normal content replacement, INCLUDING:
    # (A) Short entity / name / version / code swaps (critical so short tokens aren't misread as REWRITE!)
    # (B) English gerund subjects & standalone engineering task statements (adversarial trigger traps!)
    # (C) Conversational ZH / EN / Mixed statements
    short_entity_swaps: List[Tuple[str, str]] = [
        ("PostgreSQL", "SQLite"), ("React", "Vue"), ("TypeScript", "Rust"), ("Docker", "Podman"),
        ("v1.0.0", "v1.1.0"), ("v0.25.0", "v0.26.2"), ("v2.3.4", "v2.4.0"), ("0.18.3", "0.19.0"),
        ("Alice", "Charlie"), ("David", "Michael"), ("Sarah", "Emily"), ("Tom", "Jerry"),
        ("Kevin", "Daniel"), ("Grace", "Hannah"), ("Alex", "Jordan"), ("Chris", "Taylor"),
        ("王五", "赵六"), ("陈明", "林峰"), ("周杰", "吴涛"), ("刘洋", "黄磊"),
        ("北京", "上海"), ("深圳", "杭州"), ("东京", "大阪"), ("纽约", "旧金山"),
        ("自然语言处理", "计算机视觉"), ("强化学习", "监督学习"), ("分布式存储", "内存数据库"),
        ("苹果手机", "安卓平板"), ("卷积网络", "注意力机制"), ("单元测试", "集成测试"),
        ("前端框架", "后端服务"), ("离线推理", "云端部署"), ("全量编译", "增量构建"),
        ("400ms", "120ms"), ("16GB", "32GB"), ("A100", "H100"), ("T4", "L4"),
        ("config.toml", "settings.yaml"), ("main.rs", "lib.rs"), ("index.ts", "app.tsx"),
        ("HTTP 200", "HTTP 404"), ("SHA-256", "BLAKE3"), ("UTF-8", "ASCII"),
        ("周一", "周三"), ("上午九点", "下午四点"), ("三楼会议室", "五楼报告厅"),
        ("项目经理", "架构师"), ("产品文档", "设计评审"), ("测试用例", "基准脚本"),
    ]
    # Also cross-pair short swaps & single-word swaps
    zh_nouns = [
        "算法优化", "内存管理", "并发控制", "索引结构", "网络协议", "数据管道", "监控告警",
        "权限校验", "灰度发布", "链路追踪", "容器编排", "代码审查", "性能剖析", "容灾演练",
        "声学模型", "语音合成", "词法分析", "句法树", "特征工程", "模型蒸馏", "量化压缩",
        "张伟", "李娜", "王芳", "刘敏", "陈静", "杨帆", "黄勇", "赵敏",
    ]
    for i in range(len(zh_nouns)):
        short_entity_swaps.append((zh_nouns[i], zh_nouns[(i + 7) % len(zh_nouns)]))
    en_short_tokens = [
        "v3.1.2", "v0.9.4", "v12.0", "build-42", "sha256", "arm64", "x86_64", "metal-jit",
        "Rachel", "Nathan", "Oliver", "Sophia", "Liam", "Noah", "Emma", "Lucas",
        "Redis", "Kafka", "Nginx", "Envoy", "Swift", "Kotlin", "Python", "Golang",
    ]
    for i in range(len(en_short_tokens)):
        short_entity_swaps.append((en_short_tokens[i], en_short_tokens[(i + 5) % len(en_short_tokens)]))

    zh_replace_utts = [
        "明天上午十点在二楼会议室评审架构文档。",
        "我们决定把发布日期推迟到下周二，先完成全量回归测试。",
        "数据库连接池已经扩容到两百，当前延迟恢复正常。",
        "新版端侧模型在离线状态下只需要九兆存储空间。",
        "本周重点推进移动端手势优化与云端词库同步。",
        "我刚刚在真机上测了一遍，候选词切换已经完全不卡顿了。",
        "感谢你的反馈，我们会在下一个补丁版本里彻底修复这个问题。",
        "其实这套方案最大的优势是不依赖任何第三方云服务。",
        "今晚八点之前把测试报告同步到群里就行。",
        "目前内存峰值稳定在四十兆以内，远远低于系统上限。",
        "如果网络断开了，应用会自动切换到纯本地推理模式。",
        "周末天气不错，我们打算去海边徒步顺便吃海鲜。",
        "刚才点了一杯冰美式，大概十五分钟后送到楼下。",
        "你明天中午有空一起在公司附近吃拉面吗？",
        "昨晚把整个电影看完了，结局比我想象的反转大很多。",
        "下个月准备休三天年假，带家人去国家公园转一转。",
        "新买的机械键盘手感很清脆，敲代码效率提升不少。",
        "请帮我订一张明天早上去上海的高铁票。",
        "能不能帮我查一下昨天下午的服务器监控曲线。",
        "把本地缓存目录清空之后重新启动一次服务看看。",
        "把日志里所有超时超过五秒的请求都导出成表格。",
        "如果把底层队列改成无锁环形缓冲区，吞吐量还能翻倍。",
        "后来他们把接口协议改成了二进制编码，带宽省了一大半。",
        "我昨天顺手整理了一下个人书架，翻出好几本旧书。",
        "这部纪录片的字幕翻译得非常传神，几乎没有生硬感。",
        "他的英文发音很标准，开跨国会议完全没有沟通障碍。",
        "文章的标题起得太长了，在手机屏幕上会直接被截断。",
        "他说话的语气虽然很平静，但每个观点都非常犀利。",
        "请大家在周三中午之前把各自的休假计划填进共享日历。",
        "我们已经完成了全部单元测试与真机冒烟验证。",
        "核心词典采用只读内存映射加载，冷启动不到五毫秒。",
        "顺便帮我带一杯热美式回来，谢谢！",
        "下个季度我们要重点拓展海外开发者生态。",
        "这个 bug 只在深色模式叠加外接显示器时才会偶现。",
        "刚刚提交了最新的性能对比数据，整体提速了百分之四十。",
    ]
    en_replace_utts = [
        "We will roll out the updated keyboard build to TestFlight tomorrow morning.",
        "The memory footprint stays under 45 MB even during continuous dictation.",
        "Local neural decoding runs entirely on Apple Silicon without any network call.",
        "I just verified the notarized package on macOS 15 and Gatekeeper passed cleanly.",
        "Let's meet at the coffee shop downstairs at 2:30 p.m.",
        "Let's move the design sync to Friday morning at 10 a.m.",
        "Let's grab sushi tonight after we finish the deployment.",
        "The benchmark shows a 1.8x speedup after enabling KV prefix caching.",
        "Change is the only constant in early-stage product engineering.",
        "Change control reviews happen every Wednesday afternoon with the infra team.",
        "Please make sure the backup drive is plugged in before leaving the office.",
        "Make sure the cargo lockfile stays in sync before pushing to main.",
        "Make sure every integration test passes on arm64 before tagging the release.",
        "We should fix the flaky integration test before cutting the release branch.",
        "Fix the broken metrics exporter on staging before Monday's traffic spike.",
        "Fix the memory leak in the WebSocket worker before deploying to production.",
        "Add a healthcheck endpoint with a five-second timeout to the ingress proxy.",
        "Add rate limiting with token buckets to the public login API.",
        "Add circuit breakers around the payment webhook client.",
        "Can you help me book a flight to Seattle for next Tuesday?",
        "They decided to replace the legacy polling loop with push notifications.",
        "Her English presentation at the conference received great questions.",
        "Formal verification helped catch two subtle race conditions in the scheduler.",
        "I will summarize my notes from the customer interview after lunch.",
        "Translation quality improved noticeably after switching to a larger vocabulary.",
        "Translation memory caching cut API costs by sixty percent last quarter.",
        "Translating audio frames locally keeps private voice notes off the cloud.",
        "Rewriting the ingestion service in Go reduced tail latency by three times.",
        "Rewriting legacy cron scripts into Rust eliminated silent encoding bugs.",
        "Summarizing daily incident reports helps engineering leaders spot recurring bottlenecks.",
        "Summarizing support tickets every Monday keeps the product backlog realistic.",
        "Shortening connection keepalive timeouts prevented socket exhaustion under load.",
        "Shortening the onboarding flow boosted first-day activation by twelve percent.",
        "Explaining system invariants up front saves hours during code review.",
        "Explaining the rollback plan to on-call engineers made the migration smooth.",
        "Polishing the animation curves made the mobile drawer feel completely native.",
        "Send me a calendar invite once the client confirms the schedule.",
        "The new caching layer reduced p99 latency from 120ms down to 18ms.",
        "Thanks everyone for jumping on the incident call so quickly.",
        "Our goal for Q4 is zero crashes and sub-10ms keystroke latency.",
    ]
    # Compositional standalone EN engineering gerunds & task sentences (prevents trigger-word FP!)
    gerund_subjects = [
        ("Rewriting", ["the storage engine", "the query planner", "the audio pipeline", "the build daemon"]),
        ("Translating", ["SQL queries", "user prompts", "binary frames", "markdown docs"]),
        ("Summarizing", ["weekly metrics", "crash dumps", "customer calls", "PR diffs"]),
        ("Shortening", ["build times", "cold starts", "polling intervals", "retry delays"]),
        ("Explaining", ["the failure mode", "the memory budget", "the rollout plan", "the schema change"]),
        ("Polishing", ["error messages", "keyboard haptics", "startup latency", "onboarding copy"]),
        ("Fixing", ["race conditions", "cache invalidation", "deadlocks", "flaky tests"]),
    ]
    gerund_preds = [
        "saved forty percent memory in production.",
        "is our top priority for the next sprint.",
        "keeps the whole team aligned on milestones.",
        "reduced p99 latency below twenty milliseconds.",
        "prevented two major outages last quarter.",
    ]
    for verb, objs in gerund_subjects:
        for obj in objs:
            en_replace_utts.append(f"{verb} {obj} {rng.choice(gerund_preds)}")

    task_verbs = [
        "Make sure", "Ensure", "Fix", "Add", "Deploy", "Verify", "Update", "Check",
    ]
    task_bodies = [
        "the staging database backups complete before midnight.",
        "a retry policy with jitter to the billing webhook.",
        "the expired TLS certificate on the EU gateway.",
        "all compiler warnings are resolved on the release branch.",
        "proper structured logging to the background worker.",
        "the broken nightly benchmark job in CI.",
        "monitoring alerts for disk utilization above eighty percent.",
        "the rate limiter configuration before the launch event.",
    ]
    for tv in task_verbs:
        for tb in task_bodies:
            if (tv in ("Fix", "Update", "Check") and tb.startswith("the")) or (
                tv == "Add" and not tb.startswith("the")
            ) or (tv in ("Make sure", "Ensure") and (tb.startswith("the") or tb.startswith("all"))):
                en_replace_utts.append(f"{tv} {tb}")

    mixed_replace_utts = [
        "刚刚把 TestFlight 的新包传上去了，Build 号是 20261204。",
        "这个 CoreML 模型在 ANE 上跑一次前向只需要三毫秒。",
        "帮我看一下这个 GitHub PR 的 CI 日志为什么卡住了。",
        "把 Qwen3-14B 的蒸馏脚本放到 Kaggle T4x2 上跑更省额度。",
        "我们在 Rust FFI 层统一了 macOS 和 iOS 的语音清洗逻辑。",
        "如果把 MLX 量化改成 4-bit group 64，精度几乎零损失。",
        "明天下午顺便 sync 一下 Swift 6 并发改造的进度。",
        "这次重构直接删掉了两百多行硬编码的 heuristic 规则。",
    ]

    all_items: List[Tuple[str, str, int]] = []
    # Deduplicated balanced sampling: REWRITE (label=1) ~ 1,400 items, REPLACE (label=0) ~ 1,500 items
    for cmd in list(dict.fromkeys(zh_rewrite_cmds)):
        if cmd.strip() in forbidden_spokens:
            continue
        for _ in range(7):
            sel = rng.choice(zh_selected_pool if rng.random() < 0.8 else en_selected_pool)
            all_items.append((sel, cmd, 1))
    for cmd in list(dict.fromkeys(en_rewrite_cmds)):
        if cmd.strip() in forbidden_spokens:
            continue
        for _ in range(5):
            sel = rng.choice(en_selected_pool if rng.random() < 0.75 else zh_selected_pool)
            all_items.append((sel, cmd, 1))
    for cmd in list(dict.fromkeys(mixed_rewrite_cmds)):
        if cmd.strip() in forbidden_spokens:
            continue
        for _ in range(10):
            sel = rng.choice(zh_selected_pool + en_selected_pool)
            all_items.append((sel, cmd, 1))

    # REPLACE (label=0): short entity swaps + full ZH/EN/Mixed sentences
    for sel_s, spk_s in short_entity_swaps:
        if spk_s.strip() in forbidden_spokens:
            continue
        all_items.append((sel_s, spk_s, 0))
        all_items.append((sel_s, spk_s, 0))
        all_items.append((rng.choice(zh_selected_pool + en_selected_pool), spk_s, 0))
    for utt in list(dict.fromkeys(zh_replace_utts)):
        if utt.strip() in forbidden_spokens:
            continue
        for _ in range(10):
            sel = rng.choice(zh_selected_pool + en_selected_pool)
            all_items.append((sel, utt, 0))
    for utt in list(dict.fromkeys(en_replace_utts)):
        if utt.strip() in forbidden_spokens:
            continue
        for _ in range(6):
            sel = rng.choice(en_selected_pool + zh_selected_pool)
            all_items.append((sel, utt, 0))
    for utt in list(dict.fromkeys(mixed_replace_utts)):
        if utt.strip() in forbidden_spokens:
            continue
        for _ in range(12):
            sel = rng.choice(zh_selected_pool + en_selected_pool)
            all_items.append((sel, utt, 0))

    # Split cleanly by UNIQUE spoken utterance (zero leakage between train and internal val!)
    by_spoken: Dict[str, List[Tuple[str, str, int]]] = {}
    for item in all_items:
        by_spoken.setdefault(item[1], []).append(item)
    unique_spokens = list(by_spoken.keys())
    rng.shuffle(unique_spokens)
    val_n = max(16, int(len(unique_spokens) * 0.15))
    val_keys = set(unique_spokens[:val_n])
    train_items, val_items = [], []
    for spk, rows in by_spoken.items():
        if spk in val_keys:
            val_items.extend(rows[:2])
        else:
            train_items.extend(rows)
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


def encode_intent_pair(tok: ByteBpeTokenizer, selected: str, spoken: str, max_len: int = MAX_ROUTER_POS) -> List[int]:
    sel_clip = selected.strip()[:140]
    spk_clip = spoken.strip()[:140]
    text = f"S:{sel_clip}|U:{spk_clip}"
    ids = tok.encode(text)
    if len(ids) > max_len:
        ids = ids[:max_len]
    return ids if ids else [tok.unk_id]


# ---------------------------------------------------------------------------
# Stage 1: Hygiene Graduation Dataset (ASCII-adjacent fillers + comma-wrapped fillers + EN negatives)
# ---------------------------------------------------------------------------
def build_hygiene_graduation_samples(seed: int = 2026) -> List[Tuple[List[str], List[int], int]]:
    """Returns `(atoms, action_targets, utt_target)` for Stage 1 top-2-layer refinement."""
    rng = random.Random(seed)
    samples: List[Tuple[List[str], List[int], int]] = []

    ascii_tokens = [
        "phase one", "phase two", "v0.29", "iOS", "macOS", "Qwen3", "A100", "H100", "M4",
        "GPU", "CPU", "API", "PR", "CI", "Rust", "Swift", "MLX", "CoreML", "Clade", "Chime",
        "TestFlight", "Xcode", "GitHub", "Python", "Stage-2", "Route-A", "BPE", "LoRA",
    ]
    zh_tails = [
        "还有结果", "这边跑完了", "其实很稳定", "需要再测一遍", "已经发版了",
        "表现非常好", "延迟降了一半", "目前没有报错", "可以继续推进", "比之前快多了",
    ]
    zh_heads = [
        "我们看一下", "刚才测了", "接下来把", "关于", "目前", "先验证一下",
    ]

    # 1. Code-switched ASCII-adjacent hesitation fillers (`<ASCII>呃<CJK>` AND `<ASCII>呃<ASCII>`)
    for _ in range(300):
        hd = rng.choice(zh_heads)
        tok = rng.choice(ascii_tokens)
        filler = rng.choice(["呃", "嗯"])
        tl = rng.choice(zh_tails)
        atoms = list(hd) + tok.split() + [filler] + list(tl) + ["。"]
        acts = [ACT_KEEP] * len(atoms)
        f_idx = len(hd) + len(tok.split())
        acts[f_idx] = ACT_DEL
        samples.append((atoms, acts, UTT_APPEND))

    alnum_pairs = [
        ("H1", "A100"), ("L4", "H100"), ("M4", "M3"), ("T4", "L4"), ("v0.28", "v0.29"),
        ("iOS", "macOS"), ("CPU", "GPU"), ("PR", "CI"), ("A100", "H100"), ("G4", "A100"),
        ("Rust", "Swift"), ("MLX", "CoreML"), ("BPE", "SNLM"), ("Q4", "BF16"), ("KV", "Cache"),
    ]
    for _ in range(240):
        a, b = rng.choice(alnum_pairs)
        filler = rng.choice(["呃", "嗯"])
        tl = rng.choice(zh_tails)
        prefix = rng.choice(["", "把", "刚才", "对比一下"])
        atoms = list(prefix) + [a, filler, b] + list(tl) + ["。"]
        acts = [ACT_KEEP] * len(atoms)
        acts[len(prefix) + 1] = ACT_DEL
        samples.append((atoms, acts, UTT_APPEND))

    # 2. Comma-wrapped hesitation fillers (`...，呃，...` -> KEEP first `，`, DEL `呃`, DEL second `，`)
    clause_lefts = [
        "先发一版吧", "这样改完之后", "我觉得这个方案", "从第一性原理来看", "测试都通过了",
        "先把代码合进去", "如果显存够的话", "手机端这边的体验", "今天下午开会之前", "按这个顺序来做",
    ]
    clause_rights = [
        "备用", "再看看线上反馈", "整体会干净很多", "直接上真机验证", "效率应该能翻倍",
        "不用再打补丁了", "可以省下不少额度", "用户手感会顺滑很多", "先把文档同步一下", "晚上就能出结果",
    ]
    for _ in range(320):
        left = rng.choice(clause_lefts)
        filler = rng.choice(["呃", "嗯", "额"])
        right = rng.choice(clause_rights)
        atoms = list(left) + ["，", filler, "，"] + list(right) + ["。"]
        acts = [ACT_KEEP] * len(atoms)
        idx_f = len(left) + 1
        acts[idx_f] = ACT_DEL      # 呃
        acts[idx_f + 1] = ACT_DEL  # second ， (KEEP first `，`!)
        samples.append((atoms, acts, UTT_APPEND))

    # 3. Clean negative anchors (ZERO deletion, UTT_APPEND — preserves EN discourse & normal ZH)
    clean_sentences = [
        "Actually, this caching strategy cuts memory usage in half.",
        "Actually, the benchmark numbers look very solid already.",
        "Actually, we can reuse the existing Metal buffer pool.",
        "Actually, that explanation makes total sense now.",
        "Actually, I think we should ship the smaller model first.",
        "No, we should keep the existing protobuf wire format.",
        "No, that latency regression came from the audio decoder.",
        "No, the quantized weights passed every numerical gate.",
        "Wait, let me verify the checksum before uploading.",
        "Wait, did we already test the iOS simulator target?",
        "Sorry, I missed the earlier notification on Slack.",
        "Well, that explains why the benchmark latency spiked.",
        "Well, let us compare both candidates on real hardware.",
        "Yes, both macOS and iOS targets passed the smoke test.",
        "Honestly, a smaller model with better data usually wins.",
        "Basically, the router predicts three domain probabilities.",
        "So, we will release the GPU immediately after download.",
        "Right, the tokenizer must prepend the exact BOS token.",
        "Sure, feel free to merge once the local tests are green.",
        "Okay, let me double check the release manifest checksums.",
        "我们从第一性原理重新设计了整个输入法交互。",
        "这个模型在离线环境下延迟只有六毫秒，非常稳定。",
        "如果不需要 GPU 了，记得马上释放实例避免空转。",
        "请问今天有哪些模型可以通过真机验证并毕业？",
        "好的，那就按照第一批到第三批的顺序稳步推进。",
        "不对，这个改动应该从第一性原理而不是打补丁来做。",
        "其实这个方案已经非常干净了，不需要额外增加规则。",
        "对，这样就能把所有硬编码词表都替换掉。",
    ]
    for _ in range(25):
        for sent in clean_sentences:
            atoms = re.findall(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]|[^\s]", sent)
            samples.append((atoms, [ACT_KEEP] * len(atoms), UTT_APPEND))

    # 4. UTT_ABORT / UTT_REWRITE anchors so unfreezing utt_head keeps abort/rewrite 100% locked
    abort_sentences = [
        "呃，算了。", "算了算了。", "没事，算了。", "取消吧。", "别发了。", "呃，没事了。",
    ]
    rewrite_sentences = [
        "不对，改成四点吧。", "改成明天上午。", "不是，换成五百。", "不对，改成下午三点。",
    ]
    for _ in range(30):
        for sent in abort_sentences:
            atoms = re.findall(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]|[^\s]", sent)
            samples.append((atoms, [-100] * len(atoms), UTT_ABORT))
        for sent in rewrite_sentences:
            atoms = re.findall(r"[A-Za-z0-9._-]+|[\u4e00-\u9fff]|[^\s]", sent)
            samples.append((atoms, [-100] * len(atoms), UTT_REWRITE))

    rng.shuffle(samples)
    return samples


# ---------------------------------------------------------------------------
# Gate-3 Local CPU Smoke Test (< 5s, zero network)
# ---------------------------------------------------------------------------
def run_smoke_test() -> None:
    print("[Gate-3 Smoke Test] Starting BidirEditTaggerV10 + SelectionIntentRouter local smoke test...", flush=True)
    device = torch.device("cpu")
    tiny_cfg = {
        "vocab_size": 128,
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    model = BidirEditTaggerV10(tiny_cfg).to(device)
    router = SelectionIntentRouter(d_in=64, d_r=32, n_heads=4, n_probes=4, max_pos=64).to(device)

    # 1. Stage-1 forward + loss + backward on unfrozen top layer + action_head
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.model.layers[-1].parameters():
        p.requires_grad_(True)
    for p in model.action_head.parameters():
        p.requires_grad_(True)

    ids = torch.randint(1, 120, (4, 16), device=device)
    mask = torch.ones((4, 16), dtype=torch.bool, device=device)
    h = model.encode_hidden(ids, mask)
    logits = model.action_head(h)
    targets = torch.randint(0, 4, (4, 16), device=device)
    loss1 = F.cross_entropy(logits.reshape(-1, 4), targets.reshape(-1))
    loss1.backward()
    assert torch.isfinite(loss1), f"Non-finite Stage-1 loss: {loss1}"
    assert model.model.layers[-1].self_attn.q_proj.weight.grad is not None
    assert model.model.embed_tokens.weight.grad is None, "Frozen embed_tokens must have grad=None!"

    # 2. Stage-2 frozen backbone + SelectionIntentRouter forward + backward
    for p in model.parameters():
        p.requires_grad_(False)
    with torch.no_grad():
        h_frozen = model.encode_hidden(ids, mask)
    r_logits = router(h_frozen, mask)
    r_targets = torch.tensor([1.0, 0.0, 1.0, 0.0], device=device)
    loss2 = F.binary_cross_entropy_with_logits(r_logits, r_targets)
    loss2.backward()
    assert torch.isfinite(loss2), f"Non-finite Stage-2 loss: {loss2}"
    assert router.fc2.weight.grad is not None

    # 3. Export -> Clean reload round-trip
    with tempfile.TemporaryDirectory() as td:
        out_path = pathlib.Path(td) / "v10_smoke.safetensors"
        sd = {k: v.detach().to(torch.bfloat16).cpu() for k, v in model.state_dict().items()}
        for k, v in router.state_dict().items():
            sd[f"intent_router.{k}"] = v.detach().to(torch.bfloat16).cpu()
        save_file(sd, str(out_path))
        reloaded = load_file(str(out_path))
        base_sd = {k: v for k, v in reloaded.items() if not k.startswith("intent_router.")}
        router_sd = {k[len("intent_router.") :]: v for k, v in reloaded.items() if k.startswith("intent_router.")}
        fresh_model = BidirEditTaggerV10(tiny_cfg)
        m_miss, m_unexp = fresh_model.load_state_dict(base_sd, strict=False)
        assert not m_miss and not m_unexp, f"Base mismatch: miss={m_miss}, unexp={m_unexp}"
        fresh_router = SelectionIntentRouter(d_in=64, d_r=32, n_heads=4, n_probes=4, max_pos=64)
        r_miss, r_unexp = fresh_router.load_state_dict(router_sd, strict=False)
        assert not r_miss and not r_unexp, f"Router mismatch: miss={r_miss}, unexp={r_unexp}"

    # 4. Data hygiene check (zero overlap with eval set)
    tr, va = build_selection_intent_dataset(forbidden_spokens=set())
    assert len(tr) >= 1000 and len(va) >= 40, f"Dataset too small: {len(tr)}/{len(va)}"
    assert set(x[1] for x in tr).isdisjoint(set(x[1] for x in va)), "Train/val spoken overlap!"
    hyg = build_hygiene_graduation_samples()
    assert len(hyg) >= 800, f"Hygiene dataset too small: {len(hyg)}"
    print(
        f"[Gate-3 Smoke Test PASSED] stage1_loss={loss1.item():.4f}, stage2_loss={loss2.item():.4f}, "
        f"intent_train={len(tr)}, intent_val={len(va)}, hygiene={len(hyg)}, "
        f"tensors={len(base_sd)}+{len(router_sd)}={len(reloaded)}",
        flush=True,
    )


def ensure_v9b_base(work_dir: pathlib.Path, base_dir: Optional[pathlib.Path]) -> pathlib.Path:
    if base_dir is not None and (base_dir / "config.json").is_file():
        return base_dir
    out = work_dir / "v9b_base"
    if (out / "config.json").is_file() and (out / "vocab.json").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    zip_path = work_dir / "chime-voice-edit-tagger-v0.28.4.zip"
    if not zip_path.is_file():
        print(f"[Download] Fetching {EDIT_TAGGER_V284_URL} ...", flush=True)
        urllib.request.urlretrieve(EDIT_TAGGER_V284_URL, str(zip_path))
    with zipfile.ZipFile(str(zip_path), "r") as zf:
        zf.extractall(str(out))
    # Handle nested directory if zip contained a subfolder
    if not (out / "config.json").is_file():
        for sub in out.rglob("config.json"):
            return sub.parent
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--work-dir", type=str, default="/kaggle/working/chime_v10")
    parser.add_argument("--out-dir", type=str, default="/kaggle/working/chime_v10_out")
    parser.add_argument("--base-dir", type=str, default="")
    parser.add_argument("--eval-intent-jsonl", type=str, default="")
    parser.add_argument("--stage1-steps", type=int, default=350)
    parser.add_argument("--stage2-epochs", type=int, default=18)
    parser.add_argument("--skip-intent", action="store_true", help="Export clean 84-tensor BidirEditTagger without Stage-2 intent_router")
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(0)[0] >= 8
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    use_scaler = device.type == "cuda" and not use_bf16
    print(f"[Device] {device} | amp_dtype={amp_dtype} | grad_scaler={use_scaler}", flush=True)

    work_dir = pathlib.Path(args.work_dir)
    out_dir = pathlib.Path(args.out_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    base_dir = ensure_v9b_base(work_dir, pathlib.Path(args.base_dir) if args.base_dir else None)
    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    tok = ByteBpeTokenizer(base_dir / "vocab.json", base_dir / "merges.txt")

    # Load forbidden held-out eval strings for zero-leakage guarantee
    forbidden_spokens: set[str] = set()
    eval_rows: List[dict] = []
    if args.eval_intent_jsonl and pathlib.Path(args.eval_intent_jsonl).is_file():
        for line in pathlib.Path(args.eval_intent_jsonl).read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                eval_rows.append(row)
                forbidden_spokens.add(row["spoken"].strip())
        print(f"[Gate-0] Loaded {len(eval_rows)} strictly held-out intent eval rows for decontamination.", flush=True)

    # Unpack bit-exact v9b weights
    st_candidates = list(base_dir.glob("*.safetensors"))
    assert st_candidates, f"No .safetensors found in {base_dir}"
    st_path = st_candidates[0]
    print(f"[Load] Unpacking {st_path.name} ...", flush=True)
    raw_sd = load_bitexact_mlx_state_dict(st_path, device)
    base_sd = {k: v for k, v in raw_sd.items() if not k.startswith("repair_router.") and not k.startswith("intent_router.")}
    extra_router_sd = {k: v for k, v in raw_sd.items() if k.startswith("repair_router.")}

    model = BidirEditTaggerV10.from_state_dict_shapes(cfg, base_sd).to(device)
    miss, unexp = model.load_state_dict(base_sd, strict=False)
    assert not miss and not unexp, f"v9b load mismatch: miss={miss}, unexp={unexp}"
    print(f"[Load] Bit-exact v9b loaded ({len(base_sd)} base tensors, {len(extra_router_sd)} existing repair_router tensors).", flush=True)

    # Frozen reference copy for Self-KL anchor (Stage 1)
    ref_model = BidirEditTaggerV10.from_state_dict_shapes(cfg, base_sd).to(device)
    ref_model.load_state_dict(base_sd, strict=True)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    # -----------------------------------------------------------------------
    # Stage 1: Bit-Exact Rust-Aligned Hygiene Graduation (<bos> + atom_pos)
    # -----------------------------------------------------------------------
    bos_id = tok.vocab.get("<|endoftext|>", 0)
    hygiene_samples = build_hygiene_graduation_samples(seed=args.seed)
    print(f"[Stage 1] Training bit-exact hygiene graduation on {len(hygiene_samples)} samples ({args.stage1_steps} steps, bos_id={bos_id})...", flush=True)
    for p in model.parameters():
        p.requires_grad_(False)
    # Unfreeze top layer + final norm + action_head + utt_head; keep punct_head/ent_* locked!
    for p in model.model.layers[-1].parameters():
        p.requires_grad_(True)
    for p in model.model.norm.parameters():
        p.requires_grad_(True)
    for p in model.action_head.parameters():
        p.requires_grad_(True)
    for p in model.utt_head.parameters():
        p.requires_grad_(True)

    # Pre-tokenize hygiene samples matching `crates/voice/src/edit_tagger.rs::encode_input` bit-for-bit:
    # ids = [bos_id] + concat(tok(atom)), action labels ONLY on first token of each atom!
    # CRITICAL: Leave punctuation atoms (except explicitly deleted trailing `,` after `，呃，`)
    # masked to `-100` in `ce_act` so we NEVER fight v9b's `punct_head`-reconstructed convention!
    PUNCT_SET = {"。", "，", "？", "！", "、", "；", "：", ".", ",", "?", "!", ";", ":"}
    rng_ent = random.Random(args.seed + 99)
    dummy_ents = ["A100", "GPU", "Colab", "MLX", "CoreML", "Rust", "Swift", "clade"]
    encoded_hyg: List[Tuple[List[int], List[int], int]] = []
    for atoms, acts, utt_y in hygiene_samples:
        ids_seq: List[int] = [bos_id]
        act_seq: List[int] = [-100]  # <bos> is not an action atom
        for atom, act in zip(atoms, acts):
            a_ids = tok.encode(atom)
            if not a_ids:
                a_ids = [bos_id]
            eff_act = -100 if (atom in PUNCT_SET and act == ACT_KEEP) else act
            for j, tid in enumerate(a_ids):
                ids_seq.append(tid)
                act_seq.append(eff_act if j == 0 else -100)
        # Randomly append `|1:<ent>` matching `edit_tagger.rs::encode_input` so filler deletion works with & without RAG entities!
        if rng_ent.random() < 0.50:
            for e_idx, ent in enumerate(rng_ent.sample(dummy_ents, k=rng_ent.randint(1, 2)), start=1):
                e_toks = tok.encode(f"|{e_idx}:") + tok.encode(ent)
                ids_seq.extend(e_toks)
                act_seq.extend([-100] * len(e_toks))
        if len(ids_seq) > 1 and len(ids_seq) <= MAX_SEQ_LEN:
            encoded_hyg.append((ids_seq, act_seq, utt_y))

    opt1 = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3.5e-5, weight_decay=0.01)
    scaler1 = torch.amp.GradScaler("cuda", enabled=use_scaler)

    model.train()
    bs1 = 16
    for step in range(1, args.stage1_steps + 1):
        batch = [encoded_hyg[random.randrange(len(encoded_hyg))] for _ in range(bs1)]
        max_t = max(len(x[0]) for x in batch)
        ids_t = torch.zeros((bs1, max_t), dtype=torch.long, device=device)
        act_t = torch.full((bs1, max_t), -100, dtype=torch.long, device=device)
        mask_t = torch.zeros((bs1, max_t), dtype=torch.bool, device=device)
        utt_t = torch.tensor([x[2] for x in batch], dtype=torch.long, device=device)
        for bi, (s_ids, s_acts, _) in enumerate(batch):
            L = len(s_ids)
            ids_t[bi, :L] = torch.tensor(s_ids, dtype=torch.long, device=device)
            act_t[bi, :L] = torch.tensor(s_acts, dtype=torch.long, device=device)
            mask_t[bi, :L] = True

        opt1.zero_grad(set_to_none=True)
        with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
            h = model.encode_hidden(ids_t, mask_t)
            act_logits = model.action_head(h)
            punct_logits = model.punct_head(h)
            utt_logits = model.utt_head(h[:, 0, :])
            ce_act = F.cross_entropy(act_logits.reshape(-1, 4), act_t.reshape(-1), ignore_index=-100)
            ce_utt = F.cross_entropy(utt_logits, utt_t)

            # Hinge margin loss on ACT_DEL atoms so (d_lg - k_lg) cleanly clears Metal FILLER_DEL_MIN_MARGIN!
            del_mask = (act_t == ACT_DEL)
            if del_mask.any():
                al_f = act_logits.float()
                margin = al_f[..., 1] - al_f[..., 0]
                del_margin_loss = F.relu(3.0 - margin[del_mask]).mean()
            else:
                del_margin_loss = torch.tensor(0.0, device=device)

            with torch.no_grad():
                h_ref = ref_model.encode_hidden(ids_t, mask_t)
                ref_act_logp = F.log_softmax(ref_model.action_head(h_ref).float(), dim=-1)
                ref_punct_logp = F.log_softmax(ref_model.punct_head(h_ref).float(), dim=-1)
                ref_utt_logp = F.log_softmax(ref_model.utt_head(h_ref[:, 0, :]).float(), dim=-1)
            # Strong Self-KL + hidden anchor on KEEP atoms + punct/utt so v9b never drifts!
            keep_mask = (act_t == ACT_KEEP)
            if keep_mask.any():
                stu_act_logp = F.log_softmax(act_logits.float(), dim=-1)
                kl_act = F.kl_div(stu_act_logp[keep_mask], ref_act_logp[keep_mask], log_target=True, reduction="batchmean")
                stu_punct_logp = F.log_softmax(punct_logits.float(), dim=-1)
                kl_punct = F.kl_div(stu_punct_logp[keep_mask], ref_punct_logp[keep_mask], log_target=True, reduction="batchmean")
                h_anchor = F.mse_loss(h.float()[keep_mask], h_ref.float()[keep_mask])
            else:
                kl_act = torch.tensor(0.0, device=device)
                kl_punct = torch.tensor(0.0, device=device)
                h_anchor = torch.tensor(0.0, device=device)
            kl_utt = F.kl_div(
                F.log_softmax(utt_logits.float(), dim=-1), ref_utt_logp, log_target=True, reduction="batchmean"
            )
            loss = ce_act + 1.5 * del_margin_loss + 1.0 * ce_utt + 3.0 * kl_act + 2.0 * kl_punct + 0.5 * kl_utt + 1.0 * h_anchor

        scaler1.scale(loss).backward()
        scaler1.unscale_(opt1)
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        scaler1.step(opt1)
        scaler1.update()

        if step == 1 or step % 50 == 0 or step == args.stage1_steps:
            print(
                f"  [Stage 1 step {step:3d}/{args.stage1_steps}] loss={loss.item():.4f} "
                f"ce_act={ce_act.item():.4f} kl_act={kl_act.item():.4f} h_anc={h_anchor.item():.4f}",
                flush=True,
            )

    # Bit-exact <bos>-aligned Stage-1 probe check
    model.eval()
    stage1_probes = [
        ("phase two呃还有结果。", ["phase", "two", "呃", "还", "有", "结", "果", "。"], {2}),
        ("H1呃A100现在可用。", ["H1", "呃", "A100", "现", "在", "可", "用", "。"], {1}),
        ("发一版吧，呃，备用。", ["发", "一", "版", "吧", "，", "呃", "，", "备", "用", "。"], {5, 6}),
        ("Actually, this dual-channel architecture is much cleaner.", ["Actually", ",", "this", "dual-channel", "architecture", "is", "much", "cleaner", "."], set()),
        ("No, let's keep the existing wire format.", ["No", ",", "let's", "keep", "the", "existing", "wire", "format", "."], set()),
    ]
    with torch.no_grad():
        for label, atoms, exp_del in stage1_probes:
            ids_seq = [bos_id]
            atom_pos = []
            for atom in atoms:
                atom_pos.append(len(ids_seq))
                a_ids = tok.encode(atom) or [bos_id]
                ids_seq.extend(a_ids)
            t_ids = torch.tensor([ids_seq], dtype=torch.long, device=device)
            t_mask = torch.ones_like(t_ids, dtype=torch.bool)
            h = model.encode_hidden(t_ids, t_mask)
            a_lg = model.action_head(h)[0, atom_pos, :].argmax(-1).tolist()
            u_lg = int(model.utt_head(h[:, 0, :]).argmax(-1).item())
            got_del = {i for i, a in enumerate(a_lg) if a == ACT_DEL}
            ok = (got_del == exp_del) and (u_lg == UTT_APPEND)
            print(f"  [Stage-1 Probe {'PASS' if ok else 'FAIL'}] {label} -> del={sorted(got_del)} exp={sorted(exp_del)} utt={u_lg}", flush=True)

    del ref_model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if args.skip_intent:
        export_sd: Dict[str, torch.Tensor] = {}
        for k, v in model.state_dict().items():
            export_sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        for k, v in extra_router_sd.items():
            export_sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
        out_st = out_dir / "edit_tagger_v10c_bf16.safetensors"
        save_file(export_sd, str(out_st))
        out_cfg = dict(cfg)
        out_cfg["max_seq_len"] = MAX_SEQ_LEN
        out_cfg["version"] = "v10c-hygiene"
        (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
        for fname in ("vocab.json", "merges.txt"):
            if (base_dir / fname).is_file():
                (out_dir / fname).write_bytes((base_dir / fname).read_bytes())
        summary = {
            "elapsed_sec": round(time.perf_counter() - t0, 1),
            "num_tensors": len(export_sd),
            "out_file": str(out_st),
            "out_bytes": out_st.stat().st_size,
        }
        (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"=== COMPLETE (v10c) ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)
        return

    # -----------------------------------------------------------------------
    # Stage 2: Freeze ALL v10 backbone tensors & train 2.25 MB SelectionIntentRouter
    # -----------------------------------------------------------------------
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)

    train_intent, val_intent = build_selection_intent_dataset(forbidden_spokens, seed=args.seed)
    print(f"[Stage 2] Precomputing frozen v10 hidden states (train={len(train_intent)}, val={len(val_intent)})...", flush=True)

    @torch.no_grad()
    def precompute_hidden(items: List[Tuple[str, str, int]]) -> List[Tuple[torch.Tensor, int]]:
        feats: List[Tuple[torch.Tensor, int]] = []
        bs = 32
        for i in range(0, len(items), bs):
            chunk = items[i : i + bs]
            enc = [encode_intent_pair(tok, s, u) for s, u, _ in chunk]
            max_t = max(len(x) for x in enc)
            ids_t = torch.zeros((len(chunk), max_t), dtype=torch.long, device=device)
            mask_t = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            for bi, seq in enumerate(enc):
                ids_t[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=device)
                mask_t[bi, : len(seq)] = True
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                h = model.encode_hidden(ids_t, mask_t)
            for bi, (_, _, lbl) in enumerate(chunk):
                L = len(enc[bi])
                feats.append((h[bi, :L].to(torch.float16).cpu(), lbl))
        return feats

    tr_feats = precompute_hidden(train_intent)
    va_feats = precompute_hidden(val_intent)

    d_in = int(cfg["hidden_size"])
    router = SelectionIntentRouter(d_in=d_in, d_r=256, n_heads=4, n_probes=4, max_pos=MAX_ROUTER_POS).to(device)
    opt2 = torch.optim.AdamW(router.parameters(), lr=2.5e-4, weight_decay=0.05)
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=args.stage2_epochs, eta_min=1e-5)
    scaler2 = torch.amp.GradScaler("cuda", enabled=use_scaler)

    best_val_acc = -1.0
    best_router_sd = None
    bs2 = 32
    for ep in range(1, args.stage2_epochs + 1):
        router.train()
        random.shuffle(tr_feats)
        ep_loss = 0.0
        steps = 0
        for i in range(0, len(tr_feats), bs2):
            chunk = tr_feats[i : i + bs2]
            max_t = max(x[0].shape[0] for x in chunk)
            h_t = torch.zeros((len(chunk), max_t, d_in), dtype=torch.float32, device=device)
            m_t = torch.zeros((len(chunk), max_t), dtype=torch.bool, device=device)
            # Label smoothing (0.04) prevents overconfident FP on out-of-distribution phrasing
            y_t = torch.tensor([0.96 if x[1] == 1 else 0.04 for x in chunk], dtype=torch.float32, device=device)
            for bi, (feat, _) in enumerate(chunk):
                L = feat.shape[0]
                h_t[bi, :L] = feat.to(device=device, dtype=torch.float32)
                m_t[bi, :L] = True
            opt2.zero_grad(set_to_none=True)
            with torch.amp.autocast(device.type, dtype=amp_dtype, enabled=(device.type == "cuda")):
                logits = router(h_t, m_t)
                loss = F.binary_cross_entropy_with_logits(logits.float(), y_t)
            scaler2.scale(loss).backward()
            scaler2.unscale_(opt2)
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            scaler2.step(opt2)
            scaler2.update()
            ep_loss += loss.item()
            steps += 1
        sched2.step()

        # Eval internal val
        router.eval()
        correct = 0
        with torch.no_grad():
            for feat, lbl in va_feats:
                h_t = feat.unsqueeze(0).to(device=device, dtype=torch.float32)
                m_t = torch.ones((1, feat.shape[0]), dtype=torch.bool, device=device)
                prob = torch.sigmoid(router(h_t, m_t).float()).item()
                if (prob >= 0.5) == (lbl == 1):
                    correct += 1
        acc = correct / max(1, len(va_feats))
        if acc >= best_val_acc:
            best_val_acc = acc
            best_router_sd = {k: v.detach().cpu().clone() for k, v in router.state_dict().items()}
        if ep == 1 or ep % 3 == 0 or ep == args.stage2_epochs:
            print(f"  [Stage 2 epoch {ep:2d}/{args.stage2_epochs}] loss={ep_loss / max(1, steps):.4f} val_acc={correct}/{len(va_feats)} ({100*acc:.1f}%)", flush=True)

    assert best_router_sd is not None
    router.load_state_dict(best_router_sd)
    router.eval()

    # Optional blind eval on held-out selection_intent_eval_60.jsonl if mounted
    blind_metrics = {}
    if eval_rows:
        rw_ok = rw_tot = rp_ok = rp_tot = 0
        misses = []
        with torch.no_grad():
            for row in eval_rows:
                ids = encode_intent_pair(tok, row["selected"], row["spoken"])
                ids_t = torch.tensor([ids], dtype=torch.long, device=device)
                m_t = torch.ones((1, len(ids)), dtype=torch.bool, device=device)
                h = model.encode_hidden(ids_t, m_t).float()
                prob = torch.sigmoid(router(h, m_t).float()).item()
                pred = "REWRITE" if prob >= 0.5 else "REPLACE"
                ok = pred == row["expected"]
                if row["expected"] == "REWRITE":
                    rw_tot += 1
                    rw_ok += int(ok)
                else:
                    rp_tot += 1
                    rp_ok += int(ok)
                if not ok:
                    misses.append({"id": row["id"], "exp": row["expected"], "prob": round(prob, 4), "spoken": row["spoken"]})
        blind_metrics = {
            "total": f"{rw_ok + rp_ok}/{rw_tot + rp_tot}",
            "rewrite": f"{rw_ok}/{rw_tot}",
            "replace": f"{rp_ok}/{rp_tot}",
            "misses": misses,
        }
        print(f"[Blind Eval 60] {json.dumps(blind_metrics, ensure_ascii=False)}", flush=True)

    # Export clean BF16 safetensors (84 v10 base + existing repair_router + 18 intent_router)
    export_sd: Dict[str, torch.Tensor] = {}
    for k, v in model.state_dict().items():
        export_sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    for k, v in extra_router_sd.items():
        export_sd[k] = v.detach().to(torch.bfloat16).cpu().contiguous()
    for k, v in best_router_sd.items():
        export_sd[f"intent_router.{k}"] = v.detach().to(torch.bfloat16).cpu().contiguous()

    out_st = out_dir / "edit_tagger_v10_bf16.safetensors"
    save_file(export_sd, str(out_st))

    out_cfg = dict(cfg)
    out_cfg["max_seq_len"] = MAX_SEQ_LEN
    out_cfg["intent_router_threshold"] = 0.5
    out_cfg["intent_router_num_heads"] = 4
    out_cfg["version"] = "v10-intent-hygiene"
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    for fname in ("vocab.json", "merges.txt"):
        if (base_dir / fname).is_file():
            (out_dir / fname).write_bytes((base_dir / fname).read_bytes())

    summary = {
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "val_intent_acc": round(best_val_acc, 4),
        "blind_eval_60": blind_metrics,
        "num_tensors": len(export_sd),
        "out_file": str(out_st),
        "out_bytes": out_st.stat().st_size,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== COMPLETE ===\n{json.dumps(summary, indent=2, ensure_ascii=False)}", flush=True)


if __name__ == "__main__":
    main()
