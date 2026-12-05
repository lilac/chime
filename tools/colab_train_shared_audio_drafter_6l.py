#!/usr/bin/env python3
"""
Chime G2 (Colab A100/G4/H100): Self-Contained Shared-Audio 6-Layer Speculative Draft Decoder
(`d=1024`, 4-bit QAT, Top-16K Shortlist, ~48 MB/token) for 100% Bit-Exact Lossless Speculative
Pass-1 Acceleration of Shipped Golden `Pro 1.7B` (`chime-voice-pro-1.7b-a4e8d4-g64.zip`).

Zero private HF_TOKEN dependencies:
  - Downloads shipped `chime-voice-pro-1.7b-a4e8d4-g64.zip` directly from GitHub Releases (`v0.23.0`)
    for the exact 51,648 pruned vocabulary + dequantized Pro 1.7B weights.
  - Initializes the 6-layer `d=1024` causal decoder from public `Qwen/Qwen3-ASR-0.6B` thinker
    layers `[0, 5, 11, 17, 22, 27]` + single `audio_proj: Linear(2048 -> 1024)` reusing frozen
    Pro 1.7B's `audio_feats` (ZERO second audio encoder compute!).
  - Streams public bilingual audio (`google/fleurs` ZH/EN, `carlot/aishell1`, `openslr/librispeech_asr`),
    strictly holding out FLEURS test clips for exact `Q4_agree_top1` and `tok/verify_K6` eval.
  - Exports strictly in `bfloat16` (NEVER `float16`, avoiding Qwen3-0.6B layer-27 norm overflow).
"""

from __future__ import annotations

import argparse
import collections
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file


VOICE_PRO_ZIP_URL = (
    "https://github.com/tyrchen/chime/releases/download/v0.23.0/"
    "chime-voice-pro-1.7b-a4e8d4-g64.zip"
)


def ste_q4(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    wf = w.float()
    if wf.shape[-1] % group_size != 0:
        return w
    g = wf.reshape(-1, group_size)
    mn = g.amin(dim=-1, keepdim=True)
    mx = g.amax(dim=-1, keepdim=True)
    scale = ((mx - mn) / 15.0).clamp(min=1e-8)
    q = torch.round((g - mn) / scale).clamp(0.0, 15.0)
    dq = (q * scale + mn).reshape(orig_shape).to(w.dtype)
    return w + (dq - w).detach()


class QatLinear(nn.Module):
    def __init__(self, in_f: int, out_f: int, bias: bool = False) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.empty(out_f, in_f))
        self.bias = nn.Parameter(torch.zeros(out_f)) if bias else None
        nn.init.normal_(self.weight, std=0.02)
        self.qat = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = ste_q4(self.weight, 64) if self.qat else self.weight
        return F.linear(x, w.to(x.dtype), self.bias.to(x.dtype) if self.bias is not None else None)


def rms_norm(x: torch.Tensor, w: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    xf = x.float()
    return (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype) * w.to(x.dtype)


def build_rope(max_len: int, head_dim: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (theta ** (torch.arange(0, head_dim, 2, dtype=torch.float32, device=device) / head_dim))
    pos = torch.arange(max_len, dtype=torch.float32, device=device)
    emb = torch.cat([torch.outer(pos, inv), torch.outer(pos, inv)], dim=-1)
    return emb.cos(), emb.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    s = x.shape[2]
    c = cos[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    sn = sin[:s].unsqueeze(0).unsqueeze(0).to(x.dtype)
    h = x.shape[-1] // 2
    return x * c + torch.cat([-x[..., h:], x[..., :h]], dim=-1) * sn


class CausalDraftBlock(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.n_heads, self.n_kv, self.head_dim, self.eps = n_heads, n_kv, head_dim, eps
        self.in_norm = nn.Parameter(torch.ones(d))
        self.q_proj = QatLinear(d, n_heads * head_dim)
        self.k_proj = QatLinear(d, n_kv * head_dim)
        self.v_proj = QatLinear(d, n_kv * head_dim)
        self.o_proj = QatLinear(n_heads * head_dim, d)
        self.q_norm = nn.Parameter(torch.ones(head_dim))
        self.k_norm = nn.Parameter(torch.ones(head_dim))
        self.post_norm = nn.Parameter(torch.ones(d))
        self.gate_proj = QatLinear(d, inter)
        self.up_proj = QatLinear(d, inter)
        self.down_proj = QatLinear(inter, d)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, s, _ = x.shape
        h = rms_norm(x, self.in_norm, self.eps)
        q = self.q_proj(h).view(b, s, self.n_heads, self.head_dim)
        k = self.k_proj(h).view(b, s, self.n_kv, self.head_dim)
        v = self.v_proj(h).view(b, s, self.n_kv, self.head_dim)
        q = apply_rope(rms_norm(q, self.q_norm, self.eps).transpose(1, 2), cos, sin)
        k = apply_rope(rms_norm(k, self.k_norm, self.eps).transpose(1, 2), cos, sin)
        v = v.transpose(1, 2)
        if self.n_heads != self.n_kv:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o_proj(out.transpose(1, 2).contiguous().view(b, s, self.n_heads * self.head_dim))
        m = rms_norm(x, self.post_norm, self.eps)
        return x + self.down_proj(F.silu(self.gate_proj(m)) * self.up_proj(m))


class SharedAudioDraftDecoder(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        audio_in_dim: int,
        d: int,
        inter: int,
        n_layers: int,
        n_heads: int,
        n_kv: int,
        head_dim: int,
        shortlist_size: int,
        eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.d = d
        self.audio_in_dim = audio_in_dim
        self.eps = eps
        self.shortlist_size = shortlist_size
        self.embed_weight = nn.Parameter(torch.empty(vocab_size, d))
        nn.init.normal_(self.embed_weight, std=0.02)
        self.audio_proj = QatLinear(audio_in_dim, d, bias=True)
        self.audio_norm = nn.Parameter(torch.full((d,), 0.025))
        self.layers = nn.ModuleList(
            [CausalDraftBlock(d, inter, n_heads, n_kv, head_dim, eps) for _ in range(n_layers)]
        )
        self.norm_w = nn.Parameter(torch.ones(d))
        self.shortlist_head = QatLinear(d, shortlist_size)
        self.qat = False

    def set_qat(self, on: bool) -> None:
        self.qat = on
        for m in self.modules():
            if isinstance(m, QatLinear):
                m.qat = on

    def forward(
        self,
        input_ids: torch.Tensor,
        teacher_inputs_embeds: torch.Tensor,
        audio_mask: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
    ) -> torch.Tensor:
        ew = ste_q4(self.embed_weight, 64) if self.qat else self.embed_weight
        txt_e = F.embedding(input_ids, ew)
        aud_e = rms_norm(self.audio_proj(teacher_inputs_embeds), self.audio_norm, self.eps)
        x = torch.where(audio_mask.unsqueeze(-1), aud_e.to(txt_e.dtype), txt_e)
        for layer in self.layers:
            x = layer(x, cos, sin)
        h = rms_norm(x, self.norm_w, self.eps)
        return self.shortlist_head(h)

    def export_bundle(self, out_dir: pathlib.Path, shortlist_ids: List[int], meta: dict) -> Tuple[pathlib.Path, pathlib.Path]:
        out_dir.mkdir(parents=True, exist_ok=True)
        sd: Dict[str, torch.Tensor] = {
            "model.embed_tokens.weight": self.embed_weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_proj.weight": self.audio_proj.weight.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_proj.bias": self.audio_proj.bias.detach().to(torch.bfloat16).cpu().contiguous(),
            "audio_norm.weight": self.audio_norm.detach().to(torch.bfloat16).cpu().contiguous(),
            "model.norm.weight": self.norm_w.detach().to(torch.bfloat16).cpu().contiguous(),
            "shortlist_head.weight": self.shortlist_head.weight.detach().to(torch.bfloat16).cpu().contiguous(),
        }
        for i, blk in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = blk.in_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_proj.weight"] = blk.q_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_proj.weight"] = blk.k_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.v_proj.weight"] = blk.v_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.o_proj.weight"] = blk.o_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.q_norm.weight"] = blk.q_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.self_attn.k_norm.weight"] = blk.k_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.post_attention_layernorm.weight"] = blk.post_norm.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.gate_proj.weight"] = blk.gate_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.up_proj.weight"] = blk.up_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
            sd[f"{p}.mlp.down_proj.weight"] = blk.down_proj.weight.detach().to(torch.bfloat16).cpu().contiguous()
        for k, t in sd.items():
            if not torch.isfinite(t).all():
                raise ValueError(f"Non-finite exported tensor: {k}")
        st_path = out_dir / "drafter_bf16.safetensors"
        save_file(sd, str(st_path))
        cfg = {
            "architecture": "shared_audio_drafter_q4_shortlist",
            "vocab_size": int(self.embed_weight.shape[0]),
            "audio_in_dim": self.audio_in_dim,
            "hidden_size": self.d,
            "intermediate_size": int(self.layers[0].gate_proj.weight.shape[0]),
            "num_hidden_layers": len(self.layers),
            "num_attention_heads": self.layers[0].n_heads,
            "num_key_value_heads": self.layers[0].n_kv,
            "head_dim": self.layers[0].head_dim,
            "rms_norm_eps": self.eps,
            "shortlist_size": self.shortlist_size,
            "shortlist_global_ids": shortlist_ids,
            "qat_bits": 4,
            "group_size": 64,
            "export_dtype": "bfloat16",
            **meta,
        }
        cfg_path = out_dir / "drafter_config.json"
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path, cfg_path


def resample_to_16k(arr: np.ndarray, sr: int) -> np.ndarray:
    wav = np.asarray(arr, dtype=np.float32)
    if wav.ndim > 1:
        wav = wav.mean(axis=-1)
    if sr == 16_000:
        return wav
    n_out = max(1, int(round(len(wav) * 16_000 / float(sr))))
    x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False)
    x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
    return np.interp(x_new, x_old, wav).astype(np.float32)


def load_public_bilingual_audio(
    max_fleurs_zh: int = 2000,
    max_fleurs_en: int = 1200,
    max_aishell: int = 2500,
    max_libri: int = 1000,
    eval_zh: int = 40,
    eval_en: int = 24,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    from datasets import load_dataset

    train_items: List[Dict[str, Any]] = []
    eval_items: List[Dict[str, Any]] = []

    def ingest(ds_name: str, cfg: Optional[str], split: str, a_key: str, t_key: str, lang: str, limit: int, dst: List[Dict[str, Any]]) -> None:
        t0 = time.perf_counter()
        added = 0
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True)
            for row in ds:
                a = row[a_key]
                wav = resample_to_16k(a["array"], int(a["sampling_rate"]))
                dur = len(wav) / 16_000.0
                if dur < 1.0 or dur > 14.0:
                    continue
                txt = str(row.get(t_key, "")).strip()
                if not txt:
                    continue
                dst.append({"audio": wav, "raw_text": txt, "lang": lang, "target_raw": f"language {lang}<asr_text>{txt}"})
                added += 1
                if added >= limit:
                    break
        except Exception as exc:
            print(f"[data WARN] {ds_name}/{cfg}/{split}: {exc}", flush=True)
        print(f"[data] {added} clips from {ds_name} ({cfg or 'default'}:{split}) in {time.perf_counter()-t0:.1f}s", flush=True)

    ingest("google/fleurs", "cmn_hans_cn", "test", "audio", "raw_transcription", "Chinese", eval_zh, eval_items)
    ingest("google/fleurs", "en_us", "test", "audio", "raw_transcription", "English", eval_en, eval_items)
    ingest("google/fleurs", "cmn_hans_cn", "train", "audio", "raw_transcription", "Chinese", max_fleurs_zh, train_items)
    ingest("google/fleurs", "en_us", "train", "audio", "raw_transcription", "English", max_fleurs_en, train_items)
    ingest("carlot/aishell1", None, "train", "audio", "transcription", "Chinese", max_aishell, train_items)
    ingest("openslr/librispeech_asr", "clean", "train.100", "audio", "text", "English", max_libri, train_items)
    random.Random(42).shuffle(train_items)
    print(f"[data] total train={len(train_items)} heldout_eval={len(eval_items)}", flush=True)
    return train_items, eval_items


def run_smoke_test() -> None:
    print("[smoke] running Gate-3 Shared-Audio 6L Drafter CPU smoke test...", flush=True)
    drafter = SharedAudioDraftDecoder(
        vocab_size=256,
        audio_in_dim=192,
        d=128,
        inter=256,
        n_layers=2,
        n_heads=4,
        n_kv=2,
        head_dim=32,
        shortlist_size=64,
    )
    drafter.set_qat(True)
    cos, sin = build_rope(64, 32, 1_000_000.0, torch.device("cpu"))
    ids = torch.randint(1, 200, (2, 20))
    t_emb = torch.randn(2, 20, 192)
    a_mask = torch.zeros((2, 20), dtype=torch.bool)
    a_mask[:, 2:10] = True
    with torch.amp.autocast("cpu", dtype=torch.bfloat16):
        lg = drafter(ids, t_emb, a_mask, cos, sin)
    loss = F.cross_entropy(lg.float().reshape(-1, 64), torch.zeros(40, dtype=torch.long))
    assert torch.isfinite(loss).item()
    loss.backward()
    assert drafter.audio_proj.weight.grad is not None
    with tempfile.TemporaryDirectory() as td:
        st_p, cfg_p = drafter.export_bundle(pathlib.Path(td) / "draft", list(range(64)), {"smoke": True})
        loaded = load_file(str(st_p))
        assert loaded["audio_proj.weight"].dtype == torch.bfloat16 and cfg_p.is_file()
    print(f"[smoke] PASS! loss={loss.item():.4f} tensors={len(loaded)}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/work_drafter_6l"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_drafter_6l"))
    ap.add_argument("--steps", type=int, default=1800)
    ap.add_argument("--shortlist-size", type=int, default=16384)
    ap.add_argument("--lr", type=float, default=1.6e-4)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda:0")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Ensure qwen-asr backend is installed
    try:
        from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor
    except ImportError:
        import subprocess
        import sys

        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "qwen-asr", "datasets", "soundfile", "librosa"])
        from qwen_asr.core.transformers_backend import Qwen3ASRForConditionalGeneration, Qwen3ASRProcessor

    from huggingface_hub import snapshot_download

    # 1. Download shipped Pro 1.7B zip to recover exact 51,648 pruned vocab alignment
    pro_zip = args.work_dir / "pro_17b.zip"
    if not pro_zip.is_file():
        print(f"[download] {VOICE_PRO_ZIP_URL}", flush=True)
        urllib.request.urlretrieve(VOICE_PRO_ZIP_URL, pro_zip)
    pro_dir = args.work_dir / "pro_unpacked"
    with zipfile.ZipFile(pro_zip) as zf:
        zf.extractall(pro_dir)
    vcfg_path = next(pro_dir.rglob("voice_config.json"))
    vcfg = json.loads(vcfg_path.read_text("utf-8"))
    pruned_vocab_json = json.loads((vcfg_path.parent / "vocab.json").read_text("utf-8"))
    new_vocab = int(vcfg["text"]["vocab_size"])
    audio_pad_new = int(vcfg["audio_token_id"])
    eos_new = int(vcfg["eos_token_ids"][0])
    im_end_new = int(vcfg["eos_token_ids"][1]) if len(vcfg["eos_token_ids"]) > 1 else eos_new

    p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    p06 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p17), fix_mistral_regex=True)
    tok = proc.tokenizer
    orig_vocab_map = tok.get_vocab()
    orig_vocab = max(len(tok), max(orig_vocab_map.values()) + 1)

    # Map pruned vocab pieces -> original Qwen3-ASR token IDs
    keep_ids = [0] * new_vocab
    for piece, nid in pruned_vocab_json.items():
        if 0 <= int(nid) < new_vocab and piece in orig_vocab_map:
            keep_ids[int(nid)] = int(orig_vocab_map[piece])
    # Ensure special token IDs match exact original IDs
    for sp_tok, nid in (
        ("<|audio_start|>", int(vcfg["audio_start_token_id"])),
        ("<|audio_end|>", int(vcfg["audio_end_token_id"])),
        ("<|audio_pad|>", audio_pad_new),
        ("<|endoftext|>", eos_new),
        ("<|im_end|>", im_end_new),
    ):
        oid = tok.convert_tokens_to_ids(sp_tok)
        if oid is not None and oid >= 0 and 0 <= nid < new_vocab:
            keep_ids[nid] = int(oid)

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab and old_to_new_cpu[oi] < 0:
            old_to_new_cpu[oi] = ni
    keep_ids_gpu = torch.tensor(keep_ids, dtype=torch.long, device=device)
    old_to_new_gpu = old_to_new_cpu.to(device)

    # 2. Load public bilingual audio corpus
    train_spoken, val_spoken = load_public_bilingual_audio()

    def enc_new(text: str) -> List[int]:
        oids = tok.encode(text, add_special_tokens=False)
        return [int(old_to_new_cpu[i]) for i in oids if 0 <= i < orig_vocab and old_to_new_cpu[i] >= 0]

    # 3. Build empirical Top-16K shortlist
    freq: collections.Counter[int] = collections.Counter()
    for it in train_spoken:
        for nid in enc_new(it["target_raw"]):
            freq[nid] += 1
    mandatory = [eos_new, im_end_new]
    for s in ("，", "。", "？", "！", "、", "：", "；", ",", ".", "?", " ", "<asr_text>", "language", "Chinese", "English"):
        mandatory.extend(enc_new(s))
    shortlist_ids: List[int] = []
    seen = set()
    for tid in mandatory + [t for t, _ in freq.most_common(args.shortlist_size * 2)]:
        if 0 <= tid < new_vocab and tid not in seen:
            seen.add(tid)
            shortlist_ids.append(tid)
        if len(shortlist_ids) >= args.shortlist_size:
            break
    tid_fill = 0
    while len(shortlist_ids) < args.shortlist_size:
        if tid_fill not in seen:
            seen.add(tid_fill)
            shortlist_ids.append(tid_fill)
        tid_fill += 1
    cov_pct = 100.0 * sum(c for t, c in freq.items() if t in seen) / max(1, sum(freq.values()))
    print(f"[shortlist] size={len(shortlist_ids)} spoken_coverage={cov_pct:.2f}%", flush=True)

    # 4. Load frozen Qwen3-ASR-1.7B teacher aligned to pruned 51,648 vocab
    backbone = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
    ew_init = backbone.thinker.model.embed_tokens.weight.detach()
    pw_init = ew_init.index_select(0, keep_ids_gpu).clone()
    ne = nn.Embedding(new_vocab, pw_init.shape[1], device=device, dtype=torch.bfloat16)
    ne.weight = nn.Parameter(pw_init)
    backbone.thinker.model.embed_tokens = ne
    backbone.thinker.lm_head = nn.Linear(pw_init.shape[1], new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    backbone.thinker.lm_head.weight = backbone.thinker.model.embed_tokens.weight
    backbone.thinker.config.text_config.vocab_size = new_vocab
    backbone.thinker.config.audio_token_id = audio_pad_new
    backbone.thinker.config.audio_start_token_id = int(vcfg["audio_start_token_id"])
    backbone.thinker.config.audio_end_token_id = int(vcfg["audio_end_token_id"])
    backbone.eval()
    for p in backbone.parameters():
        p.requires_grad_(False)

    # 5. Warm-start 6L `d=1024` drafter from `Qwen/Qwen3-ASR-0.6B` layers [0, 5, 11, 17, 22, 27]
    src06 = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.float32)
    tcfg06 = src06.thinker.config.text_config
    sel_layers = [0, 5, 11, 17, 22, 27]
    drafter = SharedAudioDraftDecoder(
        vocab_size=new_vocab,
        audio_in_dim=int(backbone.thinker.config.text_config.hidden_size),
        d=int(tcfg06.hidden_size),
        inter=int(tcfg06.intermediate_size),
        n_layers=len(sel_layers),
        n_heads=int(tcfg06.num_attention_heads),
        n_kv=int(tcfg06.num_key_value_heads),
        head_dim=int(tcfg06.head_dim),
        shortlist_size=len(shortlist_ids),
    ).to(device)
    sl_ids_gpu = torch.tensor(shortlist_ids, dtype=torch.long, device=device)
    with torch.no_grad():
        e06 = src06.thinker.model.embed_tokens.weight.detach().to(device)
        e06_pruned = e06.index_select(0, keep_ids_gpu)
        drafter.embed_weight.copy_(e06_pruned)
        drafter.shortlist_head.weight.copy_(e06_pruned.index_select(0, sl_ids_gpu))
        drafter.norm_w.copy_(src06.thinker.model.norm.weight.detach().to(device))
        for dst_i, src_i in enumerate(sel_layers):
            sl = src06.thinker.model.layers[src_i]
            dl = drafter.layers[dst_i]
            dl.in_norm.copy_(sl.input_layernorm.weight.detach().to(device))
            dl.q_proj.weight.copy_(sl.self_attn.q_proj.weight.detach().to(device))
            dl.k_proj.weight.copy_(sl.self_attn.k_proj.weight.detach().to(device))
            dl.v_proj.weight.copy_(sl.self_attn.v_proj.weight.detach().to(device))
            dl.o_proj.weight.copy_(sl.self_attn.o_proj.weight.detach().to(device))
            dl.q_norm.copy_(sl.self_attn.q_norm.weight.detach().to(device))
            dl.k_norm.copy_(sl.self_attn.k_norm.weight.detach().to(device))
            dl.post_norm.copy_(sl.post_attention_layernorm.weight.detach().to(device))
            dl.gate_proj.weight.copy_(sl.mlp.gate_proj.weight.detach().to(device))
            dl.up_proj.weight.copy_(sl.mlp.up_proj.weight.detach().to(device))
            dl.down_proj.weight.copy_(sl.mlp.down_proj.weight.detach().to(device))
    del src06
    gc.collect()
    torch.cuda.empty_cache()

    global_to_sl = torch.full((new_vocab,), -1, dtype=torch.long, device=device)
    global_to_sl[sl_ids_gpu] = torch.arange(len(shortlist_ids), dtype=torch.long, device=device)
    cos_d, sin_d = build_rope(1024, int(tcfg06.head_dim), 1_000_000.0, device)

    def build_prompt_text(response: str) -> str:
        msgs = [
            {"role": "system", "content": ""},
            {"role": "user", "content": [{"type": "audio", "audio": ""}]},
            {"role": "assistant", "content": response},
        ]
        return proc.apply_chat_template(msgs, add_generation_prompt=False, tokenize=False)

    @torch.no_grad()
    def eval_heldout(qat_on: bool = True) -> Tuple[float, float, float]:
        drafter.eval()
        drafter.set_qat(qat_on)
        agree = total = in_sl = 0
        expected_block_sum = 0.0
        n_utt = 0
        for it in val_spoken:
            txt = build_prompt_text(it["target_raw"])
            bi = proc(text=[txt], audio=[it["audio"]], return_tensors="pt", padding=True)
            oids = bi["input_ids"].to(device)
            am = bi["attention_mask"].to(device)
            mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
            s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
            im_s = (oids[0] == 151644).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[0].sum().item())
            if end - cut < 4 or end > 512:
                continue
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = backbone.thinker(
                    input_ids=s_ids[:, :end],
                    attention_mask=am[:, :end],
                    input_features=bi["input_features"].to(device=device, dtype=torch.bfloat16),
                    feature_attention_mask=bi["feature_attention_mask"].to(device),
                    output_hidden_states=True,
                    use_cache=False,
                )
                d_lg = drafter(s_ids[:, :end], out.hidden_states[0], s_ids[:, :end] == audio_pad_new, cos_d, sin_d)
            t_top = out.logits[0, cut - 1 : end - 1, :].argmax(-1)
            d_top_global = sl_ids_gpu[d_lg[0, cut - 1 : end - 1, :].argmax(-1)]
            n_t = int(t_top.numel())
            total += n_t
            in_sl += int((global_to_sl[t_top] >= 0).sum().item())
            m = (d_top_global == t_top).float()
            agree += int(m.sum().item())
            p = float(m.mean().item())
            expected_block_sum += sum(p ** k for k in range(7))  # K=6 expected tokens/verify
            n_utt += 1
        drafter.train()
        return 100.0 * agree / max(1, total), 100.0 * in_sl / max(1, total), expected_block_sum / max(1, n_utt)

    opt = torch.optim.AdamW(
        [
            {"params": list(drafter.audio_proj.parameters()) + [drafter.audio_norm], "lr": args.lr * 2.0},
            {
                "params": [
                    p
                    for n, p in drafter.named_parameters()
                    if not n.startswith("audio_proj") and n != "audio_norm"
                ],
                "lr": args.lr,
            },
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )

    qat_start = int(args.steps * 0.60)
    best_agree = -1.0
    t1 = time.perf_counter()
    drafter.train()

    for step in range(1, args.steps + 1):
        in_qat = step >= qat_start
        drafter.set_qat(in_qat)
        if step <= 100:
            lr_mult = step / 100.0
        else:
            prog = (step - 100) / max(1, args.steps - 100)
            lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = args.lr * 2.0 * lr_mult
        opt.param_groups[1]["lr"] = args.lr * lr_mult
        opt.zero_grad(set_to_none=True)

        sub = [train_spoken[rng.randrange(len(train_spoken))] for _ in range(4)]
        texts = [build_prompt_text(it["target_raw"]) for it in sub]
        wavs = [it["audio"] for it in sub]
        bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        oids = bi["input_ids"].to(device)
        am = bi["attention_mask"].to(device)
        mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = backbone.thinker(
                input_ids=s_ids,
                attention_mask=am,
                input_features=bi["input_features"].to(device=device, dtype=torch.bfloat16),
                feature_attention_mask=bi["feature_attention_mask"].to(device),
                output_hidden_states=True,
                use_cache=False,
            )
            t_in = out.hidden_states[0]
            t_lg = out.logits

        loss_sum = torch.tensor(0.0, device=device)
        used = 0
        for ri in range(oids.shape[0]):
            im_s = (oids[ri] == 151644).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end - cut < 4 or end > 512:
                continue
            r_ids = s_ids[ri : ri + 1, :end]
            r_tin = t_in[ri : ri + 1, :end, :]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                d_lg = drafter(r_ids, r_tin, r_ids == audio_pad_new, cos_d, sin_d)
            s_pred = d_lg[0, cut - 1 : end - 1, :].float()
            t_slice = t_lg[ri, cut - 1 : end - 1, :]
            t_sl = t_slice[:, sl_ids_gpu].float()
            t_top_sl = global_to_sl[t_slice.argmax(-1)]
            valid_m = t_top_sl >= 0
            if not valid_m.any():
                continue
            temp = 1.5
            kl = F.kl_div(
                F.log_softmax(s_pred[valid_m] / temp, dim=-1),
                F.softmax(t_sl[valid_m] / temp, dim=-1),
                reduction="batchmean",
            ) * (temp * temp)
            ce = F.cross_entropy(s_pred[valid_m], t_top_sl[valid_m])
            loss_sum = loss_sum + (0.65 * kl + 0.35 * ce)
            used += 1

        if used > 0:
            loss = loss_sum / used
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
            loss.backward()
            torch.nn.utils.clip_grad_norm_(drafter.parameters(), 1.0)
            opt.step()

        if step <= 5 or step % 150 == 0 or step == args.steps:
            print(
                f"[Drafter-6L {step:4d}/{args.steps}] {'QAT4' if in_qat else 'BF16'} "
                f"loss={loss_sum.item()/max(1,used):.3f} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )

        if step % 450 == 0 or step == args.steps:
            agree_pct, sl_cov, tok_per_pass = eval_heldout(qat_on=True)
            print(
                f"[EVAL step {step}] Q4_agree_top1={agree_pct:.2f}% sl_cov={sl_cov:.1f}% "
                f"tok/verify_K6={tok_per_pass:.2f}",
                flush=True,
            )
            if agree_pct >= best_agree and (in_qat or step == args.steps):
                best_agree = agree_pct
                drafter.export_bundle(
                    args.out_dir,
                    shortlist_ids,
                    {
                        "selected_layers": sel_layers,
                        "heldout_q4_agree_top1_pct": round(agree_pct, 2),
                        "heldout_tok_per_verify_k6": round(tok_per_pass, 2),
                        "shortlist_spoken_coverage_pct": round(cov_pct, 2),
                    },
                )

    print(
        f"COLAB_SHARED_AUDIO_DRAFTER_6L_DONE best_q4_agree={best_agree:.2f}% elapsed={time.perf_counter()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
