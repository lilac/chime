#!/usr/bin/env python3
"""
Chime G1-A (Local Apple M5 Pro 64GB MLX GPU, 0 CU): `BI-12L SOUP-50 -> BI-16L` Zero-Init Depth
Up-Scaling (`num_hidden_layers: 12 -> 16`, ~180 MB MLX e8/l4) distilled online from
`mlx-community/Qwen3-8B-Base-bf16` (quantized in-memory to 4-bit for blazing 4x Metal throughput)
with exact Canonical BPE, 4-bit/8-bit STE QAT, SNLM `logZ=12.521881` lock, frozen `SOUP-50`
Self-KL anchor, and 4.0x `{的,地,得}` confusable homophone subspace KL.

Exports BOTH clean FP16 AND ready-to-benchmark native MLX quantized (`embed_bits=8`, `layer_bits=4`,
`group_size=64`) bundles (`soup40_q4`, `soup65_q4`, `final_q4`) directly runnable with
`chime bench --neural <dir> --route-a`.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import shutil
import sys
import tempfile
import time
from typing import Dict, List, Optional, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file as st_save_np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from train_ios_micro_10l_dus_mlx import (  # noqa: E402
    DE_PARTICLES,
    HIGH_IMPACT_CONFUSABLES,
    HOMOPHONE_PROBES,
    load_bilingual_tech_passages,
    load_eval_blocklist,
    load_or_stream_clean_passages,
)
from train_personal_lora_local import (  # noqa: E402
    CanonicalCompactVocab,
    FrozenBi12LBase,
    forward_bi12l,
)


SNLM_C_DEFAULT = 12.521881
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


def ste_affine_quant_mx(w: mx.array, bits: int = 4, group_size: int = 64) -> mx.array:
    if w.ndim < 2 or w.shape[-1] % group_size != 0:
        return w
    orig_shape = w.shape
    wf = w.astype(mx.float32).reshape(-1, group_size)
    w_min = mx.min(wf, axis=-1, keepdims=True)
    w_max = mx.max(wf, axis=-1, keepdims=True)
    qmax = float((1 << bits) - 1)
    scale = mx.maximum((w_max - w_min) / qmax, 1e-6)
    q = mx.clip(mx.round((wf - w_min) / scale), 0.0, qmax)
    w_deq = (q * scale + w_min).reshape(orig_shape).astype(w.dtype)
    return w + mx.stop_gradient(w_deq - w)


def dequantize_bi12_safetensors(model_dir: pathlib.Path, group_size: int = 64) -> Dict[str, np.ndarray]:
    raw = mx.load(str(model_dir / "model.safetensors"))
    keys = set(raw.keys())
    handled: set[str] = set()
    sd: Dict[str, np.ndarray] = {}
    for k in sorted(keys):
        if not k.endswith(".scales"):
            continue
        pfx = k[: -len(".scales")]
        wk, sk, bk = f"{pfx}.weight", f"{pfx}.scales", f"{pfx}.biases"
        w = raw[wk]
        s = raw[sk]
        b = raw[bk]
        k_dim = int(s.shape[1]) * group_size
        bits = (int(w.shape[1]) * 32) // k_dim
        deq = mx.dequantize(w, s, b, group_size=group_size, bits=bits).astype(mx.float32)
        mx.eval(deq)
        sd[wk] = np.array(deq, dtype=np.float32)
        handled.update((wk, sk, bk))
    for k in sorted(keys - handled):
        arr = raw[k].astype(mx.float32)
        mx.eval(arr)
        sd[k] = np.array(arr, dtype=np.float32)
    return sd


class Qwen3CompactLayerMlx(nn.Module):
    def __init__(self, d: int, inter: int, n_heads: int, n_kv: int, head_dim: int, eps: float, rope_theta: float) -> None:
        super().__init__()
        self.n_heads = n_heads
        self.n_kv = n_kv
        self.head_dim = head_dim
        self.eps = eps
        self.rope_theta = rope_theta
        self.input_layernorm_w = mx.ones((d,), dtype=mx.float32)
        self.q_proj_w = mx.zeros((n_heads * head_dim, d), dtype=mx.float32)
        self.k_proj_w = mx.zeros((n_kv * head_dim, d), dtype=mx.float32)
        self.v_proj_w = mx.zeros((n_kv * head_dim, d), dtype=mx.float32)
        self.o_proj_w = mx.zeros((d, n_heads * head_dim), dtype=mx.float32)
        self.q_norm_w = mx.ones((head_dim,), dtype=mx.float32)
        self.k_norm_w = mx.ones((head_dim,), dtype=mx.float32)
        self.post_layernorm_w = mx.ones((d,), dtype=mx.float32)
        self.gate_proj_w = mx.zeros((inter, d), dtype=mx.float32)
        self.up_proj_w = mx.zeros((inter, d), dtype=mx.float32)
        self.down_proj_w = mx.zeros((d, inter), dtype=mx.float32)

    def _lin(self, x: mx.array, w: mx.array, qat: bool) -> mx.array:
        ww = ste_affine_quant_mx(w, bits=4, group_size=64) if qat else w
        return mx.matmul(x, ww.astype(x.dtype).T)

    def __call__(self, x: mx.array, mask: mx.array, qat: bool) -> mx.array:
        b, s, _ = x.shape
        h = mx.fast.rms_norm(x, self.input_layernorm_w.astype(x.dtype), self.eps)
        q = self._lin(h, self.q_proj_w, qat).reshape(b, s, self.n_heads, self.head_dim)
        k = self._lin(h, self.k_proj_w, qat).reshape(b, s, self.n_kv, self.head_dim)
        v = self._lin(h, self.v_proj_w, qat).reshape(b, s, self.n_kv, self.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rms_norm(q, self.q_norm_w.astype(x.dtype), self.eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k, self.k_norm_w.astype(x.dtype), self.eps).transpose(0, 2, 1, 3)
        q = mx.fast.rope(q, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, self.head_dim, traditional=False, base=self.rope_theta, scale=1.0, offset=0)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=1.0 / math.sqrt(self.head_dim), mask=mask)
        attn_flat = attn.transpose(0, 2, 1, 3).reshape(b, s, self.n_heads * self.head_dim)
        x = x + self._lin(attn_flat, self.o_proj_w, qat)

        xm = mx.fast.rms_norm(x, self.post_layernorm_w.astype(x.dtype), self.eps)
        gate = self._lin(xm, self.gate_proj_w, qat)
        up = self._lin(xm, self.up_proj_w, qat)
        return x + self._lin(nn.silu(gate) * up, self.down_proj_w, qat)


class Qwen3CompactBi16Mlx(nn.Module):
    def __init__(self, cfg: dict, num_layers: int = 16) -> None:
        super().__init__()
        self.cfg = dict(cfg)
        self.cfg["num_hidden_layers"] = num_layers
        self.vocab_size = int(cfg["vocab_size"])
        self.d = int(cfg["hidden_size"])
        self.inter = int(cfg["intermediate_size"])
        self.n_heads = int(cfg["num_attention_heads"])
        self.n_kv = int(cfg["num_key_value_heads"])
        self.head_dim = int(cfg["head_dim"])
        self.eps = float(cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(cfg.get("rope_theta", 1_000_000.0))

        self.embed_tokens_w = mx.zeros((self.vocab_size, self.d), dtype=mx.float32)
        self.layers = [
            Qwen3CompactLayerMlx(self.d, self.inter, self.n_heads, self.n_kv, self.head_dim, self.eps, self.rope_theta)
            for _ in range(num_layers)
        ]
        self.norm_w = mx.ones((self.d,), dtype=mx.float32)

    def __call__(self, input_ids: mx.array, qat: bool = True) -> mx.array:
        _, s = input_ids.shape
        ew = ste_affine_quant_mx(self.embed_tokens_w, bits=8, group_size=64) if qat else self.embed_tokens_w
        ew16 = ew.astype(mx.float16)
        x = ew16[input_ids]
        mask = nn.MultiHeadAttention.create_additive_causal_mask(s).astype(mx.float16)
        for lyr in self.layers:
            x = lyr(x, mask, qat=qat)
        h = mx.fast.rms_norm(x, self.norm_w.astype(x.dtype), self.eps)
        return mx.matmul(h, ew16.T).astype(mx.float32)

    def init_from_bi12_np(self, sd12: Dict[str, np.ndarray], dus_to_16: bool = True) -> List[int]:
        self.embed_tokens_w = mx.array(sd12["model.embed_tokens.weight"])
        self.norm_w = mx.array(sd12["model.norm.weight"])
        mapping = DUS_12_TO_16_MAP if dus_to_16 else tuple((i, False) for i in range(12))
        new_idxs: List[int] = []
        for dst_i, (src_i, is_new) in enumerate(mapping):
            if is_new:
                new_idxs.append(dst_i)
            p = f"model.layers.{src_i}"
            lyr = self.layers[dst_i]
            lyr.input_layernorm_w = mx.array(sd12[f"{p}.input_layernorm.weight"])
            lyr.q_proj_w = mx.array(sd12[f"{p}.self_attn.q_proj.weight"])
            lyr.k_proj_w = mx.array(sd12[f"{p}.self_attn.k_proj.weight"])
            lyr.v_proj_w = mx.array(sd12[f"{p}.self_attn.v_proj.weight"])
            lyr.q_norm_w = mx.array(sd12[f"{p}.self_attn.q_norm.weight"])
            lyr.k_norm_w = mx.array(sd12[f"{p}.self_attn.k_norm.weight"])
            lyr.post_layernorm_w = mx.array(sd12[f"{p}.post_attention_layernorm.weight"])
            lyr.gate_proj_w = mx.array(sd12[f"{p}.mlp.gate_proj.weight"])
            lyr.up_proj_w = mx.array(sd12[f"{p}.mlp.up_proj.weight"])
            if is_new:
                lyr.o_proj_w = mx.zeros_like(mx.array(sd12[f"{p}.self_attn.o_proj.weight"]))
                lyr.down_proj_w = mx.zeros_like(mx.array(sd12[f"{p}.mlp.down_proj.weight"]))
            else:
                lyr.o_proj_w = mx.array(sd12[f"{p}.self_attn.o_proj.weight"])
                lyr.down_proj_w = mx.array(sd12[f"{p}.mlp.down_proj.weight"])
        mx.eval(self.parameters())
        return new_idxs

    def to_fp32_dict(self) -> Dict[str, np.ndarray]:
        sd: Dict[str, np.ndarray] = {
            "model.embed_tokens.weight": np.array(self.embed_tokens_w, dtype=np.float32),
            "model.norm.weight": np.array(self.norm_w, dtype=np.float32),
        }
        for i, lyr in enumerate(self.layers):
            p = f"model.layers.{i}"
            sd[f"{p}.input_layernorm.weight"] = np.array(lyr.input_layernorm_w, dtype=np.float32)
            sd[f"{p}.self_attn.q_proj.weight"] = np.array(lyr.q_proj_w, dtype=np.float32)
            sd[f"{p}.self_attn.k_proj.weight"] = np.array(lyr.k_proj_w, dtype=np.float32)
            sd[f"{p}.self_attn.v_proj.weight"] = np.array(lyr.v_proj_w, dtype=np.float32)
            sd[f"{p}.self_attn.o_proj.weight"] = np.array(lyr.o_proj_w, dtype=np.float32)
            sd[f"{p}.self_attn.q_norm.weight"] = np.array(lyr.q_norm_w, dtype=np.float32)
            sd[f"{p}.self_attn.k_norm.weight"] = np.array(lyr.k_norm_w, dtype=np.float32)
            sd[f"{p}.post_attention_layernorm.weight"] = np.array(lyr.post_layernorm_w, dtype=np.float32)
            sd[f"{p}.mlp.gate_proj.weight"] = np.array(lyr.gate_proj_w, dtype=np.float32)
            sd[f"{p}.mlp.up_proj.weight"] = np.array(lyr.up_proj_w, dtype=np.float32)
            sd[f"{p}.mlp.down_proj.weight"] = np.array(lyr.down_proj_w, dtype=np.float32)
        return sd


def export_mlx_e8l4_bundle(
    fp32_sd: Dict[str, np.ndarray],
    base_dir: pathlib.Path,
    out_dir: pathlib.Path,
    cfg: dict,
    meta: dict,
) -> pathlib.Path:
    """Quantizes FP32 state dict directly into production MLX e8/l4 format runnable by `chime bench`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    q_tensors: Dict[str, mx.array] = {}
    for k, arr in fp32_sd.items():
        if not np.isfinite(arr).all():
            raise ValueError(f"Non-finite weight in {k}")
        if k == "model.embed_tokens.weight":
            w, s, b = mx.quantize(mx.array(arr, dtype=mx.float16), group_size=64, bits=8)
            q_tensors[k] = w
            q_tensors["model.embed_tokens.scales"] = s.astype(mx.float16)
            q_tensors["model.embed_tokens.biases"] = b.astype(mx.float16)
        elif k.endswith("_proj.weight"):
            pfx = k[: -len(".weight")]
            w, s, b = mx.quantize(mx.array(arr, dtype=mx.float16), group_size=64, bits=4)
            q_tensors[k] = w
            q_tensors[f"{pfx}.scales"] = s.astype(mx.float16)
            q_tensors[f"{pfx}.biases"] = b.astype(mx.float16)
        else:
            q_tensors[k] = mx.array(arr, dtype=mx.float16)
    mx.eval(*q_tensors.values())
    st_path = out_dir / "model.safetensors"
    mx.save_safetensors(str(st_path), q_tensors)

    out_cfg = dict(cfg)
    out_cfg["num_hidden_layers"] = 16
    out_cfg["snlm_log_z"] = SNLM_C_DEFAULT
    out_cfg["quantization"] = {"bits": 4, "group_size": 64, "embed_bits": 8}
    out_cfg["bi16l_dus_meta"] = meta
    (out_dir / "config.json").write_text(json.dumps(out_cfg, indent=2) + "\n", encoding="utf-8")

    for sidecar in ("vocab.json", "token_pinyin.json", "lora_router_head_fp16.safetensors", "smart_punct_head_fp16.safetensors"):
        src = base_dir / sidecar
        if src.is_file():
            shutil.copy2(src, out_dir / sidecar)
    size_mb = st_path.stat().st_size / (1024 * 1024)
    print(f"[export] {out_dir} ({len(q_tensors)} tensors, {size_mb:.1f} MB e8/l4)", flush=True)
    return st_path


def pack_canonical_blocks(passages: Sequence[str], vocab: CanonicalCompactVocab, seq_len: int = 64, max_blocks: int = 80_000) -> np.ndarray:
    buf: List[int] = [0]
    blocks: List[List[int]] = []
    sep = vocab.pieces.get("。", 0)
    for text in passages:
        ids = vocab.encode(text)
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
    arr = np.asarray(blocks, dtype=np.int32)
    print(f"[pack] blocks={arr.shape} (Canonical BPE)", flush=True)
    return arr


def build_confusable_table_36k(vocab_list: Sequence[str], max_k: int = 8) -> Tuple[mx.array, mx.array, mx.array]:
    v = len(vocab_list)
    t2i = {t: i for i, t in enumerate(vocab_list)}
    g_ids = np.zeros((v, max_k), dtype=np.int32)
    g_mask = np.zeros((v, max_k), dtype=np.float32)
    g_weight = np.zeros(v, dtype=np.float32)
    for grp in HIGH_IMPACT_CONFUSABLES:
        ids = [t2i[c] for c in grp if c in t2i]
        if len(ids) < 2:
            continue
        w = 4.0 if grp == DE_PARTICLES else 2.2
        for tid in ids:
            for j, cand in enumerate(ids[:max_k]):
                g_ids[tid, j] = cand
                g_mask[tid, j] = 1.0
            g_weight[tid] = w
    return mx.array(g_ids), mx.array(g_mask), mx.array(g_weight)


def run_smoke_test(base_dir: pathlib.Path) -> None:
    print("[smoke] running Gate-3 Apple M5 Pro MLX BI-12L -> BI-16L Zero-Init DUS exactness check...", flush=True)
    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    sd12 = dequantize_bi12_safetensors(base_dir)
    m12 = Qwen3CompactBi16Mlx(cfg, num_layers=12)
    m12.init_from_bi12_np(sd12, dus_to_16=False)
    m16 = Qwen3CompactBi16Mlx(cfg, num_layers=16)
    new_idxs = m16.init_from_bi12_np(sd12, dus_to_16=True)
    assert new_idxs == [3, 7, 11, 14]

    ids = mx.array([[0, 10, 20, 30, 40, 50]], dtype=mx.int32)
    lg12 = m12(ids, qat=True)
    lg16 = m16(ids, qat=True)
    mx.eval(lg12, lg16)
    diff = float(mx.max(mx.abs(lg16 - lg12)).item())
    assert diff < 1e-4, f"Step-0 Identity Theorem failed: max_diff={diff}"
    print(f"[smoke] Step-0 Identity Theorem PASS! (max_abs_diff={diff:.8f}, new_layers={new_idxs})", flush=True)

    with tempfile.TemporaryDirectory() as td:
        p = export_mlx_e8l4_bundle(m16.to_fp32_dict(), base_dir, pathlib.Path(td) / "bi16_q4", cfg, {"smoke": True})
        assert p.is_file()
    print("[smoke] MLX e8/l4 export PASS!", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-dir", type=pathlib.Path, default=pathlib.Path("dist/base_neural"))
    ap.add_argument("--teacher-model", type=str, default="mlx-community/Qwen3-8B-Base-bf16")
    ap.add_argument("--corpus-cache", type=pathlib.Path, default=pathlib.Path("/tmp/chime_mlx_corpus_cache/clean_zh_24m.txt"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/bi16l_dus_mlx"))
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--lr-new", type=float, default=2.5e-4)
    ap.add_argument("--lr-base", type=float, default=2.0e-5)
    ap.add_argument("--anchor-kl", type=float, default=0.35)
    ap.add_argument("--hom-weight", type=float, default=2.20)
    ap.add_argument("--snlm-weight", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args.base_dir)
        return

    t0 = time.perf_counter()
    print(f"[init] MLX device={mx.default_device()} teacher={args.teacher_model} steps={args.steps}", flush=True)
    cfg = json.loads((args.base_dir / "config.json").read_text("utf-8"))
    vocab36 = json.loads((args.base_dir / "vocab.json").read_text("utf-8"))
    vocab = CanonicalCompactVocab(vocab36)

    # 1. Load frozen 4-bit BI-12L SOUP-50 anchor + Zero-Init DUS BI-16L student
    anchor12 = FrozenBi12LBase(args.base_dir)
    sd12 = dequantize_bi12_safetensors(args.base_dir)
    student16 = Qwen3CompactBi16Mlx(cfg, num_layers=16)
    new_layer_idxs = student16.init_from_bi12_np(sd12, dus_to_16=True)
    step0_16_np = student16.to_fp32_dict()
    del sd12

    # 2. Load Qwen3-8B-Base teacher via mlx_lm and quantize in-memory to 4-bit (~4.8 GB) for 4x speed!
    from mlx_lm import load as mlx_lm_load

    print(f"[teacher] loading {args.teacher_model}...", flush=True)
    teacher, t_tok = mlx_lm_load(args.teacher_model)
    nn.quantize(teacher, group_size=64, bits=4)
    teacher.freeze()
    mx.eval(teacher.parameters())
    print("[teacher] quantized in-memory to 4-bit Group-64 and frozen!", flush=True)

    # Build 36K -> teacher vocab 1-to-1 alignment
    s2t_np = np.full(len(vocab36), -1, dtype=np.int32)
    eos_t = int(getattr(t_tok, "eos_token_id", None) or 151643)
    s2t_np[0] = eos_t
    matched = 1
    for i in range(2, len(vocab36)):
        tids = t_tok.encode(vocab36[i], add_special_tokens=False)
        if len(tids) == 1:
            s2t_np[i] = int(tids[0])
            matched += 1
    valid_v_np = (s2t_np >= 0).astype(np.float32)
    s2t_safe_mx = mx.array(np.maximum(s2t_np, 0), dtype=mx.int32)
    valid_v_mx = mx.array(valid_v_np, dtype=mx.float32)
    print(f"[align] {matched}/{len(vocab36)} ({100.0*matched/len(vocab36):.1f}%) 1-to-1 aligned to {args.teacher_model}", flush=True)

    # 3. Reuse cached zero-contamination corpus + bilingual tech passages
    blocked = load_eval_blocklist([
        pathlib.Path("benchmarks/test_holdout.tsv"),
        pathlib.Path("benchmarks/v27_stress_1000.tsv"),
        pathlib.Path("/tmp/user_typing_bench_1000.tsv"),
        pathlib.Path("/tmp/chime_personal_bench/personal_holdout.tsv"),
    ])
    passages = load_or_stream_clean_passages(args.corpus_cache, target_chars=24_000_000, blocked=blocked)
    tech_passages = load_bilingual_tech_passages(blocked)
    packed_gen = pack_canonical_blocks(passages, vocab, seq_len=64, max_blocks=50_000)
    val_blocks = packed_gen[:192]
    train_gen = packed_gen[192:]
    if tech_passages:
        tech_b = pack_canonical_blocks(tech_passages, vocab, seq_len=64, max_blocks=4_000)
        reps = max(1, min(14, int(0.10 * len(train_gen)) // max(1, len(tech_b))))
        train_blocks = np.concatenate([train_gen] + [tech_b] * reps, axis=0)
        print(f"[mix] train_gen={len(train_gen)} + tech={len(tech_b)*reps}", flush=True)
    else:
        train_blocks = train_gen

    g_ids, g_mask, g_weight = build_confusable_table_36k(vocab36, max_k=8)

    def eval_student16() -> Tuple[float, float]:
        tot_nll = 0.0
        tot_tok = 0
        tot_lz = 0.0
        nb = 0
        for i in range(0, len(val_blocks), 16):
            b = mx.array(val_blocks[i : i + 16], dtype=mx.int32)
            lg = student16(b[:, :-1], qat=True)
            tgt = b[:, 1:]
            lz = mx.logsumexp(lg, axis=-1)
            nll = (lz - mx.take_along_axis(lg, tgt[..., None], axis=-1).squeeze(-1)).sum()
            lz_mse = ((lz - SNLM_C_DEFAULT) ** 2).mean()
            mx.eval(nll, lz_mse)
            tot_nll += float(nll.item())
            tot_tok += int(tgt.size)
            tot_lz += float(lz_mse.item())
            nb += 1
        return tot_nll / max(1, tot_tok), math.sqrt(tot_lz / max(1, nb))

    base_nll, base_lz = eval_student16()
    print(f"[val-Step0-SOUP50] val_nll={base_nll:.4f} logz_rmse={base_lz:.4f}", flush=True)

    # Two-phase true differential optimization (never rely on scaling AdamW grads, since AdamW
    # normalizes `m / sqrt(v)` and cancels constant gradient multipliers!):
    #   Phase 1 (first 60% of steps): physically FREEZE all 12 SOUP-50 layers + embed_tokens,
    #     training ONLY the 4 brand-new DUS layers `[3, 7, 11, 14]` at `lr_new`.
    #   Phase 2 (final 40% of steps): unfreeze all 16 layers at a gentle `lr_base` with strong
    #     SOUP-50 Self-KL anchor.
    phase1_steps = int(args.steps * 0.60)
    phase2_steps = max(1, args.steps - phase1_steps)

    def configure_phase(phase: int) -> optim.Optimizer:
        if phase == 1:
            student16.freeze()
            for li in new_layer_idxs:
                student16.layers[li].unfreeze()
            warmup1 = max(40, phase1_steps // 10)
            sched1 = optim.join_schedules(
                [
                    optim.linear_schedule(1e-6, args.lr_new, warmup1),
                    optim.cosine_decay(args.lr_new, max(1, phase1_steps - warmup1), args.lr_new * 0.25),
                ],
                [warmup1],
            )
            print(f"[phase 1] FROZEN 12 SOUP-50 layers; training ONLY new layers {new_layer_idxs} at lr={args.lr_new:.1e} ({phase1_steps} steps)", flush=True)
            return optim.AdamW(learning_rate=sched1, betas=(0.9, 0.95), weight_decay=0.01)
        student16.unfreeze()
        warmup2 = max(25, phase2_steps // 10)
        sched2 = optim.join_schedules(
            [
                optim.linear_schedule(1e-6, args.lr_base, warmup2),
                optim.cosine_decay(args.lr_base, max(1, phase2_steps - warmup2), args.lr_base * 0.10),
            ],
            [warmup2],
        )
        print(f"[phase 2] UNFROZEN all 16 layers for gentle joint polish at lr={args.lr_base:.1e} ({phase2_steps} steps)", flush=True)
        return optim.AdamW(learning_rate=sched2, betas=(0.9, 0.95), weight_decay=0.01)

    opt = configure_phase(1)

    best_nll = base_nll
    best_sd: Optional[Dict[str, np.ndarray]] = None
    rng = random.Random(args.seed)
    t1 = time.perf_counter()
    acc_kd = acc_ak = acc_hom = acc_snlm = 0.0
    n_log = 0

    for step in range(1, args.steps + 1):
        if step == phase1_steps + 1:
            opt = configure_phase(2)
        idxs = [rng.randrange(len(train_blocks)) for _ in range(args.batch_size)]
        batch = mx.array(train_blocks[idxs], dtype=mx.int32)
        s_in = batch[:, :-1]
        s_tgt = batch[:, 1:]

        t_in = s2t_safe_mx[s_in]
        t_valid = (valid_v_mx[s_in] > 0.5) & (valid_v_mx[s_tgt] > 0.5)

        # 1. Frozen Qwen3-8B-Base-4bit teacher + frozen BI-12L SOUP-50 anchor
        t_full = mx.stop_gradient(teacher(t_in))  # [B, 63, V_teacher]
        t_lg = mx.stop_gradient(t_full[:, :, s2t_safe_mx].astype(mx.float32))
        t_lg = mx.where(valid_v_mx[None, None, :] > 0.5, t_lg, -1e4)
        temp = 1.15
        t_lz_t = mx.stop_gradient(mx.logsumexp(t_lg / temp, axis=-1, keepdims=True))
        top_t = mx.stop_gradient(mx.argpartition(-t_lg, kth=64, axis=-1)[..., :64])
        t_top_lp = mx.stop_gradient(mx.take_along_axis(t_lg, top_t, axis=-1) / temp - t_lz_t)
        t_top_p = mx.stop_gradient(mx.exp(t_top_lp))

        a_lg = mx.stop_gradient(forward_bi12l(anchor12, s_in, lora=None, lora_scale=0.0))
        a_lz = mx.stop_gradient(mx.logsumexp(a_lg, axis=-1, keepdims=True))
        top_a = mx.stop_gradient(mx.argpartition(-a_lg, kth=64, axis=-1)[..., :64])
        a_top_lp = mx.stop_gradient(mx.take_along_axis(a_lg, top_a, axis=-1) - a_lz)
        a_top_p = mx.stop_gradient(mx.exp(a_top_lp))

        c_ids = g_ids[s_tgt]
        c_m = g_mask[s_tgt]
        c_w = g_weight[s_tgt] * t_valid.astype(mx.float32)
        t_hom_s = mx.where(c_m > 0.5, mx.take_along_axis(t_lg, c_ids, axis=-1), -1e4)
        t_hom_lp = mx.stop_gradient(t_hom_s - mx.logsumexp(t_hom_s, axis=-1, keepdims=True))
        t_hom_p = mx.stop_gradient(mx.exp(t_hom_lp))
        mx.eval(top_t, t_top_lp, t_top_p, top_a, a_top_lp, a_top_p, t_hom_lp, t_hom_p)

        m_box: List[mx.array] = []

        def loss_fn(model: Qwen3CompactBi16Mlx) -> mx.array:
            s_lg = model(s_in, qat=True)
            s_lz = mx.logsumexp(s_lg, axis=-1)
            s_lz_t = mx.logsumexp(s_lg / temp, axis=-1, keepdims=True)

            s_top_t_lp = mx.take_along_axis(s_lg, top_t, axis=-1) / temp - s_lz_t
            kd_pos = (t_top_p * (t_top_lp - s_top_t_lp)).sum(axis=-1) * (temp * temp)
            tv = t_valid.astype(mx.float32)
            kd_loss = (kd_pos * tv).sum() / mx.maximum(tv.sum(), 1.0)

            ce_loss = (s_lz - mx.take_along_axis(s_lg, s_tgt[..., None], axis=-1).squeeze(-1)).mean()

            s_top_a_lp = mx.take_along_axis(s_lg, top_a, axis=-1) - s_lz[..., None]
            anchor_kl = (a_top_p * (a_top_lp - s_top_a_lp)).sum(axis=-1).mean()

            s_hom_s = mx.where(c_m > 0.5, mx.take_along_axis(s_lg, c_ids, axis=-1), -1e4)
            s_hom_lp = s_hom_s - mx.logsumexp(s_hom_s, axis=-1, keepdims=True)
            hom_pos = (t_hom_p * (t_hom_lp - s_hom_lp)).sum(axis=-1)
            hom_loss = (hom_pos * c_w).sum() / mx.maximum(c_w.sum(), 1.0)

            snlm_loss = ((s_lz - SNLM_C_DEFAULT) ** 2).mean()
            m_box.clear()
            m_box.extend([kd_loss, anchor_kl, hom_loss, snlm_loss])
            return 0.75 * kd_loss + 0.25 * ce_loss + args.anchor_kl * anchor_kl + args.hom_weight * hom_loss + args.snlm_weight * snlm_loss

        loss, grads = nn.value_and_grad(student16, loss_fn)(student16)
        grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
        opt.update(student16, grads)
        mx.eval(loss, student16.parameters(), opt.state, *m_box)

        acc_kd += float(m_box[0].item())
        acc_ak += float(m_box[1].item())
        acc_hom += float(m_box[2].item())
        acc_snlm += float(m_box[3].item())
        n_log += 1

        if step <= 5 or step % 50 == 0 or step == args.steps:
            print(
                f"[BI16L-MLX {step:4d}/{args.steps}] kd={acc_kd/n_log:.3f} ak={acc_ak/n_log:.3f} "
                f"hom={acc_hom/n_log:.3f} snlm={acc_snlm/n_log:.3f} ({time.perf_counter()-t1:.1f}s)",
                flush=True,
            )
            acc_kd = acc_ak = acc_hom = acc_snlm = 0.0
            n_log = 0

        if step % 300 == 0 or step == args.steps:
            v_nll, v_lz = eval_student16()
            print(
                f"[eval step {step}] val_nll={v_nll:.4f} (SOUP50={base_nll:.4f}, delta={v_nll - base_nll:+.4f}) "
                f"logz_rmse={v_lz:.4f}",
                flush=True,
            )
            if v_nll < best_nll:
                best_nll = v_nll
                best_sd = student16.to_fp32_dict()

    final_sd = best_sd if best_sd is not None else student16.to_fp32_dict()
    for sa, tag in ((0.40, "soup40_q4"), (0.65, "soup65_q4"), (1.00, "final_q4")):
        blended = (
            final_sd
            if sa >= 0.999
            else {k: (1.0 - sa) * step0_16_np[k] + sa * final_sd[k] for k in final_sd}
        )
        export_mlx_e8l4_bundle(
            blended,
            args.base_dir,
            args.out_dir / tag,
            cfg,
            {"step": args.steps, "soup_alpha": sa, "best_val_nll": round(best_nll, 4), "soup50_val_nll": round(base_nll, 4)},
        )
    print(f"MLX_BI16L_DUS_DONE best_val_nll={best_nll:.4f} vs soup50={base_nll:.4f} elapsed={time.perf_counter()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
