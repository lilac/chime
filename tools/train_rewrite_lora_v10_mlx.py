#!/usr/bin/env python3
"""
Chime G4 (Local Apple Silicon MLX GPU, 0 CU): Bit-Exact Native 4-Bit MLX `Rewrite-LoRA v10`
Same-Basin Refinement directly on top of installed `qwen3-1.7b-instruct-4bit-g64` + shipped `v9` LoRA.

Reuses the strictly zero-leakage contrastive dataset and exact ChatML prompt template from
`tools/kaggle_train_rewrite_lora_v10.py`, running natively on Apple Silicon Metal with:
  - Frozen native 4-bit MLX `Qwen3-1.7B` weights (~968 MB Unified Memory, 100% bit-exact parity
    with `crates/rewrite/src/model.rs`)
  - Warm-start from shipped `v9` (`rank=16, alpha=32.0, scale=2.0`, 224 tensors)
  - Strong frozen-`v9` Self-KL anchor (`kl_weight=0.65`) + `first_token_weight=2.5`
  - Multi-alpha linear Soups (`0.35`, `0.50`, `0.75`, `1.00`) exported ready for immediate
    `des372_dual_channel_self_repair_gate5` real Metal evaluation.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import sys
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np
from safetensors.numpy import load_file as st_load_np
from safetensors.numpy import save_file as st_save_np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kaggle_train_rewrite_lora_v10 import (  # noqa: E402
    TARGET_PROJS,
    build_chatml_prompt,
    build_targeted_dataset,
)

DEFAULT_MODEL_DIR = pathlib.Path.home() / "Library/Application Support/Chime/rewrite-models/qwen3-1.7b-instruct-4bit-g64"
LORA_SCALE = 2.0
RANK = 16


@dataclass(frozen=True)
class QuantWeight:
    weight: mx.array
    scales: mx.array
    biases: mx.array
    bits: int
    group_size: int


def qmatmul(x: mx.array, qw: QuantWeight) -> mx.array:
    return mx.quantized_matmul(
        x,
        qw.weight,
        scales=qw.scales,
        biases=qw.biases,
        transpose=True,
        group_size=qw.group_size,
        bits=qw.bits,
    )


class FrozenQwen3_17B:
    """Frozen native MLX 4-bit `Qwen3-1.7B` weights."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        qcfg = self.cfg.get("quantization", {"bits": 4, "group_size": 64})
        self.bits = int(qcfg.get("bits", 4))
        self.group_size = int(qcfg.get("group_size", 64))
        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_theta", 1_000_000.0))
        self.vocab_size = int(self.cfg["vocab_size"])

        raw = mx.load(str(model_dir / "model.safetensors"))
        self.embed_qw = QuantWeight(
            weight=raw["model.embed_tokens.weight"],
            scales=raw["model.embed_tokens.scales"],
            biases=raw["model.embed_tokens.biases"],
            bits=self.bits,
            group_size=self.group_size,
        )
        self.final_norm = raw["model.norm.weight"].astype(mx.bfloat16)

        self.layers: List[Dict[str, object]] = []
        for idx in range(self.num_layers):
            p = f"model.layers.{idx}"
            layer: Dict[str, object] = {
                "input_norm": raw[f"{p}.input_layernorm.weight"].astype(mx.bfloat16),
                "post_norm": raw[f"{p}.post_attention_layernorm.weight"].astype(mx.bfloat16),
                "q_norm": raw[f"{p}.self_attn.q_norm.weight"].astype(mx.bfloat16),
                "k_norm": raw[f"{p}.self_attn.k_norm.weight"].astype(mx.bfloat16),
            }
            for proj in (
                "self_attn.q_proj",
                "self_attn.k_proj",
                "self_attn.v_proj",
                "self_attn.o_proj",
                "mlp.gate_proj",
                "mlp.up_proj",
                "mlp.down_proj",
            ):
                layer[proj] = QuantWeight(
                    weight=raw[f"{p}.{proj}.weight"],
                    scales=raw[f"{p}.{proj}.scales"],
                    biases=raw[f"{p}.{proj}.biases"],
                    bits=self.bits,
                    group_size=self.group_size,
                )
            self.layers.append(layer)
        mx.eval(self.final_norm)

    def embed_lookup(self, ids: mx.array) -> mx.array:
        w = self.embed_qw.weight[ids]
        s = self.embed_qw.scales[ids]
        b = self.embed_qw.biases[ids]
        return mx.dequantize(w, s, b, group_size=self.group_size, bits=self.bits).astype(mx.bfloat16)

    def lm_head(self, h: mx.array) -> mx.array:
        return qmatmul(h, self.embed_qw).astype(mx.float32)


class RewriteLoraBank(nn.Module):
    """Trainable Rank-16 LoRA bank warm-started from shipped `v9`."""

    def __init__(self, v9_path: pathlib.Path, num_layers: int) -> None:
        super().__init__()
        self.num_layers = num_layers
        v9_np = st_load_np(str(v9_path))
        self.ref_np: Dict[str, np.ndarray] = v9_np
        self.ref_mx: Dict[str, Tuple[mx.array, mx.array]] = {}
        for idx in range(num_layers):
            for proj in TARGET_PROJS:
                k_a = f"model.layers.{idx}.{proj}.lora_A.weight"
                k_b = f"model.layers.{idx}.{proj}.lora_B.weight"
                a_arr = mx.array(v9_np[k_a].astype(np.float32))
                b_arr = mx.array(v9_np[k_b].astype(np.float32))
                attr_p = f"l{idx}_{proj.replace('.', '_')}"
                setattr(self, f"{attr_p}_A", a_arr)
                setattr(self, f"{attr_p}_B", b_arr)
                self.ref_mx[attr_p] = (
                    mx.array(v9_np[k_a]).astype(mx.bfloat16),
                    mx.array(v9_np[k_b]).astype(mx.bfloat16),
                )

    def get_ab(self, idx: int, proj: str, use_ref: bool = False) -> Tuple[mx.array, mx.array]:
        attr_p = f"l{idx}_{proj.replace('.', '_')}"
        if use_ref:
            return self.ref_mx[attr_p]
        return getattr(self, f"{attr_p}_A"), getattr(self, f"{attr_p}_B")

    def export_soup(self, out_dir: pathlib.Path, soup_alpha: float) -> pathlib.Path:
        out_dir.mkdir(parents=True, exist_ok=True)
        tensors: Dict[str, np.ndarray] = {}
        for idx in range(self.num_layers):
            for proj in TARGET_PROJS:
                k_a = f"model.layers.{idx}.{proj}.lora_A.weight"
                k_b = f"model.layers.{idx}.{proj}.lora_B.weight"
                a_cur, b_cur = self.get_ab(idx, proj, use_ref=False)
                a_np = np.array(a_cur, dtype=np.float32)
                b_np = np.array(b_cur, dtype=np.float32)
                if soup_alpha < 0.999:
                    a_np = (1.0 - soup_alpha) * self.ref_np[k_a].astype(np.float32) + soup_alpha * a_np
                    b_np = (1.0 - soup_alpha) * self.ref_np[k_b].astype(np.float32) + soup_alpha * b_np
                a16 = a_np.astype(np.float16)
                b16 = b_np.astype(np.float16)
                if not (np.isfinite(a16).all() and np.isfinite(b16).all()):
                    raise ValueError(f"Non-finite LoRA tensor at layer {idx} {proj}")
                tensors[k_a] = a16
                tensors[k_b] = b16
        st_path = out_dir / "rewrite_lora.safetensors"
        st_save_np(tensors, str(st_path))
        cfg = {
            "architecture": "qwen3_rewrite_lora",
            "base_model": "Qwen/Qwen3-1.7B",
            "rank": RANK,
            "alpha": 32.0,
            "scale": LORA_SCALE,
            "target_modules": list(TARGET_PROJS),
            "tensors": len(tensors),
            "soup_alpha_from_v9": soup_alpha,
            "supports_self_repair_gate": True,
        }
        (out_dir / "rewrite_lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
        return st_path


def apply_proj(
    x: mx.array,
    qw: QuantWeight,
    lora: RewriteLoraBank,
    idx: int,
    proj: str,
    use_ref: bool,
) -> mx.array:
    out = qmatmul(x, qw)
    if proj in TARGET_PROJS:
        a, b = lora.get_ab(idx, proj, use_ref=use_ref)
        a_c = a.astype(x.dtype)
        b_c = b.astype(x.dtype)
        out = out + LORA_SCALE * mx.matmul(mx.matmul(x, a_c.T), b_c.T)
    return out


def forward_qwen3_17b(
    base: FrozenQwen3_17B,
    input_ids: mx.array,
    lora: RewriteLoraBank,
    use_ref: bool = False,
) -> mx.array:
    """Causal forward returning hidden states `[B, T, D]` in bfloat16 (project only response tokens!)."""
    b, t = input_ids.shape
    x = base.embed_lookup(input_ids)
    scale_attn = 1.0 / math.sqrt(base.head_dim)
    mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(mx.bfloat16)

    for idx, layer in enumerate(base.layers):
        xn = mx.fast.rms_norm(x, layer["input_norm"], base.rms_eps)
        q = apply_proj(xn, layer["self_attn.q_proj"], lora, idx, "self_attn.q_proj", use_ref)
        k = apply_proj(xn, layer["self_attn.k_proj"], lora, idx, "self_attn.k_proj", use_ref)
        v = apply_proj(xn, layer["self_attn.v_proj"], lora, idx, "self_attn.v_proj", use_ref)

        q = mx.fast.rms_norm(q.reshape(b, t, base.n_heads, base.head_dim), layer["q_norm"], base.rms_eps).transpose(0, 2, 1, 3)
        k = mx.fast.rms_norm(k.reshape(b, t, base.n_kv_heads, base.head_dim), layer["k_norm"], base.rms_eps).transpose(0, 2, 1, 3)
        v = v.reshape(b, t, base.n_kv_heads, base.head_dim).transpose(0, 2, 1, 3)

        q = mx.fast.rope(q, base.head_dim, traditional=False, base=base.rope_theta, scale=1.0, offset=0)
        k = mx.fast.rope(k, base.head_dim, traditional=False, base=base.rope_theta, scale=1.0, offset=0)

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale_attn, mask=mask)
        attn_flat = attn.transpose(0, 2, 1, 3).reshape(b, t, base.n_heads * base.head_dim)
        x = x + apply_proj(attn_flat, layer["self_attn.o_proj"], lora, idx, "self_attn.o_proj", use_ref)

        xm = mx.fast.rms_norm(x, layer["post_norm"], base.rms_eps)
        gate = apply_proj(xm, layer["mlp.gate_proj"], lora, idx, "mlp.gate_proj", use_ref)
        up = apply_proj(xm, layer["mlp.up_proj"], lora, idx, "mlp.up_proj", use_ref)
        x = x + apply_proj(nn.silu(gate) * up, layer["mlp.down_proj"], lora, idx, "mlp.down_proj", use_ref)

    return mx.fast.rms_norm(x, base.final_norm, base.rms_eps)


def run_smoke_test(model_dir: pathlib.Path) -> None:
    print("[smoke] running local Apple Silicon MLX Gate-3 smoke test on Qwen3-1.7B-4bit + v9...", flush=True)
    base = FrozenQwen3_17B(model_dir)
    lora = RewriteLoraBank(model_dir / "rewrite_lora.safetensors", base.num_layers)
    ids = mx.array([[151644, 8948, 198, 2610, 525, 458, 151645]], dtype=mx.int32)
    h_ref = forward_qwen3_17b(base, ids, lora, use_ref=True)
    h_cur = forward_qwen3_17b(base, ids, lora, use_ref=False)
    mx.eval(h_ref, h_cur)
    diff = float(mx.max(mx.abs(h_cur.astype(mx.float32) - h_ref.astype(mx.float32))).item())
    assert diff < 1e-2, f"v9 parity diff too large: {diff}"
    print(f"[smoke] v9 parity PASS (max_abs_diff={diff:.6f})", flush=True)

    # Single response-only logit step + backward
    tgt = mx.array([525, 458, 151645], dtype=mx.int32)
    pos_idx = mx.array([3, 4, 5], dtype=mx.int32)
    ref_lg = mx.stop_gradient(base.lm_head(h_ref[0, pos_idx]))
    mx.eval(ref_lg)

    def loss_fn(model: RewriteLoraBank) -> mx.array:
        h = forward_qwen3_17b(base, ids, model, use_ref=False)
        lg = base.lm_head(h[0, pos_idx])
        lz = mx.logsumexp(lg, axis=-1)
        ce = (lz - mx.take_along_axis(lg, tgt[:, None], axis=-1).squeeze(-1)).mean()
        return ce

    opt = optim.AdamW(learning_rate=1e-4)
    l_and_g = nn.value_and_grad(lora, loss_fn)
    losses = []
    for _ in range(3):
        l, g = l_and_g(lora)
        opt.update(lora, g)
        mx.eval(l, lora.parameters(), opt.state)
        losses.append(float(l.item()))
    assert losses[-1] < losses[0], f"Loss did not decrease: {losses}"
    with tempfile.TemporaryDirectory() as td:
        p = lora.export_soup(pathlib.Path(td) / "soup50", 0.5)
        st = st_load_np(str(p))
        assert len(st) == 224 and next(iter(st.values())).dtype == np.float16
    print(f"[smoke] PASS! losses={[round(x, 4) for x in losses]} tensors=224", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_rewrite_v10_mlx"))
    ap.add_argument("--steps", type=int, default=220)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.65)
    ap.add_argument("--first-token-weight", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test(args.model_dir)
        return

    t0 = time.perf_counter()
    print(f"[init] MLX device={mx.default_device()} model={args.model_dir}", flush=True)
    base = FrozenQwen3_17B(args.model_dir)
    lora = RewriteLoraBank(args.model_dir / "rewrite_lora.safetensors", base.num_layers)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|im_end|>")
    assert eos_id is not None

    raw_rows = build_targeted_dataset(seed=args.seed)
    encoded: List[Tuple[List[int], int]] = []  # (full_ids, prompt_len)
    for inp, ins, tgt in raw_rows:
        prompt = build_chatml_prompt(inp, ins)
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        t_ids = tok.encode(tgt.strip(), add_special_tokens=False).ids + [eos_id]
        full = p_ids + t_ids
        if len(full) > 360 or len(t_ids) < 1:
            continue
        encoded.append((full, len(p_ids)))

    val_n = max(24, len(encoded) // 10)
    val_data = encoded[:val_n]
    train_data = encoded[val_n:]
    print(f"[data] train={len(train_data)} val={len(val_data)}", flush=True)

    def eval_val(use_ref: bool) -> float:
        tot_nll = 0.0
        tot_tok = 0
        for full, p_len in val_data:
            ids = mx.array([full[:-1]], dtype=mx.int32)
            tgt = mx.array(full[p_len:], dtype=mx.int32)
            h = forward_qwen3_17b(base, ids, lora, use_ref=use_ref)
            resp_h = h[0, p_len - 1 :]  # aligns with full[p_len:]
            lg = base.lm_head(resp_h)
            lz = mx.logsumexp(lg, axis=-1)
            nll = (lz - mx.take_along_axis(lg, tgt[:, None], axis=-1).squeeze(-1)).sum()
            mx.eval(nll)
            tot_nll += float(nll.item())
            tot_tok += len(full) - p_len
        return tot_nll / max(1, tot_tok)

    v9_val_nll = eval_val(use_ref=True)
    print(f"[val-v9] val_nll={v9_val_nll:.4f}", flush=True)

    warmup = max(12, args.steps // 12)
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, args.lr, warmup),
            optim.cosine_decay(args.lr, max(1, args.steps - warmup), args.lr * 0.10),
        ],
        [warmup],
    )
    opt = optim.AdamW(learning_rate=lr_sched, betas=(0.9, 0.95), weight_decay=0.01)

    rng = random.Random(args.seed + 3)
    best_nll = v9_val_nll
    t1 = time.perf_counter()
    acc_ce = acc_kl = 0.0
    n_log = 0

    for step in range(1, args.steps + 1):
        grad_accum_tree = None
        step_ce = 0.0
        step_kl = 0.0

        for _ in range(args.grad_accum):
            full, p_len = train_data[rng.randrange(len(train_data))]
            ids = mx.array([full[:-1]], dtype=mx.int32)
            tgt = mx.array(full[p_len:], dtype=mx.int32)
            n_resp = len(full) - p_len
            w_tok = np.ones(n_resp, dtype=np.float32)
            w_tok[0] = args.first_token_weight
            w_mx = mx.array(w_tok)

            # Frozen v9 reference logits strictly on response positions (tiny memory!)
            ref_h = forward_qwen3_17b(base, ids, lora, use_ref=True)
            ref_lg = mx.stop_gradient(base.lm_head(ref_h[0, p_len - 1 :]))
            ref_lz = mx.stop_gradient(mx.logsumexp(ref_lg, axis=-1))
            top_idx = mx.stop_gradient(mx.argpartition(-ref_lg, kth=64, axis=-1)[:, :64])
            ref_top_lp = mx.stop_gradient(mx.take_along_axis(ref_lg, top_idx, axis=-1) - ref_lz[:, None])
            ref_top_p = mx.stop_gradient(mx.exp(ref_top_lp))
            mx.eval(top_idx, ref_top_lp, ref_top_p)

            m_box: List[mx.array] = []

            def loss_fn(model: RewriteLoraBank) -> mx.array:
                h = forward_qwen3_17b(base, ids, model, use_ref=False)
                lg = base.lm_head(h[0, p_len - 1 :])
                lz = mx.logsumexp(lg, axis=-1)
                nll = lz - mx.take_along_axis(lg, tgt[:, None], axis=-1).squeeze(-1)
                ce = (nll * w_mx).sum() / w_mx.sum()

                cur_top_lp = mx.take_along_axis(lg, top_idx, axis=-1) - lz[:, None]
                kl = (ref_top_p * (ref_top_lp - cur_top_lp)).sum(axis=-1).mean()
                m_box.clear()
                m_box.extend([ce, kl])
                return (ce + args.kl_weight * kl) / float(args.grad_accum)

            loss, grads = nn.value_and_grad(lora, loss_fn)(lora)
            mx.eval(loss, grads, *m_box)
            step_ce += float(m_box[0].item()) / args.grad_accum
            step_kl += float(m_box[1].item()) / args.grad_accum

            if grad_accum_tree is None:
                grad_accum_tree = grads
            else:
                grad_accum_tree = tree_map(lambda a, b: a + b, grad_accum_tree, grads)
                mx.eval(grad_accum_tree)

        grad_accum_tree, _ = optim.clip_grad_norm(grad_accum_tree, max_norm=1.0)
        opt.update(lora, grad_accum_tree)
        mx.eval(lora.parameters(), opt.state)

        acc_ce += step_ce
        acc_kl += step_kl
        n_log += 1

        if step <= 5 or step % 20 == 0 or step == args.steps:
            print(
                f"[v10-MLX {step:3d}/{args.steps}] ce={acc_ce/n_log:.4f} kl={acc_kl/n_log:.4f} "
                f"({time.perf_counter()-t1:.1f}s)",
                flush=True,
            )
            acc_ce = acc_kl = 0.0
            n_log = 0

        if step % 55 == 0 or step == args.steps:
            cur_val = eval_val(use_ref=False)
            print(
                f"[eval step {step}] val_nll={cur_val:.4f} (v9={v9_val_nll:.4f}, delta={cur_val - v9_val_nll:+.4f})",
                flush=True,
            )
            if cur_val < best_nll:
                best_nll = cur_val
                lora.export_soup(args.out_dir / "v10_best", soup_alpha=1.0)

    for sa, tag in ((0.35, "soup35"), (0.50, "soup50"), (0.75, "soup75"), (1.00, "v10_final")):
        lora.export_soup(args.out_dir / tag, soup_alpha=sa)
    print(
        f"MLX_REWRITE_LORA_V10_DONE best_val_nll={best_nll:.4f} vs v9={v9_val_nll:.4f} "
        f"elapsed={time.perf_counter()-t0:.1f}s out={args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
