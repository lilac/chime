#!/usr/bin/env python3
"""
Chime Local Apple Silicon MLX QLoRA Trainer (`personal-user.imepack`, ~4.14 MB, 0 CU, 100% offline).

Trains a Rank-8 (`r=8`) FP16 Multi-LoRA sidecar directly on top of the frozen native MLX 4-bit
quantized `BI-12L SOUP-50` (`dist/base_neural/model.safetensors`), preserving bit-exact forward
parity with Rust `crates/neural/src/mlx_backend.rs`:

  - Canonical BPE tokenizer (`CanonicalCompactVocab`, exact mirror of `CompactVocab::encode`).
  - Surface-masked Cross-Entropy (`P(surface | left_ctx)`) so the adapter learns the user's real
    commits and domain phrasing without memorizing raw prefix noise.
  - Frozen-base NLL outlier filter (`mean_nll <= 11.5`) rejecting one-off typos / fuzzy-pinyin
    test strings before training.
  - Strong Self-KL anchor (`KL(p_base || p_lora)`) + Self-Normalization `logZ` lock
    (`(logZ_lora - logZ_base)^2`) so general Mandarin, `{的,地,得}`, and Route-A dot-product SNLM
    calibration (`snlm_log_z = 12.521881`) never drift.
  - Exports a ready-to-mount `.imepack` directory (`lora.safetensors` + `manifest.json`) with
    `private_pack: true` — personal data never leaves the local Mac.
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import random
import tempfile
import time
from dataclasses import dataclass
from typing import Dict, List, Sequence, Set, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np
from safetensors.numpy import load_file as st_load_np
from safetensors.numpy import save_file as st_save_np


BOS_ID = 0
UNK_ID = 1
PROJ_NAMES = (
    "self_attn.q_proj",
    "self_attn.k_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.gate_proj",
    "mlp.up_proj",
    "mlp.down_proj",
)


class CanonicalCompactVocab:
    """Bit-exact Python mirror of `CompactVocab::encode` (`crates/neural/src/lib.rs`, v0.29.2)."""

    def __init__(self, vocab_list: Sequence[str]) -> None:
        self.pieces: Dict[str, int] = {tok: idx for idx, tok in enumerate(vocab_list)}
        self.unk_id = self.pieces.get("<unk>", UNK_ID)

    def encode(self, text: str) -> List[int]:
        ids: List[int] = []
        for run in text.split():
            spans: List[List[int]] = [[i, i + 1] for i in range(len(run))]
            while len(spans) > 1:
                best: Tuple[int, int, int] | None = None
                for idx in range(len(spans) - 1):
                    sl = run[spans[idx][0] : spans[idx + 1][1]]
                    tid = self.pieces.get(sl)
                    if tid is not None and (best is None or tid < best[0]):
                        best = (tid, idx, 2)
                if best is None and len(spans) >= 3:
                    for idx in range(len(spans) - 2):
                        sl = run[spans[idx][0] : spans[idx + 2][1]]
                        tid = self.pieces.get(sl)
                        if tid is not None and (best is None or tid < best[0]):
                            best = (tid, idx, 3)
                if best is None:
                    break
                _, idx, width = best
                spans[idx][1] = spans[idx + width - 1][1]
                del spans[idx + 1 : idx + width]
            for s0, s1 in spans:
                ids.append(self.pieces.get(run[s0:s1], self.unk_id))
        return ids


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


def rms_norm(x: mx.array, weight: mx.array, eps: float) -> mx.array:
    return mx.fast.rms_norm(x, weight, eps)


class FrozenBi12LBase:
    """Frozen native MLX 4-bit `BI-12L SOUP-50` weights (zero trainable base parameters)."""

    def __init__(self, model_dir: pathlib.Path) -> None:
        self.cfg = json.loads((model_dir / "config.json").read_text(encoding="utf-8"))
        qcfg = self.cfg.get("quantization", {})
        self.bits = int(qcfg.get("bits", 4))
        self.group_size = int(qcfg.get("group_size", 64))
        self.embed_bits = int(qcfg.get("embed_bits", 8))

        self.num_layers = int(self.cfg["num_hidden_layers"])
        self.hidden_size = int(self.cfg["hidden_size"])
        self.intermediate_size = int(self.cfg["intermediate_size"])
        self.n_heads = int(self.cfg["num_attention_heads"])
        self.n_kv_heads = int(self.cfg["num_key_value_heads"])
        self.head_dim = int(self.cfg["head_dim"])
        self.rms_eps = float(self.cfg.get("rms_norm_eps", 1e-6))
        self.rope_theta = float(self.cfg.get("rope_theta", 1_000_000.0))
        self.vocab_size = int(self.cfg["vocab_size"])
        self.snlm_log_z = float(self.cfg.get("snlm_log_z", 12.521881))

        raw = mx.load(str(model_dir / "model.safetensors"))

        self.embed_qw = QuantWeight(
            weight=raw["model.embed_tokens.weight"],
            scales=raw["model.embed_tokens.scales"],
            biases=raw["model.embed_tokens.biases"],
            bits=self.embed_bits,
            group_size=self.group_size,
        )
        # Dequantize embedding table once in fp16 (~75 MB) for fast gather + tied LM head matmul.
        self.embed_fp16 = mx.dequantize(
            self.embed_qw.weight,
            self.embed_qw.scales,
            self.embed_qw.biases,
            group_size=self.group_size,
            bits=self.embed_bits,
        ).astype(mx.float16)
        self.final_norm = raw["model.norm.weight"].astype(mx.float16)

        self.layers: List[Dict[str, object]] = []
        for idx in range(self.num_layers):
            p = f"model.layers.{idx}"
            layer: Dict[str, object] = {
                "input_norm": raw[f"{p}.input_layernorm.weight"].astype(mx.float16),
                "post_norm": raw[f"{p}.post_attention_layernorm.weight"].astype(mx.float16),
                "q_norm": raw[f"{p}.self_attn.q_norm.weight"].astype(mx.float16),
                "k_norm": raw[f"{p}.self_attn.k_norm.weight"].astype(mx.float16),
            }
            for proj in PROJ_NAMES:
                layer[proj] = QuantWeight(
                    weight=raw[f"{p}.{proj}.weight"],
                    scales=raw[f"{p}.{proj}.scales"],
                    biases=raw[f"{p}.{proj}.biases"],
                    bits=self.bits,
                    group_size=self.group_size,
                )
            self.layers.append(layer)
        mx.eval(self.embed_fp16, self.final_norm)


class LoraAdapterBank(nn.Module):
    """Trainable Rank-8 LoRA adapters matching `crates/neural/src/mlx_backend.rs` algebra."""

    def __init__(self, base: FrozenBi12LBase, rank: int = 8, seed: int = 42) -> None:
        super().__init__()
        self.rank = rank
        self.num_layers = base.num_layers
        d = base.hidden_size
        inter = base.intermediate_size
        q_out = base.n_heads * base.head_dim
        kv_out = base.n_kv_heads * base.head_dim
        dims: Dict[str, Tuple[int, int]] = {
            "self_attn.q_proj": (q_out, d),
            "self_attn.k_proj": (kv_out, d),
            "self_attn.v_proj": (kv_out, d),
            "self_attn.o_proj": (d, q_out),
            "mlp.gate_proj": (inter, d),
            "mlp.up_proj": (inter, d),
            "mlp.down_proj": (d, inter),
        }
        rng = np.random.default_rng(seed)
        self.params_dict: Dict[str, mx.array] = {}
        for idx in range(base.num_layers):
            for proj, (out_f, in_f) in dims.items():
                key_prefix = f"l{idx}_{proj.replace('.', '_')}"
                # Kaiming-uniform scale matching PyTorch LoRA A init, zero-init B for exact identity start.
                bound = math.sqrt(1.0 / in_f)
                a_np = rng.uniform(-bound, bound, size=(rank, in_f)).astype(np.float32)
                b_np = np.zeros((out_f, rank), dtype=np.float32)
                setattr(self, f"{key_prefix}_A", mx.array(a_np))
                setattr(self, f"{key_prefix}_B", mx.array(b_np))

    def get_ab(self, layer_idx: int, proj: str) -> Tuple[mx.array, mx.array]:
        key_prefix = f"l{layer_idx}_{proj.replace('.', '_')}"
        return getattr(self, f"{key_prefix}_A"), getattr(self, f"{key_prefix}_B")

    def export_safetensors(self, out_path: pathlib.Path) -> int:
        tensors: Dict[str, np.ndarray] = {}
        for idx in range(self.num_layers):
            p = f"model.layers.{idx}"
            for proj in PROJ_NAMES:
                a, b = self.get_ab(idx, proj)
                a_np = np.array(a.astype(mx.float16), dtype=np.float16)
                b_np = np.array(b.astype(mx.float16), dtype=np.float16)
                if not (np.isfinite(a_np).all() and np.isfinite(b_np).all()):
                    raise ValueError(f"Non-finite LoRA tensor at {p}.{proj}")
                tensors[f"{p}.{proj}.lora_A"] = a_np
                tensors[f"{p}.{proj}.lora_B"] = b_np
        out_path.parent.mkdir(parents=True, exist_ok=True)
        st_save_np(tensors, str(out_path))
        return len(tensors)


def apply_proj(
    x: mx.array,
    qw: QuantWeight,
    lora: LoraAdapterBank | None,
    layer_idx: int,
    proj: str,
    scale: float,
) -> mx.array:
    out = qmatmul(x, qw)
    if lora is not None and scale != 0.0:
        a, b = lora.get_ab(layer_idx, proj)
        a16 = a.astype(x.dtype)
        b16 = b.astype(x.dtype)
        low = mx.matmul(x, a16.T)
        delta = mx.matmul(low, b16.T)
        out = out + (scale * delta)
    return out


def forward_bi12l(
    base: FrozenBi12LBase,
    input_ids: mx.array,
    lora: LoraAdapterBank | None = None,
    lora_scale: float = 1.0,
) -> mx.array:
    """Bit-exact causal forward of `BI-12L` (`[B, T] -> [B, T, V]` float32 logits)."""
    b, t = input_ids.shape
    x = base.embed_fp16[input_ids]  # [B, T, D] fp16
    scale_attn = 1.0 / math.sqrt(base.head_dim)
    mask = nn.MultiHeadAttention.create_additive_causal_mask(t).astype(mx.float16)

    for idx, layer in enumerate(base.layers):
        xn = rms_norm(x, layer["input_norm"], base.rms_eps)
        q = apply_proj(xn, layer["self_attn.q_proj"], lora, idx, "self_attn.q_proj", lora_scale)
        k = apply_proj(xn, layer["self_attn.k_proj"], lora, idx, "self_attn.k_proj", lora_scale)
        v = apply_proj(xn, layer["self_attn.v_proj"], lora, idx, "self_attn.v_proj", lora_scale)

        q = rms_norm(q.reshape(b, t, base.n_heads, base.head_dim), layer["q_norm"], base.rms_eps)
        k = rms_norm(k.reshape(b, t, base.n_kv_heads, base.head_dim), layer["k_norm"], base.rms_eps)
        v = v.reshape(b, t, base.n_kv_heads, base.head_dim)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        q = mx.fast.rope(
            q,
            base.head_dim,
            traditional=False,
            base=base.rope_theta,
            scale=1.0,
            offset=0,
        )
        k = mx.fast.rope(
            k,
            base.head_dim,
            traditional=False,
            base=base.rope_theta,
            scale=1.0,
            offset=0,
        )

        attn = mx.fast.scaled_dot_product_attention(q, k, v, scale=scale_attn, mask=mask)
        attn_flat = attn.transpose(0, 2, 1, 3).reshape(b, t, base.n_heads * base.head_dim)
        x = x + apply_proj(attn_flat, layer["self_attn.o_proj"], lora, idx, "self_attn.o_proj", lora_scale)

        xm = rms_norm(x, layer["post_norm"], base.rms_eps)
        gate = apply_proj(xm, layer["mlp.gate_proj"], lora, idx, "mlp.gate_proj", lora_scale)
        up = apply_proj(xm, layer["mlp.up_proj"], lora, idx, "mlp.up_proj", lora_scale)
        mlp_in = nn.silu(gate) * up
        x = x + apply_proj(mlp_in, layer["mlp.down_proj"], lora, idx, "mlp.down_proj", lora_scale)

    h = rms_norm(x, base.final_norm, base.rms_eps)
    logits = mx.matmul(h, base.embed_fp16.T).astype(mx.float32)
    return logits


def load_blocklist(tsv_paths: Sequence[pathlib.Path]) -> Set[str]:
    blocked: Set[str] = set()
    for p in tsv_paths:
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8", errors="ignore").splitlines()[1:]:
            parts = line.split("\t")
            if len(parts) >= 6:
                expected = parts[5].strip()
                if len(expected) >= 2:
                    blocked.add(expected)
                combo = (parts[3].strip() + expected).strip()
                if len(combo) >= 4:
                    blocked.add(combo)
    return blocked


@dataclass(frozen=True)
class SampleItem:
    input_ids: List[int]
    target_ids: List[int]
    ce_mask: List[float]
    valid_mask: List[float]
    source: str


def build_samples(
    jsonl_path: pathlib.Path,
    vocab: CanonicalCompactVocab,
    blocked_surfaces: Set[str],
    max_seq_len: int = 64,
    max_left_tokens: int = 24,
) -> List[SampleItem]:
    items: List[SampleItem] = []
    skipped_blocked = 0
    skipped_short = 0

    for raw_line in jsonl_path.read_text(encoding="utf-8").splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        rec = json.loads(raw_line)
        source = str(rec.get("source", "typing"))
        surface = str(rec.get("surface", "")).strip()
        left_ctx = str(rec.get("left_ctx", "")).strip()
        text = str(rec.get("text", "")).strip()

        if len(surface) < 2:
            skipped_short += 1
            continue
        if surface in blocked_surfaces or text in blocked_surfaces:
            skipped_blocked += 1
            continue

        if source == "voice":
            surf_ids = vocab.encode(surface)
            if len(surf_ids) < 3:
                skipped_short += 1
                continue
            seq = [BOS_ID] + surf_ids[: max_seq_len - 1]
            ce_start = 0
        else:
            left_ids = vocab.encode(left_ctx)[-max_left_tokens:] if left_ctx else []
            surf_ids = vocab.encode(surface)
            if not surf_ids:
                skipped_short += 1
                continue
            # Truncate combined sequence while keeping all of `surf_ids` intact.
            budget_left = max(0, max_seq_len - 1 - len(surf_ids))
            left_ids = left_ids[-budget_left:] if budget_left > 0 else []
            seq = [BOS_ID] + left_ids + surf_ids[: max_seq_len - 1]
            # Next-token prediction index where `surface[0]` is predicted is `len(left_ids)`.
            ce_start = len(left_ids)

        if len(seq) < 3:
            skipped_short += 1
            continue
        inp = seq[:-1]
        tgt = seq[1:]
        ce_mask = [1.0 if i >= ce_start else 0.0 for i in range(len(tgt))]
        valid_mask = [1.0] * len(tgt)
        if sum(ce_mask) < 1.0:
            skipped_short += 1
            continue
        items.append(
            SampleItem(
                input_ids=inp,
                target_ids=tgt,
                ce_mask=ce_mask,
                valid_mask=valid_mask,
                source=source,
            )
        )

    print(
        f"[data] loaded {len(items)} encoded samples "
        f"(skipped_short={skipped_short}, skipped_blocked={skipped_blocked})"
    )
    return items


def collate_batch(batch: Sequence[SampleItem]) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    max_t = max(len(x.input_ids) for x in batch)
    bsz = len(batch)
    inp = np.zeros((bsz, max_t), dtype=np.int32)
    tgt = np.zeros((bsz, max_t), dtype=np.int32)
    ce_m = np.zeros((bsz, max_t), dtype=np.float32)
    val_m = np.zeros((bsz, max_t), dtype=np.float32)
    for i, item in enumerate(batch):
        n = len(item.input_ids)
        inp[i, :n] = item.input_ids
        tgt[i, :n] = item.target_ids
        ce_m[i, :n] = item.ce_mask
        val_m[i, :n] = item.valid_mask
    return mx.array(inp), mx.array(tgt), mx.array(ce_m), mx.array(val_m)


def filter_high_nll_outliers(
    base: FrozenBi12LBase,
    samples: Sequence[SampleItem],
    max_surface_nll: float,
    batch_size: int = 32,
) -> List[SampleItem]:
    """Drops one-off typos / fuzzy-pinyin gibberish whose frozen-base NLL exceeds threshold."""
    kept: List[SampleItem] = []
    dropped = 0
    for start in range(0, len(samples), batch_size):
        chunk = samples[start : start + batch_size]
        inp, tgt, ce_m, _ = collate_batch(chunk)
        logits = forward_bi12l(base, inp, lora=None, lora_scale=0.0)
        log_z = mx.logsumexp(logits, axis=-1)
        tgt_logits = mx.take_along_axis(logits, tgt[..., None], axis=-1).squeeze(-1)
        nll = log_z - tgt_logits  # [B, T]
        per_sample_nll = (nll * ce_m).sum(axis=-1) / mx.maximum(ce_m.sum(axis=-1), 1.0)
        mx.eval(per_sample_nll)
        vals = np.array(per_sample_nll, dtype=np.float32)
        for item, v in zip(chunk, vals):
            if np.isfinite(v) and v <= max_surface_nll:
                kept.append(item)
            else:
                dropped += 1
    print(f"[filter] kept {len(kept)}/{len(samples)} clean samples (dropped {dropped} NLL>{max_surface_nll:.1f} outliers)")
    return kept


def compute_losses(
    lora_logits: mx.array,
    base_logits: mx.array,
    targets: mx.array,
    ce_mask: mx.array,
    valid_mask: mx.array,
    kl_weight: float,
    snlm_weight: float,
) -> Tuple[mx.array, mx.array, mx.array, mx.array]:
    base_log_z = mx.logsumexp(base_logits, axis=-1)
    lora_log_z = mx.logsumexp(lora_logits, axis=-1)

    lora_tgt = mx.take_along_axis(lora_logits, targets[..., None], axis=-1).squeeze(-1)
    token_nll = lora_log_z - lora_tgt
    ce_loss = (token_nll * ce_mask).sum() / mx.maximum(ce_mask.sum(), 1.0)

    # Forward KL(p_base || p_lora) = sum p_base * (log p_base - log p_lora)
    # Use top-64 teacher tokens per position to keep memory tiny & fast while covering >99% mass.
    top_idx = mx.argpartition(-base_logits, kth=64, axis=-1)[..., :64]
    base_top = mx.take_along_axis(base_logits, top_idx, axis=-1) - base_log_z[..., None]
    lora_top = mx.take_along_axis(lora_logits, top_idx, axis=-1) - lora_log_z[..., None]
    p_base_top = mx.exp(base_top)
    kl_tok = (p_base_top * (base_top - lora_top)).sum(axis=-1)
    kl_loss = (kl_tok * valid_mask).sum() / mx.maximum(valid_mask.sum(), 1.0)

    snlm_tok = (lora_log_z - base_log_z) ** 2
    snlm_loss = (snlm_tok * valid_mask).sum() / mx.maximum(valid_mask.sum(), 1.0)

    total = ce_loss + kl_weight * kl_loss + snlm_weight * snlm_loss
    return total, ce_loss, kl_loss, snlm_loss


def evaluate_val(
    base: FrozenBi12LBase,
    lora: LoraAdapterBank | None,
    val_samples: Sequence[SampleItem],
    batch_size: int = 32,
) -> Tuple[float, float]:
    tot_nll = 0.0
    tot_tok = 0.0
    tot_logz_sq = 0.0
    tot_valid = 0.0
    for start in range(0, len(val_samples), batch_size):
        chunk = val_samples[start : start + batch_size]
        inp, tgt, ce_m, val_m = collate_batch(chunk)
        logits = forward_bi12l(base, inp, lora=lora, lora_scale=1.0 if lora is not None else 0.0)
        log_z = mx.logsumexp(logits, axis=-1)
        tgt_l = mx.take_along_axis(logits, tgt[..., None], axis=-1).squeeze(-1)
        nll = (log_z - tgt_l) * ce_m
        logz_err = ((log_z - base.snlm_log_z) ** 2) * val_m
        mx.eval(nll, logz_err, ce_m, val_m)
        tot_nll += float(nll.sum().item())
        tot_tok += float(ce_m.sum().item())
        tot_logz_sq += float(logz_err.sum().item())
        tot_valid += float(val_m.sum().item())
    return tot_nll / max(tot_tok, 1.0), math.sqrt(tot_logz_sq / max(tot_valid, 1.0))


def run_smoke_test(base: FrozenBi12LBase, vocab: CanonicalCompactVocab, rank: int) -> None:
    print("[smoke] running Gate-3 synthetic forward/backward/export verification on MLX GPU...")
    lora = LoraAdapterBank(base, rank=rank, seed=7)
    synth = [
        SampleItem(
            input_ids=[BOS_ID] + vocab.encode("今天我们在审代码")[:-1],
            target_ids=vocab.encode("今天我们在审代码"),
            ce_mask=[1.0] * len(vocab.encode("今天我们在审代码")),
            valid_mask=[1.0] * len(vocab.encode("今天我们在审代码")),
            source="typing",
        ),
        SampleItem(
            input_ids=[BOS_ID] + vocab.encode("把这个Rust项目的测试跑一下")[:-1],
            target_ids=vocab.encode("把这个Rust项目的测试跑一下"),
            ce_mask=[1.0] * len(vocab.encode("把这个Rust项目的测试跑一下")),
            valid_mask=[1.0] * len(vocab.encode("把这个Rust项目的测试跑一下")),
            source="typing",
        ),
    ]
    inp, tgt, ce_m, val_m = collate_batch(synth)
    base_logits = mx.stop_gradient(forward_bi12l(base, inp, lora=None, lora_scale=0.0))
    init_logits = forward_bi12l(base, inp, lora=lora, lora_scale=1.0)
    mx.eval(base_logits, init_logits)
    diff = float(mx.max(mx.abs(init_logits - base_logits)).item())
    assert diff < 1e-3, f"Zero-init LoRA diverged from frozen base: max_diff={diff}"
    print(f"[smoke] zero-init parity PASS (max_abs_diff={diff:.6f})")

    opt = optim.AdamW(learning_rate=5e-4, weight_decay=0.01)

    def loss_fn(model: LoraAdapterBank) -> mx.array:
        logits = forward_bi12l(base, inp, lora=model, lora_scale=1.0)
        tot, _, _, _ = compute_losses(logits, base_logits, tgt, ce_m, val_m, kl_weight=0.5, snlm_weight=0.25)
        return tot

    loss_and_grad = nn.value_and_grad(lora, loss_fn)
    losses: List[float] = []
    for step in range(4):
        loss, grads = loss_and_grad(lora)
        opt.update(lora, grads)
        mx.eval(loss, lora.parameters(), opt.state)
        v = float(loss.item())
        assert math.isfinite(v), f"Non-finite loss at smoke step {step}: {v}"
        losses.append(v)
    assert losses[-1] < losses[0], f"Smoke loss failed to drop: {losses}"
    print(f"[smoke] loss trajectory PASS: {[round(x, 4) for x in losses]}")

    with tempfile.TemporaryDirectory() as td:
        out_st = pathlib.Path(td) / "lora.safetensors"
        count = lora.export_safetensors(out_st)
        assert count == base.num_layers * 7 * 2, f"Unexpected tensor count: {count}"
        reloaded = st_load_np(str(out_st))
        assert len(reloaded) == count
        sample_a = reloaded["model.layers.0.self_attn.q_proj.lora_A"]
        sample_b = reloaded["model.layers.0.self_attn.q_proj.lora_B"]
        assert sample_a.dtype == np.float16 and sample_a.shape == (rank, base.hidden_size)
        assert sample_b.dtype == np.float16 and sample_b.shape == (base.n_heads * base.head_dim, rank)
        size_mb = out_st.stat().st_size / (1024 * 1024)
        print(f"[smoke] safetensors export PASS ({count} tensors, {size_mb:.2f} MB)")


def main() -> None:
    parser = argparse.ArgumentParser(description="Train local Apple Silicon MLX Rank-8 Personal LoRA")
    parser.add_argument("--base-neural", type=pathlib.Path, default=pathlib.Path("dist/base_neural"))
    parser.add_argument(
        "--train-jsonl",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/chime_personal_bench/personal_train.jsonl"),
    )
    parser.add_argument(
        "--exclude-tsv",
        type=pathlib.Path,
        action="append",
        default=[
            pathlib.Path("benchmarks/test_holdout.tsv"),
            pathlib.Path("benchmarks/v27_stress_1000.tsv"),
            pathlib.Path("/tmp/chime_personal_bench/personal_holdout.tsv"),
        ],
    )
    parser.add_argument(
        "--out-pack",
        type=pathlib.Path,
        default=pathlib.Path("/tmp/chime_personal_bench/personal-user.imepack"),
    )
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1.2e-4)
    parser.add_argument("--kl-weight", type=float, default=0.60)
    parser.add_argument("--snlm-weight", type=float, default=0.25)
    parser.add_argument("--lora-scale", type=float, default=0.60)
    parser.add_argument("--max-surface-nll", type=float, default=11.5)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--smoke-test", action="store_true")
    args = parser.parse_args()

    t0 = time.time()
    print(f"[init] MLX device={mx.default_device()} base={args.base_neural}")
    base = FrozenBi12LBase(args.base_neural)
    vocab_list = json.loads((args.base_neural / "vocab.json").read_text(encoding="utf-8"))
    vocab = CanonicalCompactVocab(vocab_list)

    if args.smoke_test:
        run_smoke_test(base, vocab, args.rank)
        return

    blocked = load_blocklist(args.exclude_tsv)
    print(f"[guard] loaded {len(blocked)} holdout blocklist entries from {len(args.exclude_tsv)} TSVs")
    samples = build_samples(args.train_jsonl, vocab, blocked)
    samples = filter_high_nll_outliers(base, samples, max_surface_nll=args.max_surface_nll)
    if len(samples) < 50:
        raise SystemExit(f"Not enough clean personal samples ({len(samples)}) to train LoRA.")

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    val_count = max(32, min(256, len(samples) // 12))
    val_samples = samples[:val_count]
    train_samples = samples[val_count:]
    print(f"[split] train={len(train_samples)} val={len(val_samples)} epochs={args.epochs} bs={args.batch_size}")

    base_val_nll, base_val_logz = evaluate_val(base, None, val_samples)
    print(f"[val-base] surface_nll={base_val_nll:.4f} logz_rmse={base_val_logz:.4f}")

    lora = LoraAdapterBank(base, rank=args.rank, seed=args.seed)
    total_steps = max(1, args.epochs * math.ceil(len(train_samples) / args.batch_size))
    warmup_steps = max(8, total_steps // 12)
    lr_sched = optim.join_schedules(
        [
            optim.linear_schedule(1e-6, args.lr, warmup_steps),
            optim.cosine_decay(args.lr, max(1, total_steps - warmup_steps), args.lr * 0.10),
        ],
        [warmup_steps],
    )
    opt = optim.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    best_val_nll = base_val_nll
    best_snapshot: Dict[str, np.ndarray] | None = None
    global_step = 0

    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train_samples)
        running_ce = 0.0
        running_kl = 0.0
        running_snlm = 0.0
        steps_in_window = 0

        for start in range(0, len(train_samples), args.batch_size):
            chunk = train_samples[start : start + args.batch_size]
            inp, tgt, ce_m, val_m = collate_batch(chunk)
            base_logits = mx.stop_gradient(forward_bi12l(base, inp, lora=None, lora_scale=0.0))
            mx.eval(base_logits)

            metrics_box: List[mx.array] = []

            def loss_fn(model: LoraAdapterBank) -> mx.array:
                logits = forward_bi12l(base, inp, lora=model, lora_scale=1.0)
                tot, ce_l, kl_l, snlm_l = compute_losses(
                    logits,
                    base_logits,
                    tgt,
                    ce_m,
                    val_m,
                    kl_weight=args.kl_weight,
                    snlm_weight=args.snlm_weight,
                )
                metrics_box.clear()
                metrics_box.extend([ce_l, kl_l, snlm_l])
                return tot

            loss, grads = nn.value_and_grad(lora, loss_fn)(lora)
            # Clip gradient L2 norm at 1.0 for numerical stability.
            grads, _ = optim.clip_grad_norm(grads, max_norm=1.0)
            opt.update(lora, grads)
            mx.eval(loss, lora.parameters(), opt.state, *metrics_box)

            ce_v = float(metrics_box[0].item())
            kl_v = float(metrics_box[1].item())
            snlm_v = float(metrics_box[2].item())
            if not (math.isfinite(ce_v) and math.isfinite(kl_v) and math.isfinite(snlm_v)):
                raise RuntimeError(f"Non-finite training metric at step {global_step}")

            running_ce += ce_v
            running_kl += kl_v
            running_snlm += snlm_v
            steps_in_window += 1
            global_step += 1

            if global_step % 40 == 0 or global_step == total_steps:
                elapsed = time.time() - t0
                print(
                    f"[step {global_step:4d}/{total_steps}] ep={epoch} "
                    f"ce={running_ce/steps_in_window:.4f} "
                    f"kl={running_kl/steps_in_window:.4f} "
                    f"snlm={running_snlm/steps_in_window:.4f} "
                    f"({elapsed:.1f}s)"
                )
                running_ce = running_kl = running_snlm = 0.0
                steps_in_window = 0

        val_nll, val_logz = evaluate_val(base, lora, val_samples)
        print(
            f"[val-ep{epoch}] surface_nll={val_nll:.4f} (base={base_val_nll:.4f}, "
            f"delta={val_nll - base_val_nll:+.4f}) logz_rmse={val_logz:.4f}"
        )
        if val_nll < best_val_nll:
            best_val_nll = val_nll
            best_snapshot = {}
            for idx in range(base.num_layers):
                p = f"model.layers.{idx}"
                for proj in PROJ_NAMES:
                    a, b = lora.get_ab(idx, proj)
                    best_snapshot[f"{p}.{proj}.lora_A"] = np.array(a.astype(mx.float16), dtype=np.float16)
                    best_snapshot[f"{p}.{proj}.lora_B"] = np.array(b.astype(mx.float16), dtype=np.float16)

    args.out_pack.mkdir(parents=True, exist_ok=True)
    lora_path = args.out_pack / "lora.safetensors"
    if best_snapshot is not None:
        st_save_np(best_snapshot, str(lora_path))
        n_tensors = len(best_snapshot)
    else:
        n_tensors = lora.export_safetensors(lora_path)

    manifest = {
        "format_version": "2.0",
        "id": "personal-user",
        "name": "个人本地习惯 LoRA",
        "description": "100% 本机离线 Apple Silicon MLX 自训 Rank-8 个人输入习惯 LoRA（锚定 BI-12L SOUP-50）",
        "version": "1.0.0",
        "base_model": "chime-qwen3-bi12l-snlm-36k",
        "routing": "always",
        "lora_scale": float(args.lora_scale),
        "has_lora": True,
        "has_safetensors": False,
        "has_dictionary": False,
        "private_pack": True,
    }
    (args.out_pack / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    size_mb = lora_path.stat().st_size / (1024 * 1024)
    print(
        f"[done] exported {args.out_pack} ({n_tensors} tensors, {size_mb:.2f} MB, "
        f"best_val_nll={best_val_nll:.4f} vs base={base_val_nll:.4f}) in {time.time() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
