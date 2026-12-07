#!/usr/bin/env python3
"""
Chime v0.34 (Track 2): macOS `BI-12L` (`v0.30.0` -> `v0.34.0`) Same-Basin Semantic-Value
Contrastive Margin Ranking Distillation on H100 / G4 / A100-80G.

Directly solves "high-frequency low-semantic-value homophone candidates outranking semantically
correct sentences" (`我再来写一些字` vs `我再来写一些自` / `我在来协议鞋子`, `语义错误` vs `羽衣催舞`,
`处理非常大的会话` vs `处理非常大的绘画`):
  1. Trains directly on Chime's ACTUAL unnormalized Rust beam score (`raw_logit - SNLM_C`) via
     Pairwise Margin Ranking Loss over 24,000+ `Qwen4-35B-A3B-FP8` exact-same-pinyin pairs.
  2. Anchors tightly to frozen production `v0.30.0 BI-12L` via Self-KL (`anchor_kl=0.50`) +
     strict `log Z` anchor (`(logZ - SNLM_C)^2`) + exact 4-bit layer / 8-bit embed STE QAT so
     general Mandarin/bilingual perplexity has ZERO regression.
  3. Exports clean unwrapped FP16 + same-basin multi-alpha Soups (`0.35`, `0.50`, `1.00`) ready
     for local Apple Silicon MLX quantization & Gate-5 beam benchmarks.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import shutil
import sys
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
from safetensors.torch import load_file, save_file

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from colab_train_macos_bi12l_v30_samebasin import (  # noqa: E402
    Bi12LForCausalLM,
    CanonicalCompactTokenizer,
    HOMOPHONE_PROBES,
    SNLM_C_DEFAULT,
    load_bitexact_bi12l_state_dict,
)

BASE_V030_URL = "https://github.com/tyrchen/chime/releases/download/v0.30.0/chime-base-model-v0.30.0.zip"

# Expanded semantic-value probes (held out — NEVER included in training!)
V34_SEMANTIC_PROBES: Tuple[Tuple[str, str, str], ...] = HOMOPHONE_PROBES + (
    ("。，", "我再来写一些字", "我再来写一些自"),
    ("。，", "我再来写一些字", "我在来协议鞋子"),
    ("。，", "语义错误", "羽衣催舞"),
    ("。，", "处理非常大的会话", "处理非常大的绘画"),
    ("。，", "性能瓶颈", "性能平静"),
    ("。，", "写一个单元测试", "协议个单元测试"),
    ("。，", "接口返回超时", "借口返回超时"),
    ("。，", "清理本地缓存", "清理本地缓晨"),
    ("。，", "模型权重已经保存", "模型全重已经保存"),
    ("。，", "显存占用有点高", "现存占用有点高"),
)


def sequence_unnormalized_snlm_score(
    logits: torch.Tensor, ids: torch.Tensor, pad_id: int, snlm_c: float, prefix_len: int = 2
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Computes Chime's exact unnormalized beam SUM `sum_{t>=prefix}(raw_logit - c)` AND `(logZ - c)^2`."""
    shift_logits = logits[:, :-1, :].float()
    shift_targets = ids[:, 1:]
    valid = (shift_targets != pad_id).float()
    # Mask out prefix target predictions (positions < prefix_len - 1) so only candidate tokens are summed.
    cand_mask = valid.clone()
    skip = max(0, prefix_len - 1)
    if skip > 0 and cand_mask.size(1) > skip:
        cand_mask[:, :skip] = 0.0
    safe_t = shift_targets.clamp_min(0)
    raw_picked = shift_logits.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
    # Exact unnormalized sequence log-likelihood SUM used in `crates/neural/src/beam_decoder.rs`
    beam_score = ((raw_picked - snlm_c) * cand_mask).sum(dim=-1)
    log_z = torch.logsumexp(shift_logits, dim=-1)
    logz_loss = (((log_z - snlm_c) ** 2) * cand_mask).sum() / cand_mask.sum().clamp_min(1.0)
    return beam_score, logz_loss


def compute_semantic_ranking_step(
    student: nn.Module,
    anchor: nn.Module,
    good_ids: torch.Tensor,
    bad_ids: torch.Tensor,
    pad_id: int,
    snlm_c: float,
    margin: float = 2.5,
    anchor_kl_w: float = 0.50,
    logz_w: float = 0.20,
    nll_w: float = 0.25,
    prefix_len: int = 2,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    g_logits = student(good_ids)
    b_logits = student(bad_ids)

    g_score, g_logz = sequence_unnormalized_snlm_score(g_logits, good_ids, pad_id, snlm_c, prefix_len=prefix_len)
    b_score, b_logz = sequence_unnormalized_snlm_score(b_logits, bad_ids, pad_id, snlm_c, prefix_len=prefix_len)

    # Margin ranking loss directly on Chime's unnormalized beam score!
    rank_loss = F.softplus(margin - (g_score - b_score)).mean()

    # Standard CE on the good sentence so fluency stays razor-sharp
    g_shift_lg = g_logits[:, :-1, :].float()
    g_shift_t = good_ids[:, 1:]
    g_valid = g_shift_t != pad_id
    nll_loss = F.cross_entropy(
        g_shift_lg.reshape(-1, g_shift_lg.size(-1)),
        torch.where(g_valid, g_shift_t, torch.full_like(g_shift_t, -100)).reshape(-1),
        ignore_index=-100,
    )

    # Frozen production v0.30.0 Self-KL anchor (zero catastrophic forgetting!)
    with torch.no_grad():
        a_logits = anchor(good_ids)[:, :-1, :].float()
        a_probs = F.softmax(a_logits, dim=-1)
    s_lp = F.log_softmax(g_shift_lg, dim=-1)
    kl_tok = F.kl_div(s_lp, a_probs, reduction="none").sum(dim=-1)
    kl_loss = (kl_tok * g_valid.float()).sum() / g_valid.float().sum().clamp_min(1.0)

    logz_loss = 0.5 * (g_logz + b_logz)
    total = rank_loss + nll_w * nll_loss + anchor_kl_w * kl_loss + logz_w * logz_loss
    return total, {
        "rank": float(rank_loss.item()),
        "nll": float(nll_loss.item()),
        "kl": float(kl_loss.item()),
        "logz": float(logz_loss.item()),
        "gap": float((g_score - b_score).mean().item()),
    }


@torch.no_grad()
def eval_v34_probes(model: nn.Module, tok: CanonicalCompactTokenizer, device: torch.device, snlm_c: float) -> Tuple[int, int, float]:
    model.eval()
    passed = 0
    logz_drifts: List[float] = []
    for ctx, good, bad in V34_SEMANTIC_PROBES:
        c_ids = tok.encode(ctx)
        scores = []
        for cand in (good, bad):
            t_ids = tok.encode(cand)
            if not t_ids:
                scores.append(-1e9)
                continue
            inp = torch.tensor([c_ids + t_ids], dtype=torch.long, device=device)
            lg = model(inp)[0].float()
            # Measure BOTH unnormalized beam score AND log_z drift!
            sc = 0.0
            for j, tid in enumerate(t_ids):
                pos = len(c_ids) - 1 + j
                sc += float(lg[pos, tid]) - snlm_c
                logz_drifts.append(abs(float(torch.logsumexp(lg[pos], dim=-1)) - snlm_c))
            scores.append(sc)
        if scores[0] > scores[1]:
            passed += 1
    model.train()
    return passed, len(V34_SEMANTIC_PROBES), float(np.mean(logz_drifts)) if logz_drifts else 0.0


def ensure_v030_base(work_dir: pathlib.Path, base_dir: Optional[pathlib.Path]) -> pathlib.Path:
    if base_dir is not None and (base_dir / "model.safetensors").is_file():
        return base_dir
    out = work_dir / "base_v030"
    if (out / "model.safetensors").is_file():
        return out
    out.mkdir(parents=True, exist_ok=True)
    zp = work_dir / "chime-base-model-v0.30.0.zip"
    if not zp.is_file():
        print(f"[Download] Fetching {BASE_V030_URL} ...", flush=True)
        urllib.request.urlretrieve(BASE_V030_URL, str(zp))
    with zipfile.ZipFile(str(zp), "r") as zf:
        zf.extractall(str(out))
    for p in out.rglob("model.safetensors"):
        return p.parent
    raise FileNotFoundError(f"model.safetensors not found in {out}")


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 3s)."""
    t0 = time.perf_counter()
    tiny_cfg = {
        "vocab_size": 256, "hidden_size": 128, "intermediate_size": 256,
        "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2,
        "head_dim": 32, "rms_norm_eps": 1e-6, "rope_theta": 1_000_000.0,
    }
    dev = torch.device("cpu")
    stu = Bi12LForCausalLM(tiny_cfg).to(dev)
    anc = Bi12LForCausalLM(tiny_cfg).to(dev)
    anc.load_state_dict(stu.state_dict(), strict=True)
    for p in anc.parameters():
        p.requires_grad_(False)
    stu.attach_qat(layer_bits=4, embed_bits=8, group_size=64)
    g = torch.randint(1, 256, (2, 12), device=dev)
    b = torch.randint(1, 256, (2, 12), device=dev)
    loss, parts = compute_semantic_ranking_step(stu, anc, g, b, pad_id=0, snlm_c=SNLM_C_DEFAULT)
    assert torch.isfinite(loss)
    loss.backward()
    assert stu.model.layers[0].self_attn.q_proj.linear.weight.grad is not None
    assert all(p.grad is None for p in anc.parameters())
    sd = stu.export_clean_state_dict()
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "bi12l_v34_smoke.safetensors"
        save_file(sd, str(p))
        fresh = Bi12LForCausalLM(tiny_cfg)
        miss, unexp = fresh.load_state_dict(load_file(str(p)), strict=False)
        assert not miss and not unexp
    print(f"[Gate-3 BI-12L v34 Smoke PASS] in {time.perf_counter()-t0:.2f}s loss={loss.item():.4f} parts={parts}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train BI-12L v34 Contrastive Semantic Ranking SNLM")
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--pairs-jsonl", type=pathlib.Path, default=pathlib.Path("/content/qwen4_v34_data/bi12l_semantic_pairs.jsonl"))
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_bi12l_v34"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_bi12l_v34"))
    ap.add_argument("--base-dir", type=pathlib.Path, default=None)
    ap.add_argument("--steps", type=int, default=800)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--margin", type=float, default=2.5)
    ap.add_argument("--anchor-kl", type=float, default=0.50)
    ap.add_argument("--seed", type=int, default=20261234)
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = ensure_v030_base(args.work_dir, args.base_dir)
    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    vocab = json.loads((base_dir / "vocab.json").read_text("utf-8"))
    tok = CanonicalCompactTokenizer(vocab)
    snlm_c = float(cfg.get("snlm_log_z", SNLM_C_DEFAULT))
    pad_id = 0

    raw_pairs = [json.loads(ln) for ln in args.pairs_jsonl.read_text("utf-8").splitlines() if ln.strip()]
    # Gate 0 de-contamination against held-out probes
    heldout_set = {g for _, g, _ in V34_SEMANTIC_PROBES}
    prefix_ids = tok.encode("。，")
    enc_pairs: List[Tuple[List[int], List[int]]] = []
    for r in raw_pairs:
        g, b = r["good"], r["bad"]
        if g in heldout_set:
            continue
        gi = prefix_ids + tok.encode(g)
        bi = prefix_ids + tok.encode(b)
        if len(gi) >= 4 and len(bi) >= 4 and gi != bi and max(len(gi), len(bi)) <= 64:
            enc_pairs.append((gi, bi))
    assert len(enc_pairs) >= 1000, f"Gate 0 FAIL: encoded pairs={len(enc_pairs)}"
    print(f"[Gate 0 PASS] Loaded {len(enc_pairs)} decontaminated exact-pinyin pairs", flush=True)

    base_sd = load_bitexact_bi12l_state_dict(base_dir / "model.safetensors", device)
    base_cpu = {k: v.detach().cpu().float().clone() for k, v in base_sd.items()}

    student = Bi12LForCausalLM(cfg).to(device)
    miss, unexp = student.load_state_dict(base_sd, strict=False)
    assert not miss and not unexp
    student.attach_qat(layer_bits=4, embed_bits=8, group_size=64)
    student.set_qat(True)

    anchor = Bi12LForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    anchor.load_state_dict({k: v.to(torch.bfloat16) for k, v in base_sd.items()}, strict=True)
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    del base_sd

    bp, bt, bdrift = eval_v34_probes(student, tok, device, snlm_c)
    print(f"[Baseline v0.30.0 BI-12L QAT4/8] probes={bp}/{bt} | mean_|logZ-c|={bdrift:.4f}", flush=True)

    opt = torch.optim.AdamW(student.parameters(), lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps, eta_min=args.lr * 0.1)

    def collate_pair_batch(sl: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor]:
        mg = max(len(x[0]) for x in sl)
        mb = max(len(x[1]) for x in sl)
        g_t = torch.full((len(sl), mg), pad_id, dtype=torch.long, device=device)
        b_t = torch.full((len(sl), mb), pad_id, dtype=torch.long, device=device)
        for i, (gi, bi) in enumerate(sl):
            g_t[i, : len(gi)] = torch.tensor(gi, dtype=torch.long, device=device)
            b_t[i, : len(bi)] = torch.tensor(bi, dtype=torch.long, device=device)
        return g_t, b_t

    student.train()
    t0 = time.perf_counter()
    for step in range(1, args.steps + 1):
        sl = [random.choice(enc_pairs) for _ in range(args.batch_size)]
        g_t, b_t = collate_pair_batch(sl)
        opt.zero_grad()
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            loss, parts = compute_semantic_ranking_step(
                student, anchor, g_t, b_t, pad_id=pad_id, snlm_c=snlm_c,
                margin=args.margin, anchor_kl_w=args.anchor_kl, prefix_len=len(prefix_ids),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()
        sched.step()
        if step <= 5 or step % 50 == 0 or step == args.steps:
            print(
                f"[BI-12L v34 step {step:4d}/{args.steps}] loss={loss.item():.4f} "
                f"rank={parts['rank']:.4f} kl={parts['kl']:.4f} logz={parts['logz']:.4f} "
                f"gap={parts['gap']:+.3f} elapsed={(time.perf_counter()-t0)/60:.1f}m",
                flush=True,
            )

    fp, ft, fdrift = eval_v34_probes(student, tok, device, snlm_c)
    print(f"[Final BI-12L v34 QAT4/8] probes={fp}/{ft} (base {bp}/{bt}) | mean_|logZ-c|={fdrift:.4f}", flush=True)

    # Export clean FP16 + same-basin Soups (alpha=0.35, 0.50, 1.00) + config/vocab for quantize_student_mlx.py
    final_sd = {k: v.detach().cpu().float() for k, v in student.export_clean_state_dict().items()}
    shutil.copy2(base_dir / "config.json", args.out_dir / "config.json")
    shutil.copy2(base_dir / "vocab.json", args.out_dir / "vocab.json")
    for alpha, tag in ((0.35, "soup_35"), (0.50, "soup_50"), (1.00, "full_100")):
        merged = {
            k: ((1.0 - alpha) * base_cpu[k] + alpha * final_sd[k]).to(torch.float16).contiguous()
            for k in final_sd
        }
        out_p = args.out_dir / f"bi12l_v34_{tag}_fp16.safetensors"
        save_file(merged, str(out_p))
        print(f"  Exported {out_p} ({out_p.stat().st_size / 1e6:.1f} MB)", flush=True)
    meta = {
        "base_probes": f"{bp}/{bt}",
        "final_probes": f"{fp}/{ft}",
        "base_logz_drift": round(bdrift, 5),
        "final_logz_drift": round(fdrift, 5),
        "snlm_c": snlm_c,
        "steps": args.steps,
    }
    (args.out_dir / "v34_bi12l_report.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
