#!/usr/bin/env python3
"""
M2-B (Colab L4): Warm-Start Quantization-Parity Rank-16 `Rewrite-LoRA v13` Training
(Multi-Task SFT + Asymmetric Anti-Deletion / Anti-History-Leak DPO + automatic `soup_30` merge)
on bit-exact `mlx-community/Qwen3-1.7B-4bit`.

Upgrades `v12 soup_30` with:
  - 1-token `KEEP` early-exit (`supports_keep_early_exit: true`, ~20–25 ms on clean utterances)
  - Read-only `[HISTORY]` multi-turn discourse context (`supports_history_context: true`, `max_seq_len=1024`)
  - Generalized Symbolic & Technical ITN (with everyday-prose non-ITN immunity)
  - Spoken character-disambiguation cues (`瓶口的瓶`) & short self-repairs / non-adjacent restarts
  - Automatic 70% SFT + 30% DPO LoRA parameter soup (`soup_30`) right on the GPU VM.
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
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file

REWRITE_SYSTEM_PROMPT = (
    "You are an inline text rewriting engine inside a keyboard input method.\n"
    "Output ONLY the rewritten text—no greetings, explanations, labels, or surrounding quotes.\n"
    "Preserve code blocks, inline code, URLs, file paths, numbers, identifiers, and technical casing "
    "unless the instruction explicitly asks to change them.\n"
    "Keep the original language unless the instruction asks to translate."
)

TARGET_MODULE_SUFFIXES: Tuple[str, ...] = (
    "self_attn.q_proj",
    "self_attn.v_proj",
    "self_attn.o_proj",
    "mlp.down_proj",
)

DPO_KIND_WEIGHTS: Dict[str, float] = {
    "clause_deletion": 5.0,
    "history_repetition": 5.0,
    "distractor_hallucination": 5.0,
    "over_itn_in_prose": 4.5,
    "midword_punct": 4.0,
    "dropped_en_period": 4.0,
    "false_keep": 4.0,
    "missed_disambiguation": 3.5,
    "missed_symbolic_itn": 3.5,
    "uncleaned_filler": 1.5,
    "verbose_polish_when_clean": 1.5,
}


def build_qwen3_chatml(user_input: str, instruction: str) -> str:
    return (
        f"<|im_start|>system\n{REWRITE_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\nInstruction: {instruction}\n\nText:\n{user_input}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def unpack_mlx_affine_4bit(
    weight_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    group_size: int = 64,
    out_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    out_f = int(weight_u32.shape[0])
    w_u64 = weight_u32.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    shifts = torch.arange(0, 32, 4, device=weight_u32.device, dtype=torch.int64)
    nibbles = ((w_u64.unsqueeze(-1) >> shifts) & 0xF).reshape(out_f, -1, group_size).float()
    deq = (nibbles * scales.float().unsqueeze(-1) + biases.float().unsqueeze(-1)).reshape(out_f, -1)
    return deq.to(out_dtype)


def load_bit_exact_mlx_4bit_student(
    mlx_repo_id: str, device: torch.device, model_dtype: torch.dtype = torch.bfloat16
) -> Tuple[nn.Module, pathlib.Path, int]:
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModelForCausalLM

    snap = pathlib.Path(snapshot_download(mlx_repo_id))
    cfg_raw = json.loads((snap / "config.json").read_text("utf-8"))
    qcfg = cfg_raw.get("quantization") or cfg_raw.get("quantization_config") or {}
    gs = int(qcfg.get("group_size", 64))
    bits = int(qcfg.get("bits", 4))
    assert bits == 4, f"Expected 4-bit MLX base, got bits={bits}"

    clean_cfg = {k: v for k, v in cfg_raw.items() if k not in ("quantization", "quantization_config")}
    with tempfile.TemporaryDirectory() as td:
        (pathlib.Path(td) / "config.json").write_text(json.dumps(clean_cfg), encoding="utf-8")
        hf_cfg = AutoConfig.from_pretrained(td)
    hf_cfg._attn_implementation = "sdpa"
    student = AutoModelForCausalLM.from_config(hf_cfg, torch_dtype=model_dtype)

    st_files = sorted(snap.glob("*.safetensors"))
    assert st_files, f"No safetensors found in {snap}"
    raw_sd: Dict[str, torch.Tensor] = {}
    for sf in st_files:
        raw_sd.update(load_file(str(sf), device="cpu"))

    unpacked: Dict[str, torch.Tensor] = {}
    n_unpacked = 0
    seen_prefixes: set[str] = set()
    for k in list(raw_sd.keys()):
        if k.endswith(".scales"):
            prefix = k[: -len(".scales")]
            seen_prefixes.add(prefix)
            unpacked[f"{prefix}.weight"] = unpack_mlx_affine_4bit(
                raw_sd[f"{prefix}.weight"],
                raw_sd[f"{prefix}.scales"],
                raw_sd[f"{prefix}.biases"],
                group_size=gs,
                out_dtype=model_dtype,
            )
            n_unpacked += 1
    for k, v in raw_sd.items():
        if k.endswith((".scales", ".biases")):
            continue
        if k.endswith(".weight") and k[: -len(".weight")] in seen_prefixes:
            continue
        unpacked[k] = v.to(model_dtype)

    missing, unexpected = student.load_state_dict(unpacked, strict=False)
    assert not unexpected, f"Unexpected keys loading MLX 4-bit base: {unexpected[:8]}"
    bad_missing = [m for m in missing if m != "lm_head.weight"]
    assert not bad_missing, f"Missing keys loading MLX 4-bit base: {bad_missing[:8]}"
    if hasattr(student, "tie_weights"):
        student.tie_weights()
    student = student.to(device)
    print(f"[Bit-Exact MLX-4bit Base] Loaded {mlx_repo_id}: unpacked={n_unpacked} tensors (gs={gs})", flush=True)
    return student, snap, n_unpacked


def load_warm_start_lora(model: nn.Module, st_path: pathlib.Path, device: torch.device) -> int:
    sd = load_file(str(st_path), device="cpu")
    loaded = 0
    for name, mod in model.named_modules():
        if not isinstance(mod, LoraLinearWrapper):
            continue
        ka, kb = f"{name}.lora_A.weight", f"{name}.lora_B.weight"
        if ka in sd and kb in sd:
            assert tuple(sd[ka].shape) == tuple(mod.lora_A.shape), f"Shape mismatch {ka}"
            assert tuple(sd[kb].shape) == tuple(mod.lora_B.shape), f"Shape mismatch {kb}"
            with torch.no_grad():
                mod.lora_A.copy_(sd[ka].float().to(device))
                mod.lora_B.copy_(sd[kb].float().to(device))
            loaded += 1
    assert loaded > 0, f"Zero LoRA modules matched {st_path}"
    print(f"[Warm-Start LoRA] Loaded {loaded} modules ({loaded * 2} tensors) from {st_path}", flush=True)
    return loaded


def affine_q4_dequant_g64(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    if w.ndim != 2 or w.shape[-1] % group_size != 0:
        return w
    orig = w.dtype
    wf = w.float()
    r, c = wf.shape
    g = wf.view(r, c // group_size, group_size)
    lo = g.amin(dim=-1, keepdim=True)
    hi = g.amax(dim=-1, keepdim=True)
    sc = ((hi - lo) / 15.0).clamp_min(1e-8)
    q = torch.round((g - lo) / sc).clamp(0.0, 15.0)
    return (q * sc + lo).view(r, c).to(orig)


class LoraLinearWrapper(nn.Module):
    def __init__(self, base: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        self.lora_A = nn.Parameter(torch.empty((rank, base.in_features), dtype=torch.float32, device=base.weight.device))
        self.lora_B = nn.Parameter(torch.zeros((base.out_features, rank), dtype=torch.float32, device=base.weight.device))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        delta = F.linear(F.linear(x.float(), self.lora_A), self.lora_B) * self.scale
        return out + delta.to(out.dtype)


def attach_quant_parity_lora(
    model: nn.Module,
    rank: int = 16,
    alpha: float = 32.0,
    group_size: int = 64,
    already_quantized: bool = False,
) -> int:
    for p in model.parameters():
        p.requires_grad_(False)
    if not already_quantized:
        with torch.no_grad():
            for name, mod in model.named_modules():
                if isinstance(mod, nn.Linear) and ("model.layers." in name or name.startswith("layers.")):
                    mod.weight.copy_(affine_q4_dequant_g64(mod.weight.data, group_size=group_size))

    attached = 0
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(name.endswith(sfx) for sfx in TARGET_MODULE_SUFFIXES):
            continue
        parent_name, _, child_name = name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        setattr(parent, child_name, LoraLinearWrapper(mod, rank=rank, alpha=alpha))
        attached += 1
    return attached


def build_v13_config(rank: int, alpha: float, n_tensors: int) -> Dict[str, Any]:
    return {
        "architecture": "qwen3_rewrite_lora",
        "version": "v13",
        "base_model": "Qwen/Qwen3-1.7B",
        "rank": rank,
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "target_modules": list(TARGET_MODULE_SUFFIXES),
        "tensors": n_tensors,
        "supports_self_repair_gate": True,
        "supports_unified_polish": True,
        "supports_history_context": True,
        "supports_keep_early_exit": True,
    }


def export_clean_lora_safetensors(
    model: nn.Module, out_dir: pathlib.Path, rank: int = 16, alpha: float = 32.0
) -> Tuple[pathlib.Path, int]:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for name, mod in model.named_modules():
        if isinstance(mod, LoraLinearWrapper):
            clean = name
            for bad in (".orig.", ".inner.", ".base."):
                assert bad not in clean, f"Unexpected wrapper prefix in LoRA key: {clean}"
            tensors[f"{clean}.lora_A.weight"] = mod.lora_A.detach().to(dtype=torch.float16, device="cpu").contiguous()
            tensors[f"{clean}.lora_B.weight"] = mod.lora_B.detach().to(dtype=torch.float16, device="cpu").contiguous()
    assert tensors, "Exported zero LoRA tensors!"
    st_path = out_dir / "rewrite_lora.safetensors"
    save_file(tensors, str(st_path))
    cfg = build_v13_config(rank, alpha, len(tensors))
    (out_dir / "rewrite_lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path, len(tensors)


def build_lora_soup(
    sft_st: pathlib.Path, dpo_st: pathlib.Path, out_dir: pathlib.Path, dpo_weight: float, rank: int, alpha: float
) -> pathlib.Path:
    """Computes same-basin linear weight interpolation `(1 - w) * SFT + w * DPO`."""
    sd_sft = load_file(str(sft_st), device="cpu")
    sd_dpo = load_file(str(dpo_st), device="cpu")
    assert set(sd_sft.keys()) == set(sd_dpo.keys()), "Soup key mismatch between SFT and DPO!"
    w_sft = 1.0 - dpo_weight
    merged = {
        k: (sd_sft[k].float() * w_sft + sd_dpo[k].float() * dpo_weight).to(torch.float16).contiguous()
        for k in sd_sft
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    st_path = out_dir / "rewrite_lora.safetensors"
    save_file(merged, str(st_path))
    cfg = build_v13_config(rank, alpha, len(merged))
    cfg["soup_dpo_weight"] = dpo_weight
    (out_dir / "rewrite_lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path


def tokenize_sft_example(
    tok: Any, prompt_text: str, target_text: str, eos_id: int, max_len: int = 1024
) -> Optional[Tuple[List[int], List[int]]]:
    p_ids = tok.encode(prompt_text, add_special_tokens=False)
    t_ids = tok.encode(target_text, add_special_tokens=False) + [eos_id]
    if not p_ids or not t_ids or len(p_ids) + len(t_ids) > max_len:
        return None
    input_ids = p_ids + t_ids
    labels = [-100] * len(p_ids) + t_ids
    return input_ids, labels


def compute_response_logp(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    valid = shift_labels != -100
    safe_labels = shift_labels.clamp_min(0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    tok_lp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)
    return (tok_lp * valid.float()).sum(dim=-1)


def compute_weighted_dpo_loss(
    policy_chosen_lp: torch.Tensor,
    policy_rejected_lp: torch.Tensor,
    ref_chosen_lp: torch.Tensor,
    ref_rejected_lp: torch.Tensor,
    weights: torch.Tensor,
    beta: float = 0.15,
    sft_nll_bonus: float = 0.15,
    chosen_tok_counts: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    margin = beta * ((policy_chosen_lp - ref_chosen_lp) - (policy_rejected_lp - ref_rejected_lp))
    dpo = -F.logsigmoid(margin) * weights
    if chosen_tok_counts is not None and sft_nll_bonus > 0.0:
        nll = (-policy_chosen_lp / chosen_tok_counts.clamp_min(1.0)) * sft_nll_bonus
        return (dpo + nll).mean()
    return dpo.mean()


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 5s)."""
    t0 = time.perf_counter()
    torch.manual_seed(0)

    class TinyBlock(nn.Module):
        def __init__(self, d: int) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn.q_proj(x) + self.self_attn.v_proj(x)
            return x + self.self_attn.o_proj(h) + self.mlp.down_proj(x)

    class TinyLM(nn.Module):
        def __init__(self, vocab: int = 128, d: int = 64) -> None:
            super().__init__()
            self.model = nn.Module()
            self.model.embed_tokens = nn.Embedding(vocab, d)
            self.model.layers = nn.ModuleList([TinyBlock(d), TinyBlock(d)])
            self.lm_head = nn.Linear(d, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
            h = self.model.embed_tokens(input_ids)
            for layer in self.model.layers:
                h = layer(h)
            return self.lm_head(h)

    lm = TinyLM()
    attached = attach_quant_parity_lora(lm, rank=8, alpha=16.0, group_size=64)
    assert attached == 8
    trainable = [p for p in lm.parameters() if p.requires_grad]
    frozen = [p for p in lm.parameters() if not p.requires_grad]
    assert len(trainable) == 16 and len(frozen) > 0

    opt = torch.optim.AdamW(trainable, lr=1e-3)
    x = torch.randint(0, 128, (2, 12))
    labels = x.clone()
    labels[:, :5] = -100

    loss_sft = F.cross_entropy(lm(x)[:, :-1, :].reshape(-1, 128), labels[:, 1:].reshape(-1), ignore_index=-100)
    assert torch.isfinite(loss_sft)
    loss_sft.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in trainable)
    assert all(p.grad is None for p in frozen)
    opt.step()
    opt.zero_grad()

    with tempfile.TemporaryDirectory() as td:
        sft_dir = pathlib.Path(td) / "sft"
        dpo_dir = pathlib.Path(td) / "dpo"
        soup_dir = pathlib.Path(td) / "soup_30"
        sft_st, n_t = export_clean_lora_safetensors(lm, sft_dir, rank=8, alpha=16.0)
        assert n_t == 16

        x_rej = torch.randint(0, 128, (2, 12))
        l_rej = x_rej.clone()
        l_rej[:, :5] = -100
        c_lp = compute_response_logp(lm(x), labels)
        r_lp = compute_response_logp(lm(x_rej), l_rej)
        loss_dpo = compute_weighted_dpo_loss(
            c_lp, r_lp, c_lp.detach(), r_lp.detach(),
            weights=torch.tensor([5.0, 4.5]),
            chosen_tok_counts=(labels[:, 1:] != -100).sum(dim=-1).float(),
        )
        assert torch.isfinite(loss_dpo)
        loss_dpo.backward()
        opt.step()

        dpo_st, _ = export_clean_lora_safetensors(lm, dpo_dir, rank=8, alpha=16.0)
        soup_st = build_lora_soup(sft_st, dpo_st, soup_dir, dpo_weight=0.30, rank=8, alpha=16.0)
        cfg = json.loads((soup_dir / "rewrite_lora_config.json").read_text("utf-8"))
        assert cfg["supports_history_context"] is True and cfg["supports_keep_early_exit"] is True
        reloaded = load_file(str(soup_st))
        assert len(reloaded) == 16
        assert all(v.dtype == torch.float16 and torch.isfinite(v).all() for v in reloaded.values())
    print(f"[SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s (sft={loss_sft.item():.3f}, dpo={loss_dpo.item():.3f})")


def write_progress(phase: str, step: int, total: int, loss: float) -> None:
    p = os.environ.get("COLT_PROGRESS")
    if not p:
        return
    try:
        pathlib.Path(p).write_text(
            json.dumps({"phase": phase, "step": step, "total": total, "loss": round(loss, 4)}),
            encoding="utf-8",
        )
    except Exception:
        pass


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Rewrite-LoRA v13 (Warm-Start SFT + Asymmetric DPO + Soup-30)")
    ap.add_argument("--sft-train", type=pathlib.Path, default=pathlib.Path("/content/v13_sft_train.jsonl"))
    ap.add_argument("--sft-val", type=pathlib.Path, default=pathlib.Path("/content/v13_sft_val.jsonl"))
    ap.add_argument("--dpo-pairs", type=pathlib.Path, default=pathlib.Path("/content/v13_dpo_pairs.jsonl"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_rewrite_v13"))
    ap.add_argument("--mlx-base-repo", type=str, default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--warm-start-lora", type=pathlib.Path, default=pathlib.Path("/content/rewrite_lora_v12_soup30.safetensors"))
    ap.add_argument("--sft-epochs", type=int, default=1)
    ap.add_argument("--max-sft-steps", type=int, default=900)
    ap.add_argument("--dpo-steps", type=int, default=350)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr-sft", type=float, default=6.0e-5)
    ap.add_argument("--lr-dpo", type=float, default=2.0e-5)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=float, default=32.0)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261206)

    from transformers import AutoTokenizer

    sft_rows = [json.loads(ln) for ln in args.sft_train.read_text("utf-8").splitlines() if ln.strip()]
    val_rows = [json.loads(ln) for ln in args.sft_val.read_text("utf-8").splitlines() if ln.strip()]
    dpo_rows = [json.loads(ln) for ln in args.dpo_pairs.read_text("utf-8").splitlines() if ln.strip()]
    assert len(sft_rows) >= 5000, f"Gate 0 FAIL: sft_rows={len(sft_rows)}"
    assert len(val_rows) >= 50, f"Gate 0 FAIL: val_rows={len(val_rows)}"
    assert len(dpo_rows) >= 1000, f"Gate 0 FAIL: dpo_rows={len(dpo_rows)}"
    print(f"[Gate 0] Loaded sft_train={len(sft_rows)} sft_val={len(val_rows)} dpo_pairs={len(dpo_rows)}", flush=True)

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    print(f"[GPU] {torch.cuda.get_device_name(0)} | amp_dtype={amp_dtype}", flush=True)

    model, snap, _ = load_bit_exact_mlx_4bit_student(args.mlx_base_repo, device, model_dtype=amp_dtype)
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=False)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    attached = attach_quant_parity_lora(model, rank=args.rank, alpha=args.alpha, group_size=64, already_quantized=True)
    assert attached == 28 * 4, f"Expected 112 LoRA modules on Qwen3-1.7B, got {attached}"
    if args.warm_start_lora and args.warm_start_lora.is_file():
        load_warm_start_lora(model, args.warm_start_lora, device)

    sft_enc: List[Tuple[List[int], List[int]]] = []
    for r in sft_rows:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        item = tokenize_sft_example(tok, p, r["output"], eos_id, max_len=args.max_seq_len)
        if item is not None:
            sft_enc.append(item)
    assert len(sft_enc) >= 4000, f"Gate 0 FAIL: tokenized sft_enc={len(sft_enc)}"

    val_enc: List[Tuple[List[int], List[int]]] = []
    for r in val_rows[:120]:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        item = tokenize_sft_example(tok, p, r["output"], eos_id, max_len=args.max_seq_len)
        if item is not None:
            val_enc.append(item)

    def collate_padded(batch: List[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mx_l = max(len(x[0]) for x in batch)
        ids = torch.full((len(batch), mx_l), pad_id, dtype=torch.long, device=device)
        lbs = torch.full((len(batch), mx_l), -100, dtype=torch.long, device=device)
        att = torch.zeros((len(batch), mx_l), dtype=torch.long, device=device)
        for bi, (inp, lab) in enumerate(batch):
            n = len(inp)
            ids[bi, :n] = torch.tensor(inp, dtype=torch.long, device=device)
            lbs[bi, :n] = torch.tensor(lab, dtype=torch.long, device=device)
            att[bi, :n] = 1
        return ids, lbs, att

    def eval_val_nll() -> float:
        model.eval()
        losses: List[float] = []
        with torch.no_grad():
            for i in range(0, len(val_enc), 4):
                ids, lbs, att = collate_padded(val_enc[i : i + 4])
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(input_ids=ids, attention_mask=att)
                    ls = F.cross_entropy(
                        out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                        lbs[:, 1:].reshape(-1),
                        ignore_index=-100,
                    )
                if torch.isfinite(ls):
                    losses.append(float(ls.item()))
        model.train()
        return sum(losses) / max(1, len(losses))

    base_val_nll = eval_val_nll()
    print(f"[Baseline Val NLL (v12 soup_30)] {base_val_nll:.4f}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr_sft, weight_decay=0.01)

    eff_bs = max(1, args.batch_size * args.grad_accum)
    planned_steps = (len(sft_enc) * args.sft_epochs) // eff_bs
    total_sft_steps = min(args.max_sft_steps, max(1, planned_steps))
    sched_sft = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_sft_steps, eta_min=args.lr_sft * 0.08)

    model.train()
    opt_step = 0
    t_sft0 = time.perf_counter()
    for ep in range(args.sft_epochs):
        # Length-bucketed microbatching: sort into tight length groups of `batch_size`, then
        # shuffle the microbatches so every grad_accum step mixes short + long sequences cleanly
        # while cutting `<pad>` FLOP waste by ~2x.
        sft_sorted = sorted(sft_enc, key=lambda x: len(x[0]))
        microbatches = [sft_sorted[j : j + args.batch_size] for j in range(0, len(sft_sorted), args.batch_size)]
        rng.shuffle(microbatches)
        opt.zero_grad()
        acc_loss = 0.0
        for mb_idx, batch in enumerate(microbatches):
            if opt_step >= total_sft_steps:
                break
            ids, lbs, att = collate_padded(batch)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                out = model(input_ids=ids, attention_mask=att)
                loss = F.cross_entropy(
                    out.logits[:, :-1, :].float().reshape(-1, out.logits.size(-1)),
                    lbs[:, 1:].reshape(-1),
                    ignore_index=-100,
                ) / args.grad_accum
            scaler.scale(loss).backward()
            acc_loss += float(loss.item())
            if (mb_idx + 1) % args.grad_accum == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                scaler.step(opt)
                scaler.update()
                sched_sft.step()
                opt.zero_grad()
                opt_step += 1
                if opt_step % 25 == 0 or opt_step <= 5 or opt_step == total_sft_steps:
                    el = (time.perf_counter() - t_sft0) / 60.0
                    print(
                        f"[SFT ep={ep+1} step={opt_step}/{total_sft_steps}] loss={acc_loss:.4f} "
                        f"lr={sched_sft.get_last_lr()[0]:.2e} elapsed={el:.1f}m",
                        flush=True,
                    )
                    write_progress("sft", opt_step, total_sft_steps, acc_loss)
                acc_loss = 0.0

    sft_val_nll = eval_val_nll()
    sft_dir = args.out_dir / "sft"
    sft_st, _ = export_clean_lora_safetensors(model, sft_dir, rank=args.rank, alpha=args.alpha)
    print(f"[SFT Complete] val_nll={sft_val_nll:.4f} (delta={sft_val_nll - base_val_nll:+.4f}) -> {sft_st}", flush=True)

    # Stage 2: Asymmetric Anti-Deletion + Anti-History-Repetition + Anti-Over-ITN DPO
    dpo_enc: List[Tuple[Tuple[List[int], List[int]], Tuple[List[int], List[int]], float]] = []
    for r in dpo_rows:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        c = tokenize_sft_example(tok, p, r["chosen"], eos_id, max_len=args.max_seq_len)
        j = tokenize_sft_example(tok, p, r["rejected"], eos_id, max_len=args.max_seq_len)
        if c is not None and j is not None:
            w = float(DPO_KIND_WEIGHTS.get(r.get("neg_kind", ""), 2.0))
            dpo_enc.append((c, j, w))
    rng.shuffle(dpo_enc)
    dpo_enc = dpo_enc[: args.dpo_steps * 4]
    print(f"[DPO] Precomputing frozen SFT reference logps for {len(dpo_enc)} pairs...", flush=True)

    model.eval()
    ref_lps: List[Tuple[float, float]] = []
    with torch.no_grad():
        for i in range(0, len(dpo_enc), 4):
            sl = dpo_enc[i : i + 4]
            c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
            r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                c_lp = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
                r_lp = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            for cl, rl in zip(c_lp.tolist(), r_lp.tolist()):
                ref_lps.append((cl, rl))

    opt_dpo = torch.optim.AdamW(trainable, lr=args.lr_dpo, weight_decay=0.01)
    n_dpo_steps = max(1, len(dpo_enc) // 4)
    sched_dpo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dpo, T_max=n_dpo_steps, eta_min=args.lr_dpo * 0.05)
    scaler_dpo = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    model.train()
    dpo_step = 0
    t_dpo0 = time.perf_counter()
    opt_dpo.zero_grad()
    for i in range(0, len(dpo_enc), 4):
        sl4 = dpo_enc[i : i + 4]
        rl4 = ref_lps[i : i + 4]
        step_dpo_loss = 0.0
        for mb in range(0, len(sl4), 2):
            sl = sl4[mb : mb + 2]
            rl_sl = rl4[mb : mb + 2]
            c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
            r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
            w_t = torch.tensor([x[2] for x in sl], dtype=torch.float32, device=device)
            ref_c = torch.tensor([x[0] for x in rl_sl], dtype=torch.float32, device=device)
            ref_r = torch.tensor([x[1] for x in rl_sl], dtype=torch.float32, device=device)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                pol_c = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
                pol_r = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
                loss = compute_weighted_dpo_loss(
                    pol_c, pol_r, ref_c, ref_r, w_t,
                    beta=0.15,
                    sft_nll_bonus=0.15,
                    chosen_tok_counts=(c_lbs[:, 1:] != -100).sum(dim=-1).float(),
                ) / max(1, (len(sl4) + 1) // 2)
            scaler_dpo.scale(loss).backward()
            step_dpo_loss += float(loss.item())
        scaler_dpo.unscale_(opt_dpo)
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        scaler_dpo.step(opt_dpo)
        scaler_dpo.update()
        sched_dpo.step()
        opt_dpo.zero_grad()
        dpo_step += 1
        if dpo_step % 25 == 0 or dpo_step <= 5 or dpo_step == n_dpo_steps:
            el = (time.perf_counter() - t_dpo0) / 60.0
            print(f"[DPO step={dpo_step}/{n_dpo_steps}] loss={step_dpo_loss:.4f} elapsed={el:.1f}m", flush=True)
            write_progress("dpo", dpo_step, n_dpo_steps, step_dpo_loss)

    dpo_dir = args.out_dir / "dpo"
    dpo_st, n_tensors = export_clean_lora_safetensors(model, dpo_dir, rank=args.rank, alpha=args.alpha)
    soup30_st = build_lora_soup(sft_st, dpo_st, args.out_dir / "soup_30", dpo_weight=0.30, rank=args.rank, alpha=args.alpha)
    soup50_st = build_lora_soup(sft_st, dpo_st, args.out_dir / "soup_50", dpo_weight=0.50, rank=args.rank, alpha=args.alpha)
    print(
        f"[COMPLETE] Exported {n_tensors} FP16 tensors:\n"
        f"  sft={sft_st}\n  dpo={dpo_st}\n  soup_30={soup30_st}\n  soup_50={soup50_st}",
        flush=True,
    )
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
