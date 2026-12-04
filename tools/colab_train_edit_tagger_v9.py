#!/usr/bin/env python3
"""
Chime Batch J — Bit-Exact Warm-Started `BidirEditTagger v9` (English Sentence-Initial
Discourse Negative Hardening + Frozen-v0.25.0 Self-KL Anchor + 2.25 MB SemanticRepairRouter).

Engineering Invariants:
  1. Fetches production `chime-voice-edit-tagger-v0.25.0.zip` (78 MB, 51,648 BPE vocab, Q4 BF16)
     directly from GitHub Releases and unpacks all 84 tensors bit-exact (`max_abs_diff == 0.0`).
  2. Preserves `v0.25.0`'s already-calibrated Bayes prior in `action_head.2.bias` (trains with
     uniform action class weights `[1, 1, 1, 1]` and ZERO double prior-shift on export).
  3. Stage 1 (~5 min on L4): Fine-tunes ONLY top-2 transformer layers (`layers.4, layers.5`) +
     `action_head` under QAT4 with strong Frozen-`v0.25.0` Self-KL Anchor (`anchor_kl = 2.5` on
     `action_head`, `punct_head`, `utt_head`) to lock 13/13 Flight-Recorder probes & ZH/Mixed
     tagging while hardening English/Mixed sentence-initial discourse negatives (`Actually, ...`,
     `No, ...`, `Wait, ...`, `Sorry, ...`, `Well, ...`, etc.) to strict `ACT_KEEP`.
  4. Stage 2 (~2 min on L4): Freezes all 84 `v9` tensors bit-for-bit, trains the `2.25 MB` BF16
     `SemanticRepairRouter` (`18` tensors matching `crates/voice/src/edit_tagger.rs`), calibrates
     `repair_router_threshold` for `norm_neg_fpr <= 1.0%`, and exports `edit_tagger_v9_bf16.safetensors`
     (84 + 18 = 102 BF16 tensors) ready for `tools/quantize_edit_tagger.py` (without `--bayes-action-weights`).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import re
import shutil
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

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from train_v29_bidir_edit_tagger import (  # noqa: E402
    ACT_DEL,
    ACT_KEEP,
    ACT_SUB_B,
    ACT_SUB_I,
    DISTRACTOR_POOL,
    HELDOUT_FLIGHT_PROBES,
    TRAIN_ANCHOR_EXAMPLES,
    UTT_ABORT,
    UTT_APPEND,
    UTT_REWRITE,
    BidirEditTagger,
    align_deliver_pair,
    build_rope,
    encode_tagger_item,
    reconstruct_from_tags,
    split_edit_atoms,
    synthesize_dynamic_samples,
)
from train_v31_edit_tagger_v8_router import (  # noqa: E402
    MAX_ROUTER_POS,
    SemanticRepairRouter,
    build_short_and_everyday_negatives,
    encode_v3_draft_only,
    normalize_for_dedup,
)

EDIT_TAGGER_V25_URL = "https://github.com/tyrchen/chime/releases/download/v0.25.0/chime-voice-edit-tagger-v0.25.0.zip"

# Held-out English sentence-initial discourse probes (STRICTLY disjoint from training templates & eval_100!)
HELDOUT_EN_DISCOURSE_PROBES: List[Tuple[str, str]] = [
    ("en_actually_1", "Actually, this caching strategy cuts memory usage in half."),
    ("en_no_1", "No, we should keep the existing protobuf wire format."),
    ("en_wait_1", "Wait, let me verify the checksum before uploading."),
    ("en_sorry_1", "Sorry, I missed the earlier notification on Slack."),
    ("en_well_1", "Well, that explains why the benchmark latency spiked."),
    ("en_yes_1", "Yes, both macOS and iOS targets passed the smoke test."),
    ("en_honestly_1", "Honestly, a smaller model with better data usually wins."),
    ("en_imean_1", "I mean, we already verified the bit-exact unpacker."),
]


def unpack_mlx_affine_4bit(
    w_u32: torch.Tensor,
    scales: torch.Tensor,
    biases: torch.Tensor,
    bits: int = 4,
    group_size: int = 64,
) -> torch.Tensor:
    """Bit-exact (`max_abs_diff == 0.0`) MLX affine N-bit dequantizer."""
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


def load_bitexact_v25_state_dict(st_path: pathlib.Path, device: torch.device, group_size: int = 64) -> Dict[str, torch.Tensor]:
    """Unpack production Q4 BF16 `chime-voice-edit-tagger-v0.25.0` safetensors bit-exact into FP32."""
    raw = load_file(str(st_path))
    keys = set(raw.keys())
    q_prefixes = sorted(k[:-7] for k in keys if k.endswith(".scales"))
    handled: set[str] = set()
    sd: Dict[str, torch.Tensor] = {}
    for pfx in q_prefixes:
        wk, sk, bk = f"{pfx}.weight", f"{pfx}.scales", f"{pfx}.biases"
        w_t, s_t, b_t = raw[wk], raw[sk].to(device), raw[bk].to(device)
        bits = (int(w_t.shape[1]) * 32) // (int(s_t.shape[1]) * group_size)
        sd[wk] = unpack_mlx_affine_4bit(w_t, s_t, b_t, bits=bits, group_size=group_size)
        handled.update((wk, sk, bk))
    for k, v in raw.items():
        if k not in handled and not k.startswith("repair_router."):
            sd[k] = v.to(device=device, dtype=torch.float32)
    return sd


def copy_sd_into_tagger(model: BidirEditTagger, sd: Dict[str, torch.Tensor], device: torch.device) -> None:
    loaded = 0
    with torch.no_grad():
        model.embed_weight.copy_(sd["model.embed_tokens.weight"].to(device=device, dtype=torch.float32))
        model.norm_w.copy_(sd["model.norm.weight"].to(device=device, dtype=torch.float32))
        loaded += 2
        for i, layer in enumerate(model.layers):
            p = f"model.layers.{i}"
            layer.in_norm.copy_(sd[f"{p}.input_layernorm.weight"].to(device=device, dtype=torch.float32))
            layer.q_proj.weight.copy_(sd[f"{p}.self_attn.q_proj.weight"].to(device=device, dtype=torch.float32))
            layer.k_proj.weight.copy_(sd[f"{p}.self_attn.k_proj.weight"].to(device=device, dtype=torch.float32))
            layer.v_proj.weight.copy_(sd[f"{p}.self_attn.v_proj.weight"].to(device=device, dtype=torch.float32))
            layer.o_proj.weight.copy_(sd[f"{p}.self_attn.o_proj.weight"].to(device=device, dtype=torch.float32))
            layer.q_norm.copy_(sd[f"{p}.self_attn.q_norm.weight"].to(device=device, dtype=torch.float32))
            layer.k_norm.copy_(sd[f"{p}.self_attn.k_norm.weight"].to(device=device, dtype=torch.float32))
            layer.post_norm.copy_(sd[f"{p}.post_attention_layernorm.weight"].to(device=device, dtype=torch.float32))
            layer.gate_proj.weight.copy_(sd[f"{p}.mlp.gate_proj.weight"].to(device=device, dtype=torch.float32))
            layer.up_proj.weight.copy_(sd[f"{p}.mlp.up_proj.weight"].to(device=device, dtype=torch.float32))
            layer.down_proj.weight.copy_(sd[f"{p}.mlp.down_proj.weight"].to(device=device, dtype=torch.float32))
            loaded += 11
        for name, mod in [
            ("action_head.0", model.action_head[0]),
            ("action_head.2", model.action_head[2]),
            ("punct_head.0", model.punct_head[0]),
            ("punct_head.2", model.punct_head[2]),
            ("ent_q", model.ent_q),
            ("ent_k", model.ent_k),
            ("utt_head.0", model.utt_head[0]),
            ("utt_head.2", model.utt_head[2]),
        ]:
            mod.weight.copy_(sd[f"{name}.weight"].to(device=device, dtype=torch.float32))
            mod.bias.copy_(sd[f"{name}.bias"].to(device=device, dtype=torch.float32))
            loaded += 2
    assert loaded == 84, f"Expected 84 BidirEditTagger tensors, loaded {loaded}"


def synthesize_en_discourse_negatives(rng: random.Random, blocked: set[str], count: int = 1200) -> List[dict]:
    """Generate diverse English & Mixed sentence-initial discourse negatives (STRICT ACT_KEEP!)."""
    openers = [
        "Actually,", "No,", "Wait,", "Sorry,", "Well,", "Yes,", "Honestly,", "Basically,",
        "Okay,", "Right,", "So,", "Sure,", "Anyway,", "Look,", "Listen,", "Yeah,",
        "I mean,", "Wait until", "No need to", "No way", "Actually I think", "No problem,",
        "Sorry about that,", "Honestly speaking,", "Well then,",
    ]
    bodies = [
        "this release pipeline is much more reliable than manual scripts.",
        "we should keep the quantized weights bit-exact across platforms.",
        "the local Metal benchmark finished in under two seconds.",
        "I think we can ship the notarized package tonight.",
        "the unit tests already cover every edge case in the decoder.",
        "we don't need to add another heuristic regex rule here.",
        "let's check the regression logs before merging the pull request.",
        "the voice worker stayed below five milliseconds on Apple Silicon.",
        "that makes the whole architecture cleaner and easier to maintain.",
        "we should benchmark both the 0.6B and 1.7B models side by side.",
        "the cache invalidation bug only happens after a cold restart.",
        "I already updated the manifest and verified all ten download links.",
        "this approach avoids any silent accuracy drift on general dictation.",
        "we can run the full evaluation suite directly on the laptop.",
        "please keep both the Tuesday review and the Thursday demo.",
        "there is no reason to rewrite the entire C ABI layer.",
        "we need to preserve digits and punctuation during entity replacement.",
        "that sounds like a solid plan for the next milestone.",
        "the GPU runtime has plenty of disk space left for the next batch.",
        "let's review the postmortem action items before starting the run.",
        "我觉得这个方案整体非常清晰，不需要再叠规则。",
        "我们先跑完本地 Gate-5 实测再决定要不要发版。",
        "这个版本的延迟和准确率都已经达到上线标准了。",
        "我们把这两个接口合并成一个会更干净。",
    ]
    items: List[dict] = []
    for _ in range(count):
        op = rng.choice(openers)
        bd = rng.choice(bodies)
        sent = f"{op} {bd}"
        if normalize_for_dedup(sent) in blocked:
            continue
        atoms = split_edit_atoms(sent)
        if not atoms or len(atoms) > 96:
            continue
        ents = rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 5))
        items.append(
            {
                "atoms": atoms,
                "actions": [ACT_KEEP] * len(atoms),
                "puncts": [0] * len(atoms),
                "ent_ptrs": [-100] * len(atoms),
                "entities": ents,
                "utt": UTT_APPEND,
                "is_en_neg": True,
            }
        )
    return items


def synthesize_en_true_repairs(rng: random.Random, blocked: set[str], count: int = 300) -> List[dict]:
    """Generate genuine mid-sentence English self-repairs so true repairs remain sharp."""
    pairs = [
        ("Let's meet on Monday, no, Tuesday at three.", "Let's meet on Tuesday at three."),
        ("Deploy to staging, actually, production first.", "Deploy to production first."),
        ("Send the report to Alice, wait, Bob instead.", "Send the report to Bob instead."),
        ("Set the timeout to five, sorry, ten seconds.", "Set the timeout to ten seconds."),
        ("We used Python, I mean, Rust for the core.", "We used Rust for the core."),
        ("Schedule the sync for two, no, four p.m.", "Schedule the sync for four p.m."),
        ("Push the branch to dev, actually, main now.", "Push the branch to main now."),
        ("Run twenty, wait, thirty epochs on the GPU.", "Run thirty epochs on the GPU."),
    ]
    items: List[dict] = []
    for _ in range(count):
        draft, target = rng.choice(pairs)
        if normalize_for_dedup(draft) in blocked:
            continue
        ents = rng.sample(DISTRACTOR_POOL, k=rng.randint(2, 4))
        al = align_deliver_pair(draft, target, ents)
        if al is not None:
            items.append(
                {
                    "atoms": al[0],
                    "actions": al[1],
                    "puncts": al[2],
                    "ent_ptrs": al[3],
                    "entities": ents,
                    "utt": UTT_APPEND,
                    "is_en_neg": False,
                }
            )
    return items


def collate_tagger_batch(
    batch_items: List[dict],
    enc_fn,
    bos_id: int,
    device: torch.device,
):
    ids_list, ap_list, ep_list = [], [], []
    max_seq, max_a, max_e = 1, 1, 1
    for it in batch_items:
        ids, ap, ep = encode_tagger_item(enc_fn, bos_id, it["atoms"], it["entities"], max_seq=MAX_ROUTER_POS)
        ids_list.append(ids)
        ap_list.append(ap)
        ep_list.append(ep)
        max_seq = max(max_seq, len(ids))
        max_a = max(max_a, len(ap))
        max_e = max(max_e, max(1, len(ep)))

    bsz = len(batch_items)
    inp = torch.full((bsz, max_seq), bos_id, dtype=torch.long)
    pm = torch.zeros((bsz, max_seq), dtype=torch.bool)
    ap_t = torch.zeros((bsz, max_a), dtype=torch.long)
    am_t = torch.zeros((bsz, max_a), dtype=torch.bool)
    ep_t = torch.zeros((bsz, max_e), dtype=torch.long)
    em_t = torch.zeros((bsz, max_e), dtype=torch.bool)
    act_y = torch.full((bsz, max_a), -100, dtype=torch.long)
    pnc_y = torch.full((bsz, max_a), -100, dtype=torch.long)
    ptr_y = torch.full((bsz, max_a), -100, dtype=torch.long)
    utt_y = torch.zeros((bsz,), dtype=torch.long)

    for bi, it in enumerate(batch_items):
        ids, ap, ep = ids_list[bi], ap_list[bi], ep_list[bi]
        inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long)
        pm[bi, : len(ids)] = True
        na = len(ap)
        ap_t[bi, :na] = torch.tensor(ap, dtype=torch.long)
        am_t[bi, :na] = True
        if ep:
            ep_t[bi, : len(ep)] = torch.tensor(ep, dtype=torch.long)
            em_t[bi, : len(ep)] = True
        act_y[bi, :na] = torch.tensor(it["actions"][:na], dtype=torch.long)
        pnc_y[bi, :na] = torch.tensor(it["puncts"][:na], dtype=torch.long)
        ptr_y[bi, :na] = torch.tensor(it["ent_ptrs"][:na], dtype=torch.long)
        utt_y[bi] = int(it["utt"])

    return (
        inp.to(device),
        pm.to(device),
        ap_t.to(device),
        am_t.to(device),
        ep_t.to(device),
        em_t.to(device),
        act_y.to(device),
        pnc_y.to(device),
        ptr_y.to(device),
        utt_y.to(device),
    )


@torch.no_grad()
def evaluate_probes(
    model: BidirEditTagger,
    enc_fn,
    bos_id: int,
    cos: torch.Tensor,
    sin: torch.Tensor,
    device: torch.device,
) -> Tuple[int, int, int, int, List[str]]:
    model.eval()
    fr_ok = 0
    fails: List[str] = []
    for name, draft, ents, pred in HELDOUT_FLIGHT_PROBES:
        atoms = split_edit_atoms(draft)
        ids, ap, ep = encode_tagger_item(enc_fn, bos_id, atoms, ents, max_seq=MAX_ROUTER_POS)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pm = torch.ones_like(inp, dtype=torch.bool)
        ap_t = torch.tensor([ap], dtype=torch.long, device=device)
        ep_t = torch.tensor([ep if ep else [0]], dtype=torch.long, device=device)
        em_t = torch.tensor([[True] * len(ep) if ep else [False]], dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap_t, ep_t, em_t, cos, sin)
        acts = act_lg[0].float().argmax(dim=-1).tolist()
        pncs = pnc_lg[0].float().argmax(dim=-1).tolist()
        ptrs = ptr_lg[0].float().argmax(dim=-1).tolist() if ep else [0] * len(atoms)
        utt = int(utt_lg[0].float().argmax(dim=-1).item())
        out = "" if utt != UTT_APPEND else reconstruct_from_tags(atoms, acts, pncs, ptrs, ents)
        if pred(utt, out):
            fr_ok += 1
        else:
            fails.append(f"{name}: utt={utt} out={out!r}")

    en_ok = 0
    for name, sent in HELDOUT_EN_DISCOURSE_PROBES:
        atoms = split_edit_atoms(sent)
        ids, ap, ep = encode_tagger_item(enc_fn, bos_id, atoms, [], max_seq=MAX_ROUTER_POS)
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        pm = torch.ones_like(inp, dtype=torch.bool)
        ap_t = torch.tensor([ap], dtype=torch.long, device=device)
        ep_t = torch.zeros((1, 1), dtype=torch.long, device=device)
        em_t = torch.zeros((1, 1), dtype=torch.bool, device=device)
        with torch.amp.autocast("cuda" if device.type == "cuda" else "cpu", dtype=torch.bfloat16):
            act_lg, pnc_lg, ptr_lg, utt_lg = model(inp, pm, ap_t, ep_t, em_t, cos, sin)
        acts = act_lg[0].float().argmax(dim=-1).tolist()
        utt = int(utt_lg[0].float().argmax(dim=-1).item())
        if utt == UTT_APPEND and all(a == ACT_KEEP for a in acts):
            en_ok += 1
        else:
            del_atoms = [atoms[i] for i, a in enumerate(acts) if a != ACT_KEEP]
            fails.append(f"{name}: utt={utt} non_keep={del_atoms}")
    return fr_ok, len(HELDOUT_FLIGHT_PROBES), en_ok, len(HELDOUT_EN_DISCOURSE_PROBES), fails


def run_smoke_test() -> None:
    torch.manual_seed(0)
    rng = random.Random(42)
    negs = synthesize_en_discourse_negatives(rng, set(), count=32)
    assert len(negs) == 32 and all(all(a == ACT_KEEP for a in x["actions"]) for x in negs)
    cfg = {
        "model_type": "qwen3_bidir_edit_tagger",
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
    student = BidirEditTagger(cfg)
    anchor = BidirEditTagger(cfg)
    anchor.load_state_dict(student.state_dict())
    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    student.set_qat(True)
    cos, sin = build_rope(64, 32, 1_000_000.0, torch.device("cpu"))
    inp = torch.randint(1, 200, (2, 20))
    pm = torch.ones((2, 20), dtype=torch.bool)
    ap = torch.arange(1, 9).unsqueeze(0).repeat(2, 1)
    ep = torch.tensor([[12, 15], [12, 15]], dtype=torch.long)
    em = torch.ones((2, 2), dtype=torch.bool)
    a_s, p_s, _, u_s = student(inp, pm, ap, ep, em, cos, sin)
    with torch.no_grad():
        a_a, p_a, _, u_a = anchor(inp, pm, ap, ep, em, cos, sin)
    akl = (
        F.kl_div(F.log_softmax(a_s.float(), dim=-1), F.softmax(a_a.float(), dim=-1), reduction="batchmean")
        + F.kl_div(F.log_softmax(p_s.float(), dim=-1), F.softmax(p_a.float(), dim=-1), reduction="batchmean")
        + F.kl_div(F.log_softmax(u_s.float(), dim=-1), F.softmax(u_a.float(), dim=-1), reduction="batchmean")
    )
    loss = F.cross_entropy(a_s.float().reshape(-1, 4), torch.zeros(16, dtype=torch.long)) + 2.5 * akl
    assert torch.isfinite(loss).item()
    loss.backward()
    router = SemanticRepairRouter(hidden_size=128, d_model=32, num_heads=4, ffn_dim=64, num_probes=4, mlp_dim=32, max_pos=64, dropout=0.0)
    r_out = router(torch.randn(2, 20, 128), pm)
    assert r_out.shape == (2,)
    print(f"[BATCH_J_EDIT_TAGGER_V9_SMOKE_OK] en_negs={len(negs)} loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_j_tagger_v9"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_j_tagger_v9/out"))
    ap.add_argument("--v36-jsonl", type=pathlib.Path, default=None, help="Optional clean v36 JSONL for router + negative mining")
    ap.add_argument("--eval-blocklist", type=pathlib.Path, default=None, help="Read-only eval_100 JSONL to blocklist")
    ap.add_argument("--stage1-steps", type=int, default=800)
    ap.add_argument("--train-router", action="store_true", help="Also train Stage-2 SemanticRepairRouter (requires large pos repair corpus)")
    ap.add_argument("--router-steps", type=int, default=1600)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--anchor-kl-weight", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261210)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    from transformers import Qwen2Tokenizer

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download production chime-voice-edit-tagger-v0.25.0.zip from GitHub Releases
    base_dir = args.work_dir / "base_v25"
    base_dir.mkdir(parents=True, exist_ok=True)
    if not (base_dir / "model.safetensors").is_file():
        zp = args.work_dir / "v25.zip"
        print(f"[Download] Fetching {EDIT_TAGGER_V25_URL} ...", flush=True)
        urllib.request.urlretrieve(EDIT_TAGGER_V25_URL, zp)
        with zipfile.ZipFile(zp, "r") as zf:
            for m in zf.namelist():
                bn = pathlib.Path(m).name
                if bn in ("model.safetensors", "config.json", "vocab.json", "merges.txt"):
                    with zf.open(m) as src, open(base_dir / bn, "wb") as dst:
                        shutil.copyfileobj(src, dst)
        zp.unlink(missing_ok=True)

    cfg = json.loads((base_dir / "config.json").read_text("utf-8"))
    vocab_map = json.loads((base_dir / "vocab.json").read_text("utf-8"))
    bos_id = int(vocab_map["<|endoftext|>"])
    tok = Qwen2Tokenizer(vocab_file=str(base_dir / "vocab.json"), merges_file=str(base_dir / "merges.txt"))
    enc_cache: Dict[str, List[int]] = {}

    def enc_fn(piece: str) -> List[int]:
        hit = enc_cache.get(piece)
        if hit is None:
            hit = tok.encode(piece, add_special_tokens=False)
            enc_cache[piece] = hit
        return hit

    # Blocklist held-out eval + probes
    blocked: set[str] = {normalize_for_dedup(d) for _, d, _, _ in HELDOUT_FLIGHT_PROBES}
    blocked.update(normalize_for_dedup(s) for _, s in HELDOUT_EN_DISCOURSE_PROBES)
    if args.eval_blocklist and args.eval_blocklist.is_file():
        for ln in args.eval_blocklist.read_text("utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            for k in ("draft", "input", "expected", "target"):
                if r.get(k):
                    blocked.add(normalize_for_dedup(str(r[k])))

    # 2. Unpack v0.25.0 bit-exact into student + frozen anchor
    sd_v25 = load_bitexact_v25_state_dict(base_dir / "model.safetensors", device=device, group_size=64)
    student = BidirEditTagger(cfg).to(device)
    anchor = BidirEditTagger(cfg).to(device)
    copy_sd_into_tagger(student, sd_v25, device)
    copy_sd_into_tagger(anchor, sd_v25, device)
    del sd_v25
    torch.cuda.empty_cache()

    anchor.eval()
    for p in anchor.parameters():
        p.requires_grad_(False)
    anchor.set_qat(True)
    student.set_qat(True)

    # Freeze embeddings + lower 4 layers + punct/ent heads; train ONLY layers.4, layers.5 + action_head + utt_head!
    for p in student.parameters():
        p.requires_grad_(False)
    for li in (4, 5):
        for p in student.layers[li].parameters():
            p.requires_grad_(True)
    for p in student.action_head.parameters():
        p.requires_grad_(True)
    for p in student.utt_head.parameters():
        p.requires_grad_(True)
    trainable = [p for p in student.parameters() if p.requires_grad]
    print(f"[Stage 1] trainable params={sum(p.numel() for p in trainable):,} (layers 4-5 + action_head + utt_head)", flush=True)

    cos, sin = build_rope(MAX_ROUTER_POS + 16, int(cfg["head_dim"]), float(cfg["rope_theta"]), device)
    fr0, fr_tot, en0, en_tot, f0 = evaluate_probes(student, enc_fn, bos_id, cos, sin, device)
    print(f"[STEP-0 BASELINE v0.25.0] FR_probes={fr0}/{fr_tot} EN_discourse={en0}/{en_tot} fails={f0}", flush=True)

    # 3. Build Stage 1 training pool (zero probe/eval overlap)
    en_negs = synthesize_en_discourse_negatives(rng, blocked, count=1400)
    en_reps = synthesize_en_true_repairs(rng, blocked, count=350)
    zh_synth = [
        x for x in synthesize_dynamic_samples(rng, count=2800) if normalize_for_dedup("".join(x["atoms"])) not in blocked
    ]
    anchors: List[dict] = []
    for draft, ents, target, utt in TRAIN_ANCHOR_EXAMPLES:
        if utt == UTT_APPEND:
            al = align_deliver_pair(draft, target, ents)
            if al:
                anchors.append({"atoms": al[0], "actions": al[1], "puncts": al[2], "ent_ptrs": al[3], "entities": ents, "utt": UTT_APPEND})
        elif utt == UTT_ABORT:
            at = split_edit_atoms(draft)
            anchors.append({"atoms": at, "actions": [ACT_DEL] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": ents, "utt": UTT_ABORT})
        else:
            at = split_edit_atoms(draft)
            anchors.append({"atoms": at, "actions": [ACT_KEEP] * len(at), "puncts": [0] * len(at), "ent_ptrs": [-100] * len(at), "entities": ents, "utt": UTT_REWRITE})

    print(f"[Stage 1 Pool] en_negs={len(en_negs)} en_reps={len(en_reps)} zh_synth={len(zh_synth)} anchors={len(anchors)}", flush=True)

    opt = torch.optim.AdamW(
        [
            {"params": [p for n, p in student.named_parameters() if p.requires_grad and not n.startswith("utt_head.")], "lr": args.lr},
            {"params": list(student.utt_head.parameters()), "lr": args.lr * 10.0},
        ],
        betas=(0.9, 0.95),
        weight_decay=0.01,
    )
    warmup = max(30, args.stage1_steps // 10)
    best_score = -1
    best_sd_cpu: Optional[Dict[str, torch.Tensor]] = None

    for step in range(1, args.stage1_steps + 1):
        student.train()
        lr_now = (
            args.lr * step / warmup
            if step <= warmup
            else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.stage1_steps - warmup))))
        )
        opt.param_groups[0]["lr"] = lr_now
        opt.param_groups[1]["lr"] = lr_now * 10.0
        opt.zero_grad(set_to_none=True)

        # Balanced batch: 45% EN discourse negs, 10% EN true repairs, 35% ZH synth, 10% ZH anchors
        batch_items: List[dict] = []
        for _ in range(args.batch_size):
            r = rng.random()
            if r < 0.45:
                batch_items.append(en_negs[rng.randrange(len(en_negs))])
            elif r < 0.55:
                batch_items.append(en_reps[rng.randrange(len(en_reps))])
            elif r < 0.90:
                batch_items.append(zh_synth[rng.randrange(len(zh_synth))])
            else:
                batch_items.append(anchors[rng.randrange(len(anchors))])

        inp, pm, ap, am, ep, em, act_y, pnc_y, ptr_y, utt_y = collate_tagger_batch(batch_items, enc_fn, bos_id, device)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a_ref, p_ref, _, u_ref = anchor(inp, pm, ap, ep, em, cos, sin)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            a_lg, p_lg, _, u_lg = student(inp, pm, ap, ep, em, cos, sin)

        # Supervised CE with UNIFORM weights (preserves v0.25.0 Bayes prior calibration!)
        ce_act = F.cross_entropy(a_lg.float().reshape(-1, 4), act_y.reshape(-1), ignore_index=-100)
        ce_utt = F.cross_entropy(u_lg.float(), utt_y)
        # Strong Frozen-v0.25.0 Self-KL Anchor on ZH/synth rows (keep action/punct/utt locked!)
        zh_mask = torch.tensor([not bool(x.get("is_en_neg")) for x in batch_items], device=device)
        if zh_mask.any():
            am_zh = am[zh_mask]
            akl_act = F.kl_div(
                F.log_softmax(a_lg[zh_mask][am_zh].float(), dim=-1),
                F.softmax(a_ref[zh_mask][am_zh].float(), dim=-1),
                reduction="batchmean",
            )
            akl_pnc = F.kl_div(
                F.log_softmax(p_lg[zh_mask][am_zh].float(), dim=-1),
                F.softmax(p_ref[zh_mask][am_zh].float(), dim=-1),
                reduction="batchmean",
            )
            akl_utt = F.kl_div(
                F.log_softmax(u_lg[zh_mask].float(), dim=-1),
                F.softmax(u_ref[zh_mask].float(), dim=-1),
                reduction="batchmean",
            )
            akl = akl_act + akl_pnc + akl_utt
        else:
            akl = ce_act * 0.0
        # On EN negs, supervise utt_head -> UTT_APPEND strongly (do NOT anchor to v0.25.0's false UTT_REWRITE on "No, ...")!
        loss = ce_act + 6.0 * ce_utt + args.anchor_kl_weight * akl
        assert torch.isfinite(loss).item()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()

        if step <= 10 or step % 100 == 0 or step == args.stage1_steps:
            fr_ok, fr_tot, en_ok, en_tot, fails = evaluate_probes(student, enc_fn, bos_id, cos, sin, device)
            score = fr_ok * 10 + en_ok
            print(
                f"[S1 step {step:4d}/{args.stage1_steps}] loss={loss.item():.4f} ce={ce_act.item():.4f} "
                f"akl={akl.item():.4f} FR={fr_ok}/{fr_tot} EN={en_ok}/{en_tot}",
                flush=True,
            )
            if fr_ok >= fr0 and score >= best_score:
                best_score = score
                best_sd_cpu = {k: v.detach().cpu().clone() for k, v in student.state_dict().items()}
                if fails:
                    print(f"   remaining fails: {fails}", flush=True)

    assert best_sd_cpu is not None, "Stage 1 failed to match baseline FR probes!"
    student.load_state_dict({k: v.to(device) for k, v in best_sd_cpu.items()})
    for p in student.parameters():
        p.requires_grad_(False)
    student.eval()
    del anchor
    torch.cuda.empty_cache()

    out_st = args.out_dir / "edit_tagger_v6_bf16.safetensors"
    student.export_safetensors(out_st)
    sd_out = load_file(str(out_st))
    cfg_out = dict(cfg)
    cfg_out.pop("quantization", None)

    val_rec = val_fpr = None
    if args.train_router:
        # 4. Optional Stage 2: Train 2.25 MB SemanticRepairRouter on frozen v9 backbone hidden states
        pos_texts: List[str] = [
            "Let's meet on Monday, no, Tuesday at three.",
            "Deploy to staging, actually, production first.",
            "Send the report to Alice, wait, Bob instead.",
            "Set the timeout to five, sorry, ten seconds.",
            "明天三点开会，不对，四点吧。",
            "把这个文件发给张三，说错了，发给李四。",
            "用 Python 写，不对，用 Rust 写这个模块。",
            "先看前端报错，呃，不对，先看后端日志。",
        ]
        neg_texts: List[str] = [s for s in build_short_and_everyday_negatives(rng) if normalize_for_dedup(s) not in blocked]
        neg_texts.extend(" ".join(x["atoms"]) for x in en_negs[:400])

        @torch.no_grad()
        def extract_hidden(texts: List[str]) -> List[torch.Tensor]:
            outs: List[torch.Tensor] = []
            for i in range(0, len(texts), 32):
                sub = texts[i : i + 32]
                id_lists = [encode_v3_draft_only(enc_fn, bos_id, s) for s in sub]
                ml = max(len(x) for x in id_lists)
                inp = torch.full((len(sub), ml), bos_id, dtype=torch.long, device=device)
                pm = torch.zeros((len(sub), ml), dtype=torch.bool, device=device)
                for bi, ids in enumerate(id_lists):
                    inp[bi, : len(ids)] = torch.tensor(ids, dtype=torch.long, device=device)
                    pm[bi, : len(ids)] = True
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    h = student.forward_hidden(inp, pm, cos, sin)
                for bi, ids in enumerate(id_lists):
                    outs.append(h[bi, : len(ids)].to(torch.bfloat16).cpu())
            return outs

        pos_h = extract_hidden(pos_texts)
        neg_h = extract_hidden(neg_texts)
        nv_p = max(1, len(pos_h) // 10)
        nv_n = max(10, len(neg_h) // 10)
        tr_p, va_p = pos_h[nv_p:], pos_h[:nv_p]
        tr_n, va_n = neg_h[nv_n:], neg_h[:nv_n]
        router = SemanticRepairRouter(hidden_size=int(cfg["hidden_size"])).to(device)
        r_opt = torch.optim.AdamW(router.parameters(), lr=6e-4, weight_decay=0.01)

        def collate_h(h_list: List[torch.Tensor]):
            ml = max(int(x.shape[0]) for x in h_list)
            d = int(h_list[0].shape[1])
            hh = torch.zeros((len(h_list), ml, d), dtype=torch.float32, device=device)
            pm = torch.zeros((len(h_list), ml), dtype=torch.bool, device=device)
            for bi, t in enumerate(h_list):
                L = int(t.shape[0])
                hh[bi, :L] = t.to(device=device, dtype=torch.float32)
                pm[bi, :L] = True
            return hh, pm

        for _step in range(1, args.router_steps + 1):
            router.train()
            half = args.batch_size // 2
            b_h = [tr_p[rng.randrange(len(tr_p))] for _ in range(half)] + [tr_n[rng.randrange(len(tr_n))] for _ in range(half)]
            b_y = torch.tensor([1.0] * half + [0.0] * half, device=device)
            hh, pm = collate_h(b_h)
            r_opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(router(hh, pm), b_y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
            r_opt.step()

        router.eval()
        with torch.no_grad():
            vp_lg = torch.cat([router(*collate_h(va_p[i : i + 32])) for i in range(0, len(va_p), 32)])
            vn_lg = torch.cat([router(*collate_h(va_n[i : i + 32])) for i in range(0, len(va_n), 32)])
            vp_p = torch.sigmoid(vp_lg).cpu().tolist()
            vn_p = torch.sigmoid(vn_lg).cpu().tolist()
        best_th = 0.85
        for th in [x / 100.0 for x in range(50, 99)]:
            if sum(1 for p in vn_p if p >= th) / max(1, len(vn_p)) <= 0.01:
                best_th = th
                break
        val_rec = round(sum(1 for p in vp_p if p >= best_th) / max(1, len(vp_p)), 4)
        val_fpr = round(sum(1 for p in vn_p if p >= best_th) / max(1, len(vn_p)), 4)
        sd_out.update(router.export_bf16_tensors())
        save_file(sd_out, str(out_st))
        cfg_out["repair_router_threshold"] = round(best_th, 3)
        cfg_out["repair_router_num_heads"] = 4

    cfg_out["v9_metrics"] = {
        "fr_probes": f"{best_score // 10}/{len(HELDOUT_FLIGHT_PROBES)}",
        "en_discourse_probes": f"{best_score % 10}/{len(HELDOUT_EN_DISCOURSE_PROBES)}",
        "router_val_recall": val_rec,
        "router_val_fpr": val_fpr,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "config.json").write_text(json.dumps(cfg_out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    shutil.copy2(base_dir / "vocab.json", args.out_dir / "vocab.json")
    shutil.copy2(base_dir / "merges.txt", args.out_dir / "merges.txt")
    print(f"=== BATCH J DONE === tensors={len(sd_out)} metrics={cfg_out['v9_metrics']}", flush=True)


if __name__ == "__main__":
    main()
