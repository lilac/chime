#!/usr/bin/env python3
"""
Chime Batch G — iOS `Qwen3-ASR 0.6B` (`a4e8d4-g64`) Cross-Scale `Pro 1.7B S2.2 -> 0.6B`
Bit-Exact Punctuation-Restored Audio-Encoder-Only LoRA (`~3 MB` FP16, zero iOS decode latency).

Strictly enforces `clade:PM-26` gates:
  - A1: Direct GitHub Releases fetch for `chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip` (477 MB) and
        reuses Batch F's `/content/chime_f_enc12/base/` (`Pro 1.7B S2.2`) + `ascend_punct_cache.json`.
  - A3: Hard-asserts `punct_ratio >= 0.75` across the filtered 51,648-vocab training set.
  - A4: Step-0 Teacher Superiority Gate — enables cross-scale `Pro 1.7B S2.2` KL distillation ONLY
        when `pro17b_clean_nll < base_06b_clean_nll`, plus frozen `0.6B` anti-drift KL anchor.
  - A5: Audio Encoder ONLY (`audio_tower.layers.{top_N}.self_attn.{q,k,v,out}_proj`) — ZERO extra
        per-token decode latency and negligible iOS Jetsam RAM overhead.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import random
import sys
import tempfile
import time
import urllib.request
import zipfile
from typing import Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from colab_train_pro_17b_bitexact_lora import (  # noqa: E402
    LoraAdapterLinear,
    augment_waveform,
    build_asr_prompt,
    decode_audio_entry,
    export_lora_subset,
    load_bitexact_mlx_asr_state_dict,
    reconstruct_keep_ids_from_vocab,
    set_lora_enabled,
    topk_kl_loss,
)
from colab_train_pro_17b_punct_enc_lora import (  # noqa: E402
    attach_encoder_only_loras,
    has_punctuation,
    restore_ascend_punctuation,
)

VOICE_06B_ZIP_URL = "https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip"
VOICE_PRO17B_ZIP_URL = "https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-pro-1.7b-a4e8d4-g64.zip"


def concat_two_items(a: dict, b: dict, gap_s: float = 0.35, sr: int = 16000) -> dict:
    """Concatenate two audio clips + their punctuated transcripts to train long-context multi-sentence ASR."""
    gap = np.zeros(int(gap_s * sr), dtype=np.float32)
    wav = np.concatenate([a["audio"], gap, b["audio"]])
    # Keep under 24s to fit memory comfortably
    if len(wav) > 24 * sr:
        return a
    t_a = a["raw_text"].strip()
    t_b = b["raw_text"].strip()
    sep = "" if (a["lang"] == "Chinese" and b["lang"] == "Chinese") else " "
    merged = f"{t_a}{sep}{t_b}".strip()
    return {
        "audio": wav,
        "lang": a["lang"],
        "raw_text": merged,
        "target_raw": f"language {a['lang']}<asr_text>{merged}",
    }


def run_local_smoke_test() -> None:
    torch.manual_seed(0)
    lin = nn.Linear(64, 64, bias=False)
    for p in lin.parameters():
        p.requires_grad_(False)
    loras = {"audio_tower.layers.8.self_attn.q_proj": LoraAdapterLinear(lin, rank=8, alpha=8.0, dropout=0.0)}
    x = torch.randn(2, 4, 64)
    set_lora_enabled(loras, False)
    with torch.no_grad():
        y_06b = loras["audio_tower.layers.8.self_attn.q_proj"](x)
    y_17b = y_06b + 0.02 * torch.randn_like(y_06b)
    set_lora_enabled(loras, True)
    y_stu = loras["audio_tower.layers.8.self_attn.q_proj"](x)
    loss = (
        y_stu.pow(2).mean()
        + 0.35 * topk_kl_loss(y_stu, y_17b.detach(), k=8, temp=1.5)
        + 0.15 * topk_kl_loss(y_stu, y_06b.detach(), k=8, temp=1.5)
    )
    loss.backward()
    assert loras["audio_tower.layers.8.self_attn.q_proj"].lora_B.grad is not None
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "ios_06b_enc.safetensors"
        assert export_lora_subset(loras, p, "ios_06b_punct_enc_r24", 8, 8.0) == 1
        assert len(load_file(str(p))) == 2
    print(f"[BATCH_G_IOS_06B_DISTILL_SMOKE_OK] loss={loss.item():.4f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_g_ios06b"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_g_ios06b/out"))
    ap.add_argument("--pro17b-base-dir", type=pathlib.Path, default=pathlib.Path("/content/chime_f_enc12/base"))
    ap.add_argument("--punct-cache", type=pathlib.Path, default=pathlib.Path("/content/chime_f_enc12/ascend_punct_cache.json"))
    ap.add_argument("--steps", type=int, default=1400)
    ap.add_argument("--batch-size", type=int, default=6)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--rank", type=int, default=24)
    ap.add_argument("--alpha", type=float, default=24.0)
    ap.add_argument("--enc-top-layers", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1.4e-4)
    ap.add_argument("--ce-weight", type=float, default=1.0)
    ap.add_argument("--teacher-kl-weight", type=float, default=0.35)
    ap.add_argument("--self-kl-weight", type=float, default=0.15)
    ap.add_argument("--pure-pro17b-kd", action="store_true", help="Pseudo-label audio with Pro 1.7B S2.2 to eliminate ASCEND verbatim-filler / missing-punct label pollution")
    ap.add_argument("--concat-prob", type=float, default=0.0, help="Probability of concatenating 2 clips for 12-22s multi-sentence punctuation training")
    ap.add_argument("--out-name", default="ios_06b_punct_enc10_r24")
    ap.add_argument("--eval-every", type=int, default=250)
    ap.add_argument("--seed", type=int, default=20261207)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_local_smoke_test()
        return

    t0 = time.perf_counter()
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download public iOS 0.6B a4e8d4-g64 pack from GitHub Releases.
    base_06b = args.work_dir / "base_06b"
    base_06b.mkdir(parents=True, exist_ok=True)
    if not (base_06b / "model.safetensors").is_file() or not (base_06b / "vocab.json").is_file():
        zp = args.work_dir / "ios_06b.zip"
        print(f"[Download] Fetching {VOICE_06B_ZIP_URL} ...", flush=True)
        urllib.request.urlretrieve(VOICE_06B_ZIP_URL, zp)
        with zipfile.ZipFile(zp, "r") as zf:
            for m in zf.namelist():
                bn = pathlib.Path(m).name
                if bn in ("model.safetensors", "vocab.json", "voice_config.json", "merges.txt"):
                    with zf.open(m) as src, open(base_06b / bn, "wb") as dst:
                        while True:
                            chunk = src.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
        zp.unlink(missing_ok=True)

    from datasets import Audio, load_dataset
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    p06 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-0.6B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(p06), fix_mistral_regex=True)
    tok = proc.tokenizer
    keep_ids, sp = reconstruct_keep_ids_from_vocab(base_06b / "vocab.json", tok)
    new_vocab = len(keep_ids)
    orig_vocab = max(len(tok), max(keep_ids) + 1)
    eos_new = int(sp["<|endoftext|>"])
    audio_pad_new = int(sp["<|audio_pad|>"])
    im_start_orig = int(tok.convert_tokens_to_ids("<|im_start|>"))

    old_to_new_cpu = torch.full((orig_vocab,), -1, dtype=torch.long)
    for ni, oi in enumerate(keep_ids):
        if 0 <= oi < orig_vocab:
            old_to_new_cpu[oi] = ni
    old_to_new_gpu = old_to_new_cpu.to(device)
    valid_mask = old_to_new_cpu >= 0

    # 2. Load Bit-Exact 0.6B Student (a4e8d4-g64).
    vcfg_06 = json.loads((base_06b / "voice_config.json").read_text("utf-8"))
    hid_06 = int(vcfg_06["text"]["hidden_size"])
    student = Qwen3ASRForConditionalGeneration.from_pretrained(str(p06), dtype=torch.bfloat16).to(device)
    student.thinker.model.embed_tokens = nn.Embedding(new_vocab, hid_06, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head = nn.Linear(hid_06, new_vocab, bias=False, device=device, dtype=torch.bfloat16)
    student.thinker.lm_head.weight = student.thinker.model.embed_tokens.weight
    student.thinker.config.text_config.vocab_size = new_vocab
    student.thinker.config.audio_token_id = audio_pad_new
    student.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
    student.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])

    sd06, bc06 = load_bitexact_mlx_asr_state_dict(base_06b / "model.safetensors", device=device, group_size=64, dtype=torch.bfloat16)
    miss, unexp = student.thinker.load_state_dict(sd06, strict=False)
    del sd06
    torch.cuda.empty_cache()
    assert not unexp and len(miss) <= 1, f"0.6B bit-exact load mismatch: miss={miss} unexp={unexp}"
    for p in student.parameters():
        p.requires_grad_(False)
    print(f"[Student 0.6B] Bit-exact loaded ({bc06}, hid={hid_06}, miss={miss})", flush=True)

    # 3. Load Bit-Exact Chime Pro 1.7B S2.2 Teacher (same 51,648 vocab!). Auto-fetch if missing.
    teacher = None
    if not (args.pro17b_base_dir / "model.safetensors").is_file():
        args.pro17b_base_dir.mkdir(parents=True, exist_ok=True)
        zp17 = args.work_dir / "pro_17b.zip"
        print(f"[Download] Fetching {VOICE_PRO17B_ZIP_URL} ...", flush=True)
        urllib.request.urlretrieve(VOICE_PRO17B_ZIP_URL, zp17)
        with zipfile.ZipFile(zp17, "r") as zf:
            for m in zf.namelist():
                bn = pathlib.Path(m).name
                if bn in ("model.safetensors", "vocab.json", "voice_config.json", "merges.txt"):
                    with zf.open(m) as src, open(args.pro17b_base_dir / bn, "wb") as dst:
                        while True:
                            chunk = src.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            dst.write(chunk)
        zp17.unlink(missing_ok=True)
    if (args.pro17b_base_dir / "model.safetensors").is_file():
        p17 = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
        teacher = Qwen3ASRForConditionalGeneration.from_pretrained(str(p17), dtype=torch.bfloat16).to(device)
        teacher.thinker.model.embed_tokens = nn.Embedding(new_vocab, 2048, device=device, dtype=torch.bfloat16)
        teacher.thinker.lm_head = nn.Linear(2048, new_vocab, bias=False, device=device, dtype=torch.bfloat16)
        teacher.thinker.lm_head.weight = teacher.thinker.model.embed_tokens.weight
        teacher.thinker.config.text_config.vocab_size = new_vocab
        teacher.thinker.config.audio_token_id = audio_pad_new
        teacher.thinker.config.audio_start_token_id = int(sp["<|audio_start|>"])
        teacher.thinker.config.audio_end_token_id = int(sp["<|audio_end|>"])
        sd17, _ = load_bitexact_mlx_asr_state_dict(args.pro17b_base_dir / "model.safetensors", device=device, group_size=64, dtype=torch.bfloat16)
        m17, u17 = teacher.thinker.load_state_dict(sd17, strict=False)
        del sd17
        torch.cuda.empty_cache()
        assert not u17 and len(m17) <= 1
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        print("[Teacher Pro 1.7B S2.2] Loaded bit-exact Chime-punctuated 1.7B teacher", flush=True)

    loras = attach_encoder_only_loras(student.thinker, rank=args.rank, alpha=args.alpha, dropout=0.05, enc_top_layers=args.enc_top_layers)
    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    print(f"[PM-26 A5 0.6B Enc-Only LoRA] modules={len(loras)} trainable={sum(p.numel() for p in trainable) * 2 / 1e6:.2f} MB FP16", flush=True)

    # 4. Load corpora & reuse punctuated ASCEND cache (PM-26 A3).
    def _collect(ds_name: str, cfg: Optional[str], split: str, lang: str, keys: Tuple[str, ...], limit: int) -> List[dict]:
        out: List[dict] = []
        try:
            ds = load_dataset(ds_name, cfg, split=split, streaming=True) if cfg else load_dataset(ds_name, split=split, streaming=True)
            ds = ds.cast_column("audio", Audio(decode=False))
            for row in ds:
                text = next((str(row[tk]).strip() for tk in keys if isinstance(row.get(tk), str) and str(row[tk]).strip()), "")
                if len(text) < 2:
                    continue
                wav = decode_audio_entry(row["audio"])
                if wav is not None:
                    out.append({"audio": wav, "lang": lang, "raw_text": text, "target_raw": f"language {lang}<asr_text>{text}"})
                if len(out) >= limit:
                    break
        except Exception as exc:
            print(f"[Corpus Warn] {ds_name}: {exc}", flush=True)
        return out

    ascend_raw = _collect("CAiRE/ASCEND", None, "train", "Chinese", ("transcription", "text"), 2600)
    fzh_raw = _collect("google/fleurs", "cmn_hans_cn", "train", "Chinese", ("transcription", "raw_transcription"), 2400)
    fen_raw = _collect("google/fleurs", "en_us", "train", "English", ("transcription", "raw_transcription"), 2400)

    if args.pure_pro17b_kd:
        assert teacher is not None, "--pure-pro17b-kd requires Pro 1.7B S2.2 teacher"
        # Pseudo-label clean audio using Pro 1.7B S2.2 itself -> 100% Chime-native punctuation & zero ASCEND verbatim-filler pollution!
        im_end_new = int(sp.get("<|im_end|>", eos_new))
        new_to_old_list = [int(x) for x in keep_ids]

        @torch.no_grad()
        def pseudo_label_with_pro17b(items: List[dict], tag: str) -> List[dict]:
            labeled: List[dict] = []
            t_pl = time.perf_counter()
            prompt_prefix = "<|im_start|>system\n<|im_end|>\n<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
            for i in range(0, len(items), 12):
                sub = items[i : i + 12]
                wavs = [it["audio"] for it in sub]
                bi = proc(text=[prompt_prefix] * len(sub), audio=wavs, return_tensors="pt", padding=True)
                oids = bi["input_ids"].to(device)
                am = bi["attention_mask"].to(device)
                mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
                s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
                feats = bi["input_features"].to(device=device, dtype=torch.bfloat16)
                fam = bi["feature_attention_mask"].to(device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    gen = teacher.thinker.generate(
                        input_ids=s_ids,
                        attention_mask=am,
                        input_features=feats,
                        feature_attention_mask=fam,
                        max_new_tokens=160,
                        do_sample=False,
                        eos_token_id=[im_end_new, eos_new],
                        pad_token_id=eos_new,
                    )
                in_len = s_ids.shape[1]
                for ri, it in enumerate(sub):
                    new_toks = [int(t) for t in gen[ri, in_len:].tolist() if int(t) not in (im_end_new, eos_new)]
                    if len(new_toks) < 3 or len(new_toks) >= 158:
                        continue
                    orig_toks = [new_to_old_list[t] for t in new_toks if 0 <= t < new_vocab]
                    dec = tok.decode(orig_toks, skip_special_tokens=False).strip()
                    if "<asr_text>" not in dec:
                        continue
                    raw_t = dec.split("<asr_text>", 1)[1].strip()
                    if len(raw_t) < 2 or "呃" in raw_t:
                        continue
                    labeled.append({"audio": it["audio"], "lang": it["lang"], "raw_text": raw_t, "target_raw": dec})
            print(f"[Pure Pro17B Pseudo-Label] {tag}: {len(labeled)}/{len(items)} clean in {time.perf_counter()-t_pl:.1f}s", flush=True)
            return labeled

        ascend_punct = pseudo_label_with_pro17b(ascend_raw, "ASCEND")
        fzh_raw = pseudo_label_with_pro17b(fzh_raw, "FLEURS-ZH")
        fen_raw = pseudo_label_with_pro17b(fen_raw, "FLEURS-EN")
    else:
        ascend_punct = restore_ascend_punctuation(ascend_raw, args.punct_cache)

    def filter_valid(items: List[dict]) -> List[dict]:
        return [
            it
            for it in items
            if (tids := tok.encode(it["target_raw"], add_special_tokens=False))
            and all(t < orig_vocab and bool(valid_mask[t]) for t in tids)
        ]

    asc_ok, fzh_ok, fen_ok = filter_valid(ascend_punct), filter_valid(fzh_raw), filter_valid(fen_raw)
    n_val = 30
    val_spoken = asc_ok[:n_val] + fzh_ok[: min(n_val, len(fzh_ok) // 2)] + fen_ok[: min(n_val, len(fen_ok) // 2)]
    asc_train = asc_ok[n_val:]
    fleurs_train = fzh_ok[min(n_val, len(fzh_ok) // 2) :] + fen_ok[min(n_val, len(fen_ok) // 2) :]
    all_train = asc_train + fleurs_train
    punct_ratio = sum(1 for it in all_train if has_punctuation(it["raw_text"])) / max(1, len(all_train))
    print(f"[PM-26 A3 Data Gate] asc={len(asc_train)} fleurs={len(fleurs_train)} val={len(val_spoken)} punct_ratio={punct_ratio:.3f}", flush=True)
    assert punct_ratio >= 0.75, f"PM-26 A3 VIOLATION: punct_ratio={punct_ratio:.3f}"

    eval_rng = np.random.default_rng(20269999)
    val_noisy_wavs = [augment_waveform(it["audio"], eval_rng, force_eval_noisy=True) for it in val_spoken]

    def encode_batch(sub: List[dict], wavs: List[np.ndarray]):
        texts = [build_asr_prompt(it["target_raw"]) for it in sub]
        bi = proc(text=texts, audio=wavs, return_tensors="pt", padding=True)
        oids = bi["input_ids"].to(device)
        am = bi["attention_mask"].to(device)
        mapped = old_to_new_gpu[oids.clamp(0, orig_vocab - 1)]
        s_ids = torch.where(mapped >= 0, mapped, torch.full_like(mapped, eos_new))
        feats = bi["input_features"].to(device=device, dtype=torch.bfloat16)
        fam = bi["feature_attention_mask"].to(device)
        labels = torch.full_like(s_ids, -100)
        for ri in range(oids.shape[0]):
            im_s = (oids[ri] == im_start_orig).nonzero(as_tuple=True)[0]
            if len(im_s) < 3:
                continue
            cut = int(im_s[2].item()) + 2
            end = int(am[ri].sum().item())
            if end > cut:
                labels[ri, cut:end] = s_ids[ri, cut:end]
        return s_ids, am, feats, fam, labels

    def fwd_ce_logits(model_obj, s_ids, am, feats, fam, labels):
        out = model_obj.thinker(input_ids=s_ids, attention_mask=am, input_features=feats, feature_attention_mask=fam, use_cache=False)
        shift_logits = out.logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        mask = shift_labels != -100
        ce = F.cross_entropy(shift_logits[mask].float(), shift_labels[mask])
        return ce, shift_logits[mask], mask

    @torch.no_grad()
    def eval_split(model_obj, use_noisy: bool, lora_on: bool) -> float:
        model_obj.eval()
        if model_obj is student:
            set_lora_enabled(loras, lora_on)
        nll_s, tok_s = 0.0, 0
        for i in range(0, len(val_spoken), 4):
            sub = val_spoken[i : i + 4]
            wavs = val_noisy_wavs[i : i + 4] if use_noisy else [it["audio"] for it in sub]
            s_ids, am, feats, fam, labels = encode_batch(sub, wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce, _, mask = fwd_ce_logits(model_obj, s_ids, am, feats, fam, labels)
            nt = int(mask.sum().item())
            nll_s += float(ce.item()) * nt
            tok_s += nt
        if model_obj is student:
            set_lora_enabled(loras, True)
            student.train()
        return nll_s / max(1, tok_s)

    base_clean = eval_split(student, use_noisy=False, lora_on=False)
    base_noisy = eval_split(student, use_noisy=True, lora_on=False)
    use_pro_teacher = False
    t17_clean = None
    if teacher is not None:
        t17_clean = eval_split(teacher, use_noisy=False, lora_on=False)
        use_pro_teacher = t17_clean < base_clean
    print(
        f"[PM-26 A4 STEP-0 GATE] 0.6B_clean={base_clean:.4f} 0.6B_noisy={base_noisy:.4f} "
        f"Pro17B_clean={t17_clean} -> use_pro_teacher={use_pro_teacher}",
        flush=True,
    )

    opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01, fused=True)
    warmup = max(25, int(args.steps * 0.06))
    best_score = float("inf")
    best_meta: dict = {}
    t_train = time.perf_counter()
    student.train()

    for step in range(1, args.steps + 1):
        lr_now = (
            args.lr * float(step) / float(warmup)
            if step <= warmup
            else args.lr * (0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * (step - warmup) / max(1, args.steps - warmup))))
        )
        opt.param_groups[0]["lr"] = lr_now
        opt.zero_grad(set_to_none=True)

        ce_acc = tkl_acc = skl_acc = 0.0
        for _ in range(args.grad_accum):
            sub = []
            for _b in range(args.batch_size):
                pool = asc_train if (rng.random() < 0.55 or not fleurs_train) else fleurs_train
                it = pool[rng.randrange(len(pool))]
                if args.concat_prob > 0.0 and rng.random() < args.concat_prob:
                    it2 = pool[rng.randrange(len(pool))]
                    it = concat_two_items(it, it2)
                sub.append(it)
            clean_wavs = [it["audio"] for it in sub]
            aug_wavs = [augment_waveform(w, np_rng) if np_rng.random() < 0.65 else w for w in clean_wavs]

            s_c, am_c, f_c, fam_c, lab_c = encode_batch(sub, clean_wavs)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                set_lora_enabled(loras, False)
                _, self_ref, _ = fwd_ce_logits(student, s_c, am_c, f_c, fam_c, lab_c)
                pro_ref = fwd_ce_logits(teacher, s_c, am_c, f_c, fam_c, lab_c)[1] if use_pro_teacher and teacher is not None else None

            set_lora_enabled(loras, True)
            s_a, am_a, f_a, fam_a, lab_a = encode_batch(sub, aug_wavs)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                ce_loss, stu_sel, _ = fwd_ce_logits(student, s_a, am_a, f_a, fam_a, lab_a)
                skl = topk_kl_loss(stu_sel, self_ref.detach(), k=32, temp=1.5) if stu_sel.shape == self_ref.shape else ce_loss * 0.0
                if pro_ref is not None and stu_sel.shape == pro_ref.shape:
                    tkl = topk_kl_loss(stu_sel, pro_ref.detach(), k=32, temp=1.5)
                    total = (args.ce_weight * ce_loss + args.teacher_kl_weight * tkl + args.self_kl_weight * skl) / float(args.grad_accum)
                else:
                    tkl = ce_loss * 0.0
                    total = (args.ce_weight * ce_loss + 0.40 * skl) / float(args.grad_accum)
            assert torch.isfinite(total).item()
            total.backward()
            ce_acc += float(ce_loss.item()) / float(args.grad_accum)
            tkl_acc += float(tkl.item()) / float(args.grad_accum)
            skl_acc += float(skl.item()) / float(args.grad_accum)

        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()

        if step <= 10 or step % 50 == 0 or step == args.steps:
            print(
                f"[step {step:4d}/{args.steps}] ce={ce_acc:.4f} pro17b_kl={tkl_acc:.4f} "
                f"self_kl={skl_acc:.4f} gnorm={gnorm:.2f} lr={lr_now:.2e} elapsed={time.perf_counter() - t_train:.1f}s",
                flush=True,
            )

        if step % args.eval_every == 0 or step == args.steps:
            c_nll = eval_split(student, use_noisy=False, lora_on=True)
            n_nll = eval_split(student, use_noisy=True, lora_on=True)
            score = 0.55 * n_nll + 0.45 * c_nll + max(0.0, c_nll - base_clean) * 3.0
            print(
                f"[EVAL step {step:4d}] clean={c_nll:.4f} (d={c_nll - base_clean:+.4f}) "
                f"noisy={n_nll:.4f} (d={n_nll - base_noisy:+.4f}) score={score:.4f}",
                flush=True,
            )
            if score < best_score:
                best_score = score
                best_meta = {
                    "step": step,
                    "base_clean_val_nll": round(base_clean, 5),
                    "base_noisy_val_nll": round(base_noisy, 5),
                    "pro17b_teacher_clean_nll": round(t17_clean, 5) if t17_clean is not None else None,
                    "use_pro_teacher": use_pro_teacher,
                    "clean_val_nll": round(c_nll, 5),
                    "noisy_val_nll": round(n_nll, 5),
                    "clean_delta": round(c_nll - base_clean, 5),
                    "noisy_delta": round(n_nll - base_noisy, 5),
                    "punct_ratio": round(punct_ratio, 4),
                }
                export_lora_subset(
                    loras,
                    args.out_dir / f"{args.out_name}.safetensors",
                    args.out_name,
                    args.rank,
                    args.alpha,
                    meta=best_meta,
                )
                print(f"  -> [NEW BEST] saved {args.out_dir / f'{args.out_name}.safetensors'}", flush=True)

    summary = {"best": best_meta, "steps": args.steps, "elapsed_s": round(time.perf_counter() - t0, 1)}
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"=== BATCH G DONE === {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
