#!/usr/bin/env python3
"""
Chime v0.34 (Track 1): Warm-Start `Rewrite-LoRA v14` Training on H100 / G4 / A100-80G.

Warm-starts from `v13 soup_30`, merges `v13` multi-task replay (KEEP, POLISH, REPLACE, CANCEL,
selected-text rewrite, selection-intent gate) with our native-Chinese `Qwen4-35B-A3B-FP8`
contrastive exact-homophone, radical-gloss, and OOV-history dataset, runs length-bucketed SFT +
5:1 Symmetric Contrastive Homophone DPO, and exports `sft`, `dpo`, `soup_30`, and `soup_50`.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import sys
import tempfile
import time
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
    format_v13_input,
)
from colab_train_unified_rewrite_v13 import (  # noqa: E402
    attach_quant_parity_lora,
    build_lora_soup,
    build_qwen3_chatml,
    compute_response_logp,
    compute_weighted_dpo_loss,
    export_clean_lora_safetensors,
    load_bit_exact_mlx_4bit_student,
    load_warm_start_lora,
    run_smoke_test as v13_smoke_test,
    tokenize_sft_example,
    write_progress,
)

V14_DPO_WEIGHTS: Dict[str, float] = {
    "missed_cancel": 5.0,
    "missed_homophone_override": 4.5,
    "false_keep_homophone": 4.5,
    "missed_oov_history": 4.5,
    "history_repetition": 4.5,
    "clause_deletion": 4.5,
    "over_itn_in_prose": 3.5,
    "midword_punct": 3.5,
    "dropped_en_period": 3.5,
    "false_keep": 3.5,
    "missed_disambiguation": 4.0,
    "missed_symbolic_itn": 3.5,
    "distractor_hallucination": 2.5,
    "over_override_homophone": 2.2,
    "uncleaned_filler": 1.5,
    "verbose_polish_when_clean": 1.2,
}


def build_targeted_contrastive_boost(rng: random.Random) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Universal (non-heldout) multi-occurrence homophone & English-phonetic OOV [HISTORY] boost."""
    sft_rows: List[Dict[str, Any]] = []
    dpo_rows: List[Dict[str, Any]] = []

    # 1. Multi-occurrence exact homophones in the same utterance (must fix ALL occurrences!)
    hom_pairs = [
        ("会话", "绘画", "session", "服务端", "并发"),
        ("瓶颈", "平静", "bottleneck", "吞吐", "延迟"),
        ("接口", "借口", "API", "超时", "鉴权"),
        ("显存", "现存", "VRAM", "量化", "单卡"),
        ("权重", "全重", "weights", "模型", "微调"),
        ("缓存", "缓晨", "cache", "命中率", "清理"),
        ("部署", "步数", "deploy", "集群", "灰度"),
        ("索引", "所引", "index", "查询", "数据库"),
        ("并发", "病发", "concurrency", "锁", "线程"),
        ("日志", "日子", "log", "排查", "链路"),
        ("节点", "接点", "node", "集群", "心跳"),
        ("调试", "调式", "debug", "断点", "日志"),
        ("编译", "便宜", "compile", "警告", "依赖"),
        ("队列", "对列", "queue", "消费", "积压"),
        ("镜像", "景象", "image", "容器", "构建"),
        ("协议", "鞋子", "protocol", "握手", "报文"),
        ("语义", "羽衣", "semantic", "排序", "候选"),
        ("蒸馏", "真留", "distill", "教师", "学生"),
        ("推理", "退离", "inference", "吞吐", "批处理"),
        ("死锁", "思索", "deadlock", "线程", "互斥"),
        ("回滚", "会滚", "rollback", "发布", "版本"),
        ("沙箱", "沙向", "sandbox", "权限", "隔离"),
        ("算子", "蒜子", "kernel", "融合", "加速"),
        ("张量", "丈量", "tensor", "形状", "切片"),
    ]
    multi_templates = [
        ("系统在处理超长{bad}的时候总是报错，就是 {en} 的那个{bad}。",
         "系统在处理超长{good}的时候总是报错，就是 {en} 的那个{good}。"),
        ("刚才排查发现第一个{bad}和第二个{bad}都触发了{kw1}告警。",
         "刚才排查发现第一个{good}和第二个{good}都触发了{kw1}告警。"),
        ("这个{bad}其实是指 {en} 里的{bad}，不是日常那个意思。",
         "这个{good}其实是指 {en} 里的{good}，不是日常那个意思。"),
        ("我们把旧的{bad}迁到新的{bad}之后，{kw2}立刻稳定多了。",
         "我们把旧的{good}迁到新的{good}之后，{kw2}立刻稳定多了。"),
        ("你在看这个{bad}的时候要注意，高负载下{bad}容易引发{kw1}问题。",
         "你在看这个{good}的时候要注意，高负载下{good}容易引发{kw1}问题。"),
    ]
    for good, bad, en, kw1, kw2 in hom_pairs:
        for t_raw, t_fix in multi_templates:
            raw = t_raw.format(bad=bad, en=en, kw1=kw1, kw2=kw2)
            fix = t_fix.format(good=good, en=en, kw1=kw1, kw2=kw2)
            ctx = [good, en, kw1]
            inp = format_v13_input(raw, ctx, history="", prev_commit="")
            sft_rows.append({"instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION, "input": inp, "output": f"POLISH:{fix}"})
            dpo_rows.append({
                "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                "input": inp,
                "chosen": f"POLISH:{fix}",
                "rejected": "KEEP",
                "neg_kind": "missed_homophone_override",
            })
            # Partial-fix negative (fixing only 1 occurrence while leaving the other!)
            partial = raw.replace(bad, good, 1)
            if partial != fix:
                dpo_rows.append({
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "input": inp,
                    "chosen": f"POLISH:{fix}",
                    "rejected": f"POLISH:{partial}",
                    "neg_kind": "missed_homophone_override",
                })

    # 2. English-phonetic mishearing -> OOV [HISTORY] override (beats pretraining priors!)
    oov_phonetic = [
        ("Qwen4", "Cuben Four", "Claude Four", "今天刚测了 Qwen4 的 35B MoE FP8 权重，单卡显存不到 40GB。"),
        ("Qwen4", "Cue Win Four", "Claude-4", "我们打算拿 Qwen4 作为教师模型来合成中文对比数据。"),
        ("Qwen4-35B", "Cubin Four 35B", "Claude 35B", "刚拉了 Qwen4-35B 的官方镜像，吞吐跑到了每秒十多条。"),
        ("DeepSeek-R2", "Deep Sick R2", "DeepSeek V2", "昨天对比了 DeepSeek-R2 的推理质量和延迟。"),
        ("DeltaNet", "Delta Net", "DotNet", "新架构把 Gated DeltaNet 和稀疏注意力按三比一交替排列。"),
        ("NVFP4", "NV FP Four", "INT4", "这套配置开了原生的 NVFP4 KV cache，显存省了三倍多。"),
        ("FlashInfer", "Flash In Fur", "FlashAttention", "启动参数里先关掉 FlashInfer 自动调优可以省两分钟冷启动。"),
        ("SGLang", "SG Land", "SwiftLang", "高并发压测时我们分别试了 vLLM 和 SGLang 两个后端。"),
        ("Ghostty", "Ghost Tea", "Goose", "最近把主力终端全部换成了 Ghostty，渲染帧率非常稳。"),
        ("Pulumi", "Pull Room Me", "Terraform", "基础设施栈统一用 Pulumi TypeScript 来管理状态。"),
        ("DuckDB", "Dark DB", "MongoDB", "本地分析百万级日志直接拿 DuckDB 跑 SQL 就够了。"),
        ("ClickHouse", "Click Horse", "Greenhouse", "埋点大表全部落到了 ClickHouse 集群里做实时聚合。"),
        ("LanceDB", "Lens DB", "Redis", "向量检索实验我们先用本地嵌入式的 LanceDB 搭原型。"),
        ("OpenTofu", "Open Too Few", "OpenAI", "团队讨论过把旧模板迁移到 OpenTofu 保持开源兼容。"),
        ("SurrealDB", "Serial DB", "SQLite", "图关系和文档混合查询可以先评估一下 SurrealDB。"),
        ("TestFlight", "Text Fight", "App Store", "打包签名完成后会自动把新构建上传到 TestFlight 分发。"),
        ("CoreML", "Call ML", "PyTorch", "iOS 端侧神经语言模型通过 CoreML 跑在神经引擎上。"),
        ("Clippy", "Creepy", "Copilot", "每次提 PR 之前本地必须先跑过 cargo Clippy 零警告。"),
        ("RFC", "IFC", "API", "重要架构变更之前都要先写一份完整的 RFC 文档评审。"),
        ("vLLM", "VLM", "LLM", "在单卡 H100 上用 vLLM 起服务并发吞吐非常稳定。"),
        ("MLX", "ML X", "ONNX", "Apple Silicon 本机推理全部走原生 MLX Metal 后端。"),
        ("Cargo", "Car Go", "Docker", "工作区依赖统一在根目录 Cargo 清单里声明继承。"),
        ("Ruff", "Rough", "Black", "Python 静态检查和格式化统一交给了 Ruff 秒级跑完。"),
        ("Triton", "Try Ton", "Python", "这几个自定义融合算子是用 Triton 写出来验证精度的。"),
        ("WebGPU", "Web CPU", "WebGL", "浏览器端零安装推理已经可以基于 WebGPU 跑起来了。"),
    ]
    oov_templates = [
        ("刚才实测了一下 {bad} 的吞吐，表现确实超出预期。", "刚才实测了一下 {good} 的吞吐，表现确实超出预期。"),
        ("我觉得下一步可以直接把 {bad} 接到咱们的流水线里。", "我觉得下一步可以直接把 {good} 接到咱们的流水线里。"),
        ("你帮我看看 {bad} 在单卡上的显存占用大概是多少。", "你帮我看看 {good} 在单卡上的显存占用大概是多少。"),
        ("这套方案如果换成 {bad}，整体部署成本会低很多。", "这套方案如果换成 {good}，整体部署成本会低很多。"),
        ("刚刚顺手排查了一下 {bad} 的报错日志，原因已经找到了。", "刚刚顺手排查了一下 {good} 的报错日志，原因已经找到了。"),
    ]
    for good, bad, prior_wrong, hist in oov_phonetic:
        for t_raw, t_fix in oov_templates:
            raw = t_raw.format(bad=bad)
            fix = t_fix.format(good=good)
            prior_fix = t_fix.format(good=prior_wrong)
            # Half with [HISTORY] only (ctx=[]), half with both [HISTORY] and ctx=[good]
            for ctx in ([], [good]):
                inp = format_v13_input(raw, ctx, history=hist, prev_commit="")
                sft_rows.append({"instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION, "input": inp, "output": f"POLISH:{fix}"})
                dpo_rows.append({
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "input": inp,
                    "chosen": f"POLISH:{fix}",
                    "rejected": f"POLISH:{prior_fix}",
                    "neg_kind": "missed_oov_history",
                })
                dpo_rows.append({
                    "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
                    "input": inp,
                    "chosen": f"POLISH:{fix}",
                    "rejected": "KEEP",
                    "neg_kind": "missed_oov_history",
                })

    rng.shuffle(sft_rows)
    rng.shuffle(dpo_rows)
    return sft_rows, dpo_rows


def ensure_v14_delta_files(delta_dir: pathlib.Path, hf_repo: str = "mlpupil/chime-models") -> None:
    """Downloads cached Qwen4 v0.34 datasets from public Hugging Face repo if missing locally."""
    delta_dir.mkdir(parents=True, exist_ok=True)
    needed = ("v14_delta_sft_train.jsonl", "v14_delta_sft_val.jsonl", "v14_delta_dpo_pairs.jsonl")
    if all((delta_dir / f).is_file() for f in needed):
        return
    from huggingface_hub import hf_hub_download
    import shutil

    for fname in needed:
        dst = delta_dir / fname
        if not dst.is_file():
            print(f"[HF Fetch] Downloading {hf_repo}:voice/datasets/qwen4_v34/{fname} ...", flush=True)
            cached = hf_hub_download(
                repo_id=hf_repo,
                filename=f"voice/datasets/qwen4_v34/{fname}",
                repo_type="model",
            )
            shutil.copy2(cached, dst)


def stamp_v14_config(out_dir: pathlib.Path, extra: Optional[Dict[str, Any]] = None) -> None:
    cfg_p = out_dir / "rewrite_lora_config.json"
    cfg = json.loads(cfg_p.read_text("utf-8"))
    cfg["version"] = "v14"
    cfg["keep_early_exit_margin"] = 6.0
    if extra:
        cfg.update(extra)
    cfg_p.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def run_smoke_test() -> None:
    v13_smoke_test()
    assert V14_DPO_WEIGHTS["missed_cancel"] == 5.0
    assert V14_DPO_WEIGHTS["missed_homophone_override"] == 4.5
    sft_b, dpo_b = build_targeted_contrastive_boost(random.Random(42))
    assert len(sft_b) >= 300 and len(dpo_b) >= 600
    print(f"[v14 SMOKE PASS] r2 balanced DPO weights & targeted boost ({len(sft_b)} SFT / {len(dpo_b)} DPO) verified.")


def main() -> None:
    ap = argparse.ArgumentParser(description="Train Rewrite-LoRA v14_r2 with Qwen4 contrastive homophone DPO")
    ap.add_argument("--v13-sft-train", type=pathlib.Path, default=pathlib.Path("/content/v13_sft_train.jsonl"))
    ap.add_argument("--v13-dpo-pairs", type=pathlib.Path, default=pathlib.Path("/content/v13_dpo_pairs.jsonl"))
    ap.add_argument("--v14-delta-dir", type=pathlib.Path, default=pathlib.Path("/content/qwen4_v34_data"))
    ap.add_argument("--warm-start-lora", type=pathlib.Path, default=pathlib.Path("/content/rewrite_lora_v13_soup30.safetensors"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/out_rewrite_v14"))
    ap.add_argument("--mlx-base-repo", type=str, default="mlx-community/Qwen3-1.7B-4bit")
    ap.add_argument("--max-sft-steps", type=int, default=650)
    ap.add_argument("--dpo-steps", type=int, default=160)
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=1024)
    ap.add_argument("--lr-sft", type=float, default=4.5e-5)
    ap.add_argument("--lr-dpo", type=float, default=8.0e-6)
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
    rng = random.Random(20261234)

    from transformers import AutoTokenizer

    ensure_v14_delta_files(args.v14_delta_dir)
    v13_sft = [json.loads(ln) for ln in args.v13_sft_train.read_text("utf-8").splitlines() if ln.strip()]
    v13_dpo = [json.loads(ln) for ln in args.v13_dpo_pairs.read_text("utf-8").splitlines() if ln.strip()]
    v14_sft = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_train.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_val = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_sft_val.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    v14_dpo = [json.loads(ln) for ln in (args.v14_delta_dir / "v14_delta_dpo_pairs.jsonl").read_text("utf-8").splitlines() if ln.strip()]
    boost_sft, boost_dpo = build_targeted_contrastive_boost(rng)

    # Gate 0 assertions: preserve 100% of v13 (NO truncation!), oversample CANCEL/REPLACE/gloss,
    # and mix 1x Qwen4 v14 delta + targeted multi-occurrence & OOV-history boost.
    v13_non_unified = [r for r in v13_sft if not str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_unified = [r for r in v13_sft if str(r.get("instruction", "")).startswith("Polish this speech recognition")]
    v13_cancel = [r for r in v13_unified if str(r.get("output", "")).strip() == "CANCEL"]
    v13_replace = [r for r in v13_unified if str(r.get("output", "")).strip().startswith("REPLACE:")]
    sft_rows = (
        v13_non_unified
        + v13_unified
        + (v13_cancel * 4)
        + (v13_replace * 2)
        + v14_sft
        + (boost_sft * 2)
    )
    val_inputs = {r["input"] for r in v14_val}
    sft_rows = [r for r in sft_rows if r["input"] not in val_inputs]
    rng.shuffle(sft_rows)

    # Mine explicit CANCEL vs KEEP/POLISH DPO pairs so CANCEL margin never regresses!
    cancel_dpo: List[Dict[str, Any]] = []
    for r in v13_cancel:
        cancel_dpo.append({
            "instruction": r["instruction"],
            "input": r["input"],
            "chosen": "CANCEL",
            "rejected": "KEEP",
            "neg_kind": "missed_cancel",
        })
    # Strictly balance DPO pool: 60% chosen=POLISH/CANCEL vs 40% chosen=KEEP (prevents KEEP collapse!)
    all_dpo_raw = v14_dpo + boost_dpo + v13_dpo + cancel_dpo
    dpo_edit = [r for r in all_dpo_raw if not str(r.get("chosen", "")).strip().startswith("KEEP")]
    dpo_keep = [r for r in all_dpo_raw if str(r.get("chosen", "")).strip().startswith("KEEP")]
    rng.shuffle(dpo_edit)
    rng.shuffle(dpo_keep)
    n_total_dpo = args.dpo_steps * 4
    n_edit = int(n_total_dpo * 0.60)
    n_keep = n_total_dpo - n_edit
    dpo_rows = dpo_edit[:n_edit] + dpo_keep[:n_keep]
    rng.shuffle(dpo_rows)

    assert len(v14_sft) >= 1000 and len(v13_non_unified) >= 500 and len(v13_cancel) >= 20, (
        f"Gate 0 FAIL: v14={len(v14_sft)} non_uni={len(v13_non_unified)} cancel={len(v13_cancel)}"
    )
    print(
        f"[Gate 0 PASS] v14_r2 sft={len(sft_rows)} (v13_uni={len(v13_unified)}, cancel={len(v13_cancel)}x5, "
        f"replace={len(v13_replace)}x3, qwen4={len(v14_sft)}, boost={len(boost_sft)}x2) | "
        f"dpo={len(dpo_rows)} (edit={n_edit}, keep={n_keep}) kinds={dict(Counter(r.get('neg_kind', 'unk') for r in dpo_rows))}",
        flush=True,
    )

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    model, snap, _ = load_bit_exact_mlx_4bit_student(args.mlx_base_repo, device, model_dtype=amp_dtype)
    tok = AutoTokenizer.from_pretrained(str(snap), trust_remote_code=False)
    eos_id = tok.convert_tokens_to_ids("<|im_end|>") or tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    attached = attach_quant_parity_lora(model, rank=args.rank, alpha=args.alpha, group_size=64, already_quantized=True)
    assert attached == 112
    load_warm_start_lora(model, args.warm_start_lora, device)

    sft_enc = [
        item for r in sft_rows
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]
    val_enc = [
        item for r in v14_val[:160]
        if (item := tokenize_sft_example(tok, build_qwen3_chatml(r["input"], r["instruction"]), r["output"], eos_id, max_len=args.max_seq_len)) is not None
    ]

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
            for i in range(0, len(val_enc), 8):
                ids, lbs, att = collate_padded(val_enc[i : i + 8])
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

    base_val = eval_val_nll()
    print(f"[Baseline v13_soup30 Val NLL on v14 contrastive val] {base_val:.4f}", flush=True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=args.lr_sft, weight_decay=0.01)
    sft_sorted = sorted(sft_enc, key=lambda x: len(x[0]))
    microbatches = [sft_sorted[j : j + args.batch_size] for j in range(0, len(sft_sorted), args.batch_size)]
    rng.shuffle(microbatches)
    total_sft_steps = min(args.max_sft_steps, max(1, len(microbatches) // args.grad_accum))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_sft_steps, eta_min=args.lr_sft * 0.08)

    model.train()
    opt.zero_grad()
    opt_step = 0
    acc_loss = 0.0
    t0 = time.perf_counter()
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
        loss.backward()
        acc_loss += float(loss.item())
        if (mb_idx + 1) % args.grad_accum == 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad()
            opt_step += 1
            if opt_step % 25 == 0 or opt_step <= 5 or opt_step == total_sft_steps:
                print(
                    f"[v14 SFT {opt_step}/{total_sft_steps}] loss={acc_loss:.4f} lr={sched.get_last_lr()[0]:.2e} "
                    f"elapsed={(time.perf_counter()-t0)/60:.1f}m",
                    flush=True,
                )
                write_progress("v14_sft", opt_step, total_sft_steps, acc_loss)
            acc_loss = 0.0

    sft_val = eval_val_nll()
    sft_dir = args.out_dir / "sft"
    sft_st, _ = export_clean_lora_safetensors(model, sft_dir, rank=args.rank, alpha=args.alpha)
    stamp_v14_config(sft_dir, {"val_nll": round(sft_val, 5), "base_val_nll": round(base_val, 5)})
    print(f"[v14 SFT Saved] val_nll={sft_val:.4f} (delta={sft_val-base_val:+.4f}) -> {sft_st}", flush=True)

    # Stage 2: Symmetric Contrastive Homophone DPO
    dpo_enc: List[Tuple[Tuple[List[int], List[int]], Tuple[List[int], List[int]], float]] = []
    for r in dpo_rows:
        p = build_qwen3_chatml(r["input"], r["instruction"])
        c = tokenize_sft_example(tok, p, r["chosen"], eos_id, max_len=args.max_seq_len)
        j = tokenize_sft_example(tok, p, r["rejected"], eos_id, max_len=args.max_seq_len)
        if c is not None and j is not None:
            dpo_enc.append((c, j, float(V14_DPO_WEIGHTS.get(r.get("neg_kind", ""), 2.0))))
    dpo_enc = dpo_enc[: args.dpo_steps * 4]
    print(f"[v14 DPO] Precomputing frozen SFT reference logps for {len(dpo_enc)} pairs...", flush=True)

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
            ref_lps.extend(zip(c_lp.tolist(), r_lp.tolist()))

    n_dpo = max(1, len(dpo_enc) // 4)
    opt_dpo = torch.optim.AdamW(trainable, lr=args.lr_dpo, weight_decay=0.01)
    sched_dpo = torch.optim.lr_scheduler.CosineAnnealingLR(opt_dpo, T_max=n_dpo, eta_min=args.lr_dpo * 0.05)
    model.train()
    opt_dpo.zero_grad()
    t_dpo0 = time.perf_counter()
    dpo_step = 0
    for i in range(0, len(dpo_enc), 4):
        sl = dpo_enc[i : i + 4]
        rl = ref_lps[i : i + 4]
        c_ids, c_lbs, c_att = collate_padded([x[0] for x in sl])
        r_ids, r_lbs, r_att = collate_padded([x[1] for x in sl])
        w_t = torch.tensor([x[2] for x in sl], dtype=torch.float32, device=device)
        ref_c = torch.tensor([x[0] for x in rl], dtype=torch.float32, device=device)
        ref_r = torch.tensor([x[1] for x in rl], dtype=torch.float32, device=device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            pol_c = compute_response_logp(model(input_ids=c_ids, attention_mask=c_att).logits, c_lbs)
            pol_r = compute_response_logp(model(input_ids=r_ids, attention_mask=r_att).logits, r_lbs)
            loss = compute_weighted_dpo_loss(
                pol_c, pol_r, ref_c, ref_r, w_t, beta=0.15, sft_nll_bonus=0.15,
                chosen_tok_counts=(c_lbs[:, 1:] != -100).sum(dim=-1).float(),
            )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt_dpo.step()
        sched_dpo.step()
        opt_dpo.zero_grad()
        dpo_step += 1
        if dpo_step % 25 == 0 or dpo_step <= 5 or dpo_step == n_dpo:
            print(
                f"[v14 DPO {dpo_step}/{n_dpo}] loss={float(loss.item()):.4f} elapsed={(time.perf_counter()-t_dpo0)/60:.1f}m",
                flush=True,
            )
            write_progress("v14_dpo", dpo_step, n_dpo, float(loss.item()))

    dpo_dir = args.out_dir / "dpo"
    dpo_st, n_t = export_clean_lora_safetensors(model, dpo_dir, rank=args.rank, alpha=args.alpha)
    stamp_v14_config(dpo_dir)
    for w, tag in ((0.20, "soup_20"), (0.35, "soup_35"), (0.50, "soup_50")):
        sd_dir = args.out_dir / tag
        build_lora_soup(sft_st, dpo_st, sd_dir, dpo_weight=w, rank=args.rank, alpha=args.alpha)
        stamp_v14_config(sd_dir, {"soup_dpo_weight": w})
    print(f"[v14_r2 COMPLETE] Exported {n_t} tensors across sft/dpo/soup_20/soup_35/soup_50 -> {args.out_dir}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
