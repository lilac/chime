#!/usr/bin/env python3
"""
Chime Local Apple Silicon MLX GPU (0 CU): Bit-Exact Native 4-Bit MLX `Rewrite-LoRA v11`
Same-Basin Refinement warm-started directly from shipped `v10` (`rewrite_lora.safetensors`).

Targets the 3 real-world flight-recorder edge cases discovered after `v0.30.1`:
  1. Pure-English & bilingual clock/date/entity self-repairs (`...at 2 p.m. uh, no 3 p.m.` /
     `...at 3 p.m. 呃，no 6 p.m.` -> replace old value with new value, NEVER drop the new value
     as happened in flight-recorder #760!).
  2. Contrastive `不光是 X，整体 Y` clauses (`KEEP`, NEVER duplicate `整体 Y` into clause 1 as
     happened in flight-recorder #769!).
  3. Hard-negative `KEEP` for meta-discussion of `noop`/`nope`/`cancel` and normal negative
     statements (`还是先不做了` / `可以都删掉了`, flight-recorder #620/#726/#761).

Strictly zero-leakage: never copies any Gate-5 or flight-recorder holdout sentences verbatim.
Exports multi-alpha linear soups (`0.35`, `0.50`, `0.75`, `1.00`) for Metal Gate-5 selection.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import sys
import time
from typing import List, Tuple

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
from mlx.utils import tree_map
import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from kaggle_train_rewrite_lora_v10 import (  # noqa: E402
    VOICE_SELF_REPAIR_INSTRUCTION,
    build_chatml_prompt,
    build_targeted_dataset,
)
from train_rewrite_lora_v10_mlx import (  # noqa: E402
    DEFAULT_MODEL_DIR,
    FrozenQwen3_17B,
    RewriteLoraBank,
    forward_qwen3_17b,
)


def build_v11_english_and_hardneg_dataset(seed: int = 20261206) -> List[Tuple[str, str, str]]:
    """Zero-leakage English/bilingual self-repair + contrastive KEEP dataset."""
    rng = random.Random(seed)
    rows: List[Tuple[str, str, str]] = []

    # 1. Pure-English time/schedule/number self-repairs (diverse templates, zero holdout overlap).
    en_time_slots = [
        ("9 a.m.", "10 a.m."),
        ("10 a.m.", "11 a.m."),
        ("1 p.m.", "2 p.m."),
        ("2 p.m.", "3 p.m."),
        ("3 p.m.", "6 p.m."),
        ("6 p.m.", "7 p.m."),
        ("7:30 p.m.", "8:00 p.m."),
        ("8:15 a.m.", "8:45 a.m."),
        ("noon", "1 p.m."),
        ("Monday", "Tuesday"),
        ("Wednesday", "Thursday"),
        ("Thursday", "Friday"),
        ("June 3rd", "June 5th"),
        ("October 12th", "October 14th"),
    ]
    en_frames = [
        ("Let's schedule the design review on", ""),
        ("Can we move the standup to", "?"),
        ("Please book the conference room at", "."),
        ("We should start the release sync at", "."),
        ("I'll call the vendor around", "."),
        ("The flight lands on", "."),
        ("Let's push the demo to", "."),
        ("Could we meet for coffee at", "?"),
    ]
    en_cues = [
        "uh, no",
        "um, no",
        "呃，no",
        "呃, no",
        "wait, no",
        "actually, no",
        "sorry,",
        "I mean",
        "wait,",
        "no,",
    ]
    for old_t, new_t in en_time_slots:
        for _ in range(4):
            prefix, punct = rng.choice(en_frames)
            cue = rng.choice(en_cues)
            if "on" in prefix and (":" in old_t or "a.m." in old_t or "p.m." in old_t):
                prefix = prefix.replace(" on", " at")
            if "at" in prefix and ("day" in old_t or "June" in old_t or "October" in old_t):
                prefix = prefix.replace(" at", " on")
            sep = rng.choice([". ", ", ", " "])
            draft = f"{prefix} {old_t}{sep}{cue} {new_t}{punct}"
            target = f"EDIT:{prefix} {new_t}{punct}"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))

    # 2. Pure-English entity / recipient / branch / environment / numeric self-repairs.
    en_swaps = [
        ("Please deploy the build to", "staging", "production", "."),
        ("Merge that branch into", "develop", "main", "."),
        ("Send the invoice over to", "Rachel", "Daniel", "."),
        ("We need to order", "twelve", "twenty", "licenses."),
        ("Set the timeout limit to", "30 seconds", "60 seconds", "."),
        ("Let's run the benchmark on", "T4", "A100", "."),
        ("Switch the backend store from", "MySQL", "Postgres", "."),
        ("Reserve a table for", "three people", "five people", "."),
        ("Bump the package version to", "0.4.1", "0.5.0", "."),
        ("Change the retry count to", "two", "four", "."),
        ("Assign the ticket back to", "Marcus", "Hannah", "."),
        ("Export the report as", "CSV", "PDF", "."),
    ]
    for pre, old_v, new_v, suf in en_swaps:
        for cue in rng.sample(en_cues, 4):
            draft = f"{pre} {old_v}, {cue} {new_v}{suf}"
            target = f"EDIT:{pre} {new_v}{suf}"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))
            draft2 = f"{pre} {old_v} {cue} {new_v}{suf}"
            rows.append((draft2, VOICE_SELF_REPAIR_INSTRUCTION, target))

    # 3. Code-switched ZH + EN time/entity self-repairs (`呃，no`).
    bi_swaps = [
        ("明天上午", "9 a.m.", "10 a.m.", "我们过一下方案。"),
        ("后天下午", "2 p.m.", "3 p.m.", "一起评审代码。"),
        ("今天晚上", "7 p.m.", "8 p.m.", "把测试跑完。"),
        ("把服务先发到", "staging", "production", "看看指标。"),
        ("这个脚本切到", "Python", "Rust", "跑会快很多。"),
        ("把超时时间调成", "5 seconds", "15 seconds", "吧。"),
        ("给", "Alice", "Bob", "发一封确认邮件。"),
        ("这次训练用", "3-bit", "4-bit", "量化效果更稳。"),
    ]
    for pre, old_v, new_v, suf in bi_swaps:
        for cue in ("呃，no", "uh, no", "wait no", "不对，"):
            draft = f"{pre} {old_v}，{cue} {new_v} {suf}"
            target = f"EDIT:{pre} {new_v} {suf}"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))

    # 4. Hard-negative `KEEP` for contrastive `不光是...整体...` (anti-duplication, #769).
    contrast_keeps = [
        "好好梳理一下文案，不光是首页的文案，整体的文案都需要打磨一下。",
        "认真检查一下性能，不光是冷启动的性能，整体的性能都要压测一遍。",
        "顺便优化一下动效，不光是弹窗的动效，整体的动效节奏要统一。",
        "重新看一遍权限，不光是管理员的权限，整体的权限模型都要收紧。",
        "仔细查一下日志，不光是登录接口的日志，整体的链路日志都要对齐。",
        "全面改一下配色，不光是暗黑模式的配色，整体的配色体系要重新设计。",
        "把文档补齐一下，不光是安装步骤的文档，整体的架构文档都要更新。",
        "Not only the login screen, the entire onboarding flow needs a cleanup.",
        "Not just the latency metric, the overall memory footprint should be checked.",
        "We should revisit the layout, not only the sidebar, the whole dashboard needs polish.",
    ]
    for s in contrast_keeps:
        for _ in range(3):
            rows.append((s, VOICE_SELF_REPAIR_INSTRUCTION, "KEEP"))

    # 5. Hard-negative `KEEP` for normal negative statements & meta-mentions of `noop`/`nope`/`cancel` (#620/#726/#761).
    meta_keeps = [
        "另外我想讨论一下现在的这个状态，nope，这个设计到底合理吗？",
        "我觉得协议里这个 noop 状态其实没什么必要，经常误判。",
        "今天这个需求还是先不做了，等明天评审完再定。",
        "那些临时生成的测试文件可以都删掉了。",
        "No, I think we should keep the original schema as is.",
        "Wait, does this cancel flag actually help in production?",
        "I don't think the noop state is useful here.",
        "先不发版，我们再跑一轮本地验证。",
        "这部分旧代码不用留了，直接清理掉就行。",
        "不要跳过单元测试，先把回归套件跑绿。",
        "算了，这个细节先记在 issue 里回头再看。",
        "没事，日志里这个警告是预期内的，不用管它。",
    ]
    for s in meta_keeps:
        for _ in range(3):
            rows.append((s, VOICE_SELF_REPAIR_INSTRUCTION, "KEEP"))

    # Mix with 45% anchor replay from v10's targeted dataset (preserving all v10 gains).
    v10_rows = build_targeted_dataset(seed=seed + 17)
    rng.shuffle(v10_rows)
    rows.extend(v10_rows[: max(240, len(rows))])
    rng.shuffle(rows)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=pathlib.Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--base-lora", type=pathlib.Path, default=DEFAULT_MODEL_DIR / "rewrite_lora.safetensors")
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/tmp/chime_rewrite_v11_mlx"))
    parser.add_argument("--steps", type=int, default=160)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=1.4e-5)
    parser.add_argument("--kl-weight", type=float, default=0.70)
    parser.add_argument("--first-token-weight", type=float, default=2.5)
    parser.add_argument("--seed", type=int, default=20261206)
    args = parser.parse_args()

    t0 = time.perf_counter()
    print(f"[v11-MLX] Loading 4-bit Qwen3-1.7B from {args.model_dir}", flush=True)
    base = FrozenQwen3_17B(args.model_dir)
    lora = RewriteLoraBank(args.base_lora, base.num_layers)
    print(f"[v11-MLX] Warm-started from {args.base_lora} in {time.perf_counter()-t0:.1f}s", flush=True)

    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(args.model_dir / "tokenizer.json"))
    eos_id = tok.token_to_id("<|im_end|>")
    assert eos_id is not None

    raw_rows = build_v11_english_and_hardneg_dataset(seed=args.seed)
    encoded: List[Tuple[List[int], int]] = []
    for text, inst, target in raw_rows:
        prompt = build_chatml_prompt(text, inst)
        p_ids = tok.encode(prompt, add_special_tokens=False).ids
        t_ids = tok.encode(target, add_special_tokens=False).ids + [eos_id]
        full = p_ids + t_ids
        if len(full) > 360 or len(t_ids) < 1:
            continue
        encoded.append((full, len(p_ids)))

    val_n = max(32, len(encoded) // 10)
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
            resp_h = h[0, p_len - 1 :]
            lg = base.lm_head(resp_h)
            lz = mx.logsumexp(lg, axis=-1)
            nll = (lz - mx.take_along_axis(lg, tgt[:, None], axis=-1).squeeze(-1)).sum()
            mx.eval(nll)
            tot_nll += float(nll.item())
            tot_tok += len(full) - p_len
        return tot_nll / max(1, tot_tok)

    v10_val_nll = eval_val(use_ref=True)
    print(f"[val-v10] val_nll={v10_val_nll:.4f}", flush=True)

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
    best_nll = v10_val_nll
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
                f"[v11-MLX {step:3d}/{args.steps}] ce={acc_ce/n_log:.4f} kl={acc_kl/n_log:.4f} "
                f"({time.perf_counter()-t1:.1f}s)",
                flush=True,
            )
            acc_ce = acc_kl = 0.0
            n_log = 0

        if step % 40 == 0 or step == args.steps:
            cur_val = eval_val(use_ref=False)
            print(
                f"[eval step {step}] val_nll={cur_val:.4f} (v10={v10_val_nll:.4f}, delta={cur_val - v10_val_nll:+.4f})",
                flush=True,
            )
            if cur_val < best_nll:
                best_nll = cur_val
                lora.export_soup(args.out_dir / "v11_best", soup_alpha=1.0)

    for sa, tag in ((0.35, "soup35"), (0.50, "soup50"), (0.75, "soup75"), (1.00, "v11_final")):
        lora.export_soup(args.out_dir / tag, soup_alpha=sa)
    print(
        f"MLX_REWRITE_LORA_V11_DONE best_val_nll={best_nll:.4f} vs v10={v10_val_nll:.4f} "
        f"elapsed={time.perf_counter()-t0:.1f}s out={args.out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
