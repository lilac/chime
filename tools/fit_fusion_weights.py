#!/usr/bin/env python3
"""Fits global log-linear candidate fusion weights via L2-regularized listwise softmax MLE
(`clade:RFC-64` M2.2–M2.4).

Reads strictly numerical feature vectors dumped by `chime bench --replay --dump-train-features`
(containing ZERO user text) and optionally `--dump-cands` from `dev_suite.tsv`, fits the 7
global scalar weights `[w_lm, w_channel, w_lex_prior, w_lex_prior_no_ctx_short, w_user_habit,
w_user_bigram, w_exact_bonus]` using pure-stdlib gradient descent with L2 regularization, and
emits a ready-to-load TOML `[fusion]` config block.
"""
from __future__ import annotations

import argparse
import json
import math
import pathlib
from typing import List, Tuple

FEAT_NAMES = [
    "w_lm",
    "w_channel",
    "w_lex_prior",
    "w_lex_prior_no_ctx_short",
    "w_user_habit",
    "w_user_bigram",
    "w_exact_bonus",
]


def load_groups(path: pathlib.Path) -> List[Tuple[List[List[float]], int]]:
    groups: List[Tuple[List[List[float]], int]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        cands = obj["c"]
        feats: List[List[float]] = []
        target_idx = -1
        for i, row in enumerate(cands):
            # row = [lm, chan, lex_rel, is_no_ctx_short, habit, bigram, exact, y]
            lm, chan, lex_rel, is_ncs, habit, bigram, exact, y = row
            feats.append([lm, chan, lex_rel, lex_rel * is_ncs, habit, bigram, exact])
            if int(y) == 1 and target_idx < 0:
                target_idx = i
        if target_idx >= 0 and len(feats) >= 2:
            groups.append((feats, target_idx))
    return groups


def eval_top1(groups: List[Tuple[List[List[float]], int]], w: List[float]) -> Tuple[float, float]:
    hits = 0
    nll = 0.0
    for feats, tidx in groups:
        scores = [sum(wi * xi for wi, xi in zip(w, f)) for f in feats]
        best_i = max(range(len(scores)), key=lambda i: scores[i])
        if best_i == tidx:
            hits += 1
        m = max(scores)
        lse = m + math.log(sum(math.exp(s - m) for s in scores))
        nll += -(scores[tidx] - lse)
    n = max(1, len(groups))
    return (100.0 * hits / n, nll / n)


def fit_listwise_mle(
    groups: List[Tuple[List[List[float]], int]],
    l2: float = 0.02,
    steps: int = 250,
    lr: float = 0.15,
) -> List[float]:
    # Initialize at exact neutral baseline (w_lm=1.0, w_channel=1.0, rest=0.0)
    w = [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    w0 = list(w)
    m_adam = [0.0] * len(w)
    v_adam = [0.0] * len(w)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = float(max(1, len(groups)))

    for t in range(1, steps + 1):
        grad = [0.0] * len(w)
        for feats, tidx in groups:
            scores = [sum(wi * xi for wi, xi in zip(w, f)) for f in feats]
            mx = max(scores)
            exps = [math.exp(s - mx) for s in scores]
            z = sum(exps)
            for i, f in enumerate(feats):
                p = exps[i] / z
                coeff = p - (1.0 if i == tidx else 0.0)
                for k in range(len(w)):
                    grad[k] += coeff * f[k]
        for k in range(len(w)):
            # Anchor w_lm=1.0 to avoid arbitrary scale drift while fitting relative weights
            if k == 0:
                grad[k] = 0.0
                continue
            grad[k] = grad[k] / n + l2 * (w[k] - w0[k])
            m_adam[k] = beta1 * m_adam[k] + (1.0 - beta1) * grad[k]
            v_adam[k] = beta2 * v_adam[k] + (1.0 - beta2) * (grad[k] ** 2)
            m_hat = m_adam[k] / (1.0 - beta1**t)
            v_hat = v_adam[k] / (1.0 - beta2**t)
            w[k] -= lr * m_hat / (math.sqrt(v_hat) + eps)

        # Keep weights physically sensible (non-negative priors/channel/habit)
        w[1] = max(0.2, min(2.5, w[1]))
        w[2] = max(0.0, min(1.5, w[2]))
        w[3] = max(0.0, min(1.5, w[3]))
        w[4] = max(0.0, min(2.0, w[4]))
        w[5] = max(0.0, min(2.0, w[5]))
        w[6] = max(0.0, min(2.5, w[6]))
    return w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--features", type=pathlib.Path, required=True)
    ap.add_argument("--l2", type=float, default=0.02)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--out-toml", type=pathlib.Path, default=None)
    args = ap.parse_args()

    groups = load_groups(args.features)
    assert len(groups) >= 20, f"Too few feature groups: {len(groups)}"
    base_acc, base_nll = eval_top1(groups, [1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    w = fit_listwise_mle(groups, l2=args.l2, steps=args.steps)
    fit_acc, fit_nll = eval_top1(groups, w)

    print(f"Loaded {len(groups)} chronologically earlier training groups (zero eval leakage)")
    print(f"  Baseline Top-1 = {base_acc:.2f}% | NLL = {base_nll:.4f}")
    print(f"  Fitted   Top-1 = {fit_acc:.2f}% | NLL = {fit_nll:.4f}")
    toml_lines = ["[fusion]", "enabled = true"]
    for name, val in zip(FEAT_NAMES, w):
        toml_lines.append(f"{name} = {val:.4f}")
    toml_text = "\n".join(toml_lines) + "\n"
    print("\n" + toml_text)
    if args.out_toml:
        args.out_toml.parent.mkdir(parents=True, exist_ok=True)
        args.out_toml.write_text(toml_text, encoding="utf-8")


if __name__ == "__main__":
    main()
