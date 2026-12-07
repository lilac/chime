#!/usr/bin/env python3
"""
Modal H100 (80GB VRAM / 128GB RAM) End-to-End Runner for Chime v0.34 (`Qwen4-35B-A3B-FP8` Teacher).

Executes all 3 stages sequentially on a single ephemeral H100 container, committing every stage's
outputs to persistent `chime-train-vol:/v34_work/` so zero progress is ever lost, and automatically
shuts down the H100 container the instant the run finishes:

  Stage 1: Native-Chinese `Qwen/Qwen4-35B-A3B-FP8` via vLLM (`--language-model-only`, non-thinking)
           -> `v14_delta_{sft_train,sft_val,dpo_pairs}.jsonl` (10,000 voice contrastive items)
           -> `bi12l_semantic_pairs.jsonl` (~22,000-26,000 `pypinyin`-verified exact-pinyin pairs)
  Stage 2: Warm-Start `Rewrite-LoRA v14` (`v13 soup_30` + replay + 5:1 Symmetric Contrastive DPO)
           -> `/vol/v34_work/out_rewrite_v14/{sft,dpo,soup_30,soup_50}`
  Stage 3: `BI-12L v34` Same-Basin Contrastive Semantic Ranking + Self-KL + `log Z` + QAT 4/8-bit
           -> `/vol/v34_work/out_bi12l_v34/{bi12l_v34_soup_35_fp16,soup_50,full_100}.safetensors`

Usage:
    modal volume put chime-train-vol /tmp/chime_v14_upload_bundle.tar.gz /v34_work/bundle/chime_v14_upload_bundle.tar.gz
    modal run tools/modal_run_v34_qwen4_pipeline.py
"""

from __future__ import annotations

import os
import pathlib
import subprocess
import sys
import tarfile
import time

import modal

APP_NAME = "chime-v34-qwen4-h100"
VOL_NAME = "chime-train-vol"

app = modal.App(APP_NAME)
vol = modal.Volume.from_name(VOL_NAME, create_if_missing=True)

image = (
    modal.Image.from_registry("vllm/vllm-openai:qwen4")
    .entrypoint([])
    .run_commands(
        "PY=$(which python3 || find / -name python3 -type f -executable 2>/dev/null | head -n 1); "
        "echo Using PY=$PY; ln -sf \"$PY\" /usr/local/bin/python; "
        "(uv pip install --system 'pypinyin>=0.53.0' 'accelerate>=1.5.0' || \"$PY\" -m pip install 'pypinyin>=0.53.0' 'accelerate>=1.5.0')"
    )
    .add_local_file("tools/gpu_qwen4_synth_v34.py", remote_path="/root/v34/gpu_qwen4_synth_v34.py")
    .add_local_file("tools/colab_train_unified_rewrite_v14.py", remote_path="/root/v34/colab_train_unified_rewrite_v14.py")
    .add_local_file("tools/colab_train_bi12l_v34_semantic_rank.py", remote_path="/root/v34/colab_train_bi12l_v34_semantic_rank.py")
    .add_local_file("tools/batch_label_v13_claude_haiku.py", remote_path="/root/v34/batch_label_v13_claude_haiku.py")
    .add_local_file("tools/colab_train_unified_rewrite_v13.py", remote_path="/root/v34/colab_train_unified_rewrite_v13.py")
    .add_local_file("tools/colab_train_macos_bi12l_v30_samebasin.py", remote_path="/root/v34/colab_train_macos_bi12l_v30_samebasin.py")
)


def _run_stage(name: str, cmd: list[str], env: dict[str, str]) -> float:
    print(f"\n{'=' * 76}\n[v0.34 H100] START: {name}\n  cmd: {' '.join(cmd)}\n{'=' * 76}", flush=True)
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, env=env, cwd="/root/v34", check=False)
    vol.commit()
    elapsed = time.perf_counter() - t0
    if proc.returncode != 0:
        raise RuntimeError(f"Stage '{name}' failed with exit code {proc.returncode} after {elapsed:.1f}s")
    print(f"[v0.34 H100] DONE: {name} in {elapsed / 60:.1f} min", flush=True)
    return elapsed


@app.function(
    image=image,
    volumes={"/vol": vol},
    secrets=[modal.Secret.from_name("chime-hf-token")],
    gpu="H100",
    cpu=16,
    memory=131072,
    timeout=7200,
)
def run_v34_pipeline(
    voice_total: int = 10000,
    kb_total: int = 14000,
    concurrency: int = 64,
    v14_sft_steps: int = 650,
    v14_dpo_steps: int = 450,
    bi12l_steps: int = 800,
) -> dict:
    t_all = time.perf_counter()
    work = pathlib.Path("/vol/v34_work")
    hf_cache = pathlib.Path("/vol/hf_cache")
    bundle_dir = work / "bundle"
    synth_dir = work / "qwen4_v34_data"
    out_v14 = work / "out_rewrite_v14"
    out_bi12l = work / "out_bi12l_v34"
    bi12l_work = work / "chime_bi12l_v34"
    for d in (work, hf_cache, synth_dir, out_v14, out_bi12l, bi12l_work):
        d.mkdir(parents=True, exist_ok=True)

    # Extract uploaded v13 replay bundle into /tmp/v14_replay (fast local NVMe)
    replay_dir = pathlib.Path("/tmp/v14_replay")
    replay_dir.mkdir(parents=True, exist_ok=True)
    tar_path = bundle_dir / "chime_v14_upload_bundle.tar.gz"
    assert tar_path.is_file(), f"Missing uploaded bundle at {tar_path}"
    with tarfile.open(tar_path, "r:gz") as tf:
        tf.extractall(replay_dir)
    print(f"[v0.34 H100] Extracted replay bundle to {replay_dir}: {sorted(p.name for p in replay_dir.iterdir())}", flush=True)

    env = os.environ.copy()
    env["HF_HOME"] = str(hf_cache)
    env["HF_HUB_CACHE"] = str(hf_cache / "hub")
    env["HF_HUB_DISABLE_XET"] = "1"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["PYTHONPATH"] = f"/root/v34:{replay_dir}:{env.get('PYTHONPATH', '')}"

    timings: dict[str, float] = {}

    # Stage 1: Qwen4-35B-A3B-FP8 teacher synthesis (resumable: skips if already committed on volume)
    synth_marker = synth_dir / "synth_summary.json"
    if synth_marker.is_file() and (synth_dir / "bi12l_semantic_pairs.jsonl").is_file():
        print(f"[v0.34 H100] Stage 1 already cached at {synth_dir}, skipping.", flush=True)
        timings["stage1_synth_s"] = 0.0
    else:
        timings["stage1_synth_s"] = _run_stage(
            "Stage 1: Qwen4-35B-A3B-FP8 Teacher Synthesis",
            [
                sys.executable, "-u", "/root/v34/gpu_qwen4_synth_v34.py",
                "--out-dir", str(synth_dir),
                "--voice-total", str(voice_total),
                "--kb-total", str(kb_total),
                "--concurrency", str(concurrency),
            ],
            env,
        )

    # Stage 2: Rewrite-LoRA v14 (Warm-Start from v13 soup_30 + 5:1 Symmetric Contrastive DPO)
    v14_marker = out_v14 / "soup_30" / "rewrite_lora.safetensors"
    if v14_marker.is_file():
        print(f"[v0.34 H100] Stage 2 already cached at {out_v14}, skipping.", flush=True)
        timings["stage2_v14_s"] = 0.0
    else:
        timings["stage2_v14_s"] = _run_stage(
            "Stage 2: Rewrite-LoRA v14 SFT + Symmetric Contrastive DPO",
            [
                sys.executable, "-u", "/root/v34/colab_train_unified_rewrite_v14.py",
                "--v13-sft-train", str(replay_dir / "v13_sft_train.jsonl"),
                "--v13-dpo-pairs", str(replay_dir / "v13_dpo_pairs.jsonl"),
                "--v14-delta-dir", str(synth_dir),
                "--warm-start-lora", str(replay_dir / "rewrite_lora_v13_soup30.safetensors"),
                "--out-dir", str(out_v14),
                "--max-sft-steps", str(v14_sft_steps),
                "--dpo-steps", str(v14_dpo_steps),
                "--batch-size", "8",
                "--grad-accum", "4",
            ],
            env,
        )

    # Stage 3: BI-12L v34 Same-Basin Semantic Ranking Distillation + STE QAT 4/8-bit
    bi12l_marker = out_bi12l / "v34_bi12l_report.json"
    if bi12l_marker.is_file():
        print(f"[v0.34 H100] Stage 3 already cached at {out_bi12l}, skipping.", flush=True)
        timings["stage3_bi12l_s"] = 0.0
    else:
        timings["stage3_bi12l_s"] = _run_stage(
            "Stage 3: BI-12L v34 Contrastive Semantic Ranking + QAT",
            [
                sys.executable, "-u", "/root/v34/colab_train_bi12l_v34_semantic_rank.py",
                "--pairs-jsonl", str(synth_dir / "bi12l_semantic_pairs.jsonl"),
                "--work-dir", str(bi12l_work),
                "--out-dir", str(out_bi12l),
                "--steps", str(bi12l_steps),
                "--batch-size", "32",
            ],
            env,
        )

    vol.commit()
    total_s = time.perf_counter() - t_all
    print(f"\n[v0.34 H100] ALL 3 STAGES COMPLETE in {total_s / 60:.1f} min! Container shutting down now.", flush=True)
    return {
        "total_min": round(total_s / 60.0, 2),
        "timings": {k: round(v / 60.0, 2) for k, v in timings.items()},
        "synth_summary": (synth_dir / "synth_summary.json").read_text("utf-8") if synth_marker.is_file() else "",
        "bi12l_report": bi12l_marker.read_text("utf-8") if bi12l_marker.is_file() else "",
    }


@app.local_entrypoint()
def main(
    voice_total: int = 10000,
    kb_total: int = 14000,
    concurrency: int = 64,
    v14_sft_steps: int = 650,
    v14_dpo_steps: int = 450,
    bi12l_steps: int = 800,
) -> None:
    res = run_v34_pipeline.remote(
        voice_total=voice_total,
        kb_total=kb_total,
        concurrency=concurrency,
        v14_sft_steps=v14_sft_steps,
        v14_dpo_steps=v14_dpo_steps,
        bi12l_steps=bi12l_steps,
    )
    print("\n=== MODAL H100 v0.34 PIPELINE RESULT ===")
    print(res)
