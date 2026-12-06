#!/usr/bin/env python3
"""Quantize Qwen/Qwen3-ASR-0.6B into a compact MLX-native safetensors voice pack for Chime.

Design:
- Strips the `thinker.` prefix and drops the redundant tied `lm_head.weight` (verified equal to
  `model.embed_tokens.weight`).
- Converts `audio_tower.conv2d*.weight` from PyTorch OIHW `[out, in, kH, kW]` to MLX OHWI
  `[out, kH, kW, in]` and keeps Conv2d / LayerNorm / RMSNorm / proj1 / proj2 in FP16 for accuracy.
- Independently quantizes:
  * `audio_tower` linear weights (`conv_out` + 18 encoder layers) with `--audio-bits` (16/8/4)
  * `model.embed_tokens.weight` (tied with `lm_head`) with `--embed-bits` (16/8/4)
  * `model.layers.*` linear weights (28 Qwen3 decoder layers) with `--decoder-bits` (16/8/4)
  using MLX affine quantization (`group_size=64`), matching `crates/neural` (`mlx-rs 0.34`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from pathlib import Path

import mlx.core as mx
import numpy as np


def quantize_weight(w: mx.array, bits: int, group_size: int) -> tuple[mx.array, mx.array, mx.array]:
    w_f16 = w.astype(mx.float16)
    wq, scales, biases = mx.quantize(w_f16, group_size=group_size, bits=bits)
    mx.eval(wq, scales, biases)
    return wq, scales, biases


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1024 * 1024):
            h.update(chunk)
    return h.hexdigest()


def should_quantize_group(name: str, w: mx.array, audio_bits: int, embed_bits: int, decoder_bits: int) -> int:
    if w.ndim != 2 or not name.endswith(".weight"):
        return 16
    if name == "model.embed_tokens.weight":
        return embed_bits
    if name.startswith("audio_tower.layers.") or name == "audio_tower.conv_out.weight":
        return audio_bits
    if name.startswith("model.layers."):
        return decoder_bits
    return 16


def convert(
    src_dir: Path,
    out_dir: Path,
    audio_bits: int,
    embed_bits: int,
    decoder_bits: int,
    group_size: int,
    model_tag: str = "",
) -> dict:
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)

    single_path = src_dir / "model.safetensors"
    index_path = src_dir / "model.safetensors.index.json"
    if single_path.is_file():
        raw_weights = mx.load(str(single_path))
    elif index_path.is_file():
        idx = json.loads(index_path.read_text(encoding="utf-8"))
        shard_files = sorted(set(idx["weight_map"].values()))
        raw_weights = {}
        for sf in shard_files:
            raw_weights.update(mx.load(str(src_dir / sf)))
    else:
        raise FileNotFoundError(f"Neither model.safetensors nor model.safetensors.index.json found in {src_dir}")
    src_cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))

    # Verify tie_word_embeddings before dropping lm_head.weight.
    if "thinker.lm_head.weight" in raw_weights and "thinker.model.embed_tokens.weight" in raw_weights:
        diff = mx.max(
            mx.abs(
                raw_weights["thinker.lm_head.weight"].astype(mx.float32)
                - raw_weights["thinker.model.embed_tokens.weight"].astype(mx.float32)
            )
        ).item()
        if diff > 1e-6:
            raise ValueError(f"lm_head.weight and embed_tokens.weight differ (max abs diff={diff})")

    out_tensors: dict[str, mx.array] = {}
    quant_map: dict[str, int] = {}

    for k, v in raw_weights.items():
        name = k[len("thinker.") :] if k.startswith("thinker.") else k
        if name in ("lm_head.weight", "lm_head.shared_embed.weight") or name.startswith("lm_head."):
            continue
        if "conv2d" in name and name.endswith(".weight") and v.ndim == 4:
            # PyTorch OIHW -> MLX OHWI
            v = mx.transpose(v, (0, 2, 3, 1)).astype(mx.float16)
            mx.eval(v)
            out_tensors[name] = v
            continue

        bits = should_quantize_group(name, v, audio_bits, embed_bits, decoder_bits)
        if bits in (3, 4, 6, 8):
            if v.shape[-1] % group_size != 0:
                raise ValueError(f"Tensor {name} shape {v.shape} not divisible by group_size={group_size}")
            wq, scales, biases = quantize_weight(v, bits=bits, group_size=group_size)
            stem = name[: -len(".weight")]
            out_tensors[name] = wq
            out_tensors[f"{stem}.scales"] = scales
            out_tensors[f"{stem}.biases"] = biases
            quant_map[stem] = bits
        else:
            v16 = v.astype(mx.float16)
            mx.eval(v16)
            out_tensors[name] = v16

    weights_path = out_dir / "model.safetensors"
    mx.save_safetensors(str(weights_path), out_tensors)

    # Copy tokenizer files needed by pure-Rust BPE tokenizer.
    for fname in ("vocab.json", "merges.txt", "tokenizer_config.json"):
        src_file = src_dir / fname
        if src_file.is_file():
            shutil.copyfile(src_file, out_dir / fname)

    thinker = src_cfg["thinker_config"]
    audio = thinker["audio_config"]
    text = thinker["text_config"]

    eos_ids = [151645, 151643]
    vocab_path = out_dir / "vocab.json"
    if vocab_path.is_file():
        vmap = json.loads(vocab_path.read_text(encoding="utf-8"))
        im_end = vmap.get("<|im_end|>")
        eot = vmap.get("<|endoftext|>")
        if isinstance(im_end, int) and isinstance(eot, int):
            eos_ids = [im_end, eot]

    is_17b = int(text.get("hidden_size", 1024)) >= 2048
    source_model_name = "Qwen/Qwen3-ASR-1.7B" if is_17b else "Qwen/Qwen3-ASR-0.6B"
    voice_cfg = {
        "format": "chime-qwen3-asr-mlx-v1",
        "source_model": source_model_name,
        "supports_written_style": bool(src_cfg.get("supports_written_style", False)),
        "supports_deliver_mode": bool(src_cfg.get("supports_deliver_mode", False)),
        "quantization": {
            "mode": "affine",
            "group_size": group_size,
            "audio_bits": audio_bits,
            "embed_bits": embed_bits,
            "decoder_bits": decoder_bits,
        },
        "audio_start_token_id": thinker["audio_start_token_id"],
        "audio_end_token_id": thinker["audio_end_token_id"],
        "audio_token_id": thinker["audio_token_id"],
        "eos_token_ids": eos_ids,
        "audio": {
            "num_mel_bins": audio["num_mel_bins"],
            "d_model": audio["d_model"],
            "downsample_hidden_size": audio["downsample_hidden_size"],
            "encoder_attention_heads": audio["encoder_attention_heads"],
            "encoder_ffn_dim": audio["encoder_ffn_dim"],
            "encoder_layers": audio["encoder_layers"],
            "max_source_positions": audio["max_source_positions"],
            "n_window": audio["n_window"],
            "n_window_infer": audio["n_window_infer"],
            "output_dim": audio["output_dim"],
            "scale_embedding": audio.get("scale_embedding", False),
        },
        "text": {
            "vocab_size": text["vocab_size"],
            "hidden_size": text["hidden_size"],
            "intermediate_size": text["intermediate_size"],
            "num_hidden_layers": text["num_hidden_layers"],
            "num_attention_heads": text["num_attention_heads"],
            "num_key_value_heads": text["num_key_value_heads"],
            "head_dim": text["head_dim"],
            "rms_norm_eps": text["rms_norm_eps"],
            "rope_theta": text["rope_theta"],
            "tie_word_embeddings": True,
        },
    }
    (out_dir / "voice_config.json").write_text(
        json.dumps(voice_cfg, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )

    elapsed = time.perf_counter() - t0
    manifest_files = []
    total_bytes = 0
    for fname in ("model.safetensors", "voice_config.json", "vocab.json", "merges.txt"):
        fpath = out_dir / fname
        if fpath.is_file():
            sz = fpath.stat().st_size
            total_bytes += sz
            manifest_files.append({"name": fname, "bytes": sz, "sha256": sha256_file(fpath)})

    pack_id = f"qwen3-asr-0.6b-a{audio_bits}e{embed_bits}d{decoder_bits}-g{group_size}"
    weights_sha8 = next((f["sha256"][:8] for f in manifest_files if f["name"] == "model.safetensors"), "unknown")
    tag = model_tag.strip() or pack_id
    manifest = {
        "pack_id": pack_id,
        "model_version": f"{tag}@{weights_sha8}",
        "total_bytes": total_bytes,
        "quantized_tensors": len(quant_map),
        "elapsed_sec": round(elapsed, 2),
        "files": manifest_files,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description="Quantize Qwen3-ASR-0.6B for Chime MLX voice")
    parser.add_argument("--src", type=Path, required=True, help="Source HF Qwen3-ASR-0.6B directory")
    parser.add_argument("--out", type=Path, required=True, help="Output directory")
    parser.add_argument("--audio-bits", type=int, choices=(3, 4, 6, 8, 16), default=4)
    parser.add_argument("--embed-bits", type=int, choices=(3, 4, 6, 8, 16), default=8)
    parser.add_argument("--decoder-bits", type=int, choices=(3, 4, 6, 8, 16), default=4)
    parser.add_argument("--group-size", type=int, default=64)
    parser.add_argument("--model-tag", type=str, default="", help="Human-readable wave/build tag (e.g. wave10-a8e8d4)")
    args = parser.parse_args()

    manifest = convert(
        src_dir=args.src,
        out_dir=args.out,
        audio_bits=args.audio_bits,
        embed_bits=args.embed_bits,
        decoder_bits=args.decoder_bits,
        group_size=args.group_size,
        model_tag=args.model_tag,
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
