#!/usr/bin/env python3
"""
Stage 2B Task #1 (Colab A100): 15,000 Universal High-Difficulty Adversarial Audio Utterances ->
Empirical Pass-1 `Qwen3-ASR-1.7B a8e4d4` Noise Collector + Reusable Acoustic WAV Corpus.

100% Universal (zero hardcoded personal words): covers 6 domains (Software/AI/Cloud, Hardware,
Product, Finance, Academic, Daily Office) across the 5 failure modes under-represented in public
speech corpora:
  1. Bilingual code-switching + technical acronyms + ITN (`P0/P1`, `M5 Pro 64GB`, `RFC`, `ISBN`,
     `ATP`, `SQL`, `gRPC`, `v0.32.0`, `TestFlight`, `Kubernetes`, `PostgreSQL`)
  2. Paired TRUE spoken self-repairs (`明天四点，呃不对五点`) vs COUNTERFACTUAL non-repairs
     (`转到新账号还是只能重新上传？`, `EKS 不太适合，我们换方案`)
  3. Natural single/multi-char stutters & false starts (`测测试集`, `按按钮`, `另外另外一台`)
  4. 60+ universal Chinese technical/general contextual homophone pairs (`轮询/轮训`, `屏显/平险`,
     `长句/长剧`, `部署/步数`, `骨架/股价`, `第一性原理/第一行原理`, etc.)
  5. Short bilingual utterances guarding against ZH->EN translation flips

Synthesizes realistic multi-voice bilingual 16 kHz audio (async `edge-tts` across 12 neural
ZH/EN voices with laptop-mic speed/SNR augmentation), saves reusable `.npy`/`.wav` shard archive
for Task #2 (Acoustic LoRA), and immediately runs real `Qwen3-ASR-1.7B a8e4d4-g64` Pass-1
transcription to produce `pass1_adversarial_15k_v12.jsonl`.
"""

from __future__ import annotations

import argparse
import asyncio
import gc
import io
import json
import os
import pathlib
import random
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch

sys.path.insert(0, "/content")
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from colab_collect_pass1_noise_v12 import (  # noqa: E402
    UNIVERSAL_DISTRACTORS,
    apply_a8e4d4_quant_parity,
    strip_asr_wrapper,
    unwrap_generate_sequences,
)

ZH_VOICES: Tuple[str, ...] = (
    "zh-CN-XiaoxiaoNeural",
    "zh-CN-YunxiNeural",
    "zh-CN-YunjianNeural",
    "zh-CN-XiaoyiNeural",
    "zh-CN-YunyangNeural",
    "zh-CN-liaoning-XiaobeiNeural",
    "zh-TW-HsiaoChenNeural",
    "zh-TW-YunJheNeural",
)
EN_VOICES: Tuple[str, ...] = (
    "en-US-JennyNeural",
    "en-US-GuyNeural",
    "en-US-AriaNeural",
    "en-GB-SoniaNeural",
)

TECH_ACRONYMS: Tuple[str, ...] = (
    "RFC", "ISBN", "ATP", "MDM", "EKS", "SQL", "API", "SDK", "GPU", "CPU", "NPU",
    "CLI", "GUI", "PR", "CI", "CD", "HTTP", "HTTPS", "TLS", "SSH", "DNS", "CDN",
    "JWT", "OAuth", "gRPC", "REST", "JSON", "YAML", "TOML", "WAL", "IPC", "AX",
    "S3", "IAM", "KMS", "SQS", "SNS", "EC2", "ECS", "RDS", "VPC", "MLX", "CUDA",
    "ONNX", "GGUF", "LoRA", "DPO", "GRPO", "RLVR", "RAG", "BM25", "FAISS",
    "SLA", "SLO", "KPI", "OKR", "ROI", "SaaS", "ARR", "IPO", "EBITDA", "GAAP",
)

BILINGUAL_TECH_ENTITIES: Tuple[str, ...] = (
    "Open Library", "Claude Haiku", "Claude Sonnet", "Gemini Flash", "TestFlight",
    "Kubernetes", "PostgreSQL", "TypeScript", "WebAssembly", "PyTorch", "Terraform",
    "Prometheus", "SQLite", "DuckDB", "Parquet", "Cloudflare", "GitHub Actions",
    "Homebrew", "Safari", "Ghostty", "Xcode", "CoreML", "Metal", "SwiftUI",
    "iCloud", "MacBook", "iPhone", "Docker", "Redis", "Kafka", "Nginx", "GraphQL",
    "Next.js", "Tailwind", "Pulumi", "Cargo", "Rust", "Python", "FastAPI", "Actix",
    "Tokio", "Helix", "Raycast", "Karabiner", "Linear", "Notion", "Figma", "Slack",
)

ITN_SPECS: Tuple[Tuple[str, str], ...] = (
    ("P零", "P0"), ("P一", "P1"), ("P二", "P2"), ("P三", "P3"),
    ("L一", "L1"), ("L二", "L2"), ("L三", "L3"),
    ("M四 Pro", "M4 Pro"), ("M五 Pro", "M5 Pro"), ("H一百", "H100"), ("A一百", "A100"),
    ("六十四GB", "64GB"), ("三十二GB", "32GB"), ("一百二十八GB", "128GB"),
    ("一T", "1T"), ("两T", "2T"), ("四K", "4K"), ("八K", "8K"),
    ("零点三一点零", "0.31.0"), ("零点三二点零", "0.32.0"), ("一点二点五", "1.2.5"),
    ("百分之九十八点五", "98.5%"), ("百分之九十九点九", "99.9%"), ("三点五倍", "3.5倍"),
    ("四bit", "4-bit"), ("八bit", "8-bit"), ("十六bit", "16-bit"),
)

# Universal Chinese homophone pairs: (correct_word, domain_context_sentence_template, domain_ctx_terms)
ZH_HOMOPHONE_SCENARIOS: Tuple[Tuple[str, str, Tuple[str, ...]], ...] = (
    ("轮询", "这个后台任务是多久轮询一次接口状态？", ("轮询", "接口", "API")),
    ("屏显", "我们需要保证字体在低分屏显上的清晰度和边缘锐利度。", ("屏显", "字体", "清晰度")),
    ("长句", "用户输入超长句的时候，端到端解码延迟需要控制在二十毫秒内。", ("长句", "解码", "延迟")),
    ("一集", "这套历史课程准备按大纲一集一集地打磨出来。", ("一集", "课程", "大纲")),
    ("骨架", "从字形骨架和笔画比例来看，这一版平衡感好很多。", ("骨架", "字形", "笔画")),
    ("部署", "测试全部通过之后，就可以直接部署到生产环境了。", ("部署", "生产环境", "CI")),
    ("重试", "遇到网络超时的时候，客户端应该自动指数退避重试三次。", ("重试", "超时", "网络")),
    ("重做", "这个模块耦合太严重了，与其打补丁不如直接推倒重做。", ("重做", "模块", "重构")),
    ("初版", "先把设计文档的初版发出来，大家一起评审一下。", ("初版", "设计文档", "评审")),
    ("清洗", "训练模型之前必须先做严格的数据清洗和去重。", ("清洗", "去重", "训练")),
    ("校验", "所有下载的安装包都必须通过签名和哈希校验才能安装。", ("校验", "哈希", "签名")),
    ("幂等", "分布式消息队列的消费者必须严格保证处理逻辑幂等。", ("幂等", "队列", "分布式")),
    ("熔断", "上游依赖响应时间飙升时，网关要第一时间触发熔断保护。", ("熔断", "网关", "限流")),
    ("灰度", "新功能先放百分之五的流量做灰度发布，观察错误率。", ("灰度", "流量", "发布")),
    ("吞吐", "改用批量投机验证之后，单卡吞吐量提升了三倍以上。", ("吞吐", "投机验证", "GPU")),
    ("这版", "对比上一版，这版在内存占用和唤醒速度上都有明显改善。", ("这版", "内存", "优化")),
    ("第一性原理", "遇到复杂系统瓶颈时，要回到第一性原理拆解核心约束。", ("第一性原理", "架构", "瓶颈")),
    ("容灾", "跨可用区容灾演练每个季度都要定期跑一遍。", ("容灾", "可用区", "高可用")),
    ("反序列化", "高频 RPC 链路里最大的 CPU 开销竟然卡在反序列化上。", ("反序列化", "RPC", "CPU")),
    ("召回率", "把噪音词清理掉以后，热词检索的精准率和召回率双双上升。", ("召回率", "精准率", "RAG")),
    ("冷启动", "无服务器函数最头疼的问题就是偶发的冷启动抖动。", ("冷启动", "Lambda", "抖动")),
    ("脱敏", "导出日志之前必须先做全量敏感信息脱敏处理。", ("脱敏", "日志", "隐私")),
    ("回滚", "如果线上监控报警，发布流水线要在三十秒内自动回滚。", ("回滚", "监控", "流水线")),
    ("压测", "大促前至少提前两周完成全链路高并发压测。", ("压测", "高并发", "全链路")),
    ("分片", "单表数据突破两亿行以后，必须考虑按租户做水平分片。", ("分片", "数据库", "租户")),
    ("降级", "当推荐服务不可用时，首页要优雅降级到静态热门榜单。", ("降级", "推荐", "高可用")),
    ("对齐", "多模态模型的视觉编码器和语言模型需要做细粒度特征对齐。", ("对齐", "多模态", "编码器")),
    ("蒸馏", "用大模型做知识蒸馏，可以把小模型的精度拉高一大截。", ("蒸馏", "小模型", "量化")),
    ("闭环", "把用户每次手动修改沉淀下来，才能形成持续进化的闭环。", ("闭环", "反馈", "迭代")),
    ("范式", "与其不断加启发式规则，不如换一种更简洁的建模范式。", ("范式", "建模", "规则")),
)

STUTTER_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("测测试集", "测试集"), ("按按钮", "按钮"), ("系系统", "系统"), ("配配置", "配置"),
    ("数数据库", "数据库"), ("模模型", "模型"), ("接接口", "接口"), ("服服务", "服务"),
    ("文文档", "文档"), ("版版本", "版本"), ("问问题", "问题"), ("方方案", "方案"),
    ("流流程", "流程"), ("策策略", "策略"), ("指指标", "指标"), ("日日志", "日志"),
    ("权权限", "权限"), ("缓缓存", "缓存"), ("算算法", "算法"), ("性性能", "性能"),
    ("另外另外", "另外"), ("然后然后", "然后"), ("这个这个", "这个"), ("就是就是", "就是"),
    ("输不输不出来", "输不出来"), ("长、比较长的", "比较长的"), ("同数据的同步", "数据的同步"),
)

ZH_FILLERS: Tuple[str, ...] = ("呃，", "嗯，", "啊，", "那个，", "诶，", "哎，", "")
EN_FILLERS: Tuple[str, ...] = ("Um, ", "Uh, ", "Like, ", "Well, ", "")


def build_adversarial_scripts(total: int, seed: int = 20261205) -> List[Dict[str, Any]]:
    """Generates `total` diverse, 100% universal adversarial scripts across 5 balanced slices."""
    rng = random.Random(seed)
    items: List[Dict[str, Any]] = []

    def pick_distractors(avoid: str, k: int) -> List[str]:
        low = avoid.lower()
        pool = [d for d in UNIVERSAL_DISTRACTORS if d.lower() not in low]
        rng.shuffle(pool)
        return pool[:k]

    n_bilingual = int(total * 0.30)
    n_repair_pair = int(total * 0.24)
    n_stutter = int(total * 0.16)
    n_homophone = int(total * 0.16)
    n_short_mix = total - n_bilingual - n_repair_pair - n_stutter - n_homophone

    # 1. Bilingual + Acronym + ITN
    bi_templates = [
        "{f}你可以把几种方案的 trade-off 都写到 {acr} 文档里，最后我们优先用基于 {ent} 的方案。",
        "{f}我们现在 {spec_spoken} 的机器够不够跑 {ent}？要不要升级到 {spec2_spoken}？",
        "{f}查一下为什么 {acr} 的首页加载这么慢，顺便看看 {ent} 的监控日志。",
        "{f}网上有没有开源的 {acr} 数据库？最好能直接接入到 {ent} 里面。",
        "{f}先把 {acr} 调研清楚，写个清晰的 {acr2}，然后提交一个 PR review。",
        "{f}把这些 {spec_spoken} 优先级的任务都合并处理完，再用 {ent} 验证一遍。",
        "{f}我觉得可以把 {ent} 接进来，配合 {acr} 的缓存策略，吞吐量能提升不少。",
        "{f}在 {ent} 里面能不能把环境切换成 Staging 或者 Production，顺便测一下 {acr} 接口？",
    ]
    for i in range(n_bilingual):
        acr, acr2 = rng.sample(TECH_ACRONYMS, 2)
        ent = rng.choice(BILINGUAL_TECH_ENTITIES)
        s1_sp, s1_cl = rng.choice(ITN_SPECS)
        s2_sp, s2_cl = rng.choice(ITN_SPECS)
        f = rng.choice(ZH_FILLERS)
        tpl = rng.choice(bi_templates)
        spoken = tpl.format(f=f, acr=acr, acr2=acr2, ent=ent, spec_spoken=s1_sp, spec2_spoken=s2_sp)
        clean = tpl.format(f="", acr=acr, acr2=acr2, ent=ent, spec_spoken=s1_cl, spec2_spoken=s2_cl)
        use_true = rng.random() < 0.65
        ctx = ([acr, ent] if use_true else []) + pick_distractors(clean, rng.randint(3, 5))
        rng.shuffle(ctx)
        items.append({
            "id": f"adv_bi_{i:05d}",
            "category": "bilingual_acronym_itn",
            "lang": "Chinese",
            "spoken_script": spoken,
            "clean_target": clean,
            "ctx_terms": ctx[:8],
            "has_true_ctx": use_true,
        })

    # 2. Paired TRUE self-repairs (50%) vs COUNTERFACTUAL choice/reason clauses (50%)
    times_zh = [("三点", "四点"), ("四点", "五点"), ("九点", "十点"), ("两点", "三点半"), ("周二", "周四"), ("十秒", "三十秒"), ("二十条", "五十条")]
    times_en = [("three p.m.", "four p.m.", "4 p.m."), ("four p.m.", "five p.m.", "5 p.m."), ("nine a.m.", "ten a.m.", "10 a.m."), ("Tuesday", "Thursday", "Thursday"), ("ten minutes", "twenty minutes", "20 minutes")]
    for i in range(n_repair_pair):
        if i % 2 == 0:
            # TRUE self-repair
            if i % 4 == 0:
                t1, t2 = rng.choice(times_zh)
                cue = rng.choice(("呃，不对，", "哦不，改成", "不对，应该是"))
                ent = rng.choice(BILINGUAL_TECH_ENTITIES)
                spoken = f"{rng.choice(ZH_FILLERS)}我们明天下午{t1}开个会讨论 {ent} 的方案，{cue}{t2}。"
                clean = f"我们明天下午{t2}开个会讨论 {ent} 的方案。"
                lang = "Chinese"
            else:
                t1, t2, t2_cl = rng.choice(times_en)
                cue = rng.choice(("um, no, ", "oh no, actually ", "wait, make that "))
                spoken = f"{rng.choice(EN_FILLERS)}Let's schedule the review meeting for {t1} tomorrow, {cue}{t2}."
                clean = f"Let's schedule the review meeting for {t2_cl} tomorrow."
                lang = "English"
            ctx = pick_distractors(clean, rng.randint(3, 5))
            items.append({
                "id": f"adv_rep_{i:05d}",
                "category": "true_self_repair",
                "lang": lang,
                "spoken_script": spoken,
                "clean_target": clean,
                "ctx_terms": ctx,
                "has_true_ctx": False,
            })
        else:
            # COUNTERFACTUAL non-repair (choice questions / reason clauses — MUST KEEP 100%!)
            ent1, ent2 = rng.sample(BILINGUAL_TECH_ENTITIES, 2)
            acr = rng.choice(TECH_ACRONYMS)
            cf_cases = [
                (
                    f"{rng.choice(ZH_FILLERS)}{ent1} 这边你能把之前上传的都转到新账号下面吗？还是说只能重新上传？",
                    f"{ent1} 这边你能把之前上传的都转到新账号下面吗？还是说只能重新上传？",
                ),
                (
                    f"{rng.choice(ZH_FILLERS)}现在我们需要四台机器做一个大集群，呃，{acr} 显然不太适合，我们想换到 {ent2} 里面去。",
                    f"现在我们需要四台机器做一个大集群，{acr} 显然不太适合，我们想换到 {ent2} 里面去。",
                ),
                (
                    f"{rng.choice(ZH_FILLERS)}不光是登录页的体验，整体的 {ent1} 界面布局和响应速度也需要重新梳理一下。",
                    f"不光是登录页的体验，整体的 {ent1} 界面布局和响应速度也需要重新梳理一下。",
                ),
                (
                    f"{rng.choice(ZH_FILLERS)}你是想先在测试环境验证 {ent1} 呢，还是直接连同 {ent2} 一起发布？",
                    f"你是想先在测试环境验证 {ent1} 呢，还是直接连同 {ent2} 一起发布？",
                ),
            ]
            spoken, clean = rng.choice(cf_cases)
            ctx = [ent1, acr] + pick_distractors(clean, 3)
            rng.shuffle(ctx)
            items.append({
                "id": f"adv_cf_{i:05d}",
                "category": "counterfactual_keep_all",
                "lang": "Chinese",
                "spoken_script": spoken,
                "clean_target": clean,
                "ctx_terms": ctx[:7],
                "has_true_ctx": True,
            })

    # 3. Natural stutters & false starts
    stutter_tpls = [
        "{f}你可以思考一下如何生成足够大的{st}，然后进一步去训练和优化整个{ent}。",
        "{f}刚才点那个{st}的时候没有反应，能不能排查一下最近的报错日志？",
        "{f}我感觉{st}的句子松开之后反应有点慢，你顺便帮我看一看延迟瓶颈。",
        "{f}这个{st}在两台设备之间同步的时候，数据应该是大家的一个全集吧？",
        "{f}先把当前的{st}梳理清楚，确保没有遗漏任何边界场景再上线。",
    ]
    for i in range(n_stutter):
        st_bad, st_clean = rng.choice(STUTTER_PAIRS)
        ent = rng.choice(BILINGUAL_TECH_ENTITIES)
        f = rng.choice(ZH_FILLERS)
        tpl = rng.choice(stutter_tpls)
        spoken = tpl.format(f=f, st=st_bad, ent=ent)
        clean = tpl.format(f="", st=st_clean, ent=ent)
        ctx = [ent] + pick_distractors(clean, 4)
        rng.shuffle(ctx)
        items.append({
            "id": f"adv_stu_{i:05d}",
            "category": "stutter_disfluency",
            "lang": "Chinese",
            "spoken_script": spoken,
            "clean_target": clean,
            "ctx_terms": ctx[:6],
            "has_true_ctx": True,
        })

    # 4. Universal Chinese contextual homophones
    for i in range(n_homophone):
        word, sent, hints = rng.choice(ZH_HOMOPHONE_SCENARIOS)
        f = rng.choice(ZH_FILLERS)
        prefix = rng.choice(("", "另外，", "顺便问一下，", "我刚才看了一下，"))
        spoken = f"{f}{prefix}{sent}"
        clean = f"{prefix}{sent}"
        use_true = rng.random() < 0.60
        ctx = (list(hints[:2]) if use_true else []) + pick_distractors(clean, 4)
        rng.shuffle(ctx)
        items.append({
            "id": f"adv_hom_{i:05d}",
            "category": "zh_homophone_context",
            "lang": "Chinese",
            "spoken_script": spoken,
            "clean_target": clean,
            "ctx_terms": ctx[:7],
            "has_true_ctx": use_true,
        })

    # 5. Short bilingual phrases & clean English
    for i in range(n_short_mix):
        ent = rng.choice(BILINGUAL_TECH_ENTITIES)
        acr = rng.choice(TECH_ACRONYMS)
        if i % 3 == 0:
            spoken = f"{rng.choice(ZH_FILLERS)}我觉得值得把 {ent} 接进来。"
            clean = f"我觉得值得把 {ent} 接进来。"
            lang = "Chinese"
        elif i % 3 == 1:
            spoken = f"{rng.choice(ZH_FILLERS)}先把 {acr} 和 {ent} 跑通再说。"
            clean = f"先把 {acr} 和 {ent} 跑通再说。"
            lang = "Chinese"
        else:
            spoken = f"{rng.choice(EN_FILLERS)}Please check the {acr} latency on {ent} before merging the PR."
            clean = f"Please check the {acr} latency on {ent} before merging the PR."
            lang = "English"
        use_true = rng.random() < 0.60
        ctx = ([ent, acr] if use_true else []) + pick_distractors(clean, 4)
        rng.shuffle(ctx)
        items.append({
            "id": f"adv_mix_{i:05d}",
            "category": "short_bilingual_guard",
            "lang": lang,
            "spoken_script": spoken,
            "clean_target": clean,
            "ctx_terms": ctx[:7],
            "has_true_ctx": use_true,
        })

    rng.shuffle(items)
    return items[:total]


def augment_mic_audio(wav: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Light laptop-microphone augmentation (speed jitter + 1/f pink room noise)."""
    if wav.size < 1600:
        return wav
    speed = float(rng.uniform(0.92, 1.12))
    new_len = max(1600, int(round(wav.size / speed)))
    x_old = np.linspace(0.0, 1.0, num=wav.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=new_len, dtype=np.float64)
    out = np.interp(x_new, x_old, wav.astype(np.float64)).astype(np.float32)

    if rng.random() < 0.70:
        snr_db = float(rng.uniform(16.0, 30.0))
        sig_rms = float(np.sqrt(np.mean(out * out) + 1e-10))
        white = rng.standard_normal(out.size).astype(np.float32)
        # 1-pole low-pass approximates realistic laptop room fan/AC hum
        noise = np.cumsum(white * 0.08).astype(np.float32)
        noise -= np.mean(noise)
        n_rms = float(np.sqrt(np.mean(noise * noise) + 1e-10))
        target_n_rms = sig_rms / (10.0 ** (snr_db / 20.0))
        out = np.clip(out + noise * (target_n_rms / n_rms), -0.98, 0.98)
    return out.astype(np.float32)


async def synth_one_edge_tts(text: str, voice: str, rate: str, sem: asyncio.Semaphore) -> Optional[np.ndarray]:
    import av
    import edge_tts

    async with sem:
        for attempt in range(3):
            try:
                comm = edge_tts.Communicate(text, voice=voice, rate=rate)
                buf = bytearray()
                async for chunk in comm.stream():
                    if chunk["type"] == "audio":
                        buf.extend(chunk["data"])
                if len(buf) < 256:
                    return None
                container = av.open(io.BytesIO(bytes(buf)))
                resampler = av.audio.resampler.AudioResampler(format="flt", layout="mono", rate=16000)
                parts = []
                for frame in container.decode(audio=0):
                    for rf in resampler.resample(frame):
                        parts.append(rf.to_ndarray().reshape(-1))
                if not parts:
                    return None
                return np.concatenate(parts).astype(np.float32)
            except Exception:
                await asyncio.sleep(0.4 * (attempt + 1))
    return None


async def synth_batch_async(batch: List[Dict[str, Any]], rng: random.Random, concurrency: int = 16) -> List[Optional[np.ndarray]]:
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    for it in batch:
        voice = rng.choice(EN_VOICES if it["lang"] == "English" else ZH_VOICES)
        rate = rng.choice(("-8%", "+0%", "+0%", "+8%", "+15%"))
        tasks.append(synth_one_edge_tts(it["spoken_script"], voice, rate, sem))
    return list(await asyncio.gather(*tasks))


def write_progress(done: int, total: int, elapsed_s: float) -> None:
    p = os.environ.get("COLT_PROGRESS")
    if not p:
        return
    try:
        pathlib.Path(p).write_text(
            json.dumps({
                "phase": "synth_adv_pass1",
                "done": done,
                "total": total,
                "pct": round(100.0 * done / max(1, total), 1),
                "rate_per_sec": round(done / max(0.1, elapsed_s), 2),
            }),
            encoding="utf-8",
        )
    except Exception:
        pass


def run_smoke_test() -> None:
    t0 = time.perf_counter()
    scripts = build_adversarial_scripts(100, seed=7)
    assert len(scripts) == 100
    cats = {s["category"] for s in scripts}
    assert len(cats) == 6, f"Expected all 6 categories, got {cats}"
    for s in scripts:
        assert s["spoken_script"].strip() and s["clean_target"].strip()
        assert len(s["ctx_terms"]) >= 3
    rng_np = np.random.default_rng(0)
    sig = (0.25 * np.sin(np.linspace(0, 120, 16000))).astype(np.float32)
    aug = augment_mic_audio(sig, rng_np)
    assert aug.size >= 1600 and np.isfinite(aug).all()
    print(f"[SMOKE PASS] colab_synth_adversarial_pass1_v12 passed in {time.perf_counter() - t0:.2f}s (cats={sorted(cats)})")


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize 15k adversarial audio + collect real Pass-1 drafts")
    ap.add_argument("--out", type=pathlib.Path, default=pathlib.Path("/content/pass1_adversarial_15k_v12.jsonl"))
    ap.add_argument("--wav-dir", type=pathlib.Path, default=pathlib.Path("/content/adv_wavs_15k"))
    ap.add_argument(
        "--manifest-dir",
        type=pathlib.Path,
        default=None,
        help="Optional pre-rendered local audio dir containing manifest.jsonl + *.flac/*.wav (skips TTS, 100%% GPU-bound)",
    )
    ap.add_argument("--total", type=int, default=15000)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    assert torch.cuda.is_available(), "CUDA GPU required"
    import importlib.util

    pkgs = [("qwen_asr", "qwen-asr"), ("soundfile", "soundfile")]
    if args.manifest_dir is None:
        pkgs.extend([("edge_tts", "edge-tts"), ("av", "av")])
    missing = [pkg for mod, pkg in pkgs if importlib.util.find_spec(mod) is None]
    if missing:
        print(f"[Bootstrap] Installing {missing}", flush=True)
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *missing])

    import soundfile as sf
    from huggingface_hub import snapshot_download
    from qwen_asr.core.transformers_backend import (  # type: ignore[import-not-found]
        Qwen3ASRForConditionalGeneration,
        Qwen3ASRProcessor,
    )

    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")
    rng = random.Random(20261205)
    rng_np = np.random.default_rng(20261205)
    t_start = time.perf_counter()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.wav_dir.mkdir(parents=True, exist_ok=True)

    seen_ids: set[str] = set()
    if args.out.is_file():
        with args.out.open("r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    try:
                        seen_ids.add(json.loads(ln)["id"])
                    except Exception:
                        pass

    if args.manifest_dir is not None:
        manifest_path = args.manifest_dir / "manifest.jsonl"
        assert manifest_path.is_file(), f"Missing {manifest_path}"
        scripts = []
        with manifest_path.open("r", encoding="utf-8") as mf:
            for ln in mf:
                if ln.strip():
                    scripts.append(json.loads(ln))
        if args.total > 0:
            scripts = scripts[: args.total]
    else:
        scripts = build_adversarial_scripts(args.total, seed=20261205)
    pending = [s for s in scripts if s["id"] not in seen_ids]
    target_total = len(scripts)
    print(
        f"[Init] mode={'pre-rendered' if args.manifest_dir else 'edge-tts'} "
        f"total={target_total} resumed={len(seen_ids)} pending={len(pending)}",
        flush=True,
    )

    snap = pathlib.Path(snapshot_download("Qwen/Qwen3-ASR-1.7B"))
    proc = Qwen3ASRProcessor.from_pretrained(str(snap), fix_mistral_regex=True)
    tok = proc.tokenizer
    model = Qwen3ASRForConditionalGeneration.from_pretrained(str(snap), dtype=torch.bfloat16).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    qcounts = apply_a8e4d4_quant_parity(model, audio_bits=8, embed_bits=4, decoder_bits=4, group_size=64)
    print(f"[Model] Loaded Qwen3-ASR-1.7B a8e4d4-g64: {qcounts}", flush=True)

    written = len(seen_ids)
    consecutive_empty_batches = 0

    with args.out.open("a", encoding="utf-8") as out_f:
        for start in range(0, len(pending), args.batch_size):
            batch_items = pending[start : start + args.batch_size]
            valid_pairs: List[Tuple[Dict[str, Any], np.ndarray, bool, str]] = []
            if args.manifest_dir is not None:
                for it in batch_items:
                    rel = it.get("audio_file") or f"{it['id']}.flac"
                    ap_file = args.manifest_dir / rel
                    if not ap_file.is_file():
                        continue
                    try:
                        w, sr = sf.read(str(ap_file), dtype="float32")
                        if w.ndim > 1:
                            w = w.mean(axis=1)
                        if sr != 16000 or w.size < 1600:
                            continue
                    except Exception:
                        continue
                    inject_ctx_p1 = rng.random() < 0.50
                    valid_pairs.append((it, w.astype(np.float32), inject_ctx_p1, rel))
            else:
                wavs = asyncio.run(synth_batch_async(batch_items, rng, concurrency=args.concurrency))
                for it, w in zip(batch_items, wavs):
                    if w is None or w.size < 1600:
                        continue
                    aug_w = augment_mic_audio(w, rng_np)
                    wav_rel = f"{it['id']}.wav"
                    sf.write(str(args.wav_dir / wav_rel), aug_w, 16000, subtype="PCM_16")
                    inject_ctx_p1 = rng.random() < 0.50
                    valid_pairs.append((it, aug_w, inject_ctx_p1, wav_rel))

            if not valid_pairs:
                consecutive_empty_batches += 1
                if consecutive_empty_batches >= 5:
                    raise RuntimeError("TTS backend returned 5 consecutive empty batches; aborting cleanly to avoid idle GPU.")
                continue
            consecutive_empty_batches = 0

            texts = [
                f"<|im_start|>system\n{('terms: ' + ', '.join(it['ctx_terms'])) if inj else ''}<|im_end|>\n"
                f"<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
                for it, _, inj, _ in valid_pairs
            ]
            audios = [w for _, w, _, _ in valid_pairs]
            inputs = proc(text=texts, audio=audios, sampling_rate=16000, return_tensors="pt", padding=True)
            inputs = {k: v.to(device) if isinstance(v, torch.Tensor) else v for k, v in inputs.items()}
            if "input_features" in inputs and inputs["input_features"].dtype != torch.bfloat16:
                inputs["input_features"] = inputs["input_features"].to(torch.bfloat16)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = model.generate(
                    **inputs,
                    max_new_tokens=160,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id or tok.eos_token_id,
                )
            gen_ids = unwrap_generate_sequences(gen_out)
            prompt_len = inputs["input_ids"].shape[1]

            for idx, (it, aug_w, inj, wav_rel) in enumerate(valid_pairs):
                seq_i = gen_ids[idx]
                out_toks = seq_i[prompt_len:] if seq_i.shape[0] > prompt_len else seq_i
                decoded = tok.decode(out_toks, skip_special_tokens=False)
                for stop in ("<|im_end|>", "<|endoftext|>"):
                    if stop in decoded:
                        decoded = decoded.split(stop, 1)[0]
                draft = strip_asr_wrapper(decoded)
                if not draft:
                    continue
                rec = {
                    "id": it["id"],
                    "source": it["category"],
                    "lang": it["lang"],
                    "reference": it["clean_target"],
                    "spoken_script": it["spoken_script"],
                    "pass1_draft": draft,
                    "ctx_terms": it["ctx_terms"],
                    "has_true_ctx": it["has_true_ctx"],
                    "inject_ctx_p1": inj,
                    "wav_file": wav_rel,
                    "audio_ms": int(round(aug_w.size * 1000.0 / 16000.0)),
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                written += 1
            out_f.flush()
            del inputs, gen_out, gen_ids

            if written % 240 < args.batch_size:
                el = time.perf_counter() - t_start
                print(
                    f"  [adv_synth] written={written}/{args.total} | rate={written/max(0.1, el):.1f} utt/s | elapsed={el/60:.1f}m",
                    flush=True,
                )
                write_progress(written, args.total, el)

    assert written >= 1000, f"Gate 0 FAIL: wrote only {written} adversarial clips"
    write_progress(written, args.total, time.perf_counter() - t_start)
    print(f"\n[COMPLETE] Wrote {written} adversarial Pass-1 rows -> {args.out} (WAVs in {args.wav_dir})", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
