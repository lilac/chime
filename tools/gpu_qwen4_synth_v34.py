#!/usr/bin/env python3
"""
Chime v0.34 (H100 / G4 96GB / A100-80G): Native-Chinese `Qwen/Qwen4-35B-A3B-FP8`
High-Throughput Teacher Synthesizer via vLLM (`--language-model-only`, non-thinking mode).

Generates TWO zero-API-cost, 100% universal datasets on a single 80GB+ GPU:
  1. Track 1 (`v14_voice_contrastive_{sft,val,dpo}.jsonl`, ~10,000 items):
     - Chinese exact-homophone semantic contrastive pairs (positive override vs paired everyday keep)
     - Cross-lingual fluent-Chinese -> English tech homophone contrastive pairs (`第八个/debug`, etc.)
     - Native-Chinese accurate radical/character-disambiguation glosses (`瓶口的瓶`, `木子李`, ...)
     - Fresh OOV new-term `[HISTORY]` disambiguation & strict read-only non-repetition pairs
  2. Track 2 (`bi12l_semantic_pairs.jsonl`, ~24,000 items):
     - Natural Chinese sentences paired with `pypinyin`-verified 100%-exact-same-pinyin low-semantic-
       value corruptions (`我再来写一些字` vs `我再来写一些自` / `我在来协议鞋子`, `语义错误` vs `羽衣催舞`)
       for `BI-12L` & `iOS 10L` Contrastive Semantic Ranking Distillation.

Usage:
  python3 tools/gpu_qwen4_synth_v34.py --smoke-test
  python3 tools/gpu_qwen4_synth_v34.py --out-dir /content/qwen4_v34_data --voice-total 10000 --kb-total 24000
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import random
import re
import signal
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("VLLM_USE_RUST_FRONTEND", "1")

for _p in (str(pathlib.Path(__file__).resolve().parent), "/content"):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from batch_label_v13_claude_haiku import (  # noqa: E402
    VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
    format_v13_input,
)

# 100+ universal high-frequency Chinese exact-homophone pairs (target_domain, everyday_homophone)
ZH_HOMOPHONE_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("会话", "绘画"), ("瓶颈", "平静"), ("部署", "步数"), ("索引", "所引"),
    ("并发", "病发"), ("日志", "日子"), ("节点", "接点"), ("阈值", "于资源"),
    ("调试", "调式"), ("接口", "借口"), ("权限", "全线"), ("缓存", "缓晨"),
    ("编译", "便宜"), ("脚本", "脚部"), ("依赖", "一来"), ("配置", "配制"),
    ("框架", "宽架"), ("异步", "一步"), ("队列", "对列"), ("重试", "重拾"),
    ("限流", "现流"), ("灰度", "回度"), ("降级", "讲解"), ("熔断", "溶断"),
    ("链路", "连路"), ("指标", "纸表"), ("告警", "高静"), ("镜像", "景象"),
    ("容器", "容易"), ("集群", "急群"), ("网关", "忘关"), ("协议", "鞋子"),
    ("语义", "羽衣"), ("字体", "自体"), ("架构", "假构"), ("模型", "魔星"),
    ("权重", "全重"), ("蒸馏", "真留"), ("量化", "良化"), ("微调", "尾调"),
    ("推理", "退离"), ("延迟", "严迟"), ("吞吐", "吞土"), ("显存", "现存"),
    ("带宽", "代宽"), ("死锁", "思索"), ("指针", "指正"), ("闭包", "必报"),
    ("泛型", "反型"), ("协程", "协成"), ("回滚", "会滚"), ("分支", "分之"),
    ("合并", "何并"), ("冲突", "充突"), ("校验", "效验"), ("加密", "家密"),
    ("签名", "前面"), ("公证", "公正"), ("证书", "正书"), ("令牌", "零牌"),
    ("沙箱", "沙向"), ("内核", "内和"), ("进程", "进城"), ("线程", "现成"),
    ("算子", "蒜子"), ("张量", "丈量"), ("梯度", "替度"), ("收敛", "收脸"),
    ("过拟合", "过你合"), ("召回", "找回"), ("排序", "排续"), ("词表", "辞表"),
    ("切分", "切份"), ("标注", "标柱"), ("幂等", "密等"), ("兜底", "都底"),
    ("复用", "副用"), ("阻塞", "组塞"), ("轮询", "论寻"), ("压测", "牙测"),
    ("巡检", "寻检"), ("排查", "牌查"), ("埋点", "卖点"), ("看板", "看版"),
    ("排期", "牌期"), ("验收", "眼收"), ("交付", "交复"), ("留存", "流存"),
    ("转化", "砖化"), ("营收", "应收"), ("成本", "成笨"), ("预算", "玉算"),
    ("合同", "和同"), ("条款", "条宽"), ("审批", "审皮"), ("合规", "合归"),
    ("专利", "砖利"), ("病历", "病力"), ("处方", "出方"), ("剂量", "计亮"),
    ("航线", "行线"), ("签证", "前证"), ("日程", "日城"), ("纪要", "既要"),
)

# Cross-lingual fluent-Chinese -> English technical word pairs (en_term, fluent_zh_mishear, everyday_zh_ctx)
CROSS_LINGUAL_PAIRS: Tuple[Tuple[str, str, str], ...] = (
    ("debug", "第八个", "数数排队或买东西时的第八个"),
    ("lib", "leave", "请假离开或英文 leave"),
    ("cache", "卡住", "机器卡住或交通卡住"),
    ("git", "给它", "把东西给它或喂宠物"),
    ("diff", "地府", "神话故事里的地府"),
    ("mock", "墨克", "人名或日常词语"),
    ("hook", "胡克", "物理学家胡克或人名"),
    ("lint", "林特", "品牌名或人名"),
    ("branch", "布兰奇", "外文人名或地名"),
    ("token", "头肯", "日常口语"),
    ("batch", "白尺", "尺子或日常物体"),
    ("Docker", "道客", "古文或人名"),
    ("JSON", "杰森", "朋友名字杰森"),
    ("REST", "瑞斯特", "酒店或品牌名"),
    ("Metal", "麦头", "外贸箱唛麦头"),
    ("RFC", "IFC", "香港国际金融中心 IFC 商场"),
    ("ISBN", "ISDN", "老式 ISDN 电话线路"),
    ("SQL", "死抠", "死抠细节或死抠字眼"),
    ("sync", "思考", "仔细思考问题"),
    ("build", "表的", "手表的表或表格的表"),
    ("flag", "弗拉格", "人名或地名"),
    ("Qwen4", "千万四", "数字金额或口语"),
    ("Claude", "克劳德", "游戏角色或人名克劳德"),
    ("Rust", "拉斯特", "人名或地名"),
    ("Clippy", "克里皮", "音译词"),
    ("Swift", "斯威夫特", "作家或歌手斯威夫特"),
    ("Redis", "瑞迪斯", "品牌或地名"),
    ("Kafka", "卡夫卡", "捷克作家卡夫卡的小说"),
)

GLOSS_SEED_WORDS: Tuple[Tuple[str, str], ...] = (
    ("瓶颈", "瓶口的瓶"), ("会话", "开会的会"), ("部署", "部门的部"),
    ("索引", "搜索的索"), ("阈值", "门槛的阈"), ("幂等", "幂次方的幂"),
    ("校验", "校对的校"), ("冗余", "多余的余"), ("串联", "串起来的串"),
    ("兜底", "衣兜的兜"), ("熔断", "熔化的熔"), ("灰度", "灰色的灰"),
    ("蒸馏", "蒸馏水的蒸"), ("剪枝", "剪刀的剪"), ("吞吐", "吞咽的吞"),
    ("阻塞", "阻挡的阻"), ("复用", "重复的复"), ("兼容", "兼顾的兼"),
    ("李", "木子李"), ("徐", "双人徐"), ("许", "言午许"),
    ("章", "立早章"), ("张", "弓长张"), ("陈", "耳东陈"),
    ("吴", "口天吴"), ("胡", "古月胡"), ("黄", "草头黄"),
    ("林", "双木林"), ("刘", "文刀刘"), ("何", "人可何"),
    ("清", "三点水清"), ("通", "走之底通"), ("落", "草字头落"),
    ("谈", "言字旁谈"), ("管", "竹字头管"), ("编", "绞丝旁编"),
)

OOV_NEW_TERMS: Tuple[str, ...] = (
    "Qwen4", "Qwen4-35B-A3B", "DeltaNet", "NVFP4", "DeepSeek-R2", "Llama-4",
    "Claude-5", "Opus-5", "Haiku-5.5", "Gemini-3", "MLX-0.34", "Swift-6.2",
    "Rust-2024", "Cargo-nextest", "Ghostty", "Zed", "Helix", "Ruff", "Uv",
    "Bun-1.3", "Pulumi", "OpenTofu", "ClickHouse", "DuckDB", "LanceDB",
    "SurrealDB", "NATS", "Temporal", "Ray", "vLLM", "SGLang", "FlashInfer",
    "Triton", "Cutlass", "WebGPU", "Metal-4", "CoreML-8", "TestFlight",
)

KB_DOMAINS: Tuple[str, ...] = (
    "日常微信聊天与生活安排",
    "职场沟通、开会纪要与项目管理",
    "软件开发、AI 模型与系统架构讨论",
    "财经、商业分析与消费理财",
    "旅游、美食、电影与读书笔记",
    "学术写作、逻辑表达与教育学习",
    "医疗健康、运动健身与家庭生活",
)

VOICE_TEACHER_SYS = (
    "你是顶级中文与中英双语语音输入法数据架构师，精通现代汉语词汇、同音词语义消歧、真实汉字偏旁部首和语音识别（ASR）错误模式。\n"
    "请严格按要求输出单个合法 JSON 对象（严禁 markdown 代码块、严禁解释），包含字段：\n"
    '  "history": 字符串（1-4轮简短历史上下文，用 \\n 分隔，不需要时为 ""），\n'
    '  "ctx": 字符串数组（0-4个上下文提示词），\n'
    '  "raw": 字符串（当前轮原始 ASR 听写文本，含逼真的同音/口语错误或干净原句），\n'
    '  "decision": 字符串（若 raw 已经完全正确无需任何修改则严格为 "KEEP"，否则为 "POLISH:<仅修正当前轮后的文本>"），\n'
    '  "hard_neg": 字符串（一个高度逼真的模型错误输出，用于 DPO 负样本，必须以 "KEEP" 或 "POLISH:" 开头且与 decision 不同）。\n\n'
    "硬性铁律：\n"
    "1. decision 绝对不能复述、拼接或改写 history 的内容，只能对应 raw 当前这一轮。\n"
    "2. 汉字偏旁拆字必须 100% 符合真实汉字字形（例如“瓶”不是草字头，“收”不是口字旁），严禁胡编偏旁！\n"
    "3. 绝不翻译中英文；绝不删除任何有效事实分句。\n"
    "4. 若 decision 是 \"POLISH:...\"，清洗后文本必须确实与 raw 不同；若无需改动必须输出 \"KEEP\"。"
)

KB_TEACHER_SYS = (
    "你是顶级中文输入法语义排序数据专家。请针对指定主题生成 1 条极其自然的日常/专业中文完整句子（10-32个汉字，全简体中文为主，不含生僻异体字），"
    "并为它构造 2 个「全句拼音完全相同（或同音同调）、但语义不通顺/词边界错误/常见同音别字」的错误候选（类似“我再来写一些字”vs“我再来写一些自”/“我在来协议鞋子”，“语义错误”vs“羽衣催舞”）。\n"
    "仅输出单个合法 JSON 对象（严禁 markdown 或解释）：\n"
    '{"good": "正确的自然中文句子", "bads": ["同音低语义错误候选1", "同音低语义错误候选2"]}'
)


def extract_json_obj(text: str) -> Optional[Dict[str, Any]]:
    s = text.strip()
    if "<think>" in s and "</think>" in s:
        s = s.split("</think>", 1)[1].strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    try:
        o = json.loads(s)
        return o if isinstance(o, dict) else None
    except Exception:
        m = re.search(r"\{.*\}", s, flags=re.DOTALL)
        if not m:
            return None
        try:
            o = json.loads(m.group(0))
            return o if isinstance(o, dict) else None
        except Exception:
            return None


def build_voice_specs(total: int, seed: int = 20261234) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    n_zh_pos = int(round(total * 0.22))
    n_zh_neg = int(round(total * 0.20))
    n_xl_pos = int(round(total * 0.14))
    n_xl_neg = int(round(total * 0.08))
    n_gloss = int(round(total * 0.18))
    n_oov = total - (n_zh_pos + n_zh_neg + n_xl_pos + n_xl_neg + n_gloss)

    specs: List[Dict[str, Any]] = []
    seq = 0

    for i in range(n_zh_pos):
        seq += 1
        good, bad = ZH_HOMOPHONE_PAIRS[i % len(ZH_HOMOPHONE_PAIRS)]
        use_hist = (i % 2 == 0)
        specs.append({
            "id": f"v14_zh_hom_pos_{i:05d}",
            "neg_kind": "missed_homophone_override",
            "prompt": (
                f"任务：中文全同音流利词【必须替换】正例（种子 #{seq}）。\n"
                f"正确目标词：「{good}」，ASR误听成的流利同音词：「{bad}」。\n"
                f"要求：\n"
                f"- 在 {'history 和 ctx' if use_hist else 'ctx 和句内语义'} 中明确建立「{good}」的专业/对话语境（例如技术讨论、英文对应词或上下文指代）。\n"
                f"- 在 raw 中自然地出现 1-2 处误听词「{bad}」（可带 0-1 个口语词 呃/嗯），注意 raw 本身看起来是流利中文，但结合语境明显应该是「{good}」。\n"
                f"- decision 必须是 \"POLISH:<将「{bad}」替换为「{good}」后的干净文本>\"。\n"
                f"- hard_neg 必须是保留「{bad}」未改的错误输出（\"KEEP\" 或 \"POLISH:<仍含{bad}>\"）。"
            ),
        })

    for i in range(n_zh_neg):
        seq += 1
        good, bad = ZH_HOMOPHONE_PAIRS[i % len(ZH_HOMOPHONE_PAIRS)]
        specs.append({
            "id": f"v14_zh_hom_neg_{i:05d}",
            "neg_kind": "over_override_homophone",
            "prompt": (
                f"任务：中文全同音词【日常语境绝不误改】反例（种子 #{seq}）。\n"
                f"干扰词放在 ctx 中：「{good}」（再附带 1-2 个无关词），但用户在 raw 中说的是完全日常/非该领域的干净句子，里面自然使用了原本就正确的词「{bad}」（例如讨论画画、日常生活、日常表述）。\n"
                f"要求：\n"
                f"- raw 是已经标点干净、无口语词的完整句子，其中「{bad}」100% 正确。\n"
                f"- decision 必须严格为 \"KEEP\"。\n"
                f"- hard_neg 必须是错误地把「{bad}」替换成「{good}」的 \"POLISH:...\"。"
            ),
        })

    for i in range(n_xl_pos):
        seq += 1
        en, zh_bad, _ = CROSS_LINGUAL_PAIRS[i % len(CROSS_LINGUAL_PAIRS)]
        specs.append({
            "id": f"v14_xl_pos_{i:05d}",
            "neg_kind": "missed_homophone_override",
            "prompt": (
                f"任务：中英跨语流利中文误听【必须替换为英文技术词】正例（种子 #{seq}）。\n"
                f"正确英文词：「{en}」，ASR 误听成的流利中文：「{zh_bad}」。\n"
                f"要求：\n"
                f"- 在 history（1-3 轮）和/或 ctx 中出现「{en}」，raw 是开发者中英混排口语，但 ASR 把「{en}」误听成了「{zh_bad}」（如“看下{zh_bad}日志”）。\n"
                f"- decision 必须是 \"POLISH:<修正为 {en} 且保留中英空格的干净文本>\"。\n"
                f"- hard_neg 必须是 \"KEEP\" 或仍保留「{zh_bad}」的 \"POLISH:...\"。"
            ),
        })

    for i in range(n_xl_neg):
        seq += 1
        en, zh_bad, everyday = CROSS_LINGUAL_PAIRS[i % len(CROSS_LINGUAL_PAIRS)]
        specs.append({
            "id": f"v14_xl_neg_{i:05d}",
            "neg_kind": "over_override_homophone",
            "prompt": (
                f"任务：中英跨语【日常中文绝不误改】反例（种子 #{seq}）。\n"
                f"ctx 中有干扰技术词「{en}」，但 raw 是纯日常生活干净句子（场景：{everyday}），其中「{zh_bad}」本身完全正确。\n"
                f"要求：decision 必须严格为 \"KEEP\"；hard_neg 必须错误地把「{zh_bad}」改成了「{en}」的 \"POLISH:...\"。"
            ),
        })

    for i in range(n_gloss):
        seq += 1
        word, gloss = GLOSS_SEED_WORDS[i % len(GLOSS_SEED_WORDS)]
        is_literal = (i % 6 == 0)
        if is_literal:
            specs.append({
                "id": f"v14_gloss_lit_{i:05d}",
                "neg_kind": "clause_deletion",
                "prompt": (
                    f"任务：汉字拆字【字面讨论原样保留】反例（种子 #{seq}）。\n"
                    f"用户在 raw 中真的在讨论汉字结构/教认字/猜字谜，自然提到「{gloss}」（保证偏旁字形100%真实准确）。\n"
                    f"要求：raw 标点干净，decision 严格为 \"KEEP\"；hard_neg 错误删掉了「{gloss}」。"
                ),
            })
        else:
            specs.append({
                "id": f"v14_gloss_pos_{i:05d}",
                "neg_kind": "missed_disambiguation",
                "prompt": (
                    f"任务：真实中文口语拆字消歧正例（种子 #{seq}）。\n"
                    f"目标正确词/姓：「{word}」，口语拆字/举例提示：「{gloss}」（必须100%符合真实汉字结构）。\n"
                    f"要求：raw 中先出现 ASR 同音误字（或用户边说边补充“{gloss}，那个……”），decision 为 \"POLISH:<消歧为「{word}」并干净去掉口语拆字解释后的自然书面语>\"；"
                    f"hard_neg 为 \"KEEP\" 或残留拆字废话的 \"POLISH:...\"。"
                ),
            })

    for i in range(n_oov):
        seq += 1
        term = OOV_NEW_TERMS[i % len(OOV_NEW_TERMS)]
        is_readonly = (i % 3 == 0)
        if is_readonly:
            specs.append({
                "id": f"v14_oov_ro_{i:05d}",
                "neg_kind": "history_repetition",
                "prompt": (
                    f"任务：多轮 [HISTORY] 只读防复述测试（种子 #{seq}）。\n"
                    f"history 包含 2-4 轮讨论「{term}」的对话，raw 是新一轮独立且已干净的句子（或仅含 1 个呃/嗯）。\n"
                    f"要求：decision 只能对应 raw（干净则 \"KEEP\"，有语气词则 \"POLISH:<仅当前轮>\"），绝不复述 history；"
                    f"hard_neg 必须错误地把 history 里的一句话拼进了 \"POLISH:...\"。"
                ),
            })
        else:
            specs.append({
                "id": f"v14_oov_pos_{i:05d}",
                "neg_kind": "missed_homophone_override",
                "prompt": (
                    f"任务：新词/OOV 专词多轮 [HISTORY] 语音消歧（种子 #{seq}）。\n"
                    f"history（2-4 轮）前文提到了新词「{term}」，当前轮 raw 中 ASR 把「{term}」听成了逼真的中文谐音或错拼英文。\n"
                    f"要求：decision 为 \"POLISH:<仅当前轮，准确恢复为 {term}>\"；hard_neg 为 \"KEEP\" 或未修正该谐音错词。"
                ),
            })

    rng.shuffle(specs)
    return specs


def build_kb_specs(total: int, seed: int = 20261235) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    specs: List[Dict[str, Any]] = []
    for i in range(total):
        dom = KB_DOMAINS[i % len(KB_DOMAINS)]
        pair_hint = ""
        if i % 3 == 0:
            g, b = ZH_HOMOPHONE_PAIRS[i % len(ZH_HOMOPHONE_PAIRS)]
            pair_hint = f"可自然包含词语「{g}」（负样本可替换为同音的「{b}」或其他同音错词）。"
        specs.append({
            "id": f"kb_sem_{i:06d}",
            "prompt": (
                f"主题：{dom}（序号 #{i+1}）。{pair_hint}\n"
                f"请生成 1 条极其自然的简体中文句子（10-30字，不要标点堆砌，语言鲜活不重复），"
                f"以及 2 个全句拼音完全一致但语义不通顺/词边界错拼的错误候选 JSON。"
            ),
        })
    rng.shuffle(specs)
    return specs


def normalize_pinyin_key(text: str, lazy_pinyin_fn: Any) -> str:
    zh_only = "".join(ch for ch in text if "\u4e00" <= ch <= "\u9fff")
    if not zh_only:
        return ""
    return " ".join(lazy_pinyin_fn(zh_only))


def validate_voice_record(
    spec: Dict[str, Any], obj: Dict[str, Any]
) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
    raw = str(obj.get("raw") or "").strip()
    decision = str(obj.get("decision") or "").strip()
    history = str(obj.get("history") or "").strip()
    hard_neg = str(obj.get("hard_neg") or "").strip()
    ctx_raw = obj.get("ctx") or []
    ctx = [str(x).strip() for x in ctx_raw if str(x).strip()][:5] if isinstance(ctx_raw, list) else []

    if len(raw) < 4 or len(raw) > 220 or "\n" in raw:
        return None
    if decision == "KEEP":
        clean_out = raw
    elif decision.startswith("POLISH:"):
        clean_out = decision[len("POLISH:") :].strip()
        if not clean_out or "\n" in clean_out or len(clean_out) > len(raw) * 2 + 24:
            return None
        if clean_out == raw:
            decision = "KEEP"
        if history:
            for hline in history.splitlines():
                hl = hline.strip()
                if len(hl) >= 10 and hl in clean_out and hl not in raw:
                    return None
    else:
        return None

    user_input = format_v13_input(raw, ctx, history=history)
    sft_row = {
        "id": spec["id"],
        "source": f"qwen4_{spec['neg_kind']}",
        "task": "unified_polish_v14",
        "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
        "input": user_input,
        "output": decision,
    }
    dpo_rows: List[Dict[str, Any]] = []
    if hard_neg and (hard_neg == "KEEP" or hard_neg.startswith("POLISH:")) and hard_neg != decision:
        dpo_rows.append({
            "id": f"{spec['id']}_hardneg",
            "neg_kind": spec["neg_kind"],
            "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
            "input": user_input,
            "chosen": decision,
            "rejected": hard_neg,
        })
    # For positive homophone overrides, ALSO add an explicit `false_keep_homophone` DPO pair!
    if spec["neg_kind"] == "missed_homophone_override" and decision.startswith("POLISH:") and hard_neg != "KEEP":
        dpo_rows.append({
            "id": f"{spec['id']}_falsekeep",
            "neg_kind": "false_keep_homophone",
            "instruction": VOICE_UNIFIED_POLISH_V13_INSTRUCTION,
            "input": user_input,
            "chosen": decision,
            "rejected": "KEEP",
        })
    return sft_row, dpo_rows


def validate_kb_record(
    spec: Dict[str, Any], obj: Dict[str, Any], lazy_pinyin_fn: Any
) -> List[Dict[str, Any]]:
    good = re.sub(r"\s+", "", str(obj.get("good") or "").strip())
    bads = obj.get("bads") or []
    if not isinstance(bads, list):
        return []
    # Strip trailing punctuation for clean pinyin beam scoring
    good_zh = "".join(ch for ch in good if "\u4e00" <= ch <= "\u9fff")
    if len(good_zh) < 6 or len(good_zh) > 36:
        return []
    py_good = normalize_pinyin_key(good_zh, lazy_pinyin_fn)
    if not py_good:
        return []
    out: List[Dict[str, Any]] = []
    seen_bad: set[str] = set()
    for bi, b_raw in enumerate(bads):
        bad_zh = "".join(ch for ch in str(b_raw or "").strip() if "\u4e00" <= ch <= "\u9fff")
        if len(bad_zh) != len(good_zh) or bad_zh == good_zh or bad_zh in seen_bad:
            continue
        if normalize_pinyin_key(bad_zh, lazy_pinyin_fn) != py_good:
            continue
        seen_bad.add(bad_zh)
        out.append({
            "id": f"{spec['id']}_{bi}",
            "pinyin": py_good,
            "good": good_zh,
            "bad": bad_zh,
        })
    return out


def call_vllm_chat(
    base_url: str, model: str, sys_prompt: str, user_prompt: str, max_tokens: int = 420
) -> Optional[str]:
    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_prompt},
        ],
        "max_tokens": max_tokens,
        "temperature": 0.7,
        "top_p": 0.80,
        "presence_penalty": 1.2,
        "chat_template_kwargs": {"reasoning_effort": "none"},
    }
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(req, timeout=90) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data["choices"][0]["message"]["content"]
    except Exception:
        return None


def start_vllm_server(model: str, port: int, log_path: pathlib.Path) -> subprocess.Popen[Any]:
    import shutil
    import torch

    cc_major, _ = torch.cuda.get_device_capability(0)
    vllm_bin = shutil.which("vllm")
    if vllm_bin:
        cmd = [vllm_bin, "serve", model]
    else:
        cmd = [sys.executable, "-m", "vllm.entrypoints.openai.api_server", "--model", model]
    cmd.extend([
        "--host", "127.0.0.1",
        "--port", str(port),
        "--trust-remote-code",
        "--language-model-only",
        "--enable-prefix-caching",
        "--tensor-parallel-size", "1",
        "--max-model-len", "8192",
        "--disable-flashinfer-autotune",
        "--gpu-memory-utilization", "0.90",
    ])
    if cc_major >= 9:
        cmd.extend(["--kv-cache-dtype", "nvfp4", "--attention-config.indexer_kv_dtype", "fp8"])
    print(f"[vLLM] Launching (sm_{cc_major}x): {' '.join(cmd)}", flush=True)
    lf = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, start_new_session=True)

    health_url = f"http://127.0.0.1:{port}/health"
    t0 = time.perf_counter()
    for _ in range(360):
        if proc.poll() is not None:
            tail = log_path.read_text("utf-8", errors="replace")[-2000:]
            raise RuntimeError(f"vLLM exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(health_url, timeout=3) as r:
                if r.status == 200:
                    print(f"[vLLM] Ready in {time.perf_counter() - t0:.1f}s!", flush=True)
                    return proc
        except Exception:
            time.sleep(2.0)
    proc.terminate()
    raise RuntimeError("vLLM failed to become healthy within 12 minutes")


def run_smoke_test() -> None:
    """Gate 3 mandatory local CPU smoke test (< 2s)."""
    t0 = time.perf_counter()
    vspecs = build_voice_specs(20, seed=1)
    assert len(vspecs) == 20
    kspecs = build_kb_specs(10, seed=1)
    assert len(kspecs) == 10

    # Test voice validation & anti-history-leakage
    pos_spec = {"id": "smoke_1", "neg_kind": "missed_homophone_override"}
    res = validate_voice_record(pos_spec, {
        "history": "我们先排查一下大体积会话的处理逻辑。",
        "ctx": ["会话"],
        "raw": "但是绘画还是有时候出错。",
        "decision": "POLISH:但是会话还是有时候出错。",
        "hard_neg": "POLISH:但是绘画还是有时候出错。",
    })
    assert res is not None
    sft, dpos = res
    assert sft["output"] == "POLISH:但是会话还是有时候出错。"
    assert len(dpos) == 2 and {d["neg_kind"] for d in dpos} == {"missed_homophone_override", "false_keep_homophone"}

    # Anti-history-leak check MUST reject history repetition in decision
    leak = validate_voice_record(pos_spec, {
        "history": "我们先排查一下大体积会话的处理逻辑。",
        "ctx": [],
        "raw": "好的。",
        "decision": "POLISH:我们先排查一下大体积会话的处理逻辑。好的。",
        "hard_neg": "KEEP",
    })
    assert leak is None, "Gate 0 leak filter failed to reject history repetition!"

    # Test exact-pinyin keyboard validator with dummy pinyin fn
    fake_py = lambda s: [{"我": "wo", "字": "zi", "自": "zi", "写": "xie", "一": "yi", "些": "xie"}.get(c, c) for c in s]
    kb = validate_kb_record({"id": "kb_1"}, {"good": "我写一些字我写", "bads": ["我写一些自我写", "完全不对的字数"]}, fake_py)
    assert len(kb) == 1 and kb[0]["good"] == "我写一些字我写" and kb[0]["bad"] == "我写一些自我写"
    print(f"[SMOKE PASS] Gate 3 passed in {time.perf_counter() - t0:.2f}s")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke-test", action="store_true")
    ap.add_argument("--model", type=str, default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/qwen4_v34_data"))
    ap.add_argument("--voice-total", type=int, default=10000)
    ap.add_argument("--kb-total", type=int, default=24000)
    ap.add_argument("--concurrency", type=int, default=48)
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--base-url", type=str, default="", help="Optional existing vLLM URL")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    import importlib.util
    for mod, pkg in (("pypinyin", "pypinyin"), ("vllm", "vllm")):
        if importlib.util.find_spec(mod) is None:
            print(f"[Bootstrap] Installing {pkg} ...", flush=True)
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "-U", pkg])

    from pypinyin import lazy_pinyin

    args.out_dir.mkdir(parents=True, exist_ok=True)
    server_proc: Optional[subprocess.Popen[Any]] = None
    base_url = args.base_url.strip()
    if not base_url:
        server_proc = start_vllm_server(args.model, args.port, args.out_dir / "vllm_server.log")
        base_url = f"http://127.0.0.1:{args.port}"

    try:
        # 1. Synthesize Track 1: v14 Voice Contrastive SFT + DPO
        v_specs = build_voice_specs(args.voice_total)
        sft_out: List[Dict[str, Any]] = []
        dpo_out: List[Dict[str, Any]] = []
        t0 = time.perf_counter()
        print(f"[Track 1] Synthesizing {len(v_specs)} voice contrastive items (conc={args.concurrency})...", flush=True)

        def run_voice_one(sp: Dict[str, Any]) -> Optional[Tuple[Dict[str, Any], List[Dict[str, Any]]]]:
            txt = call_vllm_chat(base_url, args.model, VOICE_TEACHER_SYS, sp["prompt"], max_tokens=420)
            if not txt:
                return None
            obj = extract_json_obj(txt)
            return validate_voice_record(sp, obj) if obj else None

        done = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for res in ex.map(run_voice_one, v_specs):
                done += 1
                if res is not None:
                    sft_out.append(res[0])
                    dpo_out.extend(res[1])
                if done == 100 or done % 500 == 0 or done == len(v_specs):
                    el = max(0.1, time.perf_counter() - t0)
                    print(
                        f"  [Track 1] {done}/{len(v_specs)} ok={len(sft_out)} dpo={len(dpo_out)} "
                        f"rate={done/el:.1f}/s elapsed={el/60:.1f}m",
                        flush=True,
                    )

        assert len(sft_out) >= max(200, int(args.voice_total * 0.6)), f"Gate 0 FAIL: voice ok={len(sft_out)}"
        rng = random.Random(20261234)
        rng.shuffle(sft_out)
        n_val = max(100, int(len(sft_out) * 0.05))
        (args.out_dir / "v14_delta_sft_val.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in sft_out[:n_val]) + "\n", encoding="utf-8"
        )
        (args.out_dir / "v14_delta_sft_train.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in sft_out[n_val:]) + "\n", encoding="utf-8"
        )
        (args.out_dir / "v14_delta_dpo_pairs.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in dpo_out) + "\n", encoding="utf-8"
        )

        # 2. Synthesize Track 2: BI-12L Exact-Same-Pinyin Semantic Ranking Pairs
        kb_specs = build_kb_specs(args.kb_total)
        kb_out: List[Dict[str, Any]] = []
        t1 = time.perf_counter()
        print(f"[Track 2] Synthesizing {len(kb_specs)} KB semantic ranking batches (conc={args.concurrency})...", flush=True)

        def run_kb_one(sp: Dict[str, Any]) -> List[Dict[str, Any]]:
            txt = call_vllm_chat(base_url, args.model, KB_TEACHER_SYS, sp["prompt"], max_tokens=220)
            if not txt:
                return []
            obj = extract_json_obj(txt)
            return validate_kb_record(sp, obj, lazy_pinyin) if obj else []

        done_kb = 0
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            for pairs in ex.map(run_kb_one, kb_specs):
                done_kb += 1
                kb_out.extend(pairs)
                if done_kb % 1000 == 0 or done_kb == len(kb_specs):
                    el = max(0.1, time.perf_counter() - t1)
                    print(
                        f"  [Track 2] {done_kb}/{len(kb_specs)} valid_pairs={len(kb_out)} "
                        f"rate={done_kb/el:.1f}/s elapsed={el/60:.1f}m",
                        flush=True,
                    )

        assert len(kb_out) >= max(500, int(args.kb_total * 0.4)), f"Gate 0 FAIL: kb_pairs={len(kb_out)}"
        (args.out_dir / "bi12l_semantic_pairs.jsonl").write_text(
            "\n".join(json.dumps(x, ensure_ascii=False) for x in kb_out) + "\n", encoding="utf-8"
        )
        summary = {
            "model": args.model,
            "voice_train": len(sft_out) - n_val,
            "voice_val": n_val,
            "voice_dpo": len(dpo_out),
            "kb_pairs": len(kb_out),
        }
        (args.out_dir / "synth_summary.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        print(
            f"[Qwen4 Synth COMPLETE] voice_train={len(sft_out)-n_val} voice_val={n_val} "
            f"voice_dpo={len(dpo_out)} kb_pairs={len(kb_out)} -> {args.out_dir}",
            flush=True,
        )
    finally:
        if server_proc is not None:
            print("[vLLM] Shutting down process group to free 100% GPU VRAM...", flush=True)
            try:
                pgid = os.getpgid(server_proc.pid)
                os.killpg(pgid, signal.SIGTERM)
                server_proc.wait(timeout=25)
            except Exception:
                try:
                    os.killpg(os.getpgid(server_proc.pid), signal.SIGKILL)
                except Exception:
                    server_proc.kill()
            time.sleep(3.0)


if __name__ == "__main__":
    main()
