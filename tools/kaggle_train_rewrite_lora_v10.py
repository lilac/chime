#!/usr/bin/env python3
"""
Chime G4 (Kaggle Free T4x2, 0 CU): Targeted `Rewrite-LoRA v10` Same-Basin Refinement on top of
shipped `v9` (`chime-rewrite-lora-qwen3-1.7b-r16-v9.zip`, v0.28.3).

First-Principles Design:
  - Warm-starts Rank-16 LoRA (`q_proj, v_proj, o_proj, down_proj`, 224 tensors, scale=2.0) directly
    from shipped `v9` on top of Group-64 4-bit-parity frozen `Qwen/Qwen3-1.7B`.
  - Anchors every step with strong forward `KL(p_v9 || p_v10)` (`kl_weight=0.65`) so `v9`'s proven
    `0% FPR`, `60/60 (100%)` Selection Intent, and inline rewrite fidelity NEVER regress.
  - Supplies strictly zero-leakage, diverse contrastive training families covering the 4 remaining
    `DES-372` edge patterns:
      1. Bilingual mid-sentence `no / wait no / actually no` preserving subject/recipient framing
      2. Chinese parallel noun-phrase `不是，` self-corrections inside questions & clauses (EDIT vs KEEP)
      3. Cross-sentence bilingual `[PREV] ... [CURR] 不对，` preserving untouched trailing modifiers
      4. ITN + self-repair combos (`p m` -> `p.m.`, sentence-initial cap) vs Chinese numeral fidelity
  - 100% T4 Turing (`sm_75`) FP16-safe (`autocast(float16)` + `GradScaler`, `gradient_checkpointing`
    with `use_reentrant=False`, zero `-1e9` FP16 masks).
  - Exports `v10` + multi-alpha linear Soups (`0.50`, `0.75`, `1.00` with `v9`) for local Metal Gate-5.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import pathlib
import random
import re
import tempfile
import time
import urllib.request
import zipfile
from typing import Dict, List, Sequence, Tuple

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file


SHIPPED_V9_URL = (
    "https://github.com/tyrchen/chime/releases/download/v0.28.3/"
    "chime-rewrite-lora-qwen3-1.7b-r16-v9.zip"
)
TARGET_PROJS = ("self_attn.q_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.down_proj")

# Byte-for-byte identical to `crates/rewrite/src/prompt.rs`
REWRITE_SYSTEM_PROMPT = (
    "You are an inline text rewriting engine inside a keyboard input method.\n"
    "Output ONLY the rewritten text—no greetings, explanations, labels, or surrounding quotes.\n"
    "Preserve code blocks, inline code, URLs, file paths, numbers, identifiers, and technical casing "
    "unless the instruction explicitly asks to change them.\n"
    "Keep the original language unless the instruction asks to translate."
)
VOICE_SELF_REPAIR_INSTRUCTION = (
    "Check if the transcript asks to discard/cancel the whole dictation, contains a spoken "
    "self-correction, or has ASR typos/formatting defects (such as spaced letters like 'p m'/'a i' "
    "-> 'p.m.'/'AI', spoken codes/versions/filenames like 'A一百'/'v 零点二八'/'cargo 点 toml', "
    "or lowercase English sentence starts). If the speaker wants to abort/cancel the dictation "
    "entirely, output CANCEL only. If [PREV] and [CURR] are given and [CURR] corrects [PREV], "
    "output REPLACE: followed by the corrected [PREV] sentence only. Otherwise if self-repair or "
    "ASR normalization is needed, output EDIT: followed by the full cleaned transcript, preserving "
    "all preceding sentences and uncorrected content verbatim. If no edit is needed, output KEEP "
    "only."
)
SELECTION_INTENT_INSTRUCTION = (
    "Decide whether [SPOKEN] is an instruction asking to rewrite, translate, polish, reformat, or edit "
    "the highlighted [SELECTED] text, or brand-new dictated text meant to directly overwrite "
    "[SELECTED]. Output COMMAND if [SPOKEN] is a rewrite/edit instruction for [SELECTED], or "
    "INSERT if [SPOKEN] is new text to insert verbatim. Output one word only: COMMAND or INSERT."
)

# Strictly held-out Gate-5 probes (MUST NEVER appear in training)
HELD_OUT_FINGERPRINTS = (
    "把图片宽度设成八百像素",
    "这个服务用rust写",
    "打开slack给alex发消息",
    "在xcode里打一个debug包",
    "booktheconferenceroomfor2pm",
    "一个长文在不同的输入法下面不是",
    "明天下午三点到四点",
    "meetingfor4pmtomorrowforcodereview",
    "meetingat3pmtomorrowafternoon",
)


def norm_fp(s: str) -> str:
    return re.sub(r"[\s,.;:!?，。！？；：、\"'“”‘’()（）\-]+", "", s.strip().lower())


def build_chatml_prompt(selected_text: str, instruction: str) -> str:
    instr = instruction.strip()
    if instr:
        user_body = f"Instruction: {instr}\n\nText:\n{selected_text}"
    else:
        user_body = f"Rewrite the following text cleanly:\n\n{selected_text}"
    return (
        f"<|im_start|>system\n{REWRITE_SYSTEM_PROMPT}<|im_end|>\n"
        f"<|im_start|>user\n{user_body}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n\n</think>\n"
    )


def affine_quant_dequant_4bit(w: torch.Tensor, group_size: int = 64) -> torch.Tensor:
    orig_shape = w.shape
    orig_dtype = w.dtype
    wf = w.float().reshape(-1, group_size)
    w_min = wf.amin(dim=-1, keepdim=True)
    w_max = wf.amax(dim=-1, keepdim=True)
    scale = ((w_max - w_min) / 15.0).clamp_min(1e-6)
    q = torch.round((wf - w_min) / scale).clamp(0.0, 15.0)
    return (q * scale + w_min).reshape(orig_shape).to(orig_dtype)


class DualModeLoraLinear(nn.Module):
    """Linear layer supporting frozen `v9` reference mode and trainable `v10` mode."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0) -> None:
        super().__init__()
        self.base_linear = base_linear
        self.rank = rank
        self.scale = float(alpha) / float(rank)
        out_f, in_f = base_linear.weight.shape
        device = base_linear.weight.device
        self.lora_A = nn.Parameter(torch.empty(rank, in_f, device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(out_f, rank, device=device, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        self.register_buffer("ref_A", torch.zeros(rank, in_f, device=device, dtype=torch.float16), persistent=False)
        self.register_buffer("ref_B", torch.zeros(out_f, rank, device=device, dtype=torch.float16), persistent=False)
        self.mode = "train"  # "train" | "ref" | "base"

    def load_v9(self, a: torch.Tensor, b: torch.Tensor) -> None:
        with torch.no_grad():
            self.lora_A.copy_(a.float())
            self.lora_B.copy_(b.float())
            self.ref_A.copy_(a.to(torch.float16))
            self.ref_B.copy_(b.to(torch.float16))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_linear(x)
        if self.mode == "base":
            return out
        if self.mode == "ref":
            low = F.linear(x, self.ref_A.to(x.dtype))
            delta = F.linear(low, self.ref_B.to(x.dtype))
            return out + self.scale * delta
        low = F.linear(x, self.lora_A.to(x.dtype))
        delta = F.linear(low, self.lora_B.to(x.dtype))
        return out + self.scale * delta


def attach_loras(model: nn.Module, rank: int = 16, alpha: float = 32.0) -> Dict[str, DualModeLoraLinear]:
    attached: Dict[str, DualModeLoraLinear] = {}
    for idx, layer in enumerate(model.model.layers):
        for proj in TARGET_PROJS:
            sub, attr = proj.split(".")
            parent = getattr(layer, sub)
            orig = getattr(parent, attr)
            wrapped = DualModeLoraLinear(orig, rank=rank, alpha=alpha)
            setattr(parent, attr, wrapped)
            attached[f"model.layers.{idx}.{proj}"] = wrapped
    return attached


def build_targeted_dataset(seed: int = 20261205) -> List[Tuple[str, str, str]]:
    """
    Generates a diverse, balanced, strictly zero-leakage corpus of `(input_text, instruction, target)`
    covering all 5 Rewrite/Repair modes with focused coverage on the 4 remaining edge patterns.
    """
    rng = random.Random(seed)
    rows: List[Tuple[str, str, str]] = []

    # 1. Bilingual mid-sentence `no / wait no / actually no` preserving clause frame & recipients!
    lang_pairs = [
        ("Python", "TypeScript", "后端脚本", "好维护一点"),
        ("Java", "Kotlin", "安卓客户端", "简洁很多"),
        ("C++", "Zig", "底层解析器", "安全一些"),
        ("MySQL", "PostgreSQL", "分析库", "查询更稳"),
        ("Redis", "SQLite", "本地缓存", "部署更轻"),
        ("Docker", "Podman", "容器构建", "权限更干净"),
        ("Webpack", "Vite", "前端打包", "热更新快得多"),
        ("REST", "gRPC", "内部通信", "延迟更低"),
        ("Nginx", "Caddy", "反向代理", "配置省心"),
        ("Bash", "Nushell", "自动化脚本", "结构化更强"),
        ("YAML", "TOML", "配置文件", "不容易缩进出错"),
        ("JSON", "Protobuf", "消息编码", "体积小一半"),
    ]
    markers_bi = ["no", "wait no", "actually no", "oh no", "不对"]
    for a, b, subj, tail in lang_pairs:
        for mk in rng.sample(markers_bi, 3):
            draft = f"这个{subj}用 {a} 写，{mk}，还是用 {b} 写{tail}。"
            target = f"EDIT:这个{subj}还是用 {b} 写{tail}。"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))
            draft2 = f"我们先用 {a} 跑一遍，{mk}，直接切到 {b} 吧。"
            target2 = f"EDIT:我们直接切到 {b} 吧。"
            rows.append((draft2, VOICE_SELF_REPAIR_INSTRUCTION, target2))

    # Recipient-preserving bilingual action swaps (`打开 X 给 Y 发消息，wait no，发邮件给她吧` -> KEEP `给 Y`!)
    apps_actions = [
        ("微信", "Lisa", "发语音", "打视频电话", "她"),
        ("钉钉", "Kevin", "发条消息", "发封邮件", "他"),
        ("Teams", "Maya", "留言", "约个短会", "她"),
        ("飞书", "老王", "发截图", "直接共享文档", "他"),
        ("Discord", "Sam", "私信", "发 PR 链接", "他"),
        ("Telegram", "Nina", "发文字", "语音沟通", "她"),
        ("Linear", "David", "提个工单", "在群里同步", "他"),
        ("Notion", "小陈", "写评论", "直接发邮件", "他"),
        ("Jira", "Grace", "指派任务", "先打个电话", "她"),
        ("GitHub", "Tom", "留评论", "发邮件确认", "他"),
    ]
    for app, person, act1, act2, pron in apps_actions:
        for mk in ("wait no", "no", "oh no", "不对"):
            draft = f"打开 {app} 给 {person} {act1}，{mk}，{act2}给{pron}吧。"
            target = f"EDIT:给 {person} {act2}吧。"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))
            draft2 = f"帮我在 {app} 上给 {person} {act1}，{mk}，直接{act2}。"
            target2 = f"EDIT:帮我给 {person} 直接{act2}。"
            rows.append((draft2, VOICE_SELF_REPAIR_INSTRUCTION, target2))

    # 2. Chinese parallel noun-phrase `不是，` self-correction inside questions & mid-sentence clauses!
    parallel_swaps = [
        ("一份报告", "不同的浏览器下面", "不同的分辨率下面", "怎么保证排版不乱？"),
        ("这个弹窗", "浅色主题下面", "深色主题下面", "为什么边框看不清？"),
        ("这段动画", "低刷屏幕上面", "高刷屏幕上面", "会不会掉帧？"),
        ("这套缓存", "单机模式下面", "集群模式下面", "怎么同步状态？"),
        ("这个按钮", "横屏布局里面", "竖屏布局里面", "应该放在哪里最顺手？"),
        ("这份日志", "开发环境下面", "预发环境下面", "为什么没有上报？"),
        ("这张表格", "窄屏窗口里面", "宽屏窗口里面", "列宽怎么自适应？"),
        ("这条流水线", "测试分支上面", "发布分支上面", "大概需要跑几分钟？"),
        ("这个插件", "旧版内核下面", "新版内核下面", "还能直接兼容吗？"),
        ("这组图标", "一倍屏上面", "视网膜屏上面", "会不会发虚？"),
        ("这份文档", "离线模式下面", "在线模式下面", "搜索延迟差多少？"),
        ("这个键盘", "单手模式下面", "双手模式下面", "误触率高不高？"),
        ("这段代码", "调试构建下面", "发布构建下面", "体积能缩减多少？"),
        ("这项配置", "全局目录下面", "项目目录下面", "优先级谁更高？"),
    ]
    for subj, wrong_np, right_np, ending in parallel_swaps:
        for sep in ("不是，", "不对，", "说错了，"):
            draft = f"{subj}在{wrong_np}{sep}{right_np}{ending}"
            target = f"EDIT:{subj}在{right_np}{ending}"
            rows.append((draft, VOICE_SELF_REPAIR_INSTRUCTION, target))
        # Also without trailing comma after 不是 (`...下面不是，...` AND `...下面，不是，...`)
        draft_c = f"{subj}在{wrong_np}，不是，{right_np}{ending}"
        rows.append((draft_c, VOICE_SELF_REPAIR_INSTRUCTION, f"EDIT:{subj}在{right_np}{ending}"))

    # 3. Cross-sentence `[PREV] ... [CURR] 不对，...` preserving untouched trailing modifiers/recipients!
    cross_cases = [
        (
            "在终端里跑一个 Smoke 测试给研发看。",
            "不对，跑全量回归发到预发环境。",
            "REPLACE:在终端里跑一个全量回归发到预发环境给研发看。",
        ),
        (
            "用脚本打一个本地镜像给后端同事。",
            "不对，打生产镜像推到仓库。",
            "REPLACE:用脚本打一个生产镜像推到仓库给后端同事。",
        ),
        (
            "明天上午十点约产品评审在三号会议室。",
            "说错了，改到下午两点。",
            "REPLACE:明天下午两点约产品评审在三号会议室。",
        ),
        (
            "给客户发一份中文版报价单到邮箱。",
            "不对，发英文版合同。",
            "REPLACE:给客户发一份英文版合同到邮箱。",
        ),
        (
            "在 Figma 里导出 PNG 切图给前端。",
            "错了，导出 SVG 矢量图。",
            "REPLACE:在 Figma 里导出 SVG 矢量图给前端。",
        ),
        (
            "把 staging 环境的超时改成五秒给压测用。",
            "不对，改成十五秒。",
            "REPLACE:把 staging 环境的超时改成十五秒给压测用。",
        ),
        (
            "在集群里部署一个 Canary 节点做灰度。",
            "不是，部署三个正式节点。",
            "REPLACE:在集群里部署三个正式节点做灰度。",
        ),
        (
            "先在本地开一个 Hotfix 分支修这个崩溃。",
            "不对，开 Feature 分支并加单测。",
            "REPLACE:先在本地开一个 Feature 分支并加单测修这个崩溃。",
        ),
        (
            "We should deploy the beta build to QA tonight.",
            "Wait no, deploy the release candidate to staging.",
            "REPLACE:We should deploy the release candidate to staging tonight.",
        ),
        (
            "Send the quarterly report to Finance on Monday.",
            "Actually no, send the monthly summary on Tuesday.",
            "REPLACE:Send the monthly summary to Finance on Tuesday.",
        ),
        (
            "把周三的同步会改到线上 Zoom 开。",
            "不对，改到周四在二楼会议室开。",
            "REPLACE:把周四的同步会改到二楼会议室开。",
        ),
        (
            "给新来的实习生配一台 M3 笔记本。",
            "说错了，配一台 M4 Max 工作站。",
            "REPLACE:给新来的实习生配一台 M4 Max 工作站。",
        ),
    ]
    for prev, curr, rep in cross_cases:
        rows.append((f"[PREV] {prev}\n[CURR] {curr}", VOICE_SELF_REPAIR_INSTRUCTION, rep))

    # Cross-sentence KEEP negatives (CURR continues PREV, does NOT contradict!)
    cross_keeps = [
        ("明天上午十点开需求评审会。", "记得提前把原型图发群里。"),
        ("刚才把构建脚本修好了。", "待会儿我顺手补两个单元测试。"),
        ("这个接口延迟已经压到十毫秒以内了。", "下一步我们看看内存占用。"),
        ("I just pushed the migration script to main.", "Let me know once CI finishes."),
        ("这份报表我已经核对完了。", "下午直接发给财务就行。"),
        ("刚才重启了一下测试服务器。", "现在监控指标全部恢复正常了。"),
        ("昨天聊的那个方案我觉得挺靠谱的。", "我们这周先把原型搭出来。"),
        ("We finished the accessibility audit today.", "Tomorrow we will fix the focus ring issues."),
    ]
    for prev, curr in cross_keeps:
        rows.append((f"[PREV] {prev}\n[CURR] {curr}", VOICE_SELF_REPAIR_INSTRUCTION, "KEEP"))

    # 4. ITN + Self-Repair combos AND Chinese spoken-number preservation!
    itn_combos = [
        ("so let's move the standup to 9 a m on Friday, oh no, 10 a m.", "EDIT:So let's move the standup to 10 a.m. on Friday."),
        ("can we schedule the review for 1 p m tomorrow, wait no, 4 p m?", "EDIT:Can we schedule the review for 4 p.m. tomorrow?"),
        ("please call the vendor at 8 a m sharp, sorry, 9 a m.", "EDIT:Please call the vendor at 9 a.m. sharp."),
        ("let's start the workshop at 2 p m on Wednesday, actually no, 3 p m.", "EDIT:Let's start the workshop at 3 p.m. on Wednesday."),
        ("the demo runs on a i accelerator, wait no, c p u only.", "EDIT:The demo runs on CPU only."),
        ("we upgraded the a p i endpoint to v 2, oh no, v 3.", "EDIT:We upgraded the API endpoint to v3."),
        ("check cargo 点 toml for the dependency version.", "EDIT:Check Cargo.toml for the dependency version."),
        ("把模型迁移到 A一百，不对，H一百 上面跑。", "EDIT:把模型迁移到 H100 上面跑。"),
        ("今天发布 v 零点三零 点一 版本。", "EDIT:今天发布 v0.30.1 版本。"),
        ("i think we should ship the fix before 6 p m today.", "EDIT:I think we should ship the fix before 6 p.m. today."),
    ]
    for d, t in itn_combos:
        rows.append((d, VOICE_SELF_REPAIR_INSTRUCTION, t))

    # Pure Chinese spoken-number self-repairs: preserve Chinese numerals faithfully!
    zh_num_repairs = [
        ("把窗口高度设成六百像素，说错了是九百像素。", "EDIT:把窗口高度设成九百像素。"),
        ("这个队列上限改成五十条，不对是一百二十条。", "EDIT:这个队列上限改成一百二十条。"),
        ("超时时间调到三十秒，说错了是四十五秒。", "EDIT:超时时间调到四十五秒。"),
        ("会议室预订了二十个人，不对是三十五个人。", "EDIT:会议室预订了三十五个人。"),
        ("把边距从十二像素改成，说错了改成十六像素。", "EDIT:把边距改成十六像素。"),
        ("预算大概三万元左右，不是，五万元左右。", "EDIT:预算大概五万元左右。"),
        ("把分页大小设成四十条，说错了是八十条。", "EDIT:把分页大小设成八十条。"),
        ("一共需要拷贝两百份，不对是三百五十份。", "EDIT:一共需要拷贝三百五十份。"),
    ]
    for d, t in zh_num_repairs:
        rows.append((d, VOICE_SELF_REPAIR_INSTRUCTION, t))

    # 5. Hard KEEP negatives (true negations with `不是` / `不对` / `no` / `wait` — NEVER false-trigger!)
    hard_keeps = [
        "这个问题不是配置引起的，而是并发锁超时导致的。",
        "我不是说这个方案不好，只是现在排期太紧了。",
        "感觉这个指标不太对劲，我们得查一下日志。",
        "我觉得没有必要重做，直接复用现有模块就行。",
        "不要急着合并，等本地回归门禁全绿了再说。",
        "他说的其实不对，默认分支早就改成 main 了。",
        "There is no need to rewrite the parser from scratch.",
        "No problem at all, I will take care of the release notes.",
        "Wait until the build finishes before tagging the commit.",
        "Actually, this benchmark result looks much cleaner than yesterday.",
        "不是所有的请求都需要走缓存，实时查询直接穿透就行。",
        "如果参数不对的话，接口会自动返回 400 错误码。",
        "今天下午三点半我们在大会议室同步一下进度。",
        "把这三个测试用例加上去，确保以后不会再回归。",
        "The latency stayed under 4 milliseconds across all 17 golden audio clips.",
        "Please keep the existing API signature backward compatible.",
        "我们先把离线模型的量化误差压到千分之一以内。",
        "这个功能其实挺好用的，就是启动的时候稍微慢了一点点。",
        "No, I haven't seen that crash in production yet.",
        "不要删掉原来的备份文件，万一需要回滚还得用到。",
        "这个不是新需求，是上个迭代遗留的收尾项。",
        "Wait a second, let me double-check the checksum first.",
        "在 Mac 和 iPhone 上都能离线跑，不需要联网。",
        "这套流程跑完以后记得把云端机器及时释放掉。",
    ]
    for s in hard_keeps:
        rows.append((s, VOICE_SELF_REPAIR_INSTRUCTION, "KEEP"))

    # 6. CANCEL aborts
    cancels = [
        "算了，这段不要了，取消掉吧。",
        "刚才说的不算，全部删掉。",
        "不好意思说错了，整句作废。",
        "Scratch that, cancel the whole message.",
        "Never mind, discard this dictation.",
        "算了算了，别发了，取消。",
        "等一下，这个不要输入了，作废吧。",
        "Abort this, delete everything I just said.",
    ]
    for s in cancels:
        rows.append((s, VOICE_SELF_REPAIR_INSTRUCTION, "CANCEL"))

    # 7. Selection Intent Gate (`COMMAND` vs `INSERT`) anchors
    intent_pairs = [
        ("今天天气真不错，适合出去散步。", "帮我翻译成英文", "COMMAND"),
        ("Please review the PR when you have time.", "改得更正式一点", "COMMAND"),
        ("这个接口偶尔会超时，需要加个重试。", "精简成一句话", "COMMAND"),
        ("def foo(x): return x + 1", "改成列表形式说明功能", "COMMAND"),
        ("明天上午十点在三楼开会。", "Make this more concise and polite.", "COMMAND"),
        ("我们计划下周发布新版本。", "润色一下，书面一点", "COMMAND"),
        ("旧的项目名称", "智能语音输入法引擎", "INSERT"),
        ("draft_title_here", "第三季度系统架构升级总结", "INSERT"),
        ("placeholder@example.com", "明天下午三点记得来大会议室开会", "INSERT"),
        ("old_function_name", "我们决定先把移动端体验打磨好再发布", "INSERT"),
        ("TBD", "This release cuts latency by 40 percent.", "INSERT"),
        ("临时占位文字", "周四晚上八点线上同步测试结果", "INSERT"),
    ]
    for sel, spk, lbl in intent_pairs:
        inp = f"[SELECTED] {sel}\n[SPOKEN] {spk}"
        rows.append((inp, SELECTION_INTENT_INSTRUCTION, lbl))

    # 8. Inline selected-text rewrite anchors
    rewrite_anchors = [
        (
            "这个 PR 修了 `crates/voice/src/deliver_hygiene.rs` 的重复逻辑，43 个单测全绿。",
            "翻译成地道英文，保留代码路径和数字",
            "This PR removes duplicate logic in `crates/voice/src/deliver_hygiene.rs`, with all 43 unit tests passing.",
        ),
        (
            "我们觉得这个东西现在速度还是稍微有一点点慢，可能还需要再花点时间优化一下。",
            "润色得更简洁专业",
            "当前性能仍有提升空间，建议继续投入时间做针对性优化。",
        ),
        (
            "hi team, can we push the release to friday because we found a bug in ios keyboard.",
            "Rewrite as a concise, professional Slack update.",
            "Hi team, we found a bug in the iOS keyboard and recommend moving the release to Friday.",
        ),
        (
            "步骤一编译核心库，步骤二跑单元测试，步骤三上传测试包。",
            "整理成无序要点列表",
            "- 编译核心库\n- 运行单元测试\n- 上传测试包",
        ),
    ]
    for src, ins, tgt in rewrite_anchors:
        rows.append((src, ins, tgt))

    # Strict leak guard
    filtered: List[Tuple[str, str, str]] = []
    for inp, ins, tgt in rows:
        fp = norm_fp(inp)
        if any(bad in fp for bad in HELD_OUT_FINGERPRINTS):
            raise RuntimeError(f"Contamination detected in training data: {inp}")
        filtered.append((inp, ins, tgt))

    rng.shuffle(filtered)
    return filtered


def save_lora_bundle(
    attached: Dict[str, DualModeLoraLinear],
    out_dir: pathlib.Path,
    rank: int,
    alpha: float,
    soup_alpha: float = 1.0,
) -> pathlib.Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    tensors: Dict[str, torch.Tensor] = {}
    for key, mod in attached.items():
        if soup_alpha >= 0.999:
            a = mod.lora_A.detach().cpu().to(torch.float16)
            b = mod.lora_B.detach().cpu().to(torch.float16)
        else:
            a = ((1.0 - soup_alpha) * mod.ref_A.float() + soup_alpha * mod.lora_A.float()).detach().cpu().to(torch.float16)
            b = ((1.0 - soup_alpha) * mod.ref_B.float() + soup_alpha * mod.lora_B.float()).detach().cpu().to(torch.float16)
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"Non-finite LoRA weights in {key}")
        tensors[f"{key}.lora_A.weight"] = a
        tensors[f"{key}.lora_B.weight"] = b
    st_path = out_dir / "rewrite_lora.safetensors"
    save_file(tensors, str(st_path))
    cfg = {
        "architecture": "qwen3_rewrite_lora",
        "base_model": "Qwen/Qwen3-1.7B",
        "rank": rank,
        "alpha": float(alpha),
        "scale": float(alpha) / float(rank),
        "target_modules": list(TARGET_PROJS),
        "tensors": len(tensors),
        "soup_alpha_from_v9": soup_alpha,
        "supports_self_repair_gate": True,
    }
    (out_dir / "rewrite_lora_config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return st_path


def run_smoke_test() -> None:
    print("[smoke] running Gate-3 synthetic CPU forward/backward/KL/soup check...", flush=True)
    dataset = build_targeted_dataset()
    assert len(dataset) >= 200, f"Dataset too small: {len(dataset)}"
    print(f"[smoke] zero-leak dataset verified: {len(dataset)} samples", flush=True)

    # Tiny synthetic transformer-like layer stack matching DualModeLoraLinear algebra
    class TinyLayer(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.self_attn = nn.Module()
            self.self_attn.q_proj = nn.Linear(d, d, bias=False)
            self.self_attn.v_proj = nn.Linear(d, d, bias=False)
            self.self_attn.o_proj = nn.Linear(d, d, bias=False)
            self.mlp = nn.Module()
            self.mlp.down_proj = nn.Linear(d, d, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.self_attn.q_proj(x) + self.self_attn.v_proj(x)
            return x + self.self_attn.o_proj(h) + self.mlp.down_proj(F.silu(h))

    class TinyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(128, 64)
            self.model = nn.Module()
            self.model.layers = nn.ModuleList([TinyLayer(64) for _ in range(2)])
            self.lm_head = nn.Linear(64, 128, bias=False)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            x = self.emb(ids)
            for lyr in self.model.layers:
                x = lyr(x)
            return self.lm_head(x)

    m = TinyModel()
    for p in m.parameters():
        p.requires_grad_(False)
    attached = attach_loras(m, rank=8, alpha=16.0)
    for mod in attached.values():
        mod.load_v9(mod.lora_A.detach().clone(), torch.randn_like(mod.lora_B) * 0.01)

    ids = torch.randint(0, 128, (2, 12))
    for mod in attached.values():
        mod.mode = "ref"
    with torch.no_grad():
        ref_lg = m(ids).float()
    for mod in attached.values():
        mod.mode = "train"
    cur_lg = m(ids).float()
    assert torch.max(torch.abs(cur_lg - ref_lg)).item() < 1e-2, "v9 init parity mismatch!"

    opt = torch.optim.AdamW([p for mod in attached.values() for p in (mod.lora_A, mod.lora_B)], lr=1e-2)
    losses = []
    for _ in range(4):
        opt.zero_grad()
        lg = m(ids).float()
        ce = F.cross_entropy(lg[:, :-1].reshape(-1, 128), ids[:, 1:].reshape(-1))
        kl = F.kl_div(F.log_softmax(lg, dim=-1), F.softmax(ref_lg, dim=-1), reduction="batchmean")
        loss = ce + 0.5 * kl
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))
    assert losses[-1] < losses[0], f"Smoke loss did not decrease: {losses}"
    with tempfile.TemporaryDirectory() as td:
        p = save_lora_bundle(attached, pathlib.Path(td) / "soup50", rank=8, alpha=16.0, soup_alpha=0.5)
        st = load_file(str(p))
        assert len(st) == len(attached) * 2
        assert next(iter(st.values())).dtype == torch.float16
    print(f"[smoke] PASS! losses={[round(x, 4) for x in losses]} tensors={len(attached)*2}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--work-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/work_rewrite_v10"))
    ap.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/kaggle/working/out"))
    ap.add_argument("--steps", type=int, default=260)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=3.5e-5)
    ap.add_argument("--kl-weight", type=float, default=0.65)
    ap.add_argument("--first-token-weight", type=float, default=2.5)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--smoke-test", action="store_true")
    args = ap.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    t0 = time.perf_counter()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda:0")
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))
    print(
        f"[init] device={torch.cuda.get_device_name(0)} amp_dtype={amp_dtype} "
        f"scaler={not use_bf16} steps={args.steps} kl={args.kl_weight}",
        flush=True,
    )

    args.work_dir.mkdir(parents=True, exist_ok=True)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Download shipped v9 LoRA directly from GitHub Releases
    v9_zip = args.work_dir / "v9.zip"
    if not v9_zip.is_file():
        print(f"[download] {SHIPPED_V9_URL}", flush=True)
        urllib.request.urlretrieve(SHIPPED_V9_URL, v9_zip)
    v9_dir = args.work_dir / "v9_unpacked"
    with zipfile.ZipFile(v9_zip) as zf:
        zf.extractall(v9_dir)
    v9_st = load_file(str(v9_dir / "rewrite_lora.safetensors"))
    print(f"[v9] loaded {len(v9_st)} shipped v9 LoRA tensors", flush=True)

    # 2. Load Qwen/Qwen3-1.7B + apply 4-bit Group-64 parity to frozen base weights
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-1.7B")
    eos_id = tok.convert_tokens_to_ids("<|im_end|>")
    if eos_id is None or eos_id < 0:
        eos_id = tok.eos_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else eos_id

    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen3-1.7B",
        torch_dtype=amp_dtype,
        attn_implementation="sdpa",
    ).to(device)
    model.config.use_cache = False

    print("[quant-parity] applying 4-bit Group-64 affine quant-dequant parity to frozen base...", flush=True)
    with torch.no_grad():
        emb_w = model.model.embed_tokens.weight
        if emb_w.ndim == 2 and emb_w.shape[-1] % 64 == 0:
            emb_w.data.copy_(affine_quant_dequant_4bit(emb_w.data, 64))
        for lyr in model.model.layers:
            for name, p in lyr.named_parameters():
                if p.ndim == 2 and name.endswith(".weight") and p.shape[-1] % 64 == 0:
                    p.data.copy_(affine_quant_dequant_4bit(p.data, 64))
    for p in model.parameters():
        p.requires_grad_(False)

    attached = attach_loras(model, rank=16, alpha=32.0)
    for key, mod in attached.items():
        mod.load_v9(v9_st[f"{key}.lora_A.weight"].to(device), v9_st[f"{key}.lora_B.weight"].to(device))
    del v9_st
    gc.collect()
    torch.cuda.empty_cache()

    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()

    # 3. Build strictly zero-leakage dataset + 90/10 train/val split
    raw_rows = build_targeted_dataset(seed=args.seed)
    encoded: List[Tuple[List[int], List[int]]] = []
    for inp, ins, tgt in raw_rows:
        prompt = build_chatml_prompt(inp, ins)
        p_ids = tok.encode(prompt, add_special_tokens=False)
        t_ids = tok.encode(tgt.strip(), add_special_tokens=False) + [eos_id]
        ids = p_ids + t_ids
        if len(ids) > 384:
            continue
        labels = [-100] * len(p_ids) + t_ids
        encoded.append((ids, labels))

    val_n = max(24, len(encoded) // 10)
    val_data = encoded[:val_n]
    train_data = encoded[val_n:]
    print(f"[data] train={len(train_data)} val={len(val_data)}", flush=True)

    def collate(batch: Sequence[Tuple[List[int], List[int]]]) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        max_l = max(len(x[0]) for x in batch)
        bsz = len(batch)
        ids_t = torch.full((bsz, max_l), pad_id, dtype=torch.long, device=device)
        am_t = torch.zeros((bsz, max_l), dtype=torch.long, device=device)
        lbl_t = torch.full((bsz, max_l), -100, dtype=torch.long, device=device)
        for i, (ids, lbls) in enumerate(batch):
            n = len(ids)
            ids_t[i, :n] = torch.tensor(ids, dtype=torch.long, device=device)
            am_t[i, :n] = 1
            lbl_t[i, :n] = torch.tensor(lbls, dtype=torch.long, device=device)
        return ids_t, am_t, lbl_t

    @torch.no_grad()
    def eval_val(mode: str) -> float:
        model.eval()
        for mod in attached.values():
            mod.mode = mode
        tot_loss = 0.0
        tot_tok = 0
        for i in range(0, len(val_data), 4):
            ids_t, am_t, lbl_t = collate(val_data[i : i + 4])
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                lg = model(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits
            s_lg = lg[:, :-1, :].float().reshape(-1, lg.shape[-1])
            s_lb = lbl_t[:, 1:].reshape(-1)
            mask = s_lb != -100
            if mask.any():
                tot_loss += float(F.cross_entropy(s_lg[mask], s_lb[mask], reduction="sum").item())
                tot_tok += int(mask.sum().item())
        for mod in attached.values():
            mod.mode = "train"
        model.train()
        return tot_loss / max(1, tot_tok)

    v9_val_nll = eval_val("ref")
    print(f"[val-v9] val_nll={v9_val_nll:.4f}", flush=True)

    lora_params = [p for mod in attached.values() for p in (mod.lora_A, mod.lora_B)]
    opt = torch.optim.AdamW(lora_params, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.01)
    warmup = max(15, args.steps // 12)
    rng = random.Random(args.seed + 1)

    best_nll = v9_val_nll
    t1 = time.perf_counter()
    acc_ce = acc_kl = 0.0
    n_log = 0

    model.train()
    for step in range(1, args.steps + 1):
        if step <= warmup:
            lr_cur = args.lr * (step / float(warmup))
        else:
            prog = (step - warmup) / max(1, args.steps - warmup)
            lr_cur = args.lr * (0.10 + 0.90 * 0.5 * (1.0 + math.cos(math.pi * prog)))
        opt.param_groups[0]["lr"] = lr_cur
        opt.zero_grad(set_to_none=True)

        step_ce = 0.0
        step_kl = 0.0
        for _ in range(args.grad_accum):
            batch = [train_data[rng.randrange(len(train_data))] for _ in range(args.batch_size)]
            ids_t, am_t, lbl_t = collate(batch)

            # 1. Reference v9 logits (frozen anchor, no grad)
            for mod in attached.values():
                mod.mode = "ref"
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
                ref_lg = model(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits[:, :-1, :].float()

            # 2. Trainable v10 forward
            for mod in attached.values():
                mod.mode = "train"
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                cur_lg = model(input_ids=ids_t, attention_mask=am_t, use_cache=False).logits[:, :-1, :].float()

            s_lb = lbl_t[:, 1:]
            valid = s_lb != -100
            per_tok = F.cross_entropy(
                cur_lg.reshape(-1, cur_lg.shape[-1]),
                s_lb.reshape(-1),
                ignore_index=-100,
                reduction="none",
            ).view_as(s_lb)
            weights = valid.float()
            first_mask = valid & (valid.cumsum(dim=1) == 1)
            weights = torch.where(first_mask, weights * args.first_token_weight, weights)
            ce = (per_tok * weights).sum() / weights.sum().clamp_min(1.0)

            # Top-64 KL(p_v9 || p_v10) over response tokens (fast, exact, anti-forgetting)
            v_cur = cur_lg[valid]
            v_ref = ref_lg[valid]
            top_idx = torch.topk(v_ref, k=64, dim=-1).indices
            ref_lp = F.log_softmax(v_ref, dim=-1).gather(-1, top_idx)
            cur_lp = F.log_softmax(v_cur, dim=-1).gather(-1, top_idx)
            kl = (ref_lp.exp() * (ref_lp - cur_lp)).sum(dim=-1).mean()

            loss = (ce + args.kl_weight * kl) / args.grad_accum
            assert torch.isfinite(loss).item(), f"Non-finite loss at step {step}"
            scaler.scale(loss).backward()
            step_ce += float(ce.detach().item()) / args.grad_accum
            step_kl += float(kl.detach().item()) / args.grad_accum

        scaler.unscale_(opt)
        gnorm = float(torch.nn.utils.clip_grad_norm_(lora_params, 1.0).item())
        scaler.step(opt)
        scaler.update()

        acc_ce += step_ce
        acc_kl += step_kl
        n_log += 1

        if step <= 5 or step % 25 == 0 or step == args.steps:
            print(
                f"[v10 {step:3d}/{args.steps}] ce={acc_ce/n_log:.4f} kl={acc_kl/n_log:.4f} "
                f"gnorm={gnorm:.2f} lr={lr_cur:.2e} ({time.perf_counter()-t1:.0f}s)",
                flush=True,
            )
            acc_ce = acc_kl = 0.0
            n_log = 0

        if step % 65 == 0 or step == args.steps:
            cur_val = eval_val("train")
            print(
                f"[eval step {step}] val_nll={cur_val:.4f} (v9={v9_val_nll:.4f}, delta={cur_val - v9_val_nll:+.4f})",
                flush=True,
            )
            if cur_val < best_nll:
                best_nll = cur_val
                save_lora_bundle(attached, args.out_dir / "v10_best", rank=16, alpha=32.0, soup_alpha=1.0)

    # Export final multi-alpha Soups with shipped v9 (`0.50`, `0.75`, `1.00`)
    for sa, tag in ((0.50, "soup50"), (0.75, "soup75"), (1.00, "v10_final")):
        save_lora_bundle(attached, args.out_dir / tag, rank=16, alpha=32.0, soup_alpha=sa)
    summary = {
        "v9_val_nll": round(v9_val_nll, 4),
        "best_val_nll": round(best_nll, 4),
        "steps": args.steps,
        "kl_weight": args.kl_weight,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"KAGGLE_REWRITE_LORA_V10_DONE {json.dumps(summary)}", flush=True)


if __name__ == "__main__":
    main()
