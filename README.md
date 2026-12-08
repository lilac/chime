# Chime 拼音

<p>
  <strong>简体中文</strong> · <a href="README.en.md">English</a> · <a href="https://tyrchen.github.io/chime/">官网与在线演示</a> · <a href="https://tyrchen.github.io/chime/chime-paper.pdf">技术论文 (PDF)</a> · <a href="https://github.com/tyrchen/chime/releases/latest">下载安装包</a>
</p>

[![Release](https://img.shields.io/github/v/release/tyrchen/chime?label=Release&color=0f4c5c)](https://github.com/tyrchen/chime/releases/latest)
[![Platform](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-111827)](https://tyrchen.github.io/chime/)
[![Network](https://img.shields.io/badge/联网与遥测-0%20Bytes%20(100%25%20离线)-047857)](#隐私与安全设计)
[![Paper](https://img.shields.io/badge/Paper-PDF%20Preprint-be123c)](https://tyrchen.github.io/chime/chime-paper.pdf)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

**Chime** 是一款专为 **macOS 14+（Apple Silicon）** 打造的 **100% 本地离线、零遥测**中文神经拼音与离线双语语音输入法，使用 **Rust**、**全栈零 MLX 原生 Metal 3.1 推理引擎（0 C++ 依赖）** 与 **Swift 6** 原生 `InputMethodKit` 编写。

在 **`v0.37.0`**（完成 `RFC-67` Stage 3A–3C 全栈去 MLX 迁移与三项无损语音低延迟优化）中，Chime 彻底移除了 `crates/mlx`、`mlx-sys`、`libc++` 与 `mlx.metallib`，实现键盘、离线语音、双向润色、选区改写与可选 Tier-2 **全栈 100% 原生 Apple Metal 3.1**：
- **全栈零 MLX 原生 Metal 3.1 运行时（`crates/metal` · M1–M5 / macOS 14.0+ / iOS 17.0+）**：以 `-std=metal3.1 -mmacosx-version-min=14.0` AOT 编译为嵌入式 `.metallib`，统一承载键盘 `BI-12L SNLM` / Multi-LoRA / `EAGLE-1L` / `SmartPunct`、可选 `Tier-2`、`BidirEditTagger`、`Qwen3-1.7B` 改写润色以及 `Qwen3-ASR`（`AudioTower` + 28L 解码器 + 双路 LoRA + GPU 稀疏 `HotwordBiasTrie` + 4-SG Split-KV GQA）。`Chime.app` 主二进制从 `28 MB` 暴降至 **`11 MB`（`-61%`）**，瘦身自动更新包由 `18.2 MB` 降至 **`13.2 MB`**，动态库零 `libc++.1.dylib` 依赖，全量构建提速 **`~6.7×`**。
- **三项 100% 数学无损语音低延迟优化**：(1) 对齐流式预览与终稿 `system_prompt` 并保护音频编码缓存，17.7 秒长句 Pass 1 压至 **`119 ms`**（短句 **`47–62 ms`**）；(2) Pass 2 推测解码 `SPEC_K = 7` 对齐 Metal 3.1 `m <= 8` 单遍权重读取，编辑润色提速 `1.3–1.5×`（`115–152 ms`，`Keep` 早退 `22 ms`）；(3) `CausalMelVad` 升级为逐比特等价的增量流式缓存，`fn_up` VAD 耗时从 `~25 ms` 暴降至 **`0.04–0.08 ms`（提速 `300×+`）**。
- **延续键盘零 MLX 性能标杆**：盲测 `test_holdout` Acc@1 达 **`95.35%`**（`+0.10%`，`Hit@3 97.43%`），`p50/p95/p99` 延迟 **`67.5 / 226.3 / 264.1 ms`**（`dev_suite p50 40.7 ms`），活跃峰值物理内存直降 **`-37.1%`（`306.3 MiB`）**，总 CPU 耗时暴降 **`9.75×`（`-89.7%`）**，冷启动常驻内存仅 **`~43 MB`**。

- **在线交互体验与下载中心**：[https://tyrchen.github.io/chime/](https://tyrchen.github.io/chime/)
- **学术论文预印本（PDF）**：[*Chime: High-Accuracy On-Device Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing 12-Layer Distillation, and Sub-500 MB Two-Tier Reranking*](https://tyrchen.github.io/chime/chime-paper.pdf)（Typst 源码位于 [`paper/`](paper/)）
- **最新发布版本（`v0.37.0`）**：[GitHub Releases](https://github.com/tyrchen/chime/releases/latest)

---

## 下载与安装（`v0.37.0`）

系统要求：**macOS 14.0（Sonoma）/ macOS 15（Sequoia）/ macOS 26（Tahoe）及以上**，搭载 **Apple Silicon（`M1` / `M2` / `M3` / `M4` / `M5`）** 的 Mac。

| 发布产物 | 下载直链 | 体积 | 说明 |
| :--- | :--- | ---: | :--- |
| **macOS 全功能安装包（`.pkg`）** | [**`Chime-v0.37.0-macos-arm64.pkg`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.pkg) | `152 MB` | 内置 **全栈零 MLX 原生 Metal 3.1 引擎（`11 MB` 零 C++ 主二进制）** + `v0.30.0` BI-12L SNLM + `EAGLE-1L` + 智能标点头 + `78 KB` 增量流式因果神经 VAD v2（兼容 `M1–M5` / `macOS 14.0+`）；安装至 `~/Library/Input Methods/Chime.app`，此后升级走 **`13.2 MB` 瘦身差分包**，**无需密码/指纹、静默完成且自动同步更新已安装模型** |
| **便携版应用包（`.zip`）** | [**`Chime-v0.37.0-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.zip) | `152 MB` | 解压后将 `Chime.app` 拖入 `~/Library/Input Methods/` 双击即可自动注册 |
| **瘦身增量应用包（自动更新）** | [**`Chime-app-v0.37.0-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.37.0/Chime-app-v0.37.0-macos-arm64.zip) | `13.2 MB` | 仅包含 App 二进制与资源，供内置更新器静默差分升级使用 |
| **双向语音润色引擎（`v0.28.4`）** | [**`chime-voice-edit-tagger-v0.28.4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.28.4/chime-voice-edit-tagger-v0.28.4.zip) | `74.4 MB` | 6 层双向 `Qwen3-0.6B` 51K 无损词表 4-bit 原生 Metal 3.1 编辑标注引擎，Pass 2 耗时 **`~4.3 ms`**、数学零幻觉/零截断；可在 **偏好设置 → 语音输入** 一键按需安装 |
| **统一润色 & 改写 LoRA（`v0.34.0`）** | [**`chime-rewrite-lora-qwen3-1.7b-r16-v14.zip`**](https://github.com/tyrchen/chime/releases/download/v0.34.0/chime-rewrite-lora-qwen3-1.7b-r16-v14.zip) | `15.3 MB` | Rank-16 `v14` 统一语音润色与选区改写 LoRA，挂载于单一常驻 `Qwen3-1.7B` 改写进程（支持 `[HISTORY]` 跨模态上下文与 `KEEP` 早退） |
| **标准版离线语音包（0.6B · 默认推荐）** | [**`chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip) | `456 MB` | 默认推荐：`Wave 15` 联合编解码 QAT（`a4e8d4-g64`），双语技术词偏置 + 自动 ITN 与句首重说回退、零静音回声；推荐在 **偏好设置 → 语音输入** 一键安装 |
| **Mac Pro 1.7B 语音包（可选）** | [**`chime-voice-pro-1.7b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-pro-1.7b-a4e8d4-g64.zip) | `807 MB` | Mac 大模型档：`Qwen3-ASR-1.7B` Joint QAT（`a4e8d4-g64`），`FLEURS 4.71%`、`ASCEND 5.79%`、`Deliver-75` **`75/75 (100%)`**；在 **偏好设置 → 语音输入** 一键切换 |
| **古诗词曲赋与古文卡带** | [**`classics-poetry.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/classics-poetry.imepack.zip) | `15 MB` | `266,816` 古典词条 + `231,593` 条全篇 `Tab` 续写链 + 12L SNLM 锚定 Rank-8 古文 LoRA（`4.14 MB`） |
| **开发者中英双语卡带** | [**`tech-developer.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/tech-developer.imepack.zip) | `3.8 MB` | 系统/AI/云原生中英术语 + 精确驼峰大小写 + 12L SNLM 锚定 Rank-8 技术 LoRA（`4.14 MB`） |
| **可选 `<500 MB` 超级 Tier-2** | [**`chime-tier2-bi16l-14b-e4l4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/chime-tier2-bi16l-14b-e4l4.zip) | `481 MB` | `Qwen3-14B-Base` 蒸馏 BI-16L 4-bit QAT（量化损仅 `0.0049 nats`），解压后在偏好设置指向该目录即可（5 分钟空闲自动卸载） |
| **SHA-256 校验清单** | [**`SHA256SUMS.txt`**](https://github.com/tyrchen/chime/releases/latest/download/SHA256SUMS.txt) | `1 KB` | 安装包、双向润色引擎、双档离线语音包、LoRA、卡带与 Tier-2 完整性哈希校验值 |

> **Apple 官方公证 + 零密码静默升级 + 双档模型自动同步（`v0.26.0`）**：
> - `.pkg` 与 `.zip` 均已通过 **Apple Developer ID 正式签名与 Apple Notary Service 公证装订**；内置零遥测自动更新器（双重校验 `SHA-256` 与 `Developer ID` 证书链，支持随时关闭）。
> - 安装后后续版本更新仅下载 **`16 MB` 瘦身 App 包**，免密静默完成且不中断已打开窗口；若用户已安装基础模型或离线语音模型且 `releases-manifest.json` 发布了新版本，升级后会在后台**自动静默校验并同步更新模型**，无需手工重新下载。

### 挂载 `.imepack` 领域扩展卡带（免重启热加载）

- **偏好设置一键在线安装（推荐）**：点击右上角菜单栏 `[中]` -> **偏好设置…** -> **词库与 AI**，直接点击 **「一键安装」** 或 **「更新」** 即可自动完成下载、`SHA-256` 校验与免重启热挂载（应用升级后已安装的官方卡带也会自动同步到对应 12L SNLM 版本）。
- **本地文件导入**：在偏好设置中点击 **导入词库或 `.imepack`…**，选择本地 `.imepack.zip` 或搜狗 `.scel` / Rime `.dict.yaml`。
- **命令行导入**：
  ```bash
  chime pack install ~/Downloads/classics-poetry.imepack.zip
  chime pack install ~/Downloads/tech-developer.imepack.zip
  chime pack list
  ```
  所有扩展包存放在 `~/Library/Application Support/Chime/packs/` 下，与常驻统一内存的同一份 `139.6 MB` BI-12L 基础模型共享权重，不重复占用内存。

---

## 核心特性

1. **BI-12L `SOUP-50 + SNLM` 蒸馏底座 + 原生 `EAGLE-1L` 灰字联想 & 智能标点（`v0.17.0` 全新突破）**：
   - 将 BI-18L 进一步剪枝为 **12 层**，结合 Born-Again 蒸馏 + `Qwen3-14B-Base` 在线蒸馏权重融合（`SOUP-50`）与 **Self-Normalizing LM Head (`SNLM`) 稀疏候选行收集**（跳过 36K 全词表投影与 `logsumexp`），体积从 `190.3 MB` 缩减至 **`139.6 MB`（`-26.6%`）**、Metal 推理提速 **`~30%`**（逐键 `p50 = 13.1 ms`），单模型盲测反涨 **`+1.48%` 达 `93.76%`**！
   - **零阻塞异步 `EAGLE-1L` 神经灰字 `Tab` 续写（`8.3 MB` 4-bit MLX）+ `SmartPunctHead` 智能标点提示（`1.1 MB` FP16）**：共享同一次 12L 隐状态，以最低优先级在后台预测高置信度后续词组（如 `周末有空的话我们一起 -> ⇥ 出去玩`）或句末/句中标点（如 `你明天下午有空吗 -> ⇥ ？`），内置防复读与“宁缺毋滥”置信度门控，按 `Tab` 一键上屏、继续打字瞬间抢占取消，偏好设置支持独立开关。
   - **`< 500 MB` 超级可选 Tier-2（`481 MB 14B-BI-16L` 4-bit QAT）**：直接从 `Qwen3-14B-Base` 蒸馏并完成 Group-64 4-bit QAT（量化差距仅 `0.0049 nats`），搭配校准默认参数（`margin = 2.2`, `alpha = 0.45`）仅触发 `14.8%` 即可在严格盲测达到 **`94.36%`**（`MRR 0.9543`、`dev_suite 96.26%`、`p50 = 93.4 ms`），且支持 **5 分钟空闲自动卸载**与跨窗口 RAM-only 实体记忆。
2. **原生 Swift 6 极致顺滑交互（v0.14.0 全面打磨）**：
   - **候选栏零跳动**：引入会话级垂直锚点与上下方向锁、紧凑单行等高布局，并在异步神经候选刷新时锁定窗口位置、关闭隐式 `CATransaction` 动画，彻底解决长句输入时候选栏上下乱跳问题。
   - **中英切换零重复浮窗**：使用 `deviceIndependentFlagsMask` 精确去重与 150 ms 防抖冷却，配合 `setMarkedText` 后的光标矩形有效性校验，根治 `Shift` 切换时 `中 / En` 徽章在屏幕两个位置重复闪现的问题；支持鼠标悬停高亮与四边多屏安全夹紧。
   - **清爽零冗余单行栏 + 离线 Emoji / 颜文字联想（v0.14.1 新增）**：紧凑横排候选栏仅保留极简 `⌄` 展开按钮；内置 100% 离线 Unicode Emoji 与颜文字联想（如 `笑哭 -> 😂`、`开心 -> 😄 / ヽ(✿ﾟ▽ﾟ)ノ`、`赞 -> 👍`，输入 `biaoqing` / `yanwenzi` 浏览全部），绝不抢占 `#1` 首选、不污染语言模型上文，偏好设置支持独立开关及「终端/IDE 静默」策略。
   - **全拼、双拼、简拼与四类盲打容错**：支持全拼、首字母简拼（`wsm -> 为什么`）、**小鹤 / 自然码 / 微软双拼**、零膨胀动态模糊音，以及邻键乱序（`shaungpin -> 双拼`）、QWERTY 邻键误触（`shuruga -> 输入法`）、连击重键剔除（`mohuyign -> 模糊音`）与跨音节吞音恢复（`chunuanhuakai -> 春暖花开`）。
3. **对齐主流输入法习惯的中英混输、双模式英文纠错与智能空格**：
   - **免切换同轨混输 + 可配置 `Shift` 内联切换**：既支持免切换同轨解码（`woshiyongmacoshegithub -> 我使用 macOS 和 GitHub`、`bangworeviewzhegepr -> 帮我 review 这个 PR`、大写开头直输英文），也支持左/右 `Shift` 切换内联英文模式（菜单栏实时显示 **`En`**）。
   - **双模式英文拼写自动纠错（退格键 `⌫` 一键撤回）**：零额外内存 `mmap` 二分探测覆盖中文混输与 `En` 直输模式（`reivew -> review`、`kubernets -> Kubernetes`、`definately -> definitely`），终端与驼峰标识符自动豁免。
   - **智能排版与标点**：支持中英文/数字前后自动加空格（默认开启可随时关闭）、`⌃.` 切换全半角标点（自动豁免 `3.14` 与 `12:30`）、自定义 `- / =` / `[ / ]` / `, / .` 翻页与 `; / '` 二三候选快选。
4. **零拷贝 `CHIMED02` 词库、全篇「一路 `Tab`」诗词续写与多 LoRA 卡带**：
   - `core.imedict` 内置 `400,000+` 无损瘦身核心中英词条（`19.7 MB`）与 16 字节有序 FNV-1a 续写哈希表，`< 0.8 ms` `mmap` 冷启动；支持唐诗宋词古文名篇逐句 `Tab` 续写、重首句消歧与防复读。
   - 原生纯 Rust 导入 **搜狗 `.scel`**、**百度 `.bdict`**、**Rime `.dict.yaml`**、**TSV** 与 **macOS 系统文本替换**，配合本地 `SQLite`（`WAL`）实时学习个人词频与退格负反馈。
   - **秩堆叠 Multi-LoRA 旁路 + 律绝对仗单纯形路由**：多个 12L SNLM 锚定 Rank-8 卡带（`4.14 MB`）预拼接为两次矩阵乘，按宿主应用 Bundle ID、文言虚词与五七言对仗韵律平滑调度。

---

## 整体架构与官方评测基准

```text
原始按键流 + 光标前 96 字滑动上下文 + 当前宿主应用 Bundle ID
                       │
                       ├────────────────────────────────────────────────┐
                       ▼                                                ▼
┌─────────────────────────────────────────────┐  ┌─────────────────────────────────────────────┐
│ 快路径 · 零拷贝双轨网格 (< 0.8 ms · 0 阻塞) │  │ 异步精排 · BI-12L SNLM Route A + 副头       │
│  • mmap CHIMED02 核心词图 (19.7 MB) + 卡带  │  │  • BI-12L SOUP-50 SNLM (139.6 MB, 36K 词表) │
│  • 模糊音代数 + 4 类错键容错 + SQLite 习惯  │  │  • 稀疏候选行收集 + 可选 481 MB BI-16L T2   │
│  • 按键瞬间即刻上屏候选，永不卡手           │  │  • EAGLE-1L 灰字 Tab (8.3 MB) + 智能标点    │
└──────────────────────┬──────────────────────┘  │  • 秩堆叠 12L SNLM-LoRA 动态路由            │
                       │                         └──────────────────────┬──────────────────────┘
                       └───────────────────────┬────────────────────────┘
                                               ▼
                        会话锚点锁定 & Swift 6 零跳动原生候选面板
```

### 跨版本端到端准确率演进（5 套官方基准 · 共 22,328 条用例）

> 严格遵守零数据泄露纪律：`test_holdout.tsv`（1,010 条）与 `test_holdout_10k.tsv`（10,000 条）为严格盲测集，全程从未查看单条内容，也未参与任何蒸馏、LoRA 微调或超参搜索。

| 版本与模型配置 | 模型体积 | `contextual_open` (60) | `dev_suite` (1,258) | 盲测 `test_holdout` (1,010) | `dev_suite_10k` (10,000) | 盲测 `test_holdout_10k` (10,000) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.10.0` · 6L `Qwen3-0.6B` Rerank (24K) | `64.2 MB` | — | `86.01%` | `70.89%` | — | — |
| `v0.12.2` · 8L `Qwen3-4B` 蒸馏 Rerank (36K) | `87.8 MB` | — | `89.51%` | `75.84%` | — | `66.45%` |
| `v0.13.0` · 8L `Qwen3-4B` 蒸馏 + Route A | `87.8 MB` | — | `91.49%` | `83.66%` | `77.00%` | `75.31%` |
| `v0.14.0` · 28L `Qwen3-14B` 蒸馏 + 4× 融合 Route A | `256.7 MB` | `93.33%` (`Hit@3 98.3%`) | `93.16%` (`Hit@5 97.9%`) | `90.00%` (`+6.34%`) | `81.34%` (`+4.34%`) | `79.70%` (`+4.39%`) |
| `v0.15.0` · BI-18L `e8_l4` 混合精度 + 贝叶斯双提案 Route A | `190.3 MB` (`-26%`) | `93.33%+` | `93.80%` (`Hit@5 98.4%`) | `90.59%` (`Hit@5 95.5%`) | `81.82%` (`Hit@5 91.5%`) | `80.93%` (`Hit@5 90.6%`) |
| `v0.15.5` · 无损 `RouteABeamCache` + 解码器深挖 + 双拼省韵 | `190.3 MB` | `95.0%+` | `95.31%` (`Hit@5 98.9%`) | `92.28%` (`Hit@5 96.3%`) | — | `81.55%` (`Hit@5 91.1%`) |
| `v0.16.0` · + 可选本地 Two-Tier `Qwen3-4B 4-bit`（门控 18.7%） | `190.3 MB` (+2.27 GB) | `96.7%+` | `95.63%` (`Hit@5 98.9%`) | `94.36%` (`p50 147 ms`) | — | `84.58%` (`Hit@5 91.05%`) |
| `v0.17.0` · BI-12L `SOUP-50 + SNLM` 纯单模型 | `139.6 MB` (`-26.6%`) | `95.0%+` | `95.31%` (`Hit@5 99.1%`) | `93.76%` (`+1.48%`, `p50 91.9 ms`) | — | `82.07%` (`Hit@5 91.25%`, `p50 90.5 ms`) |
| `v0.17.0` · + 可选 `<500 MB` `14B-BI-16L` Tier-2（门控 14.8%） | `139.6 MB` (+481 MB) | `96.7%+` | `96.26%` (`MRR 0.976`) | `94.36%` (`MRR 0.9543`, `p50 93.4 ms`) | — | — |
| **`v0.18.0–v0.22.0` · 动态个人实体 + Route-A 混合简拼 + 混输纠错 + `.chimesync` 跨端同步（纯单模型）** | **`139.6 MB`** | **`95.0%+`** | **`95.31%`** (`MRR 0.9707`) | **`94.06%`** (**`MRR 0.9530`**, `code_switch +5.08%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.18.0–v0.22.0` · + 可选 `<500 MB` `14B-BI-16L` Tier-2（门控 14.5%）** | **`139.6 MB` (+481 MB)** | **`96.7%+`** | **`96.10%`** (`MRR 0.9746`) | **`94.55%`** (`MRR 0.9560`) | — | — |
| **`v0.35.0` · `v0.30.0` BI-12L + 融合权重校准 + Shared Prefix KV + 多音字先验（MLX）** | **`139.6 MB`** | **`95.0%+`** | **`95.47%`** (`MRR 0.9711`) | **`95.54%`** (`p50 88.0 ms`, `polyphone 100%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.36.0–v0.37.0` · 全栈零 MLX 原生 Metal 3.1（键盘 + 语音 + 改写 + Tier-2 · 0 C++ 依赖）** | **`139.6 MB`** | **`95.0%+`** | **`95.31%`** (**`p50 40.7 ms`**) | **`95.35%`** (**`p50 67.5 ms`**, **`-89.7%` CPU**) | — | **`82.07%`** (`Hit@5 91.25%`) |

### `v0.37.0` 全栈零 MLX 原生 Metal 3.1 vs `v0.35.0` MLX 实测对比（Apple M5 Pro 本机）

| 评测维度 | `v0.35.0` MLX 基线 | `v0.37.0` 全栈零 MLX Metal 3.1 | 改善幅度 |
| :--- | ---: | ---: | :--- |
| **盲测 `test_holdout` (1,010 条, `beam=6`) Acc@1 / Hit@3** | `95.25% / 97.23%` | **`95.35% / 97.43%`** | **`+0.10% / +0.20%`**（`MRR 0.9627 → 0.9640`） |
| **盲测 `test_holdout` 延迟 `p50 / p95 / p99`** | `83.8 / 302.2 / 383.8 ms` | **`67.5 / 226.3 / 264.1 ms`** | **`-19.4% / -25.1% / -31.2%`**（`dev_suite p50 40.7 ms`） |
| **活跃峰值物理内存（`phys_footprint`）** | `486.7 MiB` | **`306.3 MiB`** | **`-180.4 MiB (-37.1%)`** |
| **总 CPU 耗时（user+sys）与退休指令数** | `104.77 s` / `1,317.7B` | **`10.75 s` / `121.9B`** | **`-89.7% (9.75× 降耗)` / `10.81×` 更少指令** |
| **`Chime.app` 主二进制 / 瘦身更新包 / `mlx.metallib`** | `28 MB` / `18.2 MB` / `1.4 MB` | **`11 MB` / `13.2 MB` / `0 B`** | **主二进制 `-61%`、零 `libc++` 依赖、全量构建提速 `~6.7×`** |
| **离线语音（`Pro 1.7B` + 流式 VAD + Pass 2 `SPEC_K=7`）** | VAD `25 ms` · P1 `229 ms` · P2 `173 ms` | **VAD `0.05 ms` · P1 `47–119 ms` · P2 `93–152 ms`** | **VAD `300×+`、语音全链路提速 `2–3×`（100% 数学无损）** |

### 离线双语语音 ASR & Chime Deliver Protocol v1 演进（`v0.19.0 → v0.37.0` · Wave 5 → Wave 15 / Pro 1.7B + 全栈零 MLX）

| 版本与模型配置（120K 词表 `Qwen3-ASR`） | 模型体积 | `FLEURS` CER ↓ | `ASCEND` 实声混说 ↓ | 技术词有偏置 CER / 召回 | `Deliver-75` (`Act` / `FR` / `Sil`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base · 原始 `Qwen3-ASR-0.6B` PTQ (`a4e8d4`) | `470 MB` | `5.11%` | — | — | — |
| `v0.19.0` · Wave 6 Anti-Echo QAT (`a4e8d4`) | `470 MB` | `4.81%` | — | `4.03%` / `85.3%` | `11.89%` (`74/75` · `1/18` · `0/10`) |
| `v0.19.5` · Wave 7 `Act-4×` QAT (`a4e8d4`) | `470 MB` | `4.65%` | — | `4.50%` / `85.3%` | `8.53%` (`75/75` · `0/18` · `0/10`) |
| `v0.20.0` · Wave 8 TechAudio QAT (`a8e8d4`) | `559 MB` | `4.50%` | — | `2.48%` / `96.0%` | `7.63%` (`75/75` · `0/18` · `0/10`) |
| Wave 9 · 联合编解码 QAT (`a4e8d4` / `a8e8d4`，量化差缩小 `12×`) | `470 / 559 MB` | `4.79% / 4.86%` | — | `1.32%` / **`100%`** | `7.78%` (`75/75` · `0/18` · `0/10`) |
| `v0.21.0` · Wave 10 联合编解码 QAT + Modes H–M2 (`a8e8d4`) | `486 MB` | `4.81%` | — | **`0.85%` / `98.7%`** | `8.48%` (`74/75` · `0/18` · `0/10`) |
| **`v0.22.0` · Wave 15 标准版 `0.6B`（Pro-1.7B 蒸馏 + Joint QAT `a4e8d4`）** | **`460 MB (.zip)`** | **`5.30%`** | **`8.10%`** (`-2.1×`) | `W12-Grad 23/24` | **`5.58%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.22.0` · Mac Pro 旗舰版 `1.7B`（S2 Joint QAT `a4e8d4`）** | **`853 MB (.zip)`** | **`4.71%`** | **`5.79%`** (`-3.0×`) | `W12-Grad 24/24` | **`5.04%`** (**`75/75`** · **`0/18`** · **`0/10`**) |

- **`v0.22.0` 实测亮点（Apple Silicon Metal 纯 Rust）**：
  - **双档离线语音自由切换（460 MB 标准版 vs 853 MB Mac Pro 旗舰版）**：在「偏好设置 → 语音输入」中支持一键切换两档模型；`Wave 15 0.6B` 经 `Pro 1.7B` 教师知识蒸馏后比 `v0.21` 体积缩小 `90 MB`（`550 → 460 MB`），同时真实人声中英混说（`ASCEND`）CER 从 `17.22%` 暴降 **2.1×** 至 **`8.10%`**、`Deliver-75` 达 **`75/75 (100%)`**、`Deliver CER` 降至 **`5.58%`**；Mac 旗舰 **`Pro 1.7B`** 进一步压至 `FLEURS 4.71%`、`ASCEND 5.79%`、`Deliver CER 5.04%`（`24/24` 毕业测试满分）。
  - **`.chimesync` AirDrop 跨设备个人词库同步**：一键导出/导入本地 `SQLite` 个人习惯、二元组、应用亲和度与负反馈快照，通过 AirDrop 无网离线同步 Mac 词库到 iPhone Chime App，幂等合并、零云端上传。
  - **键盘拼音持续保持 94%+ 盲测标杆**：纯 `139.6 MB` 单模型盲测 **`94.06%`**（`MRR 0.9530`），叠加 `481 MB 14B-BI-16L` Tier-2 达 **`94.55%`**（`MRR 0.9560`），并通过键盘退格改字自动回灌语音个人实体记忆（跨模态闭环学习）。

---

## 训练只属于本机的私有文风 `.imepack` 卡带

你可以用自己过去的 Markdown 博客或笔记，**100% 在本机 Apple Silicon GPU（`mps`）上断网微调**出专属的 12L SNLM 锚定 Rank-8 私有文风卡带（`private_pack: true`），全程零数据出本机：

```bash
# 1. 在本地扫描并清洗历史 Markdown 文章（自动剔除链接、邮箱、API Key、代码块与 Frontmatter）
uv run --python 3.12 --no-project --with jieba --with pypinyin \
  python tools/prepare_pack_corpora.py \
  --personal-posts ~/Notes/essays \
  --private-out /tmp/chime_private_personal

# 2. 直接在本机 Apple Silicon Metal 上基于 BI-12L SNLM 流形训练 4.14 MB Rank-8 LoRA
uv run --python 3.12 --no-project --with torch --with safetensors --with transformers \
  --with datasets --with huggingface_hub --with mlx --with numpy \
  python tools/colab_train_loras.py \
  --q4-model-dir dist/base_neural \
  --vocab dist/base_neural/vocab.json \
  --private-txt /tmp/chime_private_personal/personal_lora_corpus.txt \
  --private-out-lora /tmp/chime_private_personal/personal_lora.safetensors \
  --steps 320

# 3. 打包并安装至 ~/Library/Application Support/Chime/packs/，随后清理临时目录
cargo run --release -p chime-cli -- pack build /tmp/chime_private_personal/personal-style.imepack \
  --id personal-style \
  --name "个人文风私有包" \
  --routing always \
  --lora-scale 0.75 \
  --private \
  --tsv /tmp/chime_private_personal/personal_lexicon.tsv \
  --ngrams /tmp/chime_private_personal/personal_ngrams.tsv \
  --lora /tmp/chime_private_personal/personal_lora.safetensors

cargo run --release -p chime-cli -- pack install /tmp/chime_private_personal/personal-style.imepack
rm -rf /tmp/chime_private_personal
```

---

## 仓库目录结构与从源码构建

| 目录 | 模块职责 |
| :--- | :--- |
| `crates/phonetics` | 汉语拼音音节代数、小鹤/自然码/微软双拼、动态模糊音、四类错键算子与中英混输音系判定 |
| `crates/lexicon` | 零拷贝 `mmap` `CHIMED02` 二进制词典、$O(\log C)$ FNV-1a 诗词续写表、第三方词库导入与 `SQLite`（`WAL`）个人习惯库 |
| `crates/decoder` | 双轨束搜索网格解码器、概率空间分离、上下文诗词续写晋升与防抖冻结窗口 |
| `crates/metal` | **全栈零 MLX 原生 Apple Metal 3.1 运行时**（AOT `.metallib`，统一承载键盘 `BI-12L` / `Multi-LoRA` / `EAGLE-1L` / `SmartPunct`、可选 `Tier-2`、`BidirEditTagger`、`Qwen3-1.7B` 改写与 `Qwen3-ASR` 语音引擎，零 `libc++` 依赖） |
| `crates/neural` | 原生 Metal 3.1 BI-12L `SNLM` `Qwen3` 引擎、Shared Prefix KV 束搜索、`EAGLE-1L` 神经灰字续写头、`SmartPunctHead`、可选 `14B-BI-16L` Tier-2 与秩堆叠多 LoRA |
| `crates/rewrite` | 独立 `--rewrite-worker` 进程，作为唯一常驻 `Qwen3-1.7B-Instruct` 4-bit 宿主统一服务选区语音改写与语音 Pass 2 润色（支持优先级抢占与空闲自动退出） |
| `crates/voice` | 100% 离线 `Qwen3-ASR` 双语语音引擎（`HotwordBiasTrie` 词表偏置、log-prob 置信门控、`BidirEditTagger`、滞回 VAD Min-Cut、终身 Phonetic RAG 与安全护栏模块 `worker_guards`） |
| `crates/core` | 32 槽位 LRU 会话状态机、异步 Route A（`route_a.rs`）与推送唤醒调度器、TOML 可加载调优参数、运行时计数器、跨窗口实体记忆与 `.imepack` v2 卡带管理 |
| `crates/ffi` | 无状态窄 C ABI 接口层，衔接 Rust 核心与 Swift 6 宿主 |
| `apps/cli` | `chime` 命令行工具集（`decode`、`dict-build-base`、`dict-compile`、`pack`、`corpus-export`、`eval` 与全套 `bench` 评测） |
| `macos/` | Swift 6 `@MainActor` 原生 `InputMethodKit` 应用包（`Chime.app`）、会话锚定候选栏、`5×5` 网格、零遥测自动更新器与偏好设置窗口 |
| `tools/` | `BI-12L` / `BI-16L` 蒸馏与 QAT（`train_tier1_bi12l.py`、`train_tier2_bi12l.py`）、`EAGLE-1L` & 智能标点训练、12L SNLM-LoRA 训练（`colab_train_loras.py`）与 MLX 量化工具 |
| `paper/` | Typst 学术论文源码（`chime-paper.typ`、`figures.typ`）、可复现实验结果及 arXiv LaTeX 投稿包（`paper/arxiv/`） |
| `site/` | GitHub Pages 静态落地页、交互式诗词 `Tab` 续写演示、官方基准面板与 `.imepack` 下载中心 |

```bash
# 代码格式检查、严格 Clippy Pedantic 静态分析（零告警）及全套单元/文档测试
make fmt && make lint && make test

# 运行端到端准确率与 Metal GPU 延迟基准评测
make bench-dev
make bench-test

# 从源码编译、签名并安装至 ~/Library/Input Methods/Chime.app
make install-macos

# 构建 .pkg 安装器、.zip 归档、公开 12L .imepack.zip 卡带与 SHA256SUMS.txt
make release-artifacts

# 编译 Typst 学术论文 PDF 与 arXiv pdflatex 源码包
make paper-arxiv
```

---

## 隐私与安全设计

- **彻底零按键联网**：日常输入过程零网络请求、零设备指纹、零遥测 SDK；你的每一次按键、个人高频词与 `.imepack` 权重严格只留在你的 Mac 本地磁盘中。（可选的自动更新检查默认每 24 小时仅只读拉取静态 `releases-manifest.json`，可在偏好设置随时一键关闭。）
- **硬件级安全输入旁路**：每次按键自动检查 macOS `IsSecureEventInputEnabled()`，一旦焦点进入系统密码框、终端 `sudo`/SSH 口令提示或 1Password/钥匙串弹窗，立即原样放行并停止记录上下文。
- **内存安全边界**：全部纯逻辑 Rust Crate（`phonetics`、`decoder`、`neural`、`core`、`cli`）开启 `#![forbid(unsafe_code)]`，仅在只读词典 `mmap` 映射与极薄的 C FFI 边界保留最小受控封装。

---

## 引用（Citation）

如果 Chime 的拼音约束端侧神经解码、流形/柔和 KL 蒸馏或秩堆叠多 LoRA `.imepack` 架构对你的研究或工程有所帮助，欢迎引用：

```bibtex
@article{chen2026chime,
  title   = {Chime: Sub-3ms On-Device Neural Pinyin Input via Manifold-Aligned Distillation and Rank-Stacked Multi-LoRA Cartridges},
  author  = {Chen, Tian},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/tyrchen/chime}
}
```

## 开源许可（License）

本项目采用 `MIT OR Apache-2.0` 双重开源许可（见 [LICENSE-MIT](LICENSE-MIT) 与 [LICENSE-APACHE](LICENSE-APACHE)）。第三方开源词库署名详见 [NOTICE](NOTICE)。
