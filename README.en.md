# Chime (Chime 拼音)

<p>
  <a href="README.md">简体中文</a> · <strong>English</strong> · <a href="https://tyrchen.github.io/chime/">Website &amp; Live Demo</a> · <a href="https://tyrchen.github.io/chime/chime-paper.pdf">Paper (PDF)</a> · <a href="https://github.com/tyrchen/chime/releases/latest">Releases</a>
</p>

[![Release](https://img.shields.io/github/v/release/tyrchen/chime?label=Release&color=0f4c5c)](https://github.com/tyrchen/chime/releases/latest)
[![Platform](https://img.shields.io/badge/macOS-14%2B%20Apple%20Silicon-111827)](https://tyrchen.github.io/chime/)
[![Network](https://img.shields.io/badge/Network%20%26%20Telemetry-0%20Bytes%20(100%25%20Offline)-047857)](#privacy--security)
[![Paper](https://img.shields.io/badge/Paper-PDF%20Preprint-be123c)](https://tyrchen.github.io/chime/chime-paper.pdf)
[![License](https://img.shields.io/badge/License-MIT%20OR%20Apache--2.0-blue.svg)](LICENSE-MIT)

**Chime** is a 100% offline, zero-telemetry neural Chinese Pinyin IME and offline bilingual voice dictation engine for **macOS 14+ on Apple Silicon**, written in **Rust**, **MLX Metal**, and **Swift 6**.

In **`v0.35.0`** (completing all RFC-64 real-distribution accuracy, memory, and responsiveness upgrades), Chime advances its on-device neural Pinyin, offline bilingual voice, and local polish architecture:
- **Neural Pinyin Engine · Real-Distribution Calibration & Zero-Poll Push Wakeup**: Powered by the **`139.6 MB` BI-12L `SOUP-50 + SNLM`** backbone (`v0.30.0`), adds **learned log-linear fusion weights** calibrated on real personal typing (`standalone 1–2 char +4.36%`, overall personal replay **`86.20%` Top-1 / `96.70%` Hit@5**), **Shared Prefix KV** beam search, and polyphone reading priors — reaching **`95.47%`** on `dev_suite` and **`95.54%`** on blind `test_holdout` (`p50 = 88.0 ms`, `polyphone_context 100%`). Fixes burst-typing result delivery (engine-level `85 ms/key` Committed Top-1 **`55.00% → 90.00%`**, Stage-1 placeholder commits `66.67% → 11.67%`), replaces fixed UI polling with GPU push wakeup callbacks, batches per-commit `SQLite` WAL writes into one transaction, and retains exhaustive single-char paging, 6 Light/Dark themes, `EAGLE-1L` Ghost Tab, and `.chimesync` AirDrop sync.
- **Dual-Tier Offline Bilingual Voice + Single `1.7B` Owner + `78 KB` Causal Neural VAD v2**: Switch between `v0.23.0` Standard `0.6B` (`456 MB`) and `Mac Pro 1.7B` (`807 MB`) acoustic packs, paired with `v0.28.4` `BidirEditTagger` (`74.4 MB`), `v0.34.0` `rewrite_lora` (`15.3 MB`) hosted exclusively on the single resident `Qwen3-1.7B` rewrite worker (eliminating ~1.2 GB duplicate model residency — peak multi-process RSS drops to **`1.72 GiB`** and returns to **`~159 MiB`** after 150s idle), `HotwordBiasTrie` logit biasing, true log-prob high-confidence Pass-2 gating, stateful `AVAudioConverter` resampling, and a `180 ms` tail-speech protection post-roll.

- **Website & Interactive Live Demo**: [https://tyrchen.github.io/chime/](https://tyrchen.github.io/chime/)
- **Research Paper (PDF)**: [*Chime: High-Accuracy On-Device Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing 12-Layer Distillation, and Sub-500 MB Two-Tier Reranking*](https://tyrchen.github.io/chime/chime-paper.pdf) ([Typst sources in `paper/`](paper/))
- **Latest macOS Installer, Edit-Tagger, Dual Voice Packs & Cartridges (`v0.35.0`)**: [GitHub Releases](https://github.com/tyrchen/chime/releases/latest)

---

## Download & Installation (`v0.35.0`)

Requires **macOS 14.0 (Sonoma) / macOS 15 (Sequoia) / macOS 26 (Tahoe) or newer** on **Apple Silicon (`M1` / `M2` / `M3` / `M4` / `M5`)**.

| Artifact | Direct Download | Size | Notes |
| :--- | :--- | ---: | :--- |
| **macOS Full Installer (`.pkg`)** | [**`Chime-v0.35.0-macos-arm64.pkg`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.pkg) | `157 MB` | Bundles `v0.30.0` BI-12L SNLM + `EAGLE-1L` + SmartPunct + `78 KB` Causal Neural VAD v2 (`macOS 14.0+` compatible Metal library); installs to `~/Library/Input Methods/Chime.app` for **passwordless `18.0 MB` slim future updates and automatic model syncing** |
| **Portable App Bundle (`.zip`)** | [**`Chime-v0.35.0-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/latest/download/Chime-macos-arm64.zip) | `157 MB` | Unzip, drag `Chime.app` into `~/Library/Input Methods/`, and open once |
| **Slim App Auto-Update Bundle** | [**`Chime-app-v0.35.0-macos-arm64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.35.0/Chime-app-v0.35.0-macos-arm64.zip) | `18.0 MB` | App binary & resources only, used by the built-in silent updater |
| **Bidirectional Voice Edit-Tagger (`v0.28.4`)** | [**`chime-voice-edit-tagger-v0.28.4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.28.4/chime-voice-edit-tagger-v0.28.4.zip) | `74.4 MB` | 6-layer bidirectional `Qwen3-0.6B` 51K lossless-vocab `BF16 + 4-bit MLX` Pass 2 tagger (`2–5 ms`, mathematically zero hallucination/truncation); 1-click install in **Settings → Voice Input** |
| **Unified Polish & Rewrite LoRA (`v0.34.0`)** | [**`chime-rewrite-lora-qwen3-1.7b-r16-v14.zip`**](https://github.com/tyrchen/chime/releases/download/v0.34.0/chime-rewrite-lora-qwen3-1.7b-r16-v14.zip) | `15.3 MB` | Rank-16 `v14` unified voice polish & selected-text rewrite LoRA mounted on the single resident `Qwen3-1.7B` rewrite worker |
| **Standard Voice Pack (`0.6B`, Default)** | [**`chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-qwen3-asr-0.6b-a4e8d4-g64.zip) | `456 MB` | Default tier: `Wave 15` Joint QAT (`a4e8d4-g64`), bilingual tech biasing, ITN & false-start rollback, `0/10` silence echo; 1-click install in **Settings → Voice Input** |
| **Mac Pro Voice Pack (`1.7B`, Optional)** | [**`chime-voice-pro-1.7b-a4e8d4-g64.zip`**](https://github.com/tyrchen/chime/releases/download/v0.23.0/chime-voice-pro-1.7b-a4e8d4-g64.zip) | `807 MB` | Mac large tier: `Qwen3-ASR-1.7B` Joint QAT (`a4e8d4-g64`), **`4.71%`** `FLEURS`, **`5.79%`** `ASCEND`, **`75/75 (100%)`** `Deliver-75`; 1-click toggle in **Settings → Voice Input** |
| **Classical Poetry & Guwen Pack** | [**`classics-poetry.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/classics-poetry.imepack.zip) | `15 MB` | `266,816` classical entries + `231,593` `Tab` chains + 12L SNLM-anchored Rank-8 LoRA (`4.14 MB`) |
| **Developer Bilingual Pack** | [**`tech-developer.imepack.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/tech-developer.imepack.zip) | `3.8 MB` | Systems/AI/Cloud bilingual lexicon + exact casing + 12L SNLM-anchored Rank-8 LoRA (`4.14 MB`) |
| **Optional `< 500 MB` Tier-2** | [**`chime-tier2-bi16l-14b-e4l4.zip`**](https://github.com/tyrchen/chime/releases/download/v0.17.1/chime-tier2-bi16l-14b-e4l4.zip) | `481 MB` | `Qwen3-14B-Base` distilled BI-16L 4-bit QAT (`0.0049 nats` quant gap), auto-unloads after 5 min idle |
| **SHA-256 Checksums** | [**`SHA256SUMS.txt`**](https://github.com/tyrchen/chime/releases/latest/download/SHA256SUMS.txt) | `1 KB` | Release integrity checksums across installers, edit-tagger, LoRA, dual voice packs, cartridges, and Tier-2 |

> **Apple Notarized + Passwordless Slim Upgrades + Dual-Tier Automatic Model Sync (`v0.26.0`)**:
> - Both `.pkg` and `.zip` are signed with **Apple Developer ID (Hardened Runtime + Secure Timestamp), notarized by Apple Notary Service, and offline-stapled**, paired with a built-in zero-telemetry updater (`SHA-256` + `Developer ID` verification, toggleable in Settings).
> - Subsequent upgrades download only a **`16 MB` slim app bundle** silently without password prompts; if newer base or voice model versions are published in `releases-manifest.json`, already-installed models are **automatically SHA-256 verified and updated in the background**.

### Installing `.imepack` Cartridges

You can hot-mount `.imepack` cartridges with **zero restart**:
- **1-Click Built-In Store (Recommended)**: Click `[中]` in the macOS menu bar -> **Settings (`偏好设置…`)** -> **Lexicon & AI (`词库与 AI`)**, and click **Install / Update** next to `classics-poetry` or `tech-developer`.
- **Local File Import**: Click **Import Dictionary or `.imepack`…** in Settings to import local `.imepack.zip`, `.scel`, or `.dict.yaml` files.
- **Via CLI**:
  ```bash
  chime pack install ~/Downloads/classics-poetry.imepack.zip
  chime pack install ~/Downloads/tech-developer.imepack.zip
  chime pack list
  ```
  Cartridges live in `~/Library/Application Support/Chime/packs/` and share the single `139.6 MB` BI-12L base model in Unified Memory.

---

## Key Capabilities

1. **BI-12L `SOUP-50 + SNLM` Distilled Backbone + Native `EAGLE-1L` Ghost Tab & Smart Punctuation (`v0.17.0`)**:
   - Pruned to **12 layers** via Born-Again + online `Qwen3-14B-Base` distillation model soup (`SOUP-50`) and native **Self-Normalizing LM Head (`SNLM`)** sparse candidate gathering (skipping full 36K `lm_head` matmul + `logsumexp`), cutting base size `-26.6%` (`190.3 MB → 139.6 MB`) and Metal latency `~30%` (`13.1 ms/keystroke p50`) while lifting solo blind holdout `+1.48%` to **`93.76%`**!
   - **Zero-Latency Async `EAGLE-1L` Ghost Tab (`8.3 MB` 4-bit) + `SmartPunctHead` (`1.1 MB` FP16)**: Shares the same 12L hidden state at lowest worker priority (preempted instantly on new keystrokes) with calibrated confidence & anti-repetition gating to surface crisp post-commit phrase continuations (`周末有空的话我们一起 -> ⇥ 出去玩`) and punctuation (`你明天下午有空吗 -> ⇥ ？`) via `Tab`, independently toggleable in Settings.
   - **Compact `< 500 MB` Optional Tier-2 (`481 MB 14B-BI-16L` 4-bit QAT)**: Distilled directly from `Qwen3-14B-Base` with Group-64 4-bit QAT (`0.0049 nats` gap) and calibrated defaults (`margin = 2.2`, `alpha = 0.45`, `14.8%` escalation), matching `2.27 GB 4B` at **`94.36%`** blind holdout (**`MRR 0.9543`**, **`96.26%` Dev**, `p50 93.4 ms`) with 5-min idle auto-unload and cross-window RAM-only entity memory.
2. **Zero-Jitter Swift 6 Native UX (`v0.14.0` Overhaul)**:
   - **Rock-Solid Candidate Bar**: Composition-session vertical anchor & above/below orientation lock, constant compact row height, disabled implicit `CATransaction` animations, and position preservation during async neural refreshes completely eliminate vertical panel jumping.
   - **Zero Duplicate `Shift` Toasts**: `deviceIndependentFlagsMask` deduplication + `150 ms` toggle cooldown + post-`setMarkedText` validated caret geometry ensure the `中 / En` indicator appears once at the true caret; includes hover highlights and 4-edge multi-monitor clamping.
   - **Minimal Compact Bar + Offline Emoji & Kaomoji (`v0.14.1`)**: Decluttered compact bar keeps only a clean `⌄` expand control; 100% offline Unicode Emoji & Kaomoji suggestions (`笑哭 -> 😂`, `开心 -> 😄 / ヽ(✿ﾟ▽ﾟ)ノ`, browse via `biaoqing` / `yanwenzi`) work across all schemes, never steal `#1` or pollute LM context, and offer independent Preferences toggles (including optional IDE quiet mode).
   - **Full Pinyin, Shuangpin, Skeletons & 4-Operator Motor-Slip Recovery**: Full Pinyin, initial abbreviations (`wsm -> 为什么`), **Xiaohe / Ziranma / Microsoft Shuangpin**, zero-bloat algebraic fuzzy Pinyin, and 4 single-step error operators (adjacent swap `shaungpin -> 双拼`, QWERTY neighbor `shuruga -> 输入法`, key repeat `mohuyign -> 模糊音`, geminate boundary elision `chunuanhuakai -> 春暖花开`).
3. **Mainstream IME Ergonomics, Dual-Mode English Auto-Correction & Auto-Spacing**:
   - **Modeless Code-Switching + Configurable Inline `Shift` Mode**: Seamless mixed decoding (`woshiyongmacoshegithub -> 我使用 macOS 和 GitHub`, `bangworeviewzhegepr -> 帮我 review 这个 PR`, leading-uppercase English) plus Sogou/Doubao-compatible Left/Right `Shift` English toggling (`En` menu bar indicator).
   - **Dual-Mode English Spelling Auto-Correction (1-Key `Backspace` Undo)**: Zero-RAM `mmap` binary-search recovery across Chinese mixed mode and inline `En` mode (`reivew -> review`, `kubernets -> Kubernetes`, `definately -> definitely`), exempting terminals and camelCase identifiers.
   - **Smart Spacing & Punctuation**: Configurable Chinese↔English/number auto-spacing, `⌃.` full/half-width punctuation with decimal (`3.14`) and time (`12:30`) exemptions, customizable `- / =`, `[ / ]`, `, / .` paging, and `; / '` 2nd/3rd candidate quick-select.
4. **Zero-Copy `CHIMED02` Lexicon, Full-Poem `Tab` Chaining & Multi-LoRA Cartridges**:
   - `400,000+` lossless-slimmed core entries (`19.7 MB`) + sorted 16-byte FNV-1a continuation table mapped via `mmap` in `< 0.8 ms`, enabling stateful `Tab` verse chaining across classical poetry and prose with anti-repeat disambiguation.
   - Native pure-Rust importers for **Sogou `.scel`**, **Baidu `.bdict`**, **Rime `.dict.yaml`**, **TSV**, and **macOS Text Replacements**, backed by `SQLite` (`WAL`) online habit learning.
   - **Rank-Stacked Multi-LoRA + Couplet-Aware Simplex Router**: Dynamically gates 12L SNLM-anchored Rank-8 FP16 LoRAs (`4.14 MB` each) by host app Bundle ID, lexical cues, and regulated-verse cadence.

---

## Architecture & Official Benchmarks

```text
Keystrokes + Sliding 96-Char Context + Host Bundle ID
                       │
                       ├────────────────────────────────────────────────┐
                       ▼                                                ▼
┌─────────────────────────────────────────────┐  ┌─────────────────────────────────────────────┐
│ Fast Path · Zero-Copy Lattice (< 0.8 ms)    │  │ Async Route A · BI-12L SNLM + Sidecar Heads │
│  • mmap CHIMED02 core (19.7 MB) + packs     │  │  • BI-12L SOUP-50 SNLM (139.6 MB, 36K)      │
│  • Fuzzy algebra + 4-op typo + SQLite store │  │  • Sparse SNLM Gather + Optional 481MB T2   │
│  • Instant non-blocking keystroke feedback  │  │  • EAGLE-1L Ghost Tab (8.3MB) + SmartPunct  │
└──────────────────────┬──────────────────────┘  │  • Rank-Stacked 12L SNLM-LoRA Routing       │
                       │                         └──────────────────────┬──────────────────────┘
                       └───────────────────────┬────────────────────────┘
                                               ▼
                     Session-Anchored Zero-Jitter Swift 6 IMK Panel
```

### Measured End-to-End Accuracy Progression (5 Official Suites · 22,328 Prompts)

> Strict zero-leakage protocol: `test_holdout.tsv` (1,010 cases) and `test_holdout_10k.tsv` (10,000 open-domain sentences) are strictly blind holdouts — individual rows have never been inspected or used in training or hyperparameter tuning.

| Release & Architecture | Model Size | `contextual_open` (60) | `dev_suite` (1,258) | Blind `test_holdout` (1,010) | `dev_suite_10k` (10,000) | Blind `test_holdout_10k` (10,000) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `v0.10.0` · 6L `Qwen3-0.6B` Rerank (24K) | `64.2 MB` | — | `86.01%` | `70.89%` | — | — |
| `v0.12.2` · 8L `Qwen3-4B` Distill Rerank (36K) | `87.8 MB` | — | `89.51%` | `75.84%` | — | `66.45%` |
| `v0.13.0` · 8L `Qwen3-4B` Distill + Route A | `87.8 MB` | — | `91.49%` | `83.66%` | `77.00%` | `75.31%` |
| `v0.14.0` · 28L `Qwen3-14B` Distill + 4× Fused Route A | `256.7 MB` | `93.33%` (`Hit@3 98.3%`) | `93.16%` (`Hit@5 97.9%`) | `90.00%` (`+6.34%`) | `81.34%` (`+4.34%`) | `79.70%` (`+4.39%`) |
| `v0.15.0` · BI-18L `e8_l4` Mixed-Precision + Dual-Proposal Route A | `190.3 MB` (`-26%`) | `93.33%+` | `93.80%` (`Hit@5 98.4%`) | `90.59%` (`Hit@5 95.5%`) | `81.82%` (`Hit@5 91.5%`) | `80.93%` (`Hit@5 90.6%`) |
| `v0.15.5` · Lossless `RouteABeamCache` + Shuangpin Omission | `190.3 MB` | `95.0%+` | `95.31%` (`Hit@5 98.9%`) | `92.28%` (`Hit@5 96.3%`) | — | `81.55%` (`Hit@5 91.1%`) |
| `v0.16.0` · + Optional Two-Tier `Qwen3-4B 4-bit` (18.7% gated) | `190.3 MB` (+2.27 GB) | `96.7%+` | `95.63%` (`Hit@5 98.9%`) | `94.36%` (`p50 147 ms`) | — | `84.58%` (`Hit@5 91.05%`) |
| `v0.17.0` · BI-12L `SOUP-50 + SNLM` Solo Tier-1 | `139.6 MB` (`-26.6%`) | `95.0%+` | `95.31%` (`Hit@5 99.1%`) | `93.76%` (`+1.48%`, `p50 91.9 ms`) | — | `82.07%` (`Hit@5 91.25%`, `p50 90.5 ms`) |
| `v0.17.0` · + Optional `<500 MB` `14B-BI-16L` Tier-2 (14.8%) | `139.6 MB` (+481 MB) | `96.7%+` | `96.26%` (`MRR 0.976`) | `94.36%` (`MRR 0.9543`, `p50 93.4 ms`) | — | — |
| **`v0.18.0–v0.22.0` · Dynamic Entities + Route-A Mixed Jianpin + `.chimesync` Sync (Solo)** | **`139.6 MB`** | **`95.0%+`** | **`95.31%`** (`MRR 0.9707`) | **`94.06%`** (**`MRR 0.9530`**, `code_switch +5.08%`) | — | **`82.07%`** (`Hit@5 91.25%`) |
| **`v0.18.0–v0.22.0` · + Optional `<500 MB` `14B-BI-16L` Tier-2 (14.5%)** | **`139.6 MB` (+481 MB)** | **`96.7%+`** | **`96.10%`** (`MRR 0.9746`) | **`94.55%`** (`MRR 0.9560`) | — | — |
| **`v0.35.0` · `v0.30.0` BI-12L + Learned Fusion + Shared Prefix KV + Polyphone Priors (Solo)** | **`139.6 MB`** | **`95.0%+`** | **`95.47%`** (`MRR 0.9711`) | **`95.54%`** (**`p50 88.0 ms`**, `polyphone 100%`) | — | **`82.07%`** (`Hit@5 91.25%`) |

### `v0.35.0` Live Delivery, Personal Distribution & Memory Footprint (Apple Silicon)

| Benchmark / Metric | `v0.34.0` Baseline | `v0.35.0` Measured | Improvement |
| :--- | ---: | ---: | :--- |
| **Engine-Timing Burst Typing (`test_holdout` 60 sentences, 85 ms/key, 110 ms Space) Committed Top-1** | `55.00%` | **`90.00%`** | **`+35.00%`** (Stage-1 placeholders `66.67% → 11.67%`, commit wait `p50 10.8 ms`) |
| **Personal Replay (1,000 held-out commits) Standalone 1–2 Char / 1-Char / Overall Top-1** | `80.06% / 72.26% / 85.00%` | **`84.42% / 75.68% / 86.20%`** | **`+4.36% / +3.42% / +1.20%`** (`Hit@5 96.70%`) |
| **Entity Distractor Suite (`entity_distractor_suite.tsv`)** | — | **`91.67%`** (`11/12`) | `max_entity_bonus` calibrated `9.5 → 4.5` against homophone hijacks |
| **Peak Multi-Process RSS (Host + Voice + Rewrite, Single `1.7B` Owner)** | `~2.8–3.0 GiB` (dual 1.7B peak) | **`1.72 GiB`** (`159 MiB` host + `1.00 GiB` voice + `562 MiB` rewrite) | **`-1.1 to -1.2 GiB` peak**; returns to **`~159 MiB`** after 150s idle (`43 MiB` cold start) |
| **Stage-1 Lattice Micro-Bench (Full 400K `core.imedict`)** | `< 800 μs` | **`p50 = 31.2 μs`** (`p95 594 μs`, `p99 755 μs`) | Batched single-tx SQLite WAL + GPU push wakeup (zero fixed polling) |

### Offline Bilingual Voice ASR & Chime Deliver Protocol v1 Progression (`v0.19.0 → v0.35.0` · Wave 5 → Wave 15 / Pro 1.7B + Single 1.7B Polish)

| Release & Model (`120K`-Vocab `Qwen3-ASR`) | Size | `FLEURS` CER ↓ | `ASCEND` Real CS ↓ | Biased Tech / Grad | `Deliver-75` (`Act` / `FR` / `Sil`) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| Base · Original `Qwen3-ASR-0.6B` PTQ (`a4e8d4`) | `470 MB` | `5.11%` | — | — | — |
| `v0.19.0` · Wave 6 Anti-Echo QAT (`a4e8d4`) | `470 MB` | `4.81%` | — | `4.03%` / `85.3%` | `11.89%` (`74/75` · `1/18` · `0/10`) |
| `v0.19.5` · Wave 7 `Act-4×` QAT (`a4e8d4`) | `470 MB` | `4.65%` | — | `4.50%` / `85.3%` | `8.53%` (`75/75` · `0/18` · `0/10`) |
| `v0.20.0` · Wave 8 TechAudio QAT (`a8e8d4`) | `559 MB` | `4.50%` | — | `2.48%` / `96.0%` | `7.63%` (`75/75` · `0/18` · `0/10`) |
| Wave 9 · Joint Enc-Dec QAT (`a4e8d4` / `a8e8d4`, `12×` smaller gap) | `470 / 559 MB` | `4.79% / 4.86%` | — | `1.32%` / **`100%`** | `7.78%` (`75/75` · `0/18` · `0/10`) |
| `v0.21.0` · Wave 10 Joint Enc-Dec QAT + Modes H–M2 (`a8e8d4`) | `486 MB` | `4.81%` | — | **`0.85%` / `98.7%`** | `8.48%` (`74/75` · `0/18` · `0/10`) |
| **`v0.22.0` · Wave 15 Standard `0.6B` (Pro-1.7B KD + Joint QAT `a4e8d4`)** | **`460 MB (.zip)`** | **`5.30%`** | **`8.10%`** (`-2.1×`) | `W12-Grad 23/24` | **`5.58%`** (**`75/75`** · **`0/18`** · **`0/10`**) |
| **`v0.22.0` · Mac Pro Flagship `1.7B` (S2 Joint QAT `a4e8d4`)** | **`853 MB (.zip)`** | **`4.71%`** | **`5.79%`** (`-3.0×`) | `W12-Grad 24/24` | **`5.04%`** (**`75/75`** · **`0/18`** · **`0/10`**) |

- **`v0.22.0` Highlights (Apple Silicon Metal)**:
  - **Dual-Tier Offline Voice (`460 MB` Standard vs `853 MB` Mac Pro)**: Switch between tiers in **Settings → Voice Input**. `Wave 15 0.6B` shrinks `-90 MB` vs `v0.21` (`550 → 460 MB`) while cutting real human Mandarin-English code-switched (`ASCEND`) CER **2.1×** (`17.22% → 8.10%`) with **`75/75 (100%)`** `Deliver-75` accuracy and **`5.58%`** Deliver CER. Optional **`Mac Pro 1.7B`** reaches `4.71%` `FLEURS`, `5.79%` `ASCEND`, and `5.04%` Deliver CER (`24/24` graduation).
  - **AirDrop `.chimesync` Personal Lexicon Sync**: Export/import an idempotent snapshot of personal unigrams, bigrams, app affinities, and negative feedback from macOS Settings to sync directly to Chime on iPhone over AirDrop — 100% offline.
  - **Keyboard Pinyin + Cross-Modal Closed Loop**: Maintains **`94.06%`** solo / **`94.55%`** Two-Tier blind holdout (`MRR 0.9560`) while automatically feeding keyboard corrections of voice homophones back into lifetime Phonetic RAG memory.

---

## Train an Air-Gapped Private Personal Style `.imepack`

Fine-tune a strictly local 12L SNLM-anchored Rank-8 personal style cartridge (`private_pack: true`) from your Markdown essays or notes **100% locally on Apple Silicon GPU (`mps`)** without uploading a single byte:

```bash
# 1. Extract sanitized paragraphs, personal words, and bigrams into an ephemeral folder
#    (automatically strips URLs, emails, API tokens, code blocks, and YAML frontmatter)
uv run --python 3.12 --no-project --with jieba --with pypinyin \
  python tools/prepare_pack_corpora.py \
  --personal-posts ~/Notes/essays \
  --private-out /tmp/chime_private_personal

# 2. Train a 4.14 MB BI-12L SNLM-Anchored Rank-8 LoRA on Apple Silicon Metal
uv run --python 3.12 --no-project --with torch --with safetensors --with transformers \
  --with datasets --with huggingface_hub --with mlx --with numpy \
  python tools/colab_train_loras.py \
  --q4-model-dir dist/base_neural \
  --vocab dist/base_neural/vocab.json \
  --private-txt /tmp/chime_private_personal/personal_lora_corpus.txt \
  --private-out-lora /tmp/chime_private_personal/personal_lora.safetensors \
  --steps 320

# 3. Package & install into ~/Library/Application Support/Chime/packs/, then scrub /tmp
cargo run --release -p chime-cli -- pack build /tmp/chime_private_personal/personal-style.imepack \
  --id personal-style \
  --name "Personal Writing Style" \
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

## Workspace Structure & Building from Source

| Path | Description |
| :--- | :--- |
| `crates/phonetics` | Mandarin syllable algebra, Xiaohe/Ziranma/MS Shuangpin, dynamic fuzzy expansion, 4-operator motor-slip model, and code-switch phonotactics |
| `crates/lexicon` | Zero-copy `mmap` `CHIMED02` binary dictionary, $O(\log C)$ FNV-1a verse continuations, `.scel`/`.bdict`/Rime importers, and `SQLite` (`WAL`) user habit store |
| `crates/decoder` | Dual-track beam lattice decoder, probability-space separation, context next-verse promotion, and anti-jitter freeze window |
| `crates/mlx` | Shared Apple Silicon Metal `mlx-rs 0.34` primitives (`Linear`, `Embedding`, `ChunkedKvCache`, `ByteLevelBpe`, `EagleDraftHead`, and unified `Qwen3Layer`) |
| `crates/neural` | Apple Silicon Metal BI-12L `SNLM` `Qwen3` transformer, Shared Prefix KV beam search, `EAGLE-1L` Ghost Tab, `SmartPunctHead`, optional `14B-BI-16L` Tier-2, and Rank-Stacked Multi-LoRA |
| `crates/rewrite` | Isolated `--rewrite-worker` acting as the single resident `Qwen3-1.7B-Instruct` 4-bit owner for selected-text rewriting and voice Pass-2 polish (with priority preemption and idle exit) |
| `crates/voice` | 100% offline `Qwen3-ASR` bilingual voice engine (`HotwordBiasTrie`, log-prob Pass-2 gating, `BidirEditTagger`, Hysteresis VAD Min-Cut, lifetime Phonetic RAG, and `worker_guards`) |
| `crates/core` | 32-slot LRU session state machine, async Route A (`route_a.rs`) & push-wake scheduler, TOML tuning config, runtime counters, cross-window entity memory, and `.imepack` v2 manager |
| `crates/ffi` | Stateless C ABI boundary bridging Rust engine and Swift 6 host |
| `apps/cli` | `chime` CLI (`decode`, `dict-build-base`, `dict-compile`, `pack`, `corpus-export`, `eval`, and `bench` suites) |
| `macos/` | Swift 6 `@MainActor` `InputMethodKit` app bundle (`Chime.app`), session-anchored candidate bar, `5x5` grid, verified zero-telemetry updater, and Settings UI |
| `tools/` | `BI-12L` / `BI-16L` distillation & QAT (`train_tier1_bi12l.py`, `train_tier2_bi12l.py`), `EAGLE-1L` & SmartPunct trainers, 12L SNLM-LoRA (`colab_train_loras.py`), and MLX quantization |
| `paper/` | Research paper in Typst (`chime-paper.typ`, `figures.typ`), reproducible Metal ablation results, and arXiv LaTeX bundle (`paper/arxiv/`) |
| `site/` | Static GitHub Pages landing page, interactive `Tab` poetry demo, benchmark table, and `.imepack` download hub |

```bash
# Format check, strict clippy pedantic lints (-D warnings), and all unit + doc tests
make fmt && make lint && make test

# Run official Route A accuracy & Metal latency benchmarks
make bench-dev
make bench-test

# Build, sign, and install ~/Library/Input Methods/Chime.app
make install-macos

# Build release .pkg, .zip, public 12L .imepack.zip cartridges, and SHA256SUMS.txt
make release-artifacts

# Compile research paper PDF (Typst) and arXiv pdflatex tarball
make paper-arxiv
```

---

## Privacy & Security

- **Zero Keystroke Network Access**: Typing never triggers any network call, device fingerprint, or telemetry upload; every keystroke, `SQLite` user habit, and `.imepack` adapter stays strictly on your Mac. (The optional 24-hour update check performs an ephemeral cookie-free read-only GET of `releases-manifest.json` and can be disabled anytime in Settings.)
- **Hardware Password Bypass**: Automatically checks macOS `IsSecureEventInputEnabled()` and yields immediately whenever a password field, SSH passphrase prompt, or 1Password/Keychain dialog is focused.
- **Memory Safety**: `#![forbid(unsafe_code)]` enforced across all pure-logic Rust crates (`phonetics`, `decoder`, `neural`, `core`, `cli`), isolating `unsafe` solely to a read-only `mmap` wrapper in `lexicon` and the thin C FFI shim in `ffi`.

---

## Citation

If you find Chime, its Route A Pinyin-constrained neural decoder, distillation pipeline, or Rank-Stacked Multi-LoRA `.imepack` design useful in your research or systems work, please cite:

```bibtex
@article{chen2026chime,
  title   = {Chime: Sub-3ms On-Device Neural Pinyin Input via Manifold-Aligned Distillation and Rank-Stacked Multi-LoRA Cartridges},
  author  = {Chen, Tian},
  journal = {Preprint},
  year    = {2026},
  url     = {https://github.com/tyrchen/chime}
}
```

## License

Dual-licensed under `MIT OR Apache-2.0` ([LICENSE-MIT](LICENSE-MIT), [LICENSE-APACHE](LICENSE-APACHE)). Third-party open lexical attributions are listed in [NOTICE](NOTICE).
