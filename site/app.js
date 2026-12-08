const PRESETS = {
  eagle: {
    lora: "BI-12L SOUP-50 SNLM (139.6 MB) + EAGLE-1L (8.3 MB) + SmartPunct (1.1 MB)",
    initialCommitted: "",
    preedit: "zhou'mo'you'kong'de'hua'wo'men'yi'qi",
    candidates: [
      { text: "周末有空的话我们一起", tag: "SNLM 13.1ms" },
      { text: "周末有空的画我们一起", tag: "" }
    ],
    chain: [
      "出去玩",
      "？"
    ],
    chainTagsZh: ["EAGLE-1L 灰字续写", "SmartPunct 智能标点"],
    chainTagsEn: ["EAGLE-1L Ghost", "SmartPunct"],
    chainHintZh: "按「⇥ Tab」一键接受灰字续写或智能标点",
    chainHintEn: "Press Tab to accept the EAGLE ghost phrase or smart punctuation"
  },
  shuidiao: {
    lora: "LoRA: classics-poetry (12L SNLM Rank-8 · 1.0x)",
    initialCommitted: "",
    preedit: "ming'yue'ji'shi'you",
    candidates: [
      { text: "明月几时有", tag: "⇥ 诗句" },
      { text: "明月即使有", tag: "" },
      { text: "明月记事有", tag: "" }
    ],
    chain: [
      "，把酒问青天",
      "。不知天上宫阙",
      "，今夕是何年",
      "。我欲乘风归去",
      "，又恐琼楼玉宇",
      "，高处不胜寒",
      "。起舞弄清影",
      "，何似在人间",
      "。人有悲欢离合",
      "，月有阴晴圆缺",
      "，此事古难全",
      "。但愿人长久",
      "，千里共婵娟。"
    ]
  },
  jiangjinjiu: {
    lora: "LoRA: classics-poetry (12L SNLM Rank-8 · 防重复消歧)",
    initialCommitted: "君不见黄河之水天上来，奔流到海不复回。",
    preedit: "jun'bu'jian",
    candidates: [
      { text: "君不见高堂明镜悲白发", tag: "⇥ 下句晋升" },
      { text: "君不见", tag: "" },
      { text: "君不见黄河之水天上来", tag: "已输降权" }
    ],
    chain: [
      "，朝如青丝暮成雪",
      "。人生得意须尽欢",
      "，莫使金樽空对月",
      "。天生我材必有用",
      "，千金散尽还复来",
      "。烹羊宰牛且为乐",
      "，会须一饮三百杯。"
    ]
  },
  yulinling: {
    lora: "LoRA: classics-poetry (12L SNLM Rank-8 · 乱序纠错 uq→qu)",
    initialCommitted: "执手相看泪眼，竟无语凝噎。",
    preedit: "nian'qu'uq'qian'li'yan'bo",
    candidates: [
      { text: "念去去，千里烟波", tag: "纠错+领字连读" },
      { text: "念区区千里烟波", tag: "" }
    ],
    chain: [
      "，暮霭沉沉楚天阔",
      "。多情自古伤离别",
      "，更那堪，冷落清秋节",
      "！今宵酒醒何处",
      "？杨柳岸，晓风残月。"
    ]
  },
  codeswitch: {
    lora: "LoRA: tech-developer (12L SNLM Rank-8 · 中/En 双模式英文纠错)",
    initialCommitted: "",
    preedit: "bang'wo'reivew'zhe'ge'pr",
    candidates: [
      { text: "帮我 review 这个 PR", tag: "自动纠错 reivew→review" },
      { text: "帮我 reivew 这个 PR", tag: "原词保留" }
    ],
    chain: []
  }
};

const I18N_EN = {
  "nav.demo": "Live Demo",
  "nav.arch": "Architecture",
  "nav.bench": "Benchmarks",
  "nav.packs": "LoRA & Tier-2",
  "nav.diy": "Private LoRA",
  "nav.releases": "Release Notes",
  "hero.eyebrow": "macOS 14+ · Apple Silicon · Apple Notarized · 100% Offline · MIT / Apache-2.0",
  "hero.title": "139.6 MB 12-Layer SNLM breaks 94% solo — up to 94.55% blind holdout with 481 MB Tier-2.",
  "hero.lead": "Chime is a 100% offline neural Chinese Pinyin IME and dual-tier offline bilingual voice engine for Apple Silicon written in Rust and Swift 6. On keyboard input, our 139.6 MB BI-12L SOUP-50 + SNLM backbone (13.1 ms/keystroke p50) reaches 94.06% solo blind holdout and 94.55% (MRR 0.9560) with our 481 MB 14B-BI-16L Tier-2, plus offline AirDrop .chimesync lexicon sync across Mac and iPhone. On voice input, switch between Wave 15 Standard (0.6B, 460 MB) and Mac Pro Flagship (1.7B, 1.16 GB) — reaching 5.79% real-speech ASCEND code-switched CER and 75/75 (100%) Deliver-75 action accuracy.",
  "hero.dlPkg": "Download macOS Installer (.pkg)",
  "hero.dlZip": "Portable Chime.app (.zip)",
  "hero.dlZipSub": "Unzip into ~/Library/Input Methods",
  "m.holdout": "Pinyin Solo / +481MB T2 Holdout",
  "m.voiceCer": "Deliver-75 Acc / Pro 1.7B ASCEND CER",
  "m.speedup": "Keystroke p50 / Offline Voice RTF",
  "m.net": "Network & Telemetry",
  "demo.winTitle": "Interactive Candidate Bar, EAGLE Ghost Tab & Smart Punctuation",
  "demo.reset": "Reset Demo",
  "arch.eyebrow": "BI-12L SNLM Pinyin · EAGLE-1L Ghost Tab · <500 MB Tier-2 · Dual-Tier Offline Voice",
  "arch.title": "Dual-Engine On-Device Neural Pinyin & Dual-Tier Offline Bilingual Voice",
  "arch.desc": "On the keyboard path, Born-Again + online Qwen3-14B-Base model soup (SOUP-50) and native Self-Normalizing LM Head (SNLM) compress Tier-1 to 12 layers (139.6 MB) with offline .chimesync Mac ↔ iPhone sync. On the voice path, choose between Wave 15 0.6B (460 MB) and Mac Pro 1.7B (1.16 GB) same-model two-pass engines with automatic model syncing.",
  "arch.c1Title": "12-Layer SNLM Sparse Gather: -26.6% Size, ~30% Faster",
  "arch.c1Body": "Native Rust Metal SNLM gathers only the M legal Pinyin-trie candidate rows from embed_tokens, skipping the full 36,864 lm_head matmul and logsumexp — delivering 13.1 ms/keystroke p50 and 94.06% solo blind holdout with dynamic personal entities and mixed Jianpin.",
  "arch.c2Title": "Zero-Blocking EAGLE-1L Ghost Tab (8.3 MB) & SmartPunct (1.1 MB)",
  "arch.c2Body": "Runs asynchronously at lowest priority off the shared 12L hidden state (instantly preempted on new keystrokes), surfacing calibrated phrase continuations and post-commit punctuation (? / ! / 。 / ，) via Tab with independent Settings toggles.",
  "arch.c3Title": "481 MB 14B-BI-16L 4-bit QAT Beats 2.27 GB 4B",
  "arch.c3Body": "Distilled from Qwen3-14B-Base with Group-64 4-bit QAT (0.0049 nats quant gap) and calibrated defaults (margin=2.2, alpha=0.45), escalating only 14.5% of sentences to reach 94.55% blind holdout (MRR 0.9560, p50 93.4 ms) with 5-min idle auto-unload.",
  "arch.c4Title": "Dual-Tier Same-Model Voice: 75/75 Deliver & 2–3x Lower Code-Switch Error",
  "arch.c4Body": "Default Wave 15 Standard (0.6B, 460 MB) is distilled from Pro 1.7B with Joint Encoder-Decoder QAT, slashing real-speech ASCEND CER 2.1x to 8.10%; optional Mac Pro 1.7B (853 MB) reaches 4.71% FLEURS and 5.79% ASCEND — all running on Chime's zero-MLX native Metal 3.1 engine with 75/75 Deliver-75, lifetime Phonetic RAG, and pluggable Dual-Path LoRA.",
  "bench.eyebrow": "Strict Zero-Leakage Official Benchmarks (22,328 Pinyin + Full Voice Ablation Matrix)",
  "bench.title": "End-to-End Accuracy & Memory Progression (v0.10.0 → v0.37.1 · Full-Stack Zero-MLX Native Metal 3.1 & Ultra-Fast Voice)",
  "bench.desc": "Keyboard suites span 22,328 prompts including two strictly blind holdouts (1,010 curated + 10,000 open-domain); voice suites span FLEURS, real-speech ASCEND code-switching, Bilingual-Tech-30, Deliver-75, and W12-Grad24.",
  "packs.eyebrow": "Prebuilt .imepack, Tier-2 & Dual-Tier Voice Hub",
  "packs.title": "Official 12L SNLM Cartridges, <500 MB Tier-2 & Dual-Tier Voice Packs",
  "packs.desc": "Install or switch cartridges and offline voice tiers with 1 click inside Settings (SHA-256 verified, and auto-updated on app upgrades), or download bundles locally with zero restart.",
  "p1.sub": "Classical Poetry, Ci, Prose & Idioms Full Collection",
  "p1.body": "Includes Tang/Song poetry, Shijing, Chuci, Four Books, classic prose masterpieces, 30K idioms, and 14K allegorical sayings, paired with 231,593 stateful Tab verse continuation chains and a 12L SNLM-anchored Rank-8 classical Chinese LoRA (4.14 MB).",
  "p2.sub": "Systems Programming, AI & Cloud-Native Bilingual Pack",
  "p2.body": "Tuned for daily engineering workflows across Rust, Swift 6, Apple Silicon, MLX, Kubernetes, and distributed systems — preserving exact casing (macOS, GitHub, PostgreSQL) with a 12L SNLM-anchored Rank-8 developer LoRA (4.14 MB) auto-activated in terminals and IDEs.",
  "p3.sub": "14B-Distilled BI-16L 4-bit QAT Compact Reranker",
  "p3.body": "Distilled online from Qwen3-14B-Base with Group-64 4-bit QAT (0.0049 nats quant gap) into just 481 MB — surpassing 2.27 GB 4B at 94.55% blind holdout (96.10% dev_suite). Unzip and select in Settings → Lexicon & AI → Tier-2; auto-unloads after 5 min idle.",
  "p4.sub": "Default Tier · Lossless 51.6K Vocab Shrink (486 MB) & 100% Punctuation",
  "p4.body": "Battle-tested Wave 10 Joint Encoder-Decoder QAT (a8e8d4-g64) with lossless 51.6K bilingual vocabulary compaction (486 MB, ~10% faster Metal logits): 100% punctuation stability, 0.85% biased bilingual tech CER, automatic PR #33 ITN, false-start rollback, and 0/10 silence echo.",
  "p5.sub": "Optional Mac Pro Tier · True 3-Bit QAT + 51.6K Vocab (853 MB, -27% Smaller & Faster)",
  "p5.body": "Full 28-layer Qwen3-ASR-1.7B S2.2 with true Group-64 3-bit Decoder STE QAT + lossless 51.6K vocab shrink (853 MB vs 1.16 GB, 4.4% faster on Apple Silicon Metal than 4-bit): 5.02% FLEURS CER, 100% punctuation on FLEURS & ASCEND, 0% CJK space leak, 75/75 Deliver-75, 0/18 false rewrites, and native short-English tech recognition.",
  "packs.dlClassics": "Download classics-poetry.imepack.zip",
  "packs.dlTech": "Download tech-developer.imepack.zip",
  "packs.dlTier2": "Download chime-tier2-bi16l-14b-e4l4.zip",
  "packs.dlVoice": "Download Standard Voice Pack (486 MB)",
  "packs.dlVoicePro": "Download Mac Pro 1.7B Pack (853 MB)",
  "diy.eyebrow": "Bring Your Own Private LoRA",
  "diy.title": "Train a Strictly Private Personal Style Pack from Your Own Notes",
  "diy.desc": "Everyone writes with a distinct vocabulary. Chime ships with a local privacy scrubber (stripping API keys, emails, phone numbers, and private URLs) so you can train a 12L SNLM-anchored Rank-8 private_pack cartridge from your Markdown notes and mount it solely on your Mac.",
  "rel.eyebrow": "Release Notes · Latest 12 Releases (Chinese)",
  "rel.title": "Recent Release Notes",
  "rel.desc": "Chinese release notes for Chime's latest 12 Apple-notarized releases (existing users upgrade via ~13 MB slim app bundles with zero model re-downloads)."
};

const I18N_ZH = {};

let activeKey = "eagle";
let state = { committed: "", preedit: "", candidates: [], ghostIdx: -1, chain: [] };
let currentLang = "zh";

function loadPreset(key) {
  activeKey = key;
  const p = PRESETS[key];
  state = {
    committed: p.initialCommitted,
    preedit: p.preedit,
    candidates: p.candidates,
    ghostIdx: -1,
    chain: p.chain
  };
  document.querySelectorAll(".preset-chip").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.preset === key);
  });
  document.getElementById("ime-lora-badge").textContent = p.lora;
  renderDemo();
}

function commitFirstOrNextTab(viaTab) {
  if (state.preedit) {
    state.committed += state.candidates[0].text;
    state.preedit = "";
    state.candidates = [];
    state.ghostIdx = state.chain.length > 0 ? 0 : -1;
  } else if (viaTab && state.ghostIdx >= 0 && state.ghostIdx < state.chain.length) {
    state.committed += state.chain[state.ghostIdx];
    state.ghostIdx += 1;
    if (state.ghostIdx >= state.chain.length) {
      state.ghostIdx = -1;
    }
  }
  renderDemo();
}

function renderDemo() {
  document.getElementById("demo-committed").textContent = state.committed;
  document.getElementById("demo-preedit").textContent = state.preedit;

  const nextGhost =
    !state.preedit && state.ghostIdx >= 0 && state.ghostIdx < state.chain.length
      ? state.chain[state.ghostIdx]
      : "";
  document.getElementById("demo-ghost-inline").textContent = nextGhost ? `⇥ ${nextGhost}` : "";

  const candsEl = document.getElementById("ime-candidates");
  candsEl.innerHTML = "";
  if (state.preedit) {
    state.candidates.forEach((c, idx) => {
      const pill = document.createElement("div");
      pill.className = "cand-pill" + (idx === 0 ? " active" : "");
      pill.innerHTML = `<span class="cand-idx">${idx + 1}.</span><span>${c.text}</span>${
        c.tag ? `<span class="cand-tag">${c.tag}</span>` : ""
      }`;
      pill.addEventListener("click", () => {
        state.committed += c.text;
        state.preedit = "";
        state.candidates = [];
        state.ghostIdx = state.chain.length > 0 ? 0 : -1;
        renderDemo();
      });
      candsEl.appendChild(pill);
    });
    document.getElementById("ime-hint").textContent =
      currentLang === "zh" ? "点击候选或按 Space / Tab 上屏" : "Click candidate or press Space / Tab";
  } else if (nextGhost) {
    const p = PRESETS[activeKey];
    const tags = currentLang === "zh" ? p.chainTagsZh : p.chainTagsEn;
    const tagLabel =
      tags && tags[state.ghostIdx]
        ? tags[state.ghostIdx]
        : currentLang === "zh"
          ? `诗词续写链 (${state.ghostIdx + 1}/${state.chain.length})`
          : `Poetry Chain (${state.ghostIdx + 1}/${state.chain.length})`;
    const ghostPill = document.createElement("div");
    ghostPill.className = "cand-pill active";
    ghostPill.innerHTML = `<span class="cand-idx">⇥ Tab</span><span>${nextGhost}</span><span class="cand-tag">${tagLabel}</span>`;
    ghostPill.addEventListener("click", () => commitFirstOrNextTab(true));
    candsEl.appendChild(ghostPill);
    const defaultHint =
      currentLang === "zh" ? "继续点按「⇥ Tab」逐句背诵全篇" : "Keep pressing Tab to chain the full poem";
    document.getElementById("ime-hint").textContent =
      (currentLang === "zh" ? p.chainHintZh : p.chainHintEn) || defaultHint;
  } else {
    const doneSpan = document.createElement("span");
    doneSpan.style.fontSize = "0.84rem";
    doneSpan.style.color = "#a1a1aa";
    doneSpan.textContent =
      currentLang === "zh" ? "已完成上屏 · 点击上方预设标签切换场景" : "Committed · Pick another preset above";
    candsEl.appendChild(doneSpan);
    document.getElementById("ime-hint").textContent = "";
  }
}

document.querySelectorAll(".preset-chip").forEach((btn) => {
  btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
});

document.getElementById("btn-tab").addEventListener("click", () => commitFirstOrNextTab(true));
document.getElementById("btn-space").addEventListener("click", () => commitFirstOrNextTab(false));
document.getElementById("btn-reset").addEventListener("click", () => loadPreset(activeKey));

document.addEventListener("keydown", (ev) => {
  if (ev.target && ["INPUT", "TEXTAREA"].includes(ev.target.tagName)) return;
  if (ev.key === "Tab" && (state.preedit || state.ghostIdx >= 0)) {
    ev.preventDefault();
    commitFirstOrNextTab(true);
  }
});

document.querySelectorAll(".copy-cmd-btn").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const orig = btn.textContent;
    try {
      await navigator.clipboard.writeText(btn.dataset.cmd);
      btn.textContent = currentLang === "zh" ? "已复制 ✓" : "Copied ✓";
      setTimeout(() => {
        btn.textContent = orig;
      }, 1400);
    } catch (_) {}
  });
});

// Cache initial ZH strings and wire language toggle
document.querySelectorAll("[data-i18n]").forEach((el) => {
  I18N_ZH[el.dataset.i18n] = el.textContent;
});

document.getElementById("lang-toggle").addEventListener("click", (ev) => {
  currentLang = currentLang === "zh" ? "en" : "zh";
  ev.currentTarget.textContent = currentLang === "zh" ? "EN" : "中文";
  const dict = currentLang === "zh" ? I18N_ZH : I18N_EN;
  document.querySelectorAll("[data-i18n]").forEach((el) => {
    if (dict[el.dataset.i18n]) {
      el.textContent = dict[el.dataset.i18n];
    }
  });
  renderDemo();
});

// Dynamically hydrate version badges, download metadata & SHA-256 digests from
// `releases-manifest.json` so GitHub Pages always reflects every new release automatically.
fetch("releases-manifest.json?ts=" + Date.now())
  .then((r) => (r.ok ? r.json() : null))
  .then((manifest) => {
    if (!manifest) return;
    if (manifest.version) {
      const vTag = manifest.version.startsWith("v") ? manifest.version : "v" + manifest.version;
      const pill = document.getElementById("version-pill");
      if (pill) pill.textContent = vTag;
      const pkgMeta = document.getElementById("dl-pkg-meta");
      if (pkgMeta) {
        pkgMeta.textContent = `Chime ${vTag} · Apple Notarized · macOS 14+ 全兼容`;
      }
      const footerVer = document.getElementById("footer-version");
      if (footerVer) footerVer.textContent = `Chime 拼音 ${vTag}`;
    }
    if (manifest.app_zip_url) {
      const dlZip = document.getElementById("dl-zip");
      if (dlZip) dlZip.href = manifest.app_zip_url;
    }
    if (manifest.packs_release_tag) {
      const pTag = manifest.packs_release_tag;
      const pVer = manifest.packs_version ? "v" + manifest.packs_version.replace(/^v/, "") : pTag;
      const baseDl = `https://github.com/tyrchen/chime/releases/download/${pTag}`;
      const vc = document.getElementById("ver-classics");
      if (vc) vc.textContent = `${pVer} · 15 MB`;
      const dc = document.getElementById("dl-classics");
      if (dc) dc.href = `${baseDl}/classics-poetry.imepack.zip`;
      const vt = document.getElementById("ver-tech");
      if (vt) vt.textContent = `${pVer} · 3.8 MB`;
      const dt = document.getElementById("dl-tech");
      if (dt) dt.href = `${baseDl}/tech-developer.imepack.zip`;
      const vt2 = document.getElementById("ver-tier2");
      if (vt2) vt2.textContent = `${pVer} · 481 MB`;
      const dt2 = document.getElementById("dl-tier2");
      if (dt2) dt2.href = `${baseDl}/chime-tier2-bi16l-14b-e4l4.zip`;
    }
    if (manifest.classics_sha256) {
      document.getElementById("sha-classics").textContent = manifest.classics_sha256.slice(0, 16) + "…";
      document.getElementById("sha-classics").title = manifest.classics_sha256;
    }
    if (manifest.tech_sha256) {
      document.getElementById("sha-tech").textContent = manifest.tech_sha256.slice(0, 16) + "…";
      document.getElementById("sha-tech").title = manifest.tech_sha256;
    }
    if (manifest.voice_pack_url) {
      const dv = document.getElementById("dl-voice");
      if (dv) dv.href = manifest.voice_pack_url;
    }
    if (manifest.voice_model_version || manifest.voice_pack_bytes) {
      const vv = document.getElementById("ver-voice");
      if (vv) {
        const vStr = manifest.voice_model_version ? "v" + manifest.voice_model_version.replace(/^v/, "") : "";
        const mbStr = manifest.voice_pack_bytes ? `${Math.round(manifest.voice_pack_bytes / (1024 * 1024))} MB` : "556 MB";
        vv.textContent = vStr ? `${vStr} · ${mbStr}` : mbStr;
      }
    }
    if (manifest.voice_pack_sha256) {
      const sv = document.getElementById("sha-voice");
      if (sv) {
        sv.textContent = manifest.voice_pack_sha256.slice(0, 16) + "…";
        sv.title = manifest.voice_pack_sha256;
      }
    }
    if (manifest.voice_pro_pack_url) {
      const dvp = document.getElementById("dl-voice-pro");
      if (dvp) dvp.href = manifest.voice_pro_pack_url;
    }
    if (manifest.voice_model_version || manifest.voice_pro_pack_bytes) {
      const vvp = document.getElementById("ver-voice-pro");
      if (vvp) {
        const vStr = manifest.voice_model_version ? "v" + manifest.voice_model_version.replace(/^v/, "") : "";
        const gbStr = manifest.voice_pro_pack_bytes ? `${(manifest.voice_pro_pack_bytes / (1024 * 1024 * 1024)).toFixed(2)} GB` : "1.16 GB";
        vvp.textContent = vStr ? `${vStr} · ${gbStr}` : gbStr;
      }
    }
    if (manifest.voice_pro_pack_sha256) {
      const svp = document.getElementById("sha-voice-pro");
      if (svp) {
        svp.textContent = manifest.voice_pro_pack_sha256.slice(0, 16) + "…";
        svp.title = manifest.voice_pro_pack_sha256;
      }
    }
  })
  .catch(() => {});

loadPreset("eagle");
