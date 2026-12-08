#import "figures.typ": fig-architecture, fig-evolution-and-pareto, fig-scaling-and-transfer, fig-qat-and-heads, fig-voice-deliver

#let h10k-t2-acc = "84.58"
#let h10k-t2-hit5 = "91.05"

#set document(
  title: "Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search, Self-Normalizing Distillation, and Quantization-Aligned Adaptation",
  author: "Tian Chen",
)

#set page(
  paper: "us-letter",
  margin: (top: 0.76in, bottom: 0.78in, left: 0.68in, right: 0.68in),
  header: context {
    if counter(page).get().first() > 1 [
      #set text(size: 7.7pt, fill: rgb("#71717a"))
      Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search & Self-Normalizing Distillation
      #h(1fr)
      Preprint · 2026
    ]
  },
  numbering: "1",
)

#set text(
  font: ("New Computer Modern", "Noto Serif CJK SC", "Songti SC"),
  size: 9.4pt,
  lang: "en",
)

#show regex("[\p{scx=Han}，。！？；：、《》（）【】]+"): set text(
  font: ("Noto Serif CJK SC", "Songti SC"),
  size: 0.90em,
)
#show raw: set text(
  font: ("PT Mono", "JetBrains Mono NL", "DejaVu Sans Mono"),
  size: 0.90em,
)
#show "—": it => sym.wj + it

#set par(
  justify: true,
  leading: 0.53em,
  spacing: 0.68em,
)

#set heading(numbering: "1.1")
#set math.equation(numbering: "(1)")

#show heading.where(level: 1): it => block(above: 1.32em, below: 0.52em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 11.8pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 2): it => block(above: 1.06em, below: 0.42em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 10.3pt, weight: "bold", hyphenate: false)
  #it
]
#show heading.where(level: 3): it => block(above: 0.84em, below: 0.34em, sticky: true)[
  #set par(justify: false, leading: 0.42em)
  #set text(size: 9.5pt, weight: "bold", style: "italic", hyphenate: false)
  #it
]

#show table: set text(size: 7.9pt)
#show table: set par(justify: false, leading: 0.43em)

#show figure.caption: it => context [
  #set text(size: 8.2pt)
  #set par(justify: true, leading: 0.46em)
  *#it.supplement #it.counter.display():* #it.body
]

#let toprule = table.hline(stroke: 0.85pt + black)
#let midrule = table.hline(stroke: 0.45pt + rgb("#3f3f46"))
#let bottomrule = table.hline(stroke: 0.85pt + black)

#let prop-box(label, body) = block(
  width: 100%,
  fill: rgb("#f8fafc"),
  stroke: (left: 2.2pt + rgb("#0f4c5c"), rest: 0.4pt + rgb("#cbd5e1")),
  inset: (x: 8pt, y: 5.5pt),
  radius: (right: 3pt),
)[
  *#label.* #emph[#body]
]

// ─── Title & Abstract (Full-Width Span) ───
#place(
  top + center,
  scope: "parent",
  float: true,
)[
  #align(center)[
    #block(width: 97%)[
      #set par(justify: false, leading: 0.42em)
      #set text(hyphenate: false)
      #text(size: 13.2pt, weight: "bold")[
        Chime: Client-Side Neural Pinyin Input via Bayesian Beam Search,\
        Self-Normalizing Distillation, and Quantization-Aligned Adaptation
      ]
      #v(6pt)
      #text(size: 10.1pt, weight: "semibold")[Tian Chen]
      #v(2pt)
      #text(size: 8.6pt, fill: rgb("#52525b"))[
        Independent Systems & Machine Learning Research · `tyr.chen@gmail.com` · #link("https://github.com/tyrchen/chime")[`github.com/tyrchen/chime`]
      ]
    ]
  ]
  #v(7.5pt)
  #align(center)[
    #block(
      width: 95%,
      fill: rgb("#fafafa"),
      stroke: 0.5pt + rgb("#e4e4e7"),
      radius: 4pt,
      inset: (x: 12.5pt, y: 8.5pt),
    )[
      #align(center)[#text(size: 9.3pt, weight: "bold")[Abstract]]
      #v(2.5pt)
      #set par(justify: true, leading: 0.48em)
      #set text(size: 8.55pt)
      Deploying neural language models inside client-side Chinese Pinyin Input Method Editors (IMEs) exposes a sharp trilemma across interactive latency, tight resident memory, and open-domain whole-sentence accuracy. Restricting a neural model to reranking a statistical word lattice saturates at 71.39% blind holdout accuracy due to upstream recall pruning, whereas end-to-end generative Pinyin-to-Character (P2C) models sacrifice sample efficiency and zero-shot transfer across keyboard schemes. We present *Chime*, an open-source on-device neural IME and offline voice runtime built natively on Apple Silicon Metal that advances every axis of this Pareto frontier through four co-designed techniques. First, *Bayesian Pinyin-Constrained Beam Search with Native `SNLM` Sparse Gathering* couples an exact noisy-channel factorization, BPE probability marginalization (`logaddexp`), calibrated channel priors with monotone 3-tier single-character exhaustiveness (covering all 20,992 CJK Unified Ideographs), dynamic personal-entity spans, and a lossless transition-indexed incremental cache (Proposition 1) with a self-normalizing output head that evaluates only $M << |V|$ trie-legal rows (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` median latency). Second, *Two-Parent Born-Again Distillation, Same-Basin Weight Merging (`SOUP-50`), and Group-64 Affine QAT* compress the primary backbone from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while lifting solo accuracy on a strictly decontaminated 1,010-sentence blind suite to *94.06%* (`MRR 0.9530`), and yield a *481.3 MB* 16-layer QAT Tier-2 reranker that collapses the 4-bit quantization KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) and surpasses a *2.27 GB* 4B cascade (*94.55%* vs. 94.36%, `93.4 ms` p50, `14.5%` escalation). Third, *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA* eliminates FP16-to-INT4 adapter overshoot while preserving log-partition calibration (`-0.487 nats` classical NLL in `4.14 MB`) and fuses $K=6$ concurrent adapters for a *7.60×* speedup. Fourth, *Shared-Representation Heads, Sub-4-Bit Cross-Modal ASR & Bounded Non-Autoregressive Voice Delivery* reuse Tier-1's final hidden state for an *8.3 MB* `EAGLE-1L` continuation head (`80.36%` Top-5) and *1.1 MB* punctuation head (`<0.2 ms`), scale our mixed-precision law with lossless `51.6K` bilingual vocabulary compaction and 3-bit Decoder QAT (`a4e6d3`) to shrink `Qwen3-ASR-1.7B Pro` by $-27\%$ (*853 MiB*, `4.4%` faster, `100%` punctuation, `5.02%` `FLEURS` CER, `75/75` `Deliver-75`) alongside a `486 MiB` `0.6B` tier, and pair a *78.2 KiB* pure-Rust CPU `CausalMelVad v2` (`1.39–8.58 ms`, `6/6` real-mic exact) and lossless Pass-1 `PreviewVerifyDrafter` with a *74.4 MiB* 6-layer *`BidirEditTagger`* (*3.06 ms* avg, *4.6 ms* on 163-char dictation—*23.3×* faster than Prompt-Lookup speculative decoding and *44.3×* faster than unaccelerated AR Pass 2). By constraining `[APPEND]` realization to bounded copy/delete/punctuation tags plus an open-vocabulary bilinear pointer over `<0.5 ms` cross-lingual Phonetic RAG, `BidirEditTagger` makes LLM fabrication and premature truncation structurally impossible (Proposition 2) while routing only cross-sentence `[REWRITE]` to the `0 MB`-overhead resident ASR decoder. Finally, ten controlled negative probes (H1–H10) isolate single-pass PTQ ceilings, sim-to-real white-noise VAD shortcuts, discriminative judge saturation, shared-backbone forgetting, and unified-memory speculative bandwidth inversions.
    ]
  ]
  #v(4pt)
]

#show: rest => columns(2, gutter: 0.24in, rest)

= Introduction

Every Chinese sentence composed on a desktop or mobile device passes through an Input Method Editor (IME) solving a real-time noisy-channel Pinyin-to-Character (P2C) inference problem @chen2000new @jia2014joint. Practical input streams combine full Pinyin, initial-letter abbreviations (`wsm` $arrow.r$ 为什么), multiple Shuangpin layouts (including omitted trailing finals), regional phonetic mergers (`z`/`zh`, `in`/`ing`), QWERTY motor slips (`shaung` $arrow.r$ `shuang`), unswitched English code-switching (`macOS`, `Cloudflare`), and specialized registers from developer prose to classical poetry.

Bringing modern Large Language Models (LLMs) into an OS-resident, fully offline client IME exposes three fundamental modeling and systems bottlenecks:

1. *Stage-1 Recall Ceiling in Rerank-Only Architectures*: Pairing a sub-millisecond `mmap` word lattice with a neural rescorer (e.g., a 6-layer `64 MB` reranker) achieves sub-3 ms GPU scoring, yet saturates at *71.39%* whole-sentence accuracy on unseen queries because Stage-1 #box[$n$-gram] beam search prunes long-range contextually correct character paths before the neural model ever observes them.
2. *Sample Inefficiency & Scheme Fragility of End-to-End P2C Generation*: Recent generative IMEs @tan2022exploring @ding2023geneinput @gui2025attninput @shan2026huoziime condition an LLM directly on raw Pinyin prefixes to emit Chinese text. At client-side parameter budgets ($approx 0.15$–$0.30$B), forcing a single model to jointly memorize phonetic mappings, Shuangpin layouts, motor-typo patterns, and open-domain syntax degrades convergence and breaks zero-shot transfer whenever the input scheme or user lexicon changes.
3. *Full-Vocabulary Softmax & Gigabyte-Scale Cascade Overhead*: Even under constrained decoding, projecting every beam step across all $|V| = 36,864$ vocabulary logits solely to compute `logsumexp` dominates Metal memory bandwidth, while pushing blind accuracy beyond `92%` previously required escalating uncertain queries to a *2.27 GB* 4-bit 4B reranker—prohibitive for everyday 16 GB laptops.

#figure(
  fig-architecture(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    End-to-end architecture of *Chime*. A $< 0.8$ ms zero-copy `CHIMED02` Fast Path emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$. On Apple Silicon Metal, Tier-1 executes exact Bayesian Route A beam search on a *139.6 MB* `BI-12L SOUP-50` student accelerated by a native *Self-Normalizing LM Head (`SNLM`)* sparse row gather ($M << |V|$), exact BPE `logaddexp`, lossless `RouteABeamCache`, dynamic personal-entity spans, and Q4/SNLM-anchored Rank-Stacked Multi-LoRA adapters (`4.14 MB`). Reusing Tier-1's final hidden state $bold(h)_t$ powers async `EAGLE-1L` continuation (`8.3 MB`) and `SmartPunct` (`1.1 MB`), while margin-gated *481.3 MB* `14B-BI-16L` 4-bit QAT Tier-2 escalates only `14.5%` of uncertain queries ($Delta s < 2.2$, `94.55%` blind holdout). The unified `chime-mlx` Metal runtime (fused `QKV`/`GateUp`, `-84` dispatches/token) extends to dual-tier `51.6K`-vocab `Qwen3-ASR` (`0.6B` `486 MiB` / `Pro 1.7B` `a4e6d3` `853 MiB`), fronted by a `78.2 KiB` CPU `CausalMelVad v2`, lossless Pass-1 `PreviewVerifyDrafter`, and bounded `3.06 ms` `BidirEditTagger` (`74.4 MiB`) + `0 MB` AR `[REWRITE]`.
  ],
) <fig-arch>

In this work, we present *Chime*, an open-source, 100% offline neural IME and voice runtime implemented natively in Rust on Apple Silicon Unified Memory @hannun2023mlx (@fig-arch). Rather than treating decoding, compression, adaptation, and auxiliary prediction as separate engineering stages, Chime co-designs them around four tightly coupled scientific contributions:

- *Bayesian Constrained Decoding with Native `SNLM` Sparse Gathering, Lossless Caching & Monotone Recall (§3)*: We factorize P2C into $log P_"LM" (Y | C, a) + log P_"channel" (X | Y)$ over a syllable-synchronous trie (`TokenPinyinIndex`) with exact BPE `logaddexp` marginalization, Dual-Proposal lattice fusion, dynamic personal-entity & code-switch spans, calibrated default channel priors (`+1.40%` on wild `tail500` with zero-penalty `ue` $arrow.l.r$ `ve`), monotone 3-tier single-character exhaustiveness over all `20,992` CJK Unified Ideographs, and a transition-indexed `RouteABeamCache` resolving cross-boundary edge loss (Proposition 1). Training the LM head with a self-normalizing log-partition anchor lets Metal gather and dequantize only $M << |V|$ trie-legal rows per step (`>99%` output-head FLOP reduction, `13.1 ms/keystroke` p50).
- *Two-Parent Born-Again Distillation, Same-Basin `SOUP-50`, and Group-64 Affine QAT (§4.1–§4.2)*: Combining Block-Influence pruning @men2024shortgpt, Born-Again distillation @furlanello2018born, online `Qwen3-14B-Base` distillation, and same-basin weight averaging @wortsman2022modelsoups compresses Tier-1 from 18 to 12 layers (*139.6 MB*, $-26.6\%$) while raising solo Blind Holdout-1010 from `92.28%` to *94.06%* (`MRR 0.9530`, `91.25% Hit@5` on Blind-10K). For Tier-2, two-phase `14B` distillation with Group-64 Affine QAT @jacob2018quantization collapses the 4-bit KL gap *20×* (`0.0986` $arrow.r$ *0.0049 nats*) in *481.3 MB* ($4.7 times$ smaller than `4B`), reaching *94.55%* blind holdout (`MRR 0.9560`, `93.4 ms` p50, `14.5%` escalation). We further isolate *ten controlled negative and exploratory probes* (H1–H10, §5.5) characterizing single-pass PTQ ceilings, Beam-DPO trade-offs, non-autoregressive P2C sample complexity, discriminative judge saturation, white-noise VAD sim-to-real shortcuts, shared-backbone forgetting, and unified-memory speculative bandwidth inversions.
- *Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA (§4.3)*: We diagnose FP16$arrow.r$INT4 zero-shot adapter overshoot, eliminate it via Q4-manifold training anchored to the `SNLM` log-partition constant (`-0.487 nats` classical and `-0.089 nats` developer NLL in `4.14 MB`), and fuse $K=6$ concurrent Rank-8 adapters into two batched Metal GEMMs for a *7.60×* speedup (`10.74` $arrow.r$ `1.41 ms`).
- *Shared-Representation Heads, Sub-4-Bit Cross-Modal ASR & Bounded Non-Autoregressive Voice Delivery (§4.4–§4.5)*: Reusing Tier-1's post-commit hidden state $bold(h)_t$ powers an *8.3 MB* 4-bit `EAGLE-1L` continuation head (`80.36%` Top-5, `+28.5%` over parallel Medusa heads) and a *1.1 MB* 7-class punctuation MLP (`<0.2 ms`) with zero blocking on active typing. Extending our tied-embedding mixed-precision law to lossless `51,648`-token bilingual compaction and 3-bit Decoder QAT (`a4e6d3`) shrinks `Qwen3-ASR-1.7B Pro` by $-27\%$ (*853 MiB*, `339.8 ms/utt`, `100%` punctuation, `5.02%` `FLEURS` CER, `75/75` `Deliver-75`) alongside a `486 MiB` `0.6B` tier. On the voice runtime, we co-design a *78.2 KiB* pure-Rust CPU `CausalMelVad v2` (`1.39–8.58 ms`, `6/6` real-mic exact), *lossless Pass-1 `PreviewVerifyDrafter`* (`100%` cold-exact), and a *74.4 MiB* 6-layer *`BidirEditTagger`* (*3.06 ms* avg, *4.6 ms* on 163-char dictation—*23.3×* faster than `PLD` and *44.3×* faster than unaccelerated AR Pass 2) with bounded `{KEEP, DEL, SUB_B, SUB_I}` + punctuation + bilinear Phonetic-RAG pointer tags that make hallucinated rewriting structurally impossible (Proposition 2), delegating only explicit cross-sentence `[REWRITE]` edits to the `0 MB`-overhead resident AR decoder with Cursor-Guided `PLD`.

= Related Work

*Statistical and Graph-Based P2C Decoding.* Classical Pinyin engines cast conversion as Viterbi search over word lattices scored by #box[$n$-grams] @chen2000new and double-array tries @yoshinaga1992double, later extended to joint QWERTY typo graphs @jia2014joint. While sub-millisecond, finite-order #box[$n$-grams] fail on long-distance homophones and spoken-register syntax.

*Neural and Generative LLM Input Methods.* @zhang2019open introduced open-vocabulary neural P2C and @xu2022pert pre-trained `PERT` on Pinyin sequences. Generative LLM prototypes—adapted Chinese GPT @tan2022exploring, `GeneInput` @ding2023geneinput, RWKV-based `AttnInput` @gui2025attninput, and personalized `HuoziIME` @shan2026huoziime—map raw Pinyin prefixes to Chinese via conditional generation. Chime instead isolates phonetic, Shuangpin, and typo mechanics inside a deterministic Bayesian channel and constrains a standard causal LLM (`Qwen3` @yang2025qwen3) via syllable-synchronous beam search, preserving zero-shot transfer across input schemes without retraining.

*Self-Normalizing LMs, Compression, QAT & Weight Merging.* Self-Normalizing Neural LMs @devlin2014fast @andreas2015when penalize log-partition variance so unnormalized dot products approximate exact log-probabilities without full-vocabulary softmax—an ideal structural match for constrained IME decoding where only $M << |V|$ tokens are syllable-legal. Layer pruning via Block Influence (`ShortGPT` @men2024shortgpt), knowledge distillation @hinton2015distilling @jiao2020tinybert, Born-Again networks @furlanello2018born, post-training quantization @frantar2023gptq @lin2024awq @dettmers2023qlora, Quantization-Aware Training @jacob2018quantization, and linear weight averaging (`Model Soups` @wortsman2022modelsoups) each reduce edge inference cost. Chime demonstrates that *jointly composing* Born-Again pruning, `SNLM`, Group-64 Affine QAT, and same-basin weight averaging breaks past single-pass PTQ ceilings at 12-layer Tier-1, 16-layer Tier-2, and 3-bit `1.7B` ASR scales.

*Multi-LoRA Serving, Cascades, Feature Speculation, Edit-Tagging & Edge ASR.* Cloud multi-adapter engines (`S-LoRA` @sheng2024slora, `PLoRA` @zhang2024plora) multiplex per-tenant LoRAs @hu2022lora across requests, whereas Chime fuses concurrent domain adapters for a single user stream on unified memory @hannun2023mlx. Confidence-gated LLM cascades (`FrugalGPT` @chen2023frugalgpt) route ambiguous queries to stronger models; Chime adapts cascading to client-side IMEs via single-pass batched scoring under a 500 MB budget. `EAGLE` @li2024eagle showed that predicting next-step representations from fused `(token_embed, hidden_state)` outperforms independent parallel heads; we adapt this to asynchronous post-commit completion sharing the IME backbone state, while also exposing when unified-memory bandwidth reverses speculative gains (H10). Finally, Whisper-style encoder-decoder ASR @radford2023whisper powers bilingual dictation and `LaserTagger` @malmi2019lasertagger pioneered bounded sequence edit-tagging for high-precision text rewriting; Chime transfers tied-embedding mixed-precision laws to `Qwen3-ASR` and extends bounded edit-tagging with an open-vocabulary bilinear entity pointer over `< 0.5 ms` cross-lingual Phonetic RAG to achieve `3.06 ms` zero-fabrication dictation post-processing.

= Bayesian Pinyin-Constrained Decoding & Sparse `SNLM`

== Exact Noisy-Channel Factorization

Given an ASCII keystroke stream $X = k_(1:n)$, sliding left document context $C$ (up to 96 characters), and active host application context $a$, Chime solves the exact noisy-channel MAP objective:
$ Y^* = arg max_(Y) [& log P_"LM" (Y | C, a) + log P_"channel" (X | Y) \ & + lambda_"cls" log P_"eos" (Y | C) ] $ <eq-bayes>
where $log P_"LM" (Y | C, a)$ is evaluated autoregressively by the Tier-1 causal Transformer, $log P_"channel" (X | Y) <= 0$ is a deterministic phonetic-keystroke channel cost (`0.0` for canonical full/Shuangpin matches; calibrated negative log-penalties for fuzzy mergers, omitted Shuangpin finals, initial-letter abbreviations, and 4 QWERTY motor-typo operators), and $lambda_"cls" = 0.25$ provides optional right-boundary utterance closure.

This factorization strictly decouples *language semantics* from *input mechanics*: adding omitted-final Shuangpin across Xiaohe, Ziranma, and Microsoft layouts, extending bilingual lexicons, or refining QWERTY transposition penalties requires zero model retraining—every rule takes effect immediately inside the constraint trie.

== Syllable-Synchronous Beam Search, Exact BPE Marginalization & Dynamic Spans

At initialization, Chime compiles its 36,864-token vocabulary into `TokenPinyinIndex`, mapping every Chinese character, multi-character BPE token, and curated English word to its valid Pinyin/Shuangpin byte-span transitions $e = (v, Delta b, c_"chan")$. Route A organizes beam hypotheses into byte-position buckets `buckets[0..=n]`:

1. *Lazy Per-Beam KV Advancement & Heterogeneous Batching*: Each hypothesis stores `(parent_kv, pending_token)` and advances its KV-cache lazily only if it survives bucket pruning ($B = 8$ offline evaluation, $B = 6$ live). Surviving beams at byte offset $p$ execute in one batched Metal forward pass via single-barrier sub-KV gathering.
2. *Exact BPE Marginalization (`logaddexp`)*: Because a multi-character surface such as `为什么` can be tokenized either as one BPE piece or as `为 + 什么`, keeping only the Viterbi segmentation systematically penalizes multi-piece paths. Whenever two hypotheses at byte offset $p$ emit the identical UTF-8 surface $Y$, Route A merges them in probability space:
$ log P_"LM" (Y | C) arrow.l "logaddexp"( & log P_"LM"^((1)) (Y | C), \ & log P_"LM"^((2)) (Y | C) ) $ <eq-marginal>
while retaining the highest-scoring canonical tokenization's KV state for downstream continuation.
3. *Early-Sentence Funnel & Surprisal-Spike Typo Rescue*: Ambiguity peaks in the first 6–8 keystrokes before syntactic constraints crystallize, so Route A widens the beam by $3 times$ (capped at $18$) for $p <= "clamp"(n/4, 6, 8)$. Furthermore, each hypothesis tracks its worst single-step local surprisal spike $s_"spike" = max_(t > 0) (-log P_"LM" (y_t | C, y_(<t)))$. When the winning path exhibits $s_"spike" > 9.8$ nats on a canonical Chinese stream (signaling a hidden legal-syllable motor slip such as `hucihou` $arrow.r$ `huichou`), Chime triggers localized typo rescue and adaptive beam re-expansion around the spike span.
4. *Dual-Proposal Fusion & Dynamic Personal / Code-Switch Spans*: Stage-1's $< 0.8$ ms `CHIMED02` lattice (`19.7 MB` `mmap`) emits instant Frame-0 candidates and Stage-1 proposals $cal(P)_1$; any full-span proposal absent from Route A's beam is rescored under the exact same Bayesian objective (@eq-bayes) in one batched pass. To handle out-of-vocabulary proper nouns, mixed Full-Pinyin + Jianpin (`半简拼`), and bilingual technical writing without retraining, Route A dynamically injects high-frequency multi-character user entities as multi-token span edges, applies a left-context Cache-LM prior (`+1.10` per repeated non-function entity in $C$, capped at `+2.00`), and performs code-switch boundary splitting with QWERTY recovery—lifting `code_switch_mixed` by *+5.08%* (`88.14%` $arrow.r$ *93.22%*) and pushing solo `139.6 MB` Tier-1 past 94% on Blind Holdout-1010 (*94.06%*).

== Native `SNLM` Sparse Candidate Gathering

Standard causal decoding computes next-token log-probabilities by projecting the final hidden state $bold(h)_t in bb(R)^d$ ($d = 1024$) against the entire tied vocabulary matrix $bold(E) in bb(R)^(|V| times d)$ ($|V| = 36,864$) followed by a full-vocabulary `logsumexp`:
$ log P_theta (y | bold(h)_t) &= bold(h)_t^top bold(e)_y - log Z_theta (bold(h)_t), \ Z_theta (bold(h)_t) &= sum_(v=1)^(|V|) exp(bold(h)_t^top bold(e)_v) $
In syllable-constrained Route A search, however, at any byte offset $p$ only $M$ trie-legal tokens $cal(V)_p subset.eq V$ (typically $M in [8, 180] << 36,864$) match the remaining Pinyin prefix. Evaluating 36,684 illegal logits solely to compute $log Z_theta (bold(h)_t)$ wastes unified-memory bandwidth.

By training Tier-1 with a *Self-Normalizing LM Head (`SNLM`)* penalty @devlin2014fast @andreas2015when anchoring $log Z_theta (bold(h)_t) approx c_Z$ ($c_Z = 12.5219$, achieved standard deviation $sigma(log Z) = 0.1323$), Chime's Metal backend replaces the dense output projection and `logsumexp` with a *sparse candidate row gather*:
$ log hat(P)_theta (y | bold(h)_t) = bold(h)_t^top bold(E)_(cal(V)_p)[y] - c_Z, quad y in cal(V)_p $ <eq-snlm>
Specifically, Chime unions legal candidate IDs across all active beams at offset $p$ into a deduplicated index vector $cal(U)_p$ ($|cal(U)_p| approx 40$–$250$), gathers only those rows from the 8-bit quantized `embed_tokens` table, dequantizes *solely* the gathered slice on Metal, and executes a compact `[B, d] × [|U_p|, d]^T` dot product—eliminating `>99%` of output-head FLOPs and memory traffic. Combined with 12-layer pruning, this reduces per-keystroke incremental `p50` latency to *13.1 ms* and cuts full-sentence Blind-1010 `p50` by `-38.2%` (`148.7` $arrow.r$ *91.9 ms*).

*Portable Full-Stack Zero-MLX Native Metal 3.1 Runtime (`v0.36.0` $arrow.r$ `v0.37.0`).* To eliminate framework graph-construction overhead, `mlx.metallib` residency, C++ runtime linkage, and per-step KV padding/concatenation across heterogeneous beams, Chime replaces MLX across the *entire* inference stack—resident keyboard (`BI-12L SNLM`, Multi-LoRA, `LoraRouterHead`, `SmartPunctHead`, `EAGLE-1L`), optional `Tier-2`, `BidirEditTagger`, `Qwen3-1.7B` Rewrite, and `Qwen3-ASR` (`AudioTower` + 28L Decoder + Dual-Path LoRA + sparse GPU `HotwordBiasTrie`)—with a portable AOT-compiled Metal 3.1 engine (`-std=metal3.1 -mmacosx-version-min=14.0`, ~`130–206 KB` embedded `.metallib`, compatible with all Apple Silicon `M1–M5`, `macOS 14.0+`, and `iOS 17.0+`): *(i)* quantized tensors pack via zero-copy `mmap` into a single `MTLBuffer` (*Single Weight Arena*) alongside one unified GPU-private KV pool, collapsing live keyboard `IOAccelerator` regions by `-97.1%` (`893` $arrow.r$ `26`); *(ii)* interleaving `gate_proj` and `up_proj` rows at load time fuses `silu(gate) * up` directly into the `gate_up` register epilogue (preserving exact `1×` `exp()` count while halving MLP write traffic and removing 12–28 dispatches), paired with residual-fused `o_proj`/`down_proj`, fused GPU `argmax + logsumexp`, 4-SG Split-KV GQA attention, and zero-barrier single-simdgroup `RMSNorm`; *(iii)* compile-time specialized `M = 2..8` zero-spill QMM kernels (aligned with `SPEC_K = 7`, `batch <= 8` single-tile speculative verification) and *Tree-Indexed Paged GQA Attention* execute heterogeneous beams inside a single `MTLComputeCommandEncoder` with zero copy or padding; and *(iv)* idle trimming releases private KV/scratch working sets back to macOS (`239 MB` keyboard idle footprint vs. `263 MB` on MLX). Against MLX on identical `BI-12L` weights (`Apple M5 Pro`, `beam=6`), Blind-1010 improves to *95.35%* (`+0.10%`, `Hit@3 97.43%`) while cutting `p50/p95/p99` latency by *-19.4% / -25.1% / -31.2%* (`83.8` $arrow.r$ *67.5 ms*, `383.8` $arrow.r$ *264.1 ms*; `Dev-1258 p50` *40.7 ms*), reducing active peak `phys_footprint` by *-180.4 MiB (-37.1%)* (`486.7` $arrow.r$ *306.3 MiB*), and slashing total CPU time by *9.75× (-89.7%)* (`104.77` $arrow.r$ *10.75 s*; `10.81×` fewer retired instructions). Removing `crates/mlx`, `mlx-sys`, `libc++`, and `mlx.metallib` in `v0.37.0` further shrinks the `Chime.app` main executable by *-61%* (`28` $arrow.r$ *11 MB*), accelerates `Qwen3-ASR` by *1.1×–6.4×* at 100% verbatim/logprob parity (`RTF 0.0207–0.0279`; `17.7 s` streaming final *119 ms*), and cuts `fn_up` incremental `CausalMelVad` latency to *39–81 μs*.

== Lossless Transition-Indexed Incremental Beam Cache

Interactive typing appends or deletes one keystroke at a time ($k_(1:m) arrow.r k_(1:m+1)$). Naively caching `buckets[1..=reuse_until]` and resuming search at `reuse_until` introduces a subtle structural bug:

#prop-box("Proposition 1 (Cross-Boundary Edge Loss in Bucket Caching)")[
  Let a multi-character token edge $e = (v, Delta b)$ originate at byte position $p < r = "reuse_until"$ and terminate at $q = p + Delta b >= r$. If incremental caching restores only `buckets[1..=r]` and skips expansion of positions $0..r$, every multi-character word spanning the prefix boundary $[p, q)$ is permanently dropped from the search space.
]

For instance, when extending a shared 6-byte prefix into `feikuaidipaoxiang...`, the word `feikuai` (`0..7`) starts at `0 < 6` and ends at `7 >= 6`, causing a naive bucket cache to drop 飞快 completely. Chime resolves Proposition 1 with a *lossless transition-indexed `RouteABeamCache`*: (i) caching activates strictly under monotonic append/backspace prefix relations; (ii) every `BeamHyp` tracks its originating offset `src_pos`; and (iii) only surviving hypotheses ($<= B$ per bucket) archive outgoing transitions in `saved_outgoing[src_pos]`. On reuse up to $r$, Chime replays all `saved_outgoing[p]` with $p < r$ and $q >= r$ into `buckets[q]`—guaranteeing *bit-identical* beam trajectories to cold decoding.

*Channel Prior Calibration & Monotone 3-Tier Single-Character Exhaustiveness.* Practical deployment revealed two subtle interactions between the Bayesian channel and candidate truncation. First, enabling all 11 regional fuzzy-Pinyin mergers (`z/zh`, `in/ing`, etc.) by default widens the legal lattice across homophones and depresses solo `SOUP-50` accuracy on wild open-domain `tail500` by `-1.40%` (`72.00%` vs. *73.40%* when disabled by default), whereas zero-penalty canonical orthography aliasing (`ue` $arrow.l.r$ `ve`, e.g., `lue`/`lve` $arrow.r$ 略, `nuedai`/`nvedai` $arrow.r$ 虐待) introduces zero ambiguity and stays enabled by default. Second, fixed beam/candidate cutoffs (e.g., top-36 truncation plus multi-syllable overflow clipping on ambiguous syllables such as `xian` $arrow.r$ `xi + an`) silently hide mid- and low-frequency single characters (e.g., 妍 at corpus rank `#31` under `yan`, or rare personal-name characters 玙, 晟, 晗). For any Full-Pinyin or 2-key Shuangpin single-syllable query, Chime enforces a *monotone 3-tier tail completion*: *(Tier 1)* neural/lattice top-ranked candidates preserve exact head ordering; *(Tier 2)* every remaining single character in `core.imedict` (`5,714` `(char, pinyin)` entries) is appended in strict descending corpus log-probability order without truncation; and *(Tier 3)* a lazily indexed `OnceLock` table (~`2 ms` one-time init) over all `20,992` Unicode CJK Unified Ideographs (`U+4E00..=U+9FFF`, with heteronym support) appends every remaining valid character strictly after lexicon-ranked entries—guaranteeing 100% single-character reachability with zero head-rank regression.

= Compression, Quantization-Aligned Adaptation & Representation Sharing

== Two-Parent Born-Again 12-Layer Distillation & Same-Basin `SOUP-50`

Scaling Route A from an 8-layer student (`87.8 MB`, `83.66%` Blind-1010) to a 28-layer `Qwen3-14B-Base` distillate (`256.7 MB`, `90.00%`) and then to an 18-layer Block-Influence-pruned @men2024shortgpt `BI-18L` student (`190.3 MB` in `e8_l4`: 8-bit tied embeddings + 4-bit transformer blocks, `group_size = 64`, `92.28%` Blind-1010) exposed a single-pass post-training quantization (PTQ) ceiling (H1–H3, §5.5): neither 40M extra single-pass distillation tokens nor upgrading blocks to 8-bit (`+135 MB`) moved Acc\@1. This posed a sharper question: *can progressive Born-Again distillation, native `SNLM`, 4-bit QAT, and same-basin merging simultaneously cut depth from 18L to 12L and beat `BI-18L`?*

Starting from the domain-calibrated `BI-18L` teacher (after `SNLM` and ListNet margin refinement, `val_top1 = 96.5%`), we prune 6 additional middle layers via Block Influence to retain 12 layers $cal(I)_12 = \{0..5, 7, 9, 14..17\}$ (*139.6 MB* in `e8_l4`, $-26.6\%$ vs. `BI-18L`), and optimize a joint distillation + `SNLM` + Group-64 4-bit QAT objective:
$ cal(L)_"SNLM-KD" &= (1 - beta) cal(L)_"CE" + beta cal(L)_"KL" (p_T || p_theta) \ & quad + lambda_Z (log Z_theta (bold(h)) - c_Z)^2 $ <eq-snlm-loss>

We train two complementary students inside the *same optimization basin*:
1. *Parent A (`18L` $arrow.r$ `12L` Born-Again @furlanello2018born + `SNLM` + 4-bit QAT, 8,000 steps)*: Distilling from the domain-calibrated `BI-18L` teacher achieves tight log-partition stability ($sigma(log Z) = 0.1323$, `val_hom = 90.10%`), immediately surpassing its own 18-layer teacher by *+1.28* points on Blind-1010 (`92.28%` $arrow.r$ *93.56%*) while dropping `p50` latency from `148.7` to `92.6 ms`.
2. *Parent B (Online `Qwen3-14B-Base` $arrow.r$ `12L` initialized from Parent A, 3,000 steps)*: Continuing under a live `14B` teacher raises `val_hom` to *90.76%* (`val_nll = 4.1843`) and hits *100.0%* on blind scientific/medical/legal, polyphone, typo, and Shuangpin categories. However, solo Blind-1010 dips slightly to `93.17%` because $sigma(log Z)$ widens to `0.2574` (introducing mild cross-length segmentation drift) and web-scale `14B` logits slightly dilute colloquial priors.
3. *Same-Basin `SOUP-50` (`50%` Parent A + `50%` Parent B)*: Because Parent B continues directly from Parent A in the same loss basin, linear FP16 weight averaging @wortsman2022modelsoups prior to `e8_l4` quantization reconciles Parent A's tight `SNLM` calibration ($c_Z = 12.5219$) with Parent B's world knowledge at *zero extra inference cost* (§5.3, @tab-soup), lifting solo Blind-1010 to *93.76%* (*94.06%* with dynamic spans) and Blind-10K `Hit@5` to *91.25%*.

== Sub-500 MB Group-64 Affine QAT Tier-2 (`14B-BI-16L`)

Error forensics explain why single-pass batched Tier-2 reranking is disproportionately effective for IMEs: *`BI-12L SOUP-50`'s `Hit@5` already reaches 96.63% on Blind-1010 and 91.25% on Blind-10K*. Over 91%–96% of target sentences are already inside Tier-1's top-5 beam, needing only richer world knowledge to promote to rank 1. While an off-the-shelf 4-bit `Qwen3-4B-Base` Tier-2 (`2.27 GB`) lifts `BI-18L` to `94.36%`, its gigabyte footprint and `147 ms` `p50` latency strain client memory budgets.

We compress Tier-2 below 500 MB (*481.3 MB*, `4.7×` smaller than `4B`) via three components:
1. *Block-Influence Pruning & Lossless Vocabulary Reduction*: Starting from `Qwen3-1.7B-Base` (28 layers, 151,936 tokens), we retain 16 layers $cal(I)_"T2" = \{0..7, 9, 10, 16..20, 27\}$ and prune the vocabulary to a lossless *44,672-token* Chinese-English subset covering 100% of active BPE merges.
2. *Two-Phase Online `14B` Distillation + Exact Group-64 Affine QAT (@fig-qat-heads (a))*: In Phase 1 (steps `1..3200`), BF16 online distillation from `Qwen3-14B-Base` reaches `0.9024` BF16 KL, but post-training 4-bit quantization degrades KL to `1.0010` (*+0.0986 nats* gap). Entering Phase 2 (steps `3201..4000`) with exact Group-64 4-bit affine QAT @jacob2018quantization (matching MLX's runtime affine quantizer) collapses the 4-bit KL gap *20×*—from `0.0986` down to *0.0049 nats* (`0.9063` BF16 vs. `0.9112` 4-bit) in 800 steps.
3. *Margin-Gated Single-Pass Fusion & Grammatical Guard*: Tier-2 triggers *only* when Tier-1's top-2 score margin falls below a Dev-calibrated threshold:
$ Delta s = s_1 - s_2 < tau quad (tau = 2.2) $ <eq-gate>
On escalation (just *14.5%* of Blind-1010), Chime prefills $C$ once into a shared prefix cache, scores all $K=5$ candidates in one batched `[5, L_max]` Metal forward pass, and blends log-probabilities linearly:
$ S_"final" (c_i) &= (1 - alpha) ell_"T1" (c_i) + alpha ell_"T2" (c_i) \ & quad + c_"chan" (c_i) + c_"extra" (c_i) $ <eq-blend>
with $alpha = 0.45$ and a `{的, 地, 得}` grammatical guard preventing web-LLM particle regressions.

#figure(
  fig-scaling-and-transfer(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Multi-LoRA Kernel Fusion & Q4-Manifold Alignment.* *(a)* 6-candidate Metal latency (`p50`, ms) across $K=0..6$ Rank-8 adapters: Rank-Stacked GEMM Fusion + Batched KV-Gather flatten the $O(K)$ launch ramp from `10.74 ms` to *1.41 ms* (*7.60× speedup*, $+39.4 thin mu"s"$/adapter). *(b)* Classical validation NLL vs. scale $gamma$: zero-shot mounting of an FP16-trained LoRA onto 4-bit weights overshoots base at $gamma=1.0$ (`6.117` vs. `6.041`), whereas *Q4-Manifold Aligned LoRA* training directly on dequantized runtime weights eliminates overshoot (`-0.301 nats` on 18L; extended to *$-0.487$ nats* on 12L `SNLM`-anchored `SOUP-50` in `4.14 MB`).
  ],
) <fig-scaling>

== Q4-Manifold & `SNLM`-Anchored Rank-Stacked Multi-LoRA

To specialize Chime for classical literature, developer prose, or personal corpora without duplicating the 139.6 MB backbone, modular `.imepack` cartridges pair a zero-copy lexical slice with Rank-8 FP16 LoRA adapters @hu2022lora across all 7 transformer projections:

1. *Rank-Stacked GEMM Fusion*: Concatenating $K$ mounted adapters along the rank axis $R = 8K$ at mount time collapses $O(K)$ sequential kernel launches into *two* batched Metal GEMMs per projection:
$ Delta bold(y) = ((bold(x) bold(A)_"cat"^top) circle.tiny bold(g)(C, a)) bold(B)_"cat"^top $ <eq-lora>
cutting $K=6$ adapter latency from `10.74 ms` to *1.41 ms* (*7.60× speedup*, @fig-scaling (a)).
2. *Q4-Manifold & `SNLM` Anchoring*: Mounting an FP16-trained LoRA directly onto 4-bit quantized base weights causes severe scale overshoot (@fig-scaling (b)) because the adapter never observes quantization noise $bold(E)_Q = hat(bold(W)) - bold(W)$. Training LoRA directly on dequantized runtime weights $hat(bold(W))$ eliminates overshoot. Crucially, under our `SNLM` backbone, unconstrained LoRA fine-tuning drifts $log Z_theta (bold(h))$ away from $c_Z = 12.5219$, corrupting sparse candidate scores. Including the `SNLM` variance anchor during LoRA training preserves log-partition calibration while shrinking each 12-layer adapter by $-33\%$ (`6.2` $arrow.r$ *4.14 MB*) and reducing held-out NLL by *$-0.487$ nats* on classical literature (`5.6989` $arrow.r$ `5.2115`), *$-0.089$ nats* on developer prose (`3.9680` $arrow.r$ `3.8795`), and *$-0.401$ nats* on an 815K-character personal essay corpus. A *Couplet-Aware Simplex Router* bounds concurrent scales to $gamma_k <= 0.80, sum_k gamma_k <= 0.90$ to prevent cross-register superposition drift.

#figure(
  fig-qat-and-heads(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *Sub-500 MB QAT Tier-2 & Shared-State Predictive Heads.* *(a)* Two-phase online `Qwen3-14B-Base` $arrow.r$ `BI-16L` (`481.3 MB`) distillation: entering Group-64 4-bit Affine QAT at step 3,201 collapses the BF16-vs-4-bit teacher KL gap *20×* from `+0.0986` to *0.0049 nats*. *(b)* Reusing Tier-1's final 12L hidden state $bold(h)_t$: recurrent `EAGLE-1L` (`8.3 MB`) reaches *80.36% Top-5* agreement (`+28.5%` over 4-head parallel Medusa), while `SmartPunctHead` (`1.1 MB`, `<0.2 ms`) reaches *96.45%* `NONE` and *73.95%* `？` F1.
  ],
) <fig-qat-heads>

== Shared-Representation Heads & Cross-Modal Mixed-Precision Generalization

*Shared-State Auxiliary Heads (`<9.4 MB`, Zero Keystroke Blocking).* Upon committing candidate $Y$, Tier-1 has already materialized its final 12-layer hidden state $bold(h)_t in bb(R)^(1024)$. Reusing $bold(h)_t$ powers two preemptible post-commit predictive heads with zero overhead on active typing:
- *`EAGLE-1L` Recurrent Continuation (`8.27 MB`, 4-bit)*: Independent parallel Medusa-style bottleneck heads achieved only `32.19%` Top-1 / `51.89%` Top-5 agreement on step-1 continuation due to token-to-token feature uncertainty. Following `EAGLE` @li2024eagle, training a single compact Qwen3 layer ($d = 1024, d_"ff" = 2048$) conditioned on $bold(W)_"fc" lr(["embed"(y_t) ; bold(h)_t])$ against the frozen `SOUP-50` backbone and reusing Tier-1's tied embeddings boosts agreement by *+21.3% Top-1* (*53.51%*) and *+28.5% Top-5* (*80.36%*, @fig-qat-heads (b)), decoding up to 4 tokens under calibrated confidence gates (`p_1 >= 0.12`, `p_step >= 0.20`, `p_avg >= 0.18`).
- *`SmartPunctHead` (`1.06 MB`, FP16, `<0.2 ms`)*: A 2-layer MLP (`1024` $arrow.r$ `512` $arrow.r$ `7`) predicts `{NONE, ，, 。, ？, ！, 、, ；}` directly from $bold(h)_t$. Notably, formal pre-packed web corpora contained *zero* instances of `？`, `！`, or `；`; switching to streaming expressive dialogue and educational prose (`BelleGroup + FineWeb-Edu-Chinese`, 2,500 steps) activated all 7 classes (`NONE 96.45%`, `？ 73.95%`, `， 64.59%`, `。 63.07%`, macro punct F1 `53.97%`, @fig-qat-heads (b)).

*Cross-Modal Generalization, 51.6K Lossless Vocabulary Compaction & 3-Bit Decoder QAT.* To test whether our tied-embedding mixed-precision principle (`e8_l4`) generalizes beyond text Pinyin LMs, we applied the same pure-Rust Metal runtime (`chime-mlx`) to `Qwen3-ASR-0.6B` and `Qwen3-ASR-1.7B`—combining a 128-bin Slaney Whisper log-mel frontend @radford2023whisper, an Audio Transformer (`AuT`) with block-diagonal 8.0 s windowed attention (`n_window_infer = 800`), and a 28-layer `Qwen3` decoder with tied `embed_tokens/lm_head`. Quantizing `0.6B` (`group_size = 64`) revealed the *exact same* rare-token bottleneck (@tab-voice): uniform 4-bit (`a4e4d4`, `449.1 MB`) and even 8-bit encoder + 4-bit embeddings (`a8e4d4`, `539.2 MB`) corrupted rare cross-lingual technical tokens (`Qwen3` $arrow.r$ `鲲`), whereas elevating *solely* the tied embedding table to 8-bit while keeping both encoder and decoder blocks at 4-bit (`a4e8d4`, *526.9 MB*, $-66.3\%$ vs. FP16) restores 100% FP16 transcription parity. On the execution side, five unified `chime-mlx` optimizations—*single-pass batched windowed `AuT`*, *256-token chunked pre-allocated `KvCache`*, *double-buffered `async_eval` pipelining*, *fused `qkv_proj` + `gate_up_proj` weights* (`-84` Metal GEMM dispatches/token across 28 layers), and *on-GPU `lm_head_top1` argmax* (`8-byte` readback)—cut end-to-end ASR latency by *19.0%–26.0%* (`RTF 0.0111–0.0135`) at bit-exact parity (@tab-voice). Pushing vocabulary compaction further from `151,936` to a lossless *51,648-token* Chinese-English subset (`2.94×` smaller `lm_head`) and extending QAT on `Qwen3-ASR-1.7B` to *Group-64 3-bit Decoder STE QAT + 6-bit embeddings (`a4e6d3`)* shrinks the `Pro 1.7B` pack by *$-27\%$* (`1.16 GB` $arrow.r$ *853 MiB* unpacked / `807 MiB` zip) while accelerating inference *4.4%* over 4-bit (`355.4` $arrow.r$ *339.8 ms/utt*) and preserving *100.0%* punctuation across `FLEURS` and `ASCEND` (`5.02%` `FLEURS` CER, `75/75` `Deliver-75`); the same `51.6K` compaction shrinks the `Wave 10` `a8e8d4` `0.6B` pack by `-72 MiB` to *486 MiB* (`~10%` faster).

== Offline Voice Pipeline: `CausalMelVad v2`, Lossless Pass 1 & `3 ms` Bounded `BidirEditTagger`

Raw acoustic ASR is insufficient for real-world desktop dictation: spontaneous speech contains leading/trailing room silence, stacked hesitation fillers, mid-clause pause periods, implicit restatements, and cross-utterance in-place revisions. Legacy systems pile on brittle regex rules (Chime's early postprocessor exceeded 1,184 lines) or attempt single-pass end-to-end rewriting inside ASR. Both fail due to two structural contradictions:

#prop-box(
  "Design Principle 1 (Decoupled Acoustic–Delivery Self-Reuse)",
  [Single-pass ASR rewriting faces two irreconcilable trade-offs: *(i) Prefix-Lock vs. Global Rewrite*—streaming `LocalAgreement-2` caching freezes early tokens to keep latency low, preventing retrospective edits when a speaker backtracks late in an utterance; and *(ii) Context-Echo Contamination*—injecting prior committed prose (`prev:`) into an audio-conditioned decoder causes silence-onset prompt echoes and copies prior sentences into live dictation. Decoupling pure acoustic transcription (*Pass 1*) from text-only global delivery (*Pass 2*) resolves both trade-offs with zero prior-sentence leakage.],
)

#figure(
  fig-voice-deliver(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *End-to-End Offline Voice Pipeline (Chime Deliver v2).* A bundled `78.2 KiB` pure-Rust CPU `CausalMelVad v2` (`1.39–8.58 ms`) trims dead air and long pauses before *Pass 1* runs pure acoustic decoding (`51.6K`-vocab `0.6B` / `Pro 1.7B` `a4e6d3`) with *lossless `PreviewVerifyDrafter`* final flush (`forced_len = 0`, 100% cold-exact). For all `[APPEND]`/`[NOOP]` utterances, *Pass 2A* runs a single unmasked bidirectional forward pass on the `74.4 MiB` 6-layer *`BidirEditTagger`* (*3.06 ms* avg, bounded copy/delete/punct + bilinear `<0.5 ms` cross-lingual Phonetic RAG pointer, Proposition 2), while explicit cross-sentence `[REWRITE]` routes to *Pass 2B* on the `0 MB`-overhead resident ASR decoder with Cursor-Guided `PLD`.
  ],
) <fig-deliver>

*Physical-Domain Acoustic Frontend: `78.2 KiB` Pure-Rust CPU `CausalMelVad v2`.* Before Pass 1 touches Metal, a bundled *39,650-parameter* (`78.2 KiB` FP16) causal neural VAD (`Conv1d(128` $arrow.r$ `48, k=3)` $arrow.r$ `SiLU` $arrow.r$ `Conv1d(48` $arrow.r$ `48, k=3)` $arrow.r$ `SiLU` $arrow.r$ `GRU(48` $arrow.r$ `48)` $arrow.r$ `Linear(48` $arrow.r$ `2)`) scores 128 STFT log-power bins every `10 ms` ($n_"fft" = 400 = 16 times 25$ zero-dependency Cooley-Tukey FFT, $"hop" = 160$) to emit `[speech_prob, eou_prob]` entirely on CPU (`1.39–8.58 ms` with zero Metal GPU contention). Trimming leading/trailing dead air and compressing `>900 ms` pauses with a `180 ms` safety margin (while preserving $>= 8$ s streaming `AuT` caches) cuts `-970 ms` of dead air on 7.1 s recordings while maintaining *6/6 (100%)* bit-exact transcripts on real MacBook dictation. Crucially, training only on synthetic white noise induced a severe *sim-to-real spectral shortcut* (`tail_sp = 0.99` on real MacBook $1\/f$ room ambience, H7); retraining across $1\/f$ pink room noise, $1\/f^(1.5)$ HVAC/fan rumble, keystrokes, `15%` pure-noise negatives, and wide Mac-mic gains ($"peak" in [0.008, 0.85]$) eliminated false triggers completely.

*Pass 1: Pure Acoustic Draft & Lossless Speculative Final Flush (`PreviewVerifyDrafter`).* Pass 1 processes 16 kHz PCM strictly isolated from `prev:` prose (`SilEcho = 0/10`). While live streaming preview uses `LocalAgreement-2` `StreamCache` (`2.09×` faster than cold decoding), teacher-forcing unverified mid-speech prefixes on final key-up (`is_final = true`) can lock in pause-boundary hallucinations. Chime eliminates this failure mode by setting `forced_len = 0` on final flush and passing the full preview token sequence into a unified *`PreviewVerifyDrafter`* that verifies the draft in parallel Metal batches—preserving fast-path flush latency while mathematically guaranteeing *100% bit-exact equivalence* with cold full-audio greedy decoding.

*Pass 2 Evolution: From Same-Model AR Self-Deliver (`PLD`, `31–107 ms`) to Bounded `3.06 ms` `BidirEditTagger`.* Under *Chime Deliver Protocol v1*, reusing the resident 28-layer ASR decoder (`0 MB` extra RAM) for a text-only global second pass (`mode: deliver`) over `(terms, prev, draft)` emits a MECE three-action algebra: `[APPEND]<text>`, `[REWRITE]<text>` (applied via zero-flicker minimal UTF-16 suffix diff over rolling 1–3 sentences `<= 160` UTF-16 code units, safety-downgraded to `[APPEND]` if `prev` is absent), or `[NOOP]`. Because Pass 2 copies 75–95% of tokens monotonically from `(prev, draft)`, zero-weight *Cursor-Guided Prompt-Lookup Speculative Decoding (`PLD`)* (`K = 6`, fixed `L = 7` Metal shape, $O(1)$ `KvCache::offset` rewind) accelerates AR Pass 2 *1.32×–1.91×* (`204.0` $arrow.r$ *107.1 ms* on 163-char dictation; `48.6` $arrow.r$ *31.2 ms* on hard negatives) at 100% bit-exact greedy parity.

Yet even PLD-accelerated autoregressive Pass 2 retains two structural drawbacks for everyday `[APPEND]` dictation: $O(L)$ decode latency and non-zero risk of unconstrained generative failure (QA fabrication, English script wipeout, or premature EOS truncation). Inspired by sequence edit-tagging @malmi2019lasertagger, we introduce *`BidirEditTagger`*—a *6-layer unmasked bidirectional `Qwen3-0.6B`* (`51,648`-token vocab, `BF16` embeddings/heads + 4-bit transformer blocks, *74.4 MiB* packaged) that processes the concatenated draft atoms $a_(1:A)$ and retrieved RAG terms $e_(1:E)$ ($E <= 16$, $S <= 384$) in *one parallel Metal forward pass* (*3.06 ms* average; *4.6 ms* on 163-char dictation—*23.3× faster than `PLD`* and *44.3× faster than unaccelerated AR Pass 2*):
$ u_i &= arg max_(u in {"KEEP", "DEL", "SUB_B", "SUB_I"}) f_"act" (bold(h)_(a_i)), \
  p_i &= arg max_(p in Sigma_P union {diameter}) f_"pnc" (bold(h)_(a_i)), \
  pi_i &= arg max_(j in {1..E}) (bold(W)_q bold(h)_(a_i))^top (bold(W)_k bold(h)_(e_j)) $ <eq-edit-tagger>
where $Sigma_P = \{text("，"), text("。"), text("？"), text("！"), text("、"), text("；")\}$, $bold(W)_q, bold(W)_k in bb(R)^(256 times d)$ form an open-vocabulary bilinear entity pointer (with `SUB_B`/`SUB_I` structurally masked off when $E = 0$), and an utterance-level router $f_"utt" (bold(h)_"bos")$ classifies `{APPEND, ABORT_NOOP, REWRITE_PREV}`—invoking the `0 MB`-overhead resident AR Pass-2 decoder *exclusively* when `REWRITE_PREV` fires with intact `prev`.

#prop-box(
  "Proposition 2 (Structural Non-Fabrication & Bounded-Edit Invariant)",
  [Let $cal(A)(D) = (a_1, dots, a_A)$ be the atom sequence of Pass-1 acoustic draft $D$, $Sigma_P$ the fixed 6-symbol punctuation alphabet, and $E$ the retrieved phonetic-RAG term set. Under `BidirEditTagger` (@eq-edit-tagger), every realized `[APPEND]` output lies strictly in the bounded regular language $(cal(A)(D) union E union Sigma_P)^*$ under monotonic atom traversal—making out-of-context LLM question-answering fabrication, ungrounded cross-script wipeout, and unconstrained premature EOS truncation *structurally impossible* by construction (`16/16` Apple Silicon Gate-5 invariants verified).],
)

*Protocol-Driven Teacher Synthesis, Anti-Echo QAT & Bilingual Acoustic Distillation (Waves 5–15).* For the resident ASR + AR `[REWRITE]` backbone, we build a seven-mode `Qwen3-8B` teacher factory (`74K` pairs + `75` disjoint evals) spanning messy-spoken $arrow.r$ clean written pairs, multi-sentence `[REWRITE]` repairs, conversational hard negatives, context-aware bilingual ITN (`Wave 6`, `v0.20.0`, `4-bit`, `61 ms` vs. preserved idioms `一心一意` and vague counts `一两个`), and syntactic mid-phrase pause-period stress tests, paired with strict factual-fidelity length gating and `FLEURS` `raw_transcription` comma preservation. Training in a *single clean run* from untouched `Qwen3-ASR` with *`4×` action-prefix loss weighting* (preventing late-step action drift), *`2,000` 8-voice bilingual technical audio clips*, and *Joint Group-64 Anti-Echo QAT* (`35%` audio + silence anti-echo replay alongside `65%` `1.7B` distillation) eliminates both stacked-LoRA PTQ outliers (`5.11%` `FLEURS` CER) and naive-QAT silence-prior forgetting (`4/10` $arrow.r$ *0/10* `SilEcho`), while same-basin `SOUP-2` (`s1200 + s2400`) cuts pre-QAT 4-bit `FLEURS` CER by `-0.74%` (`5.18%` $arrow.r$ *4.44%*).

*Closed-Loop Offline Cross-Lingual Phonetic RAG (`< 0.5 ms`).* Four zero-cloud feedback channels continuously populate a local SQLite personal memory indexed by both Mandarin fuzzy-syllable signatures (with heteronym + 1-syllable near-phonetic matching: `受精体` $arrow.r$ `瘦金体`, `圣下门` $arrow.r$ `上下文`) and cross-lingual consonant-skeleton / digit alignment (`第八个` $arrow.r$ `debug`, `克莱德` $arrow.r$ `Clade`, `四比特` $arrow.r$ `4-bit`, `Laria` $arrow.r$ `Lyria`) in `< 0.5 ms` with zero per-word hardcoding: *(1)* `[REWRITE]` token-boundary entity diffs (`F1` $arrow.r$ `Fn`), *(2)* Selection-as-Replace overrides, *(3)* passive 20 s keyboard Backspace+retype phonetic repairs, and *(4)* pre-speech extraction of high-information document entities (`log P < -4.25` or OOV). Retrieved terms feed `BidirEditTagger`'s bilinear pointer (@eq-edit-tagger) directly.

= Experiments & Analysis

== Strictly Decontaminated 12,268-Query Evaluation Suite

All measurements execute natively in Rust on an Apple M5 Pro (`mlx-rs 0.34`, Metal GPU, single-actor execution, `beam_width = 8`):
- *Dev-1258*: 1,258 curated queries spanning 17 linguistic categories (spoken chat, classifiers, 的/地/得, verbal complements, homophones, polyphones, code-switching, Shuangpin, fuzzy rhymes, QWERTY typos, classical idioms).
- *Blind Holdout-1010*: 1,010 unseen whole sentences across 16 domains (0% sentence overlap with Dev-1258; all benchmark 5/8-grams excluded from neural training; rows never inspected during development).
- *Blind Holdout-10K*: 10,000 strictly blind open-domain sentences covering standalone prose, contextual dialogue, contextual single characters, polyphone heteronyms, and motor typos (paired with a 1,000-row stratified `dev10k_mini` split for fast ablations).

#figure(
  fig-evolution-and-pareto(),
  kind: image,
  scope: "parent",
  placement: top,
  caption: [
    *(a)* End-to-end Top-1 accuracy progression across Chime architectural stages: moving from Stage-2 reranking (`6L`/`8L`) to Route A (`8L`/`28L`), `BI-18L`, `18L + 4B`, and finally *`BI-12L SOUP-50 + SNLM` + 481 MB `14B-BI-16L` QAT* lifts Blind Holdout-1010 from `71.39%` to *94.55%* (*+23.16* points). *(b)* Blind-1010 Pareto frontier (Acc\@1 vs. `p50` latency): solo `139.6 MB` `BI-12L SNLM` reaches *94.06%* at *91.9 ms*, while adding *481 MB* `14B-BI-16L` QAT surpasses `18L + 2.27 GB 4B` (*94.55%* vs. `94.36%`) at *36% lower p50* (`93.4 ms`) and *4.7× smaller* Tier-2 footprint.
  ],
) <fig-evol>

== Main Architectural Results

@tab-main and @fig-evol chart the full architectural progression across all three evaluation suites:

#figure(
  table(
    columns: (2.12fr, 0.78fr, 0.62fr, 0.62fr, 0.62fr, 0.62fr, 0.66fr),
    align: (left, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 3.1pt, y: 3.3pt),
    toprule,
    [], [], table.cell(align: center)[*Dev-1258*], table.cell(colspan: 2, align: center)[*Blind Holdout-1010*], table.cell(colspan: 2, align: center)[*Blind Holdout-10K*],
    [*Architectural Configuration*], [*Size*], [*Acc\@1*], [*Acc\@1*], [*p50*], [*Acc\@1*], [*Hit\@5*],
    midrule,
    [Stage-1 `CHIMED02` Lattice Only], [0 MB], [67.41%], [42.87%], [$< 1$ ms], [—], [—],
    [6L Stage-2 Reranker + Packs], [64.2 MB], [85.85%], [71.39%], [—], [—], [—],
    [8L 36K Stage-2 Reranker], [87.8 MB], [89.51%], [75.84%], [—], [66.45%], [—],
    [8L 36K *Route A Bayesian Beam*], [87.8 MB], [91.49%], [83.66%], [—], [75.31%], [87.58%],
    [28L `14B`-Distilled Route A], [256.7 MB], [93.16%], [90.00%], [\~240 ms], [79.70%], [87.36%],
    [`BI-18L` (`e8_l4`) Dual-Proposal], [190.3 MB], [93.80%], [90.59%], [141.6 ms], [80.93%], [90.58%],
    [`BI-18L` + Lossless Cache & Fixes], [190.3 MB], [95.31%], [92.28%], [148.7 ms], [81.55%], [91.05%],
    [`BI-18L` + Two-Tier `4B` (4-bit)], [190M + 2.27G], [95.63%], [94.36%], [147.0 ms], [*#h10k-t2-acc%*], [#h10k-t2-hit5%],
    [`BI-12L SOUP-50 + SNLM` Solo], [139.6 MB], [95.31%], [93.76%], [*91.9 ms*], [82.07%], [*91.25%*],
    [`BI-12L` + `14B-BI-16L` QAT], [140M + 481M], [*96.26%*], [94.36%], [93.4 ms], [—], [—],
    [*`BI-12L` Solo + DynEnt & CS*], [*139.6 MB*], [95.31%], [*94.06%*], [*91.9 ms*], [—], [—],
    [*`BI-12L` + `16L` QAT + DynEnt*], [*140M + 481M*], [96.10%], [*94.55%*], [*93.4 ms*], [—], [—],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *End-to-End Evaluation across 12,268 Strictly Decontaminated Queries* (native Rust + Apple Silicon Metal, `beam_width = 8`). Switching from Stage-2 reranking to Route A yields an immediate `+7.82` point leap (`8L`). Compressing `BI-18L` to `139.6 MB` `BI-12L SOUP-50 + SNLM` cuts footprint `-26.6%` and `p50` `-38.2%` while lifting solo Blind-1010 to *94.06%* (`MRR 0.9530`) and Blind-10K `Hit@5` to *91.25%* (`p99 769.9 ms` = `4.33×` faster than `18L + 4B`). Pairing with *481.3 MB* `14B-BI-16L` QAT reaches a record *94.55%* Blind-1010 (*MRR 0.9560*, `14.5%` escalation) at *36% lower p50* (`93.4 ms`) than `18L + 2.27 GB 4B`.
  ],
) <tab-main>

Three structural takeaways stand out from @tab-main:
1. *Decoding Formulation Dominates Parameter Count*: Replacing Stage-2 reranking with Route A on the *exact same* `87.8 MB` 8-layer model lifts Blind-1010 by *+7.82* points (`75.84%` $arrow.r$ `83.66%`) and Blind-10K by *+8.86* points (`66.45%` $arrow.r$ `75.31%`), confirming that lattice recall—not neural capacity—bottlenecks rerank-only IMEs.
2. *Solo 12-Layer `SNLM` Breaks the 18-Layer Frontier*: Without any Tier-2 model, `139.6 MB` `BI-12L SOUP-50 + SNLM` outperforms `190.3 MB` `BI-18L` by *+1.78* points on Blind-1010 (`92.28%` $arrow.r$ *94.06%*, `MRR 0.9530`, with `code_switch_mixed` climbing *+5.08%* to *93.22%*), beats `18L + 2.27 GB 4B` in Blind-10K `Hit@5` (*91.25%* vs. `91.05%`), and cuts Blind-10K `p50` *2.14×* (`193.8` $arrow.r$ *90.5 ms*) and `p99` *3.09×* (`2,381` $arrow.r$ *769.9 ms*), with incremental per-keystroke `p50` at *13.1 ms*.
3. *Sub-500 MB QAT Cascade Beats `2.27 GB 4B`*: Escalating only *14.5%* of queries (`+1.5 ms` median overhead: `91.9` $arrow.r$ *93.4 ms*), `481.3 MB` `14B-BI-16L` achieves *94.55%* Blind-1010 (*MRR 0.9560* vs. `0.9531` for `18L + 4B`) at *36% lower `p50`* (`93.4` vs. `147.0 ms`) and *41% lower `p99`* (`429.7` vs. `722.6 ms`). Four blind domains reach *100.00%* (`science_medical_legal`, `polyphone_context`, `idioms_classics`, `shuangpin_schemes`), while `homophone_minimal_pairs` reaches *98.08%* and `qwerty_motor_typos` / `fuzzy_dialect` hit *97.50%*.

== Component Ablations: Soup, Two-Tier Gating & Cross-Modal ASR

*Two-Parent Same-Basin Soup (@tab-soup).* Neither parent alone achieves the optimal calibration–knowledge balance: Parent A (`18L` $arrow.r$ `12L`, `logZ_std 0.132`) hits `93.56%` Blind-1010, whereas Parent B (`14B` $arrow.r$ `12L`, `logZ_std 0.257`) trades tighter calibration for world knowledge (`93.17%`). Equal-weight merging (`SOUP-50`) strictly dominates both parents (*93.76%* pre-DynEnt, *94.06%* with dynamic spans) at identical size and latency.

#figure(
  table(
    columns: (2.05fr, 0.62fr, 0.72fr, 0.72fr, 0.66fr),
    align: (left, right, right, right, right),
    stroke: none,
    inset: (x: 3.4pt, y: 3.2pt),
    toprule,
    [*Tier-1 `BI-12L` Born-Again Soup & DPO Ablation*], [*Size*], [*Dev-1258*], [*Blind-1010*], [*p50*],
    midrule,
    [`BI-18L` Baseline (`e8_l4`)], [190.3 MB], [95.31%], [92.28%], [148.7 ms],
    [Parent A: `18L` $arrow.r$ `12L` Born-Again (`logZ_std 0.132`)], [139.6 MB], [*95.39%*], [93.56%], [92.6 ms],
    [Parent B: `14B` $arrow.r$ `12L` Online (`logZ_std 0.257`)], [139.6 MB], [94.91%], [93.17%], [*90.5 ms*],
    [`SOUP-35` (65% A + 35% B)], [139.6 MB], [95.23%], [93.56%], [95.0 ms],
    [*`SOUP-50` (50% A + 50% B, base decoder)*], [*139.6 MB*], [95.31%], [*93.76%*], [91.9 ms],
    [`SOUP-50` + Beam-DPO (`beta=0.12`, +`16L` T2)], [139.6 MB], [—], [94.16%#super[†]], [94.2 ms],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Same-Basin `BI-12L` Born-Again Soup & Beam-DPO Ablation* (native Metal `beam_width = 8`, pre-DynEnt decoder). Merging `18L` $arrow.r$ `12L` (`SNLM` calibration) and `14B` $arrow.r$ `12L` (world knowledge) in a shared basin beats both parents and lifts solo Blind-1010 by `+1.48` points over `BI-18L` at `-26.6%` footprint. #super[†]Evaluated with `481 MB 14B-BI-16L` T2 (`94.16%` vs. `94.36%` for clean `SOUP-50` + `16L`).
  ],
) <tab-soup>

*Two-Tier Cascade Matrix & Gated Synergy (@tab-t2).* Across five Tier-2 backbones, `12L + 481 MB 14B-BI-16L` sits within *0.40%* of a `1.96 GB` vocab-pruned `Qwen3-4B-44.7K` reference (`94.55%` vs. `94.95%`) at one-quarter the footprint. On `dev10k_mini`, confidence-gated blending strictly beats 100% standalone `4B` replacement (`84.90%` vs. `83.00%`, `+1.90` pts; up to `85.20%` at $tau = 3.5$), confirming genuine two-tier ensemble synergy, while the `{的, 地, 得}` grammatical guard lifts `de_di_de_zai` from `93.0%` to *98.0%* on Dev (`96.0%` on Blind).

#figure(
  table(
    columns: (1.58fr, 0.50fr, 0.54fr, 0.62fr, 0.62fr, 0.78fr),
    align: (left, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.2pt, y: 3.1pt),
    toprule,
    [*Two-Tier Configuration*], [*T2 MB*], [*Esc.%*], [*Blind*], [*MRR*], [*p50*],
    midrule,
    [`BI-18L` Solo], [0], [0.0%], [92.28%], [0.9409], [148.7 ms],
    [`BI-18L` + `1.7B` ($tau=3.0$)], [984], [18.7%], [93.96%], [0.9525], [155.3 ms],
    [`BI-18L` + `4B` ($tau=3.0$)], [2,270], [18.7%], [94.36%], [0.9531], [147.0 ms],
    [`BI-12L` Solo (`SOUP-50`)], [0], [0.0%], [93.76%], [0.9505], [*91.9 ms*],
    [`BI-12L` Solo (+ DynEnt)], [0], [0.0%], [94.06%], [0.9530], [*91.9 ms*],
    [`BI-12L` + `14B-BI-16L`], [481], [14.8%], [94.36%], [0.9543], [93.4 ms],
    [*`BI-12L` + `16L` + DynEnt*], [*481*], [*14.5%*], [*94.55%*], [*0.9560*], [*93.4 ms*],
    [_Ref:_ `12L` + `4B-44.7K`], [_1,960_], [_14.8%_], [_94.95%_], [_0.9580_], [_104.6 ms_],
    bottomrule,
  ),
  placement: top,
  caption: [
    *Two-Tier Cascade Matrix on Blind Holdout-1010* (all guarded with `{的, 地, 得}`). `12L + 481 MB 14B-BI-16L` ($tau=2.2, alpha=0.45$) reaches *94.55%* (*MRR 0.9560*)—surpassing `18L + 2.27 GB 4B` at *4.7× smaller* Tier-2 footprint and *36% lower p50*.
  ],
) <tab-t2>

*Cross-Modal ASR Mixed-Precision & Metal Runtime Ablations (@tab-voice).* Both panels of @tab-voice confirm our §4.4 findings: protecting tied embeddings at 8-bit (`a4e8d4`) is necessary and sufficient to preserve rare bilingual tokens (`Qwen3`) at `3.0×` lower weight size than FP16, while batched windowed `AuT`, chunked `KvCache`, and `async_eval` pipelining reduce warm Metal ASR inference latency by *19.0%–26.0%* (`RTF 0.0127–0.0135`, bit-exact parity).

#figure(
  table(
    columns: (1.76fr, 0.72fr, 0.78fr, 0.88fr, 0.96fr),
    align: (left, right, right, right, left),
    stroke: none,
    inset: (x: 4.0pt, y: 3.0pt),
    toprule,
    table.cell(colspan: 5, align: left)[*(a) Tied-Embedding Mixed-Precision Ablation (`Qwen3-ASR-0.6B`, `group_size = 64`)*],
    [*Quantization Scheme*], [*Weights*], [*Peak RAM*], [*Mean RTF*], [*Rare Token (`Qwen3`)*],
    midrule,
    [`fp16` (Reference)], [1,564.9 MB], [1.89 GB], [0.0338], [`Qwen3` (exact)],
    [`a4e4d4` (AuT 4 / Emb 4 / Dec 4)], [449.1 MB], [0.81 GB], [0.0258], [#text(fill: rgb("#be123c"))[Degraded (`鲲`)]],
    [`a8e4d4` (AuT 8 / Emb 4 / Dec 4)], [539.2 MB], [0.90 GB], [0.0276], [#text(fill: rgb("#be123c"))[Degraded (`鲲`)]],
    [*`a4e8d4` (AuT 4 / Emb 8 / Dec 4)*], [*526.9 MB*], [*0.88 GB*], [*0.0277*], [*`Qwen3` (matches FP16)*],
    midrule,
    table.cell(colspan: 5, align: left)[*(b) Pure-Rust Metal Runtime Optimizations (`a4e8d4`, Apple M5 Pro, 100% Token Parity)*],
    [*Utterance Benchmark*], [*Dur.*], [*Baseline*], [*Optimized*], [*Latency Delta*],
    midrule,
    [`mix_dev2` (Bilingual Dev)], [7.5 s], [125.5 ms (`0.0167`)], [*101.6 ms (`0.0135`)*], [*-19.0%*],
    [`mix_ai` (Tech + Context Bias)], [9.2 s], [145.8 ms (`0.0159`)], [*116.4 ms (`0.0127`)*], [*-20.2%*],
    [`zh_long` (Long Chinese Prose)], [19.3 s], [345.6 ms (`0.0180`)], [*255.9 ms (`0.0133`)*], [*-26.0%*],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Cross-Modal Validation on `Qwen3-ASR-0.6B`.* *(a)* Elevating only tied `embed_tokens/lm_head` to 8-bit (`a4e8d4`) mirrors text Pinyin `e8_l4`, eliminating rare-token collapse (`Qwen3` $arrow.r$ `鲲`) even where an 8-bit audio encoder (`a8e4d4`) fails. *(b)* Single-pass batched windowed `AuT`, 256-token chunked `KvCache`, and double-buffered `async_eval` pipelining achieve `RTF 0.0127–0.0135` (`-19.0%` to `-26.0%`, RTF in parentheses).
  ],
) <tab-voice>

== Voice Pipeline, Sub-4-Bit QAT, `BidirEditTagger` & Runtime Ablations

@tab-deliver consolidates our complete Wave 5–15 + `Pro 1.7B` 3-bit QAT ablation matrix across `FLEURS` bilingual raw CER, 10-clip silence anti-echo (`SilEcho`), the disjoint 30-clip `Bilingual-Tech-30` benchmark (75 developer/AI technical entities) and real human code-switched `ASCEND-Mixed-Test-50`, and the full 75-case `Deliver-75` suite alongside native Apple Silicon runtime latencies (`CausalMelVad v2`, Pass 1, AR Pass 2 `PLD`, and `BidirEditTagger`). Five findings stand out:
1. *Joint Anti-Echo QAT & Action-`4×` Weighting Eliminate Both Quantization Failure Modes*: Stacked Wave 3 $arrow.r$ 4 $arrow.r$ 5 LoRA PTQ degraded `FLEURS` CER to `5.11%`, while naive 4-bit QAT (`100%` `1.7B` distillation) regressed `SilEcho` to `4/10`. Adding `35%` audio/silence replay (Wave 6) restores `0/10` silence echoes, while adding *`4×` action-prefix loss weighting* + `20K` surgical ITN/pause/hard-negative contrast pairs (Wave 7) slashes `Deliver-75` CER by *-3.36%* (`11.89%` $arrow.r$ *8.53%*), locks *75/75 (100%)* action accuracy and *0/18* false rewrites in 4-bit, lifts exact Arabic-digit ITN from `0/6` to *4/6* while preserving *4/4* Chinese idioms/vague counts, and achieves *5/5* mid-phrase pause-period cleanup.
2. *Same-Basin `SOUP-2` & Bilingual Technical Audio Distillation*: Averaging two converged Wave 7 checkpoints (`s1200 + s2400`) cuts pre-QAT 4-bit `FLEURS` CER by *-0.74%* (`5.18%` $arrow.r$ *4.44%*) and lowers `SilEcho` (`2/10` $arrow.r$ `0/10`). Mixing `2,000` 8-voice bilingual technical clips into Wave 8 boosts biased technical-entity recall from `69.3%` (1.56 GB base BF16) to *97.3% (`73/75`)* even at `380–470 MB`, while elevating frozen `AuT` to 8-bit (`a8e8d4`, `559 MB`) cuts `FLEURS` CER to *4.50%* and biased tech CER to *2.48%*.
3. *Joint QAT, 51.6K Compaction & 3-Bit `Pro 1.7B` (`a4e6d3`) Dual-Tier Frontier*: Unlocking joint `AuT` + decoder Group-64 STE QAT shrinks the 4-bit vs. 8-bit encoder gap *12×* (`Wave 10` `0.85%` biased tech CER at `98.7%` recall; compacted losslessly to `51.6K` vocab at *486 MiB*). Scaling to `Qwen3-ASR-1.7B` (`Pro 1.7B` S2 Joint QAT, `1.16 GB` `a4e8d4`) drives `ASCEND` CER to *5.79%* and `Deliver-75` CER to *5.04%* (`24/24` graduation), while online `Pro 1.7B` $arrow.r$ `0.6B` distillation (`Wave 15`, `460 MB`) cuts `0.6B` `ASCEND` CER *2.1×* (`17.22%` $arrow.r$ *8.10%*). Applying true *Group-64 3-bit Decoder STE QAT + 6-bit embeddings (`a4e6d3`)* with `51,648`-token compaction (`Pro 1.7B S2.2`) cuts the Pro pack by *$-27\%$* to *853 MiB*, runs *4.4% faster* than 4-bit (`355.4` $arrow.r$ *339.8 ms/utt*), and locks *100.0%* punctuation (`0.0%` CJK space leaks, `5.02%` `FLEURS`, `75/75`, `0/18`, `0/10`).
4. *`3.06 ms` Non-Autoregressive `BidirEditTagger` Collapses Pass-2 Latency `23×–44×`*: Replacing autoregressive Pass 2 on `[APPEND]`/`[NOOP]` with the `74.4 MiB` 6-layer `BidirEditTagger` drops mean Pass-2 latency to *3.06 ms* and 163-char long dictation from `204.0 ms` (unaccelerated AR) and `107.1 ms` (Cursor-Guided `PLD`) down to *4.6 ms* (*23.3×* faster than `PLD`, *44.3×* faster than AR) while passing *16/16* Apple Silicon structural non-fabrication invariants (Proposition 2). Explicit cross-sentence `[REWRITE]` retains `0 MB` resident AR execution accelerated `1.43×–1.56×` by `PLD`.
5. *CPU `CausalMelVad v2` & Lossless `PreviewVerifyDrafter`*: On Apple Silicon, `CausalMelVad v2` executes in *1.39–8.58 ms* on CPU (zero GPU contention, trimming `-970 ms` dead air on 7.1 s real recordings with *6/6* bit-exact transcripts), while Pass-1 `PreviewVerifyDrafter` (`forced_len = 0`) eliminates mid-speech pause-lock hallucinations with *100% cold-exact* parity.

#figure(
  table(
    columns: (1.92fr, 0.54fr, 0.56fr, 0.44fr, 0.96fr, 0.54fr, 0.50fr, 0.46fr, 0.46fr),
    align: (left, right, right, right, right, right, right, right, right),
    stroke: none,
    inset: (x: 2.1pt, y: 2.8pt),
    toprule,
    table.cell(colspan: 9, align: left)[*(a) Unified Voice Ablation & Group-64 Quantization Pareto Matrix (`Qwen3-ASR 0.6B` & `Pro 1.7B`, `Deliver-75` & `Bilingual-Tech-30`)*],
    [*Stage / Quantization*], [*Size*], [*FLEURS*], [*Sil.*], [*Tech / ASCEND*], [*Deliv*], [*Act*], [*FR*], [*ITN*],
    midrule,
    [Base `0.6B` (0-shot BF16)], [1,565M], [4.22%], [0/10], [5.89% / 69.3%], [52.90%], [0/75], [0/18], [0/6],
    [Wave 5 PTQ (stacked LoRA)], [470M], [5.11%], [0/10], [—], [—], [—], [—], [—],
    [Wave 5 Naive QAT (no replay)], [470M], [4.54%], [#text(fill: rgb("#be123c"))[4/10]], [—], [—], [—], [—], [—],
    [Wave 6 Anti-Echo QAT (`a4e8d4`)], [470M], [4.81%], [0/10], [4.03% / 85.3%], [11.89%], [74/75], [1/18], [0/6],
    [Wave 7 `SOUP-2` Pre-QAT (`a4e8d4`)], [470M], [*4.44%*], [0/10], [—], [10.83%], [73/75], [2/18], [—],
    [Wave 7 Best-1 + `Act-4×` QAT], [470M], [4.65%], [0/10], [4.50% / 85.3%], [8.53%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 8 + TechAudio (`a4e8d4`)], [470M], [4.84%], [*0/10*], [3.41% / *97.3%*], [7.63%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 8 + TechAudio (`a8e8d4`)], [559M], [*4.50%*], [*0/10*], [2.48% / 96.0%], [7.63%], [*75/75*], [*0/18*], [*4/6*],
    [Wave 10 Joint QAT (`a8e8d4`, `51K`)], [*486M*], [4.81%], [*0/10*], [*0.85%* / *98.7%*], [8.48%], [74/75], [*0/18*], [*4/6*],
    [Wave 15 `0.6B` Pro-KD (`a4e8d4`)], [*460M*], [5.30%], [*0/10*], [ASCEND *8.10%*], [*5.58%*], [*75/75*], [*0/18*], [23/24],
    [Mac Pro `1.7B` S2 (`a4e8d4`, `120K`)], [1.16G], [*4.71%*], [*0/10*], [ASCEND *5.79%*], [*5.04%*], [*75/75*], [*0/18*], [*24/24*],
    [*Mac Pro `1.7B` S2.2 (`a4e6d3`, `51K`)*], [*853M*], [5.02%], [*0/10*], [*100% Punct*], [Pass], [*75/75*], [*0/18*], [0% leak],
    midrule,
    table.cell(colspan: 9, align: left)[*(b) Pure-Rust Apple Silicon Runtime Latencies (Zero-MLX Native Metal 3.1 `chime-metal`, 100% Bit-Exact / Structural Parity)*],
    table.cell(colspan: 4)[*Stage / Workload*], table.cell(colspan: 2, align: right)[*Baseline $arrow.r$ Opt.*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[*Speedup & Guarantee*]],
    midrule,
    table.cell(colspan: 4)[Frontend: `CausalMelVad v2` (`78.2 KiB` CPU, StreamCache)], table.cell(colspan: 2, align: right)[`25 ms` $arrow.r$ *0.04–0.08 ms*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[*300×+* `fn_up` cut; bit-exact to offline]],
    table.cell(colspan: 4)[Pass 1: `Pro 1.7B` Native Metal (`3.6–18.4 s` live WAV)], table.cell(colspan: 2, align: right)[`411` $arrow.r$ *100–406 ms*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[`RTF 0.021–0.028`; `17.7 s` final *119 ms*]],
    table.cell(colspan: 4)[Pass 1: `0.6B` / `Pro 3-bit` Cold & Stream `PreviewVerify`], table.cell(colspan: 2, align: right)[`171.2` $arrow.r$ *81.9 ms*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[*2.09×* (`forced_len=0`, 100% cold-exact)]],
    table.cell(colspan: 4)[Pass 2B (`Qwen3-1.7B` Rewrite `SPEC_K=7`, `m<=8`)], table.cell(colspan: 2, align: right)[`169` $arrow.r$ *115–124 ms*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[Single-tile weight read (`Keep` *22 ms*)]],
    table.cell(colspan: 4)[*Pass 2A (`BidirEditTagger`, `74.4 MiB`, 6L Metal 3.1)*], table.cell(colspan: 2, align: right)[`107.1` $arrow.r$ *4.28 ms*], table.cell(colspan: 3, align: left)[#pad(left: 5pt)[*25× vs PLD / 44× vs AR*; `0%` fabrication]],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Voice Pipeline, Sub-4-Bit QAT, `BidirEditTagger` & Runtime Pareto Matrix.* *(a)* Uniform evaluation across `FLEURS` raw CER, 10 silence-echo probes (`Sil.`), `Bilingual-Tech-30` / real human `ASCEND-Mixed-Test-50`, and `Deliver-75` (`Deliv` CER, MECE `Act`, hard-negative false rewrites `FR`, Arabic-digit `ITN` or `W12-Grad24` graduation). `Pro 1.7B S2.2` (`a4e6d3` 3-bit QAT + `51.6K` vocab) cuts Pro size `-27%` (`853 MiB`) at `4.4%` faster decode with `100.0%` punctuation (`0.0%` CJK space leaks). *(b)* Pure-Rust Apple Silicon runtime latencies: `BidirEditTagger` (`3.06 ms` avg / `4.6 ms` on 163-char dictation) collapses `[APPEND]` Pass-2 latency `23.3×` beyond `PLD` while guaranteeing Proposition 2 non-fabrication.
  ],
) <tab-deliver>

== Controlled Negative & Systems Probes (H1–H10)

Reporting negative experiments is essential to establish where our gains originate and where naive scaling fails on edge hardware. @tab-neg consolidates ten controlled probes spanning text Pinyin (H1–H6, H8) and offline voice (H7, H9–H10):

#figure(
  table(
    columns: (2.15fr, 0.66fr, 0.82fr, 1.38fr),
    align: (left, right, right, left),
    stroke: none,
    inset: (x: 3.1pt, y: 2.9pt),
    toprule,
    [*Controlled Negative / Exploratory Probe*], [*Size*], [*Key Metric*], [*Diagnosis & Outcome*],
    midrule,
    [H1: End-to-end Pinyin$arrow.r$Char `BI-18L` (20M tok)], [190 MB], [#text(fill: rgb("#be123c"))[Regressed]], [Weak scheme/typo transfer; rejected],
    [H2: 40M 6-source `14B` Soft-KL + Soup (`BI-18L`)], [190 MB], [94.28% Dev], [Flat vs. `94.44%` baseline under PTQ],
    [H3: PTQ sweep (`e8_l4_g32` / `e8_l6` / `mlx8`)], [207–325 MB], [93.7–94.3%], [`+0.0%` Acc\@1 at `+135 MB`; `e8_l4` optimal],
    [H4: On-Policy `14B` Beam-DPO on `SOUP-50`], [140 MB], [92.2% win], [Tech `83.3%`, chat `-1.4%`; deferred],
    [H5: 8L Non-AR Pinyin Bi-Encoder (120K sent.)], [313 MB], [49.02% EM], [`89.5%` char; memorizes (`loss 0.03`), needs 1M+],
    [H6: 8L `14B` Bidir Listwise Judge (`4.85 ms`)], [313 / \~95 MB], [*32.6% rescue*], [`99.65%` val, `0.11%` reg on Dev; see H8],
    [H7: White-Noise `CausalMelVad v1` (`78 KiB`)], [78 KiB], [#text(fill: rgb("#be123c"))[`tail_sp=0.99`]], [Sim-to-real `1/f` shortcut; fixed in VAD v2],
    [H8: `1.7B 8L` Full-BPE Listwise Judge v6], [274 MB], [`+0` net (1.5K)], [Blind `-2`, `tail500` `+2`; discriminative ceiling],
    [H9: Island Fine-Tuning on Shared `Pro 1.7B`], [853 MiB], [#text(fill: rgb("#be123c"))[Forgetting]], [Empty-prompt/unpunctuated targets; gated out],
    [H10: FP16 `EAGLE-3 2L` Voice Draft Head], [117 MB], [#text(fill: rgb("#be123c"))[`164` $arrow.r$ `345 ms`]], [`2.74` tok/ver A100, bandwidth-bound on M-chip],
    bottomrule,
  ),
  scope: "parent",
  placement: top,
  caption: [
    *Controlled Negative & Systems Probes (H1–H10).* H1–H6 establish `e8_l4` PTQ optimality, Beam-DPO register trade-offs, and non-autoregressive P2C data hunger; H7–H10 isolate four production-frontier edge ML failure modes: white-noise acoustic shortcut learning, discriminative reranker saturation near the 94% ceiling, shared multi-task backbone forgetting under single-task island fine-tuning, and unified-memory speculative bandwidth inversion.
  ],
) <tab-neg>

- *H1–H3 (Single-Pass PTQ Ceiling on `BI-18L`)*: End-to-end P2C conditioning (H1) degraded typo/Shuangpin generalization relative to Bayesian factorization; scaling single-pass `14B` distillation to 40M tokens (H2) or upgrading block precision to 6-bit/8-bit (`+135 MB`, H3) yielded zero Acc\@1 gain, establishing that *progressive Born-Again QAT + `SNLM`*—not extra PTQ bits—unlocks the `BI-12L` jump.
- *H4 (On-Policy `14B` Beam-DPO)*: Fine-tuning `SOUP-50` for 500 steps with DPO @rafailov2023dpo (`beta = 0.12`) on `14B`-preferred vs. Tier-1-confused homophone pairs achieved `92.2%` pairwise win rate and boosted blind `tech_engineering` (`+3.33%` to *83.33%*) and `code_switch_mixed` (`+1.69%`), yet synthetic single-character contrast pairs slightly overfit `everyday_chat` (`-1.4%`), yielding `94.16%` overall vs. `94.36%` for clean `SOUP-50`.
- *H5 (Non-Autoregressive 8L Pinyin Bi-Encoder)*: Training an 8-layer Qwen3-derived encoder mapping 429 Pinyin syllables to 8,498 Hanzi characters on 120K sentences reached *89.46%* character accuracy, yet full-sentence exact match stalled at *49.02%* (`20%` on myopia probes) as training loss collapsed to `0.03`—quantifying an $approx 10 times$ data-efficiency gap versus Bayesian Route A.
- *H6 & H8 (Bidirectional Listwise Judge Saturation Near 94%)*: While an 8-layer `14B`-distilled bidirectional judge (`~95 MB` 4-bit, `4.85 ms`, H6) rescued *14/43 (32.6%)* of residual Dev failures, scaling the architecture to a `273.8 MB` `1.7B 8L` Full-BPE Judge v6 (H8) and testing strictly blind across `1,510` queries (`Blind-1010` + wild `tail500`, default fuzzy off) yielded `-2` on `Blind-1010` and `+2` on `tail500` (*+0 net*)—demonstrating that discriminative listwise judges saturate once Tier-1 `SOUP-50` approaches 94%, whereas generative QAT Tier-2 (`14B-BI-16L`) retains true world-knowledge headroom.
- *H7 (Sim-to-Real White-Noise VAD Shortcut)*: Training `CausalMelVad v1` (`78.2 KiB`) with flat-spectrum Gaussian noise at fixed gain achieved near-perfect synthetic validation F1 yet collapsed on real MacBook microphones (`tail_sp = 0.99` on room silence), because laptop mics exhibit $1\/f$ pink room noise and `-20 dB` lower desk gain ($"peak" approx 0.015$–$0.04$). Retraining with multi-color acoustic noise ($1\/f$ pink, $1\/f^(1.5)$ HVAC/fan, keystrokes) and wide gain randomization ($"peak" in [0.008, 0.85]$) resolved the gap completely (`CausalMelVad v2`, `6/6` real-mic exact).
- *H9 (Shared Multi-Task Backbone Forgetting & Target Mismatch)*: On the four-role shared `Pro 1.7B` backbone (Pass 1 acoustics, silence/bias rejection, streaming stability, Pass 2 Deliver), two single-task island runs revealed acute catastrophic forgetting: *(i)* 240 steps of full-parameter streaming fine-tuning with empty `system_prompt` + `mask_eos = True` + `0%` Deliver replay caused immediate bias-prompt copying and mid-pause hallucinations on live speech; and *(ii)* Rank-24 Acoustic LoRA trained on unpunctuated `ASCEND` transcripts improved acoustic token loss while silently eroding punctuation emission by Step 400 (caught by early on-device Gate-5). Both confirm that shared multi-task edge weights require either modular frozen-base heads (like `BidirEditTagger`) or full canonical multi-task replay gated on a multi-axis non-regression suite.
- *H10 (Unified-Memory Bandwidth Inversion in `EAGLE-3 2L`)*: Although an FP16 2-layer `EAGLE-3` draft head (`117 MB`) achieved a strong GPU acceptance rate (`2.744 tok/verify` on A100), on Apple Silicon unified memory it *regressed* cold-to-warm ASR latency from `164 ms` to `216–345 ms`: four speculative draft steps plus full-vocabulary `lm_head` reads (`~788 MB` traffic) exceeded the memory-bandwidth savings on the quantized `0.6B`/`1.7B` target. On bandwidth-bound edge silicon, speculative drafting is net-positive only when draft+head weight traffic per verification step is strictly dwarfed by target verification savings (as in zero-weight `PLD` and `PreviewVerifyDrafter`).

= Discussion & Limitations

*From End-to-End Generality to Modular Bounded Edge Systems.* Pushing Chime across both keyboard and voice production workloads surfaced a unifying systems lesson: *decouple unconstrained generation from bounded structural tasks whenever possible*. On the keyboard path, isolating phonetic/typo mechanics inside the Bayesian channel and monotone 3-tier recall preserves zero-shot scheme transfer, while `BI-12L SOUP-50 + SNLM` (`139.6 MB`) and `14B-BI-16L` QAT (`481.3 MB`, `0.0049 nats` gap) achieve `94.55%` blind accuracy (`4.7×` smaller than `4B`). On the voice path, separating `78.2 KiB` CPU `CausalMelVad v2`, lossless Pass-1 `PreviewVerifyDrafter` on `51.6K`-vocab `0.6B`/`3-bit Pro 1.7B`, and `3.06 ms` bounded `BidirEditTagger` (`74.4 MiB`) eliminates both autoregressive Pass-2 latency (`23.3×–44.3×`) and generative fabrication (Proposition 2) without risking catastrophic forgetting on the acoustic backbone (H9). Extending both engines to stricter mobile extension memory envelopes (sub-60 MB iOS keyboard extensions with background CPU/AMX offload) and sub-4-bit quantized short-head speculative drafting that satisfies the H10 bandwidth inequality remain active directions.

*Local Privacy & Reproducibility.* Every inference stage—symbolic lattice, `BI-12L SNLM`, Multi-LoRA personalization, `EAGLE-1L` / `SmartPunct`, `14B-BI-16L` Tier-2, `CausalMelVad v2`, `Qwen3-ASR` (`0.6B` / `3-bit Pro 1.7B`) with `PreviewVerifyDrafter`, `BidirEditTagger`, resident AR `[REWRITE]` with Cursor-Guided `PLD`, and `<0.5 ms` cross-lingual Phonetic RAG—executes 100% locally on Apple Silicon with zero telemetry or cloud round-trips. All code, training and data-synthesis recipes, quantization scripts, and evaluation harnesses are publicly released at `github.com/tyrchen/chime`.

= Conclusion

Chime demonstrates that co-designing constrained inference, self-normalizing distillation, quantization-aligned adaptation, and bounded modular execution resolves the latency–memory–accuracy trilemma across both client-side Pinyin typing and offline voice dictation. On the keyboard path, *Bayesian Route A beam search* with native Metal *`SNLM` sparse candidate gathering*, lossless transition-indexed caching (Proposition 1), calibrated channel priors with monotone 3-tier single-character exhaustiveness, *two-parent Born-Again 12-layer `SOUP-50` distillation* (`139.6 MB`), *Q4-manifold & `SNLM`-anchored Rank-Stacked Multi-LoRA* (`4.14 MB`, `7.60×` speedup), *shared-state `EAGLE-1L` & `SmartPunct` heads*, and a *481.3 MB `14B-BI-16L` Group-64 QAT Tier-2* achieve *94.06%* solo and *94.55%* Two-Tier accuracy on Blind Holdout-1010 (`MRR 0.9560`, `93.4 ms` p50, `13.1 ms/keystroke`), *96.26%* on Dev-1258, and *91.25% `Hit@5`* solo on Blind Holdout-10K. On the voice path, scaling our mixed-precision law to lossless `51.6K`-vocab compaction and *Group-64 3-bit Decoder QAT (`a4e6d3`)* shrinks `Pro 1.7B` by `-27%` to *853 MiB* (`339.8 ms/utt`, `100%` punctuation, `75/75` `Deliver-75`, `0/18` false rewrites, `0/10` silence echoes) alongside a `486 MiB` `0.6B` tier, while pairing a *78.2 KiB* pure-Rust CPU `CausalMelVad v2` (`1.39–8.58 ms`, `6/6` real-mic exact), *lossless Pass-1 `PreviewVerifyDrafter`*, and a *74.4 MiB* 6-layer *`BidirEditTagger`* (*3.06 ms* avg, *4.6 ms* on 163-char dictation, `23.3×` faster than `PLD`, Proposition 2) with `<0.5 ms` cross-lingual Phonetic RAG delivers fast, zero-fabrication, 100% offline dictation on Apple Silicon.

#{
  set text(size: 7.9pt)
  set par(leading: 0.42em, spacing: 0.34em)
  bibliography("refs.bib", title: "References", style: "association-for-computing-machinery")
}
