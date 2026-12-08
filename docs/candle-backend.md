# The candle backend of Chime: hand-off documentation

Status: written on branch `candle/docs` (documentation only) on top of `candle/int4` at
`be47a42627f0dd7a0cd1d5a1855052b82e8d4622`. Nothing in this document has been pushed, merged into
`feat/candle-backend` of the maintainer's checkout, or sent to anyone (no push, no pull request, no
issue, no comment on GitHub). The default backend of Chime is still MLX.

Contents: [0 Reading guide](#0-reading-guide) · [1 What it is](#1-what-it-is-and-the-shape-of-the-repository) ·
[2 Building and testing](#2-building-and-testing) · [3 Devices, dtypes, policies](#3-devices-dtypes-and-policies) ·
[4 Cold start and warm-up](#4-cold-start-and-warm-up) · [5 The test board](#5-the-test-board) ·
[6 Performance](#6-performance) · [7 Debugging and validation](#7-debugging-and-validation) ·
[8 Environment variables](#8-environment-variable-reference) · [9 Limitations, open items, decisions](#9-known-limitations-and-open-items) ·
[10 History](#10-a-short-history-of-the-port)

## 0. Reading guide

**Who this is for.** A maintainer who knows Rust, Swift and the Chime product (Pinyin IME, voice dictation, rewrite) but was
not in the loop of the port. Read sections 1 and 2, then 5 before changing anything, and 9 before deciding anything.

**Evidence words.** *Measured* means a command was run and its output read; the command and the conditions (load, power,
quiet gate, date, machine) are given or pointed to. *Indicative* means measured on a shared machine without a passed quiet
gate (see 6.2): the ratios are real observations, the absolute numbers are not to be quoted as results. *Not measured*
means exactly that: no number exists. Everything was run on ONE machine, an Apple M5 Max (18 cores, 64 GB) with macOS
26.7.1 and Xcode 27.2; M1 to M4, other macOS versions, x86_64 CPUs and CUDA were not measured (the kernels and the CPU
paths have tests, not timings, except where 6 says otherwise).

**Where things are.** The work lives in three places, and only the first is the repository:

| what | where | notes |
|---|---|---|
| Chime repository | branch `candle/int4` = `be47a42` (the reviewed, final tree), this documentation on `candle/docs`; base `878a62e` (main when the port started, 2026-12-03); `feat/candle-backend` of the maintainer's checkout is still at `878a62e` | local branches, never pushed. 332 commits, 200 files, +74,468 / -3,176 lines against the base |
| candle fork | `/Users/USER/src/candle`, pinned snapshot `chime/integ6` @ `2f96ba473c` ("integ6b", read-only worktree `/Users/USER/src/candle-wt/integ6b`), base `huggingface/candle` @ `f8d46450` (2026-12-01, "Bump minijinja to 3 (#4137)"); 291 commits (254 non-merge), 132 files, +56,853 / -1,451 lines; `chime/integ7` (`c6e3406b`) is integ6b plus two test-only commits and has not been validated | a separate repository, local only, never pushed. Its plan for upstreaming is `UPSTREAM.md` on branch `chime/docs` of the fork |
| port workspace (`$CHIME_PORT`, here `/Users/USER/chime-port`) | model packs (`models/`, public releases), Python MLX oracles (`oracle/`), goldens (`golden/`), helper scripts (`bin/`), the final benchmark harness (`bench/final/`), design notes and reviews (`design/`), logs, scratch | **not in the repository**; several gates of section 5 and the benchmark of section 6 need it. What to keep before deleting it is a decision (9.4) |

Companion texts: `crates/candle/README.md` (the kit: fork, tests, loader, decode loops, shipping a pack),
`crates/candle/warmup/README.md` (cold start, manifests, recording), the fork's `candle-metal-kernels/README.md` and
`NAX_BOUNDS.md`, the fork's `UPSTREAM.md`, and `design/OPEN-DECISIONS.md` of the port workspace (the decisions of 9.4 as a
standalone list). This document links to them instead of restating them; where it restates a number it says where it comes from.

**Vocabulary.** *seam*: the set of traits between the shared logic and an engine (1.2). *kit*: the crate `chime-candle`, the
tensor toolbox of the candle engines. *fork*: the modified candle that the kit needs. *NAX*: the neural accelerators of the
M5-class GPU (Metal 4 tensor operations), see 3.3. *AOT*: Metal libraries compiled when the build runs (section 4). *near tie*:
a greedy decision or a beam score whose margin is inside the rounding noise of the two backends, so that either answer is
right (the gates are written around it, 5.3). *oracle*: the Python MLX programs that generate goldens. *replay*: the 42-transcript
run of the voice worker (5.5).

## 1. What it is and the shape of the repository

### 1.1 What it is

Chime's neural engines were MLX-only (`mlx-rs`, Apple-only, the Metal shaders JIT-compiled by MLX). The port adds a second
compute backend, built on HuggingFace **candle** through a local fork, that runs the same engines on the CPU everywhere (macOS,
Linux x86_64 and aarch64) and on Metal plus Accelerate on Apple Silicon, reading the SAME model packs (MLX-affine quantized
safetensors, 3, 4, 6 and 8 bit, group size 64). MLX stays the default and is not changed in behaviour (1.6); the candle engines are
compiled in by the cargo feature `candle` and chosen with `--backend candle` or `make BACKEND=candle`.

| engine | seam trait | candle implementation | state |
|---|---|---|---|
| Pinyin reranker (Qwen3, 12 layers, self-normalizing head), Route-A beam search | `NeuralBackend` / `CausalLm` | `crates/neural/src/candle/` (`CandleLm`, arena prefix cache, ragged beam steps without concatenation, LoRA stack, SmartPunct, EAGLE ghost head, Tier-2 judge) | complete |
| Voice ASR (Qwen3-ASR 0.6B and Pro 1.7B: host log-mel, audio tower, 28-layer decoder, window cache, lossless verification, prompt-lookup speculation) | `VoiceBackend` / `AsrDevice` | `crates/voice/src/candle/` (`CandleAsrDevice`) | complete **except the EAGLE drafter** (`eagle.rs` is a 4-line skeleton: no shipped voice pack has a draft head, `has_eagle` is false) |
| Edit tagger (bidirectional Qwen3 encoder, four heads) | `TaggerNet` | `crates/voice/src/candle/tagger.rs` (`CandleTaggerNet`) | complete |
| Rewrite (Qwen3-1.7B instruct, rewrite LoRA) | `RewriteBackend` / `ChatLm` | `crates/rewrite/src/candle/` (`CandleChatLm`) | complete |

### 1.2 The seam

The seam sits at **model-step granularity**: one call is one multi-layer forward, one prefill or one candidate batch; no method
takes or returns a tensor; device values are associated types that shared code only stores, clones and hands back. Dispatch is
static (generics, no `dyn` in the seam or in any loop). The traits, with their files:

| trait | file | what a backend provides |
|---|---|---|
| `Backend` (marker, `Send + Sync + 'static`) | `crates/nn/src/backend.rs` | `KIND` (`BackendKind::{Mlx, Candle, Reference}`), `configure(model_dir)`, `set_cache_limit`, `clear_cache`, `set_compute_device(ComputeDevice::{Cpu, Gpu})` |
| `NeuralBackend` (`Lm`, `SmartPunct`, `Eagle`, `Judge`) | `crates/neural/src/backend.rs` | the Pinyin family |
| `CausalLm` with `PrefixCache` and `BeamKv` | same | `load_file/load_dir`, `mount_lora`, `ensure_prefix_cached_with_scales` (prefix reuse rule), `score_candidates_with_closure`, `step_beams_gather_lps` (+ `_no_kv`: ONE batched forward for B beams with ragged parents), `forward_hidden_sequence`; `BeamKv::clone` must be O(layers) reference-count bumps, never a device copy |
| `SmartPunct`, `GhostDrafter`, `ListwiseJudge` | same | the heads and the Tier-2 judge |
| `VoiceBackend` (`Asr`, `Tagger`) with `AsrDevice` (`Mel`, `AudioFeats`, `AudioCache`) and `TaggerNet` | `crates/voice/src/backend.rs` | `mel_with_max`, `encode_audio(_cached)`, `decode_greedy` (forced prefix, lossless parallel verification of a draft, cancellation), `deliver_greedy`, `deliver_speculative`; `TaggerNet::{load, tag}` |
| `RewriteBackend` (`Lm`) with `ChatLm` (`Kv`, `Logits`) | `crates/rewrite/src/backend.rs` | `load`, `new_kv`, `forward_tokens`, `sample_next` (device argmax for greedy, host nucleus sampling otherwise) |

The behavioural contract that the types cannot express (prefix reuse rule, beam step semantics for the two head types,
exact-versus-SNLM scoring, pointer identity as a hint only, no panics, cost contracts) is section 3.4 of the design note of the port
(`design/FINAL.md` of the port workspace) and is **executable** as the seam laws L1 to L5 (`crates/neural/src/conformance.rs`),
which run against every backend. Evolution rule: additive changes only (a provided method with a default body), so that the MLX
forwarders never change; a new required method needs the sign-off of every implementor.

### 1.3 The crates

| crate | role | size |
|---|---|---|
| `chime-nn` (`crates/nn`) | tensor-free foundation: `Backend`, `BackendKind`, `ComputeDevice`, `NnError`, `ByteLevelBpe` (moved here from `chime-mlx`), `QuantConfig`, safetensors header helpers | 6 files |
| `chime-candle` (`crates/candle`), "the kit" | the candle analogue of `chime-mlx`: affine-quantized `Linear` / `Embedding`, `KvArena` and `BeamKvHandle`, norms, RoPE, attention, multi-LoRA, `Qwen3Block`, conv, `EagleDraftHead`, the bidirectional encoder, the parallel safetensors loader, device policy, the fused ops of `src/ops/`, the warm-up manifests | 23 kLOC of source with its unit tests; `README.md`, `warmup/README.md` |
| `chime-mlx` (`crates/mlx`) | FROZEN MLX kit, `#![cfg(target_vendor = "apple")]` so it is an empty crate off Apple | 5 files; the port changed its manifest, the `cfg`, added the `MlxBackend` marker and re-exports `QuantConfig` and the BPE from `chime-nn` (+/- 60 lines, `bpe.rs` moved) |
| `chime-golden` (`crates/golden`, `publish = false`) | fixture loader and tolerance judge (`candle_tol` of the goldens), the product-parity judge and its CLI `chime-parity`, token-id and CER helpers | dev only |
| `chime-neural`, `chime-voice`, `chime-rewrite` | the domain crates: shared logic generic over the backend, the frozen MLX engine files (`cfg(chime_mlx)`), and the candle engine in `src/candle/` (`cfg(feature = "candle")`) | `src/candle/`: neural 3.8 kLOC, voice 15.4 kLOC (6.6 kLOC in its test modules), rewrite 4.6 kLOC |
| `chime-core`, `chime-ffi`, `chime-cli` (`apps/cli`) | feature wiring only (selection lines), the CLI `--backend`, the ledger row of non-MLX engines (`apps/cli/src/ledger.rs`) | |
| `chime-lexicon`, `chime-decoder`, `chime-phonetics` | backend-free, untouched | |

No cycles: `chime-candle` and `chime-mlx` never depend on a domain crate; an engine that needs domain types lives in the domain
crate under the feature gate and uses the kit for tensors. The candle engines are `forbid(unsafe_code)` like their crates; a
kernel that needs `unsafe` would live in `crates/candle/src/ops/` (none does today: the kernels are in the fork).

### 1.4 Features and selection

* **Features** (per engine crate): `mlx` (default; the dependencies are in an Apple target table, so on any other target the feature
  is a no-op) and `candle` (`dep:chime-candle`, `chime-candle/engine`). `build.rs` of each engine crate defines the cfg alias
  `chime_mlx` (Apple target AND feature `mlx`); sources gate on `cfg(chime_mlx)` and `cfg(feature = "candle")`, never on
  `feature = "mlx"`. Both features may be on at once (the A/B configuration, and what `--all-features` builds). `chime-ffi` has
  `neural-`, `voice-`, `rewrite-` x `mlx` / `candle`; `chime-core` has `backend-mlx` / `backend-candle`; `chime-cli` has `mlx`
  (default), `candle`, `reference` (a dense f32 oracle engine for tests, cannot load the shipped packs).
* **`DefaultBackend`** (`crates/{neural,voice,rewrite}/src/lib.rs`): `MlxBackend` while `chime_mlx` is on, else `CandleBackend`.
  Truth table: mlx only gives MLX, candle only gives candle, both give MLX, neither gives no alias (everything that uses it is
  gated). `SafetensorsReranker`, `Qwen3AsrEngine`, `StreamCache`, `BidirEditTagger`, `run_stdio_worker`, `DefaultRewriteModel`
  are aliases on it. `Chime --voice-worker` runs `run_stdio_worker` on the build's `DefaultBackend`: the backend travels with the binary.
  Flipping the default is a two-line `cfg` swap per crate plus the manifest defaults (9.4, decision g).
* **Off Apple**, candle is the only backend: every leaf crate re-declares its engine dependencies for `not(target_vendor = "apple")`
  with `features = ["candle"]`, so a flag-less `cargo build --workspace` on Linux is a candle build and MLX is structurally absent
  from the dependency graph (`tools/ci/graph-guard.sh` checks 20 such rows without compiling).
* **Run time**: `chime decode | eval | bench --backend mlx|candle|reference` (`apps/cli/src/backend.rs`). A backend that is not
  compiled in is an error that names what is, never a silent substitute (`visit_backend`, `NnError::BackendUnavailable`). Build both
  engines into one binary (`cargo build -p chime-cli --features candle`) to A/B them on the same data, as `tools/ci/ab-neural.sh`
  does. There is deliberately **no** `CHIME_*_BACKEND` environment override: a silent engine switch in an IME is a support risk.
* **Make**: `make BACKEND=candle <target>` (default `mlx`) switches `build`, `test`, `lint`, `swift-build`, `swift-test`,
  `macos-bundle`, the `bench-*` recipes and the pack/dictionary builders to the candle feature set (Makefile lines 53-130).
  `BACKEND=mlx` expands every recipe to exactly its former text (`make -n` identity, 1.6). Ledger rows of `bench-*` get the tag
  suffix `-candle` and a `"backend"` field. `make test-portable`, `make graph-guard`, `make linux-check` are new targets (2.5).
* **Candle-only app**: `make BACKEND=candle macos-bundle` builds the macOS app with no `mlx.metallib` and no libc++ in the link
  line (the recipe fails if either is present); `macos/Package.swift` reads `CHIME_BACKEND` to drop libc++. The C ABI is the same for both
  backends: 55 exported `chime_*` symbols, `chime_ffi.h` unchanged.

### 1.5 What is shared and what is backend-specific

| area | shared, written once (generic over `B`) | MLX-specific (frozen) | candle-specific |
|---|---|---|---|
| Pinyin | Route-A beam search (`beam_decoder.rs`), `Reranker<B>` and the prefix planner (`lib.rs`), the actor `worker.rs`, `tier2.rs`, LoRA routing policy (`lora.rs`), `pinyin_trie.rs`; lexicon, decoder, phonetics, core session logic | `mlx_backend.rs` (`MlxTransformer`, `MlxPrefixCache`, `MlxBeamKv`, heads), `mlx_impl.rs` (one-line forwarders) | `neural/src/candle/*`: `lm`, `loader`, `prefix` (+ `prefix_plan`), `beam`, `lora`, `heads`, `judge` |
| Voice | `engine.rs` (`AsrEngine<B>`: prompts, retry and recovery, LocalAgreement-2, provenance), `spec_decode.rs` (drafters), `model_config.rs`, `edit_tagger.rs` (`EditTagger<B>`), `worker.rs`, `session.rs`, `vad.rs`, `postprocess`, `phonetic_rag`, `protocol`, `mel.rs` (pure helpers) | `model.rs` (the MLX device), `mel_mlx.rs`, `edit_tagger_mlx.rs`, `mlx_impl.rs` | `voice/src/candle/*`: `asr`, `audio_tower`, `audio_lora`, `decoder`, `dec_lora`, `spec`, `stream`, `tagger`, `one_row`; `host_mel.rs` (host FFT log-mel, `f64` FFT in pure Rust, used by every non-MLX backend) |
| Rewrite | `model.rs` (generation loop, tokenizer, `sample_from_host_logits`), `worker.rs`, `prompt.rs`, `intent.rs` | `mlx_lm.rs`, `mlx_impl.rs` | `rewrite/src/candle/*`: `lm`, `layer`, `kv`, `ahead` (decode one step ahead), `sample` |
| Tensor kit | `chime-nn` | `chime-mlx` | `chime-candle` |
| Tests | `chime-golden`, `RefBackend` (a dense f32 reference engine), conformance and seam laws, mock devices (`testing.rs`), the shared test macros (`test_support.rs`) instantiated once per backend | the MLX instantiations | the candle instantiations (`candle/tests*`) |
| App and ABI | `chime-ffi` (55 symbols), Swift app | link line with libc++ and `mlx.metallib` | link line with Metal and Accelerate frameworks, no libc++ |

### 1.6 What was deliberately NOT changed

The MLX path is the product that ships. Its behaviour is unchanged, and the evidence is behavioural, taken on the final tree
(command lines in 5.6): the Route-A candidate dumps of the four suites (contextual 60, dev_suite 1258, test_holdout 1010,
v27_stress 866 queries = 3194) are byte-identical to the dumps of the pristine engine (`max_abs_score_diff` 0.00000); the
libchime_ffi static library exports the same 55 symbols; `make -n` of every `.PHONY` target is identical to `main`'s Makefile
for `BACKEND=mlx` (78 of 78 and 84 of 84 comparisons); the real voice, tagger and rewrite engines produce byte-identical output
(`ab_voice` on the three packs, `ab_tagger`, `ab_rewrite` with and without LoRA: 6 of 6 identical) and the replays of the real
engine's dumps have 0 mismatches. The AGENTS.md trio (`cargo +nightly fmt --all`, `cargo clippy --workspace --lib --bins -- -D warnings`,
`cargo test --workspace --lib`) is green with unchanged MLX test counts.

The MLX files were touched only by moves, delegation and type-parameter plumbing (a rewrite carries an equality test). The
list below is complete: it names every commit of `git log 878a62e..be47a42` that touches a file the MLX build compiles outside
the candle modules and the kit (`-- crates/nn crates/neural crates/voice crates/rewrite crates/core crates/ffi crates/mlx
crates/golden apps Cargo.toml`, minus `crates/candle` and the `src/candle/` directories). Diffstat of the three engine crates
without their candle modules: 45 files, +10,125 / -2,981, most of it new files (the seam, `engine.rs`, `spec_decode.rs`, the
test harnesses) and verbatim moves.

* **neural (stage 0A)**: `17ff0b2` chime-nn, BPE moved out of `chime-mlx`; `1d539ee` LoRA vocabulary and policy to `lora.rs`;
  `1dd96f7` the seam traits, generic beam search, MLX forwarding impls; `2e33ae6` `Reranker<B>`, worker and tier2 generic,
  `DefaultBackend`, `visit_backend`; `47087ff` target-gated MLX, the `build.rs` alias, `default-features = false`;
  `2010a8a` the (then empty) candle skeletons.
* **rewrite (0B)**: `9f6f4f1` `ChatLm` seam, generic generation loop, shared host sampler; `3ba6ca9` skeleton; `cef6bd6` manifest,
  alias, ffi gate.
* **voice (0C)**: `6ca2964` pack schema out of `model.rs`; `cb9e176` host-neutral VAD loader; `569c4eb` mel helpers split from the
  MLX extractor; `a364e06` speculative-decoding policy to `spec_decode.rs`; `778d84c` `EditTagger<B>`; `7b55725` `AsrEngine<B>`;
  `0157918` generic stdio worker; `9463bc6` skeleton; `75e592f` manifest, alias, ffi gates.
* **test infrastructure** (new files, `cfg(test)` code and features, additive): `e39ba70`, `a7cab33`, `d54b3f2`, `8892d8d`
  (`chime-golden`, `chime-parity`); `8f18608`, `07ceed7`, `9215f67`, `e7e56c1` (`RefBackend`, conformance, shared test macros,
  the synthetic Tier-2 judge, seam laws); the merges `16e148d` and `7f5e960` that brought them in.
* **wiring**: `b53ee41`, `15e41c6`, `63a9b52` CLI `--backend` and the `reference` feature; `19fcdcb` rustfmt of the external
  reranker pipe handles; `610cc68` text of the help and of the workflow header; `628f124` the ledger row names the engine;
  `242cd92`, `50d7f2b`, `85638dd`, `d16d807` ffi tests and `522affb` a doc comment; `66e12b9` and `8bf8487` root and engine
  manifests (the kit's warm-up parts; an engine's `candle` feature without the fork stops at the kit); `f619f6f` no machine path in a
  tracked file.
* **corrections of MLX-side docs and guards**: `81243bc`, `94e3662`, `2fdd350` (doc comments of the voice seam), `b66a023` (a NaN
  never passes a conformance comparator).
* **new shared file used only by candle** (additive): `839e08b` `host_mel.rs`, `cfef0f6`, `ac236e4` its tests.
* **the one proposal that changes code both backends run, reverted**: `f0dbac7` (build the tokenizer while the backend loads the
  weights) with its test and doc commits `2d0cdfa` and `141edf1` (and the merges `ed111a2`, `3df5f5b`), taken out again by the single
  commit `d270f47`; `git revert d270f47` brings it back for both backends (9.4 decision b). The six load-order tests of `fe6f552`
  (`cfg(test)`) stay.

Not changed at all: the model-pack formats and every file of `ios/`, `site/`, `paper/`, `packaging/`, `benchmarks/`, both READMEs and
`AGENTS.md`; the release process; `benchmarks/history.jsonl` (no candle row was recorded, 9.4 decision h). Outside the Rust code
the port touched `macos/Package.swift` (the `CHIME_BACKEND` switch), one Swift smoke test, `.gitignore`, `Makefile`, `tools/`
(`tools/ci/*.sh`, `tools/candle_warmup_manifest.py`, 8 lines of `tools/e2e_upgrade_sandbox.py`) and `.github/workflows/portable.yml`
(manual, disabled by default).
