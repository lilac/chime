# The candle backend of Chime: hand-off documentation

State of 2026-12-09, Chime commit `7d2c1b3` (branch `candle/final`) + this documentation; statements about branches, pushes, validation and the open decisions are as of that date.

Status: this version is written on branch `candle/docs2` (documentation only) on top of `candle/final` at
`7d2c1b3dee2dafa5b116bec2257d445df83fc975`: the tree of the first version of this text (`candle/int4` at `be47a42`, with its documentation on
`candle/docs` at `1be878d`) plus three changes that the maintainer decided on 2026-12-08 (about 21:05) and that were built, independently reviewed and
merged: **the candle fork is vendored into the repository** (`vendor/candle`, 2.2 and 2.6), **TF32 is on by default for the two f32 engines on
GPUs with the neural accelerators** (3.4), and **the tokenizer thread is back for both backends** (3.9, 1.6). The maintainer also decided that nothing is
contributed to upstream candle for now (9.4, decision j). On 2026-12-08 `feat/candle-backend` of the maintainer's checkout (it was at `878a62e`) was
fast-forwarded to `candle/docs` (2.7); it is still there, and it fast-forwards to `candle/final` and to this branch when the maintainer decides. All
branches are local: nothing has been pushed or sent to anyone (no push, no pull request, no issue, no comment on GitHub). The default backend of
Chime is still MLX. The integration's own last-gate review of `candle/final` (`design/recovery/wsint6-review.json` of the port workspace) had not finished
when this was written: this text describes `7d2c1b3`, and a fix round after it would move the head.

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
gate of the final harness (see 6.1 and 6.2; some earlier sessions passed a gate of their own, and say so): the ratios are real observations, the absolute numbers are not to be quoted as results. *Not measured*
means exactly that: no number exists. Everything was run on ONE machine, an Apple M5 Max (18 cores, 64 GB) with macOS
26.7.1 and Xcode 27.2; M1 to M4, other macOS versions, x86_64 CPUs and CUDA were not measured (the kernels and the CPU
paths have tests, not timings, except where 6 says otherwise). The revision of 2026-12-09 that brought this text up to `7d2c1b3` ran
nothing itself (no build, no test, no benchmark: the machine was in use by the last-gate review of the integration): every number it
carries was measured by the report that is named beside it, and what a report did not run is said as not run.

**Where things are.** The work lives in three places, and only the first is the repository:

| what | where | notes |
|---|---|---|
| Chime repository | branch `candle/final` = `7d2c1b3` (the integrated and reviewed tree: `candle/docs` `1be878d` plus the vendored fork, the tokenizer thread and TF32, 48 commits), this documentation on `candle/docs2` on top of it; the first version of this text and its tree `be47a42` (`candle/int4`) are on `candle/docs`; base `878a62e` (main when the port started, 2026-12-03); `feat/candle-backend` of the maintainer's checkout was at `878a62e`, was fast-forwarded to `candle/docs` (`1be878d`) on 2026-12-08 and is still there | local branches, never pushed. `candle/final` is 403 commits, 450 files, +205,423 / -3,173 lines against the base (211 files, +79,954 / -3,173 without `vendor/candle`) |
| candle fork | the `chime/*` branches of a clone of `huggingface/candle`; **the repository carries the fork**: `vendor/candle` is a copy of three of its crates at `chime/integ7` @ `c6e3406b` (the final fork head, equal to `chime/main` of the clone; `vendor/candle/PROVENANCE.md` names it; 2.2). Base `huggingface/candle` @ `f8d46450` (2026-12-01, "Bump minijinja to 3 (#4137)"); 294 commits (256 non-merge), 132 files, +56,895 / -1,451 lines against it. `chime/integ7` is `chime/integ6` @ `2f96ba47` ("integ6b": `7733495a` plus the four test-and-doc commits of its review) plus the merge of two test-only commits (unique temporary directories in the tests of the pipeline cache), and was validated on 2026-12-08: the tests of `candle-metal-kernels` pass in 12 lanes (233 passed, 0 failed, 15 ignored in each: default, accelerators off, accelerator build failing, poison, TF32, three command-buffer sizes, four AOT-by-environment builds) and the pipeline-cache tests 30 times, and 10 times with 16 test threads. A result of an earlier round that names `2f96ba47` (integ6b: the fork of the earlier gates and of the sessions of 6.5 at the commit named there) was taken on a fork that differs from the vendored `c6e3406b` in test code only (46 lines of one `cfg(test)` module of `pipeline_cache.rs`) | a separate repository, local only, never pushed. Its plan for upstreaming is `UPSTREAM.md` on branch `chime/docs` of the fork; the maintainer decided on 2026-12-08 not to contribute anything to candle for now (9.4, decision j). The clone has `chime/main` checked out, which since 2026-12-08 is `chime/integ7`: see "Which fork" below |
| port workspace (`$CHIME_PORT`) | model packs (`models/`: public release packs and locally built overlays, 5.1), Python MLX oracles (`oracle/`), goldens (`golden/`), helper scripts (`bin/`), the final benchmark harness (`bench/final/`), design notes and reviews (`design/`), logs, scratch | **not in the repository**; several gates of section 5 and the benchmark of section 6 need it. What to keep before deleting it is a decision (9.4) |

`$CHIME_PORT` is the port workspace directory (on the machine of the port a directory named `chime-port` in the home directory of the user who ran the port; the document does not spell the path out, because the repository keeps machine paths out of its tracked files).

**Which fork.** The one in `vendor/candle` (the fork at `c6e3406b`): the commands of this document need no checkout of the fork, no `tools/ci/fork-config.sh` run and no `.cargo/config.local.toml` (2.2). A checkout of the fork is needed in two cases only: to work on the fork itself (`tools/ci/fork-config.sh <fork checkout>`, the override of 2.2) and to replace the copy (`tools/ci/vendor-fork.sh <fork checkout>`, which wants a clean checkout of the commit to vendor). Either wants a commit of the fork's `chime/*` branches that is not older than the vendored one, and the scripts do not check that: `fork-config.sh` only asks that the three crates and `candle-nn/src/affine/mod.rs` exist. Until 2026-12-08 the clone's own `chime/main` was the old integration `df6b4f4d` (222 commits behind the pin, without the optimization rounds O1 to O8: ragged attention, asynchronous readback, host tensors, the neural-accelerator kernels, AOT), which that check would have accepted while the kit missed APIs it uses. Since the validation of `chime/integ7` the clone has `chime/main` = `chime/integ7` = `c6e3406b` checked out, so it is a valid checkout too, but it moves whenever the branch moves: `git worktree add --detach <dir> c6e3406b` in the clone makes a checkout at the vendored commit.

**Out of scope: iOS.** `ios/` is not part of the candle backend: no file of it changed (`git diff 878a62e 7d2c1b3 -- ios` is empty), the two iOS xcframework build selections are only checked by two rows of `graph-guard` (dependency graphs, no compilation: the IME one has neither MLX nor candle, the voice one MLX and no candle), and no iOS build is recorded in the port's reports.

Companion texts: `crates/candle/README.md` (the kit: the fork and how it is consumed, tests, loader, decode loops, TF32, shipping a pack),
`crates/candle/warmup/README.md` (cold start, manifests, recording), `vendor/candle/PROVENANCE.md` (which fork commit the copy is, its licences),
the fork's `candle-metal-kernels/README.md` and
`NAX_BOUNDS.md`, the fork's `UPSTREAM.md`, and `design/OPEN-DECISIONS.md` of the port workspace (the decisions of 9.4 as a
standalone list). This document links to them instead of restating them; where it restates a number it says where it comes from.

**Vocabulary.** *seam*: the set of traits between the shared logic and an engine (1.2). *kit*: the crate `chime-candle`, the
tensor toolbox of the candle engines. *fork*: the modified candle that the kit needs. *NAX*: the neural accelerators of the
M5-class GPU (Metal 4 tensor operations), see 3.3. *AOT*: Metal libraries compiled when the build runs (section 4). *near tie*:
a greedy decision or a beam score whose margin is inside the rounding noise of the two backends, so that either answer is
right (the gates are written around it, 5.3). *oracle*: the Python MLX programs that generate goldens. *replay*: the 42-transcript
run of the voice worker (5.2). *orchestrator*: the coordinating Claude Code session of the port (it ran the sub-agents, the reviews and the benchmark sessions).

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
| `chime-candle` (`crates/candle`), "the kit" | the candle analogue of `chime-mlx`: affine-quantized `Linear` / `Embedding`, `KvArena` and `BeamKvHandle`, norms, RoPE, attention, multi-LoRA, `Qwen3Block`, conv, `EagleDraftHead`, the bidirectional encoder, the parallel safetensors loader, device policy, the fused ops of `src/ops/`, the TF32 policy of the f32 engines (`src/tf32.rs`, 3.4), the warm-up manifests; compiled on every checkout, because the fork it needs is `vendor/candle` (2.2) | 23.6 kLOC of source with its unit tests; `README.md`, `warmup/README.md` |
| `chime-mlx` (`crates/mlx`) | FROZEN MLX kit, `#![cfg(target_vendor = "apple")]` so it is an empty crate off Apple | 5 files; the port changed its manifest, the `cfg`, added the `MlxBackend` marker and re-exports `QuantConfig` and the BPE from `chime-nn` (+/- 60 lines, `bpe.rs` moved) |
| `chime-golden` (`crates/golden`, `publish = false`) | fixture loader and tolerance judge (`candle_tol` of the goldens), the product-parity judge and its CLI `chime-parity`, token-id and CER helpers | dev only |
| `chime-neural`, `chime-voice`, `chime-rewrite` | the domain crates: shared logic generic over the backend, the frozen MLX engine files (`cfg(chime_mlx)`), and the candle engine in `src/candle/` (`cfg(feature = "candle")`) | `src/candle/`: neural 3.9 kLOC, voice 16.0 kLOC, 6.9 kLOC of them in its test modules, rewrite 5.2 kLOC (lines at `7d2c1b3`) |
| `chime-core`, `chime-ffi`, `chime-cli` (`apps/cli`) | feature wiring only (selection lines), the CLI `--backend`, the ledger row of non-MLX engines (`apps/cli/src/ledger.rs`) | |
| `chime-lexicon`, `chime-decoder`, `chime-phonetics` | backend-free, untouched | |

No cycles: `chime-candle` and `chime-mlx` never depend on a domain crate; an engine that needs domain types lives in the domain
crate under the feature gate and uses the kit for tensors. The candle engines are `forbid(unsafe_code)` like their crates; a
kernel that needs `unsafe` would live in `crates/candle/src/ops/` (none does today: the kernels are in the fork).

### 1.4 Features and selection

* **Features** (per engine crate): `mlx` (default; the dependencies are in an Apple target table, so on any other target the feature
  is a no-op) and `candle` (`candle = ["dep:chime-candle"]`: the optional dependency on the kit; there is no `chime-candle/engine` feature any more, and the kit has no `cfg(chime_fork)`: since the vendoring it is compiled whenever a command asks for it). `build.rs` of each engine crate defines the cfg alias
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
  `macos-bundle`, the `bench-*` recipes and the pack/dictionary builders to the candle feature set (Makefile lines 53-125).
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

The MLX path is the product that ships. What it OUTPUTS is unchanged, and there is exactly ONE documented exception to "its behaviour is unchanged": the
tokenizer thread, which changes how long the MLX voice, tagger and rewrite engines take to load, not what they produce (the bullet below, 3.9, 4.3). The evidence
is behavioural, taken in the integration round (on `9b79d99`) and re-run IN FULL on the final tree (the integrator's export `35cf942` of `candle/final`; `7d2c1b3`
differs from it in one comment of `portable.yml`; commands and the exact split in 5 and 5.2): the Route-A candidate dumps of the four suites (contextual 60, dev_suite 1258, test_holdout 1010,
v27_stress 866 queries = 3194) are byte-identical to the dumps of the pristine engine (`max_abs_score_diff` 0.00000); the
libchime_ffi static library exports the same 55 symbols; `make -n` of every `.PHONY` target is identical to `main`'s Makefile
for `BACKEND=mlx` (78 of 78 comparisons; the 84 of 84 against the Makefile of the first integration branch were last run on the tokenizer-thread branch); the real voice, tagger and rewrite engines produce byte-identical output
(`ab_voice` on the three packs, `ab_tagger`, `ab_rewrite` with and without LoRA: 6 of 6 identical) and the replays of the real
engine's dumps have 0 mismatches. The AGENTS.md trio (`cargo +nightly fmt --all`, `cargo clippy --workspace --lib --bins -- -D warnings`,
`cargo test --workspace --lib`) is green; the MLX crates' test counts differ from the earlier rounds only by the tests of the tokenizer thread (rewrite 39 to 41, voice 63 to 65 plus 2 ignored),
and the trio now also builds and tests the kit, which is a member crate on every checkout (465 passed, 0 failed, 3 ignored in all, 2.4); `fmt --check` shows only the five hunks that `main` already has (2.4).
What else the vendoring changed for the default (MLX) build is in the last paragraph of this section.

The MLX files were touched only by moves, delegation and type-parameter plumbing (a rewrite carries an equality test). The
list below is complete: it names every commit of `git log 878a62e..7d2c1b3` that touches a file the MLX build compiles outside
the candle modules and the kit (`-- crates/nn crates/neural crates/voice crates/rewrite crates/core crates/ffi crates/mlx
crates/golden apps Cargo.toml`, minus `crates/candle` and the `src/candle/` directories). Diffstat of the three engine crates
without their candle modules: 45 files, +10,317 / -2,986, most of it new files (the seam, `engine.rs`, `spec_decode.rs`, the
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
  manifests (the kit's warm-up parts; the stop at the kit that they gave an engine's `candle` feature without the fork is gone since the vendoring,
  `654d83d`); `f619f6f` no machine path in a tracked file.
* **corrections of MLX-side docs and guards**: `81243bc`, `94e3662`, `2fdd350` (doc comments of the voice seam), `b66a023` (a NaN
  never passes a conformance comparator).
* **new shared file used only by candle** (additive): `839e08b` `host_mel.rs`, `cfef0f6`, `ac236e4` its tests.
* **the vendored fork** (`candle/vend`, decision a of 2026-12-08, merged as `25ca1cc`): `13881ed` the root `Cargo.toml` (`exclude = ["vendor/candle"]` and a `[patch.crates-io]` of three relative paths), `Cargo.lock` (the
  three candle crates become path packages) and `.gitattributes`; `55d44e4` the directory `vendor/candle`; `267536d` `NOTICE`; `654d83d` the kit is always compiled (`cfg(chime_fork)`, `CHIME_CANDLE_FORK` and the
  kit's `engine` feature are gone, which changes ONE line of each engine manifest: `candle = ["dep:chime-candle"]`). The default (MLX) build is otherwise untouched: `cargo build -p chime-cli` and `-p chime-ffi` do not have the kit in their graph
  (`tools/ci/graph-guard.sh`), but a command that covers the whole workspace (the AGENTS.md trio, `--all-targets`, `--all-features`) now compiles the vendored candle and the kit as one more member crate.
* **the one change that alters code both backends run, re-applied by decision b (2026-12-08): the tokenizer thread.** `f0dbac7` (build the tokenizer while the backend loads the
  weights) with its test and doc commits `2d0cdfa` and `141edf1` (and the merges `ed111a2`, `3df5f5b`) had been taken out by the single
  commit `d270f47`, to keep the MLX path as it was. `2c6044f` is `git revert d270f47`: the same change back in three files, `crates/voice/src/engine.rs`, `crates/voice/src/edit_tagger.rs` and `crates/rewrite/src/model.rs`
  (`AsrEngine::load_from_dir`, `EditTagger::load_from_dir` and `Qwen3RewriteModel::load` build their tokenizer on a scoped thread while the backend loads its weights; the rewrite tokenizer reads the 26 `added_tokens` of
  `tokenizer.json` with a struct of that one field instead of a `serde_json::Value` of the whole 11 MB file), with `62c60f6` (two tagger load-order tests), `88a55a7` and `57fd839` (documentation and comments),
  merged as `c00ca7f`. The eight load-order tests (`cfg(test)`: the six of `fe6f552` and the two of `62c60f6`) say which error a load reports when the tokenizer and the backend both fail (the tokenizer's, as before). The change is
  visible to the MLX engines in how long a load takes (3.9, 4.3), not in what they output (5.2: the MLX identity lanes ran on the merged tree).

Not changed at all (`git diff 878a62e 7d2c1b3` is empty for them): the model-pack formats and every file of `ios/`, `site/`, `paper/`, `packaging/`, `benchmarks/`, both READMEs, `AGENTS.md`
and `.github/workflows/release.yml`; `benchmarks/history.jsonl` (no candle row was recorded, 9.4 decision h). The READMEs still describe `NOTICE` as the list of the third-party lexical data, which is
narrower than the file is now (9.4, decision n). The release process is the same: `release.yml` runs `cargo test --workspace --all-features`, which works on a clean checkout since the vendoring (2.6), and what
ships differs by the `NOTICE` of the bundle (a new source-code section: candle, the MLX-derived kernels, what candle itself ports) and, for a candle build, by the engines. Outside the Rust code the port touched `macos/Package.swift`
(the `CHIME_BACKEND` switch), one Swift smoke test, `.gitignore`, `Makefile` (`BACKEND`), `tools/` (`tools/ci/*.sh`, `tools/candle_warmup_manifest.py`, 8 lines of `tools/e2e_upgrade_sandbox.py`),
`.github/workflows/portable.yml` (manual, disabled by default), `.cargo/config.toml` (the settings of every build and the optional include of the untracked `.cargo/config.local.toml`) and, since the vendoring, the root `Cargo.toml` and
`Cargo.lock`, `.gitattributes`, `NOTICE` and the directory `vendor/candle`.

## 2. Building and testing

**Quick start** (Apple Silicon Mac; details in 2.1 to 2.5):

1. Rust 1.100.0 (`rust-toolchain.toml` selects it; a nightly rustfmt only for `fmt` and `lint`) and Xcode with its Metal toolchain: `export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`.
2. Clone the repository, then `make BACKEND=candle build` and `make BACKEND=candle test` (730 passed, 0 failed, 48 ignored without fixtures: measured on a clean `git archive` export of `35cf942` with an empty cargo home and a fresh target directory; 2.4). Nothing else has to be set up: the candle fork is **vendored in the repository** (2.2), so no fork checkout, no `tools/ci/fork-config.sh` run and no `.cargo/config.local.toml` is needed, for the candle backend or for the default (MLX) build. `tools/ci/fork-config.sh` is now the OVERRIDE for work on the fork itself.
3. The gates of section 5 need the port workspace: packs, goldens and clips through `CHIME_MODELS`, `CHIME_GOLDEN_DIR`, `CHIME_VOICE_GOLDEN_DIR`, `CHIME_AUDIO_DIR` (5.1); without them the tests skip and pass unless `CHIME_REQUIRE_FIXTURES=1`.

### 2.1 Toolchain and prerequisites

* Rust **1.100.0** (`rust-toolchain.toml`, components `rustfmt` and `clippy`; Homebrew's 1.98 cannot parse the manifests), and a
  nightly rustfmt for `cargo +nightly fmt` (`rustfmt.toml` uses nightly options). MSRV was not investigated.
* macOS (the Metal engine): Xcode with its **Metal toolchain** component (`xcodebuild -downloadComponent MetalToolchain`; Xcode
  26 and later ship the compiler separately). Select Xcode per shell, never globally if other builds depend on the Command Line
  Tools: `export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (the Makefile does it for you when the selected
  developer directory has no `metal`). The candle engines compile their Metal kernels **when the build runs** (AOT, section 4); without
  the compiler the build still works, warns, and every process then compiles the kernels at its first use (3 to 6 s per engine, 6
  to 12 s for a cold start). A release-profile build of the kit without the compiler is an error (`crates/candle/build.rs`; `CHIME_CANDLE_AOT=off` builds it anyway). The shipping builds of the default product (`-p chime-ffi`, `-p chime-cli`) do not have the kit in their graph, but `cargo build --release --workspace` does, and on a Mac without Xcode's Metal toolchain it stops there with the steps to take.
* Linux: `libsqlite3-dev`, `pkg-config` and a C toolchain (rusqlite has no `bundled` feature). No GPU is needed or used. On
  **aarch64 Linux a debug build of candle's `gemm-common` fails** (`instruction requires: fullfp16`) unless dependencies are
  optimized: `tools/ci/fork-config.sh --optimize-dependencies` writes `[profile.dev.package."*"] opt-level = 3` (and nothing else, no fork patch) into the untracked
  `.cargo/config.local.toml` for that reason, and the arm64 job of `portable.yml` runs it (a CI job that does not use that script needs the same setting, or `--release`). The claim rests on
  the VM runs of earlier rounds (`cargo test --workspace` rc 0 with that profile); a clean aarch64 debug build without the setting was not repeated on this tree.
  The same setting makes candle's CPU kernels fast enough for the tests on any host: the voice tests that run on the CPU were unusable with unoptimized dependencies (a lane of the integrator was killed after more than 70 minutes; with the setting it took 300 s).

### 2.2 The fork: `vendor/candle`, the lock gate, and the override `tools/ci/fork-config.sh`

The kit needs APIs that crates.io's candle 0.11.1 does not have (`candle_nn::affine`, the ragged and fused attention, `rope_rows`,
`kv_append_rows`, the NAX kernels, host tensors, asynchronous readback, AOT libraries, the pipeline cache). Since the decision of 2026-12-08
(9.4, decision a, taken; branch `candle/vend`, merged as `25ca1cc`) **the repository carries the fork**, so a clean checkout builds and tests the
candle backend, and every `--all-features` / `--all-targets` command, with no local setup:

* **`vendor/candle`** is a copy of three crates of the fork at `chime/integ7` @ `c6e3406b` (`candle-core`, `candle-nn`, `candle-metal-kernels`) with the fork's two licence
  files, a generated workspace `Cargo.toml` and `PROVENANCE.md`: 239 files, 4,627,676 bytes. `PROVENANCE.md` names the fork commit and its subject, the licences, the 15 copied files that name
  Apple Inc. (what the fork ported from MLX) and how to replace the copy; the tests, test data, benchmarks and examples that no manifest declares, and the other crates of the fork, stay in the fork. The
  copy is **generated, never edited** (`.gitattributes` marks it `linguist-vendored linguist-generated`): change the fork, then run `tools/ci/vendor-fork.sh`. The vendored crates inherit their manifests from
  `vendor/candle/Cargo.toml`, a workspace of its own, so the root `Cargo.toml` has `exclude = ["vendor/candle"]`, and its tracked `[patch.crates-io]` puts the three copies (relative paths) in the place of crates.io's candle.
  The tracked `Cargo.lock` resolves the three crates as path packages (no registry source, no checksum, no path of a machine), so it stays as committed. The integrator re-ran the script on the pin in a scratch worktree of
  `7d2c1b3`: `git status` stayed empty, i.e. the committed copy is byte for byte what the script makes of `c6e3406b`.
* **Three ways the workspace gets the fork.** (1) **Vendored, the default**: nothing to do; `tools/ci/fork-config.sh --check` (it needs `jq`) says that cargo takes the candle crates from the vendored copy and
  names its fork commit. (2) **External override**, for work on the fork itself in a clone of its own: `tools/ci/fork-config.sh <fork checkout>` writes the untracked `.cargo/config.local.toml` (listed in `.gitignore`;
  `.cargo/config.toml`, which is tracked and has the settings of every build, `include`s it when it exists), whose `[patch.crates-io]` takes precedence over the tracked one. It names all three crates, from ONE checkout (they depend on
  each other by path, and cargo refuses a mixture: "package collision in the lockfile"), and adds the dev-profile optimization of 2.1; `--force` replaces an existing file (the old one goes to `.cargo/config.local.toml.bak`, also
  ignored by git); `rm .cargo/config.local.toml` goes back to the vendored copy. A clone that has the dependencies of the vendored copy leaves `Cargo.lock` as committed; one that has others makes cargo rewrite it, and that lock is
  never committed (`git checkout Cargo.lock`). With the override the kit builds the same kernels: the vendored build and a pin-override build of `c6e3406b` have the same `KERNELS_ID` (`9055922915b96a2e`) and 34 of 34
  precompiled libraries byte-identical (the integrator's check). (3) **MLX only, unaffected**: `cargo build -p chime-cli` and `-p chime-ffi` (the shipping builds) do not have the kit in their graph (`tools/ci/graph-guard.sh`).
  What does change for the default build is that a command covering the whole workspace now compiles the vendored candle and the kit as one more member crate (1.6, 2.4), and a RELEASE build of the whole workspace compiles
  the kit in the release profile, whose build script wants the Metal compiler (2.1). `tools/ci/fork-config.sh --optimize-dependencies` writes the same file with the optimization alone and no patch.
* **The lock gate** (`crates/candle/tests/build_gate.rs`, part of `cargo test -p chime-candle`: 7 tests and 1 ignored). `cargo update --workspace --offline --locked` makes cargo resolve the whole workspace with the lock frozen,
  so a manifest of the workspace or of `vendor/candle` that asks for a dependency or a version that `Cargo.lock` lacks (a new snapshot of the fork, a release bump without `cargo update --workspace`) fails with cargo's own words. It reads the
  registry index that a build leaves in the cargo home and downloads nothing; in a cargo home that never resolved the workspace there is no index and the test fails with a message that says so (a test run is never in that state:
  the build fills the index first). `cargo pkgid` asks the other question, which directory each candle crate comes from (the vendored one by default, another checkout under an override): it decodes the lock and resolves nothing, so by
  itself it cannot see a stale lock. Further tests pin that a patch of some of the three crates only is refused and that the override takes all three; the ignored one (minutes, `--ignored`) pins that a release build of the kit without
  a Metal compiler stops with the steps to take. `cargo metadata` was tried and rejected for the gate: it wants the packages of every platform and fails offline on a runner whose cargo home holds only what its own build downloaded.
* **Replacing the copy** (`vendor/candle/PROVENANCE.md`, "Updating"): `tools/ci/vendor-fork.sh <clean checkout of the commit to vendor>`, then `cargo update --workspace` (online), then one commit with the copy and `Cargo.lock`. The script
  refuses a checkout with local changes and a destination its `rm -rf` must not touch, only READS the fork (`GIT_OPTIONAL_LOCKS=0`, files from the objects of HEAD, cargo is never run there), gives the same bytes for the same commit, and needs
  python3 >= 3.11 (`tomllib`; the Command Line Tools' 3.9 stops it with a message). A snapshot with other kernels also needs the warm-up manifests recorded again (4.2), and `NOTICE` has to name every file that names Apple Inc.
  `crates/candle/tests/vendored_fork.rs` pins the licence files, the manifests, the `PROVENANCE.md` list, that `NOTICE` names each of those files (whole names, item 6 only), the copyright line of each licence block of `NOTICE`, and that the
  copy names no path of a machine. It cannot see a hand edit of a vendored file that names no Apple (a digest manifest with a verify mode was considered and not added), and AGENTS.md has no line that says never to edit `vendor/candle`.
  The two scripts have hermetic tests (`tools/ci/vendor-fork-test.sh`, `tools/ci/fork-config-test.sh`: a scratch repository, a stand-in fork, a stand-in `cargo`; all cases pass, also under bash 3.2), which the graph-guard job of
  `portable.yml` runs.
* **`NOTICE`** carries what vendoring requires: candle's notice (MIT OR Apache-2.0; its licence files carry no copyright line), the MIT permission notice of the MLX-derived files (Copyright (c) 2023-2026 Apple Inc.), and the notices of what
  candle itself ports (llama.cpp / ggml, YaRN). The app bundle already ships it (`Contents/Resources/NOTICE`). Its wording and the READMEs' and the site's are the maintainer's (9.4, decision n).
* **Size.** `vendor/candle` is 239 files and 4.6 MB; `git archive` of the repository grew from 17.80 to 22.86 MB (tar) and from 5.45 to 6.42 MB gzipped: a clone, and every re-vendor in the history, costs about 1 MB compressed.
* **What the vendoring removed.** The kit's `cfg(chime_fork)` (an empty crate without the fork), `CHIME_CANDLE_FORK`, the `engine` feature with its `compile_error!`, and the Makefile's `candle-fork-check` prerequisite are gone. If somebody
  deletes the three `[patch.crates-io]` lines the kit now stops with unresolved-import errors (26 in a mutation run) instead of a pointed message; `fork-config.sh --check` and the gate say what happened (`git checkout Cargo.toml Cargo.lock`).
* **Which fork the manifests of section 4 were recorded against**: `pinyin_lm`, `audio_tower` and `asr_decoder` against `7733495a` (integ6; integ6b and integ7 have the same product code, line for line) and the two f32 manifests,
  `edit_tagger` and `rewrite_lm`, against `c6e3406b` (re-recorded for TF32, 4.1). A later fork snapshot with other kernels means re-recording them (4.2).

### 2.3 AOT, Xcode and `DEVELOPER_DIR`

`CANDLE_METAL_AOT` (`on`, `require`, `off`) is an **environment variable of the build**, not a cargo feature (the crates.io release has no
such feature, so a manifest that names one would not resolve without the fork). `.cargo/config.toml` sets `on` for every build and
`CANDLE_METAL_AOT_AFFINE` to the seven quantized formats the shipped packs use (`3:64:f16, 4:64:f16, 6:64:f16, 8:64:f16, 4:64:bf16,
4:64:f32:bf16, 4:64:f32`); a format that is missing compiles at run time at its first product (0.1 to 0.5 s each), and `cargo test -p
chime-candle --test aot_coverage` fails when a pack needs one that is not listed. `make BACKEND=candle` sets `CANDLE_METAL_AOT=require`
(a missing compiler or a library that does not compile is a build error) and, for tests, `CHIME_REQUIRE_AOT=1` (the coverage tests fail
instead of skipping); `make BACKEND=candle CANDLE_AOT=off ...` is the opt-out of a development machine without the toolchain.
Cargo does not rerun a build script when a toolchain is installed or selected: `cargo clean -p candle-metal-kernels -p chime-candle`
afterwards. `CHIME_CANDLE_AOT=off` skips the release check of the kit for a build that is only used to measure something else.
Details, sizes and what AOT buys: section 4 and `crates/candle/warmup/README.md`.

### 2.4 The commands, and what each of them needs

Since the vendoring no command needs a checkout of the fork, a local config file or a hand-edited lock: what a command needs is the toolchain it needed anyway. Numbers are of the clean export of `35cf942` (`git archive`, no `.cargo/config.local.toml`,
an empty cargo home, a fresh target directory; `7d2c1b3` differs from it in one comment of `portable.yml`), no fixtures unless a row says otherwise, from `design/tasks/wsint6-report.json` of the port workspace.

| command | needs | note |
|---|---|---|
| `cargo +nightly fmt --all`, `cargo clippy --workspace --lib --bins -- -D warnings`, `cargo test --workspace --lib` (the AGENTS.md trio) | the MLX toolchain (Xcode with its Metal toolchain); nothing about the fork | the kit is a member crate on every checkout, so the trio builds, lints and tests it: its 216 lib tests are in the 465 passed, 0 failed, 3 ignored of `cargo test --workspace --lib` (kit 216, core 21, decoder 13, ffi 2 + 1 ignored, golden 41, lexicon 8, mlx 1, neural 43, nn 4, phonetics 10, rewrite 41, voice 65 + 2 ignored). It does NOT build the candle modules of the three engine crates (`cfg(feature = "candle")`): they come with the `candle` features, below. `cargo test -p chime-candle` (lib and integration tests): 279 passed, 0 failed, 2 ignored, with and without the fixtures |
| `cargo build -p chime-cli` (MLX), `cargo build --release -p chime-ffi`, `tools/ci/graph-guard.sh`, `cargo tree`, `cargo metadata --locked` | no | the kit and the vendored candle are not in the graph of the shipping builds (graph-guard: 20 of 20 rows); the builds and `cargo metadata --locked` rc 0 on the export |
| `cargo build -p chime-cli --no-default-features --features candle`, any `candle` feature, any `make BACKEND=candle ...` | on a Mac, Xcode's Metal toolchain for the ahead-of-time kernels (`CANDLE_AOT=off` without it); nothing about the fork | `make BACKEND=candle build` rc 0 in 66 s; `make BACKEND=candle test` 730 passed, 0 failed, 48 ignored in 253 s (193 crates in the cargo home, none of the MLX ones) |
| `cargo ... --all-features`, `cargo ... --all-targets` on the workspace: `make lint`, `make test` (MLX), `release.yml`'s `cargo test --workspace --all-features` | the MLX toolchain | `--all-features` turns on the `candle` features and `--all-targets` compiles the kit's integration tests and examples. `cargo test --workspace --all-features` 743 passed, 0 failed, 53 ignored (438 s, 218 crates in the cargo home); `cargo check --locked --workspace --all-targets --all-features` rc 0; `cargo build -p chime-cli` rc 0; `cargo metadata --locked` rc 0; `Cargo.lock` unchanged by all of them. Before the vendoring these stopped at the kit with rc 101 on a clean checkout |
| `make linux-check` | the rust-std of both Linux targets (`LINUX_TOOLCHAIN`, recipe in the script header) | `tools/ci/linux-check.sh`: `cargo check` and `clippy -D warnings` for x86_64 and aarch64 Linux from any host (ok, 59 s). Proves cfg gating and type-checking only, not linking or running |
| `make test-portable` | no | first the no-backend shared-logic suites (`-p chime-nn -p chime-neural -p chime-voice -p chime-rewrite --no-default-features --lib`, `RefBackend` and mock devices), then the candle-only workspace `--lib` |
| `make graph-guard` | no | 20 rows, no compilation, seconds |
| `tools/ci/vendor-fork-test.sh`, `tools/ci/fork-config-test.sh` | bash, git, python3 >= 3.11 (the first), `jq` (the second) | hermetic (a scratch repository, a stand-in fork, a stand-in `cargo`): all cases passed, also under bash 3.2 |

Three facts about the checks above. First, what the AGENTS.md trio covers: it runs on every checkout and includes the kit (its lib tests and its lints), but not the candle modules of the engines: for those run `make BACKEND=candle test`
(candle-only workspace: `--workspace --exclude chime-mlx --no-default-features --features <the candle set>,chime-neural/conformance`), `cargo test --workspace --all-features` and the clippy line below. (Before the vendoring the trio passed on a
checkout without the fork *because* the kit was an empty crate there, and said nothing about the candle code.) Second, **`make BACKEND=candle lint` cannot pass as the tree stands**: its
first line is `cargo +nightly fmt --all -- --check`, and five rustfmt hunks that exist on `main` (`crates/core/src/lib.rs` x2, `crates/ffi/src/lib.rs` x3) were left alone on purpose
(decision Q7: keep the seam diffs focused), so `cargo fmt --check` shows exactly those (on `main` too) and the recipe stops there until they are fixed (a separate formatting commit would do it).
Its second line, the clippy half, does pass at `7d2c1b3` (rc 0, no warning, all targets; the integrator's run, which also ran the form of `make lint` for the MLX backend, `clippy --workspace --all-targets --all-features -D warnings`, rc 0) and is the lint to run until then:

```sh
CANDLE_METAL_AOT=require cargo clippy --workspace --exclude chime-mlx --no-default-features --all-targets \
  --features chime-neural/candle,chime-voice/candle,chime-rewrite/candle,chime-core/backend-candle,chime-cli/candle,chime-ffi/neural-candle,chime-ffi/voice-candle,chime-ffi/rewrite-candle,chime-neural/conformance \
  -- -D warnings
```

(`make -n BACKEND=candle lint` prints it.) Third, two rustdoc warnings of `chime-neural` (`tier2.rs`, a private link and an unresolved
`chime_mlx::ByteLevelBpe`; three with the `conformance` feature) make `RUSTDOCFLAGS='-D warnings' cargo doc -p chime-neural` fail as on `main`; the kit, `chime-voice` and `chime-rewrite` (candle features) document cleanly under `-D warnings`.

### 2.5 macOS, Linux, CPU only

* **macOS**: `make BACKEND=candle build | test | lint` (candle-only workspace, Metal kernels compiled ahead of time), `make BACKEND=candle
  swift-build | swift-test | macos-bundle` (static `libchime_ffi.a` with the candle engines, then the Swift app). `cargo test -p chime-candle`
  runs the kit's tests on the CPU and the GPU; `CHIME_TEST_DEVICES=cpu` restricts them to the CPU. At `7d2c1b3` (the export of `35cf942`, 2.4): `make BACKEND=candle test`
  with no fixtures = 730 passed, 0 failed, 48 ignored (681 / 0 / 47 at `be47a42`; tests that need packs or goldens skip unless `CHIME_REQUIRE_FIXTURES=1`).
* **CPU only** (any host): the CPU path is the portable path. On Apple, force it per process with `CHIME_CANDLE_DEVICE=cpu` (Pinyin
  engine; developer knob), `CHIME_TEST_DEVICES=cpu` (tests), or in the product `chime_voice_inprocess_set_cpu_mode` /
  `Backend::set_compute_device(ComputeDevice::Cpu)` (iOS background audio must not touch the GPU; tensors and engines created before the switch
  keep their device). A machine without any Metal device (VM, sandbox, headless runner) falls back to the CPU instead of aborting: candle's constructor
  panics there and the kit catches it in one place (`device::default_device`).
* **Linux**: a flag-less `cargo build|check|test --workspace` is a candle CPU build. `make linux-check` type-checks both architectures from a Mac (ok, 59 s on the export).
  The Linux container recipe (header of `.github/workflows/portable.yml`; the fork is in the repository, so nothing is mounted but the repository itself, read-only; on an arm64 host the dependencies must be optimized, 2.1):
  ```sh
  podman run --rm --cpus 6 --memory 14g -v "$PWD":/src:ro -v chime-linux-work:/work \
    docker.io/library/rust:1.100.0-bookworm bash -c '
      mkdir -p /work/src && tar -C /src --exclude=./target --exclude=./.git -cf - . | tar -C /work/src -xf -
      cd /work/src && export CARGO_TARGET_DIR=/work/target CARGO_HOME=/work/cargo
      tools/ci/fork-config.sh --optimize-dependencies
      cargo test --workspace --lib --no-fail-fast'
  ```
  The form above, with the vendored fork and the `--optimize-dependencies` step, has not been run as written (the header of `portable.yml` says so). Its ingredients were run by the integrator on the aarch64 Linux VM of the M5 Mac (the official `rust:1.100.0-bookworm` image,
  the export of `35cf942` mounted read-only, `tools/ci/fork-config.sh --optimize-dependencies`, through a script of its own): `cargo test --workspace --lib` rc 0 in 170 s (kit 213, neural 77, rewrite 77 + 9 ignored, voice 181 + 27 ignored, 0 failed), the kit
  with the real fixtures on the CPU rc 0 (213 lib tests and every integration test, among them `tf32_policy` 7, `build_gate` 7, `vendored_fork` 7), and the neural gates 45 passed, 0 failed (one process per test). The earlier form of the recipe, which mounted the fork,
  took about 4 minutes on 6 virtual CPUs, and the volume grows to about 16 GB (`podman volume rm chime-linux-work` afterwards). This ran an aarch64 Linux VM on the M5 Mac, **not** x86_64 and not native Linux: x86_64 is type-checked and clippy-checked only
  (`make linux-check`), and the AVX2/FMA CPU kernels have unit tests with a portable reference but were never timed on real hardware. Earlier rounds in that VM: at `9b79d99` (fork integ6, the integration report) the kit with fixtures 198 tests, neural gates 40 passed / 0 failed,
  `cargo test --workspace --no-fail-fast` rc 0, and `chime bench` on the CPU gave contextual_open_suite Top-1 56/60 (93.33 %), Top-3 60/60, `chime-parity` 60/60 identical (max score difference 0.0146 = 0.111 of the tolerance); at `be47a42` (fork integ6b, the final review) the kit lib's
  209 tests and the new voice, rewrite and neural tests passed on the Linux CPU.
* **CI** (`.github/workflows/portable.yml`, **manual and disabled by default**; its `pull_request` trigger is commented out). Jobs: graph-guard (which also runs the two script tests of 2.2), linux on `ubuntu-latest` and `ubuntu-24.04-arm` (the arm64 leg optimizes the dependencies first),
  macos for both backends, ab-neural. **No job has run on a hosted runner.** What no hosted runner has verified (the header of the workflow says it too): that `macos-15` exposes a Metal GPU that the kit's tests can use (a paravirtualized one may lack what a kernel needs;
  `CHIME_TEST_DEVICES=cpu` restricts the tests to the CPU, and candle falls back to its CPU device when there is no GPU); how long the build and the kit's tests take on 3 cores with unoptimized dependencies (which make candle's CPU kernels slow); that `xcodebuild -downloadComponent
  MetalToolchain` works on the image of the day; and the two Linux jobs, for which what was done is `make linux-check` with an empty cargo home (222 crates, no Windows-only one) and, in that cargo home, `cargo update --workspace --offline --locked` and `cargo pkgid --offline` for the
  three candle crates, which answer there (`cargo metadata --offline` does not), so `build_gate.rs` should pass in them. `release.yml` is unchanged and needs no setup: its `cargo test --workspace --all-features` line is the one of 2.4.


### 2.6 How CI and other developers get the fork (decision a: vendored, taken on 2026-12-08)

**Decision (the maintainer, 2026-12-08 about 21:05): the repository vendors the fork** (option 1 below), implemented on `candle/vend` and merged as `25ca1cc` (reviews: `design/recovery/wsvend-review.json`, `wsvend-rereview.json`; two fix rounds). Before it only a checkout that had run `fork-config.sh` could build the candle backend, and `release.yml`
(`cargo test --workspace --all-features` on `macos-15`) and `make lint` / `make test` of the MLX backend stopped on a clean runner at the kit with rc 101 and the message that names the script (`logs/int5c/clean_check_all_targets_9650488.log`, port workspace). The three options, with the costs
the integration report gave:

1. **Vendored copy** (chosen). The prototype was branch `candle/vendored-fork` @ `fb1cb29` (5 commits on `af1d906`, never merged; it vendored `7733495a` and left `NOTICE` alone); the mechanism was re-applied on `candle/vend` on top of the tree of `candle/docs`, with the final fork head (`c6e3406b`).
   `tools/ci/vendor-fork.sh <fork checkout>` copies what cargo needs (`candle-core`, `candle-nn`, `candle-metal-kernels`; a full fork is about 7.8 MB, 300 files) to `vendor/candle` with a tracked relative `[patch.crates-io]`, and `.gitattributes` marks it vendored. **What it costs**: 4.6 MB in the tree (239 files, 4,627,676 bytes; the
   prototype's `7733495a` was 4.9 MB), about 1 MB compressed per clone and per update in history (`git archive` 17.80 to 22.86 MB, gzip 5.45 to 6.42 MB), a re-vendor commit plus `cargo update --workspace` plus re-recorded warm-up manifests for every fork update, `NOTICE` carrying candle's notices and the MIT notice of the MLX-derived kernels
   (done, 2.2), and the lock gate (2.2). **What it proves**, on a clean `git archive` export with no local config, an empty cargo home and a fresh target directory (the integrator, 5.2): `cargo test --workspace --all-features` (the line of `release.yml`) 743 passed, 0 failed, 53 ignored; `cargo check --locked --workspace --all-targets --all-features`, `cargo build -p chime-cli`,
   `cargo metadata --locked`, `make BACKEND=candle build`, `make BACKEND=candle test` (730 passed, 0 failed, 48 ignored) and `make linux-check`, all rc 0 (the vendoring review's run of the `release.yml` line, at its own head `1d351c9`, was 700 passed, 0 failed, 51 ignored). **What it does not prove**: a hosted runner has not run it (2.5).
2. **Git dependency on a published fork**: 0 bytes in the repository and the revision is pinned by the lock, but the fork exists only locally (publishing it is a decision of its own), `deny.toml` has `unknown-git = "deny"` (needs an `allow-git` entry), and every CI build and release
   needs network access to that host for the life of the project.
3. **Sibling path** (`../candle`): 0 bytes, but every developer and CI job must have the fork at that relative path, there is no pin, and `git archive` / `cargo package` break: the worst for reproducibility.

The port had recommended option 1 while the fork is not upstream; the maintainer took it, and decided at the same time not to contribute anything to candle for now (9.4, decision j), which keeps the vendored copy the form of the fork until he says otherwise. Whatever happens to the clone of the fork,
it exists today **only** on the machine of the port (and, for the three crates, in `vendor/candle`): back it up (`git bundle`) before anything else.


### 2.7 Landing the branch

On 2026-12-08 `feat/candle-backend` of the maintainer's checkout (it was at `878a62e`, clean) was fast-forwarded to `candle/docs` (`1be878d`); nothing else was changed there, and it is still there. `candle/final` (`7d2c1b3`) is 48 commits on top of `1be878d`, so the branch fast-forwards to it
(`git merge-base --is-ancestor 1be878d 7d2c1b3` is true; the integrator checked), and `candle/docs2` is `candle/final` plus this documentation. The maintainer does that, not the port. **The checkout needs no `.cargo/config.local.toml`**: the fork is vendored and the candle backend builds as it is; the file is only for work on the fork (2.2). (Until the vendoring
the advice was the opposite, to leave it out on purpose, because with the fork patch every cargo command of the workspace, the default MLX build too, rewrote `Cargo.lock`: that is obsolete now that `Cargo.lock` is tracked with the three crates as path packages.) The shared `.git/info/exclude` had the line `/.cargo/config.toml`, which hid local edits of what is now a tracked
file; it was removed on 2026-12-08 (the line `/.cargo/config.local.toml` stays). The older task worktrees of the port (one per workstream, branches `candle/*`) carry untracked `.cargo/config.toml` files of their own, and the worktrees of `candle/tok` and `candle/tf32` an untracked `.cargo/config.local.toml` that names the fork pin (it overrides the vendored copy with the same
bytes; removing it builds the vendored one): a fast-forward of such a worktree to a branch that tracks the file would replace the first silently (section 9.4, housekeeping).


## 3. Devices, dtypes and policies

### 3.1 Device selection and fallbacks

* One GPU device per process (`device::default_device`, created lazily; `CandleBackend::configure`, the first call of every engine's load, starts
  its creation and first command submission on a thread, `device::start_gpu`): candle compiles its Metal kernels per device and all engines share
  one command queue and one allocator. Default = Metal on Apple targets when a GPU can be created, the CPU everywhere else. `set_compute_device(Cpu)`
  forces the CPU for every device resolved afterwards (the ffi `set_cpu_mode` path); `CHIME_CANDLE_DEVICE=cpu|gpu` does it per process for the
  Pinyin engine (a developer knob: it selects the device of the engine the caller chose, never the engine).
* No Metal device (a VM, a sandbox, a headless runner), or a device that cannot be created: candle's constructor *panics* there, the kit catches it
  at that one place and answers "no GPU": the default device is the CPU, an explicit GPU request is an `Err`.
* Empty tensors (a step of no rows, a prompt of no tokens) are legal inputs of every kit entry point and give an empty result on every device: several
  of candle's Metal kernels panic on zero elements *while holding the device's command lock*, which poisons every later Metal call of the process, so
  the kit answers such inputs itself (swept by `tests/degenerate_inputs.rs`).
* A hostile or damaged model file is an `Err` (never a hang, never unbounded memory), see 3.9.

### 3.2 Activation dtypes per engine

| engine | GPU | CPU | why |
|---|---|---|---|
| Pinyin (kit `Qwen3Block`) | the dtype of the embedding rows: f16 in the shipped pack | the same (the engine does not change dtype on the CPU) | like MLX; the dense tiny test bundles are f32 |
| voice audio tower and decoder | f16 | f32 (candle's CPU matmul has no half kernel) | like MLX |
| edit tagger | **f32** | f32 | the CPU and Metal then run the same kernels and give the same decisions; f32 matches an independent f32 evaluation to a few 1e-5 relative with 10 to 1000 times less error than the reference engine's bf16, and is as fast as bf16 for a 6-layer model that reads 85 MB of weights per call (`tagger.rs`, `default_dtype`) |
| rewrite (Qwen3-1.7B) | **f32** | f32 | MLX runs the 4-bit base in bf16 and promotes the whole network to f32 once the LoRA is mounted, so f32 is the regime of the shipped variant and, for the bare base, removes the bf16 rounding noise instead of copying it. Weights, scales and biases stay packed 4-bit / bf16 on the device |

bf16 activations with quantized weights are used by no engine; the fused ops fall back to the composed code for them (`ops::fusable`). The column is the dtype of the ACTIVATIONS, and each engine crate pins it with a test against `tf32::Engine::gpu_activations` (3.4). On a GPU with the neural accelerators the two f32 rows run their products of 4 or more rows at TF32 precision by default (3.4).

### 3.3 The neural-accelerator (NAX) kernels

The M5-class GPU (Metal GPU generation 17 or later) has neural accelerators that Metal 4 reaches through tensor operations
(`MetalPerformancePrimitives`). The fork has kernels for them (`affine_qmv_nax_*`, `affine_qmm_t_nax_*`, the dense `gemm_nax_*`; the structure follows the NAX
kernels of MLX 0.32.5), used for **4 or more rows** of a quantized product and for the dense f16/bf16 product. They are chosen only where
`candle_metal_kernels::nax_supported(device)` is true: the architecture name Metal reports says generation 17 or later (`applegpu_g17s`; an unknown name counts as
old) **and** macOS is 26.2 or later (asked at run time with `objc2::available!`, so the crate builds and runs on older systems and GPUs) **and** the kernels did not fail to build **and**
they are not switched off. Consequences worth knowing:

* `CANDLE_METAL_DISABLE_NAX=1` switches them off (what every other Mac does: used by the validation CI of 7.1, by the second recording of the manifests, by the
  second and third modes of the test board in 5); `CANDLE_METAL_NAX_FAIL_BUILD=1` fakes a failure of their source to build at the first use (the process then
  remembers the failure, runs that product and every later one on the other kernels, and a fused product that only the accelerators cover is answered with separate operations).
  The gates run in the three modes **on / off / fail**; M1 to M4 were never available, so "off" is a simulation of the kernel choice, not of the hardware.
* The Metal-4 sources cannot be in the library table compiled for Metal 3.1 / macOS 14, so the AOT build has a **second table** (`xcrun metal -std=metal4.0
  -mmacosx-version-min=26.2`; a library compiled for 26.0 gives wrong results with Xcode 27.2, 26.2 gives what the run-time compiler gives, bit for bit). Only an NAX
  GPU on 26.2+ looks into it; with an Xcode before 26 the NAX libraries are compiled at their first use (183 ms against 37 ms for the first 4-row product, measured).
  Default AOT build of the fork: 51 libraries (37 of Metal 3.1, 14 of Metal 4), about 20 MB; the 7 affine formats of the shipped packs that Chime's list asks for are 1.56 MB of that kind. `CANDLE_METAL_AOT_NAX=off`,
  `CANDLE_METAL_AOT_AFFINE_NAX`, `CANDLE_METAL_AOT_SOURCES` restrict it (section 8).
* **f32 and bf16 activations**: with f32 the accelerators cut both operands at 10 bits of mantissa (TF32: results 0.9993 times the exact ones on average, 7.5e-4 of
  their size away), so those products take them only when TF32 is allowed: the rewrite model and the edit tagger ask for it by default on a GPU that has the accelerators, nothing else does (3.4); with bf16 the host never chooses NAX kernels (the decoded weights would be rounded to 8 bits).
* NAX kernels are an *optimization with the same numbers within the tolerances*, not a different model: the gates (section 5) run on, off and fail and must agree, with the known near ties of 5.3.
* A near tie of the Pinyin beam search moved between kernel choices in the beginning (a query of the 4 suites, 0.825 against 0.792), which is why the residual add is not fused on non-NAX GPUs (3.5).
* Known hazard: under the Metal validation layers the NAX kernels with a fused norm and the 33-48 row simdgroup-matrix products are unstable (7.1).

### 3.4 TF32

**What it is.** With f32 activations the accelerators cut both operands of a product at 10 bits of mantissa (TF32) and accumulate in f32: the results are 0.9993 times the exact ones on average and 7.5e-4 of their size away; against an exact f64 product of the same 4-bit matrix the error of a product of
4 or more rows is about 2e-7 of the largest value with the f32 kernels and about 4e-4 with TF32 (slope 0.9996: `tests/tf32_policy.rs`). The fork lets its accelerator kernels take an f32 product only when that is allowed (`CANDLE_METAL_ALLOW_TF32`, or `candle_nn::affine::set_allow_tf32`). MLX's
`MLX_ENABLE_TF32` is on by default, but it gates only MLX's NAX kernels, which the shipped product is built without, so the shipped product never uses TF32.

**Decision c, TAKEN (the maintainer, 2026-12-08): TF32 is ON by default for the two engines that compute in f32 on a GPU, the rewrite model and the edit tagger, on GPUs that have the neural accelerators, and off everywhere else.** Implemented on `candle/tf32` (merged as `0e00f6f`; review
`design/recovery/wstf32-review.json`: ship, no high or medium finding). The policy is ONE module of the kit, `crates/candle/src/tf32.rs`:

* **Who asks.** `tf32::allow_for(engine, device, dtype)` is called by the function that loads each f32 engine (`CandleChatLm::load_on`, `CandleTaggerNet::load_on`) and by nothing else: a source scan in `tests/tf32_policy.rs` fails when the fork's `set_allow_tf32` is called outside `tf32.rs` or an `allow_for` appears that
  is not one of the two. The Pinyin reranker and the voice tower and decoder compute in f16 on a GPU (`tf32::Engine::gpu_activations`, pinned by a test in each engine crate and agreed by the packs of `tests/aot_coverage.rs`) and never ask: their products take the accelerators with or without TF32 and are bit for bit what they
  were (hashes of 12 products before and after a request; the Pinyin dev60 dumps of the merged tree are byte-equal to the pre-policy CLI in 6 of 6 cases, the review's in 18 of 18).
* **When.** The request is the first thing a load does, before the prewarm, the weight reads and the load-time warm-up pass, and it is made iff the engine is an f32 engine, loads with f32 (a bf16 or f16 backbone, as the tests of the tagger load, never asks), the device has the accelerators (`ops::has_accelerators`: generation 17 or later, macOS 26.2 or
  later, not `CANDLE_METAL_DISABLE_NAX`, kernels not failed to build) **and** `CANDLE_METAL_ALLOW_TF32` is not set. Tests pin the order (the pipelines that a load with the warm-up pass creates, a scan of the two functions); five mutants that move the request behind the warm-up, the prewarm or the weight reads each fail one.
* **What wins.** An explicit `CANDLE_METAL_ALLOW_TF32` wins in both directions: any set value counts as explicit. The fork reads only `true`, `t`, `yes`, `y` and `1`, **in lower case**, as on; every other value (`0`, `off`, an empty one, and also `TRUE`, `True`, `on`) is off, so a user who writes `CANDLE_METAL_ALLOW_TF32=TRUE` to turn it on gets it off,
  without a message.
* **Process-wide and sticky.** The switch belongs to the process and is never withdrawn; the environment variable is the only opt-out (there is no programmatic one and no per-engine scope: 9.4, decision p). A load that FAILS has asked all the same: documented and pinned by tests, not withdrawn (a withdrawal needs a count of live
  requests across threads, makes "never withdrawn" false, and changes nothing in the product, where only these two engines run f32 on the accelerators). The first f32 engine that loads turns it on for the f32 products of every engine of its process and changes nothing for the f16 engines. One latent case: the Tier-2 judge's backbone
  follows the dtype of its embedding rows (f16 in the shipped bundles, f32 in its synthetic test bundle), so a bundle with f32 rows and quantized layers would run at TF32 in a process that has loaded an f32 engine (none ships).
* **The app runs three processes, and none hosts all four engines**: the Pinyin reranker is in the IME daemon, the voice engine with its edit tagger in `Chime --voice-worker`, the rewrite model in `Chime --rewrite-worker` (`macos/Sources/ChimeIME/main.swift`; `chime_voice_inprocess_*` is the iOS app's entry, which links no candle engine).
  The voice worker is the one process of the product that mixes the dtypes (f16 tower and decoder, f32 tagger): the tagger's load turns TF32 on there and the f16 engines go on as they did (worker replay: every field identical with `ALLOW_TF32` unset, 0 and 1). The CLI built with the candle feature and the test binaries host several engines.
* **Tests.** Test binaries run their tests as threads of one process, so a test that loads an f32 engine on an accelerator GPU turns the switch on for the tests that run after and beside it. The kit's own tests load no engine (`tests/tf32_off.rs` says only that the KIT alone leaves f32 at its precision; the engines ask). The engine tests that
  compare an f32 product on a GPU with a reference use the tolerance of TF32 where `tf32::may_apply(device)` says it may be in force (rewrite reference decoder 5e-4 to 4e-3 of (1 + scale), measured worst 8.4e-4; tagger CPU against GPU 2e-4 to 1.2e-2 of rms, measured 3.7e-3), and the `CANDLE_METAL_ALLOW_TF32=0` and `CANDLE_METAL_DISABLE_NAX=1` lanes keep the tight bounds alive.

**What it does to the numbers, and to decisions.** (The ignored tests `tf32_against_f32_on_the_real_packs` and `tf32_against_f32_on_the_real_pack` print them again; the integrator re-ran them on the merged tree.) The rewrite model's prefill logits differ from the f32 run by 4.6e-4 to 2.8e-3 of their rms on the 10 dumped prompts (max abs 0.046) and the greedy tokens are the same (the
closest f32 step has a margin of 0.111); the edit tagger's hidden states differ by 2.6e-4 of rms, with 0 argmax flips on 12 drafts and the same decisions on 629 drafts (12 dumped, 17 of `ab_tagger`, 600 synthetic). **That is the evidence of the tests, and "no decision changed" is true of those samples only.** The independent review took wider samples (2026-12-09; scratch tests that are not in
the tree): 66 varied prompts of about 100 to 1,833 tokens with and without the LoRA, 132 greedy decodes of up to 96 tokens, and **2 of the 132 changed a token** under TF32 (at step 20, where the two largest f32 logits are 0.016 apart, and at step 8, 0.0013 apart; the f32 decodes have 27 steps with a margin below 0.1; the prefill logits moved by 1.2e-3 of their rms at the median and 6.5e-3 at the worst); the
tagger decided the same on 3,029 short drafts and differed on 1 of 220 long ones (4 to 32 synthetic drafts joined: a comma that the f32 run keeps and the TF32 run drops). So about 1.5 % of that rewrite sample took another path at a near tie. That is the expected effect of TF32 and consistent with the decision, not a defect, and not "nothing". Against MLX the 600-draft tagger A/B has the same 4 differing drafts
with and without TF32.

**Where the default is not bit-identical to the tree before it** (`be47a42`). With `CANDLE_METAL_NAX_FAIL_BUILD=1` the edit tagger differs in the last bits of f32: the request makes its first f32 product try the accelerators, their build fails, `nax_supported` turns false for the process, and the residual add then runs composed instead of the fused kernel that the tagger kept using before (hidden
states by at most 5.5e-7 of rms, pointer logits by at most 3.8e-3 on values of rms about 64, the decisions of 629 drafts the same; a test pins 2e-5). The rewrite model is bit for bit the same in that mode, and both engines are bit for bit the same with `CANDLE_METAL_DISABLE_NAX=1` and with `CANDLE_METAL_ALLOW_TF32=0`. With `ALLOW_TF32=0` on a GPU that has the accelerators the prewarm still warms the `[nax]`
part (it follows `nax_supported`, not the switch), so the f32 engines create their `[legacy]` kernels at first use (a few ms each, from the precompiled libraries): a TF32-aware selection of the part was not done (4.1, decision p). The flight recorder does not record the TF32 state.

**Speed.** The benchmark sessions of 6.5 measured the tree at the commit named there; see the text of 6.5 for the setting each side ran (what they call `candle-tf32`, `CANDLE_METAL_ALLOW_TF32=1`, is what the policy makes the default on a GPU with the accelerators, and `CANDLE_METAL_ALLOW_TF32=0` is the setting of the earlier default). The sanity check of the tf32 branch (indicative, **not a result**: no MLX arm, the latency tests of the tree, `with-bench-lock`
acquired at loads 10.98, 6.64 and 7.67, AC power, 7 rounds with 4 variants interleaved process by process, GPU round trips of 151 to 303 us against the harness limit of 300 us): default against `ALLOW_TF32=0`, rewrite time to first token p50 26.0 against 46.8 ms without the LoRA (0.55) and 30.5 against 52.8 ms with it (0.58), edit tagger per call p50 1306 against 1750 us (0.75), decode per token unchanged (1.003 and 1.000); the default
against the frozen `be47a42` binary run with `ALLOW_TF32=1`: 1.000, 1.000 and 0.999. The reviewer's own check (lock at load 5.62, quiet gate passed in 5 of 5 rounds at 98 to 116 us) gave 0.569, 0.564 and 0.723.


### 3.5 Fusion policies (`ops::FusionPolicy`)

Every fused op is a function with the signature of the composed kit code it replaces and **falls back to it** (CPU, dense weights, bf16, shapes no kernel covers, an active LoRA
on a fused projection), so correctness never depends on a kernel; `ops::fused_calls()` counts the fused kernels per thread so that the tests can assert a fusion happened.

* **More than one row** (beam steps, prefill, tower windows): `rms_norm_linear` (input norm + QKV), `rms_norm_gate_up_swiglu`, `linear_residual` (+ residual add), `linear_gelu` (tower),
  used inside measured row ranges (`FusedRows::MEASURED`: norm+QKV 4 to 16 rows, gate/up from 2, residual from 2, GELU from 4; one row is *not* fused: 2 to 6 % behind). `CHIME_CANDLE_FUSION`
  (`0`/`off`/`none`, or a list of `norm_linear`, `gate_up`, `residual`) and `CHIME_CANDLE_FUSION_ROWS` override them for A/B runs.
* **The residual rule.** The residual add of more than one row is fused only on a GPU **with** the neural accelerators (`ops::residual_fusion_allowed`); on every other GPU it stays a separate dispatch.
  Reason: the fused epilogue rounds the sum once where MLX rounds the product to f16 and then the sum, and the beam search of the Pinyin model is sensitive enough to take another path at a near tie
  (the `dev_suite` query `nashiyiduannanwangdehuiyi`, candidates 0.4 to 0.8 below MLX's with the residual fused next to the fused gate/up on the simdgroup-matrix kernels). The accelerators are not free
  of such ties (a fresh query `mingtianhaiyaojinhuo`: gate/up and norm+QKV each move one candidate by about 0.47, 89 % of a tolerance of 0.528), which is why the margin on queries outside the 4 suites is
  put at about 11 %. A set `CHIME_CANDLE_FUSION` decides on every GPU. No kernel is wrong: a fused epilogue that rounds like MLX would remove the restriction (a request in the fork's backlog, 9.2).
* **One row** (the decode step of a single sequence, voice decoders): the matrix-vector kernel `affine_qmv_few` takes the RMS norm, the gated SiLU, the bias and the residual inside the product (6 dispatches per
  layer instead of 12; 5 with the one-dispatch attention). The choice is **per model** (`crates/voice/src/candle/one_row.rs`, keyed by the decoder's hidden size), and the rule is "the parity gates decide":
  a product is in a model's default set only if (1) taking it out of the set costs at least 3 % per token (locked interleaved A/B) and (2) the set leaves every transcript of the 42-transcript replay as the
  composed code leaves it, with the accelerators, without and with their kernels failing.

| decoder | fused by default | evidence (indicative: M5 Max, AC, lock, idle-GPU round trip 250 to 280 us so the strict gate was not passed) |
|---|---|---|
| hidden 1024 (voice 0.6B) | norm+QKV, gate/up, residual adds, the attention of the step | each costs when taken out: 4.2 %, 13.8 %, 7.2 %, 5.1 %; the set takes the step from 1.59 to 1.22 ms (-23 %); head 0.4 % (not in); replay 42/42 in all three modes |
| hidden 2048 (voice Pro, with or without the acoustic adapter) | gate/up only | alone -4.0 to -4.4 % per token; the attention adds only 2.0 to 3.1 % on top (not shown to cross the line); `CHIME_CANDLE_ONE_ROW=all` would give -16.8 % but moves `zh_tech_01` of Pro+LoRA (3 of 42 transcripts: "4D简化" for "4D算量化", a near tie) |
| any other size | none | not measured |

  The key is the hidden size alone **on purpose** (a key with bit widths would silently switch a shipped pack off when its widths change); the price is that a retrained or requantized pack of the same hidden size
  inherits the entry untested, so such a pack must be **replayed before it ships** (`crates/candle/README.md`, "Shipping a new pack", with the full recipe; a test pins that the real configs of the shipped packs select their entries).
  `CHIME_CANDLE_ONE_ROW` replaces the table as a whole (`0|none`, `1|all`, `nax`, or a list of `norm_linear,gate_up,residual,head,attention`). The rewrite decoder has its own composed layer and takes
  the one-dispatch attention (`CHIME_CANDLE_FUSED_DECODE_ATTN`, `auto`: the rewrite decoder on every GPU, the 0.6B voice decoder on NAX GPUs only, never from 1,024 keys or for bf16 / a beam step / a prefill) -8 to -9 % per token (indicative).
* **The waiver (decision e).** Both table entries say `residual_everywhere: true`: the residual add of ONE row is fused on **every** GPU although that of more rows is not. The only evidence is the M5 replay of the three packs with
  `CANDLE_METAL_DISABLE_NAX=1` and `NAX_FAIL_BUILD=1`, which changes the kernels of the products of more rows and not the one-row kernel; the argument is that the one-row kernel (`affine_qmv_few`) is selected by the planner before any branch
  for the accelerators or the GPU generation. Nothing was run on an M1 to M4. `CHIME_CANDLE_ONE_ROW=nax` restores the conservative behaviour at 7 to 9 % of the 0.6B step on those GPUs.

### 3.6 The CPU attention route

On the CPU, `attn::sdpa` runs the fork's tiled CPU attention kernel (`candle_nn::ops::sdpa`, tiled from 64 queries and spread over the rayon pool) at every size on Apple silicon and on aarch64 Linux, where it beat the composed
matrix-product route by 1.3 to 8.9 times at the shapes of the engines (indicative, `cpu_bench attn-large`); on any other CPU (x86_64: `Matmul::Unmeasured`) it takes the composed route from 256 queries, as a precaution. `CHIME_CANDLE_CPU_ATTENTION=fused|composed` forces a route for A/B;
`cargo run --release -p chime-candle --example cpu_bench -- attn-large` is the timing gate (exit 1 when the kit's route is more than 15 % slower than the better one; PASS at 0.97 to 1.01 at `9ab8643`, with the caveat that it compares the route with itself on Apple and aarch64, 9.3).

### 3.7 The allocator

The fork replaces candle's Metal allocator with a bounded, recycling one (small blocks from MTLHeaps, a residency set committed once per submission, buffers recycled instead of freed at every sync; `CANDLE_METAL_POISON=nan` fills every block handed out
with unspecified contents with 0xFF bytes, NaN in every float type, to catch reads of unwritten memory). The cache is bounded by 1/8 of the recommended working set unless `CANDLE_METAL_CACHE_LIMIT_MB` says otherwise. The **voice engine caps its idle cache at 1 GiB** when it loads
(`device::cap_gpu_cache`, `CHIME_CANDLE_VOICE_CACHE_CAP_MB`, `0` = none): the audio tower's convolutions run on the whole utterance (about 35 MB per second of audio, a 60 s clip peaks near 2 GB), and without a cap a long dictation leaves its peak
behind for the life of the process (2.0 GB footprint after a 60 s clip). Cost of the cap, end to end `transcribe`, indicative: +4 % at p10 for a 22 s window, nothing for 5 s (`asr.rs`). Memory numbers of the engines: 6.7.

### 3.8 The lookahead decode loop

A greedy decode on a GPU runs **one step ahead** of the host (voice and rewrite decoders; Pinyin beam steps use a single readback per call instead). The token of step *t* is the device `argmax` (`argmax_row`, lowest index wins ties like MLX), stays in
shared memory, and the embedding of step *t+1* reads it there, so step *t+1* is encoded and committed before the host has seen token *t*; the host reads each token one step late (`PendingVec` of the fork, whose documentation is the contract) and handles it (end of sequence, repetition
guard, cancellation, callback) while the device runs the next step. Promises (`crates/candle/README.md`, tests in `voice/candle/decoder.rs`, `rewrite/candle/ahead.rs`): (1) **the same ids, bit for bit, as the sequential loop** (`CHIME_CANDLE_VOICE_PIPELINE=0`,
`CHIME_CANDLE_REWRITE_AHEAD=0`, and always on the CPU); (2) **the extra step is harmless**: when a decode ends (end of sequence, budget, repetition loop, cancel) one step is in flight and nobody reads it; it wrote its K/V into the arena slot the host gave it, the host does not advance the arena length, so
that slot is garbage beyond the end that the next use overwrites and no attention reads (the tests run the arena filled with NaN beyond what was written); a decision that depends on the value of token *t* (a stop, a guard, a forced token) is taken one step late and the step committed meanwhile is discarded; (3) **cancellation** is polled once per token and returns after the step in flight (about 1 ms for the 0.6B, 4 to 13 ms for Pro).

### 3.9 The engine load path

`loader::load_raw_tensors*` reads a validated safetensors file straight into the memory of its tensors with positioned reads on up to 8 threads (`CHIME_CANDLE_LOAD_THREADS`): no host copy; on Metal the tensor *is* the shared buffer that was read into (`HostTensor`, `Allocator::alloc_for_host_write` of the fork). The q/k/v and gate/up
projections are read into the rows of one tensor each (the fusion `Linear::concat_outputs` would build by copying), and the bounds that the fused-norm safety check needs (`ops::norm_product_is_safe`) are computed from the bytes on the way in (instead of 6 read-backs per layer). The file is **not memory-mapped**: tensors are at arbitrary offsets
(none page- or 16-byte-aligned; in three packs not even 4-byte-aligned, which the packed u32 weights need), a file truncated under a mapping is a SIGBUS where `pread` gives an `Err`, and the first GPU touch of a mapped buffer was slower (87 against 38 ms for the 508 MB of the 0.6B pack, indicative). **Validation of hostile files stays**: the header is checked completely and with checked arithmetic against the file length before anything is
allocated (819,977 mutations and 401 crafted files compared with the `safetensors` crate in the review: zero panics), every shard of a sharded model has its header names checked, the fusion planner walks the layer indices the *file* has (a `num_hidden_layers` of 5e7, 1e9 or `usize::MAX` is the error of the first missing layer in 10 to 600 MB and 0.01 to 0.5 s in all five engines), and the tests of that contract run the load in a child process that `chime_candle::hostile` kills past a memory cap or time limit.
One residual hazard of that contract (review of the last commit, low): the voice engine prebuilds its KV arena on a thread from the *unvalidated* configuration before the weights are checked; the footprint grows about 4 MiB per counted layer (250 layers: 1.7 GB, 500: 2.8 GB; capped at 16 GiB) until the first error (9.1). Engine load times: 4.3; their phases: `CHIME_CANDLE_LOAD_PROFILE=1` (7.2).

**The tokenizer thread** (decision b, taken 2026-12-08; 1.6 lists the commits). `AsrEngine::load_from_dir` (`crates/voice/src/engine.rs`), `EditTagger::load_from_dir` (`crates/voice/src/edit_tagger.rs`) and `Qwen3RewriteModel::load` (`crates/rewrite/src/model.rs`) build their tokenizer on a scoped thread while the backend loads the weights, **for both backends** (a load ends when the later of the two
is done), and the rewrite tokenizer takes the 26 `added_tokens` of `tokenizer.json` from a struct with that one field instead of a `serde_json::Value` of the whole 11 MB file (the same entries; about 40 ms of the rewrite saving is this typed read and not the thread). The thread can hide the time of the tokenizer and no more: built alone as the first thing of a fresh process the voice and tagger tokenizers take 15 to 27 ms and the rewrite model's 85 ms
(125 ms with the Value). When the tokenizer and the backend both fail, the load reports the tokenizer's error, as before (eight tests pin that, and the swapped order fails one of them in each of the three engines). What it costs: a pack whose tokenizer does not load now has its weights read before the error comes back, about 50 to 85 ms later (MLX voice 0.1 to 61 ms, MLX rewrite 8.7 to 84 ms, candle 54 and 61 ms);
`std::thread::scope` `spawn` panics when the process cannot create a thread, and the three loaders have no sequential fallback (reproduced at the 16,382-thread limit of a process; the thread is unnamed; the panic path of the tokenizer thread has no test): 9.1. The load profile has no row for the tokenizer (its `voice load` row is the backend's load alone). What the thread saves in a load: 4.3.

## 4. Cold start and warm-up

### 4.0 The layers

Metal compiles a kernel twice: source to AIR (a library, seconds) and AIR to GPU code (a pipeline, 5 to 150 ms). 94 % of the original cold start of the candle engines was the first step (the Metal compiler front end: `reduce.metal` 3.1 to 3.6 s,
`mlx_gemm` 2.8 to 3.2 s, `sdpa` 1.7 to 2.0 s). Three layers remove it, a fourth is off by default (all details and numbers: `crates/candle/warmup/README.md`):

1. **Precompiled libraries (AOT)**, build time, 2.3: the build embeds the libraries (one 0.2 MB library per quantized format, because bits and dtypes are template parameters, not function constants), so a process creates them from data in about a millisecond instead of compiling for 3 to 6 s. A format missing from
   `CANDLE_METAL_AOT_AFFINE` compiles at run time (about 0.2 s the first time: 187 to 273 ms with 2 or 3 libraries from source against 20 to 25 ms precompiled). Not precompiled by design: group sizes 32 and 128, 2 and 5 bit, any other dtype combination, the optional Tier-2 reranker pack (its file is not in the port workspace: add its formats to
   `tests/aot_coverage.rs` and to the list when it is available), and the `*_nax` sources in a build with an Xcode before 26.
2. **Prewarm** (`device::prewarm`, called by every engine's loader with its manifest): creates the pipelines of the manifest on background threads while the weights load. A manifest that does not match the kernels is harmless (an unlisted pipeline is created at first use, a listed one that no longer exists is skipped) but worthless;
   `cargo test -p chime-candle --test warmup` fails when a manifest names a kernel that is gone. `CHIME_CANDLE_PREWARM=0` turns it off.
3. **A file of GPU code** (`device::enable_pipeline_cache`, from `CandleBackend::configure`): an `MTLBinaryArchive` per GPU architecture, OS build and kernel set, `pipelines-<architecture>-<os build>-<kernels>.metalar`, in `~/Library/Caches/candle-metal` for the installed app (the repository's `.cargo/config.toml`
   sets `CHIME_CANDLE_PIPELINE_CACHE_DIR=target/candle-metal` for the processes cargo starts, so that tests do not fill the user's caches). The second launch of a build, and the first launch of a new build, find their pipelines there (1 to 5 ms against 5 to 50 ms). Rules (fork `pipeline_cache.rs`): it deletes only what it made, by the
   exact form of the name and kind (archives beyond the 4 most recently used; its own `.writing-<pid>-<n>` directories and old `.tmp<pid>-<n>` files, when 10 minutes old; never `pipelines-ci.tmp-cache`, `*.tmpl` or another program's `<uuid>.metallib`), so the directory may be shared; a directory that cannot be used (read-only, sandboxed, not a
   directory) is no error and prints nothing (`CANDLE_METAL_LOG_COMPILE=1` says why); a write that fails is not retried on a timer (it once spun a core and printed 14,500 lines a second) and is retried after the next addition, `flush`, `close` or exit; one process-wide lock serializes every archive operation because Metal crashes the process when two archives are written at once (4 or more writers);
   the file is read on a thread of its own (about 2 ms per MB, 40 ms for the 23 MB all the engines of a build fill it with) and pipelines created meanwhile wait for it. **Not used under the Metal validation layers** (the debug device crashes loading a file written without them). `CANDLE_METAL_PIPELINE_CACHE=off` turns it off, a path chooses the directory.
4. **Forward passes on silence at load** (`CHIME_CANDLE_WARMUP=1`): off by default. With layers 1 to 3 they buy nothing the first dictation can measure while the system's shader cache is warm, and they lengthen the load (0.6B: load + first clip 197 ms without, 271 ms with; Pro 370 against 596 ms; indicative, load 130 to 150). With a **cold** system cache (first launch after an OS update or after the kernel set changed) the
   pipelines that the prewarm threads have not finished are compiled by the first request: first clip 229 ms (131 to 428) against 71 ms with the passes, rewrite first token about 300 against 51 ms (independent review of the load work, 5 rounds, load 89 to 109, indicative), while load + warm-up + first clip together are still shorter without them (1,148 against 1,313 ms): the first dictation after such an event pays about 0.15 to 0.5 s more. Decision f, 9.4.

### 4.1 The manifests

`crates/candle/warmup/*.txt`, one per engine, in the format of `candle_metal_kernels::pipeline_spec` (source, function, function constants, definitions; tab separated). Three parts, told apart by comment lines the fork's tools read as comments: lines before any marker (both kinds of GPU), `# [nax]` (only GPUs with the
accelerators), `# [legacy]` (only the other GPUs). `prewarm` warms the common part and the part for the GPU it runs on (`nax_supported`, so `CANDLE_METAL_DISABLE_NAX=1` and a failed NAX build select the other part), and a manifest recorded on an M5 serves every Mac (`PrewarmSummary.nax` says which part ran; `tests/warmup_parts.rs` runs both kinds of GPU on an M5).

| manifest | engine | common | `[nax]` | `[legacy]` |
|---|---|---:|---:|---:|
| `pinyin_lm.txt` | Pinyin reranker (beam steps through the fused ragged attention, prefix cache, candidate scoring, LoRA, heads) | 79 | 21 | 18 |
| `edit_tagger.txt` | edit tagger, f32 backbone (its products of several rows run on the accelerators at TF32) | 55 | 15 | 14 |
| `audio_tower.txt` | audio tower | 37 | 38 | 20 |
| `asr_decoder.txt` | ASR text decoder (0.6B, Pro, Pro+LoRA; what the engine creates beside the tower's) | 45 | 44 | 41 |
| `rewrite_lm.txt` | rewrite decoder (its prefill runs on the accelerators at TF32) | 66 | 12 | 10 |

Counts as in `warmup/README.md` (a test, `warmup.rs::the_readme_quotes_the_counts_of_the_manifests`, fails when they drift). The rewrite model and the edit tagger compute in f32, which reaches the accelerators only at the precision of TF32: they ask for it when they load on a GPU that has them (3.4), so since decision c
the `[nax]` part of each holds the kernels of the accelerators for their f32 products (the matrix-vector `affine_qmv_nax_*` and the tile kernels `affine_qmm_t_nax_*`, with every combination of their alignment constants, and for the tagger the fused variants of the residual add and of the norm) and the `[legacy]` part the kernels of the other GPUs that the same products take there. Before TF32 the rewrite manifest had
one part (44 + 0 + 0: an f32 product never reached the accelerators) and the tagger's `[nax]` / `[legacy]` parts were small (7 and 5) because the residual add is fused into the product kernel on NAX GPUs alone (3.5). **Recorded again for TF32** (`candle/tf32`, against the fork `c6e3406b`): both modes, with sweeps of 31 prompt lengths (4 to 1,000 tokens, rewrite) and 18 tagger lengths (10 to 384) and the worker
replay of the three voice packs, because the products of a prompt take other kernels at 4 to 16, 17 to 256, from 32 and from 800 rows; the common part of the rewrite manifest also grew by 22 pipelines that are not about TF32 (f32 `gemm` alignment variants of the LoRA products and `sdpa_vector_float_128` at the swept lengths). The f32 libraries of the accelerators (`4:64:f32:bf16`, `4:64:f32`) were already in the second AOT table, and `tests/aot_coverage.rs`
now requires and runs them. With `CANDLE_METAL_ALLOW_TF32=0` on a GPU that has the accelerators the prewarm still warms the `[nax]` part, so the f32 engines find their `[legacy]` kernels at first use (3.4).

### 4.2 Re-recording the manifests (recipe)

Needed after any change of the kernel set, of an engine's hot path, of a pack's formats, or of the fork snapshot (`pinyin_lm`, `audio_tower` and `asr_decoder` were recorded against `7733495a`, `edit_tagger` and `rewrite_lm` against `c6e3406b`: 2.2). Recording needs an M5-class Mac with macOS 26.2 or later (both kinds of GPU are recorded on it), the model packs and goldens of the port workspace, and a quiet-ish machine (nothing is timed).
The scripts live outside the repository (`$CHIME_PORT/scratch/int4/{record_manifests,build_manifests,check_complete}.sh` and `select_part.py`, and for the TF32 recording of `edit_tagger` and `rewrite_lm` `scratch/tf32/{record_f32,check_complete}.sh`, for the final tree `scratch/final/check_complete.sh`; the same recipe is in `warmup/README.md`, "Recording"); this is what they do:

```sh
# 0. build frozen binaries of the tree: release `chime` (candle), the test binaries of chime-neural / chime-voice / chime-rewrite
#    (`cargo test --no-run`, candle features), `kit_bench`; export CHIME_MODELS, CHIME_GOLDEN_DIR, CHIME_VOICE_GOLDEN_DIR, CHIME_AUDIO_DIR, CHIME_REQUIRE_FIXTURES=1
# 1. record every workload TWICE: `on` (as is) and `off` (CANDLE_METAL_DISABLE_NAX=1, what every other Mac does), the warm-up itself off
export CHIME_CANDLE_PREWARM=0 CHIME_TEST_DEVICES=gpu          # [ off: export CANDLE_METAL_DISABLE_NAX=1 ]
rec() { f=$1; shift; env CANDLE_METAL_RECORD_PIPELINES=rec-$MODE/$f.txt "$@"; }   # one line per pipeline a process creates
#   pinyin_*  : `chime bench <suite> --route-a --beam-width 8 [--incremental] --backend candle --dict core.imedict --neural models/base/neural`
#               over dev, holdout, contextual, long-context (60 to 700 chars) queries whole and incremental; the neural test binary's real-golden,
#               heads (SmartPunct, EAGLE ghost) tests; `kit_bench cold`
#   tagger_*  : voice test binary: `candle::tests::tagger::{tagger_latency_per_tag_call (CHIME_TIMING_ARMS=metal-f32), edit_tagger_decisions_equal_the_real_engine_dump,
#               edit_tagger_decisions_equal_the_17_ab_tagger_decisions}`   (the f32 arm only: the bf16/f16 arms are comparisons, not product paths)
#   audio_*   : `candle::audio_tower::tests::{bench_audio_tower_on_the_15s_clip, real_clips_match_the_real_engine_from_the_samples}`
#   rewrite_* : rewrite test binary: `candle::tests::latency::{candle_nolora, candle_lora}`, `candle::tests::golden::r2_the_three_greedy_rewrites_with_lora_equal_mlx`
#   asr_*     : the gates that run PCM -> mel -> tower -> decoder on the 0.6B, Pro and Pro+LoRA packs (v2_1, v2_2, v2_3, v2_5, the edge-input test) one per process
#   (the worker replay of the three packs, `oracle/voice/worker_driver.py product`, adds what no single test has; split its pipelines by activation type into asr_* and tagger_*)
# 2. merge the recordings of both modes into a manifest with its three parts (the generator also ENUMERATES the alignment variants of Gemm, steel_attention and the
#    NAX tile kernels, because a recording never has them all):
tools/candle_warmup_manifest.py --on rec-on/pinyin_*.txt --off rec-off/pinyin_*.txt > crates/candle/warmup/pinyin_lm.txt     # likewise tagger_*, audio_*, rewrite_*
tools/candle_warmup_manifest.py --on rec-on/asr_*.txt --off rec-off/asr_*.txt --skip-on rec-on/audio_*.txt --skip-off rec-off/audio_*.txt > crates/candle/warmup/asr_decoder.txt
tools/candle_warmup_manifest.py --self-test
# 3. completeness: run HELD-OUT workloads (other query ranges, other clip lengths 1 to 30 s, the CER gates, the 17 tagger decisions, other rewrite tests) with the warm-up ON and
#    CANDLE_METAL_RECORD_PIPELINES; every pipeline of the run must be in the part of the manifest that this kind of GPU warms up:
comm -13 <(select_part manifest... on|off | sort -u) <(grep -v '^#' run.txt | sort -u)      # must print nothing
cargo test -p chime-candle --test warmup --test warmup_parts       # every listed pipeline can be created, both kinds of GPU
```

Result on the final tree (frozen binaries built from the export of `35cf942`, the held-out workloads listed in `warmup/README.md`, `design/tasks/wsint6-report.json`): complete in **48 of 48 held-out runs with the accelerators on and 48 of 48 with them off** (the 46 runs of the earlier script plus two held-out length sweeps of the f32 engines), nothing missing; the worker replays of the three packs (6 of 6 runs complete) create 231 distinct pipelines with the accelerators and 209 without, none outside the manifests; zero libraries compiled from source in 27 of 27 engine runs (nine workloads in each of on, off and fail: neural, neural incremental, tagger twice, rewrite with and without LoRA, voice Pro, voice 0.6B, audio tower) and in 9 of 9 first-product runs
(`CANDLE_METAL_LOG_COMPILE=1`, `MTL_SHADER_CACHE_SIZE=0`). The earlier results of this paragraph (46 of 46 at `9ab8643`; 76 of 76 in the review of `be47a42`, whose 76-run list is not a script that exists; 231 and 208 pipelines) are history. The first NAX product takes 35.0 to 36.2 ms (against 15.6 to 16.7 ms for the non-NAX control; measured at `9ab8643`). What a manifest lacks is created at first use (a few ms from the file or the system cache, tens when neither has it): never an error. After a change of an engine's kernels **re-run the held-out check** (the 17 tagger decisions and the worker replay once found pipelines that the tagger's recording lacked; because the prewarm creates the whole manifest part, a run that creates exactly the pipelines of the part proves little more than "nothing outside the manifest").

### 4.3 Cold-start numbers

Fresh process, cold system shader cache (`MTL_SHADER_CACHE_SIZE=0`), M5 Max, taken under the bench lock in sessions at load 18 to 126 (review of the AOT work; **indicative**, the ratios are the point): first forward passes of the Pinyin model 6.6 s without AOT, 0.37 to 0.45 s with the libraries, 0.11 s adding the prewarm, 0.023 s adding the GPU-code file;
for a whole engine load before the load work 9.7 to 12.5 s, 0.50 to 0.74 s, 0.19 to 0.28 s, 0.14 to 0.19 s, 25 to 51 ms with everything. In the warm-system-cache state (the usual second start) the load of an engine took, on the tree before the tokenizer thread (`candle/docs`; 9 interleaved fresh processes, lock acquired at load 5, AC, quiet gate not passed: indicative): voice 0.6B 68 ms, Pro 70 ms, rewrite 139 ms (150 ms with the LoRA), tagger 68 ms, Pinyin reranker 100 ms; the loader that copied every tensor twice took 262 / 591 / 560 / 136 / 161 ms.
**With the tokenizer thread** (decision b, in the tree since `c00ca7f`; 3.9) the loads are shorter by the amounts of the table in `crates/candle/README.md` ("What it comes to on the real packs"), which is the place for the loads themselves too: seven locked sessions of interleaved fresh processes (2,268 runs, none failed; 72 to 156 pairs per row; the bench lock acquired at loads of 3.9 to 7.6, AC power, power mode 0, the quiet gate of the final benchmark passed at the start of each and after every lane, machine load 3 to 26 while they ran; INDICATIVE, a sanity check and not a result).
Saved per load, as the median of the paired differences (before minus after) with the lowest and the highest median of a cell in brackets: **MLX** voice 0.6B 17 ms (5 to 26), voice Pro 15 ms (5 to 31) and edit tagger 19 ms (5 to 33), i.e. 15 to 19 % of the load, and the rewrite model about 100 ms (72 to 119; 102 ms with the LoRA), about 49 %, of which about 40 ms is the typed read of `added_tokens` and not the thread; **candle** voice Pro 6.5 ms (4.5 to 8.9), the rewrite model 56 ms (45 to 72; 61 ms with the LoRA, 55 to 70), and voice 0.6B and edit tagger about 3 ms (2.8 ms; -0.3 to 5.7 and -5.8 to 9.8), which is as large as the noise of one session (the figures "3 to 56 ms" and "30 to 60 %" of the revert of `d270f47` and "19 to 58 %" of the first report of the re-application are superseded: they came from one or two sessions and a weaker statistic).
The MLX voice, Pro and tagger rows fall into two groups of sessions, 22 to 24 ms in four of them and 7 to 9 ms in three, which this work could not explain (the review's own sessions lie between the two): read the rows as "about 7 to 24 ms", a spread of 5 to 33 ms per cell, not as a figure, and the production regime of the app as unknown. The Pinyin reranker builds no tokenizer that way and its load is as it was. How these compare with the shipped MLX engine is the question of section 6 (the final session).
`CHIME_CANDLE_LOAD_PROFILE=1` prints a table of the phases of a load per thread (`read`, `bounds`, `fuse`, `gpu_start`, ... in `src/profile.rs`). A Mac without the Metal compiler at build time loses all of this except the system cache: libraries compile at first use, 6 to 12 s for a cold start.

## 5. The test board

**Where each result was taken.** The candle gates below were run on the final tree by the integration round of 2026-12-09 (report `design/tasks/wsint6-report.json` of the port workspace) and, for the three merged changes, by their own rounds and independent reviews (`wstok-report.json` and `wstok-rereview.json`, `wstf32-report.json` and `wstf32-review.json`, `wsvend-report.json`, `wsvend2-report.json` and `wsvend-rereview.json`, all in `design/tasks/` or `design/recovery/`); the integration's own last-gate review (`design/recovery/wsint6-review.json`) had not finished when this was written. A row that names `7d2c1b3` means this: the clean-export lanes (a `git archive`, no `.cargo/config.local.toml`, an empty cargo home, a fresh target directory), the MLX lanes, the replays, the completeness, cold-start, override, Command-Line-Tools-only, Swift, cargo-deny, rustdoc and container lanes ran on the export of `35cf942`; the kit lanes and the engine lanes ran in the worktree at `2cf96d4` / `35cf942` (a README-only difference); the harness's `build_inputs.sh` (6.1) ran on `7d2c1b3` itself. `7d2c1b3` differs from `35cf942` only in the comment of `.github/workflows/portable.yml` (one file, 4 lines added, 3 removed; no test reads that file), so the tests are of the code of `7d2c1b3`. The fork is the vendored `c6e3406b`. The engine lanes in the worktree ran with an untracked `.cargo/config.local.toml` written by `fork-config.sh --optimize-dependencies` (the optimization of the dependencies alone, no patch: the vendored copy stayed the fork), because the CPU halves of the voice tests are unusable without it (2.1); the kit lanes and every clean-export lane ran without any config file. A number from an earlier round says so in its row (the integration round: `design/tasks/wsint5c-report.json`, tree `af1d906`, binaries `9ab8643`, fork integ6, the same product code; the polish round: `wsint5cp-report.json`, `be47a42`, fork integ6b).
**The MLX identity row was re-run in full on this tree.** Its evidence used to come from the integration round on `9b79d99` (`logs/int5c/lane_{mlx-identity,mlx-ab-1,mlx-ab-2,mlx-gates,make-identity}_9650488.out`) and carry over because nothing outside the candle modules changed; the tokenizer thread changes three files that the MLX build compiles (1.6), so the lanes were run again, first on `candle/tok` and then by the integrator on the merged tree.

The rule of all gates: **compare with tolerances, never bitwise**, and thresholds come from checked-in files (`golden/*/tolerances.json`), never from test code. A gate that needs fixtures **skips and passes** without them; set
`CHIME_REQUIRE_FIXTURES=1` when the result matters (a green run on a machine without the packs proves nothing).

### 5.1 Fixtures: what they are and where they live

| variable | value in the port workspace | used by |
|---|---|---|
| `CHIME_MODELS` | `$CHIME_PORT/models`: **public release packs** (the nine directories that `$CHIME_PORT/fetch_models.sh` creates from `tyrchen/chime` releases, sha256-verified: `base` (the Pinyin pack is `base/neural`), `micro` (the iOS CoreML model, not used by the port), `voice-0.6b`, `voice-pro-1.7b`, `voice-pro-lora`, `edit-tagger`, `rewrite-lora` (the 16 MB rewrite adapter only), `pack-classics`, `pack-tech`) and `app/Chime.app` for `core.imedict` and the VAD weights (the public v0.27.0 app zip in `models/zips`, which the script does not fetch). **Local overlays**, which the script does not create: `voice-0.6b+eagle-mechanics`, `voice-pro-1.7b+acoustic-lora`, `rewrite-run-nolora`, `rewrite-run-lora` (symlink directories over the packs, built once by hand; recipe: "one-time overlays" in section 2 of `$CHIME_PORT/golden/voice/README.md`, named in `oracle/rust-dump/voice/patches/README.md`; see also `design/tasks/WS-R.md`), and `rewrite-base`, the public stand-in `mlx-community/Qwen3-1.7B-4bit` @ `3b1b176` that the rewrite overlays point at (fetched from Hugging Face: the app's own rewrite base pack is not a release asset of any tag, and another base would change the goldens) | kit real-model tests, loader equality (`loader_real` reads `rewrite-run-nolora`), `aot_coverage` header check (reads `voice-0.6b+eagle-mechanics` and `rewrite-base`), voice gates (Pro+LoRA reads `voice-pro-1.7b+acoustic-lora`), rewrite gates (`rewrite-run-*`), benches |
| `CHIME_GOLDEN_DIR` | `$CHIME_PORT/golden/neural` (+ `alt_mlx_0.32.2/`: the build the Rust MLX actually links, non-NAX; the primary dumps are MLX 0.32.5 which uses NAX kernels on an M5) | kit `ops_unit` / `snlm_rows` goldens, the tagger arm |
| `CHIME_SEAM_GOLDEN`, `CHIME_REAL_GOLDEN_DIR`, `CHIME_REAL_MODEL_DIR`, `CHIME_REAL_LORA_CLASSICS`, `CHIME_REAL_LORA_TECH`, `CHIME_PRODUCT_GOLDEN_DIR` | `golden/tiny/tiny-rand-v1`, `golden/neural` (or its `alt_` twin), `models/base/neural`, the two `.imepack/lora.safetensors`, `golden/product` (the real engine's Top-5 per query of the 4 suites) | the neural board and `chime-parity` (`bin/candle-gates` sets them all) |
| `CHIME_VOICE_GOLDEN_DIR`, `CHIME_AUDIO_DIR` | `golden/voice` (the real engine's dumps `real_engine/*.{json,safetensors}`, `ARCHITECTURE.md`, `tolerances.json`), `audio/` (14 clips, `transcripts.txt`) | voice, tagger and rewrite gates |
| `CHIME_REQUIRE_FIXTURES=1`, `CHIME_REQUIRE_AOT=1`, `CHIME_TEST_DEVICES=cpu\|gpu` | | strictness and device selection |

The goldens come from the **Python MLX oracles** (`$CHIME_PORT/oracle/{neural,voice}`, `venv` with `mlx==0.32.5`) and were cross-validated against the real Rust MLX engine (`oracle/rust-dump`), by a different author than the candle port (N-version rule). Reference for the gates is the `alt_mlx_0.32.2` twin
(what the product links); `golden/product` is the real engine's own output. Losing `golden/`, `oracle/` and the models means losing these gates (the nine public packs can be fetched again, the overlays and the rewrite base have to be rebuilt as above): see 9.4 (housekeeping).

### 5.2 The gates

| gate | command (from the repository root, fork configured) | expected result on the final tree |
|---|---|---|
| **kit** | `cargo test -p chime-candle` in four modes: default, `CANDLE_METAL_DISABLE_NAX=1`, `CANDLE_METAL_NAX_FAIL_BUILD=1`, `CANDLE_METAL_POISON=nan` (and `CHIME_TEST_DEVICES=cpu`, below) | **279 passed, 0 failed, 2 ignored in each of the four modes** (worktree at `2cf96d4`, with the fixtures, 307 to 312 s each with unoptimized dependencies); also 279/0/2 with only the Command Line Tools selected (no Metal compiler: one warning that the AOT compile is not possible) and in the run with the pin as an external override (the same lock, `KERNELS_ID` and 34 libraries as the vendored build). 255/0/3 at `be47a42`: +12 tests of the vendoring, +11 of TF32, +1 of the integration. `CHIME_TEST_DEVICES=cpu` was not run on the Mac in this round: the aarch64 Linux VM ran the kit on the CPU with the fixtures (2.5). With the fixtures it includes the real-model goldens (`tests/model_goldens.rs`), loader equality on real packs, `aot_coverage` (the f32 libraries of the accelerators are required and run since TF32). `CANDLE_METAL_POISON=nan` makes a read of unwritten memory loud |
| **neural board** | `candle-gates --worktree . --suite dev_suite:300` (port workspace `bin/candle-gates`; also under `CANDLE_METAL_POISON=nan`, and in the off / fail modes) | **46 of 46 rows green** at `7d2c1b3` (45 at `be47a42`: the tf32 branch's Pinyin dtype-pin test adds one; 41 at `af1d906`): every `candle::` test of `chime-neural`, each in **its own process** (a shared body `abort()`s on an engine error), plus the parity row. Rows: N.2 generic Reranker / LoRA / Route-A on candle; N.1 tiny fixtures vs the Python oracle (2e-4), the seam laws L1 to L5, the real goldens on `golden/neural` AND `alt_mlx_0.32.2`; E.3 the synthetic Tier-2 judge; heads (SmartPunct, EAGLE ghost), loader, prefix planner, engine contracts (arena growth, `BeamKv::clone` of a 20-token KV far below 10 us, no `dyn` in the engine sources); N.3 parity on 299 queries: 299/299 top-1 identical |
| **real goldens** (145 checks, 7 groups) | the board's `candle_reproduces_the_shared_real_goldens` rows; `CHIME_CANDLE_DEVICE=gpu\|cpu` | 0 failed in the 46-row board at `7d2c1b3`; worst observed/allowed (`9ab8643`, not re-measured) 0.391 / 0.409 (primary), 0.478 / 0.414 (alt), GPU; 0.507 / 0.488, 0.490 / 0.488 on the CPU |
| **product parity N.3** (four suites) | `candle-gates --parity-only --suite contextual_open_suite \| dev_suite \| test_holdout \| v27_stress_1000` (`chime bench --route-a --beam-width 8 --dump-cands`, judged by `chime-parity` against `golden/product`) | see 5.3 |
| **incremental dumps** | `chime bench dev60.tsv --route-a --beam-width 8 [--incremental] --backend candle --dump-cands` (in earlier rounds also with `CANDLE_METAL_COMPUTE_PER_BUFFER` = default, 1, 3, 7 and with `CANDLE_METAL_POISON=nan`) | at `7d2c1b3` the batch and the incremental dumps (59 queries each) in on, off and fail are byte-equal to those of the frozen `be47a42` CLI in 6 of 6 cases (md5: incremental with NAX `b5c01966...`, off and fail `c804952d...`; batch with NAX `733f1210...`, off and fail `ed72cf5c...`); in the review of the TF32 branch 18 of 18 across `CANDLE_METAL_ALLOW_TF32` unset, 1 and 0. At `9ab8643` the five incremental dumps (command-buffer sizes, poison) had one md5: batching of command buffers and poison never change a result |
| **voice V2.1 to V2.5, tagger, tower, edge inputs** | `CHIME_REQUIRE_FIXTURES=1 CHIME_VOICE_GOLDEN_DIR=... CHIME_MODELS=... CHIME_AUDIO_DIR=... cargo test -p chime-voice --no-default-features --features candle --lib -- candle:: --test-threads=1` (the rest of the crate `-- --skip candle:: --test-threads=2`) in on / off / fail / poison and with `CANDLE_METAL_ALLOW_TF32=0` | **`candle::` 122 passed, 0 failed, 27 ignored; the rest 61 passed, 0 failed, 1 ignored**, in each of the five modes (113/26 and 59/1 at `be47a42`; the first lane takes 240 to 300 s with optimized dependencies, 1004 s under poison). The CPU lane (`CHIME_CPU_CLIPS=all CHIME_CPU_STREAMING=1`) and the ignored stress `invariants::stress_random_drafts_never_change_the_output` (1,560 random-draft decodes; on, off, fail in earlier rounds) were not run in this round. V2.1 decoder rows within `parity.asr_decoder`; V2.2 greedy ids equal except documented near ties; V2.3 `deliver_speculative == deliver_greedy`, preview verification equals cold greedy; V2.4 CER per clip not above MLX's; V2.5 streaming ticks equal the dump; the edit tagger's decisions equal the real engine's on the 12 dumped drafts and the 17 `ab_tagger` decisions (also with TF32: 0 differ on 629 drafts, 3.4) |
| **worker product replay** | the real worker loop (Pass 1, VAD trim, edit tagger, Pass 2, finalization) over 14 clips x 3 output styles = 42 transcripts per pack, `oracle/voice/worker_driver.py product` (recipe in the kit README, "Shipping a new pack") | at `7d2c1b3`: 0.6B 42/42, Pro 42/42 and Pro+LoRA 42/42 with the accelerators (the default, TF32 on for the tagger); off and fail 42, 42 and **39** (Pro+LoRA, see 5.3); the replays create 231 (on) and 209 (off) distinct pipelines, all inside the manifests (4.2) |
| **rewrite** | `CHIME_REQUIRE_FIXTURES=1 cargo test -p chime-rewrite --no-default-features --features candle --lib -- --test-threads=1` | **77 passed, 0 failed, 9 ignored** at `7d2c1b3` in each of on, off, fail, poison and `CANDLE_METAL_ALLOW_TF32=0` (64 / 8 at `be47a42`: + the TF32 policy tests, + the tokenizer tests of the thread, + the failed-load test; 60 at `af1d906`): R.1 greedy token ids equal the real engine's dumps (near-tie rule), R.2 the three greedy rewrites with and without LoRA equal MLX's text, an independent f64 reference (its tolerance is the one of TF32 where TF32 may be in force, 3.4), sampler bit-exact (shared host code) |
| **C ABI** | `cargo test -p chime-ffi --no-default-features --features neural-candle,voice-candle,rewrite-candle --test candle_backend` | 4 passed at `be47a42` (not run separately on `7d2c1b3`; the candle workspace test of `make BACKEND=candle test` includes the crate): the engines behind the ABI are candle, `set_cpu_mode` switches every later engine, the cache controls reach the allocator, the 0.6B voice pack loads |
| **`make BACKEND=candle test`** | no fixtures; a clean export, an empty cargo home | **730 passed, 0 failed, 48 ignored** in 253 s at `7d2c1b3`, 193 crates in the cargo home (681/0/47 at `be47a42`); and `cargo test --workspace --all-features` (the `release.yml` line, MLX environment) **743 passed, 0 failed, 53 ignored** in 438 s, 218 crates |
| **Swift** | `make BACKEND=candle swift-build swift-test` and `make swift-test` | the candle app builds (no libc++ or `mlx` in `otool -L`, 55 symbols in the static library); 19 Swift tests with **1 known pre-existing failure**, `ReleaseContractTests.testReleaseManifestAndBundleVersionsStayInLockstep` (`ios/project.yml` `MARKETING_VERSION`), identical in the MLX build; the same at `35cf942` (`swift-build` rc 0, the candle `swift-test` 19 tests with that one failure, the MLX `swift-test` the same single failure) |
| **MLX identity** | release `chime bench --route-a --beam-width 8 --dump-cands` per suite against `golden/product` (`cmp_cands.py`); `nm` of `libchime_ffi.a`; `make -n` of every `.PHONY` target against `main`'s Makefile; the AGENTS.md trio in an MLX environment; `ab_voice` (3 packs), `ab_tagger`, `ab_rewrite` (with and without LoRA) against the frozen output of the shipped engine; the replays of the real engine's dumps | **Re-run in full on the export of `35cf942` (`7d2c1b3`)**: Route-A candidates byte-identical to `golden/product` on contextual_open_suite 60/60, dev_suite 1258/1258, test_holdout 1010/1010 and v27_stress_1000 866/866 = 3194 of 3194 (`max_abs_score_diff` 0.00000); the 55 `chime_*` symbols of `libchime_ffi.a` = the 55 `no_mangle` functions; `make -n` identical 78/78 against `main`'s Makefile; `ab_voice` (0.6B, Pro, Pro+LoRA), `ab_tagger` and `ab_rewrite` (with and without LoRA) 6 of 6 identical (output md5s b9f8929f, 39de085a, eb2fadae, 2d4b2011, 41ad0e4e and d83b8ff1, the same as in the lanes before the tokenizer thread); the replays of the real engine's dumps: asr 13/13 x3, deliver 16/16 x2, streaming 61/61 x2, tagger 12/12, rewrite 5/5 x2, sampler 0 mismatches; the trio green, `cargo test --workspace --lib` 465 passed, 0 failed, 3 ignored (2.4: the MLX crates' counts moved only by the tests of the tokenizer thread). Earlier: taken on `9b79d99` (integration round) and re-run in part on `be47a42` (review). The tokenizer thread is the one documented exception to "the MLX path is untouched": its effect is on load times (4.3) |
| **graph and compile guards** | `make graph-guard`; `make linux-check`; a clean `git archive` export with no local config and an empty cargo home: `cargo tree`, `graph-guard`, `cargo build -p chime-cli`, `cargo build --release -p chime-ffi`, `cargo check --locked --workspace --all-targets --all-features`, `cargo test --workspace --all-features`, `cargo metadata --locked`, the AGENTS.md trio | 20 of 20 rows; `LINUX CHECK: ok`; all rc 0 on the export of `35cf942`, and `Cargo.lock` unchanged by every one of them. Before the vendoring `cargo check --workspace --all-targets --all-features` stopped at the kit with the pointed message (the Q1 contrast of the earlier version of this table); it is no contrast any more (2.6) |
| **manifest completeness** | 4.2 | **48 of 48 held-out runs complete with the accelerators on and 48 of 48 off, and 6 of 6 replay runs** at `7d2c1b3`; zero libraries compiled from source in 27 of 27 engine runs and 9 of 9 first-product runs (76 of 76 in the review of `be47a42`: 4.2) |
| **vendored fork** | `cargo test -p chime-candle --test build_gate --test vendored_fork` (and `--test build_gate -- --ignored --test-threads=1`, the release check without a Metal compiler); `tools/ci/vendor-fork.sh` on the pin re-run in a scratch worktree; `tools/ci/vendor-fork-test.sh`, `tools/ci/fork-config-test.sh`; `shellcheck tools/ci/*.sh`; `actionlint`; `cargo deny` | `build_gate` 7 passed and 1 ignored (the ignored one passes with `--ignored`), `vendored_fork` 7; the script re-run on `c6e3406b` leaves `git status` empty (239 files); both script tests pass (also under bash 3.2), shellcheck and actionlint are clean; `cargo deny` (0.22.3) `licenses`, `sources` and `bans` ok, **`advisories` fails** as it did before the vendoring (`serde_json` 1.0.154: RUSTSEC-2026-0649, -0650 and -0659, and a yanked `pin-project-lite`; 9.4, decision o) |
| **TF32 policy** | `cargo test -p chime-candle --test tf32_policy --test tf32_off`; the policy tests of the engines (`candle::tests::tf32_policy` of `chime-rewrite` and of `chime-voice`, the dtype pin of `chime-neural`); the ignored report tests (3.4) | `tf32_policy` 7 (child processes: the environment unset / 0 / 1 / other x the accelerators on / off / failing x the engines, bf16 and the CPU; hashes of 12 products before and after the request: exactly the f32 quantized products of 4 or more rows change), the failed-load and request-order tests, the dtype pins; the 15 mutants of the branch and the 5 of the integrator are each killed by a test |
| **CPU timing gate** | `cargo run --release -p chime-candle --example cpu_bench -- attn-large` under `with-bench-lock` | PASS (exit 0) at `9ab8643`: the kit's route within 0.97 to 1.01 of the better route at all 11 shapes |

### 5.3 The known near ties (what a non-zero count means and what does not)

A near tie is a decision whose margin is inside the rounding noise of the two backends: either answer is right, and the gates are written to accept it **only** where the reference's own margin says so (a clear win may never flip).

* **Pinyin parity** (`chime bench --route-a --beam-width 8` against the real engine's Top-5; per-candidate score tolerance `max(0.06, 3 x per_token x n_tokens)`, Top-1 identical on every query whose reference margin exceeds twice the tolerance, Acc@1 / Hit@3 / MRR within 0.3 points):

| suite (queries) | Acc@1 reference -> candle | Hit@3 | MRR | top-1 identical | worst score diff / tolerance |
|---|---|---|---|---|---|
| contextual_open_suite (60) | 93.33 -> 93.33 | 100.00 | 0.9667 -> 0.9667 | 60/60 | 0.0160 (0.121) |
| dev_suite (1258) | 91.65 -> 91.73 | 94.67 | 0.9314 -> 0.9318 | 1257/1258 (1 near-tie flip) | 0.2572 (0.857) |
| test_holdout (1010) | 92.18 -> 92.08 | 94.26 | 0.9318 -> 0.9313 | 1009/1010 (1008/1010 off and fail) | 0.0513 (0.087) |
| v27_stress_1000 (866) | 95.50 -> 95.61 | 99.19 | 0.9722 -> 0.9727 | 865/866 | 0.0474 (0.055) |

  (NAX on, the `9ab8643` run; with the accelerators off and with their build failing: dev 1257/1258 with a worst score difference of 0.872 of the tolerance, test_holdout 1008/1010 (2 flips, 0.086), the others as above; 0 violations in every row; the tree of `7d2c1b3` gives the same numbers in the default mode: worst score difference over tolerance 0.121, 0.857, 0.087 and 0.055, 0 violations, Acc@1 93.33, 91.73, 92.08 and 95.61.) These are numerics, **not** timings: the board never takes the bench lock. A beam search changes path at a near tie because it accumulates f16 rounding differently; that is also why
  the residual add is not fused on non-NAX GPUs (3.5).
* **Voice replay**: Pro+LoRA 39 of 42 on GPUs without the accelerators and with their kernels failing: `zh_tech_01` (three styles) reads "4D简化" where the real engine reads "4D算量化". It is the *composed* code's result too (`CHIME_CANDLE_ONE_ROW=none` gives the same 39), so it is a decode near tie, not a fusion; `CHIME_CANDLE_ONE_ROW=all` makes it 39 with the accelerators as well (3.5). 0.6B with `gate_up` + residual only
  moves `mixed_codeswitch_02` in off / fail (a set that is not the default).
* **Stability across forks**: against the previous round's tree on a *different* fork snapshot (integ5) all 59 candidate lists and the top-1 of the 60 dev queries are identical but 295 scores differ by up to 0.022 (the fork's change); on the same fork the dumps are byte-equal. On the vendored `c6e3406b` the dev60 dumps (batch and incremental, on, off and fail) are byte-equal to those of the `be47a42` CLI, which was built against integ6b (6 of 6; the two forks differ in test code only).
* **TF32** (3.4): the policy moves decisions that sit within a rounding of a tie in the two f32 engines. The gates' samples show none (10 dumped rewrite prompts, 629 tagger drafts), and the review's wider sample does: 2 of 132 rewrite greedy decodes changed a token (f32 margins 0.016 and 0.0013) and 1 of 220 long tagger drafts changed a comma. They are not gate failures and no gate has a number for them.

### 5.4 When to run what

A kernel change, or a new snapshot of the fork: re-vendor (`tools/ci/vendor-fork.sh`, `cargo update --workspace`, 2.2), kit (four modes), the board on, off, fail and poison, the four parity suites in the same modes, the manifest completeness check (4.2), then the voice gates and the replay. A change to an engine's loader or decode loop: the engine's own tests plus the wiring tests (they pin what a load leaves behind: `ops::norm_readbacks`, the load profile
phases, the hostile-count children). A change that touches a shared (MLX-compiled) file: the MLX identity row, always. Never run two heavy lanes at once on a 64 GB machine (the port's machine panicked once when about eight agents compiled and ran model tests together; `bin/heavy` in the port workspace limits that).

## 6. Performance

The goal of the optimization phase was "faster than the shipped MLX engine on Chime's real workloads". Whether that holds is answered by the benchmark sessions of 6.5. None of them was run on a machine that is quiet by the harness's default rules (all are calibration sessions), so they are the best measurements that exist and are indicative; everything else in this section is method, mechanism and earlier indicative evidence. Nothing here is a claim about M1 to M4, x86_64, CUDA, other macOS versions or a loaded machine.

### 6.1 How to measure: the harness `final-bench`

The harness lives **outside the repository**: a private git repository at `$CHIME_PORT/bench/final` (HEAD `8ace0cf` on 2026-12-08 = v1.3 `7fbe1e0` + `tools/salvage.py` and a fix of it + README; the `INPUTS.txt` of the sessions names `7fbe1e0` (version 1.3), the commit they were built from; 5.6 kLOC of Python 3.12 (the `fb` package uses the standard library only) plus 2.8 kLOC of tests and 0.9 kLOC of tools, a 370-line `build_inputs.sh`, a Swift quiet-gate probe `tools/quietgate` and a C load burner for its self-test; launcher `$CHIME_PORT/bin/final-bench`; its `README.md`, 437 lines, documents every rule
and flag). **Binaries are its inputs** (it compiles nothing): `bench/final/tools/build_inputs.sh <rev> <outdir> [--fork <fork checkout>]` builds every one of them from a commit of the Chime tree and writes `INPUTS.txt` (commits, fork, toolchain, sha256 of every binary, and a check that every gate test that the cells run is in the test binary it runs from) and `final-bench.args` (the flags); the inputs of the final session are
`$CHIME_PORT/bench/final-inputs/f2c3555/` (tree `be47a42`, fork integ6b `2f96ba47`, MLX side = the shipped product `878a62e`: `target-baseline/release/chime`, JIT metallib `1,460,840 B`, macOS 14 target, **no NAX kernels**). Run:

```sh
bench/final/tools/build_inputs.sh candle/int4 $CHIME_PORT/bench/final-inputs/<short commit> --fork <fork checkout>
final-bench --smoke --label smoke-x --quiet-required $(cat <inputs>/final-bench.args)   # plumbing proof, 1 round, tiny inputs, NOT a measurement
final-bench --label final-1 --quiet-required --pairs 7 $(cat <inputs>/final-bench.args) # the session: about 4.8 h with the control sides, 3.7 h without (final-bench.noab.args)
final-bench --report-only <label>     # re-render REPORT.md / SUMMARY.txt;   final-bench --self-check   # its own tests, ~15 min, no engine
```
Whether to move it into the repository (under `tools/`, with the Python and Swift sources and the 437-line README) or keep it as a separate repository is a maintainer decision (9.4, decision m): moving costs about 9.4 kLOC (with its tests) of maintenance and a dependency on a pristine MLX build of `878a62e`; keeping it risks losing it with the port workspace.

**The rules of a valid run** (the harness enforces them and says which rule failed first): the machine on **AC power** and not in Low Power Mode; at least 40 GB free disk; **nothing else computing** (no cargo, test binary, `xctrace`, other agent's `MTLCompilerService`, container, browser, indexer; every poller of `with-bench-lock` paused: the lock is a random-order spin lock, not a queue); a GPU quiet gate before and after every run (60 Metal command-buffer round trips,
p50 at most 300 us, calibrated: an idle GPU reads 170 to 210 us in its calibration, neighbour kernels 500 to 1000 us; **the load average does not show GPU contention**), load1 below 4, foreign CPU at most 6 of 18 cores, foreign GPU clients at most 15 % of the run, no foreign heavy process; every measured run is a **fresh process** in a clean environment (all `CANDLE_*`, `MLX_*`, `MTL_*`, `CHIME_*` of the caller dropped), spawned the same way for both sides; sides run **interleaved in
the same rounds** with a balanced (Latin-square) order, after one unmeasured warm-up run; at least 5 valid rounds (default 7) or no verdict; the engine's **output is checked on every run** (Pinyin: `chime-parity` against `golden/product`; voice: transcripts equal MLX's or CER not worse; rewrite, tagger, tower: the engine's own golden gates per candle variant): a faster wrong engine is not a result (exit 4). The harness holds `bin/with-bench-lock` only while measuring.
Sides: `mlx` (the shipped product), `candle` (the product CLI as shipped: AOT libraries, prewarm, the user's GPU-code file, TF32 off), `candle-nonax` (the same binary with `CANDLE_METAL_DISABLE_NAX=1`: what an M1 to M4 would run, as far as the kernel choice goes), cold-start twins `+pc-off` (no GPU-code file: the first launch after an OS update), and with `--ab-bin` two control sides that run both engines inside one binary.

### 6.2 Why a loaded machine flatters candle and punishes MLX, and the state of this machine

The shipped MLX engine is **CPU-bound** on the main thread (profile of the real engine: about 50 % of its CPU time is MLX graph building and `eval` traversal, 42 % Metal command encoding, under 1 % waiting for the GPU; GPU busy about 41 % of the wall time; about 340 command buffers per query), so a busy CPU slows it a lot: in one voice session the same machine made MLX 2.4 times slower than when quiet and candle 1.4 to 1.65 times (0.6B decoder, indicative),
and in the decode-loop A/B of the O7B round "same-session MLX is 1.9 to 2.5 times slower than its quiet value on this machine, so no valid same-session A/B exists". A candle number taken on a loaded Mac therefore **flatters candle**. The earlier per-sentence Pinyin ratios of 0.53 to 0.60 times MLX's were taken under the lock at modest loads, which are not strictly quiet either: O2 (0.60; 5 rotated repetitions of 299 dev queries) with load averages of 4.7 to 8.3 (`wso2-report.json`); O4 (0.53; median of 6 runs in two sessions) with the lock printing 9.4 and the load falling to 3.9 in one session and 10.7 falling to 5.7 in the other, in a script that has no GPU gate (`wso4-report.json`); and the review of the neural engine (0.60, range 0.50 to 0.70; 5 interleaved pairs) at 3.9 to 6.2. They are indicative: the idle load average of this machine is 3.8 to 4.8, and how much the load above it flattered candle is not known. Conversely a quiet Mac can be worse for candle than a busy user machine is. This is why only a session on a machine that is quiet by the harness's default rules would count as a result; none exists, the sessions of 6.5 are calibration sessions, and their ratios are indicative (6.5 says in which direction they are biased and by how much).
The machine of the port was rarely quiet in the strict sense, and never for the hours a session needs. Its idle load average was 3.8 to 4.8, and what an idle GPU's round trip reads depends on the probe: 240 to 290 us in the integration round's, 170 to 207 us in the harness's calibration (limit of the spike's gate: 156 us, which an idle GPU does not meet, although the independent review of the integration round passed it at 147 to 156 us once the GPU was warm, `wsint5c-review.json`; of the harness's: 300 us). So every session of the final benchmark is a **calibration session** (relaxed foreign-noise thresholds, a banner on the report; 6.5), and every earlier number in this document is *indicative*, including those that say "quiet gate passed": that is the gate of the session's own tool (the O2 and O8 sessions of 6.8), not the harness's.

### 6.3 The cells

| cell | what is measured | headline statistic (ratio < 1: candle faster) |
|---|---|---|
| `pinyin-sentence` | `chime bench --route-a --beam-width 8` on the 4 suites (60, 1258, 1010, 866 queries): latency p50/p95/p99, throughput, Acc@1 / Hit@3 / MRR, memory, from the same runs | per-sentence p50 per suite |
| `pinyin-incremental` | the same with `--incremental` (a warm `RouteABeamCache` per keystroke) on the first 300 lines of dev_suite (the sessions of 6.5 used 100 lines = 99 queries) | per-keystroke p50 |
| `pinyin-calls` | the model-API call grid of the real engine (`step_beams_gather_lps` per beam width x KV length) through the same API surface | geometric mean of the call p50 |
| `rewrite` | five prompts, greedy, with and without LoRA: time to first token, decode tokens/s, load, peak memory | TTFT p50 and decode tokens/s |
| `tagger` | per-call latency over 12 dumped drafts and 2 long inputs, both engines in one process | median of the per-input p50 |
| `audio-tower` | whole-tower encode + sync on the 15 s clip, 0.6B and Pro packs (the MLX arm is the oracle's Python port, **not** the Rust binary) | encode p50 |
| `voice-dictation` | `bench_voice`: whole-clip transcribe p50 over 14 clips, live preview tick, final flush, load + warm-up | sum of per-clip p50, per second of audio |
| `cold-start` | process start to first result for the neural engine, rewrite, tagger and voice; fresh copy of the binary, exec'd once before, states W (system shader cache warm) and C (`MTL_SHADER_CACHE_SIZE=0`), with and without the GPU-code file | wall to first result |
| `memory`, `size` | peak footprint and RSS of every run; binary sizes, linked libraries, FFI library sizes and symbols, metallib size | tables |

### 6.4 Reading `SUMMARY.txt` and `REPORT.md`

`$CHIME_PORT/bench/results/final/<label>/`: `SUMMARY.txt` (one line per headline statistic and per cell, with the correctness evidence), `REPORT.md` (everything: per-run tables with the first failing rule, the noise summary, the `Sides` table, the lock loads and power state at every acquisition), `results.json`, `<cell>.jsonl`, `raw/`. Conventions: **ratio < 1 always means candle is faster** (rates such as tokens/s are inverted); the ratio of each candle variant to MLX and `candle / candle-nonax` ("what the accelerators buy") are given with the median, the min-max and a percentile-bootstrap 95 % interval of the median over the valid rounds.
Verdict words: `candle faster` (interval entirely below 1), `MLX faster` (entirely above), `parity` (interval contains 1), `INVALID (noisy)`, `TOO FEW ROUNDS` (numbers shown as `(pre-view)`, **never quote them**), `RUN FAILED`, `NOT AVAILABLE`, and the correctness failures `PARITY FAIL` / `INPUT MISMATCH` / `OUTPUT MISMATCH` (which void that side's verdict, exit 4). Correctness levels per cell: `output-checked`, `gate-checked`, `partly checked`, `timing only`. A session run with any non-default threshold, `--ignore-name`, `--allow-battery`, `--no-preexec` or a lowered verdict floor carries the **CALIBRATION SESSION banner** and is never a final result (every session of 6.5 carries it). Exit codes: 0 ok, 1 harness error, 2 usage (also a label that exists), 3 not quiet, 4 the engine under test failed, 130 interrupted.
Cautions when interpreting: p95/p99 of a 60-query suite are single-sample statistics; the per-sentence latency is the CLI's own timer, identical code on both sides; the cold-start `candle` sides are the SECOND launch of a build (they find the file earlier runs left), the `+pc-off` twins the first; the tower's MLX arm, the rewrite and tagger MLX arms (the frozen MLX path inside an A/B test binary) are not the shipped binary byte for byte (identical by the MLX gates); a ratio from a pre-view line or an unlocked run is not a result, and one from a calibration session is indicative (6.5).

### 6.5 Results of the benchmark sessions of 2026-12-08 (calibration sessions)

State of 2026-12-08. **Machine**: Apple M5 Max (18 CPU cores, 40-core GPU, 64 GB), macOS 26.7.1, Xcode 27.2, AC power, Low Power Mode off. **MLX side**: the MLX engine of the repository's `main` at `878a62e` (v0.28.0-beta.1 plus 15 commits; the rewrite engine exists only after that tag, so no release contains it), built the way the product is built: MLX 0.32.2, its JIT metallib byte-identical to the released app's, macOS 14 deployment target, no neural-accelerator kernels (the harness and this document call it the shipped MLX product). **Candle side**: `candle/int4` @ `be47a42` built against the fork pin `2f96ba47`. **Sides**: `candle` (default: on this Mac the neural-accelerator kernels are used), `candle-nonax` (`CANDLE_METAL_DISABLE_NAX=1`: the kernel choice of a GPU without them; it simulates the choice, not the hardware), `candle-tf32` (rewrite and tagger only: `CANDLE_METAL_ALLOW_TF32=1`), `candle+pc-off` (cold start only: candle without its on-disk GPU-code file). **Arms**: the Pinyin cells run the CLI binaries of the two engines; the call grid, rewrite, tagger and voice cells run drivers and test binaries of the same trees (for the rewrite and the tagger the MLX arm is the frozen MLX path inside the A/B test binary, and for the bare no-LoRA rewrite base it runs bf16 activations where candle runs f32: 3.2); the audio tower's MLX arm is the oracle's Python port of the tower (same C++ kernels, Python host), not a Rust binary. **Harness**: `final-bench` 1.3 (the tools-only commits after it add `salvage.py`; HEAD `8ace0cf`; it lives in the port workspace, 6.1). Ratios are candle / MLX of the same round, medians over the valid rounds with the bootstrap 95 % interval of the median; **ratio < 1: candle is faster**; for the memory rows "faster" means "lower". The tables below are generated from the `results.json` files of the sessions by `bin/final-docs-section` of the port workspace (nothing is typed by hand; the script is archived with the workspace's `bin/`, 9.4 l).

**Every session below is a calibration session** (the harness says so in its banner and calls none of them a final result). The idle load average of this Mac is 3.8 to 4.8 (a resident EDR agent, an IDE's JVM, a browser, chat applications); it is rarely quiet by the harness's default rules, and not for the hours a session needs: video calls running on the same machine kept the GPU 30 to 60 % busy for long stretches, so the default rules (load1 below 4, no foreign process above 0.8 cores) invalidated runs again and again. What was relaxed, and annotated in every report: a foreign process counts as heavy from 3 cores instead of 0.8; the Metal compile service of the measured process is not called heavy (`--ignore-name MTLCompilerService`); load1 limit 6 (sessions 2a, 3a, 3b) or 8 (4a to 4g) instead of 4 (1a and 1b kept 4). In the cold-start session the foreign-CPU limit is 12 cores instead of 6 and the still-spawning workers of the compile service (listed as `(MTLCompilerServi)`) are ignored, because in state C that service compiles the shaders of the measured fresh binary with 5 to 7.4 cores. Unchanged: the GPU round-trip gate (p50 at most 300 us), the CPU spin ratio, GPU utilisation before a run below 15 %, foreign GPU clients below 15 % of the run, AC power and the other rules. A noisy round is repeated (6, 12 or 40 times, by session) and never averaged in; a sub-cell with at least 5 valid rounds gets a verdict.

**Direction and size of the bias.** A loaded machine flatters candle (6.2), and relaxed thresholds work the same way. The same suite measured in different sessions shows how much: dev_suite p50 candle / MLX is 0.429 in `final-1a` (load limit 4, early morning; MLX 45.0 ms), 0.405 in `final-2a` (load limit 6; MLX 48.7 ms) and 0.424 in the first round of the interrupted `final-4d` (a window that passed the harness's default quiet rules, load1 2.7 to 3.2: 19.3 against 45.5 ms); test_holdout 0.405 (1a) and 0.419 (3b); the 60-query suite 0.685 (1a) and 0.584 (2a). The intervals in the tables are within a session. Between sessions the spread is about 5 % for the large suites and 17 % for the 60-query one, and the most candle-favourable session is the one with the loosest thresholds. Read every ratio as plus or minus 5 to 10 %; the evidence word of this section is *indicative* (0). The tower, voice, tagger, call-grid, incremental and cold-start cells were each measured in one session only.

| session | what the numbers below take from it | valid rounds | non-default settings |
|---|---|---|---|
| `final-1a` | voice dictation 0.6B; Pinyin per sentence: `contextual_open_suite`, `dev_suite`, `test_holdout` (the cell was aborted by noise in its fourth suite after 2 valid rounds; the three finished sub-cells were recomputed from the raw records with `salvage.py`, the harness's own `finish_sub`); the rewrite cell of this session is not used (with LoRA 1.30 as in `final-3a`; without LoRA 1.29 against 1.41 there) | 7/7 | heavy from 3 cores, compile service ignored, 6 retries (load limit 4, the default) |
| `final-1b` | ASR audio tower, 0.6B and Pro | 7/7 | as 1a |
| `final-2a` | Pinyin per sentence: `contextual_open_suite`, `dev_suite` (the session was aborted by a video call in the third suite; the two finished sub-cells were recomputed with `salvage.py`) | 7/7 each | + load1 limit 6, 12 retries |
| `final-3a` | rewrite, tagger, memory, with the extra `candle-tf32` side | 7/7 | + `--variant candle-tf32=CANDLE_METAL_ALLOW_TF32=1` |
| `final-3b` | Pinyin per sentence: `test_holdout` (aborted in round 7 by noise, recomputed with `salvage.py`) | 6/7 | as 2a |
| `final-4a` | Pinyin per keystroke (the first 100 lines of dev_suite, 99 queries: the file has a header line; the default 300 lines were tried once in `final-1b` and aborted by load1 4.56 above the limit 4 after 6 retries) | 7/7 | load1 limit 8, 40 retries |
| `final-4b` | Pinyin call grid; sizes (its cold-start cell was aborted by noise: see 4g) | 7/7 | as 4a |
| `final-4c` | Pinyin per sentence: `v27_stress_1000` | 7/7 | as 4a |
| `final-4g` | cold start, four engines, states W and C | 5/5 each | as 4a + foreign-CPU limit 12, compile-service workers ignored |

Sessions that produced no number used here: `final-1e` (interrupted at the pre-flight check), `final-2b` to `2d` (refused at the start: a video call), `final-3c` (v27, interrupted after 1.5 rounds by foreign load, cause not identified), `final-4d` (a repeat of dev_suite, interrupted; its first round is quoted above as a data point only), `final-4f` (cold start, interrupted to fix the ignore list); the refusals of the waiting chain are in `bench/results/final/_refused/`. Correctness evidence of the cells: the Pinyin cells are `output-checked` (every run of the finished rounds judged by `chime-parity`: 35 of 35 in 2a; 18 of 19 in 3b, the 19th being the first run of the aborted round; the incremental cell against the pristine MLX run of round 0: 21 of 21), the rewrite, tagger, tower and voice cells are `gate-checked` / `output-checked` (the engines' own golden gates of the timed binary pass for every candle variant, including `candle-tf32`; the greedy tokens of the rewrite engine equal MLX's in 29 requests x 7 rounds); the call grid and the cold start are `timing only` (their correctness is the gates of section 5).

The p95/p99, throughput and process-wall rows of `contextual_open_suite` (60 queries) are dominated by the first queries of each process (MLX compiles its kernels at first use; half of MLX's 0.58 s wall is a few slow first queries): do not read their ratios (0.07, 0.06, 0.26, 0.38) as steady-state numbers; its p50 row is the one to read. The `max resident set size` rows are higher for candle than for MLX (Pinyin 1.26 to 1.48 times, rewrite 1.9 to 2.0 times) while the peak physical footprint is lower (0.87 to 0.93). For the rewrite engine (no-LoRA variant, one live process per engine, two repetitions, run under `nice`, not under the lock; the files are in `bench/rss-probe/` of the port workspace) the RSS of candle is 1108 to 1114 MB from 0.3 s to the end of the run (so not a transient of the load) and MLX's 573 to 588 MB. `footprint` of the same processes shows that both engines hold about 1.1 GB of dirty IOAccelerator (graphics) memory (candle 1060 to 1118 MB, MLX 1086 to 1193 MB) and total physical footprints that are equal within the noise at the snapshots of 2.5 s and 5 s (candle 1378 to 1452 MB, MLX 1328 to 1497 MB); the peak footprint is lower for candle (1452 and 1456 against 1641 and 1640 MB). The RSS difference is therefore consistent with an accounting difference (`ps` and `time -l` count candle's graphics memory as resident and mostly not MLX's), not with more physical memory; the Pinyin engine was not examined.

##### Pinyin engine, per sentence (`chime bench --route-a --beam-width 8`, four product suites)

Candidates of every run are judged by `chime-parity` against the MLX engine's own candidates (output-checked). `final-1a` ran with the default load limit 4 in the early morning and is the best-conditioned session of the suites it has; `final-2a`, `final-3b` and `final-4c` are the later, more relaxed ones (6.5). The p95/p99, throughput and process-wall rows of the 60-query suite are dominated by the first queries of each process (MLX compiles its kernels at first use).

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|
| contextual_open_suite | per-sentence latency p50 | 2.4 ms | 1.7 ms | 0.685 [0.659, 0.719] | 0.697 [0.667, 0.736] | 7/7 | candle faster | final-1a |
| contextual_open_suite | per-sentence latency p95 | 50.8 ms | 3.0 ms | 0.059 [0.057, 0.357] | 0.082 [0.078, 0.478] | 7/7 | candle faster | final-1a |
| contextual_open_suite | per-sentence latency p99 | 108.5 ms | 4.3 ms | 0.040 [0.039, 0.328] | 0.045 [0.044, 0.370] | 7/7 | candle faster | final-1a |
| contextual_open_suite | throughput | 139 sentences/s | 588 sentences/s | 0.238 [0.227, 0.520] | 0.269 [0.262, 0.595] | 7/7 | candle faster | final-1a |
| contextual_open_suite | peak memory footprint | 466 MB | 434 MB | 0.933 [0.916, 0.934] | 0.942 [0.937, 0.943] | 7/7 | candle faster | final-1a |
| contextual_open_suite | max resident set size | 195 MB | 286 MB | 1.466 [1.440, 1.486] | 1.467 [1.464, 1.486] | 7/7 | MLX faster | final-1a |
| contextual_open_suite | process wall (load + run) | 0.58 s | 0.22 s | 0.380 [0.364, 0.622] | 0.416 [0.404, 0.692] | 7/7 | candle faster | final-1a |
| contextual_open_suite | per-sentence latency p50 | 3.0 ms | 1.6 ms | 0.584 [0.553, 0.698] | 0.572 [0.564, 0.719] | 7/7 | candle faster | final-2a |
| contextual_open_suite | per-sentence latency p95 | 53.7 ms | 3.0 ms | 0.066 [0.054, 0.288] | 0.083 [0.075, 0.397] | 7/7 | candle faster | final-2a |
| contextual_open_suite | per-sentence latency p99 | 73.4 ms | 4.4 ms | 0.058 [0.048, 0.379] | 0.066 [0.053, 0.421] | 7/7 | candle faster | final-2a |
| contextual_open_suite | throughput | 147 sentences/s | 600 sentences/s | 0.264 [0.232, 0.462] | 0.309 [0.277, 0.525] | 7/7 | candle faster | final-2a |
| contextual_open_suite | peak memory footprint | 464 MB | 432 MB | 0.934 [0.917, 0.936] | 0.943 [0.939, 0.946] | 7/7 | candle faster | final-2a |
| contextual_open_suite | max resident set size | 194 MB | 285 MB | 1.475 [1.431, 1.504] | 1.473 [1.432, 1.510] | 7/7 | MLX faster | final-2a |
| contextual_open_suite | process wall (load + run) | 0.58 s | 0.22 s | 0.380 [0.318, 0.564] | 0.411 [0.346, 0.583] | 7/7 | candle faster | final-2a |
| dev_suite | per-sentence latency p50 | 45.4 ms | 19.5 ms | 0.429 [0.427, 0.433] | 0.512 [0.510, 0.520] | 7/7 | candle faster | final-1a |
| dev_suite | per-sentence latency p95 | 181.0 ms | 71.7 ms | 0.397 [0.392, 0.402] | 0.465 [0.460, 0.469] | 7/7 | candle faster | final-1a |
| dev_suite | per-sentence latency p99 | 305.6 ms | 108.4 ms | 0.360 [0.353, 0.368] | 0.442 [0.440, 0.456] | 7/7 | candle faster | final-1a |
| dev_suite | throughput | 17.5 sentences/s | 41.7 sentences/s | 0.421 [0.419, 0.426] | 0.501 [0.497, 0.506] | 7/7 | candle faster | final-1a |
| dev_suite | peak memory footprint | 643 MB | 572 MB | 0.889 [0.887, 0.893] | 0.905 [0.904, 0.913] | 7/7 | candle faster | final-1a |
| dev_suite | max resident set size | 240 MB | 314 MB | 1.299 [1.293, 1.309] | 1.294 [1.280, 1.301] | 7/7 | MLX faster | final-1a |
| dev_suite | process wall (load + run) | 72.27 s | 30.31 s | 0.419 [0.419, 0.427] | 0.499 [0.498, 0.507] | 7/7 | candle faster | final-1a |
| dev_suite | per-sentence latency p50 | 48.7 ms | 19.7 ms | 0.405 [0.390, 0.419] | 0.486 [0.459, 0.509] | 7/7 | candle faster | final-2a |
| dev_suite | per-sentence latency p95 | 189.0 ms | 72.4 ms | 0.377 [0.374, 0.396] | 0.447 [0.442, 0.478] | 7/7 | candle faster | final-2a |
| dev_suite | per-sentence latency p99 | 325.1 ms | 110.1 ms | 0.336 [0.318, 0.349] | 0.423 [0.393, 0.442] | 7/7 | candle faster | final-2a |
| dev_suite | throughput | 16.2 sentences/s | 41.1 sentences/s | 0.394 [0.383, 0.411] | 0.469 [0.458, 0.503] | 7/7 | candle faster | final-2a |
| dev_suite | peak memory footprint | 647 MB | 572 MB | 0.881 [0.876, 0.885] | 0.904 [0.900, 0.906] | 7/7 | candle faster | final-2a |
| dev_suite | max resident set size | 242 MB | 314 MB | 1.297 [1.278, 1.304] | 1.302 [1.298, 1.312] | 7/7 | MLX faster | final-2a |
| dev_suite | process wall (load + run) | 77.95 s | 30.77 s | 0.393 [0.383, 0.411] | 0.469 [0.458, 0.502] | 7/7 | candle faster | final-2a |
| test_holdout | per-sentence latency p50 | 81.0 ms | 32.7 ms | 0.405 [0.403, 0.405] | 0.481 [0.478, 0.488] | 7/7 | candle faster | final-1a |
| test_holdout | per-sentence latency p95 | 287.5 ms | 110.5 ms | 0.383 [0.381, 0.386] | 0.444 [0.442, 0.448] | 7/7 | candle faster | final-1a |
| test_holdout | per-sentence latency p99 | 353.4 ms | 143.4 ms | 0.404 [0.403, 0.412] | 0.463 [0.459, 0.469] | 7/7 | candle faster | final-1a |
| test_holdout | throughput | 9.4 sentences/s | 23.1 sentences/s | 0.407 [0.406, 0.408] | 0.478 [0.476, 0.481] | 7/7 | candle faster | final-1a |
| test_holdout | peak memory footprint | 661 MB | 593 MB | 0.897 [0.893, 0.900] | 0.902 [0.894, 0.906] | 7/7 | candle faster | final-1a |
| test_holdout | max resident set size | 245 MB | 314 MB | 1.283 [1.266, 1.286] | 1.283 [1.267, 1.289] | 7/7 | MLX faster | final-1a |
| test_holdout | process wall (load + run) | 107.78 s | 43.85 s | 0.407 [0.407, 0.410] | 0.478 [0.475, 0.481] | 7/7 | candle faster | final-1a |
| test_holdout | per-sentence latency p50 | 82.0 ms | 34.3 ms | 0.419 [0.406, 0.431] | 0.523 [0.503, 0.546] | 6/7 | candle faster | final-3b |
| test_holdout | per-sentence latency p95 | 294.7 ms | 116.6 ms | 0.405 [0.391, 0.410] | 0.485 [0.464, 0.509] | 6/7 | candle faster | final-3b |
| test_holdout | per-sentence latency p99 | 367.9 ms | 151.2 ms | 0.414 [0.396, 0.431] | 0.502 [0.453, 0.537] | 6/7 | candle faster | final-3b |
| test_holdout | throughput | 9.2 sentences/s | 22.2 sentences/s | 0.420 [0.410, 0.434] | 0.519 [0.491, 0.538] | 6/7 | candle faster | final-3b |
| test_holdout | peak memory footprint | 666 MB | 592 MB | 0.881 [0.874, 0.891] | 0.892 [0.880, 0.931] | 6/7 | candle faster | final-3b |
| test_holdout | max resident set size | 245 MB | 315 MB | 1.290 [1.261, 1.297] | 1.284 [1.278, 1.288] | 6/7 | MLX faster | final-3b |
| test_holdout | process wall (load + run) | 109.56 s | 45.55 s | 0.420 [0.410, 0.434] | 0.520 [0.491, 0.539] | 6/7 | candle faster | final-3b |
| v27_stress_1000 | per-sentence latency p50 | 95.8 ms | 44.4 ms | 0.462 [0.457, 0.464] | 0.548 [0.538, 0.580] | 7/7 | candle faster | final-4c |
| v27_stress_1000 | per-sentence latency p95 | 279.8 ms | 117.4 ms | 0.418 [0.416, 0.420] | 0.472 [0.467, 0.529] | 7/7 | candle faster | final-4c |
| v27_stress_1000 | per-sentence latency p99 | 343.8 ms | 155.6 ms | 0.446 [0.434, 0.475] | 0.515 [0.494, 0.557] | 7/7 | candle faster | final-4c |
| v27_stress_1000 | throughput | 8.5 sentences/s | 19.2 sentences/s | 0.444 [0.439, 0.450] | 0.508 [0.506, 0.550] | 7/7 | candle faster | final-4c |
| v27_stress_1000 | peak memory footprint | 707 MB | 612 MB | 0.866 [0.865, 0.875] | 0.870 [0.859, 0.872] | 7/7 | candle faster | final-4c |
| v27_stress_1000 | max resident set size | 250 MB | 327 MB | 1.311 [1.302, 1.320] | 1.303 [1.300, 1.311] | 7/7 | MLX faster | final-4c |
| v27_stress_1000 | process wall (load + run) | 101.62 s | 45.22 s | 0.444 [0.440, 0.450] | 0.509 [0.506, 0.550] | 7/7 | candle faster | final-4c |

##### Pinyin engine, per keystroke (`chime bench --incremental`, first 100 lines of dev_suite)

Judged against the pristine MLX run of round 0 of the same session (21 of 21 runs pass).

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|
| dev_suite_incremental | per-keystroke latency p50 | 9.8 ms | 4.1 ms | 0.415 [0.406, 0.422] | 0.518 [0.508, 0.527] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | per-keystroke latency p95 | 112.7 ms | 44.7 ms | 0.395 [0.391, 0.402] | 0.491 [0.477, 0.497] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | per-keystroke latency p99 | 160.3 ms | 63.9 ms | 0.402 [0.388, 0.405] | 0.481 [0.464, 0.492] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | per-sentence latency p50 | 552.6 ms | 232.7 ms | 0.416 [0.399, 0.424] | 0.491 [0.485, 0.513] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | throughput | 1.5 sentences/s | 3.6 sentences/s | 0.405 [0.404, 0.418] | 0.499 [0.490, 0.516] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | peak memory footprint | 566 MB | 525 MB | 0.924 [0.923, 0.927] | 0.926 [0.925, 0.929] | 7/7 | candle faster | final-4a |
| dev_suite_incremental | max resident set size | 244 MB | 307 MB | 1.259 [1.253, 1.265] | 1.254 [1.250, 1.263] | 7/7 | MLX faster | final-4a |

##### Pinyin engine, model-API call grid (decode step per beam width x KV length: 96 cells)

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|
| step-grid | geometric mean of the call p50 over the grid | 1.9 ms | 894 us | 0.460 [0.456, 0.464] | 0.582 [0.574, 0.588] | 7/7 | candle faster | final-4b |

##### Rewrite engine (Qwen3-1.7B, f32 activations; `candle-tf32` = `CANDLE_METAL_ALLOW_TF32=1`, opt-in, off by default)

R.1/R.2 gates pass for every variant; the greedy tokens equal MLX's in 29 requests x 7 rounds.

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | candle TF32 / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|---|
| lora | time to first token p50 | 35.9 ms | 46.8 ms | 1.304 [1.296, 1.432] | 1.304 [1.294, 1.549] | 0.749 [0.747, 1.061] | 7/7 | MLX faster | final-3a |
| lora | decode speed (tokens/s, p50 of requests) | 209 tok/s | 319 tok/s | 0.654 [0.645, 0.680] | 0.654 [0.640, 0.729] | 0.656 [0.653, 0.752] | 7/7 | candle faster | final-3a |
| lora | per-token interval p50 | 4.7 ms | 3.1 ms | 0.656 [0.647, 0.699] | 0.655 [0.643, 0.735] | 0.658 [0.657, 0.794] | 7/7 | candle faster | final-3a |
| lora | first request of the process (TTFT) | 61.0 ms | 55.0 ms | 0.903 [0.902, 0.918] | 0.918 [0.902, 0.932] | 0.590 [0.590, 0.600] | 7/7 | candle faster | final-3a |
| lora | model load | 202 ms | 156 ms | 0.784 [0.761, 0.802] | 0.800 [0.772, 0.803] | 0.772 [0.761, 0.793] | 7/7 | candle faster | final-3a |
| lora | peak memory footprint | 1676 MB | 1555 MB | 0.928 [0.927, 0.936] | 0.930 [0.926, 0.932] | 0.926 [0.925, 0.927] | 7/7 | candle faster | final-3a |
| lora | max resident set size | 615 MB | 1209 MB | 1.967 [1.965, 1.969] | 1.969 [1.961, 1.973] | 1.967 [1.963, 1.967] | 7/7 | MLX faster | final-3a |
| nolora | time to first token p50 | 31.8 ms | 44.9 ms | 1.413 [1.319, 1.459] | 1.416 [1.374, 1.459] | 0.728 [0.707, 0.788] | 7/7 | MLX faster | final-3a |
| nolora | decode speed (tokens/s, p50 of requests) | 295 tok/s | 347 tok/s | 0.828 [0.806, 0.858] | 0.850 [0.816, 0.869] | 0.792 [0.779, 0.835] | 7/7 | candle faster | final-3a |
| nolora | per-token interval p50 | 3.4 ms | 2.9 ms | 0.841 [0.809, 0.850] | 0.844 [0.818, 0.854] | 0.794 [0.772, 0.830] | 7/7 | candle faster | final-3a |
| nolora | first request of the process (TTFT) | 51.0 ms | 50.0 ms | 0.961 [0.961, 0.962] | 0.962 [0.961, 0.980] | 0.608 [0.596, 0.608] | 7/7 | candle faster | final-3a |
| nolora | model load | 198 ms | 149 ms | 0.753 [0.665, 0.767] | 0.767 [0.730, 0.780] | 0.744 [0.648, 0.755] | 7/7 | candle faster | final-3a |
| nolora | peak memory footprint | 1644 MB | 1454 MB | 0.884 [0.883, 0.885] | 0.884 [0.883, 0.885] | 0.882 [0.881, 0.883] | 7/7 | candle faster | final-3a |
| nolora | max resident set size | 591 MB | 1111 MB | 1.881 [1.875, 1.883] | 1.880 [1.875, 1.883] | 1.881 [1.874, 1.881] | 7/7 | MLX faster | final-3a |

##### Edit tagger (bidirectional Qwen3, 6 layers, f32 activations)

Per tag call, median over the inputs of the p50; the other rows are single inputs.

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | candle TF32 / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|---|
| tag-call | median over the inputs of the p50 per tag call | 1.3 ms | 1.8 ms | 1.340 [1.320, 1.373] | 1.245 [1.232, 1.271] | 1.021 [1.012, 1.024] | 7/7 | MLX faster | final-3a |
| tag-call | p50 of input fr_abort | 1.2 ms | 1.1 ms | 0.913 [0.904, 0.927] | 0.928 [0.899, 0.950] | 0.839 [0.831, 0.840] | 7/7 | candle faster | final-3a |
| tag-call | p50 of input fr411_a100 | 1.4 ms | 1.8 ms | 1.342 [1.337, 1.400] | 1.304 [1.278, 1.309] | 1.069 [1.060, 1.080] | 7/7 | MLX faster | final-3a |
| tag-call | p50 of input fr444_pm | 2.4 ms | 3.0 ms | 1.295 [1.272, 1.305] | 1.279 [1.265, 1.308] | 0.931 [0.905, 0.935] | 7/7 | MLX faster | final-3a |
| tag-call | p50 of input synthetic256 | 5.7 ms | 8.9 ms | 1.486 [1.483, 1.511] | 1.487 [1.482, 1.502] | 0.986 [0.966, 0.999] | 7/7 | MLX faster | final-3a |

##### Voice dictation (Qwen3-ASR 0.6B, `transcribe` over the audio set)

The Pro model is not part of the harness cell.

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|
| 0.6b | sum of the per-clip transcribe p50 | 722 ms | 479 ms | 0.660 [0.637, 0.665] | 0.894 [0.861, 0.895] | 7/7 | candle faster | final-1a |
| 0.6b | live preview tick p50 (15 s clip) | 35.1 ms | 21.1 ms | 0.611 [0.598, 0.641] | 1.016 [0.919, 1.110] | 7/7 | candle faster | final-1a |
| 0.6b | peak memory footprint | 6031 MB | 1977 MB | 0.328 [0.327, 0.328] | 0.330 [0.329, 0.330] | 7/7 | candle faster | final-1a |
| 0.6b | max resident set size | 760 MB | 600 MB | 0.790 [0.778, 0.794] | 0.785 [0.780, 0.792] | 7/7 | candle faster | final-1a |

##### ASR audio tower (encoder only, 15 s of audio)

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|
| 0.6b | encode + sync p50 | 14.5 ms | 8.9 ms | 0.610 [0.608, 0.618] | 1.309 [1.308, 1.317] | 7/7 | candle faster | final-1b |
| pro | encode + sync p50 | 19.5 ms | 11.9 ms | 0.608 [0.597, 0.609] | 1.302 [1.300, 1.306] | 7/7 | candle faster | final-1b |

##### Cold start (W = system shader cache warm, C = cold; `candle+pc-off` = candle without its on-disk GPU-code file)

Every run is a fresh copy of the binary, exec'd once before the measured start. The plain `candle` columns are the SECOND launch of a build (the GPU-code file of the earlier runs exists); the first launch after an OS update is the `without GPU-code file` column.

| sub-cell | statistic | MLX | candle | candle / MLX [95% CI] | candle NAX off / MLX | candle without GPU-code file / MLX | valid / total rounds | verdict (candle column) | session |
|---|---|---|---|---|---|---|---|---|---|
| neural/W | process wall (start to first result) | 0.16 s | 0.12 s | 0.770 [0.734, 0.773] | 0.816 [0.745, 0.870] | 0.801 [0.789, 0.839] | 5/5 | candle faster | final-4g |
| rewrite/W | model load + first request TTFT | 240 ms | 198 ms | 0.818 [0.812, 0.887] | 0.821 [0.781, 0.854] | 0.833 [0.797, 0.858] | 5/5 | candle faster | final-4g |
| tagger/W | process wall (load + first calls) | 0.36 s | 0.42 s | 1.151 [1.144, 1.192] | 1.136 [1.109, 1.151] | 1.139 [1.127, 1.172] | 5/5 | MLX faster | final-4g |
| voice/W | load + warm-up + first clip | 219 ms | 127 ms | 0.583 [0.535, 0.602] | 0.643 [0.602, 0.654] | 0.608 [0.590, 0.610] | 5/5 | candle faster | final-4g |
| neural/C | process wall (start to first result) | 1.33 s | 0.15 s | 0.115 [0.113, 0.123] | 0.103 [0.102, 0.107] | 0.313 [0.300, 0.326] | 5/5 | candle faster | final-4g |
| rewrite/C | model load + first request TTFT | 943 ms | 201 ms | 0.213 [0.205, 0.217] | 0.216 [0.206, 0.220] | 0.288 [0.277, 0.294] | 5/5 | candle faster | final-4g |
| tagger/C | process wall (load + first calls) | 2.07 s | 0.64 s | 0.311 [0.299, 0.315] | 0.301 [0.293, 0.304] | 0.311 [0.304, 0.316] | 5/5 | candle faster | final-4g |
| voice/C | load + warm-up + first clip | 3043 ms | 177 ms | 0.059 [0.058, 0.059] | 0.058 [0.055, 0.059] | 0.189 [0.187, 0.204] | 5/5 | candle faster | final-4g |

**Sizes** (`final-4b`, static facts): the candle-only CLI is 27.27 MB against 21.89 MB for the MLX CLI (which also needs the separate 1.46 MB `mlx.metallib` and libc++); `libchime_ffi.a` 90.76 MB against 74.30 MB; both export the same 55 `chime_` C symbols; the candle binary embeds 34 precompiled Metal libraries and links no MLX core and no libc++.

**What is NOT claimed**, whatever the tables say: anything on M1 to M4 (`candle-nonax` simulates the kernel choice of such a GPU on an M5, not the hardware), other macOS versions, x86_64 or CUDA; the Pro voice model in the harness (only the 0.6B decoder is a harness cell; the tower is measured for both packs; the Pro decoder numbers of 6.8 are of earlier phases and indicative); the audio tower's MLX arm as a Rust binary (it is the oracle's Python port); a rewrite engine that was ever shipped (none was); app-level latency (Swift, the input-method host, the C ABI) and the iOS app, which were not measured; anything on battery, in Low Power Mode or on a loaded machine; a comparison with an MLX newer than the shipped one (0.32.2, JIT metallib, macOS 14 deployment target, no NAX; the 0.32.5 wheel on an M5 uses NAX kernels at some shapes and would be faster than the product); energy and thermal behaviour; accuracy beyond the parity gates of 5.3. All numbers are of one Mac (M5 Max, 18 cores, 64 GB, macOS 26.7.1) and one commit pair (`be47a42`, fork `2f96ba47`); the sessions are calibration sessions (above).

### 6.6 Where candle is still slower than the shipped MLX engine

Measured in the sessions of 6.5 (rows there); stated without softening:

* **Rewrite time to first token with the default settings** (f32 activations, TF32 off): 1.3 to 1.4 times MLX's (1.41 without LoRA at the p50, 44.9 against 31.8 ms, and 1.30 at the p10; 1.30 with LoRA, 46.8 against 35.9 ms; `final-1a` measured 1.29 without LoRA); the accelerators do not help (an f32 matmul does not use them without TF32). The decode of the engine is faster than MLX's (0.83 and 0.65 of the time per token). With `CANDLE_METAL_ALLOW_TF32=1` on this M5 the first token is 0.73 of MLX's without LoRA (23.3 ms) and 0.75 with LoRA (five of seven rounds at 0.74 to 0.75; the interval [0.75, 1.06] contains 1 because of two noisy rounds, hence the word `parity`); the rewrite gates R.1/R.2 pass and the greedy tokens equal MLX's; TF32 stays off by default until the maintainer decides (decision c in 9.4).
* **Edit tagger per call**: 1.34 times MLX's (1791 against 1345 us; 1.25 with the accelerators disabled), growing with the input length (1.49 for the 256-token input, 0.91 for the shortest dump). With TF32 it is 1.02 (1340 against 1314 us, each variant has its own in-process MLX arm; the 256-token input 0.99), which the harness still words `MLX faster` because the interval stays above 1. The warm cold start of the tagger process is 1.15 times MLX's (0.4 s on both sides; the first tag call itself is faster, 5.4 against 13.3 ms): the cause was not investigated.
* **ASR audio tower on a GPU without the neural accelerators** (`CANDLE_METAL_DISABLE_NAX=1`): 1.31 (0.6B) and 1.30 (Pro) times the MLX tower's (Python port, 6.5); with the accelerators 0.61 and 0.61.
* **Resident set size and binary size**: max RSS 1.26 to 1.48 times (Pinyin) and 1.9 to 2.0 times (rewrite) MLX's, although the peak footprint is lower (for the rewrite engine consistent with an accounting difference, not more physical memory: 6.5); the CLI is 5.4 MB larger (27.27 against 21.89 MB), the static library 16.5 MB larger.
* **Not measured**: the Pro decoder in the harness, M1 to M4, other macOS versions, x86_64 and CUDA, app-level latency and iOS; the Pinyin reranker's load is dominated by shared CPU work (the trie) that is MLX-visible; the attention of long decodes has no split-KV (about 12 % at 1000 keys, not done).

### 6.7 Memory and cold start (earlier phases, indicative; the tables of 6.5 supersede them)

Peak footprint (`/usr/bin/time -l`): Pinyin beam search 523 to 542 MB against MLX 0.55 GB (O4 round; with an unbounded arena 5.86 GB, which is why arena reclamation exists); voice 0.6B / Pro 2.4 / 2.9 GB against MLX 6.3 / 12.2 GB (the first quiet voice session, M5 Max, indicative; the cache cap of 3.7 came later and bounds what a long dictation leaves behind); the load work gave 0.62 to 0.91 times the peak footprint and 0.88 to 0.96 times the RSS
of the loader before it. Cold start and load times: 4.3. The candle-only CLI is 27.3 MB, the shipped MLX CLI 21.9 MB plus its separate 1.46 MB `mlx.metallib` (`INPUTS.txt` of the final inputs; the AOT Metal libraries are embedded in the candle binary, the price of seconds of compile at first run), and the candle-only app has no `mlx.metallib` and no libc++ (1.6).

### 6.8 What was optimized and what limits the rest (O1 to O8)

The workstreams were numbered O1, O2, O4 to O8 (there was no O3). Numbers are indicative (loaded or contended machine, locked sessions; the quiet-window ones are marked); the fork commits and reports are named so that each claim can be checked (`design/tasks/wso*-report.json`, `design/recovery/wso*-review.json`).

* **Foundation (before O1).** The first measurements (PLAN 5, 5b) said: at production shapes (12 layers, 4-bit, 12-beam step) stock candle ran 7.6 ms (KV 64) against MLX's 1.87; the causes were the small-M quantized matmul (one mat-vec per row, or a K-serial kernel), the allocator (the pool freed on every sync, a residency-set commit per buffer), model code (concat KV, f32 activations) and a mask bug in `sdpa` for one query. The fork got MLX-affine quantized tensors (`candle_nn::affine`, CPU NEON/AVX2 and Metal), a recycling allocator, the mask fix and `rope_rows` / `kv_append_rows`; a **decode-step spike** with composed ops only (no fused kernels), taken in the one quiet window (12-04 19:46 to 20:03, lock load 4 to 22, ratios good to about 15 %), gave, at the model-API level, 0.58 times the time of MLX's whole call compute-only (median over 44 cells) and 0.71 times with the child-KV reshuffle included (60 cells); the biggest free win was to never sync inside a step (-20 to -24 %).
* **O1, the encoder (`chime/o1-encoder`).** The host cost of encoding was lock-free flat hazard tracking instead of six SipHash sets behind a mutex, allocation-free pipeline lookup, one fence chained through all encoders. Tracker bookkeeping fell from 11.8 % to 2.0 % of the main thread, encoder CPU per 243-dispatch step by 26 to 31 %, step wall by 4 to 7 % at B = 1 to 8 (nothing at B = 18, which is GPU-bound). The barrier count equals the dependency depth, so only fusion reduces it. It changed a public API of `candle-metal-kernels` (the encoder is no longer `Clone`): friction for upstreaming (UPSTREAM.md).
* **O2, quantized products (`chime/o2-qmm`, `chime/naxv`).** Fused epilogues (RMS-norm prologue, bias, GELU / SiLU / gated SiLU, residual) in the simdgroup-matrix matrix-vector kernel for every GPU, and the Metal-4 NAX kernels (matvec 4 to 256 rows, tile kernel from 32 to 1500 rows, dense GEMM) with a measured crossover planner. In the kernel microbenchmark of that round (p10, accelerators off to on, dependent chains of 24, locked at load 2.9, the session's own quiet gate passed with a probe ratio of 1.12) a 4096x1024 4-bit product went from 14.6 to 6.7 us at 12 rows and from 312 to 81 us at 512 rows (3.9 times, 53 TFLOPs). In another microbenchmark session of the round (`cmp1`: in-process interleaved, locked at load 9.5 falling to 3.5, its quiet gate "noisy" for 390 of 400 records) the NAX tile kernel took 0.19 to 0.36 times as long as MLX 0.32.2's non-NAX `qmm_t` (2.8 to 5.3 times faster) at 32 rows and more, and 0.53 to 1.03 times as long as MLX 0.32.5's own NAX tiles: a result about those kernels in that session, not a property of today's engines (the shipped MLX, 0.32.2, has no NAX kernels). The audio tower's encode fell from 20.7 to 9.8 ms (0.6B) and from 36.2 to 16.5 ms (Pro) when the accelerators went from off to on (p10 in `wso2-report.json`; locked, lock acquired at load 30 and the machine quiet after 40 s; fused epilogues on in that binary). Per-sentence Pinyin p50 (299 dev queries, 5 rotated repetitions, locked at load 4.7 to 8.3, the session's own gate passed): MLX 56.0 ms, candle with both fusion and NAX 33.6 ms (0.60). Its review found a numerical overflow in the fused-norm NAX kernel (fixed, `edaa831b`), and a follow-up (`chime/naxv`) the layer-validation instability and a dead-code guard (7.1).
* **O4, attention and KV (`chime/o4-attn`, kit `candle/o4`).** A ragged decode attention kernel (no padding copies for beams of different lengths), the fused q/k norm + RoPE + KV append, and both in one dispatch; the arena of the kit reclaims positions that no beam holds. Per-sentence p50 on 300 dev queries went from MLX's 57.1 ms to 30.0 ms (0.53, median of 6 runs in two sessions, lock loads 9.4 falling to 3.9 and 10.7 falling to 5.7, no GPU gate in that script), keystroke p50 from 11.3 to 6.4 ms, peak footprint stayed at 0.52 to 0.54 GB; a replay of 7,351 recorded real beam steps went from 1.561 to 1.180 ms per step.
* **O5, cold start (`chime/o5-aot`).** Section 4 is its result: 94 % of the cold start was the Metal compiler front end; AOT libraries, manifest prewarm and the GPU-code file took the Pinyin model's first forward passes from 6.6 s to 0.023 s (indicative). Its review found that `MTLBinaryArchive` cannot be serialized twice at once in a process (SIGSEGV from 4 writers): one process-wide gate and one writer thread, plus the AOT coverage test against the real packs (the Pro pack's 3 and 6 bit formats had been missing).
* **O6, the CPU path (`chime/o6-cpu`, `chime/fix7`).** A barrier pool instead of rayon for the quantized products, row kernels for norm, silu-mul and RoPE, a CPU attention kernel (there was none), a half-precision NEON (FMLAL) kernel, and from the fix round a register-tiled attention from 64 queries. The CPU Pinyin beam step (B = 8, KV 16) went from 17.4 to 9.0 ms, a sentence on the Mac CPU from 1050 to 427 ms, and the tagger at 128 to 512 tokens went from 2.4 to 3.9 times slower than Accelerate-composed attention to 1.3 to 1.9 times faster. Targets not met: 4 times per sentence at equal threads and under 200 ms per sentence on aarch64 server cores (VM: 364 to 466 ms); x86_64 was never timed; it also found that candle's NEON `bf16` add and mul truncate instead of rounding (an upstream bug, the kit works around it).
* **O7A, O7B, O7C: the single-sequence decode step.** The fork got an asynchronous readback (`to_vec1_async`, `PendingVec`), a device `argmax`, the few-row matrix-vector kernel with its fused epilogues and a per-query-head fused attention; the kit got one-row fusion policies, the pipelined decode loops (3.8) and the per-model table (3.5). Decode wall per token in the locked A/B (lock load 2.7 to 2.9 for the fork's `decode_step`, 215 cached keys): 0.6B 1,678 / 1,694 us (p10 / p50) composed to 1,238 / 1,240 us with the fused products and the asynchronous readback (-26 %), Pro 2,538 to 2,127 us at p10 (-16 %); in the engine's own loop (A/B in one process, load 10 to 91) the 0.6B went from 2.6 - 2.8 to 1.6 ms. A whole 15 s clip gains only 4 to 9 % because the tower and the prefill dominate. The first review of the few-row kernel found run-to-run wrong values under the Metal validation layers; the fix changed the loop shape (and the bits) and the determinism test was split in two (7.1).
* **O8, the load path (`chime/o8-load`, `candle/o8`).** The in-place parallel loader, fused rows read into their destination, norm bounds from the bytes, the pipeline archive read in the background: load times of 262 / 591 / 560 / 136 / 161 ms (0.6B, Pro, rewrite, tagger, Pinyin) went to 66 / 79 / 166 / 64 / 74 ms (7 interleaved fresh processes, lock acquired at load 12.95, AC; that session's own GPU probe read a round trip of 92 us and passed, which is not the harness's gate of 6.1). What is left is the first GPU submission of the process (device creation 12 to 13 ms, first blit and wait 35 to 55 ms), the rewrite tokenizer (143 to 155 ms) and the Pinyin reranker's trie. The tokenizer-thread part was reverted in the final tree (1.6).

What limits the rest, in the port's own words: the decode step is a chain of about 150 to 250 dependent small dispatches and one dependent dispatch costs 1.1 to 1.9 us of GPU time plus 1 to 3 us of host encode, so after fusion (341 dispatches per step composed, 12 per layer; with the one-row table (3.5) 145 for the 0.6B decoder, 5 per layer, and 257 for the Pro decoder) the step sits at 220 to 350 GB/s on its matrix-vector products against 430 to 540 GB/s for a pure streaming kernel and a DRAM floor of about 0.71 ms (0.6B) / 1.63 ms (Pro) per token; the attention is latency- and ALU-bound; f32 engines pay the lack of TF32; the first dictation after an OS update pays the shader compile (4.0).

## 7. Debugging and validation

### 7.1 The Metal validation layers, and what they cannot tell you

`MTL_DEBUG_LAYER=1` and `MTL_SHADER_VALIDATION=1` (and `METAL_DEVICE_WRAPPER_TYPE`) are useful on the kit and everything that does not run the neural-accelerator kernels. Findings of the port, with their evidence in `candle-metal-kernels/README.md` ("The Metal validation layers and the neural-accelerator kernels") and `candle-metal-kernels/NAX_BOUNDS.md`:

* **The NAX kernels cannot be run under the shader validation**: with it on, their results differ from run to run and the layer reports invalid loads and stores at wrong addresses (bits 16 to 31 of the 48-bit address wrong). That is **not evidence that the kernels are wrong**: a test harness that checks every device and threadgroup access of the kernels as they run (32 sites, 27,324 products of every format, shape, fusion and buffer offset) found no access
  outside a buffer, and the shipped kernels change no byte outside their result in a 96 MB arena (what this cannot show: that the GPU code the system compiles from the source has no load the source does not have; a hoisted load would read zero or a neighbour, since this GPU does not fault on an access outside every buffer). The cause of the layer's behaviour is not established. A Feedback report for Apple is prepared in
  `NAX_BOUNDS.md` ("Text for a Feedback report to Apple") and `$CHIME_PORT/scratch/naxv/feedback/`; **it was not sent** (decision k, 9.4).
* **Run the layers with `CANDLE_METAL_DISABLE_NAX=1`** and take the products it names as noise. Even then the simdgroup-matrix kernels for **33 to 48 rows** (`affine_qmv_mma_wk*_tm5` / `tm6`, which spill registers) are misreported: in a scan of 580 products with the accelerators off, 11 to 22 differ run to run (the base's 4-bit `tm6` too: 19 to 20 of 20 runs), so the layer is not a trustworthy arbiter for products of 33 or more rows; treat them as noise
  in a validation CI. The few-row decode kernel `affine_qmv_few` had run-to-run wrong values under the layer in its first form (fixed by the loop shape, bits changed); the contract is now two tests: `few_kernels_give_the_same_bits_run_after_run` (the host's 324 products must never differ: 1,198,800 runs without a difference) and `..._by_name_...` (the 324 products only a caller that names the kernel can ask for: one known product, 3 rows with a norm and the gated activation, f32, 3 bits,
  differs in about 1 run of 1,900 beside heavy GPU load, and only under the shader validation; no product of a model runs it). A validation CI asks the first test for the same bits, never 100 runs of all 648 products.
* **Both layers together abort** on a pipeline with more than 16 KB of static threadgroup memory (the shader validation doubles what a pipeline reports and the debug layer checks the 32 KB limit): `steel_attention_float32_bq32...: threadgroupMemoryLength(35840) must be <= 32768`, and `degenerate_inputs` on a zero-size dispatch assertion. On the final tree the kit lib aborts exactly there in both layers mode, **identically on the reference tree** (`candle/int3` on the same fork): inherited from the base, not new. Shader validation alone is green for the kit and the board. The
  simdgroup-matrix affine kernels were brought under 16 KB (`the_matrix_vector_kernels_of_the_simdgroup_matrices_stay_under_16_kb_of_threadgroup_memory`; cost 5 to 10 % on the plain 41 to 48 row product of matrices of 12 million values or more, indicative).
* The pipeline-cache file is **not used under the layers** (the debug device crashes loading a file written without them), and the tests that expect a cache hit skip there. `cargo test -p chime-candle` with `MTL_SHADER_VALIDATION=1 MTL_DEBUG_LAYER=1 CANDLE_METAL_DISABLE_NAX=1` is the recipe the integration used; the board is green in both layer modes.

### 7.2 Poison, command-buffer size, compile log

* `CANDLE_METAL_POISON=nan` (read when the device is created; also a byte value such as `0x7b`, or `0`): every block handed out with unspecified contents is first filled with the pattern, so a read of unwritten memory is loud and reproducible. The kit tests, the board and the incremental dumps run under it (one md5 with and without). It costs about 150 us per fresh allocation.
* `CANDLE_METAL_COMPUTE_PER_BUFFER` (default 50 dispatches per command buffer; read when the device is created) and `CANDLE_METAL_COMPUTE_FIRST_BUFFER` (default 4: the first command buffer after an idle GPU is committed after 4 dispatches). Results do not depend on them (dumps equal for 1, 3, 7, 50); one command buffer per step is *slower* (the GPU only starts after the last dispatch is encoded), 50 is about the optimum.
* `CANDLE_METAL_LOG_COMPILE=1` prints every library and pipeline a process compiles (and why there is no pipeline-cache file); `CANDLE_METAL_RECORD_PIPELINES=<file>` records them (4.2); `MTL_SHADER_CACHE_SIZE=0` empties the system shader cache for a cold start (6.3); `CANDLE_METAL_ENABLE_AOT=0` ignores the precompiled libraries, `CANDLE_METAL_ENABLE_FAST_MATH=0` compiles without fast math.
* `CHIME_CANDLE_LOAD_PROFILE=1` prints, when an engine loads, a table of its load phases per phase and per thread (`src/profile.rs`: `gpu_start`, `first_encode`, `first_sync`, `read` on the `chime-candle-load-*` threads, `bounds`, `fuse`, `layers`, `synchronize`); the wiring tests parse it (`profile::parse_tables`). `ops::fused_calls()` and `ops::norm_readbacks()` are the counters the tests use to see that a fusion or the loader's bounds really were used.
* Kernel misuse that the composed code would hide: every fused op falls back to the composed code, so a test that only checks results cannot see that a hook stopped reaching its kernel; assert on `fused_calls()`.

### 7.3 GPU traces

`$CHIME_PORT/bin/gpu-trace [-t SECONDS] [-n NAME] -- <command>` records a **Metal System Trace** with `xcrun xctrace record --template 'Metal System Trace' --output X.trace --time-limit 20s --no-prompt --launch -- cmd` (Xcode selected per command with `DEVELOPER_DIR`; Developer Mode is not needed for a process xctrace launches) and prints a per-process summary
(`oracle/tools/trace_summary.py`); tables are read with `xcrun xctrace export --input X.trace --xpath '/trace-toc/run[@number="1"]/data/table[@schema="<S>"]'` (`metal-application-encoders-list`, `metal-gpu-intervals`, `metal-gpu-counter-intervals` + `gpu-counter-info`, `graphics-compiler-activity-intervals` for JIT compiles, `graphics-compiler-spill-events` for register spills, `metal-driver-intervals`; the XML uses `id` / `ref`
back-references). **A traced run is not a timing run**; use traces for structure (GPU busy against idle, encode cost, compile events), and per-op GPU numbers from a trace with one command buffer per dispatch overstate in-step cost by about 20 %. **Disk hazard**: `xctrace` leaves 5 to 8 GB `instruments*.ktrace` temporary bundles in `$TMPDIR` (213 GB had piled up on the port machine) and each `.trace` is 0.5 to 1.6 GB: summarize, then delete both
(`gpu-trace` removes the temporary bundles older than 20 minutes after every trace).

### 7.4 Hazards of long runs on a laptop

All were met during the port and each cost hours; every timing taken during one is invalid.

* **Heat and sleep**: with the lid closed and a sustained load the Mac went to *Clamshell Sleep* and then *Thermal Emergency Sleep* (days of load average above 100 with the lid closed), 27 minutes without compute. Keep the lid open, the charger in and the vents free for unattended runs.
* **Power**: a run on battery or in Low Power Mode is not comparable with AC runs (the Mac went from AC to battery once during a run); `with-bench-lock` prints `POWER: AC|BATTERY` and the harness treats anything but AC as invalid.
* **Memory**: the 64 GB machine **panicked** (kernel watchdog, compressor at its limit with 76 swapfiles) when about eight agents ran builds plus MLX (6 to 12 GB) and candle model tests in parallel. Run **one heavy lane at a time**. Rough peaks: MLX voice Pro 12 to 14 GB, MLX voice 0.6B 7, MLX neural / rewrite / tagger tests 4 to 6, candle voice 3 to 4, candle neural 1 to 2, a rustc build 3, a `cargo test` 6.
* **Disk**: every cargo target directory is 3 to 28 GB (444 of them filled the disk to 98 % on 2026-12-06); use one target dir per tree and purpose, never share one between two worktrees (a stale binary is reused), and delete scratch builds.
* **Two worktrees must not share a `CARGO_TARGET_DIR`**, and a `cargo clean -p candle-metal-kernels -p chime-candle` is needed after an Xcode or Metal-toolchain change (2.3).

## 8. Environment variable reference

Every `CHIME_*`, `CANDLE_*` and `MTL_*` variable that the kit, the engines, the fork or the Makefile reads, from the sources of `be47a42` and the fork at `2f96ba47` (grep, not memory). **Kind**: **P** product behaviour (an installed app may see it), **D** developer or A/B switch, **B** read at build time (by a build script or the Makefile), **T** test, fixture or benchmark only (never set in a product). "Read once" means the first call fixes the value for the process. Boolean-ish values: the fork's reader takes `1`, `true`, `t`, `yes`, `y`; the kit's own switches take the values listed. Paths in the last column are relative to the crate (the kit is `crates/candle/`, the engines `crates/{neural,voice,rewrite}/src/candle/`, the fork's crates are `candle-core`, `candle-nn`, `candle-metal-kernels`).

| variable | kind | default | effect | read in |
|---|---|---|---|---|
| `CHIME_CANDLE_FORK` | B | from `Cargo.lock` | `on` / `off`: force `cfg(chime_fork)` (the kit is empty when off) | `crates/candle/build.rs` |
| `CHIME_CANDLE_AOT` | B | release builds check | `require`: check for the Metal compiler in any profile; `off`: skip the check (a release build used only for measuring) | `crates/candle/build.rs` |
| `CHIME_BACKEND` | B | `mlx` | exported by the Makefile from `BACKEND`; `macos/Package.swift` drops libc++ for `candle` | `Makefile`, `macos/Package.swift`, `tools/e2e_upgrade_sandbox.py` |
| `CANDLE_AOT` | B | `require` (macOS) | a Make variable, not read by cargo (a command-line argument or an environment variable of `make`): `require` runs the `BACKEND=candle` recipes with `CANDLE_METAL_AOT=require` and, for `test`, `CHIME_REQUIRE_AOT=1`; `off` is the opt-out of a machine without the Metal toolchain, never for a release (2.3); any other value is a Makefile error | `Makefile` |
| `CANDLE_ENGINE_FEATURES`, `CANDLE_WORKSPACE`, `CANDLE_FORK_CHECK` | B | fixed | internal Make variables of the `BACKEND=candle` block, not for the user: the list of candle engine features, the workspace selection of the candle-only builds (`--workspace --exclude chime-mlx --no-default-features`), and the prerequisite of the recipes that need the fork (`candle-fork-check`, which runs `tools/ci/fork-config.sh --check`; empty for `BACKEND=mlx`) | `Makefile` |
| `CHIME_CANDLE_PREWARM` | P | on | `0`: no warm-up of the Metal pipelines when an engine loads (any other value keeps it) | `device::prewarm` |
| `CHIME_CANDLE_WARMUP` | P | off | not `""`, `0`, `off`, `false`, `no`: the voice and rewrite engines run forward passes on silence at the end of their load (4.0) (read once) | `device::forward_warmup_requested` |
| `CHIME_CANDLE_PIPELINE_CACHE_DIR` | P | `~/Library/Caches/candle-metal`; `target/candle-metal` for processes cargo starts (`.cargo/config.toml`) | directory of the compiled-GPU-code file; an unusable directory is no error and prints nothing | `device.rs` |
| `CHIME_CANDLE_VOICE_CACHE_CAP_MB` | P | 1024 | MiB of idle GPU buffers the voice engine keeps after a dictation; `0` none | `voice/candle/asr.rs` |
| `CHIME_CANDLE_DEVICE` | D | the process default | `cpu` / `gpu` / `metal`: device of the Pinyin engine (never the engine itself) | `neural/candle/loader.rs`, `heads.rs` |
| `CHIME_CANDLE_LOAD_PROFILE` | D | off | set, and not empty, `0`, `off`, `false` or `no` (case and surrounding spaces ignored; read once): every engine prints its load-phase table to stderr | `candle/src/profile.rs` (`enabled`) |
| `CHIME_CANDLE_LOAD_THREADS` | D | min(cores, 8) | threads that read a model file; `1`: the calling thread | `loader/parallel.rs` |
| `CHIME_CANDLE_FUSION` | D | all fused; the residual only on NAX GPUs | `0`/`off`/`none` or a list of `norm_linear`, `gate_up`, `residual` (+ `all`, `one_row`); when set it decides the residual on every GPU (read once) | `ops/mod.rs` |
| `CHIME_CANDLE_FUSION_ROWS` | D | norm+QKV 4-16, gate/up 2.., residual 2.. | `1` or `op=min[-max]` list: row ranges of the fused products (read once) | `ops/mod.rs` |
| `CHIME_CANDLE_ONE_ROW` | D | the engine's table (3.5) | `0`/`off`/`none`; `1`/`on`/`all`/`true`/empty; `nax`; or a list of `norm_linear,gate_up,residual,head,attention` (read once) | `ops/mod.rs`, `voice/candle/one_row.rs` |
| `CHIME_CANDLE_FUSED_DECODE_ATTN` | D | `auto` | the whole attention of a one-row decode step in one dispatch: `auto`, `1`/`on`/`all`/`true`, `0`/`off`/`false`/`none` (read once) | `ops/fused_attention.rs` |
| `CHIME_CANDLE_QK_ROPE`, `CHIME_CANDLE_RAGGED_SDPA`, `CHIME_CANDLE_FUSED_ATTENTION` | D | on | `0`: the composed code instead of the fused q/k-norm + RoPE + KV append, the ragged attention, the one-dispatch beam attention | `ops/{qk_rope_append,ragged_sdpa,fused_attention}.rs` |
| `CHIME_CANDLE_CPU_ATTENTION` | D | rule of 3.6 | `fused` / `composed`: force the CPU attention route (read once) | `attn.rs` |
| `CHIME_CANDLE_REWRITE_AHEAD` | D | on (GPU) | `0`/`off`/`false`/`none`: the rewrite decoder reads each token before it encodes the next step | `rewrite/candle/ahead.rs` |
| `CHIME_CANDLE_VOICE_PIPELINE` | D | on (GPU) | `0`/`off`/`false`/`none`: the voice decoder's sequential loop (read once) | `voice/candle/decoder.rs` |
| `CHIME_TEST_DEVICES` | T | all | `cpu` / `gpu`: devices the tests run on | `candle/tests/common`, engine tests, `device.rs` |
| `CHIME_REQUIRE_FIXTURES`, `CHIME_REQUIRE_AOT` | T | off | `1`: a test that needs fixtures / precompiled kernels fails instead of skipping | tests, `Makefile` |
| `CHIME_MODELS`, `CHIME_GOLDEN_DIR`, `CHIME_GOLDEN_BUILD`, `CHIME_VOICE_GOLDEN_DIR`, `CHIME_AUDIO_DIR`, `CHIME_AUDIO` (an alias of `CHIME_AUDIO_DIR`, tried after it; the port's `env.sh` exports this one), `CHIME_SEAM_GOLDEN`, `CHIME_REAL_GOLDEN_DIR`, `CHIME_REAL_MODEL_DIR`, `CHIME_REAL_LORA_CLASSICS`, `CHIME_REAL_LORA_TECH`, `CHIME_PRODUCT_GOLDEN_DIR`, `CHIME_EDIT_TAGGER_DIR`, `CHIME_VOICE_EDIT_TAGGER_DIR`, `CHIME_VOICE_PACK_DIR`, `CHIME_VOICE_VAD_MODEL`, `CHIME_VOICE_WAV_DIR` | T | unset (tests skip) | where the packs, goldens and clips are (5.1) | `crates/golden`, kit, engine tests, `chime-parity`; `CHIME_AUDIO`: `crates/voice/src/host_mel.rs`, `crates/voice/src/candle/audio_tower.rs`, `crates/voice/src/candle/tests/fixtures.rs` |
| `CHIME_CPU_CLIPS`, `CHIME_CPU_STREAMING`, `CHIME_DIFF_DRAFTS`, `CHIME_STRESS_DRAFTS`, `CHIME_V2_VERBOSE`, `CHIME_SKIP_EXACT_ASSERT`, `CHIME_EDGE_ONLY`, `CHIME_EDGE_LIST`, `CHIME_EDGE_DEVICE` | T | off | widen or narrow what a test covers (all clips on the CPU, streaming on the CPU, A/B draft counts, the random-draft stress size, verbosity, one edge case) | `voice/candle/tests*`, `candle/tests/degenerate_inputs.rs` |
| `CHIME_TIMING_ITERS`, `CHIME_TIMING_ARMS`, `CHIME_BENCH_{ITERS,ROUNDS,STEPS,KV,LOOP,LOOPS,PACK,PACKS,PROMPT_LENS,VARIANTS,CPU,CANCEL_MS,GAP_MS,WAVS}`, `CHIME_MEM_PACK`, `CHIME_MEM_SECONDS`, `CHIME_STEP_LOG` | T | per test | sizes and arms of the `#[ignore]` measurements and examples (run under `with-bench-lock`) | `voice/candle/tests/{timing,memory}.rs`, `rewrite/candle/tests/latency.rs`, `audio_tower.rs`, `candle/examples/*` |
| `CHIME_ATTN_ROUTE_CHILD`, `CHIME_FUSION_ENV_CHILD`, `CHIME_ONE_ROW_ENV_CHILD`, `CHIME_PIPELINE_CACHE_QUIET_CHILD`, `CHIME_{NEURAL,REWRITE,VOICE}_WIRING_CHILD`, `CHIME_HOSTILE_SELFTEST`, `CHIME_{BIDIR,NEURAL,REWRITE,TAGGER,VOICE}_HOSTILE_LAYERS`, `CHIME_VOICE_HOSTILE_PACK` | T | unset | what a re-launched copy of a test binary is told: which child test to run (the `*_CHILD` ones: the kit's tests that read an environment variable as a process does, `pipeline_cache_quiet`, and the engines' loader-wiring tests), what the self-test of `chime_candle::hostile` should do (`ok`, `fail`, `sleep`, `allocate`), the layer count that a child loads with (`*_HOSTILE_LAYERS`) and, for the real 0.6B pack, `<device>:<layer count>` (`CHIME_VOICE_HOSTILE_PACK`, the only one of the pack kind); never set by hand | `candle/src/hostile.rs`, `candle/src/bidir.rs`, `candle/tests/{cpu_attention_route,fusion_env,one_row_env,pipeline_cache_quiet}.rs`, `neural/candle/tests.rs`, `rewrite/candle/tests/{reference,wiring}.rs`, `voice/candle/tagger.rs`, `voice/candle/tests/{hostile,synthetic,wiring}.rs` |
| `CHIME_PORT` | T | unset | only in docs and examples: the port workspace directory | `candle/examples`, docs |
| `CANDLE_METAL_AOT` | B | `on` (`.cargo/config.toml`) | `on` / `require` / `off`: compile the Metal libraries when the build runs (2.3) | `candle-metal-kernels/build.rs` |
| `CANDLE_METAL_AOT_AFFINE` | B | `4:*:*,8:*:*`; Chime: 7 formats (`.cargo/config.toml`) | which `bits:group[:dtype[:scale dtype]]` specializations of the affine kernels to precompile (`none`, `all`, `*` wildcards) | `build.rs` |
| `CANDLE_METAL_AOT_AFFINE_NAX`, `CANDLE_METAL_AOT_NAX`, `CANDLE_METAL_AOT_SOURCES`, `CANDLE_METAL_AOT_STD` | B | same list; on; all sources; `metal3.1` | formats of the Metal-4 table; `off` leaves the Metal-4 table out; restrict the sources; the Metal language version of table 1 | `build.rs` |
| `DEVELOPER_DIR`, `SDKROOT` | B | | select Xcode (per shell) and the SDK; changes make the build scripts rerun | `build.rs`, `Makefile` |
| `CANDLE_METAL_ENABLE_AOT` | D | on | `0`: ignore the precompiled libraries (compile from source at first use) | `kernel.rs` |
| `CANDLE_METAL_ENABLE_FAST_MATH` | D | on | `0`: compile run-time libraries without fast math (and do not use the precompiled ones) | `build.rs`, `kernel.rs` |
| `CANDLE_METAL_DISABLE_NAX` | D | off | `1`: never use the neural-accelerator kernels (3.3); also selects the `[legacy]` manifest part | `kernels/affine_quantized.rs`, `candle-nn/src/affine` |
| `CANDLE_METAL_NAX_FAIL_BUILD` | D | off | `1`: fake a failure of the NAX source to build at first use (tests, A/B: the "fail" mode) | `kernels/affine_quantized.rs` |
| `CANDLE_METAL_ALLOW_TF32` | D | off | `1`: f32 activations may run on the accelerators at TF32 precision (3.4) | `kernels/affine_quantized.rs`, `candle-nn/src/affine` |
| `CANDLE_METAL_PIPELINE_CACHE` | D | off in the fork; the kit enables it (`device::enable_pipeline_cache`) | `1`: default directory; a path: that directory; unset, `0` or `off`: none | `pipeline_cache.rs`, `kernel.rs` |
| `CANDLE_METAL_RECORD_PIPELINES` | D | unset | `<file>`: append a manifest line per pipeline created (4.2) | `kernel.rs` |
| `CANDLE_METAL_LOG_COMPILE` | D | off | print every library and pipeline a process creates, and why there is no cache file | `kernel.rs`, `device.rs` |
| `CANDLE_METAL_POISON` | D | off | `nan` (0xFF bytes) or a byte (`0x7b`, `0`): fill blocks handed out with unspecified contents (read when the device is created) | `metal/allocator.rs`, `host_tensor.rs` |
| `CANDLE_METAL_CACHE_LIMIT_MB`, `CANDLE_METAL_HEAP_MAX_KB` | D | 1/8 of the working set; heap blocks up to a default size | cap of the allocator's idle cache (`0`: none); largest block served from heaps (`0`: no heaps) | `metal/allocator.rs`, `metal_backend/device.rs` |
| `CANDLE_METAL_COMPUTE_PER_BUFFER`, `CANDLE_METAL_COMPUTE_FIRST_BUFFER` | D | 50; 4 | dispatches per command buffer; dispatches before the first commit after an idle GPU | `metal/commands.rs` |
| `CANDLE_AFFINE_PORTABLE`, `CANDLE_AFFINE_NO_FP16`, `CANDLE_AFFINE_ASSUME_AVX2` | D | off | CPU affine kernels: force the portable kernel; turn the FMLAL half-precision NEON kernel off; assume AVX2+FMA without asking the CPU (Rosetta) | `candle-nn/src/affine` |
| `CANDLE_AFFINE_WIDE_NS` | D | built-in threshold | size above which a CPU product goes wide on the rayon pool (`0`: every product that is big enough for the barrier pool; a huge number: none); also governs the tiled CPU attention | `candle-nn/src/{affine,ops,par,cpu/sdpa}.rs` |
| `CANDLE_NUM_THREADS` | D | performance cores on Apple, logical cores elsewhere | threads of candle's CPU pool (upstream variable; fixing it turns the wide plan off) | `candle-core/src/utils.rs`, `candle-nn/src/par.rs` |
| `CANDLE_BARRIER_POOL_SPIN_LIMIT`, `CANDLE_CPU_AFFINITY`, `CANDLE_CPU_MASK`, `CANDLE_DEQUANTIZE_ALL(_F16)`, `CANDLE_GRAD_DO_NOT_DETACH` | D | | upstream candle variables, unchanged by the fork | `candle-core` |
| `MTL_DEBUG_LAYER`, `MTL_SHADER_VALIDATION` (+ Apple's `MTL_SHADER_VALIDATION_*`, `METAL_DEVICE_WRAPPER_TYPE`) | D | off | Apple's validation layers (7.1); the fork reads the first two only to switch its pipeline-cache tests off | `pipeline_cache.rs`, kit `device.rs` |
| `MTL_SHADER_CACHE_SIZE` | D | system | `0`: empty system shader cache (a cold start, 6.3); Apple's variable | benchmarks, docs |
| `CANDLE_METAL_TEST_RUNS`, `CANDLE_METAL_TEST_ISOLATED`, `CANDLE_METAL_NAX_BOUNDS_{PER_PIPELINE,PER_TILE,SEED,SWEEP}`, `CANDLE_METAL_EXIT_CHILD_DIR`, `CANDLE_METAL_SPIN_CHILD_DIR`, `CANDLE_CHAINS`, `CANDLE_CHAINS_{BITS,ONLY,PROJECTION,SEED}`, `CANDLE_CORE_CHILD_DEVICES`, `CANDLE_CPU_DIGEST_CHILD` | T | per test | runs per product of the determinism tests (default 20; 100 for the validation CI), isolation and child-process markers, sweep sizes and seeds of the bounds tests, filters of the random dependency-chain tests | fork tests |

Not part of the port, but named in the tree: `CHIME_BUILD_VERSION` (set by `crates/core/build.rs`), `CHIME_BUNDLE_RESOURCES_DIR` (an end-to-end test), `CHIME_SENTINEL_BASE_MODEL_V0171_DO_NOT_DELETE` (the upgrade sandbox script), `MLX_RS_METAL_PATH` (MLX recipes of the Makefile).

## 9. Known limitations and open items

Sources: the final reports and reviews (`design/tasks/wsint5c-report.json`, `wsint5cp-report.json`, `design/recovery/wsint5c-review.json`, `wsint5cp-review.json`, `wsint5f-rereview.json`) and `design/UPSTREAM-BACKLOG.md` of the port workspace. Both final reviews are **ship** verdicts with no high or medium finding; what follows is what they left open.

### 9.1 Correctness-relevant

* **No hardware coverage beyond one M5 Max.** Nothing ran on an M1 to M4, on x86_64 (type-check and clippy only; the AVX2/FMA kernels have unit tests against a portable reference, never timed), on a native Linux host (an aarch64 VM on the Mac only), with CUDA, or on a macOS other than 26.7.1. `CANDLE_METAL_DISABLE_NAX=1` and `CANDLE_METAL_NAX_FAIL_BUILD=1` simulate the kernel choice of an older GPU on an M5, not the hardware. The **one-row residual waiver** (3.5) rests on that simulation.
* **Near ties, by design, accepted by the gates** (5.3): one query of dev_suite, test_holdout (two without NAX) and v27 flips on the Pinyin beam search; Pro+LoRA `zh_tech_01` reads "4D简化" for "4D算量化" on GPUs without the accelerators (the composed code does the same), and with `CHIME_CANDLE_ONE_ROW=all` also with them.
* **The first dictation after an OS update** (or any change of the kernel set) pays 0.15 to 0.5 s more, because the engines no longer run forward passes at load (4.0).
* **The voice EAGLE drafter is not ported** (no shipped voice pack has a draft head; `eagle.rs` of the candle voice module is a skeleton); the Pinyin ghost head is ported. If a pack with a draft head ships, the drafter must be built on the kit's `EagleDraftHead` and its gates added.
* **Hostile-file contract, lows left by the last review** (`wsint5cp-review.json`): (1) the hostile-count tests pass vacuously if their child test is renamed (the helper should require "test result: ok. 1 passed" of the child); (2) the voice engine prebuilds its KV arena on a thread from the unvalidated configuration (about 4 MiB per counted layer, up to the 16 GiB `MAX_ARENA_BYTES`; 250 layers: 1.7 GB, 500: 2.8 GB; pre-existing, MLX has no such prebuild); (3) the helper's memory cap reads `ps` RSS, which does not see Metal allocations;
  (4) a hostile child outlives a parent that was killed (no watchdog); (5) the fused-norm bounds of the loader differ from the read-back in one corner (a bf16 / f32 norm weight above the f16 range with f16 activations: 148 of 62,208 differential cases; the shipped norms are f16 and at most 192, so unreachable today) and the doc sentence "the verdicts are the same either way" is too strong; (6) a failing kit test leaves its temp directory; one commit subject says `test(voice)` but carries README text.
* **Build hazard**: while the fork is configured, a reset `Cargo.lock` can make the kit compile empty (2.2); and a checkout without the fork passes the AGENTS.md trio, which therefore proves nothing about candle.
* **Validation layers**: the NAX kernels and the 33 to 48 row simdgroup-matrix products cannot be judged under them; both layers together abort on two known tests (7.1).
* **Pre-existing, left alone** (decision Q7 and earlier): five rustfmt hunks, two (three with `conformance`) rustdoc errors of `chime-neural`, the Swift `ReleaseContractTests` lockstep failure in both builds.

### 9.2 Performance

* Open slow spots (6.6): rewrite time to first token (1.30 to 1.41 times MLX's), tagger per call (1.34 times), audio tower without NAX (1.3 times). A f32 engine cannot use the accelerators without TF32; with `CANDLE_METAL_ALLOW_TF32=1` the rewrite first token is 0.73 to 0.75 and the tagger 1.02 of MLX's on this M5 (decision c).
* The Pinyin reranker's load is dominated by shared CPU work (the pinyin trie), which is MLX-visible code; the rewrite model's load by its tokenizer (`ByteLevelBpe` of `chime-nn`: 70 to 145 ms for the 150k tokens of Qwen3; the tokenizer thread of decision b hides most of it).
* Attention of long decodes has no split-KV (about 12 % of the step at 1000 keys, not done); the few-vector kernel with a norm is taken at very large N (the heads, 51,648 to 151,936 rows: +25 to 90 us per token, 1 to 4 % of a step; the voice tables keep `head` out of the set); plain 41 to 48 row products on GPUs without NAX are 3 to 15 % slower than before the epilogue work (accept, or prefer the tile kernel there after a quiet measurement); the Pro tower's 1024x1024 attention-output residual at 208 rows has no fused kernel (72 of 528 residual products compose); an epilogue that rounds twice like MLX would let non-NAX GPUs fuse the residual.
* CPU: the targets of the CPU round were not met (4 times per sentence at equal threads; under 200 ms per sentence on aarch64 server cores: VM 364 to 466 ms); with candle's wide plan off (inside `Device::with_context`, or a fixed `CANDLE_NUM_THREADS`) Apple's Accelerate is up to 1.2 times faster at 512 tokens and 1.7 to 3.4 times at one thread from 128 queries; the AVX2 tiled kernel was never timed.
* Measurement hygiene: every number outside 6.5 is indicative (6.2), and those of 6.5 come from calibration sessions: the load of the machine was never strictly quiet, the spike's 156 us GPU gate is not met by an idle GPU (only by a warm one), and the sessions that say "quiet gate passed" used a probe of their own; the 3 % rule of 3.5 rests on three sessions that agree within a point, but two Pro products sit within the noise of the line.

### 9.3 Tooling

* **Almost everything that proves the port lives outside the repository**: the neural board `bin/candle-gates`, the oracles and goldens, the pack replay driver (`oracle/voice/worker_driver.py`), `bin/with-bench-lock`, the benchmark harness, the manifest-recording scripts, `bin/heavy` and `bin/memguard` (memory admission control and a daemon that SIGTERMs the largest process of the port when memory runs out: stop it when the port is over). Moving the board and the harness into `tools/` is decision m.
* CI is a manual workflow that has never run on a hosted runner (Q3 of the design note is open: are Linux x86_64 / arm64 and macOS-with-Xcode runners available?); `release.yml` fails on a clean runner until Q1 is decided.
* The `attn-large` CPU gate compares the kit's route with itself on Apple silicon and aarch64 Linux (the route is the fork kernel) and flakes at its 15 % limit under load (compare against the composed route only, or use 30 %); the quantized-matmul large-M gate against the base is not committed; the paired "ping-pong" harness that measured the CPU model-level effects is scratch; the Linux model-level A/B was not resolved (a container shared the VM).
* Tests that depend on the machine: timing-dependent assertions in the fork (`flush_async_waits_for_its_own_work_only` flaked 1 in 540 at load 200), a process-global few-kernel override in parallel tests, `pipeline_cache.rs` tests with shared temp names (fixed by two test-only commits on `chime/integ7`, validated on 2026-12-08: 30 repetitions and 10 with 16 test threads pass).
* **Upstream polish** (the fork, before anything is offered to candle): the lows are listed in the fork's `UPSTREAM.md`, section 3: port-internal names and history in docs and tests (`Case::chime`, `KvArena`, voice and Pinyin numbers), wrong doc sentences (the allocator "waits for the submission clock", `commit_residency`, a test that says "compiled for every run"), one commit message with false claims (`6340145e`, corrected in `NAX_BOUNDS.md`), the 16 duplicate patches, 183 long subjects and 30 messages that name port branches, missing tests (symlink case of `prune`), and the bugs found in candle itself and not fixed (NEON `bf16` rounding, `MetalDevice::new` panicking without a device).

### 9.4 Decisions that belong to the maintainer (in order of importance; the letters are those of the port's list and `design/OPEN-DECISIONS.md` of the port workspace is the standalone version with evidence pointers)

| | decision | options | recommendation of the port | cost / what to check first |
|---|---|---|---|---|
| a | **Q1: how CI and other developers get the fork** | vendored copy (prototype `candle/vendored-fork`) / git dependency on a published fork / sibling path (2.6) | vendored copy while the fork is not upstream; re-vendor with `tools/ci/vendor-fork.sh` when the fork moves | 4.9 MB per clone and update, `NOTICE` must carry candle's and the MLX-derived MIT notices, manifests re-recorded per fork snapshot; **without a decision `release.yml` and `make lint test` fail on a clean runner** |
| g | **Flip the default backend** (`DefaultBackend`, per engine) | keep MLX / flip an engine at a time (engines select independently) / flip all | keep MLX the default for now. Before flipping an engine read its rows in 6.5 (ratio, verdict word, valid rounds; all sessions are calibration sessions: repeat the ones that decide on a quiet machine), replay on a GPU without NAX (M1 to M4), decide c, f and the waiver (e), record the ledger rows (h), and settle Q1 | a flip is two `cfg` lines per engine crate plus manifest defaults (`core`, `ffi`, `cli`, `Makefile` `BACKEND ?=`); MLX stays buildable behind its feature; removing MLX is the design note's M3 to M5 (rename `neural-mlx` gate and `VoiceError::Mlx`, stop bundling `mlx.metallib`, delete `crates/mlx` and `ios/vendor/mlx-sys`) and needs the goldens and oracles archived first |
| c | **TF32 for the f32 engines** (rewrite, tagger) on NAX GPUs | off (now) / on for those two engines on NAX GPUs / on everywhere | the data is in (6.5, `final-3a`): with TF32 the rewrite first token goes from 1.3 to 1.4 to 0.73 / 0.75 of MLX's and the tagger from 1.34 to 1.02, and every gate passes (rewrite R.1/R.2, the greedy tokens, the tagger decisions): enable it per engine on NAX GPUs; a newer MLX with NAX kernels has TF32 on by default, the shipped product has no NAX kernels and never uses it | numbers change; the strict f64 tests fail by design; earlier indicative gains: rewrite first token 63.4 to 34.6 ms (p10), tagger 2.97 to 2.39 ms, 80/80 greedy texts equal and 0 of 1,769 tagger decisions different |
| b | the reverted **tokenizer-thread** commit | stay reverted / `git revert d270f47` | re-apply as its own change with the MLX identity gates re-run | candle loads 3 to 56 ms shorter, MLX engines' loads 30 to 60 % shorter (author's A/B, not re-measured); touches code both backends run |
| d, e | **one-row fusion table; residual waiver** | keep / `CHIME_CANDLE_ONE_ROW=all` for Pro (-16.8 % per token, 3 of 42 transcripts change) / `nax` (conservative residual) | keep the table; replay on one non-NAX Mac before the flip | `all` for Pro changes `zh_tech_01` of Pro+LoRA; the conservative residual costs 7 to 9 % of the 0.6B step on GPUs without NAX |
| f | default of `CHIME_CANDLE_WARMUP` | off (now) / on | keep off; if the 0.15 to 0.5 s of the first post-update dictation matters, run the passes only when no GPU-code file exists for this OS build (the file name carries the OS build; not implemented) | +0.1 to 0.15 s of every load otherwise |
| h | candle rows in `benchmarks/history.jsonl` | none (now) / rows tagged `-candle` | record them on the final tree once the numbers of 6.5 are accepted (`make BACKEND=candle bench-dev bench-test bench-dev-10k bench-test-10k`: the target `bench` alone runs only the first two, dev and holdout) | minutes per recipe; rows end with `"backend"` |
| i | renames | none / M3 renames of the design note | defer to the flip | pure compile-checked renames (53 + 12 + 2 sites of `neural-mlx`, `voice-mlx`, `rewrite-mlx`, `VoiceError::Mlx`) |
| j | **upstreaming** to candle | never / a series of PR-sized topics | nothing may be sent without approval; read the fork's `UPSTREAM.md` first; generic and valuable parts first | licence, API-break and polish work listed there |
| k | the Apple Feedback on the validation layer and the NAX kernels | send / keep | send after reading `NAX_BOUNDS.md`: the text is ready | none |
| l | housekeeping | delete / archive | archive `golden/`, `oracle/`, `bin/`, `bench/final`, `design/` before deleting anything (the goldens outlive the Rust MLX engine); delete the 161 `target-*` dirs, `review/` (37 GB), `scratch/` (20 GB), the worktrees, podman volumes | sizes in `OPEN-DECISIONS.md` |
| m | where the board and the harness live | outside (now) / move into `tools/` | move the neural board and the manifest recipe; keep the harness as its own repository unless the maintainer wants it in-tree | 9.4 kLOC with tests; needs a pristine MLX build of `878a62e` |

## 10. A short history of the port

Dates are 2026-12-03 to 2026-12-08 (the whole port took five days of wall clock with up to about ten agents at once; the orchestrator's chronological log is `$CHIME_PORT/design/orchestrator-log.md`, a copy of its working memory, large, use `rg`). Verdicts are those of the independent reviewers, who re-ran the gates on clean exports rather than trusting the implementers' reports.

* **Decision and foundation (12-03).** An evaluation recommended staying on MLX (candle about 1.2 times slower at best, Burn CPU-submit bound at about 25 us per tensor op); the maintainer overrode it for portability. The first wave (18 agents, 8.6 h) produced `candle_nn::affine` (MLX-affine quantized tensors, CPU NEON/AVX2, quantize/dequantize bit-exact with `mx.quantize`), a bounded recycling Metal allocator, the sdpa mask fix and `rope_rows` / `kv_append_rows`; a second wave the Metal affine kernels
  (`chime/affine-metal`, re-review ship). Environment: Xcode 27.2 with the Metal toolchain was installed per command (the global `xcode-select` stayed on the Command Line Tools on purpose); the real Rust MLX engine was built as baseline and oracle (`target-baseline`).
* **Design and the seam (12-04).** Three designs were built and judged (`design/FINAL.md`); the basis was the "candle-first" crate hygiene with generic traits (no `dyn`), `chime-nn`, `chime-golden`, the frozen MLX rule and executable seam laws. Stage 0A landed byte-identical on 3,194 queries; the review of 0B and 0C found one medium (a stale 0.25 log10 audio-cache threshold copied into the trait docs; the code says 0.05) and corrected a contract (the legacy punctuation-prior correction of the shipped tagger, B12).
  The Python oracles were cross-validated against the real engine by agents other than the porters (N-version rule).
* **Kit and engines (12-04 to 12-05).** The kit needed three review rounds: zero-length inputs panicked inside candle-metal-kernels and **poisoned the per-device command mutex**; the safetensors loader trusted crafted headers; the third round (`candle/kit @ f089407`) held against 819,977 mutations and 401 crafted files with zero panics. Then the engines, each reviewed: neural (ship; the reviewer's independent re-run on `dev_suite` 300 queries, 5 interleaved pairs under the lock at load 3.9 to 6.2: candle ahead in 5 of 5 pairs, median per-sentence p50 ratio 0.60 with a range of 0.50 to 0.70; indicative, and before any of the optimization wave), rewrite (ship; decode 1.3 times faster, prefill 1.2 times slower at the time), tagger (ship; 17 of 17 and 15 of 15 new drafts equal), audio tower (ship), heads (ship), ASR device (ship; "functionally complete and correct", but slower than MLX on a quiet machine: whole clip 1.21 to 1.36 times, which motivated O7). The decode-step spike (quiet window of 12-04) showed that composed candle was already 0.58 to 0.71 times MLX at the model-API level.
* **Interruptions.** A terminal "Request timed out" killed every running agent at once (12-05 09:54; again 12-06 09:56 to 10:08); a battery episode (12-05 11:27 to 11:56, AC to battery under load) invalidated timings; the disk reached 98 % (444 cargo target dirs, 12-06); a lid closed under sustained load caused a *Thermal Emergency Sleep* (12-06 19:54); the Mac **panicked** from memory exhaustion at 12:40 on 12-07 (about eight agents building and running MLX and candle tests at once). Each produced a rule that is in the tools today: continuation agents that read the dead transcript, `with-bench-lock` printing the power source, a disk rule, one heavy lane at a time (`bin/heavy`, `bin/memguard`).
* **Optimization wave and integration (12-05 to 12-06).** O1 to O6, merged into fork snapshots integ3 (`e3224383`), integ4, integ5 and into Chime `candle/int2` (49 commits, no textual conflict). The review of int2 found **one decision, not a defect**: a clean checkout without the fork no longer resolved, because the kit asked crates.io's candle for a feature (`metal-aot`) that only the fork has, which broke the default MLX build too. The cure was to ask for AOT through the environment (`CANDLE_METAL_AOT`) and not a cargo feature, and to make the kit an empty crate without the fork (`cfg(chime_fork)`); the vendoring decision stayed open.
  The review of integ4 found that the "AOT by environment" addendum was not implemented (silently no libraries) and that a manifest line without its function constants aborted the process; both were fixed in integ5 (whose re-review then found a manifest line with a function-constant index of 65536 or more that still aborted, fixed in the fork's `fix6` round and merged into integ6); the integ5 fix round also added the NAX-bounds work (`chime/naxv`: no access outside the buffers was found; the layer's reports are the layer's own, 7.1).
* **Single-sequence decode and the load path (12-06 to 12-07).** O7A to O7C and O8 (section 6.8). Two reviews shaped the rules of 3.5: the O7B review found that fusing every one-row product moved one near tie of the Pro+LoRA replay, so **the parity gates decide** became the rule and the residual epilogue stays unfused on non-NAX GPUs (the same reason: a query of dev_suite that took another beam path); the O7A review found run-to-run wrong values of the few-row kernel under the shader validation, and the first fix's test claim ("same bits in 64,800 runs of 648 products") was itself wrong for one by-name product, which the last fork round corrected honestly (integ6b: a split test).
  The loader does not use mmap (3.9) because the tensors sit at arbitrary offsets and a truncated file under a mapping is a SIGBUS.
* **Final integration (12-07 to 12-08).** After the panic two replacement agents finished the fork (`chime/integ6` `7733495a`, 85 commits since integ5; review: one medium in test and doc accuracy, fixed as four test-and-doc commits = integ6b) and the Chime tree (`candle/int4` `af1d906`, 111 commits over int3; review **ship**, no high or medium). The decisions they took and documented: the tokenizer-thread commit reverted (it changed code that the MLX engines run), the per-model one-row table, the residual waiver written down as a waiver, manifests re-recorded and held-out checked in both NAX modes, warm-up passes off by default. A polish round (12 commits: hostile layer counts, loader wiring made testable, stale counts pinned by a test, no MLX speed ratios in code docs, a safer `vendor-fork.sh`) was reviewed as the last gate before the benchmark: **ship** `be47a42`, six lows.
  The final benchmark ran on 12-08 in the sessions listed in 6.5; all of them are calibration sessions.
