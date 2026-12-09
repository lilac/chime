# Warm-up manifests of the Metal pipelines, and what a cold start of the candle engines needs

One text file per engine: the compute pipelines (library, function, function constants) that the
engine creates in a typical session, in the format of `candle_metal_kernels::pipeline_spec`. The
engines pass them to `chime_candle::device::prewarm` when they load, which creates the pipelines on
background threads while the weights load, so that the first forward pass does not wait for the
Metal compiler one kernel at a time (see the cold-start numbers in the commit that added this
directory).

A manifest that does not match the kernels is harmless (a pipeline that is not listed is created
when it is first used, a listed one that no longer exists is skipped), but it is worth nothing:
`cargo test -p chime-candle --test warmup` fails when a manifest names a kernel that is gone, so
re-record them when a kernel is renamed, added to a hot path or removed.

| manifest | engine | common | `[nax]` | `[legacy]` |
|---|---|---:|---:|---:|
| `pinyin_lm.txt` | Pinyin reranker: beam steps through the fused ragged attention, prefix cache, candidate scoring, LoRA, heads | 79 | 21 | 18 |
| `edit_tagger.txt` | edit tagger, F32 backbone (the dtype of the engine on every device; its products of several rows run on the accelerators at the precision of TF32, so `[nax]` has their kernels and `[legacy]` those of the other GPUs) | 55 | 15 | 14 |
| `audio_tower.txt` | audio tower of the ASR engine | 37 | 38 | 20 |
| `asr_decoder.txt` | text decoder of the ASR engine, 0.6B and Pro packs, through the fused q/k norm + RoPE + KV append, the matrix-vector kernel of the decode step with its norm, activation and residual fused (`affine_qmv_few`, every bit width of the packs), the whole attention of a decode token in one dispatch on a GPU with the accelerators (`qk_rope_sdpa_ragged_float16_128_g1`) and the device argmax (`argmax_row`), with the LoRA matrix products of the Pro+LoRA configuration: what the engine creates besides the audio tower's pipelines | 45 | 44 | 41 |
| `rewrite_lm.txt` | Qwen3 rewrite decoder (its greedy token comes from the device argmax, `argmax_row`; the whole attention of a decode token in one dispatch on every GPU, `qk_rope_sdpa_ragged_float32_128_g1`; its prefill, `f32`, runs on the accelerators at the precision of TF32, so `[nax]` has their kernels and `[legacy]` those of the other GPUs) | 66 | 12 | 10 |

## The parts of a manifest: GPUs with and without the neural accelerators

The M5 (GPU generation 17, macOS 26.2 and later) has neural accelerators, and the kernels for them
(`affine_quantized_nax`, `gemm_nax`, the pipelines whose names end in `_nax`) replace the
simdgroup-matrix kernels for 4 or more rows and the dense GEMM. The same engine therefore creates
different pipelines on an M5 and on every other Mac. A manifest has three parts, told apart by a
comment line that starts the part (the tools of the fork read it as a comment, so the file still
serves them):

* the lines before any marker: pipelines that both kinds of GPU create (the elementwise kernels,
  the attention, the matrix-vector kernels for one to three rows, ...);
* `# [nax]`: the pipelines that only a GPU with the accelerators creates (the `_nax` kernels, and
  the fused variants that only they reach);
* `# [legacy]`: the pipelines that the accelerators make unnecessary (the simdgroup-matrix and
  split-K quantized kernels, the dense GEMM), which only the other GPUs create.

`prewarm` warms up the common part and the part for the GPU it runs on, chosen with the fork's
`nax_supported` (so also `CANDLE_METAL_DISABLE_NAX=1` and a build failure of the accelerator kernels
select the other part): an M5 does not create the 41 legacy pipelines of the ASR decoder, an M4 does
not count the `_nax` ones as failed or skipped, and a manifest recorded on an M5 serves every Mac.
`PrewarmSummary.nax` says which part ran, and `tests/warmup_parts.rs` runs both kinds of GPU on an
M5 (the accelerators switched off with the process-wide override). The rewrite model and the edit
tagger compute in `f32`, which reaches the accelerators only at the precision of TF32: they ask for it
when they load on a GPU that has them (`chime_candle::tf32`, a decision of the maintainer of
2026-12-08, `CANDLE_METAL_ALLOW_TF32` in the environment wins), so since that decision the `[nax]`
part of each holds the kernels of the accelerators for their `f32` products (the matrix-vector
kernels `affine_qmv_nax_wk{4,8}_bn{16,32}`, the tile kernels `affine_qmm_t_nax_{32x64,64x64}` with
every combination of their alignment constants, and for the tagger the fused variants of the
residual add and of the norm) and the `[legacy]` part the kernels of the other GPUs that the same
products take there (`affine_qmv_wide_*`, `affine_qmv_mma_*`, the split-K kernels): the `[nax]` and
`[legacy]` parts of the rewrite model have 12 and 10 pipelines, those of the tagger 15 and 14 (the
rewrite manifest had one part before: an `f32` product never reached the accelerators with TF32 off,
and the tagger had 7 and 5 because the residual add is fused into the product kernel only on a GPU
with the accelerators, `ops::residual_fusion_allowed`, which is still true: the beam search of the
Pinyin model took another path at a near tie with it fused on the simdgroup-matrix kernels). A
process that sets `CANDLE_METAL_ALLOW_TF32=0` on a GPU with the accelerators does not find the
kernels that its `f32` engines run in the part that it warms up: the warm-up follows `nax_supported`, not the switch of TF32, so such a
process still creates the `[nax]` part, and its `f32` engines run the kernels of the `[legacy]` part,
which it creates when it first uses them (from the precompiled libraries: a few milliseconds each).

All five manifests were recorded again for the integration round (WS-INT5C), both kinds of GPU, from the binaries of
commit `4c89771` of that branch (the tree after the merge of `candle/o8`, `candle/o7b` and `candle/o7c`, the revert
of the tokenizer thread (CPU code that creates no pipeline: the thread is back in this tree and no manifest depends
on it) and the Pro entry of the table of products of one row, the fork at `7733495a`) with the recipe below and the
generator of `tools/candle_warmup_manifest.py`, whose enumeration of the alignment variants now covers the kernels
of the neural accelerators too (see below; `python3 tools/candle_warmup_manifest.py --self-test`). What the new
recording changed against the manifests that were committed before it:

* **the tile kernels of the accelerators are listed with every combination of their alignment constants**
  (`affine_qmm_t_nax_*`: whole row tiles and whole column tiles, constants 5 and 6; `gemm_nax_*`:
  constants 0 and 1): the `[nax]` part of `audio_tower.txt` went from 14 to 38 pipelines, that of
  `pinyin_lm.txt` from 18 to 21. A clip of 25 s or longer (and any other shape that the recording had not
  seen) created an `affine_qmm_t_nax_*` pipeline of another alignment at its first product: from the
  precompiled library, but on the critical path of the first dictation that needs it. Creating one costs
  about a millisecond on a background thread of the warm-up;
* **the decode step of the voice engine follows the table of the engine** (`crates/voice/src/candle/one_row.rs`):
  the products of one row run in the matrix-vector kernel of the fork that has the norm, the gated
  activation and the residual add inside (`affine_qmv_few_m1_r1_s2`, one pipeline per bit width and
  fusion) for the 0.6B pack (the norm + QKV, gate/up and residual products) and for the gate/up product
  of the Pro pack (3 bit), and in the composed kernels for the other products of the Pro pack
  (`affine_qmv_fast`, the `mma` kernels of one row, the composed attention `sdpa_vector_float16_t_128`:
  they are in `asr_decoder.txt`, the last one in the common part now because the Pro decoder takes the
  one-dispatch attention on no GPU), so the manifest has the pipelines of both, and the variants of the
  fused kernel that no table asks for are gone (the 3-bit norm + QKV and residual products of the Pro pack,
  the final norm inside the head product of the 6 and 8 bit heads, the composed `silu` and `bmul` of the
  gate/up product of the Pro pack);
* **pipelines that no recorded workload creates any more are gone**: `copy2d_bf16` and `copy2d_u32` of the tagger
  and of the rewrite model, `sdpa_vector_float_128` of the rewrite model and
  of the decoder (the rewrite decoder takes the whole attention of a decode token in one dispatch up to a
  cache of 1,024 keys, below), `const_set_f32`, and `affine_qmv_few_m3_r1_s2` of the Pinyin engine and of
  the decoder's draft verification (the fork now runs three rows with a residual in another kernel,
  `affine_qmv_mma_wk8_tm1` / `wk16_tm1`). `asr_decoder.txt` 45 + 44 + 41 (51 + 41 + 41 before); the
  rewrite and tagger manifests of that recording (44 + 0 + 0 and 64 + 7 + 5) are history, see the recording
  for TF32 below.

## Recorded again for TF32 (WS-TF32)

The rewrite model and the edit tagger ask for TF32 when they load on a GPU with the accelerators, which moves
the kernels of their products of four or more rows from the common part (the kernels of the other generations,
which every GPU creates) into `[legacy]`, and adds the kernels of the accelerators for `f32` products to
`[nax]`. Both manifests were recorded again in both modes (`on`: the accelerators and the default of the
policy, `off`: `CANDLE_METAL_DISABLE_NAX=1`) from the binaries of the commit that wires the policy, with the
recipe below, the warm-up off, the generator of `tools/candle_warmup_manifest.py` and two workloads more than
the earlier recordings had:

* the **row counts of the shape classes of the kernels**: the products of a prompt take other kernels at 4 to 16
  rows (the matrix-vector kernel with 16 columns per threadgroup), at 17 to 256 (32 columns), from 32 (the tile
  kernel, when it is ahead) and from 800 (tiles of 64 rows), and the matrices of the layer have 1,024 to 12,288
  rows, so the prefill of the rewrite model is recorded at 31 lengths from 4 to 1,000 tokens
  (`candle_prefill_by_length` with `CHIME_BENCH_PROMPT_LENS`) and the tagger at 18 lengths from 10 to 384
  (`tagger_latency_per_tag_call` with `CHIME_TIMING_LENS`, token counts from 10 to 1,024, the positions of the
  model: the test refuses a shorter or a longer one, or a word that is not a number, at its start with a message,
  before it loads a pack or starts a recording); the earlier recordings had the lengths of the dumped prompts only;
* the **worker replay of the three voice packs** recorded for the tagger with the new default (42 transcripts
  per pack in both modes: 42, 42 and 42 of 42 with the accelerators, 42, 42 and 39 of 42 without, the known
  near tie of the Pro pack with the acoustic adapter).

What changed in the files: `rewrite_lm.txt` 66 + 12 + 10 (44 + 0 + 0 before): 12 pipelines for the accelerators
(`affine_qmv_nax_wk4_bn16`, `wk8_bn16`, `wk4_bn32`, `wk8_bn32`; `affine_qmm_t_nax_32x64` and `64x64` with the
four combinations of their alignment constants), 10 of the other GPUs (`affine_qmm_t_aligned`,
`affine_qmm_t_splitk_aligned` with `affine_splitk_reduce`, `affine_qmv_wide_4` to `6`, `affine_qmv_mma_wk8_tm1`
to `tm3` and `wk16_tm1`), and 22 pipelines more in the common part, which are not about TF32: the dense `f32`
products of the adapter at the row counts of the sweep (`gemm_nn_f32_f32_32_32_16_2_2` and `64_64_16_2_2` with
every alignment, which a prompt of another length than the dumped ones creates at its first product) and
`sdpa_vector_float_128`; `edit_tagger.txt` 55 + 15 + 14 (64 + 7 + 5 before): 15 for the accelerators (7
matrix-vector kernels: the plain product and the fused ones, the norm + QKV, the norm + gated gate/up and the
residual add; and the tile kernel `affine_qmm_t_nax_32x64` with its four alignments, plain and with the residual
fused), 14 of the other GPUs (the `affine_qmv_mma_*`, split-K and `affine_qmm_t_aligned` kernels that those
products take there, the residual-fused ones among them: the old `[nax]` part, which the accelerators now
replace, moved into `[legacy]`), `gemv_t_float32_bm1_bn2_sm8_sn4_tm4_tn1_nc0_axpby0` in the common part, and
`cast_f16_f32` is gone (no recorded workload of the tagger creates it any more). The other three manifests
are those of the earlier recording (an `f16` engine is not changed by the request, which
`tests/tf32_policy.rs` shows bit for bit). `rewrite_lm.txt` 66 + 12 + 10 (44 + 0 + 0 before),
`edit_tagger.txt` 55 + 15 + 14 (64 + 7 + 5 before).

The attention of the decode step of a single sequence (WS-O7C: the q / k norm, the rotation, the cache
write and the attention over the cache of a layer in ONE dispatch, `candle_nn::attention::qk_norm_rope_sdpa_ragged`
with its planner's choice of one threadgroup per query head at one row, `_g1`) is taken by default by the rewrite
decoder (`f32`) on every GPU and by the 0.6B voice decoder (`f16`) on a GPU with the accelerators only: the worker replay
of the 0.6B pack moves one transcript on the others, and a speed-up that moves a replay result is opt-in; the Pro voice
decoder takes it only where its table entry asks for it (`CHIME_CANDLE_ONE_ROW=attention`: its step is long enough that the saved
dispatch is not shown to be above the 3 % line) (`CHIME_CANDLE_FUSED_DECODE_ATTN`, `ops::fused_attention::DecodeSwitch`,
`OneRowOps::attention`; it is also not used from 1,024 keys, where the composed attention is the fork's 2-pass kernel). Its pipeline is in the common part of
the rewrite decoder's manifest (`qk_rope_sdpa_ragged_float32_128_g1`) and in the `[nax]` part of the voice decoder's
(`qk_rope_sdpa_ragged_float16_128_g1`, the 0.6B pack's, and the Pro pack's when it asks for the attention), not in `[legacy]`: a GPU without the
accelerators that asks for the kernel by name (`CHIME_CANDLE_FUSED_DECODE_ATTN=1` with `CHIME_CANDLE_ONE_ROW` naming the attention) creates its pipeline when the first
token needs it, from the precompiled library.

## What the three layers do (cold start of the Metal kernels)

1. **Precompiled libraries** (`CANDLE_METAL_AOT=on` in the `[env]` of the tracked `.cargo/config.toml`, no cargo
   feature): the build compiles the
   Metal sources with Xcode's compiler and embeds the libraries, so a process creates them from data in
   about a millisecond instead of compiling them for 3 to 6 s at first use. Without the compiler the
   build only warns and everything compiles at run time as before: that is for development, a product
   build must not do it (see the settings below).
2. **Warm-up** (`device::prewarm`, these manifests): the engines call it when they load. Each engine
   passes its manifest, e.g. `drop(device::prewarm(&device, device::manifests::PINYIN_LM))`, before it
   reads its weights.
3. **A file of GPU code** (`device::enable_pipeline_cache`, called by `CandleBackend::configure`): the
   second launch of a build looks its pipelines up in `~/Library/Caches/candle-metal` instead of having
   the system compile them. `CANDLE_METAL_PIPELINE_CACHE=off` turns it off. Calling it again, as every
   engine does when it loads, keeps the cache that is open. It is not used under Metal's validation
   layers (`MTL_DEBUG_LAYER`, `MTL_SHADER_VALIDATION`, `METAL_DEVICE_WRAPPER_TYPE`): the debug device
   crashes when it loads a file that a process without the layers wrote.

## Settings of a product build

The kernels are compiled by `candle-metal-kernels`' build script, which reads its settings from the
environment. Where each one is set:

| setting | where | what it does |
|---|---|---|
| `CANDLE_METAL_AOT=on` | **`.cargo/config.toml` `[env]` of the repository** (tracked), so every build of the workspace has it | asks `candle-metal-kernels` to compile the libraries when the build runs, where the Metal compiler is (a warning and the run time compile where it is not). It is the environment that asks and no cargo feature of `candle-core` / `candle-nn`: the crates.io release of candle has none, so a manifest that names one does not resolve without the fork; crates that do not know the variable ignore it |
| `CANDLE_METAL_AOT_AFFINE` | **`.cargo/config.toml` `[env]` of the repository** (tracked, no local paths), so every build of the workspace has it, and a variable in the shell wins | the quantized formats that are compiled ahead of time, one library of 0.2 MB each: the formats of the shipped packs, below. A format that is not in the list compiles its kernels at run time, at the first product that uses it (0.1 to 0.5 s each) |
| `CANDLE_METAL_AOT=require` | **release builds**: this crate's `build.rs` stops a release build (and any build with `CHIME_CANDLE_AOT=require`) when the Metal compiler is not found, with the steps to take; `CHIME_CANDLE_AOT=off` (or `CANDLE_METAL_AOT=off`) skips the check for a release build that is only used to measure something. Development builds are not checked and still build on machines without Xcode's Metal toolchain | a missing compiler is a build error instead of a warning and a cold start that costs 6 to 12 s. The check only sees that the compiler exists: a compile that fails after that, in the build of any crate that uses candle, is an error only with `CANDLE_METAL_AOT=require` in the environment, which the `Makefile` and workflows should set for their release cargo calls |
| Xcode and its Metal toolchain | the build machine: `xcodebuild -downloadComponent MetalToolchain` once, and Xcode selected with `xcode-select -s` or, per shell, `export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (the machines of this port keep the global selection on the Command Line Tools on purpose) | the compiler (`xcrun metal`, `xcrun metallib`). Cargo does not rerun a build script when a toolchain is installed or selected: `cargo clean -p candle-metal-kernels` after that |
| `CHIME_REQUIRE_AOT=1` | CI and release test runs | `tests/aot_coverage.rs` fails instead of printing SKIP when the build has no precompiled kernels |
| `.cargo/config.local.toml` | each checkout, **untracked** (`.gitignore`) | settings of a checkout, `[patch.crates-io]` to a clone of the candle fork instead of the vendored copy (`vendor/candle`) for example; `.cargo/config.toml` includes it when it exists |

(`make BACKEND=candle <target>` sets them on macOS: every cargo call of a candle recipe says
`CANDLE_METAL_AOT=require`, the test call also `CHIME_REQUIRE_AOT=1`, and `DEVELOPER_DIR` is exported
(`/Applications/Xcode.app`) when the environment has none and the selected developer directory has no
Metal compiler, the Command Line Tools for instance. `make BACKEND=candle CANDLE_AOT=off ...` is the
opt-out of a development machine without the Metal toolchain. `.github/workflows/portable.yml` installs
the Metal toolchain component for its candle legs. A cargo call outside the Makefile on a machine whose
selected developer directory is the Command Line Tools still fails the release-profile `build.rs`
check until `DEVELOPER_DIR` is exported.)

### What the packs need

`cargo test -p chime-candle --test aot_coverage` fails when a pack needs a format that
`CANDLE_METAL_AOT_AFFINE` does not list (`3:64:f16`, `4:64:f16`, `6:64:f16`, `8:64:f16`, `4:64:bf16`,
`4:64:f32:bf16`, `4:64:f32`: 7 libraries, 1.56 MB). With the packs at hand (`CHIME_MODELS`) it also checks the
table in the test against their safetensors headers and configs. The table, from those headers (every
pack is group size 64):

| pack | bits of the quantized matrices | scales in the file | activations on a GPU | formats (bits:group:activations:scales) |
|---|---|---|---|---|
| Pinyin reranker `base/neural` | 4 layers, 8 embedding | f16 | f16 | `4:64:f16`, `8:64:f16` |
| EAGLE ghost head (Pinyin), EAGLE drafter (voice) | 4 | f16 | f16 | `4:64:f16` |
| voice 0.6B | 4 decoder, 8 audio tower and embedding | f16 | f16 | `4:64:f16`, `8:64:f16` |
| voice Pro 1.7B | **3** decoder, 4 audio tower, **6** embedding | f16 | f16 | `3:64:f16`, `4:64:f16`, `6:64:f16` |
| edit tagger | 4 (embedding too) | bf16 | f32 or bf16 | `4:64:f32:bf16`, `4:64:bf16`; the lookup of its embedding also uses `4:64:f32` |
| rewrite Qwen3-1.7B | 4 (embedding too) | bf16 | f32 or bf16 | `4:64:f32:bf16`, `4:64:bf16` |

The activation types are what the engines use (they are in the manifests: the Pinyin and voice
engines compute in f16 on a GPU, the tagger and the rewrite engine in f32 or bf16; the ASR engine's
3, 4, 6 and 8 bit formats were recorded from the real packs, `asr_decoder.txt`). The tests also run
a product of every format that is needed on a device of its own and check that it compiles no
kernel library from source.

### What it buys (measured, M5 Max, `with-bench-lock`, the GPU quiet probe passed before every repetition, cold: `MTL_SHADER_CACHE_SIZE=0`)

* the first product of each of the seven formats, on a fresh device: 20 to 25 ms with 0 libraries from source when the
  format is in the list (62 ms for the first row of the table, the first of the process), 187 to 273 ms with 2 or 3
  libraries from source when it is not (`CANDLE_METAL_ENABLE_AOT=0`, medians of 3): a format that the list lacks costs
  about 0.2 s the first time it is used. The voice Pro pack would have paid it twice (3 and 6 bit), the tagger and the
  rewrite engine three times (f32 over bf16 scales, bf16, and the tagger's f32 lookup);
* the load of the ASR engine (`CandleAsrDevice::load_on`, three loads of a fresh copy of the release test binary with no
  GPU-code file, `with-bench-lock` acquired at a load of 31, so indicative, measured while the load still ended with a
  forward pass on silence, which it no longer does unless `CHIME_CANDLE_WARMUP=1`, see
  `device::forward_warmup_requested`): 0.6B 0.55 to 0.97 s and Pro 0.80 to 0.82 s with
  the precompiled libraries and the prewarm of the tower's and the decoder's manifests (the warm-up that ended the load
  added 0.10 to 0.15 s), 1.2 to 1.5 s for the 0.6B with `CHIME_CANDLE_PREWARM=0` (the warm-up then created the pipelines and
  took 0.39 to 0.45 s), 5.1 to 7.8 s with `CANDLE_METAL_ENABLE_AOT=0`. Before the prewarm was wired into the engines
  (a debug build of the gate test, medians of 3 and wide scatter): 3.9 s and 5.4 s with the precompiled libraries, 12.5 s
  and 13.1 s without. (With the system's shader cache warm, which is the usual start, the same load takes 66 ms for the 0.6B
  pack and 79 ms for Pro, and the file of compiled GPU code is read on a thread of its own while the weights load:
  `crates/voice/src/candle/asr.rs` has the measurements);
* the Pinyin model's first forward passes, final build against the previous revision, interleaved, 4 repetitions:
  `aot` 400 ms (495 before), + prewarm 129 (126), + file 126 (135), + both 25.6 (29.1).

### What still compiles at run time

* every library, in a build without the Metal compiler (the build warns), and with
  `CANDLE_METAL_ENABLE_AOT=0` or `CANDLE_METAL_ENABLE_FAST_MATH=0`;
* a quantized format that is not in the list: group sizes 32 and 128, 2 and 5 bit, any other
  combination of types. The optional second-tier reranker pack was not among the packs that could be
  checked (its file is not in the port workspace): when it is, add it to the table of
  `tests/aot_coverage.rs`, and to the list if it needs a format that is not there;
* the sources named `*_nax` (Metal 4 tensor operations for the neural accelerators of the M5), in a
  build with an Xcode before 26 or with `CANDLE_METAL_AOT_NAX=off`: they need a newer Metal than the
  first table of libraries is compiled for (3.1, macOS 14), so the build compiles them into a second
  table (Metal 4, macOS 26.2) that only a GPU and a system with the accelerators look at, and without
  that table they are compiled when they are first used on an M5 (the first 4-row product:
  183 ms instead of 37 ms, measured, see below);
* the GPU code of a pipeline that is neither in the system's shader cache nor in the file of the
  pipeline cache: take it off the critical path with `prewarm`.

## Recording

`CANDLE_METAL_RECORD_PIPELINES=<file>` appends a line for every pipeline a process creates;
`tools/candle_warmup_manifest.py` turns the recordings of the two kinds of GPU into one manifest with
its parts (and `pipeline_manifest check`, an example of the candle fork (run it in a checkout of the fork at the
commit that `vendor/candle/PROVENANCE.md` names: the vendored copy leaves the examples out), creates all the pipelines of
a manifest on the GPU; `cargo test -p chime-candle --test warmup --test warmup_parts` does the same
through `prewarm`, for both kinds of GPU on an M5). Every workload is recorded **twice**, on an M5
with macOS 26.2 or later: as it is (`rec-on`) and with `CANDLE_METAL_DISABLE_NAX=1` (`rec-off`, what
every other Mac does), the warm-up itself switched off while recording (otherwise the pipelines of
the manifests that are being replaced are created by it and recorded again, whether the engine uses
them or not). The files here were recorded with the commands of the tests and benchmarks that
exercise each engine on the real packs (`$CHIME_PORT` is the port workspace); pass the variable
through `env`:

```sh
export CHIME_MODELS=$CHIME_PORT/models CHIME_GOLDEN_DIR=$CHIME_PORT/golden/neural
export CHIME_CANDLE_PREWARM=0
D=$CHIME_MODELS/app/Chime.app/Contents/Resources/core.imedict N=$CHIME_MODELS/base/neural
for mode in on off; do
  mkdir -p rec-$mode; R=rec-$mode
  [ $mode = off ] && export CANDLE_METAL_DISABLE_NAX=1
  rec() { file=$1; shift; env CANDLE_METAL_RECORD_PIPELINES=$R/$file "$@"; }

  # pinyin: queries of dev_suite and test_holdout through the Route-A beam search, whole sentences and
  # keystroke by keystroke (--incremental), the contextual suite and a suite of left contexts of 60 to
  # 700 characters (the long single row of the attention), the real goldens of the engine (prefix
  # cache, LoRA) and of the heads (SmartPunct and the EAGLE ghost run in f32), the kit's step benchmark
  rec pinyin_cli.txt chime bench dev200.tsv --route-a --beam-width 8 --backend candle --dict $D --neural $N
  rec pinyin_incr.txt chime bench dev60.tsv --route-a --beam-width 8 --incremental --backend candle --dict $D --neural $N
  #   (likewise holdout200.tsv, contextual_open_suite.tsv and long.tsv, whole and with --incremental)
  rec pinyin_goldens.txt <chime-neural test binary> --exact candle::tests::candle_reproduces_the_shared_real_goldens
  rec pinyin_heads1.txt <chime-neural test binary> --exact candle::heads::tests::the_heads_on_the_real_backbone_reproduce_the_ghost_e2e_goldens
  #   (likewise the_punct_head_reproduces_the_smart_punct_goldens and the_candle_reranker_reproduces_the_ghost_texts_of_the_oracle)
  rec pinyin_kit.txt kit_bench cold

  # edit_tagger: the F32 backbone, which is what the engine computes in on every device (default_dtype);
  # the bf16 and f16 arms of the tagger tests are comparisons, not product paths, and their libraries are
  # not precompiled: do not record them (not tagger_gate)
  rec tagger_lat.txt env CHIME_TIMING_ITERS=3 CHIME_TIMING_ARMS=metal-f32 <chime-voice test binary> \
      --ignored --exact candle::tests::tagger::tagger_latency_per_tag_call
  rec tagger_dec.txt <chime-voice test binary> --exact candle::tests::tagger::edit_tagger_decisions_equal_the_real_engine_dump
  rec tagger_ab.txt <chime-voice test binary> --exact candle::tests::tagger::edit_tagger_decisions_equal_the_17_ab_tagger_decisions

  # audio_tower
  rec audio_bench.txt <chime-voice test binary> --ignored --exact candle::audio_tower::tests::bench_audio_tower_on_the_15s_clip
  rec audio_real.txt <chime-voice test binary> --exact candle::audio_tower::tests::real_clips_match_the_real_engine_from_the_samples

  # rewrite_lm
  rec rewrite_nolora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_nolora
  rec rewrite_lora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_lora
  rec rewrite_gold.txt <chime-rewrite test binary> --exact candle::tests::golden::r2_the_three_greedy_rewrites_with_lora_equal_mlx

  # asr_decoder (the ASR engine: the pipelines of its whole run on the three packs, 0.6B, Pro and
  # Pro+LoRA, minus the ones that audio_tower.txt has already): the gates that run PCM -> mel -> audio
  # tower -> decoder on the real packs, the streaming and verification invariants and the edge inputs
  # (a clip of a few samples), GPU only
  export CHIME_VOICE_GOLDEN_DIR=$CHIME_PORT/golden/voice CHIME_AUDIO_DIR=$CHIME_PORT/audio CHIME_REQUIRE_FIXTURES=1 CHIME_TEST_DEVICES=gpu
  for t in gates::v2_2_greedy_ids_{0_6b,pro,pro_lora} gates::v2_1_decoder_rows_{0_6b,pro,pro_lora} \
           invariants::v2_3_deliver_speculative_equals_greedy_{0_6b,pro} \
           invariants::v2_3_preview_verification_equals_cold_greedy_{0_6b,pro,pro_lora} \
           invariants::v2_5_streaming_ticks_equal_the_dump_{0_6b,pro} gates::v2_edge_inputs_are_errors_or_answers_never_panics; do
    rec asr_${t##*::}.txt <chime-voice test binary> --exact candle::tests::$t
  done

  # the product replay of the voice worker (tower, decoder and edit tagger over the clips of the dumps in the three
  # styles, the three packs), warm-up off: a workload that no single test has. Its pipelines of f32 activations are the
  # tagger's (tagger_product_<pack>.txt), the others the ASR engine's (asr_product_<pack>.txt); the files are named so that
  # the globs below take them
  for pack in 0.6b pro pro-lora; do
    rec product_$pack.run python3 oracle/voice/worker_driver.py product --model-dir <the pack> --tag $pack --out out/product_$pack.json
    #   (split by the activation type of the kernels into asr_product_$pack.txt and tagger_product_$pack.txt)
  done
done

T=tools/candle_warmup_manifest.py
$T --on rec-on/pinyin_*.txt  --off rec-off/pinyin_*.txt  > crates/candle/warmup/pinyin_lm.txt     # likewise tagger_* (edit_tagger.txt),
$T --on rec-on/audio_*.txt   --off rec-off/audio_*.txt   > crates/candle/warmup/audio_tower.txt   # rewrite_* (rewrite_lm.txt)
$T --on rec-on/asr_*.txt --off rec-off/asr_*.txt --skip-on rec-on/audio_*.txt --skip-off rec-off/audio_*.txt \
   > crates/candle/warmup/asr_decoder.txt
```

The script also **enumerates** the alignment variants of the dense matrix products (`Gemm`, function
constants 200, 201, 202: whether M, N and K are multiples of the tile) and of the tiled attention
(`steel_attention_*`, constants 200 and 201: the lengths of the queries and the keys) for every kernel
that was recorded with one of them, because a recording never has them all: the number of rows and
the alignment of the dimensions decide the kernel, and a held-out workload finds the combination the
recording lacked (the Pinyin manifest had been recorded without
`steel_attention_float16_bq32_bk16_bd128_wm4_wn1_maskfloat16` with an aligned query and an unaligned
key, which a range of dev_suite_10k then created at its first use). Creating one costs about a
millisecond from the precompiled library.

A manifest is complete when a workload that was not used for recording creates no pipeline after the
warm-up: record the pipelines of such a run with the warm-up on and compare them with the part of the
manifest that the kind of GPU warms up (`comm -13 <(<the lines of the common part and of the part for
the kind of GPU> | sort) <(grep -v '^#' run | sort)` must be empty). The held-out runs of the merge that
recorded these files (the second recording of both kinds of GPU, on an M5 with the accelerators on and
off) were: the Pinyin engine's six query ranges (dev_suite 700-900, test_holdout 400-600 and
v27_stress_1000 400-600 as whole sentences, test_holdout 300-340 and test_holdout_10k 7001-7150 per
keystroke, dev_suite_10k 5001-5300), the rewrite engine's three held-out tests, and the CER gates of
the three ASR packs and the random draft stress: complete in both modes (the 17 tagger decisions of the
pristine real engine and the worker replay were held-out runs too, until they found pipelines that
the tagger's recording lacked and became part of it: no workload of the tagger is left outside its
recording, so run the replay again after a change of the kernels) (every pipeline that a run created was in the part of the manifest that the
GPU warms up; a run creates exactly the pipelines of the manifest and nothing else for the Pinyin,
tagger and rewrite engines, which is what the warm-up does when it finishes before the first
use). The recordings of the accelerators-off mode were made again after the residual add stopped being
fused on those GPUs: the held-out check of that mode then found the plain products that replace the
fused ones (`affine_qmv_wide_6` for six rows, `affine_qmv_mma_wk8_tm1` / `tm2` and the `wk16_tm1` of
the decoder's draft verification, `affine_qmv_wide_5` of the tagger, which the 17 decisions of
`ab_tagger` then added to its recording). The first recording lacked two things that held-out runs found, and that are in the recording
now: the Pro+LoRA gates (variants of the dense GEMM tile `gemm_nn_f16_f16_32_32_16_2_2` with an
unaligned K or N) and the edge-input test (a clip of a few samples: a one-row `gemv` and
simdgroup-matrix variants of the decoder).
The held-out runs of the integration round WS-INT5C on the final tree (binaries of `9ab8643`, warm-up on, the
Pinyin ranges above and the reviewers' ranges, the 17 decisions of `ab_tagger`, the rewrite tests, the CER gates
and twelve clip lengths from 1 to 30 s for each of the two ASR packs) were complete in both modes, 46 of 46 runs
each: with the accelerators the Pinyin runs created 100 pipelines, the tagger 71, the rewrite engine 44 and the ASR
runs 164; without them 97, 69, 44 and 143. The worker replay of the three packs created 231 distinct pipelines
(208 without the accelerators), none outside the manifests of the tower, the decoder and the tagger.
What a manifest lacks is created when it is first used (a few milliseconds from the GPU-code file or
the system cache, tens when neither has it): never an error.
