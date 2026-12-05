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

| manifest | engine | pipelines |
|---|---|---:|
| `pinyin_lm.txt` | Pinyin reranker: beam steps through the fused ragged attention, prefix cache, candidate scoring, LoRA, heads | 79 |
| `edit_tagger.txt` | edit tagger, F32 backbone (the dtype of the engine on every device) | 37 |
| `audio_tower.txt` | audio tower of the ASR engine | 27 |
| `asr_decoder.txt` | text decoder of the ASR engine, 0.6B and Pro packs, through the fused q/k norm + RoPE + KV append, with the LoRA matrix products of the Pro+LoRA configuration: what the engine creates besides the audio tower's pipelines | 57 |
| `rewrite_lm.txt` | Qwen3 rewrite decoder | 37 |

## What the three layers do (cold start of the Metal kernels)

1. **Precompiled libraries** (`metal-aot`, enabled in this crate's Cargo.toml): the build compiles the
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
| `CANDLE_METAL_AOT_AFFINE` | **`.cargo/config.toml` `[env]` of the repository** (tracked, no local paths), so every build of the workspace has it, and a variable in the shell wins | the quantized formats that are compiled ahead of time, one library of 0.2 MB each: the formats of the shipped packs, below. A format that is not in the list compiles its kernels at run time, at the first product that uses it (0.1 to 0.5 s each) |
| `CANDLE_METAL_AOT=require` | **release builds**: this crate's `build.rs` stops a release build (and any build with `CHIME_CANDLE_AOT=require`) when the Metal compiler is not found, with the steps to take; `CHIME_CANDLE_AOT=off` (or `CANDLE_METAL_AOT=off`) skips the check for a release build that is only used to measure something. Development builds are not checked and still build on machines without Xcode's Metal toolchain | a missing compiler is a build error instead of a warning and a cold start that costs 6 to 12 s. The check only sees that the compiler exists: a compile that fails after that, in the build of any crate that uses candle, is an error only with `CANDLE_METAL_AOT=require` in the environment, which the `Makefile` and workflows should set for their release cargo calls |
| Xcode and its Metal toolchain | the build machine: `xcodebuild -downloadComponent MetalToolchain` once, and Xcode selected with `xcode-select -s` or, per shell, `export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` (the machines of this port keep the global selection on the Command Line Tools on purpose) | the compiler (`xcrun metal`, `xcrun metallib`). Cargo does not rerun a build script when a toolchain is installed or selected: `cargo clean -p candle-metal-kernels` after that |
| `CHIME_REQUIRE_AOT=1` | CI and release test runs | `tests/aot_coverage.rs` fails instead of printing SKIP when the build has no precompiled kernels |
| `.cargo/config.local.toml` | each checkout, **untracked** (`.gitignore`) | settings of a checkout, `[patch.crates-io]` to a local candle fork for example; `.cargo/config.toml` includes it when it exists |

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
* the ASR engine (the gate test that loads a pack and decodes the clips of the dumps, debug build of the test, medians of
  3 and wide scatter): 0.6B 3.9 s, Pro 5.4 s with the precompiled libraries and 12.5 s and 13.1 s with
  `CANDLE_METAL_ENABLE_AOT=0`; the call of `device::prewarm` with the tower's and the decoder's manifests, in the patch of
  `bench/o5_cold/engine_wiring_scratch.patch`, made no difference that the scatter (2.7 to 7.8 s) lets one see;
* the Pinyin model's first forward passes, final build against the previous revision, interleaved, 4 repetitions:
  `aot` 400 ms (495 before), + prewarm 129 (126), + file 126 (135), + both 25.6 (29.1).

### What still compiles at run time

* every library, in a build without the Metal compiler (the build warns), and with
  `CANDLE_METAL_ENABLE_AOT=0` or `CANDLE_METAL_ENABLE_FAST_MATH=0`;
* a quantized format that is not in the list: group sizes 32 and 128, 2 and 5 bit, any other
  combination of types. The optional second-tier reranker pack was not among the packs that could be
  checked (its file is not in the port workspace): when it is, add it to the table of
  `tests/aot_coverage.rs`, and to the list if it needs a format that is not there;
* kernels that need a newer Metal than the libraries are compiled for (Metal 3.1, macOS 14): the
  sources named `*_nax` (Metal 4 tensor operations for the neural accelerators of the newest GPUs)
  are not compiled by the build at all and are compiled when they are first used on a system that
  can run them. When the branch that adds them is integrated they will cost a cold start on those
  machines unless the build is given a second set of libraries for them: the hook for that is
  `aot_policy` in `candle-metal-kernels/src/aot_spec.rs` (see its documentation);
* the GPU code of a pipeline that is neither in the system's shader cache nor in the file of the
  pipeline cache: take it off the critical path with `prewarm`.

## Recording

`CANDLE_METAL_RECORD_PIPELINES=<file>` appends a line for every pipeline a process creates;
`pipeline_manifest merge` (an example of the candle fork, `candle-metal-kernels/examples`) makes one
manifest of several runs, every pipeline once, and `pipeline_manifest check` creates all the
pipelines of a manifest on the GPU. The files here were recorded with the commands of the tests and
benchmarks that exercise each engine on the real packs (`$CHIME_PORT` is the port workspace); pass
the variable through `env`:

```sh
export CHIME_MODELS=$CHIME_PORT/models CHIME_GOLDEN_DIR=$CHIME_PORT/golden/neural
# The warm-up itself must be off while recording: otherwise the pipelines of the manifests that are
# being replaced are created by it and recorded again, whether the engine uses them or not.
export CHIME_CANDLE_PREWARM=0
rec() { file=$1; shift; env CANDLE_METAL_RECORD_PIPELINES=$file "$@"; }
D=$CHIME_MODELS/app/Chime.app/Contents/Resources/core.imedict N=$CHIME_MODELS/base/neural

# pinyin_lm: queries of dev_suite and test_holdout through the Route-A beam search, whole sentences
# and keystroke by keystroke (--incremental), the contextual suite and a suite of left contexts of 60 to
# 700 characters (the long single row of the attention), the real goldens of the engine (prefix cache,
# LoRA) and of the heads (SmartPunct and the EAGLE ghost run in f32), the kit's own step benchmark
rec pinyin_cli.txt chime bench dev200.tsv --route-a --beam-width 8 --backend candle --dict $D --neural $N
rec pinyin_incr.txt chime bench dev60.tsv --route-a --beam-width 8 --incremental --backend candle --dict $D --neural $N
#   (likewise holdout200.tsv, contextual_open_suite.tsv and long.tsv, whole and with --incremental)
rec pinyin_goldens.txt <chime-neural test binary> --exact candle::tests::candle_reproduces_the_shared_real_goldens
rec pinyin_heads1.txt <chime-neural test binary> --exact candle::heads::tests::the_heads_on_the_real_backbone_reproduce_the_ghost_e2e_goldens
#   (likewise the_punct_head_reproduces_the_smart_punct_goldens and the_candle_reranker_reproduces_the_ghost_texts_of_the_oracle)
rec pinyin_kit.txt kit_bench cold

# edit_tagger: the F32 backbone, which is what the engine computes in on every device (default_dtype); the
# bf16 and f16 arms of the tagger tests are comparisons, not product paths, and their libraries are not
# precompiled: do not record them
rec tagger_lat.txt env CHIME_TIMING_ITERS=3 CHIME_TIMING_ARMS=metal-f32 <chime-voice test binary> \
    --ignored --exact candle::tests::tagger::tagger_latency_per_tag_call
rec tagger_dec.txt <chime-voice test binary> --exact candle::tests::tagger::edit_tagger_decisions_equal_the_real_engine_dump

# audio_tower
rec audio_bench.txt <chime-voice test binary> --ignored --exact candle::audio_tower::tests::bench_audio_tower_on_the_15s_clip
rec audio_real.txt <chime-voice test binary> --exact candle::audio_tower::tests::real_clips_match_the_real_engine_from_the_samples

# rewrite_lm
rec rewrite_nolora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_nolora
rec rewrite_lora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_lora
rec rewrite_gold.txt <chime-rewrite test binary> --exact candle::tests::golden::r2_the_three_greedy_rewrites_with_lora_equal_mlx

# asr_decoder (the ASR engine: the pipelines of its whole run on both packs, 0.6B and Pro, minus the
# ones that audio_tower.txt has already): the gates that run PCM -> mel -> audio tower -> decoder on the
# real packs and the streaming and verification invariants, GPU only
export CHIME_VOICE_GOLDEN_DIR=$CHIME_PORT/golden/voice CHIME_AUDIO_DIR=$CHIME_PORT/audio CHIME_REQUIRE_FIXTURES=1 CHIME_TEST_DEVICES=gpu
for t in gates::v2_2_greedy_ids_0_6b gates::v2_2_greedy_ids_pro gates::v2_1_decoder_rows_0_6b gates::v2_1_decoder_rows_pro \
         invariants::v2_3_deliver_speculative_equals_greedy_{0_6b,pro} invariants::v2_3_preview_verification_equals_cold_greedy_{0_6b,pro} \
         invariants::v2_5_streaming_ticks_equal_the_dump_{0_6b,pro}; do
  rec asr_${t##*::}.txt <chime-voice test binary> --exact candle::tests::$t
done

pipeline_manifest merge pinyin_*.txt > pinyin_lm.txt   # likewise the others
pipeline_manifest merge asr_*.txt > asr_all.txt   # and asr_decoder.txt is asr_all.txt without the lines of audio_tower.txt
```

A manifest is complete when a workload that was not used for recording creates no pipeline after the
warm-up: record the pipelines of such a run with the warm-up on and compare them with the manifest
(`comm -13 <(grep -v '^#' manifest | sort) <(grep -v '^#' run | sort)` must be empty). The quantized matrix
product, the dense GEMM and the attention pick another kernel by the number of rows (and by the alignment of
the dimensions), so a recording never has all of them: the held-out runs of the merge that re-recorded these
files (the 17 tagger decisions, the Pro+LoRA gates, the worker's product replay of the three packs) found 11
more variants, which were added (4 to `edit_tagger.txt`, 7 to `asr_decoder.txt`); the Pinyin engine's four
held-out query ranges (dev_suite, test_holdout, v27 whole sentences, test_holdout per keystroke) and the
rewrite engine's three held-out tests created nothing beyond `pinyin_lm.txt` and `rewrite_lm.txt`. What a
manifest lacks is created when it is first used (a few milliseconds from the GPU-code file or the system
cache, tens when neither has it): never an error.

