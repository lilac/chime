# chime-candle: the candle kit of the portable engines

The tensor kit that the candle engines of Chime (`crates/neural`, `crates/voice`, `crates/rewrite`,
`src/candle/` in each) are built from: affine-quantized `Linear` and `Embedding`, KV arenas, norms,
RoPE, attention, multi-LoRA, the Qwen3 block, the fused ops of `src/ops/`. It is the analogue of
`crates/mlx` for the candle backend (CPU everywhere, Metal and Accelerate on Apple). The reasoning
is in the design of the port (`design/FINAL.md` of the port workspace), the Metal kernels and their
cold start in `warmup/README.md`.

## The candle fork

The kit uses APIs that the crates.io release of candle (0.11.1) does not have: `candle_nn::affine`
(matrices in the MLX affine quantization), the ragged attention, `rope_rows`, `kv_append_rows`, the
neural-accelerator kernels of the M5, the ahead-of-time Metal libraries. They are in a fork of
candle that is consumed through `[patch.crates-io]`. Until the fork is vendored or released, every
checkout that builds the candle backend points at a local checkout of it:

```sh
tools/ci/fork-config.sh /path/to/candle-fork     # writes .cargo/config.local.toml
tools/ci/fork-config.sh --check                  # is it consumed? (make BACKEND=candle runs this first)
```

* `.cargo/config.local.toml` is **not tracked** (`.gitignore`): it names a path of the machine, and
  `.cargo/config.toml`, which is tracked and has the settings of every build (`[env]`), includes it
  when it exists. Never write the patch into `.cargo/config.toml`: a tracked file is replaced by
  `git merge` and checked in by `git commit -a`.
* While the patch is active cargo rewrites `Cargo.lock` (the three candle crates lose their registry
  source). Never commit that lock: `git checkout Cargo.lock` before a commit.
* Without the fork nothing else breaks. The default (MLX) build resolves and compiles from a clean
  checkout, `cargo clippy --workspace --lib --bins` and `cargo test --workspace --lib` included,
  because this crate is **empty** there: the build script sets `cfg(chime_fork)` when `Cargo.lock`
  resolves `candle-nn` from somewhere other than the registry (`CHIME_CANDLE_FORK=on` / `off`
  overrides it), and the modules are compiled only with it. The engines need the kit only with their
  `candle` feature, and then need the fork: without it they fail with unresolved imports of
  `chime_candle`. Integration tests and examples of this crate need the fork too.

## Build and test

```sh
make BACKEND=candle build | test | lint            # the whole candle-only workspace (macOS: Metal kernels compiled ahead of time)
cargo test -p chime-candle                         # the kit's tests, on the CPU and, where there is one, the GPU
CHIME_TEST_DEVICES=cpu cargo test -p chime-candle  # CPU only
```

On aarch64 Linux a debug build fails in `gemm-common` (a dependency of candle-core) with `error:
instruction requires: fullfp16` unless the dependencies are optimized: its inline assembly only
assembles where it is inlined into its `fp16` functions. `tools/ci/fork-config.sh` writes
`[profile.dev.package."*"] opt-level = 3` into `.cargo/config.local.toml` for that reason (and
because the CPU kernels of candle are far too slow unoptimized for the kit's tests); a build with
another configuration, a CI job on an arm64 Linux runner for instance, needs the same setting
(or `--release`).

The tests that need the model packs and goldens read `CHIME_MODELS`, `CHIME_GOLDEN_DIR` (and
`CHIME_VOICE_GOLDEN_DIR`, `CHIME_AUDIO_DIR` for the voice crate) and skip without them, unless
`CHIME_REQUIRE_FIXTURES=1`. On macOS the Metal kernels are compiled when the build runs, with
Xcode's Metal compiler (`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` for a shell, the
Makefile does it): `warmup/README.md` has the settings and what each one buys.

## Loading a model

`loader::load_raw_tensors` (and `load_raw_tensors_with` / `SafetensorsFile` for the options) reads a
validated safetensors file straight into the memory of its tensors, with positioned reads on up to 8
threads: no host copy of the file, and on Metal the tensor is the shared buffer that was read into
(`candle_core::HostTensor`, `Allocator::alloc_for_host_write` of the fork). The header is checked
against the length of the file before anything is allocated, so the corrupt-file guarantees of the
old sequential loader are unchanged (`tests/loader_corrupt.rs`), and a read that fails on any thread
is an `Err` and no tensor is returned. `LoadOptions` adds

* **fusions**: the `q`, `k` and `v` projections of a layer (and `gate`, `up`) are read into the rows
  of one tensor, which is what `Linear::concat_outputs` builds by copying: bit for bit the same, and
  no second copy of the projections in memory (`Qwen3Block::load_options`, `Linear::fusion`);
* **bounds**: the largest magnitude of the norm weights, scales and biases that the check of the
  fused norm products needs (`ops::norm_product_is_safe`), computed from the bytes that were just
  read, instead of 6 readbacks from the device per layer (60 ms for the 28 layers of the 0.6B
  decoder);
* the number of threads and the grain of the reads (tests and measurements).

The file is **not memory-mapped** (`newBufferWithBytesNoCopy` over a mapping would save the copy
into the buffer): a no-copy buffer must start on a page and cover whole pages, and the tensors of
the real packs are at arbitrary offsets of the file (the safetensors header is not padded: no
tensor of any of the packs here is page aligned or 16-byte aligned, and in the 0.6B voice pack, the
rewrite model and the edit tagger not even 4-byte aligned, which the packed `u32` weights need); a
file that is truncated or rewritten under a mapping is a `SIGBUS` in a kernel or weights that
changed after the header was validated, where the same file read with `pread` is an `Err` or the
bytes that are there; and the first GPU touch of a mapped buffer is slower than that of a buffer
the CPU wrote (87 ms against 38 ms for the 508 MB of the 0.6B voice pack, M5 Max, a loaded machine
so INDICATIVE).

An engine also overlaps what does not depend on its weights: `CandleBackend::configure` (the first
call of every engine's load) starts the creation of the GPU and its first command submission on a
thread (`device::start_gpu`: `new_metal` 11 to 18 ms, then 15 to 25 ms of the first blit and the
first wait of a process, which the driver charges whatever the model is), the file of compiled
pipelines is read on another thread (about 2 ms per MB: 9 ms for a file of 5 MB and 40 ms for the 23
MB that the engines of a build end up filling one with:
`MetalDevice::enable_pipeline_cache_in_background`, a pipeline that is created meanwhile waits for
it), the pipelines of the manifests are created on others (`device::prewarm`), the loader commits
the residency of the new buffers on a thread while the others read
(`MetalDevice::commit_residency`), and the voice engine builds the KV arena of its decoder on
another. What is left of a load is the creation of the device (the engine allocates as soon as it
exists), the reads (about 25 GB/s into fresh buffers, so 20 ms for the 0.6B voice pack), and the
steps of the load that run a kernel (the casts and the convolution weights of the audio tower, the
heads of the tagger): they need the first pipelines, so they wait for the file of the cache and for
the first command buffer of the process. `CHIME_CANDLE_LOAD_PROFILE=1` shows where the time of a
load goes, per phase and per thread.

What it comes to on the real packs (`load_ms` of a fresh process, system shader cache warm, 7
interleaved processes of each build, M5 Max, `with-bench-lock` acquired at a load of 13 with the quiet
gate passed, AC power; the load before this work against after): voice 0.6B 262 to 66 ms, voice Pro
591 to 79 ms, rewrite 560 to 166 ms (with the LoRA 609 to 153 ms), edit tagger 136 to 64 ms,
Pinyin reranker 161 to 74 ms. The rewrite model is held up by its tokenizer (`ByteLevelBpe` of
`chime-nn`: 70 to 145 ms for the 150k tokens of Qwen3, built on a thread while the weights load);
the others by the first command submission of the process. `crates/voice/src/candle/asr.rs` has the
conditions and the phases.

**The one change of this work that is not in a candle module** is the commit `perf(voice,rewrite):
build the tokenizer while the backend loads the weights ...` (f0dbac7 on this branch), in code that
every backend runs: `AsrEngine::load_from_dir` (`crates/voice/src/engine.rs`),
`EditTagger::load_from_dir` (`crates/voice/src/edit_tagger.rs`) and `Qwen3RewriteModel::load`
(`crates/rewrite/src/model.rs`) build their tokenizer on a scoped thread while the backend loads
its weights (a backend whose load is lazy, MLX, returns at once; one that reads the weights during
the load, candle, hides the shorter of the two behind the longer), and the rewrite tokenizer takes
the 26 `added_tokens` of `tokenizer.json` from a struct with that one field instead of a
`serde_json::Value` of the whole 11 MB file (the same entries as the value gives, on the three
`tokenizer.json` of the packs here and on the test of odd documents). `crates/mlx`, `apps`,
`crates/core`, `crates/ffi`, the Makefile and the manifests are as they were, and the output of the
MLX engines is what it was: the gates of `design/FINAL.md` 6.2 on the merge of this branch with
`candle/int3` (ed56b3f) have the Route-A candidates byte-identical to `golden/product` (3,194
queries), `ab_voice` (0.6B, Pro, Pro with the acoustic LoRA), `ab_tagger` and `ab_rewrite` (with and
without the LoRA) identical to the output of the shipped engine, the replays of the real-engine
dumps (asr, deliver, streaming, tagger, rewrite, sampler) without a mismatch, and the workspace
tests with all features, both clippy forms, the graph guard and `make -n` unchanged. Six tests on
the mock backends (`load_reports_the_error_of_...`) say which error a load reports when the
tokenizer and the backend both fail (the error of the tokenizer, as when it was built first); they
pass on the sequential loaders too. The MLX engines load sooner for the same reason. A build that
has to keep the load of the MLX engines exactly as it was reverts that commit: the tokenizer is then
built before the weights are read, and its time is added to the load of the candle engines (25 to
40 ms for the voice engine, 60 to 120 ms for the rewrite model, about 50 ms of which are the read of
`added_tokens` through a value of the whole file). `CHIME_CANDLE_LOAD_PROFILE=1` shows the
tokenizer thread next to the reads.

## Environment variables of the kit

| variable | meaning |
|---|---|
| `CHIME_CANDLE_FORK` | `on` / `off`: force `cfg(chime_fork)` (build time; the default reads `Cargo.lock`) |
| `CHIME_CANDLE_AOT` | `require` / `off`: the build check for the Metal compiler (release builds check by default) |
| `CHIME_CANDLE_PREWARM` | `0`: no warm-up of the Metal pipelines when an engine loads |
| `CHIME_CANDLE_LOAD_PROFILE` | anything but `0`: every engine prints the table of the phases of its load to stderr when it is loaded (`src/profile.rs`) |
| `CHIME_CANDLE_LOAD_THREADS` | the threads that read a model file (default: the cores, at most 8; `1`: the calling thread alone) |
| `CHIME_CANDLE_WARMUP` | `1`: the voice and the rewrite engine run forward passes on silence at the end of their load (off by default: see `src/device.rs`, `forward_warmup_requested`) |
| `CHIME_CANDLE_PIPELINE_CACHE_DIR` | where the file of compiled GPU code goes (default: `~/Library/Caches/candle-metal`; cargo-started processes of this repository use `target/candle-metal`) |
| `CHIME_CANDLE_VOICE_CACHE_CAP_MB` | MiB of idle GPU buffers that the voice engine keeps after a dictation (default 1024, `0`: none; `crates/voice/src/candle/asr.rs` has the measurements) |
| `CHIME_CANDLE_FUSION`, `CHIME_CANDLE_FUSION_ROWS` | the fused block ops and the row counts they are used for (`src/ops/mod.rs`); the residual add is fused only on a GPU with the neural accelerators, unless `CHIME_CANDLE_FUSION` is set (any value: the fusions it names run on every GPU) |
| `CHIME_CANDLE_QK_ROPE`, `CHIME_CANDLE_RAGGED_SDPA`, `CHIME_CANDLE_FUSED_ATTENTION` | `0`: the composed code instead of the fused attention ops |
| `CHIME_CANDLE_DEVICE` | `cpu` / `gpu`: the device of the Pinyin (neural) engine, per process (a developer knob) |
| `CHIME_TEST_DEVICES`, `CHIME_REQUIRE_AOT`, `CHIME_REQUIRE_FIXTURES` | test selection and strictness (see the tests) |
