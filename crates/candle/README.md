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
* Without the fork the commands of the default (MLX) build still work. The default build resolves
  and compiles from a clean checkout, `cargo clippy --workspace --lib --bins`, `cargo test
  --workspace --lib` and `cargo build -p chime-cli` included, because this crate is **empty** there:
  the build script sets `cfg(chime_fork)` when `Cargo.lock` resolves `candle-nn` from somewhere other
  than the registry (`CHIME_CANDLE_FORK=on` / `off` overrides it), and the modules are compiled only
  with it (and a release build of the empty crate asks for no Metal compiler). **Whatever turns the
  candle backend on needs the fork**: the `candle` features of the engine crates enable this crate's
  `engine` feature, which is a `compile_error!` without the fork that names
  `tools/ci/fork-config.sh` (`cargo build -p chime-cli --no-default-features --features candle`
  says so instead of failing at the engines' imports; `tests/build_gate.rs` runs the builds). So do
  the commands that turn every feature on or compile every target: `--all-features` enables those
  `candle` features, and `--all-targets` compiles the integration tests and examples of this crate,
  which use the fork's APIs and are not gated. `make lint` and `make test` of the MLX backend and
  the `cargo test --workspace --all-features` of `release.yml` therefore fail on a clean checkout
  (a clean CI runner) and pass on one that consumes the fork. Vendoring the fork into the
  repository, a git dependency on a published fork or a sibling path is the maintainer's decision
  (the integration report compares them).

The CPU kernels have a timing gate for the large sizes (a model step is small; a prefill, a tagger on a
long text and an audio encoder are not, and a kernel that is fast on the first can be slow on the
others): `cargo run --release -p chime-candle --example cpu_bench -- attn-large` times the attention
of the shapes of the engines on the route that `attn::sdpa` takes, on the fork's kernel and on the
composed code, and exits with 1 when the kit's route is more than 15 % slower than the better one; the
tagger latency test (`tagger_latency_per_tag_call`, up to 512 tokens) and the rewrite prefill test
(`candle_prefill_by_length`, 128 and 512 tokens) time the models. All of them are timing tools: run them
under `with-bench-lock` and report the load and the power source.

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

The fused ops of `src/ops/` fall back to the composed code and give the same numbers up to rounding,
so a test of the results cannot tell that a block, a hook or an op has stopped reaching its kernel
(and the speed that the kernel exists for goes with it). `chime_candle::ops::fused_calls()` counts,
per thread, the fused kernels that the four block ops ran; the tests assert on it: each op on its own
(`ops/*.rs`), the layer under every fusion policy, with an adapter on each projection and with a norm
weight beyond the bound of `f16` (`block.rs`), the real-model goldens (`tests/model_goldens.rs`) and
the audio tower (`crates/voice/src/candle/audio_tower.rs`, one encoder layer without model files and
the golden tests with them). The attention ops count process wide with their own `calls()`.
`examples/kit_bench.rs ab` prints the count of every policy it compares.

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

## The decode loops of the voice and the rewrite engines

A greedy decode on a GPU runs one step ahead of the host: the token of a step is the `argmax` of its
logits (`device::argmax_last_dim`: one dispatch, the lowest index wins ties like MLX's `argmax`), it stays
in memory that the host shares, and the embedding lookup of the NEXT step reads it there, so that step
`t + 1` is encoded and committed before the host has seen token `t`. The host reads each token one step
late (`PendingVec` of the fork, whose documentation is the contract) and handles it (end of sequence,
repetition guard, cancellation, the callback) while the device runs the next step. What this promises
(`crates/voice/src/candle/decoder.rs`, `crates/rewrite/src/candle/ahead.rs`, their tests):

* **the same ids, bit for bit, as the sequential loop** that reads every token before it encodes the
  next step (the CPU, `CHIME_CANDLE_VOICE_PIPELINE=0`, `CHIME_CANDLE_REWRITE_AHEAD=0`): the step
  ahead consumes the very tensor that the host reads, and a token that is not the one a step consumed
  throws the step away;
* **the extra step is harmless**: when a decode ends (end of sequence, budget, repetition loop,
  cancellation) one step is on the device and nobody reads it; the length of the KV arena does not
  advance for it, and the tests run the arena filled with NaN beyond what was written;
* **cancellation** is looked at once per token: a flag raised inside the loop returns after the step in
  flight (about one step of the decoder: 1 ms for the 0.6B, 4 to 13 ms for the Pro, measured).

The products of one row (the decode step of a single sequence) are fused per model by the table of
`crates/voice/src/candle/one_row.rs` (the rule, the table and its evidence); the rewrite decoder has
its own composed layer and does not use them.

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
| `CHIME_CANDLE_FUSION`, `CHIME_CANDLE_FUSION_ROWS` | the fused block ops and the row counts they are used for (`src/ops/mod.rs`); `0` / `off` / `none`, or a list of `norm_linear`, `gate_up`, `residual`. The residual add is fused on a GPU with the neural accelerators when the variable is not set; when it is set its value decides on every GPU, accelerators or not: the residual is fused where the value names it (`residual`, `all`, `1`, `on`, empty) and nowhere else, for the audio tower as for the blocks. The list form takes `one_row` too (`all,one_row`: the products of one row of every block, the Pinyin engine's included, and of the voice decoders over their table) (read once) |
| `CHIME_CANDLE_ONE_ROW` | the products of one row that a voice decoder fuses (the decode step of a single sequence: 6 dispatches per layer instead of 12, 5 with the attention of the step in one dispatch too, `attention` of the list and `CHIME_CANDLE_FUSED_DECODE_ATTN`), replacing the choice of the engine for its model as a whole (`crates/voice/src/candle/one_row.rs` has the table, the rule and the evidence): `0` / `off`: the composed step; `1` / `all`: every product; `nax`: every product, the residual add of one row only on a GPU with the accelerators, like the products of more rows; a list of `norm_linear`, `gate_up`, `residual`, `head`, `attention`: only those products (a switch per product for A/B runs: a greedy decode that sits on a near tie moves with any of the fused products, see `ops::OneRowOps`) (read once). The rewrite decoder has its own composed layer and does not use them |
| `CHIME_CANDLE_REWRITE_AHEAD` | `0` / `off`: the rewrite decoder encodes the next step only after the host has read the token (the default launches it before, for a greedy decode: `crates/rewrite/src/candle/ahead.rs`) |
| `CHIME_CANDLE_VOICE_PIPELINE` | `0` / `off`: the voice decoder reads every token before it encodes the next step (the sequential loop; the default on a GPU encodes a step before it has read the token that the step before made) |
| `CHIME_CANDLE_QK_ROPE`, `CHIME_CANDLE_RAGGED_SDPA`, `CHIME_CANDLE_FUSED_ATTENTION` | `0`: the composed code instead of the fused attention ops |
| `CHIME_CANDLE_CPU_ATTENTION` | `fused` / `composed` (read once): force the fork's CPU attention kernel or the composed code for every CPU problem the kernel supports, for an A/B comparison; by default the kernel runs (it is faster than the composed code at every size on Apple silicon and on aarch64 Linux), except for 256 queries or more on any other CPU, which was not measured (`attn::cpu_composed_from`; `cpu_bench attn-large` is the gate that times the routes) |
| `CHIME_CANDLE_FUSED_DECODE_ATTN` | the decode step of a single sequence (one row of one token) takes the whole attention of a layer (q / k norm, rotation, cache write, attention) in ONE dispatch: 5 dispatches per layer of the voice decoder instead of 6, 1 instead of 7 for the rewrite decoder. `auto` (the default): the rewrite decoder (`f32`) on every GPU, the voice decoder (`f16`) on the GPUs with the neural accelerators only (its product replay moves one transcript of the 0.6B pack on the others), and only for a model whose entry of the table asks for it (the dispatch saves the same 2 to 3 us a layer in every model: 3.4 to 5.8 % of the 1.6 ms step of the 0.6B decoder, 1.7 to 3.0 % of the 3.1 to 3.3 ms step of the Pro decoder, kernel measurement; `crates/voice/src/candle/one_row.rs` has the A/B of the whole decoder and the table); `1` / `on` / `all` / `true`: every GPU and dtype (the conditions of the kernel are lifted, the table still names the models: `CHIME_CANDLE_ONE_ROW=...,attention` asks for it where the table does not); `0` / `off` / `false` / `none`: the two dispatches of the earlier versions. Never for a cache of 1,024 keys or more (the composed attention is faster), a beam step, a prefill, a verification pass, `bf16`, the CPU; the predicate and its reasons are `ops::fused_attention::decode_exclusion`. Needs `CHIME_CANDLE_QK_ROPE` on; the voice decoder asks for it where its table says (`attention` of `CHIME_CANDLE_ONE_ROW`: `0` leaves it off, as every other product of one row) (read once) |
| `CHIME_CANDLE_DEVICE` | `cpu` / `gpu`: the device of the Pinyin (neural) engine, per process (a developer knob) |
| `CHIME_TEST_DEVICES`, `CHIME_REQUIRE_AOT`, `CHIME_REQUIRE_FIXTURES` | test selection and strictness (see the tests) |
