# chime-candle: the candle kit of the portable engines

The tensor kit that the candle engines of Chime (`crates/neural`, `crates/voice`, `crates/rewrite`,
`src/candle/` in each) are built from: affine-quantized `Linear` and `Embedding`, KV arenas, norms,
RoPE, attention, multi-LoRA, the Qwen3 block, the fused ops of `src/ops/`. It is the analogue of
`crates/mlx` for the candle backend (CPU everywhere, Metal and Accelerate on Apple). The reasoning
is in the design of the port (`design/FINAL.md` of the port workspace), the Metal kernels and their
cold start in `warmup/README.md`. The hand-off documentation of the whole port (the backend seam, building and
testing, the policies, the results and the open decisions) is `docs/candle-backend.md`.

## The candle fork

The kit uses APIs that the crates.io release of candle (0.11.1) does not have: `candle_nn::affine`
(matrices in the MLX affine quantization), the ragged attention, `rope_rows`, `kv_append_rows`, the
neural-accelerator kernels of the M5, the ahead-of-time Metal libraries. They are in a fork of
candle that this repository **vendors**: `vendor/candle` holds the three crates that the kit consumes
(`candle-core`, `candle-nn`, `candle-metal-kernels`, 4.6 MB; `vendor/candle/PROVENANCE.md` names the
commit of the fork and lists the files that were ported from MLX), the root `Cargo.toml` patches
crates.io with relative paths into it (`[patch.crates-io]`) and excludes the directory from the Chime
workspace (the vendored crates inherit their manifests from the workspace of
`vendor/candle/Cargo.toml`), and the tracked `Cargo.lock` resolves the three crates as path packages
(no registry source, no path of a machine). A clean checkout therefore builds the candle backend with
no local setup, and so do the commands that turn every feature on or compile every target
(`--all-features` enables the `candle` features of the engine crates, `--all-targets` compiles the
integration tests and examples of this crate): `make lint` and `make test` of the MLX backend, the
`cargo test --workspace --all-features` of `release.yml`.

* The directory is third-party code (`.gitattributes` marks it as vendored and generated): it is
  generated, not edited. `tools/ci/vendor-fork.sh /path/to/candle-fork` replaces it with a copy of a
  clean checkout of the commit to vendor (the script refuses local changes, only reads the fork, and
  gives the same bytes for the same commit; `tools/ci/vendor-fork-test.sh` and
  `tools/ci/fork-config-test.sh` test the two scripts). Fork work is done in the fork, then the copy
  is replaced and `cargo update --workspace` refreshes `Cargo.lock` for what its manifests ask, in the
  same commit. **A lock that was not refreshed is noticed by `--locked` on the command line and by
  nothing else**: `cargo test --locked ...` stops with "cannot update the lock file ... because
  --locked was passed to prevent this" (cargo 1.100) before any test runs, whereas a plain `cargo
  test` (what `release.yml` and the `make` recipes run) resolves the workspace first and rewrites the
  lock silently (a developer then sees a modified `Cargo.lock` to commit, a CI run sees nothing), so
  no test can see it afterwards. Every cargo command of `.github/workflows/portable.yml` says
  `--locked` (`tests/build_gate.rs` pins that), and the jobs of that workflow that only go through
  `make` or a script start with `cargo update --workspace --locked`; `release.yml` and the recipes of
  the `Makefile` are the maintainer's and do not (`cargo test --locked --workspace --all-features` and
  `--locked` in the `cargo build`, `test` and `clippy` recipes would give them the same gate). What
  `tests/build_gate.rs` proves is that the gate fires: a scratch copy of the fork whose manifest has a
  dependency that the lock lacks is refused by `cargo update --workspace --offline --locked` (which
  reads the registry index of the cargo home and downloads nothing). A snapshot with other kernels
  also needs the warm-up manifests recorded again (`warmup/README.md`), and `NOTICE` has to name every
  file that names Apple Inc.
  (what the fork ported from MLX): `tests/vendored_fork.rs` fails with the file's name when it does
  not, and it pins the licence files, the list in `PROVENANCE.md` and the copyright line of each
  licence block of `NOTICE` (candle, MLX with the years of the headers of the copy, the YaRN and
  ggml code that candle ports).
* A checkout that works on the fork itself points at its clone instead of the vendored copy; the
  `[patch.crates-io]` of the untracked `.cargo/config.local.toml` takes precedence over the one of
  the root manifest (`tests/build_gate.rs` proves it with the same table given on the command line).
  It names all three crates: they depend on each other by path, so they come from one checkout, and
  cargo refuses a mixture:

  ```sh
  tools/ci/fork-config.sh /path/to/candle-fork     # writes .cargo/config.local.toml
  tools/ci/fork-config.sh --check                  # which fork does cargo consume? (vendored / external)
  rm .cargo/config.local.toml                      # back to the vendored copy
  ```

  That file names a path of the machine and is **not tracked** (`.gitignore`); `.cargo/config.toml`,
  which is tracked and has the settings of every build (`[env]`), includes it when it exists. The
  lock names no path (path packages carry none), so it stays as committed while the clone has the
  dependencies of the vendored copy; a clone that has others makes cargo rewrite it, and that
  rewritten lock is not to be committed (`git checkout Cargo.lock`).
* The default (MLX) build does not need the kit: `cargo build -p chime-cli` and `-p chime-ffi` do not
  have it in their graph (`tools/ci/graph-guard.sh`), the commands that cover the whole workspace
  (`cargo clippy --workspace --lib --bins`, `cargo test --workspace --lib`) compile it as one more
  member crate. One difference to know: a **release** build of the whole workspace (`cargo build
  --release --workspace`) now compiles the kit in the release profile, whose build script wants the
  Metal compiler (below, `CHIME_CANDLE_AOT`): on a Mac without Xcode's Metal toolchain it stops with the
  steps to take, and `CHIME_CANDLE_AOT=off` builds it anyway.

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
assembles where it is inlined into its `fp16` functions. A clean checkout has no such setting (it is
not in the tracked configuration: it would make every debug build of every developer optimize the
dependencies of the candle backend), so a build on arm64 Linux needs it, or `--release`:
`tools/ci/fork-config.sh` writes `[profile.dev.package."*"] opt-level = 3` into
`.cargo/config.local.toml` when it points a checkout at a clone of the fork (and because the CPU
kernels of candle are far too slow unoptimized for the kit's tests), and `tools/ci/fork-config.sh
--optimize-dependencies` writes that file with the setting alone and no patch, which is what the
arm64 Linux job of `.github/workflows/portable.yml` runs.

The fused ops of `src/ops/` fall back to the composed code and give the same numbers up to rounding,
so a test of the results cannot tell that a block, a hook or an op has stopped reaching its kernel
(and the speed that the kernel exists for goes with it). `chime_candle::ops::fused_calls()` counts,
per thread, the fused kernels that the four block ops ran; the tests assert on it: each op on its own
(`ops/*.rs`), the layer under every fusion policy, with an adapter on each projection and with a norm
weight beyond the bound of `f16` (`block.rs`), the real-model goldens (`tests/model_goldens.rs`) and
the audio tower (`crates/voice/src/candle/audio_tower.rs`, one encoder layer without model files and
the golden tests with them). The attention ops count process wide with their own `calls()`.
`examples/kit_bench.rs ab` prints the count of every policy it compares.

What the loader does for an engine is bit for bit invisible in its results (reads on several threads,
the QKV and gate/up projections fused while they are read, the bounds of the norm check computed from
the bytes), so the tests pin it by what the load leaves behind: `chime_candle::ops::norm_readbacks()`
counts the tensors that the norm check read back from the device (a load that uses its bounds reads none),
and the load profile (`CHIME_CANDLE_LOAD_PROFILE=1`, read back with `chime_candle::profile::parse_tables`
from the stderr of a child process) has a `read` phase on the `chime-candle-load-*` threads, a `bounds`
phase and no `fuse` phase (the rewrite engine's has no `bounds` phase: its layer has no fused norm
product to guard). A hostile file is an `Err`, never a hang and never unbounded memory (a layer count of
10^9 or `usize::MAX` in a configuration file, for instance): the tests of that contract run the load in a
child process that `chime_candle::hostile` kills past a memory cap or a time limit, so that they cannot
take the machine down when the code they test is wrong. Both modules are hidden from the documentation:
they are test support that the engine crates, which forbid unsafe code and are another crate, share.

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

What it comes to on the real packs (`load_ms` of a fresh process, system shader cache warm, M5 Max on AC power). This
tree builds the tokenizer beside the weights; the build before it (`candle/docs`) built it before the weights were read.
The two ran as interleaved fresh processes (a pair is one process of each, the order flipped from pair to pair, one
unmeasured run of each first): 72 to 156 pairs per row of the table, from seven sessions (five of them with two drivers,
one that loads in a fresh process and one that builds the tokenizer once before the load; a session with one driver is
a cell, 8 to 12 cells per row), every session one hold of `with-bench-lock` at a load of 3.9 to 7.6, AC power, power
mode 0, with the quiet gate of the final benchmark (GPU round trip p50 <= 300 us, spin ratio <= 1.3: 102 to 272 us)
passed at its start and after every lane; the load of the machine was 3 to 26 while they ran, and no run failed:
INDICATIVE, a sanity check and not a result. The table gives what the thread saves in one load, the median over all the
pairs of the load before minus the load of this tree, with the lowest and the highest median of a cell in brackets, and
the load of this tree (the lowest and the highest median of a cell; the loads themselves move a lot from one session to
the next with the state of the machine, the MLX tagger's from 73 to 142 ms):

| engine | candle: saved | candle: load of this tree | MLX: saved | MLX: load of this tree |
|---|---|---|---|---|
| voice 0.6B | 2.8 ms (-0.3 to 5.7) | 52 to 69 ms | 17 ms (5 to 26) | 61 to 107 ms |
| voice Pro | 6.5 ms (4.5 to 8.9) | 61 to 77 ms | 15 ms (5 to 31) | 72 to 108 ms |
| rewrite model | 56 ms (45 to 72) | 90 to 110 ms | 100 ms (72 to 119) | 95 to 110 ms |
| rewrite model with the LoRA | 61 ms (55 to 70) | 95 to 118 ms | 102 ms (72 to 120) | 97 to 126 ms |
| edit tagger | 2.8 ms (-5.8 to 9.8) | 49 to 71 ms | 19 ms (5 to 33) | 73 to 142 ms |

How far to trust it. The thread can hide the time of the tokenizer and no more: built alone as the first thing of a fresh
process, the voice and tagger tokenizers take 15 to 27 ms (the median of a cell; single processes 15 to 45 ms) and the
rewrite model's 85 ms (72 to 114), 125 ms (117 to 156) with the `serde_json::Value` of the whole `tokenizer.json` that the
typed read of `added_tokens` replaced. On the MLX engines the voice, Pro and tagger loads came out 15 to 19 % shorter at
the median of all pairs, and the sessions fall into two groups whose difference this work could not explain: four
sessions with 22 to 24 ms (20 to 23 %) at the median of their pairs and 15 to 33 ms in their cells, about all that the
thread can hide, and three with 7 to 9 ms (7 to 9 %) and 5 to 16 ms (same sources, same driver code, the quiet gate
passed in all; a test with 8 and with 24 busy processes on the machine, and one without the pause between two
processes, left the saving of the MLX voice 0.6B and tagger loads at 19 to 38 ms). Read these rows as "about 7 to 24
ms", not as a figure. On the candle engines the voice loads gain 0 to 9 ms (2.8 ms of the 0.6B pack and 6.5 ms of the
Pro pack at the median) and the tagger's 2.8 ms at the median, -6 to 10 ms in the cells: the 0.6B pack's and the
tagger's are as large as the noise of one session. (The first call of a candle load, `CandleBackend::configure`, starts
the creation of the GPU on a thread before the tokenizer is built, so that the sequential build probably has most of the
tokenizer overlapped with it already: not tested.) The rewrite model gains the most because its tokenizer is the longest
part of its load: about half of the MLX load and a third of the candle load, of which 40 ms are the typed read of
`added_tokens` (the tokenizer 125 ms against 85 ms) and the rest is the thread. The Pinyin reranker builds no tokenizer
that way and its load is as it was. Before the load work (the loader that copied every tensor twice, on one thread, ran
forward passes at the end and read six tensors back per layer) the loads were 262, 591, 560 (609 with the LoRA), 136
and 161 ms, the quiet session of the load work, 7 interleaved processes, lock acquired at a load of 13.
`crates/voice/src/candle/asr.rs` has the conditions and the phases.

**The one change of this work that is not in a candle module** is the tokenizer thread: the commit
`perf(voice,rewrite): build the tokenizer while the backend loads the weights ...` (f0dbac7 of `candle/o8`), which
`d270f47` took out of this branch to keep the MLX path as it was and which `feat(voice,rewrite): build the tokenizer
while the backend loads the weights, for both backends` put back (a decision of the maintainer, 2026-12-08), in code
that every backend runs: `AsrEngine::load_from_dir` (`crates/voice/src/engine.rs`), `EditTagger::load_from_dir`
(`crates/voice/src/edit_tagger.rs`) and `Qwen3RewriteModel::load` (`crates/rewrite/src/model.rs`) build their
tokenizer on a scoped thread while the backend loads its weights (a load ends when the later of the two is done), and
the rewrite tokenizer takes the 26 `added_tokens` of `tokenizer.json` from a struct with that one field instead of a
`serde_json::Value` of the whole 11 MB file (the same entries as the value gives, on the `tokenizer.json` of the
rewrite packs here, which are three copies of one file, and on the test of odd documents). `crates/mlx`, `apps`,
`crates/core` and `crates/ffi` are as they were (the change touches none of them; the Makefile and the manifests of
the three engine crates differ from the earlier tree for the vendored fork, which is another change, and `make -n` of
every target is still `main`'s text for the MLX backend), and the output of the MLX engines is what it was: the gates
of `design/FINAL.md` 6.2 on this tree have the Route-A candidates byte-identical to
`golden/product` (3,194 queries), `ab_voice` (0.6B, Pro, Pro with the acoustic LoRA), `ab_tagger` and `ab_rewrite`
(with and without the LoRA) identical to the output of the shipped engine, the replays of the real-engine dumps (asr,
deliver, streaming, tagger, rewrite, sampler) without a mismatch, `cargo test --workspace --all-features` (the line of
`release.yml`) with no failure, both clippy forms, the graph guard (20 rows), `make -n` (78 comparisons against the
Makefile of `main`) and the 55 symbols of the C interface unchanged. Eight tests on the mock backends
(`load_reports_the_error_of_...`, `load_returns_the_tagger_...`) say which error a load reports when the tokenizer and
the backend both fail (the error of the tokenizer, as when it was built first) and when only the backend fails (its
own); the tagger's also say that a tokenizer that does not load is an error whatever the network does and that with
both loaded the tagger is complete. They pass on the sequential loaders too, and a loader that reports the error of
the backend first fails one of them in each of the three engines. A build that has to keep the load of the MLX engines
exactly as it was reverts that commit: the tokenizer is then built before the weights are read, and its time is added
to the loads (the table above: for the candle engines 2.8 to 6.5 ms of the voice loads and 2.8 ms of the tagger's, whose
tokenizers take 15 to 27 ms built alone, 56 to 61 ms of the rewrite model's, whose tokenizer takes 125 ms built alone; for
the MLX engines 15 to 19 ms of the voice, Pro and tagger loads at the median, 5 to 33 ms in a single cell, and about
100 ms of the rewrite model's). The load profile (`CHIME_CANDLE_LOAD_PROFILE=1`) has no row for the tokenizer, which is
built in code that no backend owns: its `voice load` row is the backend's load alone.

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
its own composed layer and does not use them. The table fuses the residual add of one row on EVERY
GPU, which is a waiver: the replay that supports it ran on an M5 with the accelerators off, which
does not change the kernel of one row, and no M1 to M4 has run it (`ops::OneRowOps::residual_everywhere`
says what it rests on; `CHIME_CANDLE_ONE_ROW=nax` gives the conservative behaviour back, at 7 to 9 % of
the 0.6B step on a GPU without the accelerators).

## TF32 on the neural accelerators: the f32 engines

The two engines that compute in `f32` on a GPU, the rewrite model and the edit tagger, run their
products of four or more rows on the neural accelerators of the M5 at the precision of TF32 (both
operands cut off at 10 bits of mantissa, `f32` accumulation: the results are 0.9993 times the exact
ones on average and 7.5e-4 of their size away; against an exact product of the same 4-bit matrix the
error is about 2e-7 of the largest value at the precision of `f32` and about 4e-4 with TF32, at a
slope of 0.9996 on the exact result, `tests/tf32_policy.rs`). It is a decision of the maintainer (2026-12-08) taken on the calibration
sessions of the benchmark (`docs/candle-backend.md` 6.5: the rewrite model's first token and the
tagger's call are the two places where the `f32` engines were slower than the shipped MLX engine, and
every gate passes with it). The policy is **one module, `src/tf32.rs`**, and it is this:

* `tf32::allow_for(engine, device, dtype)` is called by the function that loads each f32 engine
  (`CandleChatLm::load_on`, `CandleTaggerNet::load_on`), and nowhere else; it turns the fork's
  switch on (`candle_nn::affine::set_allow_tf32(Some(true))`, process-wide, never withdrawn) if and only
  if the engine computes in `f32` on a GPU (`tf32::F32_ENGINES`, the rows of `tf32::Engine::gpu_activations`
  with `f32`) **and** it loads with `f32` (the `bf16` and `f16` backbones that the tests of the tagger
  load never ask) **and** the device has the accelerators (`ops::has_accelerators`: a GPU of generation
  17 or later on macOS 26.2 or later, not switched off by `CANDLE_METAL_DISABLE_NAX`, and their kernels
  did not fail to build) **and** `CANDLE_METAL_ALLOW_TF32` is not set. An explicit value wins in both
  directions (`0` keeps the `f32` engines at the precision of `f32` on the M5, `1` has it on before any
  engine loads). **The fork reads only `true`, `t`, `yes`, `y` and `1`, in lower case, as on**; every
  other value, `TRUE`, `True`, `on` and an empty one included, is off, and the policy leaves it at that
  (any set value counts as explicit): a user who writes `CANDLE_METAL_ALLOW_TF32=TRUE` gets TF32 off,
  without a message. Every other GPU, and the CPU, run exactly as they did before: nothing is asked, and
  the numbers are bit for bit those of a process that forbids TF32 (tested, in processes of their own:
  `CANDLE_METAL_DISABLE_NAX=1`). Where the accelerators fail to build (`CANDLE_METAL_NAX_FAIL_BUILD=1`
  simulates it) the engine asks, because nothing says it cannot, its first product that needs them
  falls back to the kernels of the other GPUs, and the process has no accelerators from then on (the
  fork's rule, the same for every engine). That is **not bit for bit what the build before the policy
  did** for the edit tagger: it never tried the accelerators with `f32`, so it kept the fused residual
  add of the other GPUs, and the composed one takes its place once the failure is known; the tensors
  differ in the last bits of `f32` (the hidden states by at most 5.5e-7 of their rms, the pointer logits by
  at most 3.8e-3 on values of rms about 64; the decisions of 629 drafts are the same, and a test pins
  that the fallback stays at the precision of `f32`, 2e-5 of the rms). The rewrite model is bit for bit
  the same in that mode.
* **When the request is made**: the call is the first thing that the two loading functions do (after they
  open their profile scope), before the engine prewarms its pipelines, reads its weights or runs the
  warm-up pass (`CHIME_CANDLE_WARMUP=1`:
  the rewrite model's forward pass at the end of its load), so that the pass already computes at TF32.
  A load that fails afterwards has asked all the same: the request is not withdrawn (a switch of the
  process, which other threads may have used meanwhile; no product runs `f32` on the accelerators but
  these two engines, so a failed load changes nothing that a later load would not change). Tests pin
  the order (the pipelines that a load with the warm-up pass creates, a scan of the two functions) and
  the failed load twice over: the count of requests of the calling thread, and **the switch itself**, in
  a process of its own, after loads that fail at four places of the rewrite model's loader (a size of
  zero in the configuration, no weights, a weights file that is not one, an embedding of another size
  than the configuration's) and at three of the tagger's (no pack, a file that is not a pack, a pack
  without a tensor of its heads): `tf32::in_force` is still true after each (a loader that withdrew the
  request with `set_allow_tf32(None)` at one of these places passes the count and fails these; a
  withdrawal at another error path of the loaders, a missing layer tensor, the head of the language
  model or the class count of the tagger's head, is not pinned).
* **What TF32 changes, and nothing else**: the quantized products of `f32` activations of four or more
  rows. The products of `f16` activations (the Pinyin reranker, the voice tower and decoder) take the
  accelerators with or without it and are **bit for bit** what they were; so are the `bf16` ones, the
  products of one to three rows, and the dense products (the accelerators' GEMM has no `f32` kernel).
  `tests/tf32_policy.rs` runs a set of products before and after the request of an f32 engine and
  hashes the results: exactly the `f32` quantized products of 4, 8, 64 and 300 rows change.
* **What it does to a decision**: it moves the ones that are within a rounding of a tie, which is not
  "nothing". On the samples of the tests of the engines no decision moved: the greedy tokens of the 10
  dumped rewrite prompts (the closest step of their `f32` decodes has a margin of 0.11) and the decisions
  of the tagger on 629 drafts (12 dumped, 17 of `ab_tagger`, 600 synthetic). The independent review of
  the change took wider samples (2026-12-09, scratch tests that are not in the tree): 66 varied
  prompts of about 100 to 1,833 tokens with and without the `LoRA`, 132 greedy decodes of up to 96 tokens,
  **2 of them changed a token** under TF32 (at step 20, where the two largest `f32` logits are 0.016
  apart, and at step 8, 0.0013 apart; the `f32` decodes have 27 steps with a margin below 0.1; the
  prefill logits move by 1.2e-3 of their rms at the median, 6.5e-3 at the worst); the tagger decided the
  same on 3,029 short drafts and differed on 1 of 220 long ones (a comma that the `f32` run keeps and
  the TF32 run drops). So 2 of 132 rewrite decodes (1.5 %) of such a sample took another path at a
  near tie, and `tf32_against_f32_on_the_real_packs` / `tf32_against_f32_on_the_real_pack` (ignored
  tests of the two engines) print the numbers of the dumped prompts and drafts again.
* **A process that hosts several engines** turns the switch on when the first f32 engine loads, for all
  of them, and that changes nothing for the others. The macOS app runs three processes and none hosts all
  four engines: the Pinyin reranker is in the IME daemon, the voice engine with its edit tagger in `Chime
  --voice-worker`, the rewrite model in `Chime --rewrite-worker` (`macos/Sources/ChimeIME/main.swift`;
  `chime_voice_inprocess_*` is the iOS app's entry, which links no candle engine). **The voice worker is
  the one process of the product that mixes the dtypes**: `f16` tower and decoder, `f32` tagger; the load
  of the tagger turns TF32 on there and the `f16` engines go on computing as they did (`tests/tf32_policy.rs`
  shows their products bit for bit). The CLI built with the candle feature and the test binaries do host
  several engines. The table of the dtypes of the engines on a GPU
  (`tf32::Engine::gpu_activations`: Pinyin `f16`, voice `f16`, edit tagger `f32`, rewrite `f32`) is
  pinned by a test in each engine's crate (the dtype that the engine computes in, against the row of the
  table: a change fails it and sends its author to `src/tf32.rs`), the packs of `tests/aot_coverage.rs`
  agree with it, and a scan of the sources (`tests/tf32_policy.rs`) fails when the fork's switch is called
  outside `src/tf32.rs` or when a call of `allow_for` appears that is not the one of the rewrite model or
  of the tagger. An engine that would run `f32` products on the accelerators in such a process runs them
  at TF32 as soon as one f32 engine has loaded: adding one is a decision for `F32_ENGINES`.
* **Test binaries run their tests in threads of one process**: a test that loads an f32 engine on a GPU
  with the accelerators turns the switch on for the tests that run after it and next to it. The tests of
  the kit load no engine (`tests/tf32_off.rs` says that the kit alone leaves `f32` at its precision), and
  the tests of the engines that compare an `f32` product on a GPU with a reference use the tolerance of
  TF32 where `tf32::may_apply(device)` is true (the device has the accelerators and the environment does
  not forbid TF32) and the tolerance of `f32` where it is not: `CANDLE_METAL_ALLOW_TF32=0` and
  `CANDLE_METAL_DISABLE_NAX=1` runs of the same tests keep the tight bounds alive, which two kinds of
  test pin. `tests/tf32_policy.rs` asks `may_apply` in a process of its own for every value of the
  variable (unset, `0`, the empty value, `1`, `true`, `TRUE`, ...) with and without the accelerators,
  before and after the request of an engine, against a table written out in the test, and a smaller
  unit test of `src/tf32.rs` does the same for six values (on a Mac with the accelerators a
  `may_apply` that ignored the environment, or that said what `in_force` says, fails them in every
  lane); and the rewrite model and the tagger each have a test
  (`the_tight_bound_is_selected_where_tf32_cannot_apply`)
  that reads the environment of its own lane and fails when the bound its comparisons use is not the tight
  one wherever TF32 cannot apply (the CPU in every lane, and a dense pack for the rewrite model; a GPU in a
  lane with `CANDLE_METAL_ALLOW_TF32=0` or `CANDLE_METAL_DISABLE_NAX=1`). The per-thread count
  `tf32::requested_here(engine)` is what the tests of the loads assert on (the switch itself is shared).
* **Warm-up and ahead-of-time libraries**: the pipelines of the accelerators' kernels for `f32` products
  are in the `[nax]` part of `warmup/rewrite_lm.txt` and `warmup/edit_tagger.txt`, and their libraries
  (`4:64:f32:bf16`, `4:64:f32`, `CANDLE_METAL_AOT_AFFINE`) are in the second table of the build
  (`tests/aot_coverage.rs` fails when they are not).

A pack for a new f32 engine, or a change of the dtype of one of the engines, goes through `src/tf32.rs`
first: the table, `F32_ENGINES`, the call in the loader of the engine, and the tolerances of its tests.

## Shipping a new pack

A pack that ships with the app is checked against the kit before the release. Most of it is a test
that fails by itself; one step is a replay that somebody has to run, because no test can see what
it is for (`$CHIME_PORT` is the port workspace, which has the oracle, the goldens, the models and
the clips):

* **formats**: `cargo test -p chime-candle --test aot_coverage` (with `CHIME_MODELS` pointing at the
  pack) fails when the pack needs a quantization format that `CANDLE_METAL_AOT_AFFINE` does not
  compile ahead of time (`warmup/README.md`, "What the packs need");
* **numerics**: the golden gates of the engine, against the dumps of the real MLX engine for the SAME
  pack (`CHIME_REQUIRE_FIXTURES=1`; the dumps are made by the oracle, `oracle/voice/regen_all.sh`);
* **warm-up**: the manifests are complete for the pack when a run that was not used for recording
  creates no pipeline outside them (`warmup/README.md`, "Recording");
* **the products of one row of a voice pack**, by replay (below).

### A voice pack with the hidden size of an entry of the table

The table of `crates/voice/src/candle/one_row.rs` is keyed by the hidden size of the text decoder
alone (1024: the 0.6B set, 2048: the gate/up product, any other size: none), so that a pack that
ships can never be left without its entry by a change of its bit widths. The price is that a pack
with the SAME hidden size and other weights or other bit widths takes the entry of the shipped one
without asking, and the entry was validated as a set on the shipped weights: the near ties of a
greedy decode move with the exact set of the fused products and with the exact weights. Such a pack
is **replayed before it ships**: the real worker loop (Pass 1, VAD trim, edit tagger, Pass 2,
finalization) over the 14 clips of the dumps in the three output styles (42 transcripts), on the
candle engine, in the three modes of a GPU, against the transcripts of the real MLX engine for the
same pack:

```sh
PACK=<the pack directory> TAG=<0.6b | pro | pro-lora | the tag of the new pack>
D=$CHIME_PORT/oracle/voice/worker_driver.py

# 1. the reference: the real Rust-MLX engine over the pack (once per pack; `WITH_PRODUCT=1
#    $CHIME_PORT/oracle/voice/regen_all.sh` makes them for the three shipped ones)
( source $CHIME_PORT/bin/mlx-env.sh oracle-voice
  $CHIME_PORT/venv/bin/python $D product --model-dir $PACK --tag $TAG --out ref/product_$TAG.json )

# 2. the candle worker: the stdio worker of the voice crate over the candle backend, from a throwaway
#    example (the crate has none: do not commit it), put where the driver looks for its worker
mkdir crates/voice/examples && cat > crates/voice/examples/candle_worker.rs <<'EOF'
use std::time::Duration;
fn main() {
    if let Err(e) = chime_voice::run_stdio_worker_with::<chime_candle::CandleBackend>(Duration::from_secs(300)) {
        eprintln!("candle worker failed: {e}");
        std::process::exit(1);
    }
}
EOF
cargo build --release -p chime-voice --example candle_worker --no-default-features --features candle
rm -r crates/voice/examples
mkdir -p $W/release && cp ${CARGO_TARGET_DIR:-target}/release/examples/candle_worker $W/release/voice-oracle   # W: any directory

# 3. the replay with the accelerators (the default), without them and with their kernels failing to
#    build (what every other Mac does)
for mode in on: off:CANDLE_METAL_DISABLE_NAX=1 fail:CANDLE_METAL_NAX_FAIL_BUILD=1; do
  env ${mode#*:} CARGO_TARGET_DIR=$W \
    $CHIME_PORT/venv/bin/python $D product --model-dir $PACK --tag $TAG --out out/$TAG.${mode%%:*}.json
done

# 4. compare, field by field (the stage trace without its timings)
cat > compare.py <<'EOF'
import json, sys
FIELDS = ["final_text", "noop", "replace_prev", "pass1_draft", "pass2_raw", "rag_terms", "model_version"]
strip = lambda t: {k: strip(v) for k, v in t.items() if k != "infer_us"} if isinstance(t, dict) else t
ref, new = (json.load(open(p)) for p in sys.argv[1:3])
bad = 0
for clip, styles in ref["clips"].items():
    for style, r in styles.items():
        c = new["clips"].get(clip, {}).get(style, {})
        diff = [f for f in FIELDS if c.get(f) != r.get(f)]
        diff += ["stage_trace"] if strip(c.get("stage_trace")) != strip(r.get("stage_trace")) else []
        if diff or c.get("error"):
            bad += 1
            print("DIFF", clip, style, diff)
print("42 of 42 equal" if not bad else f"{bad} transcripts differ")
sys.exit(1 if bad else 0)
EOF
for m in on off fail; do python3 compare.py ref/product_$TAG.json out/$TAG.$m.json; done
```

All 42 must be equal with the accelerators. Without them a transcript may move for a reason that is
not a fusion: the control with `CHIME_CANDLE_ONE_ROW=none` (the composed step) says so (the Pro pack
with its acoustic adapter keeps 39 of 42 there, `zh_tech_01`, with or without the fused products). A
transcript that only the fused set moves means that the entry has to change (`one_row.rs`: take the
product out of the set, or make it opt-in, and measure what is left with `bench_one_row_products`
under `with-bench-lock`), or that the pack has to get a hidden size that the table does not know
(which gets none), before the pack ships and not after.

## Environment variables of the kit

| variable | meaning |
|---|---|
| `CHIME_CANDLE_AOT` | `require` / `off`: the build check for the Metal compiler (release builds check by default) |
| `CHIME_CANDLE_PREWARM` | `0`: no warm-up of the Metal pipelines when an engine loads |
| `CHIME_CANDLE_LOAD_PROFILE` | set, and not empty, `0`, `off`, `false` or `no` (case and surrounding spaces ignored; read once; `src/profile.rs`, `enabled`): every engine prints the table of the phases of its load to stderr when it is loaded |
| `CHIME_CANDLE_LOAD_THREADS` | the threads that read a model file (default: the cores, at most 8; `1`: the calling thread alone) |
| `CHIME_CANDLE_WARMUP` | `1`: the voice and the rewrite engine run forward passes on silence at the end of their load (off by default: see `src/device.rs`, `forward_warmup_requested`; the first request after a load is as fast without them only while the system's shader cache is warm, with a cold one it pays 0.15 to 0.5 s for the pipelines that the prewarm threads have not finished) |
| `CHIME_CANDLE_PIPELINE_CACHE_DIR` | where the file of compiled GPU code goes (default: `~/Library/Caches/candle-metal`; cargo-started processes of this repository use `target/candle-metal`). A directory that cannot be used (read-only, sandboxed, not a directory) is no error and nothing is printed: the pipelines are compiled as usual; `CANDLE_METAL_LOG_COMPILE=1` says why there is no file |
| `CHIME_CANDLE_VOICE_CACHE_CAP_MB` | MiB of idle GPU buffers that the voice engine keeps after a dictation (default 1024, `0`: none; `crates/voice/src/candle/asr.rs` has the measurements) |
| `CHIME_CANDLE_FUSION`, `CHIME_CANDLE_FUSION_ROWS` | the fused block ops and the row counts they are used for (`src/ops/mod.rs`); `0` / `off` / `none`, or a list of `norm_linear`, `gate_up`, `residual`. The residual add is fused on a GPU with the neural accelerators when the variable is not set; when it is set its value decides on every GPU, accelerators or not: the residual is fused where the value names it (`residual`, `all`, `1`, `on`, empty) and nowhere else, for the audio tower as for the blocks. The list form takes `one_row` too (`all,one_row`: the products of one row of every block, the Pinyin engine's included, and of the voice decoders over their table) (read once) |
| `CHIME_CANDLE_ONE_ROW` | the products of one row that a voice decoder fuses (the decode step of a single sequence: 6 dispatches per layer instead of 12, 5 with the attention of the step in one dispatch too, `attention` of the list and `CHIME_CANDLE_FUSED_DECODE_ATTN`), replacing the choice of the engine for its model as a whole (`crates/voice/src/candle/one_row.rs` has the table, the rule and the evidence): `0` / `off`: the composed step; `1` / `all`: every product; `nax`: every product, the residual add of one row only on a GPU with the accelerators, like the products of more rows; a list of `norm_linear`, `gate_up`, `residual`, `head`, `attention`: only those products (a switch per product for A/B runs: a greedy decode that sits on a near tie moves with any of the fused products, see `ops::OneRowOps`) (read once). The rewrite decoder has its own composed layer and does not use them |
| `CHIME_CANDLE_REWRITE_AHEAD` | `0` / `off`: the rewrite decoder encodes the next step only after the host has read the token (the default launches it before, for a greedy decode: `crates/rewrite/src/candle/ahead.rs`) |
| `CHIME_CANDLE_VOICE_PIPELINE` | `0` / `off`: the voice decoder reads every token before it encodes the next step (the sequential loop; the default on a GPU encodes a step before it has read the token that the step before made) |
| `CHIME_CANDLE_QK_ROPE`, `CHIME_CANDLE_RAGGED_SDPA`, `CHIME_CANDLE_FUSED_ATTENTION` | `0`: the composed code instead of the fused attention ops |
| `CHIME_CANDLE_CPU_ATTENTION` | `fused` / `composed` (read once): force the fork's CPU attention kernel or the composed code for every CPU problem the kernel supports, for an A/B comparison; by default the kernel runs (it is faster than the composed code at every size on Apple silicon and on aarch64 Linux), except for 256 queries or more on any other CPU, which was not measured (`attn::cpu_composed_from`; `cpu_bench attn-large` is the gate that times the routes) |
| `CHIME_CANDLE_FUSED_DECODE_ATTN` | the decode step of a single sequence (one row of one token) takes the whole attention of a layer (q / k norm, rotation, cache write, attention) in ONE dispatch: 5 dispatches per layer of the voice decoder instead of 6, 1 instead of 7 for the rewrite decoder. `auto` (the default): the rewrite decoder (`f32`) on every GPU, the voice decoder (`f16`) on the GPUs with the neural accelerators only (its product replay moves one transcript of the 0.6B pack on the others), and only for a model whose entry of the table asks for it (the dispatch saves the same 2 to 3 us a layer in every model: 3.4 to 5.8 % of the 1.6 ms step of the 0.6B decoder, 1.7 to 3.0 % of the 3.1 to 3.3 ms step of the Pro decoder, kernel measurement; `crates/voice/src/candle/one_row.rs` has the A/B of the whole decoder and the table); `1` / `on` / `all` / `true`: every GPU and dtype (the conditions of the kernel are lifted, the table still names the models: `CHIME_CANDLE_ONE_ROW=...,attention` asks for it where the table does not); `0` / `off` / `false` / `none`: the two dispatches of the earlier versions. Never for a cache of 1,024 keys or more (the composed attention is faster), a beam step, a prefill, a verification pass, `bf16`, the CPU; the predicate and its reasons are `ops::fused_attention::decode_exclusion`. Needs `CHIME_CANDLE_QK_ROPE` on; the voice decoder asks for it where its table says (`attention` of `CHIME_CANDLE_ONE_ROW`: `0` leaves it off, as every other product of one row) (read once) |
| `CHIME_CANDLE_DEVICE` | `cpu` / `gpu`: the device of the Pinyin (neural) engine, per process (a developer knob) |
| `CANDLE_METAL_ALLOW_TF32` | the fork's variable (`candle_metal_kernels::tf32_allowed`, read once), with the kit's rule for the f32 engines (`src/tf32.rs`, "TF32 on the neural accelerators" above). Not set: the rewrite model and the edit tagger ask for TF32 when they load on a GPU with the neural accelerators, and no other engine does. Set to anything it decides in both directions: `1` / `true` / `t` / `yes` / `y` (lower case only) has the `f32` products of four rows or more on the accelerators at TF32 from the start, any other value (`0`, `off`, empty, and also `TRUE`, `True`, `on`: the fork's reader is case sensitive) keeps them at the precision of `f32` and the engines do not ask. The products of `f16` activations are the same either way |
| `CHIME_TEST_DEVICES`, `CHIME_REQUIRE_AOT`, `CHIME_REQUIRE_FIXTURES` | test selection and strictness (see the tests) |
