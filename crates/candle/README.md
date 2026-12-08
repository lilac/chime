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

What it comes to on the real packs (`load_ms` of a fresh process, system shader cache warm, 9 interleaved
fresh processes of each of the two builds below, M5 Max, `with-bench-lock` acquired at a load of 5 on AC power,
the quiet gate NOT passed (the idle GPU's round trip read 250 to 290 us with no one else on it): INDICATIVE).
This tree loads the voice 0.6B pack in 68 ms (64 to 74), the voice Pro pack in 70 ms (67 to 74), the rewrite
model in 139 ms (with the LoRA 150 ms), the edit tagger in 68 ms and the Pinyin reranker in 100 ms. The build
that builds the tokenizer beside the weights (commit `f0dbac7` of `candle/o8`, taken out of this tree again
because it changes code that every backend runs, `engine.rs`, `edit_tagger.rs` and `model.rs`: `git revert
d270f47` brings it back for both backends, a decision of the maintainer) loads the same packs in 59, 64, 86
(94 with the LoRA), 66 and 102 ms: what this tree gives up is 6 to 9 ms of the voice load, 53 to 56 ms of the
rewrite load (the rewrite model is held up by its tokenizer, `ByteLevelBpe` of `chime-nn`: 70 to 145 ms for the
150k tokens of Qwen3) and 3 ms of the tagger's, and the MLX engines would load 30 to 60 % sooner with it (the
A/B of the load work, indicative). Before the load work (the loader that copied every tensor twice, on one
thread, ran forward passes at the end and read six tensors back per layer) the loads were 262, 591, 560 (609
with the LoRA), 136 and 161 ms, the quiet session of the load work, 7 interleaved processes, lock acquired at a
load of 13. `crates/voice/src/candle/asr.rs` has the conditions and the phases.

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
  engine loads; the fork reads `true`, `t`, `yes`, `y`, `1` as on and every other value, an empty one
  included, as off, and the policy leaves it at that). Every other GPU, and the CPU, run exactly as they
  did before: nothing is asked, and the numbers are bit for bit those of a process that forbids TF32
  (tested, in processes of their own: `CANDLE_METAL_DISABLE_NAX=1`). Where the accelerators fail to
  build (`CANDLE_METAL_NAX_FAIL_BUILD=1` simulates it) the engine asks, because nothing says it cannot,
  its first product that needs them falls back to the kernels of the other GPUs, and the process has no
  accelerators from then on (the fork's rule, the same for every engine).
* **What TF32 changes, and nothing else**: the quantized products of `f32` activations of four or more
  rows. The products of `f16` activations (the Pinyin reranker, the voice tower and decoder, which are
  in the same process in the app) take the accelerators with or without it and are **bit for bit** what
  they were; so are the `bf16` ones, the products of one to three rows, and the dense products (the
  accelerators' GEMM has no `f32` kernel). `tests/tf32_policy.rs` runs a set of products before and after
  the request of an f32 engine and hashes the results: exactly the `f32` quantized products of 4, 8,
  64 and 300 rows change.
* **A process that hosts all the engines** (the app) turns the switch on when the first f32 engine loads,
  for all of them, and that changes nothing for the others. The table of the dtypes of the engines on a GPU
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
  `CANDLE_METAL_DISABLE_NAX=1` runs of the same tests keep the tight bounds alive. The per-thread count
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
| `CHIME_CANDLE_FORK` | `on` / `off`: force `cfg(chime_fork)` (build time; the default reads `Cargo.lock`) |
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
| `CANDLE_METAL_ALLOW_TF32` | the fork's variable (`candle_metal_kernels::tf32_allowed`, read once), with the kit's rule for the f32 engines (`src/tf32.rs`, "TF32 on the neural accelerators" above). Not set: the rewrite model and the edit tagger ask for TF32 when they load on a GPU with the neural accelerators, and no other engine does. Set to anything it decides in both directions: `1` / `true` / `t` / `yes` / `y` has the `f32` products of four rows or more on the accelerators at TF32 from the start, any other value (`0`, `off`, empty) keeps them at the precision of `f32` and the engines do not ask. The products of `f16` activations are the same either way |
| `CHIME_TEST_DEVICES`, `CHIME_REQUIRE_AOT`, `CHIME_REQUIRE_FIXTURES` | test selection and strictness (see the tests) |
