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

## Environment variables of the kit

| variable | meaning |
|---|---|
| `CHIME_CANDLE_FORK` | `on` / `off`: force `cfg(chime_fork)` (build time; the default reads `Cargo.lock`) |
| `CHIME_CANDLE_AOT` | `require` / `off`: the build check for the Metal compiler (release builds check by default) |
| `CHIME_CANDLE_PREWARM` | `0`: no warm-up of the Metal pipelines when an engine loads |
| `CHIME_CANDLE_PIPELINE_CACHE_DIR` | where the file of compiled GPU code goes (default: `~/Library/Caches/candle-metal`; cargo-started processes of this repository use `target/candle-metal`) |
| `CHIME_CANDLE_VOICE_CACHE_CAP_MB` | MiB of idle GPU buffers that the voice engine keeps after a dictation (default 1024, `0`: none; `crates/voice/src/candle/asr.rs` has the measurements) |
| `CHIME_CANDLE_FUSION`, `CHIME_CANDLE_FUSION_ROWS` | the fused block ops and the row counts they are used for (`src/ops/mod.rs`); the residual add is fused only on a GPU with the neural accelerators, unless `CHIME_CANDLE_FUSION` is set (any value: the fusions it names run on every GPU); the list form takes `one_row` too (`all,one_row`: the products of one row of every block, the Pinyin engine's included) |
| `CHIME_CANDLE_ONE_ROW` | the voice and the rewrite decoder fuse the products of one row (the decode step of a single sequence: 6 dispatches per layer instead of 12, 5 with the attention of the step in one dispatch, `CHIME_CANDLE_FUSED_DECODE_ATTN`); `0` / `off`: the composed step; `nax`: the residual add of one row only on a GPU with the accelerators, like the products of more rows; a list of `norm_linear`, `gate_up`, `residual`, `head`: only those products (a switch per product for A/B runs: a greedy decode that sits on a near tie moves with any of the fused products, see `ops::OneRowOps`) (read once) |
| `CHIME_CANDLE_REWRITE_AHEAD` | `0` / `off`: the rewrite decoder encodes the next step only after the host has read the token (the default launches it before, for a greedy decode: `crates/rewrite/src/candle/ahead.rs`) |
| `CHIME_CANDLE_VOICE_PIPELINE` | `0` / `off`: the voice decoder reads every token before it encodes the next step (the sequential loop; the default on a GPU encodes a step before it has read the token that the step before made) |
| `CHIME_CANDLE_QK_ROPE`, `CHIME_CANDLE_RAGGED_SDPA`, `CHIME_CANDLE_FUSED_ATTENTION` | `0`: the composed code instead of the fused attention ops |
| `CHIME_CANDLE_FUSED_DECODE_ATTN` | the decode step of a single sequence (one row of one token) takes the whole attention of a layer (q / k norm, rotation, cache write, attention) in ONE dispatch: 5 dispatches per layer of the voice decoder instead of 6, 1 instead of 7 for the rewrite decoder. `auto` (the default): the rewrite decoder (`f32`) on every GPU, the 0.6B voice decoder (`f16`) on the GPUs with the neural accelerators only (its product replay moves one transcript of the 0.6B pack on the others), not the Pro voice decoder (the dispatch saves the same 2 to 3 us a layer, 1.7 to 3.0 % of its 3.1 ms step, which the A/B of the whole decoder does not show to be above the 3 % line: `FusionPolicy::decode_attention`); `1` / `on` / `all` / `true`: every GPU and every engine; `0` / `off` / `false` / `none`: the two dispatches of the earlier versions. Never for a cache of 1,024 keys or more (the composed attention is faster), a beam step, a prefill, a verification pass, `bf16`, the CPU; the predicate and its reasons are `ops::fused_attention::decode_exclusion`. Needs `CHIME_CANDLE_QK_ROPE` on; the voice decoder only asks for it with the products of one row fused (`CHIME_CANDLE_ONE_ROW` not `0`) (read once) |
| `CHIME_CANDLE_DEVICE` | `cpu` / `gpu`: the device of the Pinyin (neural) engine, per process (a developer knob) |
| `CHIME_TEST_DEVICES`, `CHIME_REQUIRE_AOT`, `CHIME_REQUIRE_FIXTURES` | test selection and strictness (see the tests) |
