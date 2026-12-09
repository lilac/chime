# The candle fork, vendored

**Third-party code.** This directory is a copy of three crates of a fork of
[huggingface/candle](https://github.com/huggingface/candle). It is generated, not edited: change the
fork and copy again (`tools/ci/vendor-fork.sh`).

| | |
|---|---|
| fork commit | `c6e3406bfe267e23250dc7b5de3f6867bff071a1` |
| subject | merge(chime): chime/fix6 4c286a2c, unique temporary directories in the tests of the pipeline cache (test-only) |
| crates | `candle-core`, `candle-nn`, `candle-metal-kernels` (the three that `crates/candle` consumes) |
| left out | tests and test data, benchmarks and examples that no manifest declares, the other crates of the fork (`candle-kernels` for CUDA, `candle-transformers`, ...) |

## Licences

candle is `MIT OR Apache-2.0` (the `license` of every manifest here): the texts are `LICENSE-MIT` and
`LICENSE-APACHE`, the two files of the fork (`candle-core/LICENSE` is the Apache text of that crate).
What was ported from MLX (MIT, Copyright Apple Inc.) keeps Apple's notice in the header of its file. The
`NOTICE` file at the root of the repository carries candle's notice and the MIT permission notice of the
MLX-derived files in full, and it is the file that ships in the application bundle
(`Contents/Resources/NOTICE`). The files of this copy that name Apple Inc. are

* `candle-metal-kernels/src/kernels/affine_quantized.rs`
* `candle-metal-kernels/src/metal_src/affine_quantized.metal`
* `candle-metal-kernels/src/metal_src/affine_quantized_nax.metal`
* `candle-metal-kernels/src/metal_src/gemm_nax.metal`
* `candle-metal-kernels/src/metal_src/gemv.metal`
* `candle-metal-kernels/src/metal_src/mlx_gemm.metal`
* `candle-metal-kernels/src/metal_src/mlx_sort.metal`
* `candle-metal-kernels/src/metal_src/qk_rope_sdpa_ragged.metal`
* `candle-metal-kernels/src/metal_src/scaled_dot_product_attention.metal`
* `candle-metal-kernels/src/metal_src/sdpa_ragged.metal`
* `candle-nn/src/affine/dequant.rs`
* `candle-nn/src/affine/format.rs`
* `candle-nn/src/affine/mod.rs`
* `candle-nn/src/affine/qmm.rs`
* `candle-nn/src/affine/quantize.rs`

A fork snapshot with other files in this list needs the same change in `NOTICE`.

## How Chime consumes it

The root `Cargo.toml` consumes it through `[patch.crates-io]` with relative paths and excludes the
directory from the Chime workspace (`candle-core` and `candle-nn` inherit their package fields and the
versions of their dependencies from the `Cargo.toml` of this directory, which is a workspace of its
own). `candle-kernels` and the other dependencies of the CUDA features are declared there because the
manifests inherit them; they are optional, their paths do not exist in this copy, no feature of Chime
turns them on, and a feature that does would not build from here. A checkout that works on the fork
itself points at its clone instead (`tools/ci/fork-config.sh` writes an untracked
`.cargo/config.local.toml` whose `[patch.crates-io]` takes precedence over the tracked one).

## Updating

```sh
tools/ci/vendor-fork.sh /path/to/candle-fork        # a clean checkout of the commit to vendor
cargo update --workspace                            # online: the manifests of the copy may have other dependencies than Cargo.lock
git add vendor/candle Cargo.lock && git commit      # the copy and the lock in one commit
```

The script refuses a checkout with local changes and prints what it copied; the same commit always gives
the same bytes. The manifests of the copy are part of the dependency graph of the workspace, so the lock
has to follow them: `cargo update --workspace` refreshes it for what the manifests ask and takes no newer
version of anything else. A lock that was not refreshed is noticed by `--locked` on the command line
(`cargo test --locked` stops with "cannot update the lock file ... because --locked was passed to prevent
this", the words of cargo 1.100; every cargo command of `.github/workflows/portable.yml` says it) and by
nothing else: a plain `cargo test` resolves the workspace first and rewrites the lock before the first test
starts, so no test can see it
(`cargo test -p chime-candle --test build_gate` proves that the gate would fire, on a scratch copy of the
fork whose manifest has a dependency that the lock lacks). The tests of the fork stay in the fork
(`cargo test` there, with the candle workspace). A snapshot with other kernels also needs the warm-up
manifests of `crates/candle/warmup/` recorded again (`crates/candle/warmup/README.md`).
