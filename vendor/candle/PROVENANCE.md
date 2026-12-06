# The candle fork, vendored

**Third-party code.** This directory is a copy of three crates of a fork of
[huggingface/candle](https://github.com/huggingface/candle) (MIT OR Apache-2.0: `LICENSE-MIT`,
`LICENSE-APACHE`; the Metal kernels that were ported from MLX keep the MIT notice of Apple Inc. in the
headers of their files). It is generated, not edited: change the fork and copy again.

| | |
|---|---|
| fork commit | `33891b32a451df8b0560d4c1a9a1c0b6c3cc93cf` |
| subject | test(core): the host write stress test takes half the steps |
| crates | `candle-core`, `candle-nn`, `candle-metal-kernels` (the three that `crates/candle` consumes) |
| left out | tests and test data, undeclared examples, the other crates of the fork |

The root `Cargo.toml` consumes it through `[patch.crates-io]` with relative paths and excludes the
directory from the Chime workspace (the crates inherit their manifests from the workspace of
`Cargo.toml` here).

## Updating

```sh
tools/ci/vendor-fork.sh /path/to/candle-fork        # a clean checkout of the commit to vendor
git add vendor/candle && git commit
```

The script refuses a checkout with local changes and prints what it copied; the same commit always gives
the same bytes. The tests of the fork stay in the fork (`cargo test` there, with the candle workspace).
