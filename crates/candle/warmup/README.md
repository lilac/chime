# Warm-up manifests of the Metal pipelines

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

## What the three layers do (cold start of the Metal kernels)

1. **Precompiled libraries** (`metal-aot`, enabled in this crate's Cargo.toml): the build compiles the
   Metal sources with Xcode's compiler and embeds the libraries, so a process creates them from data in
   about a millisecond instead of compiling them for 3 to 6 s at first use. Without the compiler the
   build only warns and everything compiles at run time as before. Product builds should say what they
   need and insist on it:

   ```sh
   export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer      # or xcode-select
   export CANDLE_METAL_AOT=require                                       # a missing compiler is an error
   # the specializations of the quantized kernels the engines use (bits:group:activation[:scales]):
   # Pinyin LM and voice 4/8 bits f16, rewrite f32 with bf16 scales, edit tagger f32 with bf16 scales
   export CANDLE_METAL_AOT_AFFINE=4:64:f16,8:64:f16,4:64:bf16,4:64:f32,4:64:f32:bf16
   # everything but the GGML kernels (1.8 MB) that nothing here uses
   export CANDLE_METAL_AOT_SOURCES=affine,affine_quantized,binary,cast,conv,fill,gemv,indexing,mlx_gemm,mlx_sort,random,reduce,scaled_dot_product_attention,sort,ternary,unary
   ```

2. **Warm-up** (`device::prewarm`, these manifests): the engines call it when they load. Each engine
   passes its manifest, e.g. `drop(device::prewarm(&device, device::manifests::PINYIN_LM))`, before it
   reads its weights.
3. **A file of GPU code** (`device::enable_pipeline_cache`, called by `CandleBackend::configure`): the
   second launch of a build looks its pipelines up in `~/Library/Caches/candle-metal` instead of having
   the system compile them. `CANDLE_METAL_PIPELINE_CACHE=off` turns it off.

## Recording

`CANDLE_METAL_RECORD_PIPELINES=<file>` appends a line for every pipeline a process creates;
`pipeline_manifest merge` (an example of the candle fork, `candle-metal-kernels/examples`) makes one
manifest of several runs, every pipeline once, and `pipeline_manifest check` creates all the
pipelines of a manifest on the GPU. The files here were recorded with the commands of the tests and
benchmarks that exercise each engine on the real packs (`$CHIME_PORT` is the port workspace):

```sh
export CHIME_MODELS=$CHIME_PORT/models CHIME_GOLDEN_DIR=$CHIME_PORT/golden/neural
REC=CANDLE_METAL_RECORD_PIPELINES

# pinyin_lm: 200 queries of dev_suite through the Route-A beam search, the real goldens of the
# engine (prefix cache, LoRA, heads), the kit's own step benchmark
$REC=pinyin_cli.txt chime bench dev200.tsv --route-a --beam-width 8 --backend candle \
    --dict $CHIME_MODELS/app/Chime.app/Contents/Resources/core.imedict --neural $CHIME_MODELS/base/neural
$REC=pinyin_goldens.txt <chime-neural test binary> --exact candle::tests::candle_reproduces_the_shared_real_goldens
$REC=pinyin_kit.txt kit_bench cold

# edit_tagger: both backbone dtypes
CHIME_TIMING_ITERS=1 CHIME_TIMING_ARMS=metal-f32,metal-bf16 $REC=tagger_lat.txt <chime-voice test binary> \
    --ignored --exact candle::tests::tagger::tagger_latency_per_tag_call
$REC=tagger_gate.txt <chime-voice test binary> --exact candle::tests::tagger::edit_tagger_tensors_match_the_real_engine_on_cpu_and_metal

# audio_tower
$REC=audio_bench.txt <chime-voice test binary> --ignored --exact candle::audio_tower::tests::bench_audio_tower_on_the_15s_clip
$REC=audio_real.txt <chime-voice test binary> --exact candle::audio_tower::tests::real_clips_match_the_real_engine_from_the_samples

# rewrite_lm
$REC=rewrite_nolora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_nolora
$REC=rewrite_lora.txt <chime-rewrite test binary> --ignored --exact candle::tests::latency::candle_lora
$REC=rewrite_gold.txt <chime-rewrite test binary> --exact candle::tests::golden::r2_the_three_greedy_rewrites_with_lora_equal_mlx

pipeline_manifest merge pinyin_cli.txt pinyin_goldens.txt pinyin_kit.txt > pinyin_lm.txt   # likewise the others
```
