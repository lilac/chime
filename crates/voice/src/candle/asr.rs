//! Candle ASR device (ownership: WS-V2): [`CandleAsrDevice`], the candle implementation of
//! [`AsrDevice`] that `AsrEngine<CandleBackend>` (`engine.rs`) drives. It composes the parts built
//! by the other files of this directory:
//!
//! * the **host log-mel** (`crate::host_mel`, WS-V1): a 128-bin Whisper mel from 16 kHz PCM on the
//!   host (a real FFT of size 400; candle has no FFT), uploaded as the `f32` tensor `[128, T]`;
//! * the **audio tower** (`audio_tower`, WS-V1): the `AuT` encoder with its 8-second window cache
//!   and the optional acoustic `LoRA` overlays, `[S, d_text]` features in the activation dtype;
//! * the **decoder** (`decoder`, `spec`, `dec_lora`): the 28-layer Qwen3 decoder over the kit with
//!   a single in-place KV arena per call, the greedy loop, the lossless verification loop and the
//!   Pass 2 loops;
//! * the **window cache** (`stream`).
//!
//! # Loading
//!
//! `load` reads `voice_config.json` through the shared engine (`VoiceModelConfig`), then
//! `model.safetensors` (mixed bit widths: audio 8 or 4, embedding 8 or 6, decoder 4 or 3, all
//! group 64, through the kit loader), and the external adapters of the pack
//! (`lora.safetensors`, then the sorted `adapters/*.safetensors`, with their scale rules). One
//! pass over the adapter files yields the overlays of both halves: the acoustic ones (the shipped
//! `acoustic_enc_r24` of the Pro pack) go to the audio tower, the decoder ones to `dec_lora`, and
//! `AsrLoadInfo::lora_names` lists every adapter that attached at least one overlay, once, in mount
//! order, exactly like the reference device. The tokenizer assets are loaded by the shared engine.
//!
//! The weights are read straight into their tensors by several threads (`chime_candle::loader`):
//! the q/k/v and the gate/up projections of a layer land in the rows of one tensor each, the
//! bounds of the norm weights and of the scales that the norm check needs are taken from the bytes
//! on their way in, the KV arena of the decoder is built (and its memory populated) on a thread
//! of its own, and the position table of the tower has the rows of one chunk. The libraries of the
//! kernels come precompiled with the build, and the pipelines of the manifests
//! (`crates/candle/warmup`) are created on background threads while the weights load.
//!
//! The load does **not** end with a forward pass on silence unless `CHIME_CANDLE_WARMUP=1`
//! ([`chime_candle::device::forward_warmup_requested`]; `warm_up`: a 1 s and a 12 s silence
//! through the tower and the decoder). With the pipelines created by the prewarm threads the
//! passes buy nothing the first dictation can measure (first clip of the 0.6B pack, fresh process,
//! with and without them: 63 to 65 ms both ways at a load of 32, 80 and 77 ms at a load of 39, 76
//! and 73 ms at a load of 150; 134 to 140 ms both ways for a 15 s clip at a load of 32), and the
//! load that runs them is longer: `load_from_dir + warmup + first clip` of `bench_voice` takes
//! 197 ms without and 271 ms with them on the 0.6B pack, 370 ms and 596 ms on the Pro pack (5
//! interleaved fresh processes each, M5 Max, loads of 130 to 150 with the quiet gate passed, AC
//! power: INDICATIVE; the same ordering at a load of 40: 248 and 295 ms, 441 and 761 ms).
//!
//! That is the state of a process that finds the GPU code of the kernels in the system's shader
//! cache (the second run of a program; "state W" of the cold-start measurements). With the cache
//! cold (`MTL_SHADER_CACHE_SIZE=0` and no file of compiled pipelines: the first launch after an
//! update of the system or a change of the set of kernels) the pipelines that the prewarm threads
//! have not finished when the first request arrives are compiled by the request: the independent
//! review of the load work measured 229 ms (131 to 428) for the first clip against 71 ms with the
//! passes (5 rounds, load 89 to 109, INDICATIVE; the rewrite model's first token about 300 against
//! 51 ms), while `load + warm-up + first clip` together are still shorter without them (1,148
//! against 1,313 ms). The first dictation after such an event pays about 0.15 to 0.5 s more than
//! the ones after it, and `CHIME_CANDLE_WARMUP=1` restores the passes.
//!
//! What a load of the 0.6B pack costs, system shader cache warm. This tree, which builds the
//! tokenizer beside the weights (the tokenizer thread of `engine.rs`, see the README of the kit):
//! 52 to 69 ms for the 0.6B pack and 61 to 77 ms for the Pro pack (the lowest and the highest
//! median of a session with one driver: seven sessions of 9 to 15 pairs of fresh processes of the
//! two builds, interleaved, the `load_ms` of the engine's load, M5 Max, `with-bench-lock` acquired
//! at loads of 3.9 to 7.6, AC power, the quiet gate passed at the start of each: GPU round trip 102
//! to 272 us, INDICATIVE; the file of compiled pipelines was the 22 MB that all the engines of a
//! build fill it with). The build that builds the tokenizer before it reads the weights (the tree
//! before the thread, `candle/docs`) took 52 to 74 ms and 67 to 85 ms in the same sessions: 2.8 ms
//! more (-0.3 to 5.7 from one session to another) for the 0.6B pack and 6.5 ms (4.5 to 8.9) for the
//! Pro pack at the median of the pairs, where the tokenizer takes 15 to 27 ms built alone. The 0.6B
//! pack's 2.8 ms is as large as the noise of one session; `CandleBackend::configure`, the first
//! call of the load, has started the creation of the GPU on a thread when the tokenizer is built,
//! so that the sequential build probably has most of the tokenizer overlapped with it already (not
//! tested). The loader before the load work took 262 ms (253.9 to 314.2)
//! and 591 ms (519.0 to 624.1) (7 fresh processes of each build, `with-bench-lock` acquired at a
//! load of 13, quiet gate passed, GPU round trip 92 us, AC power): it copied every tensor twice, on
//! one thread, ran forward passes at the end and read six tensors back per layer. Loads of the
//! build with the tokenizer beside the weights (that of `candle/o8`) that were measured while the
//! other agents of the machine were busy (a load of 100 to 190, the quiet gate passed, the CPUs are
//! shared) took 86 to 106 ms and 122 to 164 ms against 608 to 1239 ms and 1433 to 1502 ms. What is
//! left is the creation of the GPU and its first command submission, which the driver charges
//! whatever the model is (`device::start_gpu`, on a thread that starts with the load; see its
//! profile with `CHIME_CANDLE_LOAD_PROFILE=1`): `new_metal` 12 to 13 ms, then the first blit (8 to
//! 10 ms of `fillBuffer` alone, in isolation) and the first wait of the process, 35 to 55 ms with
//! the weights being read and made resident (20 ms) on the same queue; the steps of the load that
//! run a kernel (the convolutions of the audio tower) wait for it. The file of compiled pipelines
//! is read on a thread of its own (2 ms per MB, `device::enable_pipeline_cache`, which does what
//! `MetalDevice::enable_pipeline_cache_in_background` of the fork does without its line on stderr):
//! that took 9 to 40 ms off the path to the first allocation (7 interleaved processes, load
//! 12, quiet gate passed, the same binary with the file read before the device is handed out
//! against after: 54.4 ms to 45.1 ms for the 0.6B pack, 65.8 to 52.7 ms for Pro, with a prototype
//! that did not make pipelines wait for the file; with the wait, which keeps every pipeline in the
//! file, 73.2 to 69.3 ms and 93.8 to 70.9 ms in the session above). How the load compares with the
//! shipped MLX engine's is not stated here: it is no property of this code, and the figures that
//! were once quoted for it were of builds that are not this tree (the final benchmark session of
//! the port measures it).
//! Without the system shader cache (`MTL_SHADER_CACHE_SIZE=0`, which is what the first launch after
//! a system update sees; three loads of a fresh copy of the test binary, M5 Max, `with-bench-lock`
//! acquired at a load of 31, so INDICATIVE, measured before the loader read its tensors in place,
//! with the warm-up on): 0.55 to 0.97 s and 0.11 to 0.15 s more for the warm-up with the product
//! build (the Pro pack 0.80 to 0.82 s and 0.10 to 0.12 s); 1.2 to 1.5 s and 0.39 to 0.45 s with
//! `CHIME_CANDLE_PREWARM=0`, where the warm-up creates the pipelines; 5.1 to 7.8 s and 0.09 to 0.10
//! s with the libraries compiled from source (`CANDLE_METAL_ENABLE_AOT=0`: what a build without the
//! Metal compiler does).
//!
//! # Provenance
//!
//! The device is the same for the 0.6B and the Pro pack: every size and bit width comes from the
//! pack's configuration, and no pack ships an `EAGLE` draft head today (`has_eagle` is `false`;
//! the verification loop takes any `SpeculativeDrafter<Tensor>`, so the drafter of WS-E mounts
//! without a change to the loop).

use std::path::Path;

use chime_candle::{
    block::Qwen3Block,
    device::{Device, Tensor, default_device},
    loader::load_raw_tensors_with,
    ops::FusionPolicy,
    profile,
};

use super::{
    audio_lora::load_overlays,
    audio_tower::{AudioTower, activation_dtype, backend_err, mel_tensor},
    decoder::{Decoded, Decoder},
    one_row, spec,
    stream::CandleAudioCache,
};
use crate::{
    AsrDevice, AsrLoadInfo, DecodeOut, PreviewCancel, VoiceError, VoiceModelConfig,
    host_mel::host_log_mel,
};

/// How much idle GPU memory the voice engine is willing to keep after a dictation: the ceiling on
/// the allocator cache of the process when the engine loads
/// ([`chime_candle::device::cap_gpu_cache`]).
///
/// The convolutions of the audio tower run on the whole utterance as one batch, so the buffers of a
/// call grow with the audio: about 35 MB per second (a 60 s clip peaks at about 2 GB). Those
/// buffers return to the allocator's cache when the call ends, and the cache of the candle fork is
/// bounded only by one eighth of the recommended working set (about 6 GB on a 64 GB Mac), so a long
/// dictation left its peak behind for as long as the process lived: 2.0 GB of footprint after a 60
/// s clip through `AsrEngine::transcribe` (0.6B pack, `tests/memory.rs`), unchanged by the second
/// call (a cache that is reused, not a leak), given back by `clear_cache`.
///
/// What the cache is worth to a dictation depends on the cap (end to end `transcribe` of the 0.6B
/// pack, the interleaved blocks of `bench_the_cache_cap` over the same window per cap, M5 Max,
/// `with-bench-lock` acquired at a load of 18.6 on AC power with the GPU quiet gate passed, one
/// session, so INDICATIVE; the arm "no cap" is run with `CHIME_CANDLE_VOICE_CACHE_CAP_MB=100000`,
/// which the benchmark asserts, so that it is the allocator's own limit (6 GB here, never
/// reached) and not this cap). p10 / p50 per call: a window of 22 s (the longest of the product, a
/// peak of about 800 MB above the weights) takes 123 / 137 ms with no cap, 128 / 133 ms with a cap
/// of 1 GiB (+4 % at p10), 138 / 249 ms with 512 MiB (+12 %), 146 / 239 ms with 256 MiB (+19 %),
/// 149 / 249 ms with 64 MiB (+21 %) and 158 / 268 ms with no cache (+28 %); a 15 s window 157 /
/// 243, 192 / 239, 192 / 248, 203 / 258, 212 / 271 and 212 / 258 ms (the first two arms leave the
/// same 1,332 MiB behind and their medians agree: the lower p10 of the first is the spread of the
/// samples); a 5 s window 47 / 69, 48 / 60, 52 / 63, 51 / 61, 49 / 66 and 50 / 67 ms (the cap does
/// not matter for a window of that size). A cap of 1 GiB keeps every window of the product cached
/// (the footprint of 1,593 MiB after the 22 s window includes the weights, 834 MiB: the cache it
/// leaves behind is about 760 MiB) and bounds what a longer one leaves behind (60 s: at most 1 GiB
/// instead of 2 GB; the machines with less than 16 GB have a smaller limit of their own). The
/// numbers were taken with the binary of commit 895fe56 of this branch and the fork at `33891b32`.
pub(super) const CACHE_CAP: usize = 1024 << 20;

/// [`CACHE_CAP`], or what `CHIME_CANDLE_VOICE_CACHE_CAP_MB` says (in MiB, `0` for no cache at all):
/// a knob for measurements and for a machine that wants to spend more or less memory.
pub(super) fn cache_cap() -> usize {
    std::env::var("CHIME_CANDLE_VOICE_CACHE_CAP_MB")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .map_or(CACHE_CAP, |mb| mb.saturating_mul(1 << 20))
}

impl From<Decoded> for DecodeOut {
    fn from(out: Decoded) -> Self {
        Self {
            ids: out.ids,
            hit_loop: out.hit_loop,
            cancelled: out.cancelled,
        }
    }
}

/// Candle ASR device: mel front-end, audio tower, Qwen3 decoder, `LoRA` overlays.
#[derive(Debug)]
pub struct CandleAsrDevice {
    device: Device,
    tower: AudioTower,
    decoder: Decoder,
    /// Mel bins of the front end (128).
    mel_bins: usize,
}

impl CandleAsrDevice {
    /// Loads the pack in `dir` onto `device` (see the module docs).
    ///
    /// # Errors
    ///
    /// [`VoiceError::InvalidPack`] for a missing file or tensor or a shape that disagrees with
    /// `cfg`, [`VoiceError::Backend`] when the device fails.
    pub(super) fn load_on(
        dir: &Path,
        cfg: &VoiceModelConfig,
        device: &Device,
    ) -> Result<(Self, AsrLoadInfo), VoiceError> {
        Self::load_on_with(dir, cfg, device, one_row::policy(cfg))
    }

    /// [`Self::load_on`] with the fusions of the decoder chosen by the caller (tests and
    /// benchmarks that compare them; the product's choice is [`one_row::policy`]).
    ///
    /// # Errors
    ///
    /// As [`Self::load_on`].
    pub(super) fn load_on_with(
        dir: &Path,
        cfg: &VoiceModelConfig,
        device: &Device,
        fusion: FusionPolicy,
    ) -> Result<(Self, AsrLoadInfo), VoiceError> {
        let _profile = profile::scope("voice load");
        // The GPU memory that the engine keeps idle after a call is bounded (the cache of the
        // allocator is shared by every engine of the process: a lower ceiling of another stays).
        chime_candle::device::cap_gpu_cache(cache_cap());
        // The pipelines of the audio tower and of the decoder are created on background threads
        // while the weights load (best effort: the handles are dropped, a failed warm-up never
        // fails the load).
        let spawn = profile::span("prewarm.spawn");
        drop(chime_candle::device::prewarm(
            device,
            chime_candle::device::manifests::AUDIO_TOWER,
        ));
        drop(chime_candle::device::prewarm(
            device,
            chime_candle::device::manifests::ASR_DECODER,
        ));
        drop(spawn);
        // The KV arena of the decoder depends on the configuration alone: it is made (and its
        // memory populated) on a thread of its own while the weights are read.
        let arena = (!device.is_cpu())
            .then(|| {
                let device = device.clone();
                let shape = Decoder::arena_shape(&cfg.text, activation_dtype(&device));
                let context = profile::Context::current();
                std::thread::Builder::new()
                    .name("chime-candle-arena".to_string())
                    .spawn(move || {
                        let _entered = context.enter();
                        let _span = profile::span("arena");
                        Decoder::build_arena(shape, &device)
                    })
                    .ok()
            })
            .flatten();
        let weights = dir.join("model.safetensors");
        let weights_span = profile::span("weights");
        let options = Qwen3Block::load_options("model.layers", cfg.text.num_hidden_layers);
        let mut raw = load_raw_tensors_with(&weights, device, &options).map_err(|e| {
            VoiceError::InvalidPack(format!("cannot load {}: {e}", weights.display()))
        })?;
        drop(weights_span);
        // One pass over the adapter files: the acoustic overlays go to the tower, the decoder
        // ones to the decoder, and an adapter is counted when it attached anything (the rule of
        // `load_lora_overlays`).
        let overlays_span = profile::span("overlays");
        let mut loaded = load_overlays(dir, activation_dtype(device), device, |_| true)?;
        drop(overlays_span);
        let tower_span = profile::span("tower");
        let tower = AudioTower::load(&mut raw, &mut loaded.overlays, cfg)?;
        drop(tower_span);
        let decoder_span = profile::span("decoder");
        let decoder = Decoder::load_with(&mut raw, &mut loaded.overlays, cfg, device, fusion)?;
        drop(decoder_span);
        if tower.output_dim() != decoder.hidden() {
            return Err(VoiceError::InvalidPack(format!(
                "audio tower output is {} wide, the decoder hidden size is {}",
                tower.output_dim(),
                decoder.hidden()
            )));
        }
        if let Some(Ok(Ok(arena))) = arena.map(std::thread::JoinHandle::join) {
            decoder.pool_arena(arena);
        }
        let dev = Self {
            device: device.clone(),
            tower,
            decoder,
            mel_bins: cfg.audio.num_mel_bins,
        };
        if chime_candle::device::forward_warmup_requested() {
            let _warm_up = profile::span("warm_up");
            dev.warm_up()?;
        }
        Ok((
            dev,
            AsrLoadInfo {
                lora_names: loaded.names,
                has_eagle: false,
            },
        ))
    }

    /// Runs the paths a dictation takes on silence and drops the result, so that the first real
    /// dictation finds every Metal kernel compiled and the KV arena allocated. Only with
    /// `CHIME_CANDLE_WARMUP=1` ([`chime_candle::device::forward_warmup_requested`], see the module
    /// documentation for why it is not the default).
    ///
    /// Candle builds the kernels it uses from source at first use (about 12 s for a whole engine
    /// when the system shader cache has never seen this binary, a few milliseconds from a warm
    /// cache), and the quantized matmul and the attention pick a different kernel by the number of
    /// rows: one row (a decode step), 8 rows (a verification pass), a short prompt (a 1 s clip is
    /// 28 rows), a long prompt (more than 48 rows), and a second attention window (an utterance
    /// beyond 8 s). One 1 s and one 12 s silence cover them all; the shared engine's `warmup`
    /// then only has to touch the tokenizer and the Pass 2 prompt.
    fn warm_up(&self) -> Result<(), VoiceError> {
        const FRAMES: [usize; 2] = [100, 1_200];
        // the log-mel of silence is a constant (the floor of the dynamic range)
        let silence = -1.5_f32;
        for frames in FRAMES {
            let mel = Tensor::full(silence, (self.mel_bins, frames), &self.device)
                .map_err(|e| backend_err("warm-up mel", e))?;
            let feats = self.tower.encode(&mel)?;
            let prefix = [0_i32; 9];
            let suffix = [0_i32; 6];
            let x = self.decoder.prompt_embeds(&prefix, &feats, &suffix, &[])?;
            // a plain decode (prefill, single steps), then one with a draft (verification passes)
            self.decoder.decode(&x, &[], &[], 3, None)?;
            self.decoder.decode(&x, &[], &[0; 12], 12, None)?;
        }
        Ok(())
    }

    /// The device the model runs on.
    #[cfg(test)]
    pub(super) const fn device(&self) -> &Device {
        &self.device
    }

    /// The decoder (conformance tests and benchmarks drive its steps directly).
    #[cfg(test)]
    pub(super) const fn decoder(&self) -> &Decoder {
        &self.decoder
    }

    /// The decoder, to choose the fusions of its layers and head between the calls of a benchmark
    /// that compares them in one process (`Decoder::set_fusion`).
    #[cfg(test)]
    pub(super) const fn decoder_mut(&mut self) -> &mut Decoder {
        &mut self.decoder
    }
}

impl AsrDevice for CandleAsrDevice {
    type Mel = Tensor;
    type AudioFeats = Tensor;
    type AudioCache = CandleAudioCache;

    fn load(dir: &Path, cfg: &VoiceModelConfig) -> Result<(Self, AsrLoadInfo), VoiceError> {
        Self::load_on(dir, cfg, &default_device())
    }

    fn mel_with_max(&self, pcm_16k: &[f32]) -> Result<(Tensor, f32), VoiceError> {
        let mel = host_log_mel(pcm_16k);
        let tensor = mel_tensor(&mel, &self.device)?;
        Ok((tensor, mel.log10_max))
    }

    fn encode_audio(&self, mel: &Tensor) -> Result<Tensor, VoiceError> {
        self.tower.encode(mel)
    }

    fn encode_audio_cached(
        &self,
        mel: &Tensor,
        mel_max: f32,
        cache: &mut CandleAudioCache,
    ) -> Result<Tensor, VoiceError> {
        #[cfg(test)]
        let before = cache.state();
        let feats = self
            .tower
            .encode_cached(mel, mel_max, cache.windows_mut())?;
        #[cfg(test)]
        {
            let after = cache.state();
            super::probe::record(|p| {
                p.cache.push(super::probe::CacheEvent {
                    feat_len: mel.dim(1).unwrap_or(0),
                    mel_max,
                    windows_before: before.windows(),
                    mel_max_before: before.mel_max(),
                    windows_after: after.windows(),
                    mel_max_after: after.mel_max(),
                });
            });
        }
        Ok(feats)
    }

    fn decode_greedy(
        &self,
        prefix_ids: &[i32],
        audio_feats: &Tensor,
        suffix_ids: &[i32],
        forced_prefix: &[i32],
        verify_draft: &[i32],
        max_tokens: usize,
        cancel: Option<PreviewCancel<'_>>,
    ) -> Result<DecodeOut, VoiceError> {
        if cancel.is_some_and(PreviewCancel::is_cancelled) {
            return Ok(Decoded::cancelled().into());
        }
        let x = self
            .decoder
            .prompt_embeds(prefix_ids, audio_feats, suffix_ids, forced_prefix)?;
        let out = self
            .decoder
            .decode(&x, forced_prefix, verify_draft, max_tokens, cancel)?;
        #[cfg(test)]
        record_decode(&x, forced_prefix, verify_draft, max_tokens, &out);
        Ok(out.into())
    }

    fn deliver_greedy(
        &self,
        prompt_ids: &[i32],
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        let x = self.decoder.text_embeds(prompt_ids)?;
        let out = self.decoder.decode(&x, &[], &[], max_tokens, None)?;
        #[cfg(test)]
        record_decode(&x, &[], &[], max_tokens, &out);
        Ok(out.into())
    }

    fn deliver_speculative(
        &self,
        prompt_ids: &[i32],
        prev_ids: &[i32],
        draft_ids: &[i32],
        append_tag: Vec<i32>,
        rewrite_tag: Vec<i32>,
        max_tokens: usize,
    ) -> Result<DecodeOut, VoiceError> {
        let x = self.decoder.text_embeds(prompt_ids)?;
        let out = spec::deliver_speculative(
            &self.decoder,
            &x,
            prev_ids,
            draft_ids,
            append_tag,
            rewrite_tag,
            max_tokens,
        )?;
        #[cfg(test)]
        record_decode(&x, &[], &[], max_tokens, &out);
        Ok(out.into())
    }
}

/// Records a decode call for the tests (the `stream_call` events of the dumps).
#[cfg(test)]
fn record_decode(
    x: &Tensor,
    forced_prefix: &[i32],
    verify_draft: &[i32],
    max_tokens: usize,
    out: &Decoded,
) {
    super::probe::record(|p| {
        p.decode.push(super::probe::DecodeEvent {
            prompt_len: x.dim(1).unwrap_or(0),
            forced_len: forced_prefix.len(),
            verify_draft_len: verify_draft.len(),
            max_tokens,
            ids: out.ids.clone(),
            hit_loop: out.hit_loop,
            cancelled: out.cancelled,
        });
    });
}
