//! Host FFT log-mel front-end shared by every non-MLX backend (ownership: WS-V1). Empty in the
//! landing skeleton.
//!
//! To come: `HostMel` (`[n_mels = 128, n_frames]` row-major `f32` data plus `log10_max`) and
//! `host_log_mel(pcm_16k)`, the host-side twin of `WhisperMelExtractor::extract_with_max`: reflect
//! pad 200 samples on each side, periodic Hann(400), hop 160, drop the last frame, a 400-point real
//! FFT (extend `vad.rs` `Stft400Tables` to the 201 power bins) projected on the Slaney filterbank
//! of `mel::build_slaney_mel_filters`, clamp at `1e-10`, `log10`, floor at `max - 8`,
//! `(x + 4) / 4`; empty PCM gives `[128, 0]` and `log10_max = -10.0`. Pinned by
//! `golden/voice/real_engine/mel.safetensors`.
