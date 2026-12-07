//! Whisper-compatible 128-bin Log-Mel spectrogram extractor (Metal GPU via `mlx-rs`)
//! and lightweight energy-based voice activity detection.

use std::f64::consts::PI;

use mlx_rs::{
    Array,
    fft::rfft,
    ops::{abs, max, maximum},
};

use crate::VoiceError;

/// Target audio sample rate for Qwen3-ASR (`16 kHz` mono).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT window length matching `WhisperFeatureExtractor`.
pub const N_FFT: usize = 400;
/// STFT hop length (`10 ms` at `16 kHz`).
pub const HOP_LENGTH: usize = 160;
/// Number of Mel filterbank bins for Qwen3-ASR.
pub const NUM_MEL_BINS: usize = 128;

/// Precomputed Slaney Mel filterbank and periodic Hann window for `16 kHz` Whisper log-mel.
#[derive(Debug)]
pub struct WhisperMelExtractor {
    hann: Vec<f32>,
    mel_filters: Array, // [201, 128] f32 on Metal
}

impl WhisperMelExtractor {
    /// Builds the 128-bin Slaney Mel filterbank (`n_fft=400`, `sr=16000`) matching
    /// Hugging Face `WhisperFeatureExtractor` (`mel_filter_bank(..., mel_scale="slaney",
    /// norm="slaney")`).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] if allocating the filterbank tensor fails.
    pub fn new() -> Result<Self, VoiceError> {
        let mut hann = Vec::with_capacity(N_FFT);
        for n in 0..N_FFT {
            #[allow(clippy::cast_precision_loss)]
            let v = 0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos());
            #[allow(clippy::cast_possible_truncation)]
            hann.push(v as f32);
        }

        let n_freqs = N_FFT / 2 + 1; // 201
        let filter_flat = build_slaney_mel_filters(n_freqs, NUM_MEL_BINS, 0.0, 8000.0, 16000.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let mel_filters = Array::from_slice(&filter_flat, &[n_freqs as i32, NUM_MEL_BINS as i32]);
        Ok(Self { hann, mel_filters })
    }

    /// Computes `[128, T]` `f32` log-mel spectrogram matching `WhisperFeatureExtractor`.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] on tensor operation failure.
    pub fn extract(&self, pcm: &[f32]) -> Result<Array, VoiceError> {
        self.extract_with_max(pcm).map(|(mel, _)| mel)
    }

    /// Computes `([128, T] log-mel, global_log10_max)` so streaming caches can detect if peak
    /// utterance loudness shifted enough to invalidate cached 8.0-second `AuT` windows.
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError::Mlx`] on tensor operation failure.
    pub fn extract_with_max(&self, pcm: &[f32]) -> Result<(Array, f32), VoiceError> {
        if pcm.is_empty() {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            return Ok((
                Array::from_slice::<f32>(&[], &[NUM_MEL_BINS as i32, 0]),
                -10.0,
            ));
        }

        // Reflect-pad by N_FFT / 2 on both sides (matching PyTorch/HF `stft(..., center=True)`).
        let pad = N_FFT / 2;
        let n = pcm.len();
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            let idx = reflect_index(i, n);
            padded.push(pcm[idx]);
        }
        padded.extend_from_slice(pcm);
        for i in 1..=pad {
            let idx = reflect_index_right(n, i);
            padded.push(pcm[idx]);
        }

        // Number of STFT frames, dropping the final frame to match `WhisperFeatureExtractor`
        // (`stft[:, :-1]`).
        let total_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LENGTH + 1;
        let num_frames = total_frames.saturating_sub(1).max(1);

        let mut framed = Vec::with_capacity(num_frames * N_FFT);
        for f in 0..num_frames {
            let start = f * HOP_LENGTH;
            for k in 0..N_FFT {
                framed.push(padded[start + k] * self.hann[k]);
            }
        }

        #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
        let (frames_i32, n_fft_i32) = (num_frames as i32, N_FFT as i32);
        let frames_arr = Array::from_slice(&framed, &[frames_i32, n_fft_i32]);
        let spec = rfft(&frames_arr, Some(n_fft_i32), Some(-1))
            .map_err(|e| VoiceError::Mlx(format!("rfft failed: {e}")))?;
        let mag = abs(&spec).map_err(|e| VoiceError::Mlx(format!("abs failed: {e}")))?;
        let power = mag
            .multiply(&mag)
            .map_err(|e| VoiceError::Mlx(format!("power failed: {e}")))?;

        // [num_frames, 201] @ [201, 128] -> [num_frames, 128] -> transpose -> [128, num_frames]
        let mel_t = power
            .matmul(&self.mel_filters)
            .map_err(|e| VoiceError::Mlx(format!("mel matmul failed: {e}")))?;
        let mel = mel_t
            .transpose_axes(&[1, 0])
            .map_err(|e| VoiceError::Mlx(format!("mel transpose failed: {e}")))?;

        let floor = Array::from_f32(1e-10_f32);
        let clamped = maximum(&mel, &floor)
            .map_err(|e| VoiceError::Mlx(format!("mel floor clamp failed: {e}")))?;
        let log10_spec = clamped
            .log10()
            .map_err(|e| VoiceError::Mlx(format!("mel log10 failed: {e}")))?;

        let max_val =
            max(&log10_spec, false).map_err(|e| VoiceError::Mlx(format!("mel max failed: {e}")))?;
        let dyn_floor = max_val
            .subtract(Array::from_f32(8.0_f32))
            .map_err(|e| VoiceError::Mlx(format!("mel dyn floor failed: {e}")))?;
        let log_spec = maximum(&log10_spec, &dyn_floor)
            .map_err(|e| VoiceError::Mlx(format!("mel dyn clamp failed: {e}")))?;

        let normed = log_spec
            .add(Array::from_f32(4.0_f32))
            .and_then(|v| v.divide(Array::from_f32(4.0_f32)))
            .map_err(|e| VoiceError::Mlx(format!("mel norm failed: {e}")))?;
        let max_scalar = max_val.item_cast::<f32>();
        Ok((normed, max_scalar))
    }
}

fn reflect_index(offset: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = offset % period;
    if m < len { m } else { period - m }
}

fn reflect_index_right(len: usize, offset: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let idx = (len - 1) + offset;
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

/// Slaney Hertz-to-Mel conversion matching `librosa.hz_to_mel(..., htk=False)`.
fn hz_to_mel_slaney(freq: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if freq >= min_log_hz {
        min_log_mel + (freq / min_log_hz).ln() / logstep
    } else {
        (freq - f_min) / f_sp
    }
}

/// Slaney Mel-to-Hertz conversion matching `librosa.mel_to_hz(..., htk=False)`.
fn mel_to_hz_slaney(mel: f64) -> f64 {
    let f_min = 0.0;
    let f_sp = 200.0 / 3.0;
    let min_log_hz = 1000.0;
    let min_log_mel = (min_log_hz - f_min) / f_sp;
    let logstep = (6.4_f64).ln() / 27.0;
    if mel >= min_log_mel {
        min_log_hz * (logstep * (mel - min_log_mel)).exp()
    } else {
        f_min + f_sp * mel
    }
}

/// Returns a row-major `[n_freqs, n_mels]` Slaney-normalized triangular Mel filterbank.
fn build_slaney_mel_filters(
    n_freqs: usize,
    n_mels: usize,
    min_freq: f64,
    max_freq: f64,
    sample_rate: f64,
) -> Vec<f32> {
    let mel_min = hz_to_mel_slaney(min_freq);
    let mel_max = hz_to_mel_slaney(max_freq);
    let n_pts = n_mels + 2;
    let mut filter_freqs = Vec::with_capacity(n_pts);
    for i in 0..n_pts {
        #[allow(clippy::cast_precision_loss)]
        let m = mel_min + (mel_max - mel_min) * (i as f64) / ((n_pts - 1) as f64);
        filter_freqs.push(mel_to_hz_slaney(m));
    }

    let mut fft_freqs = Vec::with_capacity(n_freqs);
    for i in 0..n_freqs {
        #[allow(clippy::cast_precision_loss)]
        fft_freqs.push((sample_rate / 2.0) * (i as f64) / ((n_freqs - 1) as f64));
    }

    let mut out = vec![0.0_f32; n_freqs * n_mels];
    for m in 0..n_mels {
        let f_left = filter_freqs[m];
        let f_center = filter_freqs[m + 1];
        let f_right = filter_freqs[m + 2];
        let enorm = 2.0 / (f_right - f_left);
        for (k, &f) in fft_freqs.iter().enumerate() {
            let down = (f - f_left) / (f_center - f_left);
            let up = (f_right - f) / (f_right - f_center);
            let w = down.min(up).max(0.0) * enorm;
            #[allow(clippy::cast_possible_truncation)]
            {
                out[k * n_mels + m] = w as f32;
            }
        }
    }
    out
}

/// Computes normalized visual loudness in `0.0..=1.0` for UI waveform animation.
#[must_use]
pub fn compute_level(pcm: &[f32]) -> f32 {
    if pcm.is_empty() {
        return 0.0;
    }
    let peak = pcm.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    (peak * 4.0).clamp(0.0, 1.0)
}

/// Returns `true` when `pcm` contains enough acoustic speech energy to justify ASR decoding,
/// preventing hallucinations on pure silence or steady ambient microphone floor noise.
///
/// Uses an adaptive threshold relative to the recording's 15th-percentile noise floor
/// (`clade:RFC-64` M3.4) while preserving quiet short utterances above the `0.0028` floor.
#[must_use]
pub fn has_speech_energy(pcm: &[f32]) -> bool {
    const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz
    const MIN_ABS_RMS: f32 = 0.0028;
    const MAX_ADAPTIVE_RMS: f32 = 0.015;
    const MIN_ACTIVE_FRAMES: usize = 3; // >= 60 ms of non-silence

    if pcm.len() < FRAME_SAMPLES * MIN_ACTIVE_FRAMES {
        return false;
    }
    let rms = frame_rms_20ms(pcm);
    if rms.len() < MIN_ACTIVE_FRAMES {
        return false;
    }
    let mut sorted = rms.clone();
    sorted.sort_by(f32::total_cmp);
    // Estimate ambient noise floor from the quietest 15% of frames when enough frames exist.
    let adaptive_thr = if sorted.len() >= 12 {
        let floor = sorted[sorted.len() * 15 / 100];
        let peak = sorted[sorted.len() - 1];
        // Pure steady ambient hum (peak / floor < 1.8 and floor < 0.012) is rejected as non-speech
        // unless absolute energy is clearly loud speech.
        if (MIN_ABS_RMS..0.012).contains(&floor) && peak < floor * 1.8 {
            return false;
        }
        (floor * 2.2).clamp(MIN_ABS_RMS, MAX_ADAPTIVE_RMS)
    } else {
        MIN_ABS_RMS
    };
    let active = rms.iter().filter(|&&r| r >= adaptive_thr).count();
    active >= MIN_ACTIVE_FRAMES
}

/// Finds a low-energy split index inside `[min_sample, max_sample]` for long-utterance chunking.
#[must_use]
/// Computes 20 ms (`320`-sample) frame RMS energies across `pcm`.
fn frame_rms_20ms(pcm: &[f32]) -> Vec<f32> {
    const FRAME: usize = 320;
    let n_frames = pcm.len() / FRAME;
    let mut rms = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let slice = &pcm[f * FRAME..(f + 1) * FRAME];
        #[allow(clippy::cast_precision_loss)]
        let mean_sq = slice.iter().map(|&s| s * s).sum::<f32>() / (FRAME as f32);
        rms.push(mean_sq.sqrt());
    }
    rms
}

/// WhisperX-inspired Hysteresis VAD Min-Cut split selector:
/// prefers the midpoint of the **longest genuine pause valley** (`>= 240 ms`) inside
/// `[min_sample..max_sample]` over brief `< 120 ms` consonant stops / micro-breaths, preventing
/// mid-word rolling chunk cuts on 35–60 s continuous monologues.
#[must_use]
pub fn find_low_energy_split(pcm: &[f32], min_sample: usize, max_sample: usize) -> usize {
    const FRAME: usize = 320; // 20 ms
    let start = min_sample.min(pcm.len());
    let end = max_sample.min(pcm.len());
    if end <= start + FRAME * 6 {
        return end;
    }
    let slice = &pcm[start..end];
    let rms = frame_rms_20ms(slice);
    if rms.len() < 12 {
        return end;
    }
    let mut sorted = rms.clone();
    sorted.sort_by(f32::total_cmp);
    let noise_floor = sorted[sorted.len() / 6];
    let peak = sorted[sorted.len().saturating_sub(1)];
    // Adaptive hysteresis silence threshold anchored between ambient floor and active speech peak.
    let quiet_thresh = (noise_floor * 2.2).max(0.004).min((peak * 0.22).max(0.004));

    // Find the longest contiguous quiet valley (WhisperX min-cut pause preference).
    let mut best_run_len = 0usize;
    let mut best_run_mid = 0usize;
    let mut best_run_energy = f32::INFINITY;
    let mut i = 0usize;
    while i < rms.len() {
        if rms[i] <= quiet_thresh {
            let run_start = i;
            let mut sum_e = 0.0_f32;
            while i < rms.len() && rms[i] <= quiet_thresh {
                sum_e += rms[i];
                i += 1;
            }
            let run_len = i - run_start;
            #[allow(clippy::cast_precision_loss)]
            let avg_e = sum_e / (run_len as f32);
            if run_len > best_run_len || (run_len == best_run_len && avg_e < best_run_energy) {
                best_run_len = run_len;
                best_run_mid = run_start + run_len / 2;
                best_run_energy = avg_e;
            }
        } else {
            i += 1;
        }
    }
    // Accept any genuine pause >= 200 ms (10 frames).
    if best_run_len >= 10 {
        return start + best_run_mid * FRAME + FRAME / 2;
    }

    // Fallback for non-stop rapid speech: minimum-energy 240 ms sliding window.
    let win_frames = 12usize;
    let mut best_pos = end;
    let mut best_energy = f32::INFINITY;
    for w_start in 0..=(rms.len() - win_frames) {
        let e: f32 = rms[w_start..w_start + win_frames].iter().sum();
        if e < best_energy {
            best_energy = e;
            best_pos = start + (w_start + win_frames / 2) * FRAME;
        }
    }
    best_pos
}

/// WhisperX-inspired VAD silence compression: trims excessive leading/trailing dead air (`> 200
/// ms`) and compresses long internal thinking pauses (`> 900 ms`) down to a crisp `460 ms` natural
/// gap before Pass 1 decoding — cutting encoder frames and preventing long-silence
/// hallucination/EOS.
#[must_use]
pub fn compress_long_silences(pcm: &[f32]) -> Vec<f32> {
    const FRAME: usize = 320; // 20 ms
    const MAX_EDGE_SIL_FRAMES: usize = 10; // 200 ms
    const LONG_PAUSE_TRIGGER_FRAMES: usize = 45; // 900 ms
    const COMPRESSED_PAUSE_FRAMES: usize = 23; // 460 ms
    let rms = frame_rms_20ms(pcm);
    if rms.len() < LONG_PAUSE_TRIGGER_FRAMES {
        return pcm.to_vec();
    }
    let mut sorted = rms.clone();
    sorted.sort_by(f32::total_cmp);
    let noise_floor = sorted[sorted.len() / 6];
    let peak = sorted[sorted.len().saturating_sub(1)];
    if peak < 0.008 {
        return pcm.to_vec();
    }
    let quiet_thresh = (noise_floor * 2.0)
        .max(0.0035)
        .min((peak * 0.16).max(0.0035));

    let first_speech = rms.iter().position(|&e| e > quiet_thresh);
    let last_speech = rms.iter().rposition(|&e| e > quiet_thresh);
    let (Some(fs), Some(ls)) = (first_speech, last_speech) else {
        return pcm.to_vec();
    };
    let trim_start = fs.saturating_sub(MAX_EDGE_SIL_FRAMES);
    let trim_end = (ls + 1 + MAX_EDGE_SIL_FRAMES).min(rms.len());

    let mut out = Vec::with_capacity((trim_end - trim_start) * FRAME);
    let mut i = trim_start;
    while i < trim_end {
        if rms[i] <= quiet_thresh {
            let run_start = i;
            while i < trim_end && rms[i] <= quiet_thresh {
                i += 1;
            }
            let run_len = i - run_start;
            if run_len > LONG_PAUSE_TRIGGER_FRAMES {
                let head = COMPRESSED_PAUSE_FRAMES / 2;
                let tail = COMPRESSED_PAUSE_FRAMES - head;
                out.extend_from_slice(&pcm[run_start * FRAME..(run_start + head) * FRAME]);
                out.extend_from_slice(&pcm[(i - tail) * FRAME..i * FRAME]);
            } else {
                out.extend_from_slice(&pcm[run_start * FRAME..i * FRAME]);
            }
        } else {
            out.extend_from_slice(&pcm[i * FRAME..(i + 1) * FRAME]);
            i += 1;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn speech_energy_distinguishes_silence_and_tone() {
        let silence = vec![0.0_f32; SAMPLE_RATE];
        assert!(!has_speech_energy(&silence));
        #[allow(clippy::cast_precision_loss)]
        let tone: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.08 * (i as f32 * 0.1).sin())
            .collect();
        assert!(has_speech_energy(&tone));
        assert!(compute_level(&tone) > 0.2);
    }

    #[test]
    fn mel_extractor_produces_expected_shape() {
        let ext = WhisperMelExtractor::new();
        assert!(ext.is_ok());
        if let Ok(ext) = ext {
            let pcm = vec![0.01_f32; SAMPLE_RATE]; // 1.0 s -> 100 frames
            let mel = ext.extract(&pcm);
            assert!(mel.is_ok());
            if let Ok(mel) = mel {
                assert_eq!(mel.shape(), &[128, 100]);
            }
        }
    }

    #[test]
    fn min_cut_vad_prefers_long_pause_and_compresses_dead_air() {
        let mut pcm = Vec::with_capacity(SAMPLE_RATE * 6);
        let push_tone = |buf: &mut Vec<f32>, len: usize| {
            for i in 0..len {
                #[allow(clippy::cast_precision_loss)]
                let x = (2.0 * std::f32::consts::PI * 300.0 * (i as f32) / 16_000.0).sin() * 0.2;
                buf.push(x);
            }
        };
        push_tone(&mut pcm, SAMPLE_RATE * 3 / 2);
        pcm.resize(pcm.len() + 1280, 0.0); // 80 ms brief dip
        push_tone(&mut pcm, SAMPLE_RATE * 3 / 2);
        let pause_start = pcm.len();
        pcm.resize(pcm.len() + SAMPLE_RATE / 2, 0.0005); // 500 ms real clause pause
        let pause_end = pcm.len();
        push_tone(&mut pcm, SAMPLE_RATE * 2);

        let split = find_low_energy_split(&pcm, SAMPLE_RATE, SAMPLE_RATE * 5);
        assert!(
            (pause_start..=pause_end).contains(&split),
            "expected split in 500ms pause [{pause_start}..{pause_end}], got {split}"
        );

        let mut gap_pcm = Vec::new();
        gap_pcm.resize(SAMPLE_RATE, 0.0); // 1 s leading dead air
        push_tone(&mut gap_pcm, SAMPLE_RATE);
        gap_pcm.resize(gap_pcm.len() + SAMPLE_RATE * 3, 0.0); // 3 s internal thinking gap
        push_tone(&mut gap_pcm, SAMPLE_RATE);
        gap_pcm.resize(gap_pcm.len() + SAMPLE_RATE, 0.0); // 1 s trailing dead air

        let compressed = compress_long_silences(&gap_pcm);
        assert!(
            compressed.len() < SAMPLE_RATE * 3 + SAMPLE_RATE / 2
                && compressed.len() > SAMPLE_RATE * 2,
            "unexpected compressed length: {} samples",
            compressed.len()
        );
    }
}
