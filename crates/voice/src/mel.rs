//! Whisper-compatible 128-bin Log-Mel spectrogram extractor (pure-Rust `400 = 16 * 25`
//! Cooley-Tukey RFFT + sparse Slaney filterbank, zero GPU contention) and lightweight energy-based
//! voice activity detection.

use std::{borrow::Cow, f64::consts::PI};

use crate::VoiceError;

/// Target audio sample rate for Qwen3-ASR (`16 kHz` mono).
pub const SAMPLE_RATE: usize = 16_000;
/// FFT window length matching `WhisperFeatureExtractor`.
pub const N_FFT: usize = 400;
/// STFT hop length (`10 ms` at `16 kHz`).
pub const HOP_LENGTH: usize = 160;
/// Number of Mel filterbank bins for Qwen3-ASR.
pub const NUM_MEL_BINS: usize = 128;
const N_FREQS: usize = N_FFT / 2 + 1; // 201

/// Sparse row of the `[128, 201]` Slaney Mel filterbank (`[k_start..k_start + weights.len()]`).
#[derive(Debug, Clone)]
struct SparseMelBin {
    k_start: usize,
    weights: Vec<f32>,
}

/// Precomputed `400 = 16 * 25` Cooley-Tukey RFFT tables covering all `201` positive frequencies,
/// paired with a sparse 128-bin Slaney Mel filterbank (`< 0.5 ms` for 6 s audio on Apple Silicon
/// CPU with zero Metal GPU contention).
#[derive(Debug)]
pub struct WhisperMelExtractor {
    hann: [f32; N_FFT],
    tw400_re: [[f32; 16]; 25],
    tw400_im: [[f32; 16]; 25],
    tw25_re: [[f32; 25]; 13],
    tw25_im: [[f32; 25]; 13],
    tw16_re: [f32; 8],
    tw16_im: [f32; 8],
    sparse_bins: Vec<SparseMelBin>,
}

impl WhisperMelExtractor {
    /// Builds the 128-bin Slaney Mel filterbank (`n_fft=400`, `sr=16000`) matching
    /// Hugging Face `WhisperFeatureExtractor` (`mel_filter_bank(..., mel_scale="slaney",
    /// norm="slaney")`).
    ///
    /// # Errors
    ///
    /// Never fails on pure-Rust initialization; returns `Result` for API compatibility.
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub fn new() -> Result<Self, VoiceError> {
        let mut hann = [0.0_f32; N_FFT];
        for (n, slot) in hann.iter_mut().enumerate() {
            *slot = (0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos())) as f32;
        }
        let mut tw400_re = [[0.0_f32; 16]; 25];
        let mut tw400_im = [[0.0_f32; 16]; 25];
        for n2 in 0..25 {
            for k1 in 0..16 {
                let ang = -2.0 * PI * ((n2 * k1) as f64) / 400.0;
                tw400_re[n2][k1] = ang.cos() as f32;
                tw400_im[n2][k1] = ang.sin() as f32;
            }
        }
        let mut tw25_re = [[0.0_f32; 25]; 13];
        let mut tw25_im = [[0.0_f32; 25]; 13];
        for k2 in 0..13 {
            for n2 in 0..25 {
                let ang = -2.0 * PI * ((n2 * k2) as f64) / 25.0;
                tw25_re[k2][n2] = ang.cos() as f32;
                tw25_im[k2][n2] = ang.sin() as f32;
            }
        }
        let mut tw16_re = [0.0_f32; 8];
        let mut tw16_im = [0.0_f32; 8];
        for m in 0..8 {
            let ang = -2.0 * PI * (m as f64) / 16.0;
            tw16_re[m] = ang.cos() as f32;
            tw16_im[m] = ang.sin() as f32;
        }

        let filter_flat = build_slaney_mel_filters(N_FREQS, NUM_MEL_BINS, 0.0, 8000.0, 16000.0);
        let mut sparse_bins = Vec::with_capacity(NUM_MEL_BINS);
        for m in 0..NUM_MEL_BINS {
            let mut first = None;
            let mut last = 0usize;
            for k in 0..N_FREQS {
                if filter_flat[k * NUM_MEL_BINS + m] > 0.0 {
                    if first.is_none() {
                        first = Some(k);
                    }
                    last = k;
                }
            }
            if let Some(k_start) = first {
                let weights = (k_start..=last)
                    .map(|k| filter_flat[k * NUM_MEL_BINS + m])
                    .collect();
                sparse_bins.push(SparseMelBin { k_start, weights });
            } else {
                sparse_bins.push(SparseMelBin {
                    k_start: 0,
                    weights: Vec::new(),
                });
            }
        }

        Ok(Self {
            hann,
            tw400_re,
            tw400_im,
            tw25_re,
            tw25_im,
            tw16_re,
            tw16_im,
            sparse_bins,
        })
    }

    #[inline]
    fn fft16(&self, re: &mut [f32; 16], im: &mut [f32; 16]) {
        const BITREV: [usize; 16] = [0, 8, 4, 12, 2, 10, 6, 14, 1, 9, 5, 13, 3, 11, 7, 15];
        let mut tr = [0.0_f32; 16];
        let mut ti = [0.0_f32; 16];
        for i in 0..16 {
            let j = BITREV[i];
            tr[i] = re[j];
            ti[i] = im[j];
        }
        *re = tr;
        *im = ti;

        for base in (0..16).step_by(2) {
            let (ar, ai) = (re[base], im[base]);
            let (br, bi) = (re[base + 1], im[base + 1]);
            re[base] = ar + br;
            im[base] = ai + bi;
            re[base + 1] = ar - br;
            im[base + 1] = ai - bi;
        }
        for base in (0..16).step_by(4) {
            for j in 0..2 {
                let (ar, ai) = (re[base + j], im[base + j]);
                let (br, bi) = (re[base + j + 2], im[base + j + 2]);
                let (wr, wi) = if j == 0 { (1.0, 0.0) } else { (0.0, -1.0) };
                let vr = br * wr - bi * wi;
                let vi = br * wi + bi * wr;
                re[base + j] = ar + vr;
                im[base + j] = ai + vi;
                re[base + j + 2] = ar - vr;
                im[base + j + 2] = ai - vi;
            }
        }
        for base in (0..16).step_by(8) {
            for j in 0..4 {
                let (ar, ai) = (re[base + j], im[base + j]);
                let (br, bi) = (re[base + j + 4], im[base + j + 4]);
                let wr = self.tw16_re[j * 2];
                let wi = self.tw16_im[j * 2];
                let vr = br * wr - bi * wi;
                let vi = br * wi + bi * wr;
                re[base + j] = ar + vr;
                im[base + j] = ai + vi;
                re[base + j + 4] = ar - vr;
                im[base + j + 4] = ai - vi;
            }
        }
        for j in 0..8 {
            let (ar, ai) = (re[j], im[j]);
            let (br, bi) = (re[j + 8], im[j + 8]);
            let wr = self.tw16_re[j];
            let wi = self.tw16_im[j];
            let vr = br * wr - bi * wi;
            let vi = br * wi + bi * wr;
            re[j] = ar + vr;
            im[j] = ai + vi;
            re[j + 8] = ar - vr;
            im[j + 8] = ai - vi;
        }
    }

    fn frame_power_201(&self, frame: &[f32], power: &mut [f32; N_FREQS]) {
        let mut y_re = [[0.0_f32; 25]; 16];
        let mut y_im = [[0.0_f32; 25]; 16];
        for n2 in 0..25 {
            let mut r16 = [0.0_f32; 16];
            let mut i16 = [0.0_f32; 16];
            for (n1, slot) in r16.iter_mut().enumerate() {
                let idx = n1 * 25 + n2;
                *slot = frame[idx] * self.hann[idx];
            }
            self.fft16(&mut r16, &mut i16);
            for k1 in 0..16 {
                let wr = self.tw400_re[n2][k1];
                let wi = self.tw400_im[n2][k1];
                y_re[k1][n2] = r16[k1] * wr - i16[k1] * wi;
                y_im[k1][n2] = r16[k1] * wi + i16[k1] * wr;
            }
        }
        for k2 in 0..13 {
            let w25_r = &self.tw25_re[k2];
            let w25_i = &self.tw25_im[k2];
            let k_base = k2 * 16;
            for k1 in 0..16 {
                let k = k_base + k1;
                if k >= N_FREQS {
                    break;
                }
                let yr = &y_re[k1];
                let yi = &y_im[k1];
                let mut sum_r = 0.0_f32;
                let mut sum_i = 0.0_f32;
                for n2 in 0..25 {
                    sum_r = yr[n2].mul_add(w25_r[n2], (-yi[n2]).mul_add(w25_i[n2], sum_r));
                    sum_i = yr[n2].mul_add(w25_i[n2], yi[n2].mul_add(w25_r[n2], sum_i));
                }
                power[k] = sum_r.mul_add(sum_r, sum_i * sum_i);
            }
        }
    }

    /// Computes zero-MLX pure-Rust row-major `[128, T]` `f32` log-mel spectrogram matching
    /// `WhisperFeatureExtractor`, returning `(mel_128_by_t, num_frames, global_log10_max)`.
    #[must_use]
    pub fn extract_f32_with_max(&self, pcm: &[f32]) -> (Vec<f32>, usize, f32) {
        if pcm.is_empty() {
            return (Vec::new(), 0, -10.0);
        }

        // Reflect-pad by N_FFT / 2 on both sides (matching PyTorch/HF `stft(..., center=True)`).
        let pad = N_FFT / 2;
        let n = pcm.len();
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            padded.push(pcm[reflect_index(i, n)]);
        }
        padded.extend_from_slice(pcm);
        for i in 1..=pad {
            padded.push(pcm[reflect_index_right(n, i)]);
        }

        // Drop the final STFT frame to match `WhisperFeatureExtractor` (`stft[:, :-1]`).
        let total_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LENGTH + 1;
        let num_frames = total_frames.saturating_sub(1).max(1);

        let mut mel = vec![0.0_f32; NUM_MEL_BINS * num_frames];
        let mut power = [0.0_f32; N_FREQS];
        let mut max_val = f32::NEG_INFINITY;

        for f in 0..num_frames {
            let start = f * HOP_LENGTH;
            self.frame_power_201(&padded[start..start + N_FFT], &mut power);
            for (m, bin) in self.sparse_bins.iter().enumerate() {
                let mut acc = 0.0_f32;
                let p_slice = &power[bin.k_start..bin.k_start + bin.weights.len()];
                for (&p, &w) in p_slice.iter().zip(bin.weights.iter()) {
                    acc = p.mul_add(w, acc);
                }
                let log10_v = acc.max(1e-10_f32).log10();
                if log10_v > max_val {
                    max_val = log10_v;
                }
                mel[m * num_frames + f] = log10_v;
            }
        }

        let dyn_floor = max_val - 8.0_f32;
        for v in &mut mel {
            *v = (v.max(dyn_floor) + 4.0_f32) * 0.25_f32;
        }
        (mel, num_frames, max_val)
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
/// Supports two paths:
/// 1. Standard adaptive floor relative to the recording's 15th-percentile noise floor
///    (`clade:RFC-64` M3.4) for normal-gain microphones (`>= 0.0028` RMS).
/// 2. High-SNR low-gain speech path for macOS `VoiceProcessing` / call-mode ducked inputs (e.g.
///    concurrent `EchoTalk` / Zoom / Meet / `FaceTime` or distant mics, where `CoreAudio` DSP
///    attenuates third-party capture by `-20..-30 dB` while preserving a clean `>= 20 dB` SNR above
///    an ultra-quiet `< 0.0005` floor).
#[must_use]
pub fn has_speech_energy(pcm: &[f32]) -> bool {
    const FRAME_SAMPLES: usize = 320; // 20 ms at 16 kHz
    const MIN_ABS_RMS: f32 = 0.0028;
    const MAX_ADAPTIVE_RMS: f32 = 0.015;
    const MIN_ACTIVE_FRAMES: usize = 3; // >= 60 ms of non-silence
    const LOW_GAIN_MAX_FLOOR: f32 = 0.0005;
    const LOW_GAIN_MIN_PEAK: f32 = 0.0012;
    const LOW_GAIN_MIN_FRAME_RMS: f32 = 0.00030;
    const LOW_GAIN_MIN_PEAK_RMS: f32 = 0.00050;
    const LOW_GAIN_MIN_ACTIVE_FRAMES: usize = 5; // >= 100 ms speech contour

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
    if active >= MIN_ACTIVE_FRAMES {
        return true;
    }

    // High-SNR low-gain fallback (e.g. macOS CoreAudio VoiceProcessing DSP attenuation).
    // Compute the noise floor over non-zero frames so leading zero-filled CoreAudio startup buffers
    // never artificially pull the floor to 0.
    let nonzero_sorted: Vec<f32> = sorted.into_iter().filter(|&r| r > 1e-6).collect();
    if nonzero_sorted.len() < 12 {
        return false;
    }
    let floor_nz = nonzero_sorted[nonzero_sorted.len() * 15 / 100];
    let rmax = nonzero_sorted[nonzero_sorted.len() - 1];
    if floor_nz >= LOW_GAIN_MAX_FLOOR {
        return false;
    }
    let sample_peak = pcm.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    if sample_peak < LOW_GAIN_MIN_PEAK {
        return false;
    }
    if rmax < (floor_nz * 7.5).max(LOW_GAIN_MIN_PEAK_RMS) {
        return false;
    }
    let low_thr = (floor_nz * 4.5).max(LOW_GAIN_MIN_FRAME_RMS);
    let low_active = rms.iter().filter(|&&r| r >= low_thr).count();
    low_active >= LOW_GAIN_MIN_ACTIVE_FRAMES
}

/// Safely boosts low-gain high-SNR speech PCM (e.g. `-26 dB` `CoreAudio` `VoiceProcessing` /
/// call-mode attenuated microphone input) back into Whisper log-mel's optimal dynamic range while
/// leaving normal-gain audio (`peak >= 0.03`) and pure ambient noise completely untouched
/// (zero-copy).
#[must_use]
pub fn normalize_low_gain_speech_pcm(pcm: &[f32]) -> Cow<'_, [f32]> {
    const NORMAL_PEAK_FLOOR: f32 = 0.03;
    const MIN_BOOSTABLE_PEAK: f32 = 0.0010;
    const MAX_FLOOR_RMS: f32 = 0.0008;
    const TARGET_PEAK: f32 = 0.14;
    const MAX_GAIN: f32 = 45.0;

    if pcm.len() < 320 * 5 {
        return Cow::Borrowed(pcm);
    }
    let sample_peak = pcm.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
    if sample_peak >= NORMAL_PEAK_FLOOR || sample_peak < MIN_BOOSTABLE_PEAK {
        return Cow::Borrowed(pcm);
    }
    let mut nonzero_rms: Vec<f32> = frame_rms_20ms(pcm)
        .into_iter()
        .filter(|&r| r > 1e-6)
        .collect();
    if nonzero_rms.len() < 8 {
        return Cow::Borrowed(pcm);
    }
    nonzero_rms.sort_by(f32::total_cmp);
    let floor_nz = nonzero_rms[nonzero_rms.len() * 15 / 100];
    let rmax = nonzero_rms[nonzero_rms.len() - 1];
    // Never amplify steady noise floor; only boost genuine high-SNR low-gain speech.
    if floor_nz >= MAX_FLOOR_RMS || rmax < floor_nz * 5.0 {
        return Cow::Borrowed(pcm);
    }
    let gain = (TARGET_PEAK / sample_peak).clamp(1.0, MAX_GAIN);
    if gain <= 1.05 {
        return Cow::Borrowed(pcm);
    }
    Cow::Owned(pcm.iter().map(|&s| (s * gain).clamp(-0.98, 0.98)).collect())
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
        assert!(matches!(
            normalize_low_gain_speech_pcm(&tone),
            Cow::Borrowed(_)
        ));
    }

    #[test]
    fn low_gain_high_snr_speech_passes_energy_gate_and_normalizes_safely() {
        // Simulate CoreAudio VoiceProcessing (-26 dB) ducking: quiet 0.00005 floor + 0.0042 speech.
        let mut ducked = vec![0.0_f32; SAMPLE_RATE * 2];
        for (i, s) in ducked.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let phase = i as f32 * 0.13;
            let amp = if (SAMPLE_RATE / 2..SAMPLE_RATE * 3 / 2).contains(&i) {
                0.0042
            } else {
                0.00005
            };
            *s = amp * phase.sin();
        }
        assert!(
            has_speech_energy(&ducked),
            "high-SNR low-gain speech must not be dropped by the fixed 0.0028 RMS floor"
        );
        let boosted = normalize_low_gain_speech_pcm(&ducked);
        assert!(matches!(boosted, Cow::Owned(_)));
        let boosted_peak = boosted.iter().fold(0.0_f32, |m, x| m.max(x.abs()));
        assert!(
            (0.09..=0.15).contains(&boosted_peak),
            "unexpected boosted peak: {boosted_peak}"
        );

        // Steady low-level fan hum (poor SNR) must still be rejected and never amplified.
        #[allow(clippy::cast_precision_loss)]
        let steady_hum: Vec<f32> = (0..SAMPLE_RATE)
            .map(|i| 0.0004 * (i as f32 * 0.07).sin())
            .collect();
        assert!(!has_speech_energy(&steady_hum));
        assert!(matches!(
            normalize_low_gain_speech_pcm(&steady_hum),
            Cow::Borrowed(_)
        ));

        // Single brief 40 ms keyclick spike on quiet floor must be rejected.
        let mut click = vec![0.00004_f32; SAMPLE_RATE];
        for (i, s) in click.iter_mut().enumerate().take(640) {
            #[allow(clippy::cast_precision_loss)]
            {
                *s = 0.005 * (i as f32 * 0.25).sin();
            }
        }
        assert!(!has_speech_energy(&click));
    }

    #[test]
    fn mel_extractor_produces_expected_shape() {
        let ext = WhisperMelExtractor::new();
        assert!(ext.is_ok());
        if let Ok(ext) = ext {
            let pcm = vec![0.01_f32; SAMPLE_RATE]; // 1.0 s -> 100 frames
            let (mel, num_frames, _max) = ext.extract_f32_with_max(&pcm);
            assert_eq!(num_frames, 100);
            assert_eq!(mel.len(), NUM_MEL_BINS * 100);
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
