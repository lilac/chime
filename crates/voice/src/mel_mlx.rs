//! MLX Whisper-compatible 128-bin Log-Mel spectrogram extractor (Metal GPU / Accelerate via
//! `mlx-rs` `rfft`). The backend-neutral filterbank construction, STFT framing helpers and the
//! energy-based VAD live in `mel.rs`.

use std::f64::consts::PI;

use mlx_rs::{
    Array,
    fft::rfft,
    ops::{abs, max, maximum},
};

use crate::{
    VoiceError,
    mel::{
        HOP_LENGTH, N_FFT, NUM_MEL_BINS, build_slaney_mel_filters, reflect_index,
        reflect_index_right,
    },
};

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mel::SAMPLE_RATE;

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
}
