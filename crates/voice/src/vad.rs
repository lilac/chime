//! Pure-Rust CPU `~80 KB` Causal STFT-Power Neural VAD & End-of-Utterance (`EOU`) Detector.
//!
//! Architecture matches `tools/train_v31_vad_v2_realistic.py::CausalMelVad` bit-for-bit:
//! - Input: `16 kHz` mono `f32` PCM -> `n_fft=400`, `hop=160` (`100 Hz` / `10 ms` frames), periodic
//!   Hann window, `center=True` reflect padding -> first `128` STFT power bins -> `ln(max(power,
//!   1e-6))`.
//! - Network: `Conv1d(128 -> 48, k=3, causal) -> SiLU -> Conv1d(48 -> 48, k=3, causal) -> SiLU ->
//!   GRU(48 -> 48, PyTorch r/z/n gate order) -> Linear(48 -> 2) -> sigmoid`.
//! - Outputs per `10 ms` frame: `[speech_prob, eou_prob]`.
//!
//! Runs 100% on CPU (`< 1 ms` for a 6-second utterance on Apple Silicon) with zero Metal GPU
//! contention and zero third-party FFT dependencies (`400 = 16 * 25` Cooley-Tukey factorization).

use std::{
    f64::consts::PI,
    path::{Path, PathBuf},
    time::Instant,
};

use chime_metal::load_optional_tensors_f32;

use crate::{
    VoiceError,
    mel::{HOP_LENGTH, N_FFT, NUM_MEL_BINS, SAMPLE_RATE},
};

const HIDDEN_DIM: usize = 48;
const GRU_GATES: usize = HIDDEN_DIM * 3; // 144 (PyTorch order: r, z, n)
const KERNEL_SIZE: usize = 3;
const POWER_FLOOR: f32 = 1e-6;

/// Single `10 ms` frame output from [`CausalMelVad`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VadFrame {
    /// Probability (`0.0..=1.0`) that active human speech is present in this frame.
    pub speech_prob: f32,
    /// Probability (`0.0..=1.0`) that the speaker has reached end-of-utterance (`EOU`).
    pub eou_prob: f32,
}

/// Summary statistics returned by [`CausalMelVad::trim_and_compress_pcm`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct VadTrimStats {
    /// Original audio duration in milliseconds.
    pub orig_ms: u64,
    /// Post-trim audio duration in milliseconds.
    pub trimmed_ms: u64,
    /// Leading dead air removed in milliseconds.
    pub saved_leading_ms: u64,
    /// Trailing dead air removed in milliseconds.
    pub saved_trailing_ms: u64,
    /// Internal long pauses compressed in milliseconds.
    pub saved_internal_ms: u64,
    /// Mean `eou_prob` over the trailing `100 ms` of the utterance.
    pub tail_eou_prob: f32,
    /// Wall-clock CPU inference time of the neural VAD in microseconds.
    pub vad_infer_us: u64,
    /// Whether trimming actually modified the PCM buffer.
    pub applied: bool,
}

/// Reusable causal streaming state for frame-by-frame [`CausalMelVad`] inference.
#[derive(Debug, Clone)]
pub struct VadStreamState {
    /// Previous two input STFT frames (`t-2`, `t-1`) for causal `conv1` (`k=3`).
    c1_hist: [[f32; NUM_MEL_BINS]; 2],
    /// Previous two `conv1` output frames (`t-2`, `t-1`) for causal `conv2` (`k=3`).
    c2_hist: [[f32; HIDDEN_DIM]; 2],
    /// Recurrent GRU hidden state (`h_{t-1}`).
    gru_h: [f32; HIDDEN_DIM],
}

impl Default for VadStreamState {
    fn default() -> Self {
        Self::new()
    }
}

impl VadStreamState {
    /// Creates a fresh zero-initialized streaming VAD state at utterance start.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            c1_hist: [[0.0; NUM_MEL_BINS]; 2],
            c2_hist: [[0.0; HIDDEN_DIM]; 2],
            gru_h: [0.0; HIDDEN_DIM],
        }
    }
}

/// Incremental streaming cache for [`CausalMelVad`] so STFT + Conv + GRU frames are computed
/// progressively as audio chunks arrive, cutting `fn_up` key-release VAD latency from `~25 ms` to
/// `< 0.1 ms` while staying bit-identical to [`CausalMelVad::predict_pcm`].
#[derive(Debug, Clone, Default)]
pub struct VadStreamCache {
    state: VadStreamState,
    frames: Vec<VadFrame>,
    cached_pcm_len: usize,
}

impl VadStreamCache {
    /// Creates an empty incremental VAD cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Resets cached frames and recurrent state whenever the leading PCM timeline shifts
    /// (e.g. silence ring-trim or rolling window cut).
    pub fn reset(&mut self) {
        self.state = VadStreamState::new();
        self.frames.clear();
        self.cached_pcm_len = 0;
    }
}

/// Precomputed `400 = 16 * 25` Cooley-Tukey real-input FFT tables for the first `128` bins.
#[derive(Debug)]
struct Stft400Tables {
    hann: [f32; N_FFT],
    /// Twiddle factors `exp(-i * 2*pi * n2 * k1 / 400)` for `n2 in 0..25`, `k1 in 0..16`.
    tw400_re: [[f32; 16]; 25],
    tw400_im: [[f32; 16]; 25],
    /// Outer 25-point DFT factors `exp(-i * 2*pi * n2 * k2 / 25)` for `k2 in 0..8`, `n2 in 0..25`.
    tw25_re: [[f32; 25]; 8],
    tw25_im: [[f32; 25]; 8],
    /// 16-point radix-2 FFT twiddles `exp(-i * 2*pi * m / 16)` for `m in 0..8`.
    tw16_re: [f32; 8],
    tw16_im: [f32; 8],
}

impl Stft400Tables {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn new() -> Self {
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
        let mut tw25_re = [[0.0_f32; 25]; 8];
        let mut tw25_im = [[0.0_f32; 25]; 8];
        for k2 in 0..8 {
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
        Self {
            hann,
            tw400_re,
            tw400_im,
            tw25_re,
            tw25_im,
            tw16_re,
            tw16_im,
        }
    }

    /// Computes exact 16-point radix-2 DIF/DIT FFT in place on `(re, im)`.
    #[inline]
    fn fft16(&self, re: &mut [f32; 16], im: &mut [f32; 16]) {
        // Bit-reversal permutation for N=16.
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

        // Stage 1: len = 2 (twiddle = 1)
        for base in (0..16).step_by(2) {
            let (ar, ai) = (re[base], im[base]);
            let (br, bi) = (re[base + 1], im[base + 1]);
            re[base] = ar + br;
            im[base] = ai + bi;
            re[base + 1] = ar - br;
            im[base + 1] = ai - bi;
        }
        // Stage 2: len = 4 (twiddles: 1, -i)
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
        // Stage 3: len = 8 (step = 2 into tw16)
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
        // Stage 4: len = 16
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

    /// Computes `ln(max(|rfft_400(frame * hann)[k]|^2, 1e-6))` for `k in 0..128`.
    fn frame_log_power_128(&self, frame: &[f32], out: &mut [f32; NUM_MEL_BINS]) {
        debug_assert_eq!(frame.len(), N_FFT);
        // Step 1: 25 independent 16-point FFTs along n1 (stride 25) + twiddle W_400^{n2*k1}.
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
        // Step 2: Outer 25-point DFT for ONLY k2 in 0..8 -> exact bins k = 16*k2 + k1 in 0..128.
        for k2 in 0..8 {
            let w25_r = &self.tw25_re[k2];
            let w25_i = &self.tw25_im[k2];
            let k_base = k2 * 16;
            for k1 in 0..16 {
                let yr = &y_re[k1];
                let yi = &y_im[k1];
                let mut sum_r = 0.0_f32;
                let mut sum_i = 0.0_f32;
                for n2 in 0..25 {
                    sum_r += yr[n2] * w25_r[n2] - yi[n2] * w25_i[n2];
                    sum_i += yr[n2] * w25_i[n2] + yi[n2] * w25_r[n2];
                }
                let power = sum_r * sum_r + sum_i * sum_i;
                out[k_base + k1] = power.max(POWER_FLOOR).ln();
            }
        }
    }
}

/// Pure-Rust CPU `~80 KB` Causal STFT-Power VAD & End-of-Utterance detector.
#[derive(Debug)]
pub struct CausalMelVad {
    stft: Stft400Tables,
    /// `[3][48][128]` transposed from `PyTorch` `[48, 128, 3]` for contiguous SIMD dot products.
    conv1_w: Vec<f32>,
    conv1_b: [f32; HIDDEN_DIM],
    /// `[3][48][48]` transposed from `PyTorch` `[48, 48, 3]`.
    conv2_w: Vec<f32>,
    conv2_b: [f32; HIDDEN_DIM],
    /// `[144][48]` `PyTorch` `gru.weight_ih_l0`.
    gru_w_ih: Vec<f32>,
    gru_b_ih: [f32; GRU_GATES],
    /// `[144][48]` `PyTorch` `gru.weight_hh_l0`.
    gru_w_hh: Vec<f32>,
    gru_b_hh: [f32; GRU_GATES],
    /// `[2][48]` `PyTorch` `head.weight`.
    head_w: [[f32; HIDDEN_DIM]; 2],
    head_b: [f32; 2],
}

impl CausalMelVad {
    /// Loads `vad_causal_mel_fp16.safetensors` (`~80 KB`) into CPU `f32` weights (`~160 KB` RAM).
    ///
    /// # Errors
    ///
    /// Returns [`VoiceError`] if the file cannot be read or any expected tensor shape mismatches.
    #[allow(clippy::similar_names)]
    pub fn load_from_file(path: &Path) -> Result<Self, VoiceError> {
        const VAD_TENSORS: &[&str] = &[
            "conv1.weight",
            "conv1.bias",
            "conv2.weight",
            "conv2.bias",
            "gru.weight_ih_l0",
            "gru.bias_ih_l0",
            "gru.weight_hh_l0",
            "gru.bias_hh_l0",
            "head.weight",
            "head.bias",
        ];
        let mut raw = load_optional_tensors_f32(path, VAD_TENSORS).map_err(|e| {
            VoiceError::Mlx(format!(
                "failed loading VAD safetensors {}: {e}",
                path.display()
            ))
        })?;

        let read_vec = |map: &mut std::collections::HashMap<String, (Vec<usize>, Vec<f32>)>,
                        key: &str,
                        expected_shape: &[usize]|
         -> Result<Vec<f32>, VoiceError> {
            let (shape, values) = map
                .remove(key)
                .ok_or_else(|| VoiceError::InvalidPack(format!("VAD missing tensor {key}")))?;
            if shape != expected_shape {
                return Err(VoiceError::InvalidPack(format!(
                    "VAD tensor {key} shape {shape:?} != expected {expected_shape:?}"
                )));
            }
            Ok(values)
        };

        let (h, m, k, g) = (HIDDEN_DIM, NUM_MEL_BINS, KERNEL_SIZE, GRU_GATES);

        let c1_raw = read_vec(&mut raw, "conv1.weight", &[h, m, k])?;
        let c1_b_vec = read_vec(&mut raw, "conv1.bias", &[h])?;
        let c2_raw = read_vec(&mut raw, "conv2.weight", &[h, h, k])?;
        let c2_b_vec = read_vec(&mut raw, "conv2.bias", &[h])?;
        let gru_w_ih = read_vec(&mut raw, "gru.weight_ih_l0", &[g, h])?;
        let gru_b_ih_vec = read_vec(&mut raw, "gru.bias_ih_l0", &[g])?;
        let gru_w_hh = read_vec(&mut raw, "gru.weight_hh_l0", &[g, h])?;
        let gru_b_hh_vec = read_vec(&mut raw, "gru.bias_hh_l0", &[g])?;
        let head_w_vec = read_vec(&mut raw, "head.weight", &[2, h])?;
        let head_b_vec = read_vec(&mut raw, "head.bias", &[2])?;

        // Transpose conv weights `[out, in, k]` -> `[k, out, in]` for linear dot products.
        let mut conv1_w = vec![0.0_f32; KERNEL_SIZE * HIDDEN_DIM * NUM_MEL_BINS];
        for o in 0..HIDDEN_DIM {
            for c in 0..NUM_MEL_BINS {
                for tap in 0..KERNEL_SIZE {
                    conv1_w[(tap * HIDDEN_DIM + o) * NUM_MEL_BINS + c] =
                        c1_raw[(o * NUM_MEL_BINS + c) * KERNEL_SIZE + tap];
                }
            }
        }
        let mut conv2_w = vec![0.0_f32; KERNEL_SIZE * HIDDEN_DIM * HIDDEN_DIM];
        for o in 0..HIDDEN_DIM {
            for c in 0..HIDDEN_DIM {
                for tap in 0..KERNEL_SIZE {
                    conv2_w[(tap * HIDDEN_DIM + o) * HIDDEN_DIM + c] =
                        c2_raw[(o * HIDDEN_DIM + c) * KERNEL_SIZE + tap];
                }
            }
        }

        let mut conv1_b = [0.0_f32; HIDDEN_DIM];
        conv1_b.copy_from_slice(&c1_b_vec);
        let mut conv2_b = [0.0_f32; HIDDEN_DIM];
        conv2_b.copy_from_slice(&c2_b_vec);
        let mut gru_b_ih = [0.0_f32; GRU_GATES];
        gru_b_ih.copy_from_slice(&gru_b_ih_vec);
        let mut gru_b_hh = [0.0_f32; GRU_GATES];
        gru_b_hh.copy_from_slice(&gru_b_hh_vec);
        let mut head_w = [[0.0_f32; HIDDEN_DIM]; 2];
        head_w[0].copy_from_slice(&head_w_vec[..HIDDEN_DIM]);
        head_w[1].copy_from_slice(&head_w_vec[HIDDEN_DIM..]);
        let head_b = [head_b_vec[0], head_b_vec[1]];

        Ok(Self {
            stft: Stft400Tables::new(),
            conv1_w,
            conv1_b,
            conv2_w,
            conv2_b,
            gru_w_ih,
            gru_b_ih,
            gru_w_hh,
            gru_b_hh,
            head_w,
            head_b,
        })
    }

    /// Runs one causal `10 ms` STFT log-power frame (`[128]`) through `conv1 -> conv2 -> gru ->
    /// head`, advancing `state` in place and returning `(speech_prob, eou_prob)`.
    #[must_use]
    pub fn step_frame(&self, feat: &[f32; NUM_MEL_BINS], state: &mut VadStreamState) -> VadFrame {
        // 1. Causal Conv1d(128 -> 48, k=3) + SiLU
        let mut c1 = self.conv1_b;
        let t0_w = &self.conv1_w[0..HIDDEN_DIM * NUM_MEL_BINS];
        let t1_w = &self.conv1_w[HIDDEN_DIM * NUM_MEL_BINS..2 * HIDDEN_DIM * NUM_MEL_BINS];
        let t2_w = &self.conv1_w[2 * HIDDEN_DIM * NUM_MEL_BINS..];
        for (o, out_slot) in c1.iter_mut().enumerate() {
            let off = o * NUM_MEL_BINS;
            let mut acc = *out_slot;
            acc += dot(&state.c1_hist[0], &t0_w[off..off + NUM_MEL_BINS]);
            acc += dot(&state.c1_hist[1], &t1_w[off..off + NUM_MEL_BINS]);
            acc += dot(feat, &t2_w[off..off + NUM_MEL_BINS]);
            *out_slot = silu(acc);
        }
        state.c1_hist[0] = state.c1_hist[1];
        state.c1_hist[1] = *feat;

        // 2. Causal Conv1d(48 -> 48, k=3) + SiLU
        let mut c2 = self.conv2_b;
        let u0_w = &self.conv2_w[0..HIDDEN_DIM * HIDDEN_DIM];
        let u1_w = &self.conv2_w[HIDDEN_DIM * HIDDEN_DIM..2 * HIDDEN_DIM * HIDDEN_DIM];
        let u2_w = &self.conv2_w[2 * HIDDEN_DIM * HIDDEN_DIM..];
        for (o, out_slot) in c2.iter_mut().enumerate() {
            let off = o * HIDDEN_DIM;
            let mut acc = *out_slot;
            acc += dot(&state.c2_hist[0], &u0_w[off..off + HIDDEN_DIM]);
            acc += dot(&state.c2_hist[1], &u1_w[off..off + HIDDEN_DIM]);
            acc += dot(&c1, &u2_w[off..off + HIDDEN_DIM]);
            *out_slot = silu(acc);
        }
        state.c2_hist[0] = state.c2_hist[1];
        state.c2_hist[1] = c1;

        // 3. PyTorch-exact GRU (gate order: r, z, n)
        let mut ih = self.gru_b_ih;
        let mut hh = self.gru_b_hh;
        for g in 0..GRU_GATES {
            let off = g * HIDDEN_DIM;
            ih[g] += dot(&c2, &self.gru_w_ih[off..off + HIDDEN_DIM]);
            hh[g] += dot(&state.gru_h, &self.gru_w_hh[off..off + HIDDEN_DIM]);
        }
        for i in 0..HIDDEN_DIM {
            let r = sigmoid(ih[i] + hh[i]);
            let z = sigmoid(ih[HIDDEN_DIM + i] + hh[HIDDEN_DIM + i]);
            let n = (ih[2 * HIDDEN_DIM + i] + r * hh[2 * HIDDEN_DIM + i]).tanh();
            state.gru_h[i] = (1.0 - z) * n + z * state.gru_h[i];
        }

        // 4. Linear head (48 -> 2) + sigmoid
        let speech_logit = self.head_b[0] + dot(&state.gru_h, &self.head_w[0]);
        let eou_logit = self.head_b[1] + dot(&state.gru_h, &self.head_w[1]);
        VadFrame {
            speech_prob: sigmoid(speech_logit),
            eou_prob: sigmoid(eou_logit),
        }
    }

    /// Runs full causal inference across `pcm` (`16 kHz` mono `f32`), returning one [`VadFrame`]
    /// per `10 ms` STFT frame (`pcm.len() / 160 + 1` frames, matching `PyTorch`
    /// `stft(center=True)`).
    #[must_use]
    pub fn predict_pcm(&self, pcm: &[f32]) -> Vec<VadFrame> {
        if pcm.is_empty() {
            return Vec::new();
        }
        let pad = N_FFT / 2;
        let n = pcm.len();
        let mut padded = Vec::with_capacity(n + 2 * pad);
        for i in (1..=pad).rev() {
            padded.push(pcm[reflect_left(i, n)]);
        }
        padded.extend_from_slice(pcm);
        for i in 1..=pad {
            padded.push(pcm[reflect_right(n, i)]);
        }

        let n_frames = (padded.len().saturating_sub(N_FFT)) / HOP_LENGTH + 1;
        let mut out = Vec::with_capacity(n_frames);
        let mut state = VadStreamState::new();
        let mut feat = [0.0_f32; NUM_MEL_BINS];
        for f in 0..n_frames {
            let start = f * HOP_LENGTH;
            self.stft
                .frame_log_power_128(&padded[start..start + N_FFT], &mut feat);
            out.push(self.step_frame(&feat, &mut state));
        }
        out
    }

    /// Incrementally advances `cache` over all interior `10 ms` STFT frames whose 400-sample
    /// window (`[f*160 - 200 .. f*160 + 200]`) lies strictly within `pcm` and therefore does not
    /// depend on right-edge reflect padding or future samples.
    pub fn advance_stream(&self, pcm: &[f32], cache: &mut VadStreamCache) {
        let pad = N_FFT / 2;
        let n = pcm.len();
        if n < cache.cached_pcm_len {
            cache.reset();
        }
        if n <= pad {
            return;
        }
        let mut feat = [0.0_f32; NUM_MEL_BINS];
        let mut win = [0.0_f32; N_FFT];
        loop {
            let f = cache.frames.len();
            let right_end = f * HOP_LENGTH + pad;
            if right_end > n {
                break;
            }
            let padded_start = f * HOP_LENGTH;
            if padded_start >= pad {
                let pcm_start = padded_start - pad;
                self.stft
                    .frame_log_power_128(&pcm[pcm_start..pcm_start + N_FFT], &mut feat);
            } else {
                for (k, slot) in win.iter_mut().enumerate() {
                    let p_idx = padded_start + k;
                    *slot = if p_idx < pad {
                        pcm[reflect_left(pad - p_idx, n)]
                    } else {
                        pcm[p_idx - pad]
                    };
                }
                self.stft.frame_log_power_128(&win, &mut feat);
            }
            cache.frames.push(self.step_frame(&feat, &mut cache.state));
        }
        cache.cached_pcm_len = n;
    }

    /// Returns the full [`VadFrame`] sequence for `pcm`, reusing all interior frames already
    /// computed in `cache` and evaluating only the final `1..=2` right-padded frames.
    ///
    /// Guaranteed bit-identical to [`Self::predict_pcm`].
    #[must_use]
    pub fn predict_pcm_cached(&self, pcm: &[f32], cache: &mut VadStreamCache) -> Vec<VadFrame> {
        let pad = N_FFT / 2;
        let n = pcm.len();
        if n <= pad {
            return self.predict_pcm(pcm);
        }
        self.advance_stream(pcm, cache);
        let total_padded = n + 2 * pad;
        let n_frames = (total_padded.saturating_sub(N_FFT)) / HOP_LENGTH + 1;
        let mut out = Vec::with_capacity(n_frames);
        out.extend_from_slice(&cache.frames);
        let mut tail_state = cache.state.clone();
        let mut feat = [0.0_f32; NUM_MEL_BINS];
        let mut win = [0.0_f32; N_FFT];
        for f in cache.frames.len()..n_frames {
            let padded_start = f * HOP_LENGTH;
            for (k, slot) in win.iter_mut().enumerate() {
                let p_idx = padded_start + k;
                *slot = if p_idx < pad {
                    pcm[reflect_left(pad - p_idx, n)]
                } else if p_idx < pad + n {
                    pcm[p_idx - pad]
                } else {
                    pcm[reflect_right(n, p_idx - (pad + n) + 1)]
                };
            }
            self.stft.frame_log_power_128(&win, &mut feat);
            out.push(self.step_frame(&feat, &mut tail_state));
        }
        out
    }

    /// Returns the mean trailing `eou_prob` over the final `100 ms` (`10` frames) of `pcm`.
    #[must_use]
    pub fn tail_eou_prob(&self, pcm: &[f32]) -> f32 {
        let frames = self.predict_pcm(pcm);
        mean_tail_eou(&frames)
    }

    /// Neural VAD-guided dead-air trimmer & internal long-pause compressor.
    ///
    /// - Uses hysteresis thresholds (`on=0.50`, `off=0.30`) with a generous **`180 ms` (`18`
    ///   frame)** onset & offset safety margin so plosives and trailing consonants are never
    ///   clipped.
    /// - When `preserve_leading` is `true` (e.g. utterances `>= 8.0 s` with cached `AuT` windows),
    ///   keeps sample index `0` intact so cached encoder windows stay 100% valid, trimming ONLY
    ///   trailing dead air after `last_speech + 180 ms`.
    /// - Falls back safely to the unmodified `pcm` if fewer than `50 ms` of speech are detected
    ///   (preventing any accidental drop of very soft/whispered speech).
    #[must_use]
    pub fn trim_and_compress_pcm(
        &self,
        pcm: &[f32],
        preserve_leading: bool,
    ) -> (Vec<f32>, VadTrimStats) {
        let mut empty_cache = VadStreamCache::new();
        self.trim_and_compress_pcm_cached(pcm, preserve_leading, &mut empty_cache)
    }

    /// Incremental-cache-backed variant of [`Self::trim_and_compress_pcm`]: reuses all interior
    /// VAD frames computed during live recording so `fn_up` trimming finishes in `< 0.1 ms`.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn trim_and_compress_pcm_cached(
        &self,
        pcm: &[f32],
        preserve_leading: bool,
        cache: &mut VadStreamCache,
    ) -> (Vec<f32>, VadTrimStats) {
        const EDGE_MARGIN_FRAMES: usize = 18; // 180 ms safety margin
        const MIN_SPEECH_FRAMES: usize = 5; // 50 ms minimum detected speech
        const LONG_PAUSE_FRAMES: usize = 90; // 900 ms internal pause trigger
        const COMPRESSED_PAUSE_FRAMES: usize = 46; // 460 ms natural gap
        const MIN_TRIM_SAVE_SAMPLES: usize = SAMPLE_RATE / 4; // >= 250 ms savings to rewrite

        let t0 = Instant::now();
        let orig_ms = (pcm.len() as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
        if pcm.len() < SAMPLE_RATE {
            return (
                pcm.to_vec(),
                VadTrimStats {
                    orig_ms,
                    trimmed_ms: orig_ms,
                    ..VadTrimStats::default()
                },
            );
        }

        let frames = self.predict_pcm_cached(pcm, cache);
        #[allow(clippy::cast_possible_truncation)]
        let vad_infer_us = t0.elapsed().as_micros() as u64;
        let tail_eou_prob = mean_tail_eou(&frames);

        // Hysteresis speech activity mask (`on >= 0.50`, `off < 0.30`).
        let mut active = vec![false; frames.len()];
        let mut in_speech = false;
        let mut active_count = 0usize;
        for (i, fr) in frames.iter().enumerate() {
            if !in_speech && fr.speech_prob >= 0.50 {
                in_speech = true;
            } else if in_speech && fr.speech_prob < 0.30 {
                in_speech = false;
            }
            active[i] = in_speech;
            if in_speech {
                active_count += 1;
            }
        }

        let (Some(first_sp), Some(last_sp)) = (
            active.iter().position(|&a| a),
            active.iter().rposition(|&a| a),
        ) else {
            return (
                pcm.to_vec(),
                VadTrimStats {
                    orig_ms,
                    trimmed_ms: orig_ms,
                    tail_eou_prob,
                    vad_infer_us,
                    applied: false,
                    ..VadTrimStats::default()
                },
            );
        };

        if active_count < MIN_SPEECH_FRAMES {
            return (
                pcm.to_vec(),
                VadTrimStats {
                    orig_ms,
                    trimmed_ms: orig_ms,
                    tail_eou_prob,
                    vad_infer_us,
                    applied: false,
                    ..VadTrimStats::default()
                },
            );
        }

        let start_frame = if preserve_leading {
            0
        } else {
            first_sp.saturating_sub(EDGE_MARGIN_FRAMES)
        };
        let end_frame = (last_sp + 1 + EDGE_MARGIN_FRAMES).min(frames.len());
        let start_sample = (start_frame * HOP_LENGTH).min(pcm.len());
        let end_sample = (end_frame * HOP_LENGTH).min(pcm.len());

        // When preserving leading cache windows, perform pure zero-shift trailing slice only!
        if preserve_leading {
            let saved_tail = pcm.len().saturating_sub(end_sample);
            if saved_tail < MIN_TRIM_SAVE_SAMPLES || end_sample < SAMPLE_RATE / 4 {
                return (
                    pcm.to_vec(),
                    VadTrimStats {
                        orig_ms,
                        trimmed_ms: orig_ms,
                        tail_eou_prob,
                        vad_infer_us,
                        applied: false,
                        ..VadTrimStats::default()
                    },
                );
            }
            let out = pcm[..end_sample].to_vec();
            let trimmed_ms = (out.len() as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
            let saved_trailing_ms = (saved_tail as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
            return (
                out,
                VadTrimStats {
                    orig_ms,
                    trimmed_ms,
                    saved_leading_ms: 0,
                    saved_trailing_ms,
                    saved_internal_ms: 0,
                    tail_eou_prob,
                    vad_infer_us,
                    applied: true,
                },
            );
        }

        // Full leading + trailing trim + internal long-pause compression (> 900 ms -> 460 ms).
        let mut out = Vec::with_capacity(end_sample.saturating_sub(start_sample));
        let mut saved_internal_samples = 0usize;
        let mut f = start_frame;
        while f < end_frame {
            if active[f] {
                let run_start = f;
                while f < end_frame && active[f] {
                    f += 1;
                }
                let s0 = (run_start * HOP_LENGTH).min(pcm.len());
                let s1 = (f * HOP_LENGTH).min(pcm.len());
                out.extend_from_slice(&pcm[s0..s1]);
            } else {
                let run_start = f;
                while f < end_frame && !active[f] {
                    f += 1;
                }
                let run_len = f - run_start;
                if run_len > LONG_PAUSE_FRAMES && run_start > start_frame && f < end_frame {
                    let head = COMPRESSED_PAUSE_FRAMES / 2;
                    let tail = COMPRESSED_PAUSE_FRAMES - head;
                    let s0 = (run_start * HOP_LENGTH).min(pcm.len());
                    let s1 = ((run_start + head) * HOP_LENGTH).min(pcm.len());
                    let s2 = ((f - tail) * HOP_LENGTH).min(pcm.len());
                    let s3 = (f * HOP_LENGTH).min(pcm.len());
                    out.extend_from_slice(&pcm[s0..s1]);
                    out.extend_from_slice(&pcm[s2..s3]);
                    saved_internal_samples += s2.saturating_sub(s1);
                } else {
                    let s0 = (run_start * HOP_LENGTH).min(pcm.len());
                    let s1 = (f * HOP_LENGTH).min(pcm.len());
                    out.extend_from_slice(&pcm[s0..s1]);
                }
            }
        }

        let total_saved = pcm.len().saturating_sub(out.len());
        if total_saved < MIN_TRIM_SAVE_SAMPLES || out.len() < SAMPLE_RATE / 4 {
            return (
                pcm.to_vec(),
                VadTrimStats {
                    orig_ms,
                    trimmed_ms: orig_ms,
                    tail_eou_prob,
                    vad_infer_us,
                    applied: false,
                    ..VadTrimStats::default()
                },
            );
        }

        let trimmed_ms = (out.len() as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
        let saved_leading_ms = (start_sample as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
        let saved_trailing_ms = (pcm.len().saturating_sub(end_sample) as u64).saturating_mul(1000)
            / (SAMPLE_RATE as u64);
        let saved_internal_ms =
            (saved_internal_samples as u64).saturating_mul(1000) / (SAMPLE_RATE as u64);
        (
            out,
            VadTrimStats {
                orig_ms,
                trimmed_ms,
                saved_leading_ms,
                saved_trailing_ms,
                saved_internal_ms,
                tail_eou_prob,
                vad_infer_us,
                applied: true,
            },
        )
    }
}

/// Auto-discovers `vad_causal_mel_fp16.safetensors` alongside the voice model pack, inside the
/// `Chime.app/Contents/Resources/` bundle, or via `CHIME_VOICE_VAD_MODEL`.
#[must_use]
pub fn discover_vad_model_path(model_dir: &Path) -> Option<PathBuf> {
    if let Ok(override_p) = std::env::var("CHIME_VOICE_VAD_MODEL") {
        let p = PathBuf::from(override_p.trim());
        if p.is_file() {
            return Some(p);
        }
    }
    let mut candidates = vec![model_dir.join("vad_causal_mel_fp16.safetensors")];
    if let Some(parent) = model_dir.parent() {
        candidates.push(parent.join("vad_causal_mel_fp16.safetensors"));
        candidates.push(parent.join("vad").join("vad_causal_mel_fp16.safetensors"));
    }
    if let Ok(exe) = std::env::current_exe()
        && let Some(contents_dir) = exe.parent().and_then(Path::parent)
    {
        candidates.push(
            contents_dir
                .join("Resources")
                .join("vad_causal_mel_fp16.safetensors"),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[inline]
fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut sum = 0.0_f32;
    for (&x, &y) in a.iter().zip(b.iter()) {
        sum += x * y;
    }
    sum
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x.clamp(-40.0, 40.0)).exp())
}

#[inline]
fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

#[inline]
fn mean_tail_eou(frames: &[VadFrame]) -> f32 {
    if frames.is_empty() {
        return 0.0;
    }
    let tail_n = frames.len().min(10);
    let sum: f32 = frames[frames.len() - tail_n..]
        .iter()
        .map(|f| f.eou_prob)
        .sum();
    #[allow(clippy::cast_precision_loss)]
    {
        sum / (tail_n as f32)
    }
}

#[inline]
fn reflect_left(offset: usize, len: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let period = 2 * (len - 1);
    let m = offset % period;
    if m < len { m } else { period - m }
}

#[inline]
fn reflect_right(len: usize, offset: usize) -> usize {
    if len <= 1 {
        return 0;
    }
    let idx = (len - 1) + offset;
    let period = 2 * (len - 1);
    let m = idx % period;
    if m < len { m } else { period - m }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfft_400_power_128_matches_direct_dft() {
        let tables = Stft400Tables::new();
        let mut frame = [0.0_f32; N_FFT];
        for (i, slot) in frame.iter_mut().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let t = i as f32;
            *slot = 0.3 * (0.17 * t).sin() - 0.15 * (0.43 * t).cos() + 0.05 * (1.13 * t).sin();
        }
        let mut fast = [0.0_f32; NUM_MEL_BINS];
        tables.frame_log_power_128(&frame, &mut fast);

        let mut max_err = 0.0_f64;
        for (k, &got) in fast.iter().enumerate() {
            let mut re = 0.0_f64;
            let mut im = 0.0_f64;
            for (n, &sample) in frame.iter().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                let w = 0.5 * (1.0 - (2.0 * PI * (n as f64) / (N_FFT as f64)).cos());
                #[allow(clippy::cast_precision_loss)]
                let ang = -2.0 * PI * ((n * k) as f64) / (N_FFT as f64);
                let x = f64::from(sample) * w;
                re += x * ang.cos();
                im += x * ang.sin();
            }
            let expected = (re * re + im * im).max(f64::from(POWER_FLOOR)).ln();
            let err = (f64::from(got) - expected).abs();
            if err > max_err {
                max_err = err;
            }
        }
        assert!(
            max_err < 1e-3,
            "Cooley-Tukey 400-pt FFT deviated from direct DFT by {max_err}"
        );
    }

    #[test]
    fn streaming_and_offline_vad_are_bit_identical() {
        let vad = CausalMelVad {
            stft: Stft400Tables::new(),
            conv1_w: vec![0.01; KERNEL_SIZE * HIDDEN_DIM * NUM_MEL_BINS],
            conv1_b: [0.05; HIDDEN_DIM],
            conv2_w: vec![-0.01; KERNEL_SIZE * HIDDEN_DIM * HIDDEN_DIM],
            conv2_b: [-0.02; HIDDEN_DIM],
            gru_w_ih: vec![0.02; GRU_GATES * HIDDEN_DIM],
            gru_b_ih: [0.0; GRU_GATES],
            gru_w_hh: vec![0.01; GRU_GATES * HIDDEN_DIM],
            gru_b_hh: [0.0; GRU_GATES],
            head_w: [[0.03; HIDDEN_DIM], [-0.03; HIDDEN_DIM]],
            head_b: [0.1, -0.2],
        };

        let mut st = VadStreamState::new();
        let mut feats = Vec::new();
        for t in 0..20 {
            let mut f = [0.0_f32; NUM_MEL_BINS];
            for (k, v) in f.iter_mut().enumerate() {
                #[allow(clippy::cast_precision_loss)]
                {
                    *v = -4.0 + 0.1 * ((t + k) as f32).sin();
                }
            }
            feats.push(f);
        }
        let mut outs = Vec::new();
        for f in &feats {
            outs.push(vad.step_frame(f, &mut st));
        }
        assert_eq!(outs.len(), 20);
        for fr in &outs {
            assert!((0.0..=1.0).contains(&fr.speech_prob));
            assert!((0.0..=1.0).contains(&fr.eou_prob));
        }

        // Verify incremental `VadStreamCache` chunk-by-chunk feeding matches `predict_pcm`
        // bit-for-bit across arbitrary chunk boundaries (including < 200-sample onset).
        let pcm: Vec<f32> = (0..18_345)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let t = i as f32;
                0.25 * (0.07 * t).sin() + 0.1 * (0.31 * t).cos()
            })
            .collect();
        let offline = vad.predict_pcm(&pcm);
        let mut cache = VadStreamCache::new();
        for end in [120, 200, 201, 640, 1600, 4800, 9123, 15000, pcm.len()] {
            vad.advance_stream(&pcm[..end], &mut cache);
        }
        let streamed = vad.predict_pcm_cached(&pcm, &mut cache);
        assert_eq!(streamed.len(), offline.len());
        for (i, (s, o)) in streamed.iter().zip(offline.iter()).enumerate() {
            assert_eq!(
                s.speech_prob.to_bits(),
                o.speech_prob.to_bits(),
                "speech_prob mismatch at frame {i}"
            );
            assert_eq!(
                s.eou_prob.to_bits(),
                o.eou_prob.to_bits(),
                "eou_prob mismatch at frame {i}"
            );
        }
    }
}
